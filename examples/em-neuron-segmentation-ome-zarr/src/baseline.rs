//! The classical baseline every later stage is scored against (PLAN.md 4c i).
//!
//! Threshold a smoothed membrane map, seed at h-maxima of the distance to the
//! membrane, and flood with blockflow's seeded watershed. Every step is an
//! existing blockflow op; this file only chooses the order and the parameters.
//!
//! In-memory on a crop. The full-volume form is the same steps as blockflow
//! phases (`classical_centers` is the template) and lives in `pipeline`.

use blockflow::ops::components::label_members_into;
use blockflow::ops::distance::DistanceParams;
use blockflow::ops::element::{ElementShape, StructuringElement};
use blockflow::ops::reconstruct::{h_extrema, Reconstruction};
use blockflow::ops::ridge::{gaussian_smooth_into_with, gaussian_weights, Boundary};
use blockflow::ops::{distance_transform, regional_maxima, seeded_watershed, Separation};
use blockflow::Result;
use ndarray::{Array3, ArrayView3, Zip};
use serde::{Deserialize, Serialize};

/// Baseline parameters. Lengths are in xy-pixel units; `spacing` carries the
/// z/xy anisotropy (10 x 10 x 15 nm voxels: z = 1.5 xy).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineParams {
    pub spacing: [f64; 3],
    /// Gaussian sigma of the membrane map, per axis in voxels.
    pub sigma: [f64; 3],
    /// Membranes are dark in the raw EM; the membrane map is the inverted,
    /// percentile-normalised intensity.
    pub dark_membranes: bool,
    pub percentiles: [f64; 2],
    /// Voxels whose smoothed membrane value is below this are cell interior.
    pub threshold: f64,
    /// h of the h-maxima transform on the interior distance map, in xy pixels.
    pub h: f64,
    /// Seeds closer than this to a membrane (xy pixels) are dropped.
    pub min_seed_distance: f64,
    /// Weight of the (normalised) distance term in the flooding cost:
    /// `cost = membrane - distance_weight * distance / max_distance`.
    pub distance_weight: f64,
}

impl BaselineParams {
    /// A starting point for the Devendra volumes; meant to be swept.
    pub fn em_start() -> Self {
        Self {
            spacing: crate::SPACING,
            sigma: [0.5, 1.0, 1.0],
            dark_membranes: true,
            percentiles: [0.5, 99.5],
            threshold: 0.5,
            h: 2.0,
            min_seed_distance: 2.0,
            distance_weight: 0.5,
        }
    }
}

pub struct BaselineOutput {
    /// The smoothed membrane map in [0, 1].
    pub membrane: Array3<f64>,
    pub seeds: Array3<u32>,
    pub labels: Array3<u32>,
}

/// Voxels that are real data, not the zero padding some stacks carry.
pub fn valid_mask(raw: ArrayView3<'_, u16>) -> Array3<bool> {
    raw.mapv(|value| value != 0)
}

/// Raw EM -> membrane evidence in [0, 1], before smoothing.
pub fn membrane_evidence(raw: ArrayView3<'_, u16>, params: &BaselineParams) -> Result<Array3<f64>> {
    let mask = valid_mask(raw);
    let values = raw.mapv(f64::from);
    let bounds =
        crate::sample::masked_percentiles(values.view(), mask.view(), &params.percentiles)?;
    let (low, high) = (bounds[0], bounds[1].max(bounds[0] + 1.0));
    let mut out = Array3::zeros(raw.raw_dim());
    Zip::from(&mut out)
        .and(&values)
        .and(&mask)
        .for_each(|slot, &value, &keep| {
            let unit = ((value - low) / (high - low)).clamp(0.0, 1.0);
            *slot = if !keep {
                1.0
            } else if params.dark_membranes {
                1.0 - unit
            } else {
                unit
            };
        });
    Ok(out)
}

pub fn smooth(values: ArrayView3<'_, f64>, sigma: [f64; 3]) -> Result<Array3<f64>> {
    let kernels = [
        gaussian_weights(sigma[0], 3.0)?,
        gaussian_weights(sigma[1], 3.0)?,
        gaussian_weights(sigma[2], 3.0)?,
    ];
    let mut out = Array3::zeros(values.raw_dim());
    gaussian_smooth_into_with(values, &kernels, Boundary::Reflect, out.view_mut())?;
    Ok(out)
}

/// Seeds: h-maxima of the distance-to-membrane map, labelled by face
/// connectivity.
pub fn distance_seeds(
    interior: ArrayView3<'_, bool>,
    params: &BaselineParams,
) -> Result<(Array3<f64>, Array3<u32>)> {
    let distance = distance_transform(
        interior,
        &DistanceParams::default().with_sampling(params.spacing),
    )?;
    let clock = std::time::Instant::now();
    // h <= 0 skips the h-maxima transform: plain regional maxima, filtered
    // only by `min_seed_distance`. More seeds, which an agglomeration stage
    // downstream absorbs.
    let reconstructed = if params.h > 0.0 {
        let element = StructuringElement::from_radius(ElementShape::Box, [1, 1, 1]);
        let reconstructed = h_extrema(
            distance.view(),
            &element,
            Reconstruction::ByDilation,
            params.h,
        )?;
        eprintln!("    h-maxima: {:.2}s", clock.elapsed().as_secs_f64());
        reconstructed
    } else {
        distance.clone()
    };
    let maxima = regional_maxima(reconstructed.view())?;
    let keep = Zip::from(&maxima)
        .and(&distance)
        .map_collect(|&peak, &d| peak && d >= params.min_seed_distance);
    let shape = [keep.shape()[0], keep.shape()[1], keep.shape()[2]];
    let mut seeds = Array3::<u32>::zeros(keep.raw_dim());
    label_members_into(shape, |at| keep[at], seeds.view_mut())?;
    Ok((distance, seeds))
}

pub fn run_baseline(raw: ArrayView3<'_, u16>, params: &BaselineParams) -> Result<BaselineOutput> {
    let clock = std::time::Instant::now();
    let lap = |what: &str| eprintln!("  {what}: {:.2}s", clock.elapsed().as_secs_f64());
    let evidence = membrane_evidence(raw, params)?;
    let membrane = smooth(evidence.view(), params.sigma)?;
    lap("membrane");
    let valid = valid_mask(raw);
    let interior = Zip::from(&membrane)
        .and(&valid)
        .map_collect(|&m, &keep| keep && m < params.threshold);
    let (distance, seeds) = distance_seeds(interior.view(), params)?;
    lap("seeds");
    let max_distance = distance.iter().copied().fold(1e-9, f64::max);
    let cost = Zip::from(&membrane)
        .and(&distance)
        .map_collect(|&m, &d| m - params.distance_weight * d / max_distance);
    let labels = seeded_watershed(
        cost.view(),
        seeds.view(),
        Some(valid.view()),
        Separation::Adjacent,
    )?;
    lap("watershed");
    Ok(BaselineOutput {
        membrane,
        seeds,
        labels,
    })
}
