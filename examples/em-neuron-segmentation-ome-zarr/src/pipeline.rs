//! The whole in-memory pipeline on a crop: preprocess -> membrane map ->
//! over-segmentation -> region-graph agglomeration -> lattice refinement.

use std::time::Instant;

use blockflow::ops::tiled_watershed::{tiled_watershed, TiledWatershedConfig};
use blockflow::ops::{seeded_watershed, Separation};
use blockflow::Result;
use ndarray::{Array3, ArrayView3, Zip};
use serde::{Deserialize, Serialize};

use crate::agglo::{agglomerate, AggloParams};
use crate::baseline::{distance_seeds, BaselineParams};
use crate::membrane::{membrane_map, preprocess, MembraneParams, PreprocessParams};
use crate::refine::{refine, RefineParams};

/// Over-segmentation parameters (seeds from the distance to membrane).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OversegParams {
    pub spacing: [f64; 3],
    /// Membrane values below this are interior when seeding.
    pub threshold: f64,
    /// h-maxima height on the distance map; 0 = plain regional maxima.
    pub h: f64,
    pub min_seed_distance: f64,
    pub distance_weight: f64,
    /// Seed source: `false` = maxima of the distance to thresholded membrane
    /// (misses processes thinner than the smoothed membrane); `true` =
    /// regional minima of the membrane map below `threshold`, which seeds every
    /// basin however thin.
    #[serde(default)]
    pub minima_seeds: bool,
    /// Smoothing of the membrane map before taking minima (voxels per axis).
    #[serde(default)]
    pub minima_sigma: [f64; 3],
    /// Flood per fixed tile and halo (blockflow `ops::tiled_watershed`)
    /// instead of over the whole volume: what lets the full run stay out of
    /// core. Needs `minima_seeds`.
    #[serde(default)]
    pub tiles: Option<TileParams>,
}

/// Tile and halo, `[z, y, x]` voxels.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TileParams {
    pub tile: [usize; 3],
    pub halo: [usize; 3],
}

impl TileParams {
    pub fn config(&self, threshold: f64) -> Result<TiledWatershedConfig> {
        Ok(TiledWatershedConfig::new(self.tile, self.halo)?.with_seed_below(threshold))
    }
}

impl OversegParams {
    pub fn em_start() -> Self {
        Self {
            spacing: crate::SPACING,
            threshold: 0.4,
            h: 0.0,
            min_seed_distance: 1.0,
            distance_weight: 0.3,
            minima_seeds: true,
            minima_sigma: [0.5, 1.0, 1.0],
            tiles: None,
        }
    }

    fn as_baseline(&self) -> BaselineParams {
        BaselineParams {
            spacing: self.spacing,
            threshold: self.threshold,
            h: self.h,
            min_seed_distance: self.min_seed_distance,
            distance_weight: self.distance_weight,
            ..BaselineParams::em_start()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineParams {
    pub preprocess: PreprocessParams,
    pub membrane: MembraneParams,
    pub overseg: OversegParams,
    /// `None` stops after the over-segmentation.
    pub agglo: Option<AggloParams>,
    /// `None` skips the lattice refinement.
    pub refine: Option<RefineParams>,
}

impl PipelineParams {
    pub fn em_start() -> Self {
        Self {
            preprocess: PreprocessParams::em_start(),
            membrane: MembraneParams::em_start(),
            overseg: OversegParams::em_start(),
            agglo: Some(AggloParams::em_start()),
            refine: Some(RefineParams::em_start()),
        }
    }
}

pub struct PipelineOutput {
    pub values: Array3<f64>,
    pub valid: Array3<bool>,
    pub membrane: Array3<f64>,
    pub supervoxels: Array3<u32>,
    pub agglomerated: Option<Array3<u32>>,
    pub labels: Array3<u32>,
    pub timings: Vec<(&'static str, f64)>,
}

pub fn oversegment(
    membrane: ArrayView3<'_, f64>,
    valid: ArrayView3<'_, bool>,
    params: &OversegParams,
) -> Result<Array3<u32>> {
    if params.tiles.is_some() {
        if !params.minima_seeds {
            return Err(blockflow::Error::invalid(
                "overseg: tiles need minima_seeds",
            ));
        }
    }
    let interior = Zip::from(membrane)
        .and(valid)
        .map_collect(|&m, &keep| keep && m < params.threshold);
    let (distance, mut seeds) = distance_seeds(interior.view(), &params.as_baseline())?;
    if params.minima_seeds {
        let smoothed = crate::baseline::smooth(membrane, params.minima_sigma)?;
        let negated = smoothed.mapv(|v| -v);
        let minima = blockflow::ops::regional_maxima(negated.view())?;
        let keep = Zip::from(&minima)
            .and(&smoothed)
            .and(valid)
            .map_collect(|&peak, &m, &ok| peak && ok && m < params.threshold);
        let shape = [keep.shape()[0], keep.shape()[1], keep.shape()[2]];
        blockflow::ops::components::label_members_into(shape, |at| keep[at], seeds.view_mut())?;
        if let Some(tiles) = &params.tiles {
            let max_distance = distance.iter().copied().fold(1e-9, f64::max);
            let cost = Zip::from(membrane)
                .and(&distance)
                .map_collect(|&m, &d| m - params.distance_weight * d / max_distance);
            let config = tiles.config(params.threshold)?;
            return tiled_watershed(
                cost.view(),
                Some(smoothed.view()),
                Some(seeds.view()),
                Some(valid),
                &config,
            );
        }
    }
    let max_distance = distance.iter().copied().fold(1e-9, f64::max);
    let cost = Zip::from(membrane)
        .and(&distance)
        .map_collect(|&m, &d| m - params.distance_weight * d / max_distance);
    seeded_watershed(cost.view(), seeds.view(), Some(valid), Separation::Adjacent)
}

/// Run what the stages after the membrane map need, given a membrane map.
pub fn segment_from_membrane(
    values: ArrayView3<'_, f64>,
    valid: ArrayView3<'_, bool>,
    membrane: ArrayView3<'_, f64>,
    params: &PipelineParams,
    timings: &mut Vec<(&'static str, f64)>,
) -> Result<(Array3<u32>, Option<Array3<u32>>, Array3<u32>)> {
    let clock = Instant::now();
    let supervoxels = oversegment(membrane, valid, &params.overseg)?;
    timings.push(("overseg", clock.elapsed().as_secs_f64()));
    let agglomerated = match &params.agglo {
        Some(agglo) => Some(agglomerate(
            supervoxels.view(),
            membrane,
            Some(values),
            agglo,
        )?),
        None => None,
    };
    timings.push(("agglo", clock.elapsed().as_secs_f64()));
    let base = agglomerated.as_ref().unwrap_or(&supervoxels);
    let labels = match &params.refine {
        Some(refine_params) => {
            let appearance = crate::baseline::smooth(values, [0.5, 1.0, 1.0])?;
            refine(
                base.view(),
                membrane,
                Some(appearance.view()),
                refine_params,
            )?
            .0
        }
        None => base.clone(),
    };
    timings.push(("refine", clock.elapsed().as_secs_f64()));
    Ok((supervoxels, agglomerated, labels))
}

pub fn run_pipeline(raw: ArrayView3<'_, u16>, params: &PipelineParams) -> Result<PipelineOutput> {
    let clock = Instant::now();
    let mut timings = Vec::new();
    let (values, valid) = preprocess(raw, &params.preprocess)?;
    timings.push(("preprocess", clock.elapsed().as_secs_f64()));
    let membrane = membrane_map(values.view(), valid.view(), &params.membrane)?;
    timings.push(("membrane", clock.elapsed().as_secs_f64()));
    let (supervoxels, agglomerated, labels) = segment_from_membrane(
        values.view(),
        valid.view(),
        membrane.view(),
        params,
        &mut timings,
    )?;
    Ok(PipelineOutput {
        values,
        valid,
        membrane,
        supervoxels,
        agglomerated,
        labels,
        timings,
    })
}
