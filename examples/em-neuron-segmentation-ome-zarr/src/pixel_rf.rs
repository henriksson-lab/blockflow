//! Membrane probability from blockflow's pixel classifier (PLAN.md 3b): the
//! Labkit feature stack and random forest (`ops::features`, `ops::classify`,
//! `forest`), trained on synthetic volumes whose truth boundaries are known.
//!
//! Classes: 1 = membrane (truth label boundaries, both sides, plus
//! extracellular space), 2 = interior (at least `interior_distance` from any
//! boundary). Everything in between is left unlabelled so the forest is not
//! asked to place the boundary to the voxel. Training voxels are subsampled by
//! a deterministic hash.

use std::sync::Arc;

use blockflow::forest::{Forest, Samples, TrainingSpec};
use blockflow::op::Anchor;
use blockflow::ops::classify::{gather_samples, predict_workflow, Prediction};
use blockflow::ops::distance::DistanceParams;
use blockflow::ops::distance_transform;
use blockflow::ops::features::FeatureStack;
use blockflow::{Dtype, Error, Result, Voxels};
use ndarray::{Array3, ArrayView3};

pub const MEMBRANE: u32 = 1;
pub const INTERIOR: u32 = 2;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ForestTraining {
    pub sigmas: Vec<f64>,
    pub interior_distance: f64,
    /// Fraction of eligible voxels kept per class.
    pub keep: [f64; 2],
    pub trees: usize,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub seed: u64,
    /// Truth label 0 is "unannotated" (public data) rather than extracellular
    /// space (synthetic): such voxels get no class.
    #[serde(default)]
    pub zero_is_unlabelled: bool,
    /// Voxel spacing (z, y, x) the feature scales are in. Models saved before
    /// this field existed were trained isotropic, hence the default.
    #[serde(default = "isotropic")]
    pub spacing: [f64; 3],
}

fn isotropic() -> [f64; 3] {
    [1.0; 3]
}

impl ForestTraining {
    pub fn em_start() -> Self {
        Self {
            sigmas: vec![0.7, 1.0, 1.6, 3.5],
            interior_distance: 3.0,
            keep: [0.03, 0.01],
            trees: 64,
            max_depth: 18,
            min_samples_leaf: 5,
            seed: 7,
            zero_is_unlabelled: false,
            spacing: crate::SPACING,
        }
    }

    pub fn stack(&self) -> Result<FeatureStack> {
        FeatureStack::labkit(&self.sigmas)?.with_spacing(self.spacing)
    }
}

fn keep(seed: u64, index: usize, fraction: f64) -> bool {
    let mut x = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x as f64 / u64::MAX as f64) < fraction
}

/// Sparse class labels from a dense truth labelling.
pub fn training_labels(truth: ArrayView3<'_, u32>, params: &ForestTraining) -> Result<Array3<u32>> {
    let (nz, ny, nx) = truth.dim();
    let boundary = Array3::from_shape_fn((nz, ny, nx), |(z, y, x)| {
        let l = truth[[z, y, x]];
        if l == 0 {
            return true;
        }
        let differs = |zz: usize, yy: usize, xx: usize| truth[[zz, yy, xx]] != l;
        (x + 1 < nx && differs(z, y, x + 1))
            || (x > 0 && differs(z, y, x - 1))
            || (y + 1 < ny && differs(z, y + 1, x))
            || (y > 0 && differs(z, y - 1, x))
            || (z + 1 < nz && differs(z + 1, y, x))
            || (z > 0 && differs(z - 1, y, x))
    });
    let off_boundary = boundary.mapv(|b| !b);
    let distance = distance_transform(
        off_boundary.view(),
        &DistanceParams::default().with_sampling(crate::SPACING),
    )?;
    let mut labels = Array3::<u32>::zeros((nz, ny, nx));
    for (index, ((slot, &b), &d)) in labels.iter_mut().zip(&boundary).zip(&distance).enumerate() {
        if params.zero_is_unlabelled && truth.as_slice().map_or(false, |t| t[index] == 0) {
            continue;
        }
        if b && keep(params.seed, index, params.keep[0]) {
            *slot = MEMBRANE;
        } else if d >= params.interior_distance && keep(params.seed ^ 1, index, params.keep[1]) {
            *slot = INTERIOR;
        }
    }
    Ok(labels)
}

/// Train on preprocessed volumes paired with their dense truth.
pub fn train(volumes: &[(Array3<f64>, Array3<u32>)], params: &ForestTraining) -> Result<Forest> {
    let stack = params.stack()?;
    let mut features = Vec::new();
    let mut labels = Vec::new();
    let mut channels = Vec::new();
    for (values, truth) in volumes {
        let classes = training_labels(truth.view(), params)?;
        let (samples, _map) = gather_samples(
            &stack,
            &Voxels::from(values.clone()),
            &Voxels::from(classes),
            0,
        )?;
        channels = samples.channels().to_vec();
        for row in 0..samples.rows() {
            features.extend_from_slice(samples.row(row));
        }
        // gather_samples remaps classes to 0..n in ascending label order:
        // MEMBRANE -> 0, INTERIOR -> 1.
        labels.extend_from_slice(samples.labels());
    }
    let samples = Samples::new(features, labels, channels)?;
    Forest::train(
        &samples,
        &TrainingSpec {
            trees: params.trees,
            max_depth: params.max_depth,
            min_samples_leaf: params.min_samples_leaf,
            seed: params.seed,
            ..TrainingSpec::default()
        },
    )
}

/// Membrane probability in [0, 1] (class 0 = MEMBRANE after remapping).
///
/// The chain is evaluated on z-slabs in parallel, each read with the feature
/// stack's own reach as halo and anchored at its offset, which is exactly the
/// contract blockflow's block executor relies on; the cores are stitched.
pub fn predict(
    values: ArrayView3<'_, f64>,
    forest: Arc<Forest>,
    params: &ForestTraining,
) -> Result<Array3<f64>> {
    use rayon::prelude::*;
    let stack = params.stack()?;
    let chain = predict_workflow(&stack, forest, Prediction::Probability { class: 0 })?;
    let shape = [values.shape()[0], values.shape()[1], values.shape()[2]];
    let reach = stack.reach(shape)?;
    let slab = 4usize;
    let starts: Vec<usize> = (0..shape[0]).step_by(slab).collect();
    let pieces: Vec<Result<(usize, Array3<f64>)>> = starts
        .par_iter()
        .map(|&z0| {
            let z1 = (z0 + slab).min(shape[0]);
            let lo = z0.saturating_sub(reach[0]);
            let hi = (z1 + reach[0]).min(shape[0]);
            let input = Voxels::from(values.slice(ndarray::s![lo..hi, .., ..]).to_owned());
            let mut out = Voxels::zeros(Dtype::F64, [hi - lo, shape[1], shape[2]])?;
            let anchor = Anchor {
                offset: [lo, 0, 0],
                volume: shape,
            };
            chain.apply(&input, &mut out, &anchor)?;
            let core = out
                .view::<f64>()?
                .slice(ndarray::s![z0 - lo..z1 - lo, .., ..])
                .to_owned();
            Ok((z0, core))
        })
        .collect();
    let mut result = Array3::zeros(values.raw_dim());
    for piece in pieces {
        let (z0, core) = piece?;
        let z1 = z0 + core.shape()[0];
        result.slice_mut(ndarray::s![z0..z1, .., ..]).assign(&core);
    }
    Ok(result)
}

/// Stored form: the training parameters as JSON, then the forest bytes.
pub fn save(path: &std::path::Path, forest: &Forest, params: &ForestTraining) -> Result<()> {
    let header = serde_json::to_vec(params).map_err(Error::backend)?;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&forest.to_bytes());
    std::fs::write(path, bytes).map_err(Error::backend)
}

pub fn load(path: &std::path::Path) -> Result<(Forest, ForestTraining)> {
    let bytes = std::fs::read(path).map_err(Error::backend)?;
    if bytes.len() < 8 {
        return Err(Error::invalid("forest file truncated"));
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    let header = bytes
        .get(8..8 + n)
        .ok_or_else(|| Error::invalid("forest file truncated"))?;
    let params: ForestTraining = serde_json::from_slice(header).map_err(Error::backend)?;
    Ok((Forest::from_bytes(&bytes[8 + n..])?, params))
}
