//! Learned edge probabilities for the region-graph energy (GALA-style,
//! Nunez-Iglesias et al. 2013): a blockflow `Forest` over per-edge statistics
//! of the RAG, trained on synthetic volumes where the true partition is known.
//! The forest replaces the hand-picked face statistic in `agglo` as the
//! probability that an edge is a real cell boundary.

use std::collections::HashMap;

use blockflow::forest::{Forest, Samples, TrainingSpec};
use blockflow::ops::rag::Rag;
use blockflow::segmentation_metrics::{Contingency, ContingencyOptions};
use blockflow::{Error, Result};
use ndarray::ArrayView3;

pub const CHANNELS: [&str; 16] = [
    "mean",
    "std",
    "min",
    "max",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "log_area",
    "log_size_small",
    "log_size_large",
    "appearance_diff",
    "z_fraction",
    "bridged_fraction",
    "contrast",
];

/// Features of edge `i` of `rag` (index order of the RAG).
pub fn edge_features(rag: &Rag, i: usize) -> [f64; 16] {
    let ((a, b), e) = rag.edge(i);
    let na = rag.node(a).copied().unwrap_or_default();
    let nb = rag.node(b).copied().unwrap_or_default();
    let (small, large) = if na.voxels <= nb.voxels {
        (na, nb)
    } else {
        (nb, na)
    };
    let faces = e.faces.max(1) as f64;
    let appearance = if na.voxels > 0 && nb.voxels > 0 {
        (na.mean() - nb.mean()).abs()
    } else {
        0.0
    };
    let q = |p| rag.quantile(i, p);
    [
        e.mean(),
        e.std(),
        e.min,
        e.max,
        q(0.1),
        q(0.25),
        q(0.5),
        q(0.75),
        q(0.9),
        (1.0 + e.area).ln(),
        (1.0 + small.voxels as f64).ln(),
        (1.0 + large.voxels as f64).ln(),
        appearance,
        e.axis_faces[0] as f64 / faces,
        e.bridged as f64 / faces,
        q(0.5) - 0.5 * (na.mean() + nb.mean()).min(1.0),
    ]
}

/// The majority truth label of every supervoxel (0 if it is mostly 0), from
/// blockflow's contingency table.
pub fn majority_truth(
    supervoxels: ArrayView3<'_, u32>,
    truth: ArrayView3<'_, u32>,
) -> Result<HashMap<u32, u32>> {
    let table = Contingency::from_volumes(truth, supervoxels, ContingencyOptions::all_objects())?;
    let mut best: HashMap<u32, (u32, u64)> = HashMap::new();
    for ((t, s), n) in table.pairs() {
        if s == 0 {
            continue;
        }
        let slot = best.entry(s).or_insert((t, 0));
        if n > slot.1 || (n == slot.1 && t < slot.0) {
            *slot = (t, n);
        }
    }
    Ok(best.into_iter().map(|(s, (t, _))| (s, t)).collect())
}

/// Training rows from one volume: class 0 = boundary (different truth
/// cells, or either side mostly extracellular), class 1 = same cell.
pub fn training_rows(
    rag: &Rag,
    supervoxels: ArrayView3<'_, u32>,
    truth: ArrayView3<'_, u32>,
    features: &mut Vec<f64>,
    labels: &mut Vec<u32>,
    zero_is_unlabelled: bool,
) -> Result<()> {
    let majority = majority_truth(supervoxels, truth)?;
    for i in 0..rag.edge_count() {
        let ((a, b), _) = rag.edge(i);
        let (ta, tb) = (
            majority.get(&a).copied().unwrap_or(0),
            majority.get(&b).copied().unwrap_or(0),
        );
        if zero_is_unlabelled && (ta == 0 || tb == 0) {
            continue;
        }
        let same = ta != 0 && ta == tb;
        features.extend_from_slice(&edge_features(rag, i));
        labels.push(u32::from(same));
    }
    Ok(())
}

pub fn train(features: Vec<f64>, labels: Vec<u32>, trees: usize, seed: u64) -> Result<Forest> {
    let samples = Samples::new(
        features,
        labels,
        CHANNELS.iter().map(|c| c.to_string()).collect(),
    )?;
    Forest::train(
        &samples,
        &TrainingSpec {
            trees,
            max_depth: 20,
            min_samples_leaf: 3,
            seed,
            ..TrainingSpec::default()
        },
    )
}

/// Boundary probability per RAG edge (index order): `1 - P(same cell)`.
pub fn probabilities(rag: &Rag, forest: &Forest) -> Result<Vec<f64>> {
    if forest.channels().len() != CHANNELS.len() {
        return Err(Error::invalid(
            "edge forest trained on a different feature set",
        ));
    }
    let mut scratch = vec![0f32; forest.classes()];
    Ok((0..rag.edge_count())
        .map(|i| {
            let f = edge_features(rag, i);
            1.0 - forest.probability(&f, 1, &mut scratch)
        })
        .collect())
}

pub fn save(path: &std::path::Path, forest: &Forest) -> Result<()> {
    std::fs::write(path, forest.to_bytes()).map_err(Error::backend)
}

pub fn load(path: &std::path::Path) -> Result<Forest> {
    Forest::from_bytes(&std::fs::read(path).map_err(Error::backend)?)
}
