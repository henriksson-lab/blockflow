//! Region-graph energy (PLAN.md 4a): supervoxels -> RAG -> partition.
//!
//! All machinery is blockflow's (`ops::rag`, `ops::agglomerate`). This file
//! chooses which face statistic stands for "probability of a real boundary"
//! and how that becomes a signed edge weight.

use blockflow::ops::agglomerate::{
    boundary_costs, gasp, multicut, mutex_watershed_signed, relabel_volume, KlOptions, Linkage,
};
use blockflow::ops::rag::{rag, Rag, RagOptions};
use blockflow::Result;
use ndarray::{Array3, ArrayView3};
use serde::{Deserialize, Serialize};

/// Which statistic of the membrane map over a shared face is the boundary
/// probability of that edge.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum EdgeFeature {
    Mean,
    /// A quantile of the face histogram, e.g. 0.5. A low quantile is robust
    /// to a few bright (membrane-like) voxels on a false face — an organelle
    /// touching the face — at the price of trusting gaps in real membranes.
    Quantile(f64),
    Max,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum Partitioner {
    /// GASP with average linkage on `0.5 - p` weights, stopping at
    /// `threshold` (0 = stop when the average edge says "boundary").
    GaspAverage { threshold: f64 },
    /// Multicut with costs `log((1-p)/p) + log((1-beta)/beta)`, face-area
    /// weighted, solved by GAEC then Kernighan–Lin.
    Multicut { beta: f64, rounds: usize },
    /// Mutex watershed on the same signed costs as `Multicut`.
    MutexWatershed { beta: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AggloParams {
    pub spacing: [f64; 3],
    pub feature: EdgeFeature,
    pub bins: usize,
    pub partitioner: Partitioner,
    /// Added to the boundary probability in proportion to the difference of
    /// the two regions' mean raw intensity (normalised to [0, 1]): cells of
    /// different cytoplasm density are less likely to be one cell.
    pub appearance_weight: f64,
    /// A trained edge forest (`edge_rf::save`); when set it supplies the
    /// boundary probabilities instead of `feature`.
    #[serde(default)]
    pub edge_forest: Option<String>,
}

impl AggloParams {
    /// Face-histogram bins the RAG must keep: `bins` when a quantile is read
    /// (the quantile feature, or the edge forest's features), otherwise none —
    /// at ~2e7 edges a 64-bin histogram is 5 GB nobody reads.
    pub fn histogram_bins(&self) -> usize {
        match (self.feature, &self.edge_forest) {
            (EdgeFeature::Quantile(_), _) | (_, Some(_)) => self.bins,
            _ => 0,
        }
    }

    pub fn em_start() -> Self {
        Self {
            spacing: crate::SPACING,
            feature: EdgeFeature::Mean,
            bins: 64,
            partitioner: Partitioner::Multicut {
                beta: 0.5,
                rounds: 5,
            },
            appearance_weight: 0.0,
            edge_forest: None,
        }
    }
}

/// Boundary probability per edge, in the RAG's edge index order.
pub fn edge_probabilities(graph_rag: &Rag, params: &AggloParams) -> Vec<f64> {
    (0..graph_rag.edge_count())
        .map(|i| {
            let ((a, b), stats) = graph_rag.edge(i);
            let p = match params.feature {
                EdgeFeature::Mean => stats.mean(),
                EdgeFeature::Quantile(q) => graph_rag.quantile(i, q),
                EdgeFeature::Max => stats.max,
            };
            let appearance = match (graph_rag.node(a), graph_rag.node(b)) {
                (Some(na), Some(nb)) if params.appearance_weight > 0.0 => {
                    params.appearance_weight * (na.mean() - nb.mean()).abs()
                }
                _ => 0.0,
            };
            (p + appearance).clamp(1e-4, 1.0 - 1e-4)
        })
        .collect()
}

/// The region adjacency graph the partitioners and the edge forest see, with
/// `bins` face-histogram bins (`AggloParams::histogram_bins` for partitioning;
/// the edge forest's training needs them whatever the feature).
pub fn build_rag(
    supervoxels: ArrayView3<'_, u32>,
    membrane: ArrayView3<'_, f64>,
    intensity: Option<ArrayView3<'_, f64>>,
    params: &AggloParams,
    bins: usize,
) -> Result<Rag> {
    let options = RagOptions::new(params.spacing, bins, (0.0, 1.0));
    rag(supervoxels, membrane, intensity, &options)
}

/// Partition an already built graph: the graph's labels, and one cluster id
/// per label. Shared by the in-memory pipeline and the out-of-core run.
pub fn partition(graph_rag: &Rag, params: &AggloParams) -> Result<(Vec<u32>, Vec<u32>)> {
    // `Rag::graph` emits edges in `Rag::sorted` order; carry probability and
    // area through the same closure so they stay aligned with the edges.
    let by_index = match &params.edge_forest {
        Some(path) => {
            let forest = crate::edge_rf::load(std::path::Path::new(path))?;
            crate::edge_rf::probabilities(graph_rag, &forest)?
                .into_iter()
                .map(|p| p.clamp(1e-4, 1.0 - 1e-4))
                .collect()
        }
        None => edge_probabilities(graph_rag, params),
    };
    let graph = graph_rag.graph(|_, i| by_index[i]);
    let probabilities: Vec<f64> = graph.edges.iter().map(|&(_, _, p)| p).collect();
    let areas: Vec<f64> = graph_rag
        .sorted()
        .into_iter()
        .map(|i| graph_rag.edge(i).1.area)
        .collect();
    let n = graph.labels.len();
    let signed = |costs: &[f64]| -> Vec<(usize, usize, f64)> {
        graph
            .edges
            .iter()
            .zip(costs)
            .map(|(&(u, v, _), &c)| (u, v, c))
            .collect()
    };
    let clusters = match params.partitioner {
        Partitioner::GaspAverage { threshold } => {
            let weights: Vec<f64> = probabilities.iter().map(|p| 0.5 - p).collect();
            gasp(
                n,
                &signed(&weights),
                Some(&areas),
                Linkage::Average,
                threshold,
            )
        }
        Partitioner::Multicut { beta, rounds } => {
            let edges = signed(&boundary_costs(&probabilities, Some(&areas), beta));
            multicut(n, &edges, KlOptions::new(rounds, 1e-9, 2))
        }
        Partitioner::MutexWatershed { beta } => mutex_watershed_signed(
            n,
            &signed(&boundary_costs(&probabilities, Some(&areas), beta)),
        ),
    };
    Ok((graph.labels, clusters))
}

/// Partition supervoxels. `membrane` in [0, 1]; `intensity` (optional) is the
/// normalised raw used by the appearance term.
pub fn agglomerate(
    supervoxels: ArrayView3<'_, u32>,
    membrane: ArrayView3<'_, f64>,
    intensity: Option<ArrayView3<'_, f64>>,
    params: &AggloParams,
) -> Result<Array3<u32>> {
    let graph_rag = build_rag(
        supervoxels,
        membrane,
        intensity,
        params,
        params.histogram_bins(),
    )?;
    let (labels, clusters) = partition(&graph_rag, params)?;
    relabel_volume(supervoxels, &labels, &clusters)
}
