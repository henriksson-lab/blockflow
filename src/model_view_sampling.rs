// SPDX-License-Identifier: MIT
//! Bounded single-channel view materialization through the existing sampler.
//! No value interpolator, storage cache, or model runtime is implemented here.
use crate::{
    model_training::ImageSourceRevision,
    model_views::{CoordinateSystem, Grid, ModelView, OutputCore, OutputSemantics, VolumeGrid},
    sampling::{self, Sample, SampleSource, SamplingBudget, SamplingStats, SourceLayout},
    Error, Result,
};

/// Caller assertion binding this already-selected SampleSource to immutable
/// provenance. SampleSource has no independent provenance discovery API.
#[derive(Clone, Debug)]
pub struct SelectedSource {
    pub revision: ImageSourceRevision,
    pub channel_index: u32,
    /// Units/identity of SourceLayout physical coordinates, asserted by caller.
    pub layout_space: CoordinateSystem,
    pub stored_level_id: String,
    pub support: SourceSupport,
}
#[derive(Clone, Debug)]
pub enum SourceSupport {
    /// The source layout covers the selected level's full rectangular acquisition
    /// cell domain. Missing samples inside it still come from source validity.
    FullAcquisition,
    /// An integer, unresampled crop of the selected level, not a new acquisition.
    ExportedCrop { start_xyz: [usize; 3] },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MaterializedCoverage {
    Acquired,
    OutsideAcquisitionCells,
    UnsupportedInterpolationCentres,
    MaskedUnknown,
    UnexportedCrop,
}
/// Owned half-open region of the declared view; X/U is the fastest output axis.
#[derive(Clone, Debug)]
pub struct ViewRegion {
    pub start: Vec<usize>,
    pub shape: Vec<usize>,
}
#[derive(Clone, Copy, Debug)]
pub struct MaterializationBudget {
    /// Allocation accounting: owned values/statuses, point/result batches, and
    /// existing sampler workspace including source-declared caches/decoder scratch.
    /// Excludes small descriptors, allocator overhead and unrelated caller buffers.
    pub max_working_bytes: usize,
    pub batch_points: usize,
    /// Cumulative limits across every batch, not per-batch allowances.
    pub max_chunk_reads: usize,
    pub max_decoded_bytes: usize,
}
#[derive(Debug)]
pub struct MaterializedView {
    pub grid: Grid,
    /// Invalid values are NaN; use coverage, never interpret them as measured zero.
    pub values: Vec<f64>,
    pub coverage: Vec<MaterializedCoverage>,
    pub selection: SelectedSource,
    /// False: the supplied ModelView coverage payload is not opened or applied.
    pub declared_view_coverage_consumed: bool,
    pub sampling: SamplingStats,
    pub peak_planned_working_bytes: usize,
}
fn bad(s: &str) -> Error {
    Error::invalid(s)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| bad("view materialization byte/count overflow"))
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("view materialization byte/count overflow"))
}
fn count(s: &[usize]) -> Result<usize> {
    s.iter().try_fold(1, |a, b| mul(a, *b))
}
fn diagonal(grid: &VolumeGrid) -> Result<[f64; 3]> {
    grid.validate()?;
    let mut pitch = [0.; 3];
    for d in 0..3 {
        if grid.steps_xyz[d][d] <= 0. || (0..3).any(|j| j != d && grid.steps_xyz[d][j] != 0.) {
            return Err(bad(
                "selected SampleSource level must have positive diagonal calibration",
            ));
        }
        pitch[d] = grid.steps_xyz[d][d];
    }
    Ok(pitch)
}
fn validate_selection(
    view: &ModelView,
    selected: &SelectedSource,
    layout: &SourceLayout,
) -> Result<([usize; 3], [f64; 3])> {
    view.validate()?;
    layout.validate()?;
    if selected.revision != view.source
        || !selected
            .revision
            .channel_indices
            .contains(&selected.channel_index)
        || selected.stored_level_id != view.scale.stored_level_id
    {
        return Err(bad(
            "selected source revision/channel/time/level differs from view",
        ));
    }
    if view.extraction.operator != "linear"
        || view
            .scale
            .resampling
            .as_ref()
            .is_some_and(|r| r.operator != "linear")
    {
        return Err(bad(
            "view materializer supports direct linear sampling only",
        ));
    }
    if view.scale.actual_grid != view.scale.stored_grid {
        return Err(bad("resampled resolved source grid not implemented: supply a genuine selected-level source"));
    }
    let full = &view.scale.stored_grid;
    if selected.layout_space != full.space {
        return Err(bad(
            "source layout coordinate-space/units differ from selected level",
        ));
    }
    let pitch = diagonal(full)?;
    let start = match selected.support {
        SourceSupport::FullAcquisition => [0; 3],
        SourceSupport::ExportedCrop { start_xyz } => start_xyz,
    };
    for d in 0..3 {
        let n = layout.shape_zyx[2 - d];
        if start[d]
            .checked_add(n)
            .is_none_or(|e| e > full.shape_xyz[d])
            || matches!(selected.support, SourceSupport::FullAcquisition) && n != full.shape_xyz[d]
            || layout.spacing_xyz[d] != pitch[d]
            || layout.origin_xyz[d] != full.origin_xyz[d] + start[d] as f64 * pitch[d]
        {
            return Err(bad(
                "source layout is not the declared exact calibrated level/crop",
            ));
        }
    }
    Ok((start, pitch))
}
fn core(view: &ModelView, region: Option<ViewRegion>) -> Result<Grid> {
    let shape = view.grid.shape();
    let region = region.unwrap_or(ViewRegion {
        start: vec![0; shape.len()],
        shape,
    });
    OutputCore {
        domain: view.grid.clone(),
        start: region.start,
        shape: region.shape,
        semantics: OutputSemantics::Scalar {
            unit: "source_numeric_value".into(),
            signed: true,
        },
    }
    .grid()
}
fn physical(grid: &Grid, index: &[usize], space: &CoordinateSystem) -> Result<[f64; 3]> {
    // Direct affine evaluation after one validated descriptor; no per-point grid
    // inversion, value interpolation or new cache. Axis zero is fastest.
    let (origin, steps) = match grid {
        Grid::Volume(g) => (g.origin_xyz, g.steps_xyz),
        Grid::Plane(g) => (g.origin_xyz, [g.column_step_xyz, g.row_step_xyz, [0.; 3]]),
    };
    let mut p = origin;
    for (axis, step) in steps.iter().take(index.len()).enumerate() {
        for d in 0..3 {
            p[d] += index[axis] as f64 * step[d];
        }
    }
    if p.iter().any(|x| !x.is_finite()) {
        return Err(bad("view physical coordinate overflow"));
    }
    if grid.space().id != space.id {
        return Err(bad("view/source coordinate-space mismatch"));
    }
    for x in &mut p {
        *x = grid.space().unit.convert(*x, space.unit)?;
    }
    Ok(p)
}
fn classify(
    p: [f64; 3],
    full: &VolumeGrid,
    pitch: [f64; 3],
    layout: &SourceLayout,
) -> Result<Option<MaterializedCoverage>> {
    let mut full_q = [0.; 3];
    for d in 0..3 {
        let q = (p[d] - full.origin_xyz[d]) / pitch[d];
        if !q.is_finite() || q < -1. || q > full.shape_xyz[d] as f64 {
            return Ok(Some(MaterializedCoverage::OutsideAcquisitionCells));
        }
        full_q[d] =
            sampling::snap_sample_index(q, (p[d].abs() + full.origin_xyz[d].abs()) / pitch[d])?;
    }
    // Acquisition cell support is half-open, unlike centre interpolation support.
    if (0..3).any(|d| full_q[d] < -0.5 || full_q[d] >= full.shape_xyz[d] as f64 - 0.5) {
        return Ok(Some(MaterializedCoverage::OutsideAcquisitionCells));
    }
    if (0..3).any(|d| full_q[d] < 0. || full_q[d] > (full.shape_xyz[d] - 1) as f64) {
        return Ok(Some(MaterializedCoverage::UnsupportedInterpolationCentres));
    }
    for d in 0..3 {
        let q = (p[d] - layout.origin_xyz[d]) / pitch[d];
        let q =
            sampling::snap_sample_index(q, (p[d].abs() + layout.origin_xyz[d].abs()) / pitch[d])?;
        if q < 0. || q > (layout.shape_zyx[2 - d] - 1) as f64 {
            return Ok(Some(MaterializedCoverage::UnexportedCrop));
        }
    }
    Ok(None)
}
/// Materialize exactly one declared selected channel/time. Multi-channel callers
/// loop explicit selections. Values are sampled directly from the stored source
/// at final view centres. A resampled resolved source grid is explicitly not
/// implemented: actual_grid must equal stored_grid, including PhysicalPitch
/// requests resolving to that genuine level. No hidden composed resampling.
/// `linear` extraction records are required; no normalization.
/// Declared view coverage arrays are not silently opened as another source mask;
/// observed coverage comes from support and SampleSource validity.
/// On error no partial output is returned. IO errors are never missing data.
pub fn materialize(
    source: &mut impl SampleSource,
    view: &ModelView,
    selection: SelectedSource,
    region: Option<ViewRegion>,
    budget: MaterializationBudget,
) -> Result<MaterializedView> {
    let layout = source.layout().clone();
    let (_, pitch) = validate_selection(view, &selection, &layout)?;
    let grid = core(view, region)?;
    let shape = grid.shape();
    let n = count(&shape)?;
    if budget.batch_points == 0 {
        return Err(bad("positive materialization batch size required"));
    }
    let batch = budget.batch_points.min(n);
    let owned = mul(
        n,
        add(
            std::mem::size_of::<f64>(),
            std::mem::size_of::<MaterializedCoverage>(),
        )?,
    )?;
    let buffers = mul(
        batch,
        add(
            std::mem::size_of::<[f64; 3]>(),
            std::mem::size_of::<Sample>(),
        )?,
    )?;
    let sampler = sampling::sampling_working_bytes(&layout, batch)?;
    let peak = add(add(owned, buffers)?, sampler)?;
    if peak > budget.max_working_bytes {
        return Err(bad("view_materialization_memory_budget_exceeded"));
    }
    let mut values = vec![f64::NAN; n];
    let mut coverage = vec![MaterializedCoverage::MaskedUnknown; n];
    let mut points = Vec::with_capacity(batch);
    let mut results = vec![Sample::default(); batch];
    let mut stats = SamplingStats::default();
    for begin in (0..n).step_by(batch) {
        let len = batch.min(n - begin);
        points.clear();
        for flat in begin..begin + len {
            let mut rest = flat;
            let mut index = [0; 3];
            for d in 0..shape.len() {
                index[d] = rest % shape[d];
                rest /= shape[d];
            }
            points.push(physical(
                &grid,
                &index[..shape.len()],
                &view.scale.stored_grid.space,
            )?);
        }
        let s = sampling::sample_points(
            source,
            &points,
            &mut results[..len],
            SamplingBudget {
                max_working_bytes: sampler,
                max_chunk_reads: budget.max_chunk_reads.saturating_sub(stats.chunk_reads),
                max_decoded_bytes: budget.max_decoded_bytes.saturating_sub(stats.decoded_bytes),
            },
        )?;
        stats.requested_points = add(stats.requested_points, s.requested_points)?;
        stats.outside_points = add(stats.outside_points, s.outside_points)?;
        stats.invalid_points = add(stats.invalid_points, s.invalid_points)?;
        stats.invalid_gradients = add(stats.invalid_gradients, s.invalid_gradients)?;
        stats.chunk_reads = add(stats.chunk_reads, s.chunk_reads)?;
        stats.decoded_bytes = add(stats.decoded_bytes, s.decoded_bytes)?;
        stats.peak_planned_working_bytes = stats
            .peak_planned_working_bytes
            .max(s.peak_planned_working_bytes);
        for j in 0..len {
            let status = classify(points[j], &view.scale.stored_grid, pitch, &layout)?;
            coverage[begin + j] = match status {
                Some(s) => s,
                None if results[j].valid => {
                    values[begin + j] = results[j].value;
                    MaterializedCoverage::Acquired
                }
                None => MaterializedCoverage::MaskedUnknown,
            };
        }
    }
    Ok(MaterializedView {
        grid,
        values,
        coverage,
        selection,
        declared_view_coverage_consumed: false,
        sampling: stats,
        peak_planned_working_bytes: peak,
    })
}
