//! The full-volume, out-of-core form of [`crate::pipeline::run_pipeline`], as
//! blockflow phases over Zarr arrays (PLAN.md success criterion 4).
//!
//! Stages, each a blockflow plan (`PlanBuilder` + `execute_phases`) over a
//! `ZarrEnvironment` whose images live on disk, with the global reductions
//! that sit between them streamed in z-slabs:
//!
//! | stage | what | how |
//! |---|---|---|
//! | `stats` | per-plane percentiles | [`slice_statistics`] per z-slab (exact: a plane's statistic needs only that plane) |
//! | `shifts` | slice-to-slice translation | [`estimate_pairwise_shifts`] per slab with one overlapping plane, then accumulate + detrend over the stack (exact) |
//! | `normalise` | `values` = shift(normalise(raw)), NaN outside | [`SliceNormaliseOp`] then [`SliceShiftOp`] in one pixel phase |
//! | `sheet` | dark-sheet Hessian response | [`RidgeFilterOp`] + [`PlateResponse`] (Valley) |
//! | `sheet-percentile` | the global percentile the sheet is divided by | streamed lattice sample, the same one [`crate::sample`] draws in memory (exact) |
//! | `membrane` | blend with darkness, smooth, forest blend, clamp | one pixel phase: `Chain::parallel` combines, [`SmoothOp`], [`predict_workflow`] |
//! | `seeds` | regional minima of the smoothed membrane under threshold -> global labels | [`regional::append_to`] then `LabelComponentsOp` + `RelabelComponentsOp` (global row-major numbering, the same as `label_members_into`) |
//! | `distance` | distance to the thresholded membrane | `distance::append_to` (three sweep phases + finish) |
//! | `watershed` | flood `m - w d / max d` from the seeds within the valid mask | [`ScalableWatershedOp`] on a whole-volume grid |
//! | `rag` | region graph | `append_rag_phases` + `collect_rag`, partition in memory exactly as `agglo.rs` |
//! | `relabel` | supervoxels -> clusters | `append_relabel_phase` |
//! | `refine` | label-energy sweeps | `append_label_energy_phases`, one plan per sweep with the means table refreshed between them by a streamed reduction (exact) |
//!
//! Deviations from the in-memory pipeline (documented, all small):
//! * the watershed is `ScalableWatershedOp`, which uses the exact
//!   scikit-image flood per mask component whose bounding box is below
//!   `exact_max_bbox` and a blockwise minimax flood above; the in-memory
//!   pipeline is one global `seeded_watershed`;
//! * the RAG is merged from per-block fragments, so its `f64` sums agree to
//!   rounding, not bitwise;
//! * not supported (refused): destriping, edge-enhancing diffusion and
//!   organelle suppression, which have no blockwise form here yet; and with
//!   `level_smoothing > 1` the stack-wide renormalisation is folded into the
//!   per-plane affine map, so raw zero padding stays 0 instead of becoming
//!   `-p0 / span` (in-memory pipeline).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use blockflow::gpu::DevicePolicy;
use blockflow::op::{Anchor, BlockOp, Combine};
use blockflow::ops::classify::{predict_workflow, Prediction};
use blockflow::ops::distance;
use blockflow::ops::distance::DistanceParams;
use blockflow::ops::label::{LabelComponentsOp, RelabelComponentsOp, WidenLabelsOp};
use blockflow::ops::label_energy::append_label_energy_phases_on;
use blockflow::ops::rag::RagOptions;
use blockflow::ops::rag_phases::{
    append_rag_phases, append_relabel_phase, collect_rag, RagImage, RelabelOp,
};
use blockflow::ops::ridge::{Boundary, PlateResponse, Polarity, RidgeFilterOp, ScaleSpace};
use blockflow::ops::slice_normalise::{
    apply_slice_mapping_into, slice_mapping, slice_statistics, SliceMapping, SliceNormaliseOp,
    SliceStatisticsParams, SliceTarget,
};
use blockflow::ops::smooth::{Gaussian, SmoothOp};
use blockflow::ops::stack_align::{
    accumulate_shifts, detrend_path, estimate_pairwise_shifts, Detrend, SliceShiftOp,
    SliceShiftParams,
};
use blockflow::ops::tiled_watershed::{append_tiled_watershed, TiledWatershedOp};
use blockflow::ops::voxelwise::{FnCombine, VoxelwiseMapOp, VoxelwiseMaskOp};
use blockflow::ops::watershed::{ScalableWatershedConfig, ScalableWatershedOp, Separation};
use blockflow::sidecar::Lifecycle;
use blockflow::strategy::{execute_phases, Hints};
use blockflow::voxels::VoxelElement;
use blockflow::{
    AttachedImage, BlockGrid, Chain, Dtype, Error, ImageId, PlanBuilder, Result, Voxels,
    ZarrEnvironment,
};
use ndarray::{Array3, Axis};
use rayon::prelude::*;

use crate::pipeline::PipelineParams;

/// Execution knobs that do not change the answer (except `exact_max_bbox`,
/// see the module header).
#[derive(Debug, Clone)]
pub struct FullOptions {
    /// Block of the ordinary pixel phases.
    pub block: [usize; 3],
    /// Executor concurrency.
    pub workers: usize,
    /// Planes per slab in the streamed reductions.
    pub slab: usize,
    /// `ScalableWatershedConfig::exact_component_max_bbox_voxels`.
    pub exact_max_bbox: usize,
    /// `ScalableWatershedConfig::block`.
    pub watershed_block: [usize; 3],
    /// Block edge of the distance sweeps.
    pub distance_block: usize,
}

impl Default for FullOptions {
    fn default() -> Self {
        Self {
            block: [32, 256, 256],
            workers: 40,
            slab: 8,
            exact_max_bbox: 16 * 1024 * 1024,
            watershed_block: [64, 256, 256],
            distance_block: 256,
        }
    }
}

/// Where the results are, as plain Zarr arrays under the work directory.
pub struct FullOutput {
    pub volume: [usize; 3],
    pub membrane: PathBuf,
    pub supervoxels: PathBuf,
    pub agglomerated: Option<PathBuf>,
    pub labels: PathBuf,
    pub timings: Vec<(String, f64)>,
    pub shifts: Vec<[f64; 2]>,
    pub sheet_scale: f64,
    pub max_distance: f64,
    pub rag_nodes: usize,
    pub rag_edges: usize,
    pub clusters: usize,
    /// The partition of the supervoxels: `(supervoxel ids, segment ids)`, the
    /// segment ids being the ids of `agglomerated` (and of the refined labels).
    pub partition: Option<(Vec<u32>, Vec<u32>)>,
    /// The supervoxel region graph, `blockflow::ops::rag::Rag::to_bytes`.
    pub region_graph: Option<PathBuf>,
}

// ------------------------------------------------------------ small ops --

/// A voxelwise join of co-located branches (blockflow `FnCombine`), boxed for
/// `Chain::parallel`.
fn join(
    name: &'static str,
    arity: usize,
    out: Dtype,
    f: impl Fn(&[f64]) -> f64 + Send + Sync + 'static,
) -> Result<Box<dyn Combine>> {
    Ok(Box::new(FnCombine::new(name, arity, f)?.producing(out)?))
}

fn nan_to_zero() -> Chain {
    Chain::op(VoxelwiseMapOp::new("nan to zero", |v: f64| {
        if v.is_finite() {
            v
        } else {
            0.0
        }
    }))
}

fn gaussian(sigma: [f64; 3]) -> Result<Gaussian> {
    Ok(Gaussian::new(sigma, 3.0)?.with_boundary(Boundary::Reflect))
}

// ------------------------------------------------------------- storage --

/// Region reads of one stored array, for the streamed reductions.
struct Reader {
    image: AttachedImage,
    shape: [usize; 3],
}

impl Reader {
    fn open(image: AttachedImage) -> Result<Self> {
        let (_, shape) = image.metadata()?;
        Ok(Self { image, shape })
    }

    fn at(dir: &Path) -> Result<Self> {
        Self::open(AttachedImage::at(dir))
    }

    fn slab<T: VoxelElement + Clone>(&self, z0: usize, nz: usize) -> Result<Array3<T>> {
        let voxels = self
            .image
            .read_region([z0, 0, 0], [nz, self.shape[1], self.shape[2]])?;
        Ok(voxels.view::<T>()?.to_owned())
    }

    fn slabs(&self, slab: usize) -> Vec<(usize, usize)> {
        (0..self.shape[0])
            .step_by(slab)
            .map(|z0| (z0, slab.min(self.shape[0] - z0)))
            .collect()
    }
}

/// Run one finished plan in a fresh environment under `dir`. Image `k` of the
/// plan is left at `dir/level{k}` (kept ones, and the last).
fn run_plan(
    name: &'static str,
    builder: PlanBuilder,
    images: &[AttachedImage],
    dir: &Path,
    keep: &[ImageId],
    workers: usize,
) -> Result<ZarrEnvironment> {
    let assembly = builder.finish()?;
    if dir.exists() {
        std::fs::remove_dir_all(dir).map_err(Error::backend)?;
    }
    let env = ZarrEnvironment::attach(dir, images)?;
    let hints = Hints {
        concurrency: workers.max(1),
        keep_images: keep.iter().copied().collect::<BTreeSet<_>>(),
        ..Hints::default()
    };
    execute_phases(
        name,
        &assembly.workflow,
        &assembly.decomposition,
        &hints,
        &env,
        &[],
        &assembly.work(),
    )?;
    Ok(env)
}

fn level(dir: &Path, image: ImageId) -> PathBuf {
    dir.join(format!("level{}", image.index()))
}

// ------------------------------------------------------------ reductions --

/// [`crate::sample`]'s percentiles of a stored array, streamed by z-slab,
/// over the voxels whose `valid` value passes `is_valid`.
fn streamed_percentiles(
    values: &Reader,
    valid: &Reader,
    slab: usize,
    at: &[f64],
    is_valid: impl Fn(f64) -> bool + Sync,
) -> Result<Vec<f64>> {
    let volume = values.shape;
    let parts: Vec<Vec<f64>> = values
        .slabs(slab)
        .par_iter()
        .map(|&(z0, n)| -> Result<Vec<f64>> {
            let v = values.slab::<f64>(z0, n)?;
            let m = valid.slab::<f64>(z0, n)?;
            Ok(crate::sample::sample_planes(
                v.view(),
                z0,
                volume,
                |p, _| is_valid(m[p]),
            ))
        })
        .collect::<Result<_>>()?;
    crate::sample::percentiles(parts.into_iter().flatten().collect(), at)
}

fn streamed_max(reader: &Reader, slab: usize) -> Result<f64> {
    let parts: Vec<f64> = reader
        .slabs(slab)
        .par_iter()
        .map(|&(z0, n)| {
            Ok(reader
                .slab::<f64>(z0, n)?
                .iter()
                .copied()
                .fold(1e-9, f64::max))
        })
        .collect::<Result<_>>()?;
    Ok(parts.into_iter().fold(1e-9, f64::max))
}

/// `label_energy::label_means`, streamed: per-plane sums merged in plane order,
/// which is the order `label_means` merges in, so the table is the same.
fn streamed_label_means(labels: &Reader, f: &Reader, slab: usize) -> Result<HashMap<u32, f64>> {
    let mut total: HashMap<u32, (f64, u64)> = HashMap::new();
    for (z0, n) in labels.slabs(slab) {
        let l = labels.slab::<u32>(z0, n)?;
        let v = f.slab::<f64>(z0, n)?;
        let planes: Vec<HashMap<u32, (f64, u64)>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut sums: HashMap<u32, (f64, u64)> = HashMap::new();
                for (&label, &value) in l
                    .index_axis(Axis(0), i)
                    .iter()
                    .zip(v.index_axis(Axis(0), i).iter())
                {
                    let e = sums.entry(label).or_insert((0.0, 0));
                    e.0 += value;
                    e.1 += 1;
                }
                sums
            })
            .collect();
        for plane in planes {
            for (label, (sum, count)) in plane {
                let e = total.entry(label).or_insert((0.0, 0));
                e.0 += sum;
                e.1 += count;
            }
        }
    }
    Ok(total
        .into_iter()
        .map(|(l, (s, c))| (l, s / c as f64))
        .collect())
}

// ------------------------------------------------------ regional minima --

/// Bit set in the seed code where the voxel is valid.
const VALID_BIT: u8 = 4;

/// The regional-maxima test, local where it can be: per voxel of the (negated,
/// smoothed) membrane, over its face neighbours inside the volume,
/// `0` = has a strictly greater neighbour and no equal one (not a maximum),
/// `1` = no greater and no equal neighbour (a one-voxel plateau, so exactly a
/// regional maximum), `2` = no greater but an equal neighbour, `3` = a
/// greater and an equal neighbour. Codes 2 and 3 lie on multi-voxel plateaus,
/// which [`resolve_plateaux`] decides: a plateau is a maximum iff none of its
/// voxels is code 3. This is `ops::regional`'s definition (face connectivity,
/// strict ascent), with the global join restricted to tied voxels — on a
/// continuous field almost none — instead of every plateau of every block.
struct PlateauClassOp;

impl BlockOp for PlateauClassOp {
    fn name(&self) -> &'static str {
        "plateau class"
    }
    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        1
    }
    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::U8
    }
    fn apply(&self, input: &Voxels, out: &mut Voxels, _at: &Anchor) -> Result<()> {
        let v = input.view::<f64>()?;
        let mut o = out.view_mut::<u8>()?;
        let (nz, ny, nx) = v.dim();
        o.axis_iter_mut(Axis(0))
            .enumerate()
            .for_each(|(z, mut plane)| {
                for y in 0..ny {
                    for x in 0..nx {
                        let c = v[[z, y, x]];
                        let mut greater = false;
                        let mut tied = false;
                        let mut see = |n: f64| {
                            if n > c {
                                greater = true;
                            } else if n == c {
                                tied = true;
                            }
                        };
                        if z > 0 {
                            see(v[[z - 1, y, x]]);
                        }
                        if z + 1 < nz {
                            see(v[[z + 1, y, x]]);
                        }
                        if y > 0 {
                            see(v[[z, y - 1, x]]);
                        }
                        if y + 1 < ny {
                            see(v[[z, y + 1, x]]);
                        }
                        if x > 0 {
                            see(v[[z, y, x - 1]]);
                        }
                        if x + 1 < nx {
                            see(v[[z, y, x + 1]]);
                        }
                        plane[[y, x]] = match (tied, greater) {
                            (false, true) => 0,
                            (false, false) => 1,
                            (true, false) => 2,
                            (true, true) => 3,
                        };
                    }
                }
            });
        Ok(())
    }
}

/// Flat indices of the valid code-2 voxels whose plateau has no code-3 voxel.
/// Only voxels under the threshold carry a nonzero code, and a plateau is
/// equal-valued, so a plateau is either wholly coded or wholly not.
fn resolve_plateaux(
    code: &Reader,
    neg: &Reader,
    slab: usize,
) -> Result<std::collections::HashSet<u64>> {
    let [_, ny, nx] = code.shape;
    let plane = (ny * nx) as u64;
    let mut tied: Vec<(u64, f64, u8)> = Vec::new();
    for (z0, n) in code.slabs(slab) {
        let c = code.slab::<u8>(z0, n)?;
        if !c.iter().any(|&k| matches!(k & 3, 2 | 3)) {
            continue;
        }
        let v = neg.slab::<f64>(z0, n)?;
        let base = z0 as u64 * plane;
        for (i, (&k, &value)) in c.iter().zip(v.iter()).enumerate() {
            if matches!(k & 3, 2 | 3) {
                tied.push((base + i as u64, value, k));
            }
        }
    }
    let index: HashMap<u64, usize> = tied.iter().enumerate().map(|(i, t)| (t.0, i)).collect();
    let mut parent: Vec<usize> = (0..tied.len()).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (i, &(at, value, _)) in tied.iter().enumerate() {
        let x = at % nx as u64;
        let y = (at / nx as u64) % ny as u64;
        let mut ups = vec![at + plane];
        if y + 1 < ny as u64 {
            ups.push(at + nx as u64);
        }
        if x + 1 < nx as u64 {
            ups.push(at + 1);
        }
        for up in ups {
            if let Some(&j) = index.get(&up) {
                if tied[j].1 == value {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                    parent[a] = b;
                }
            }
        }
    }
    let mut ascends = vec![false; tied.len()];
    for i in 0..tied.len() {
        let r = find(&mut parent, i);
        if tied[i].2 & 3 == 3 {
            ascends[r] = true;
        }
    }
    Ok((0..tied.len())
        .filter(|&i| {
            let r = find(&mut parent, i);
            !ascends[r] && tied[i].2 & 3 == 2 && tied[i].2 & VALID_BIT != 0
        })
        .map(|i| tied[i].0)
        .collect())
}

/// The seed mask from the seed code: valid one-voxel maxima, and valid voxels
/// of the plateaus [`resolve_plateaux`] approved.
struct SeedMaskOp {
    approved: Arc<std::collections::HashSet<u64>>,
}

impl BlockOp for SeedMaskOp {
    fn name(&self) -> &'static str {
        "seed mask"
    }
    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }
    fn accepts(&self, dtype: Dtype) -> bool {
        dtype == Dtype::U8
    }
    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::Bool
    }
    fn apply(&self, input: &Voxels, out: &mut Voxels, at: &Anchor) -> Result<()> {
        let c = input.view::<u8>()?;
        let mut o = out.view_mut::<bool>()?;
        let [_, vy, vx] = at.volume;
        for ((z, y, x), slot) in o.indexed_iter_mut() {
            let k = c[[z, y, x]];
            *slot = k & VALID_BIT != 0
                && match k & 3 {
                    1 => true,
                    2 => {
                        let g =
                            ((at.offset[0] + z) * vy + at.offset[1] + y) * vx + at.offset[2] + x;
                        self.approved.contains(&(g as u64))
                    }
                    _ => false,
                };
        }
        Ok(())
    }
}

/// A `u32` label array as `u64` (what `label_pyramid` writes), as one pixel
/// phase. Returns the new array's directory under `work`.
pub fn cast_labels_u64(
    labels: &Path,
    work: &Path,
    block: [usize; 3],
    workers: usize,
) -> Result<PathBuf> {
    let (_, volume) = AttachedImage::at(labels).metadata()?;
    let mut builder = PlanBuilder::new(volume, Dtype::U32, BlockGrid::new(volume, block)?);
    let phase = builder.pixels(Chain::op(WidenLabelsOp))?;
    let dir = work.join("cast");
    drop(run_plan(
        "emseg full: u64 labels",
        builder,
        &[AttachedImage::at(labels)],
        &dir,
        &[],
        workers,
    )?);
    Ok(level(&dir, phase.image()?))
}

// ---------------------------------------------------------- agglomerate --

// ------------------------------------------------------------- the run --

fn check_supported(params: &PipelineParams) -> Result<()> {
    if params.preprocess.destripe_angle.is_some() {
        return Err(Error::invalid(
            "emseg full: destriping has no out-of-core form yet",
        ));
    }
    if params.preprocess.diffusion_iterations > 0 {
        return Err(Error::invalid(
            "emseg full: diffusion has no out-of-core form yet",
        ));
    }
    if params.membrane.organelle_radius > 0 && params.membrane.organelle_suppression > 0.0 {
        return Err(Error::invalid(
            "emseg full: organelle suppression has no out-of-core form yet",
        ));
    }
    if !params.overseg.minima_seeds {
        return Err(Error::invalid(
            "emseg full: only minima seeds (overseg.minima_seeds = true) are implemented",
        ));
    }
    Ok(())
}

/// Run the whole pipeline on `source` (a `u16` image, optionally a window),
/// with every intermediate under `work`.
pub fn run_full(
    source: &AttachedImage,
    params: &PipelineParams,
    options: &FullOptions,
    work: &Path,
) -> Result<FullOutput> {
    check_supported(params)?;
    std::fs::create_dir_all(work).map_err(Error::backend)?;
    let (dtype, volume) = source.metadata()?;
    if dtype != Dtype::U16 {
        return Err(Error::invalid(format!(
            "emseg full: expected u16, found {dtype:?}"
        )));
    }
    let grid = BlockGrid::new(volume, options.block)?;
    let mut timings: Vec<(String, f64)> = Vec::new();
    let total = Instant::now();
    let mut clock = Instant::now();
    let mut lap = |name: &str, clock: &mut Instant| {
        let s = clock.elapsed().as_secs_f64();
        eprintln!(
            "[full] {name}: {s:.1}s (total {:.1}s)",
            total.elapsed().as_secs_f64()
        );
        timings.push((name.to_string(), s));
        *clock = Instant::now();
    };
    let pre = &params.preprocess;
    let slab = options.slab.max(1);

    // ---- stats: per-plane percentiles, streamed.
    let raw = Reader::open(source.clone())?;
    let stats_params = SliceStatisticsParams::new(pre.percentiles[0], pre.percentiles[1], true, 1)?;
    let per_slab: Vec<Vec<_>> = raw
        .slabs(slab)
        .par_iter()
        .map(|&(z0, n)| slice_statistics(raw.slab::<u16>(z0, n)?.view(), None, &stats_params))
        .collect::<Result<_>>()?;
    let stats: Vec<_> = per_slab.into_iter().flatten().collect();
    let target = if pre.level_smoothing > 1 {
        SliceTarget::Smoothed {
            width: pre.level_smoothing | 1,
        }
    } else {
        SliceTarget::Fixed {
            low: 0.0,
            high: 1.0,
        }
    };
    let mut mapping = slice_mapping(&stats, target)?;
    if pre.level_smoothing > 1 {
        // The in-memory pipeline renormalises the whole stack to the
        // percentiles of the mapped valid voxels; fold that into the map.
        let parts: Vec<Vec<f64>> = raw
            .slabs(slab)
            .par_iter()
            .map(|&(z0, n)| -> Result<Vec<f64>> {
                let r = raw.slab::<u16>(z0, n)?;
                let mut mapped = Array3::<f64>::zeros(r.raw_dim());
                apply_slice_mapping_into(r.view(), &mapping, z0, true, mapped.view_mut())?;
                Ok(crate::sample::sample_planes(
                    mapped.view(),
                    z0,
                    volume,
                    |p, _| r[p] != 0,
                ))
            })
            .collect::<Result<_>>()?;
        let p =
            crate::sample::percentiles(parts.into_iter().flatten().collect(), &pre.percentiles)?;
        let (p0, p1) = (p[0], p[1]);
        let span = (p1 - p0).max(1e-9);
        let gain = mapping.gain().iter().map(|g| g / span).collect();
        let offset = mapping.offset().iter().map(|o| (o - p0) / span).collect();
        mapping = SliceMapping::new(gain, offset)?;
    }
    lap("stats", &mut clock);

    // ---- shifts: pairwise per slab (one overlapping plane), then the path.
    let shifts = match pre.align_max_shift {
        Some(max_shift) => {
            let shift_params = SliceShiftParams::new([max_shift; 2], None, Detrend::Linear)?;
            let pairwise: Vec<Vec<[f64; 2]>> = raw
                .slabs(slab)
                .par_iter()
                .map(|&(z0, n)| -> Result<Vec<[f64; 2]>> {
                    let n = (n + 1).min(volume[0] - z0);
                    let r = raw.slab::<u16>(z0, n)?;
                    let mut mapped = Array3::<f64>::zeros(r.raw_dim());
                    apply_slice_mapping_into(r.view(), &mapping, z0, true, mapped.view_mut())?;
                    estimate_pairwise_shifts(mapped.view(), &shift_params)
                })
                .collect::<Result<_>>()?;
            let pairwise: Vec<[f64; 2]> = pairwise.into_iter().flatten().collect();
            Some(detrend_path(
                &accumulate_shifts(&pairwise),
                Detrend::Linear,
            )?)
        }
        None => None,
    };
    drop(raw);
    lap("shifts", &mut clock);

    // ---- plan A: values (NaN = invalid) and the sheet response.
    let dir_a = work.join("a");
    let mut a = PlanBuilder::new(volume, Dtype::U16, grid.clone());
    let values_phase = match &shifts {
        Some(shifts) => a.pixels(Chain::sequence(vec![
            Chain::op(SliceNormaliseOp::new(
                "slice normalise",
                mapping.clone(),
                true,
            )),
            Chain::op(SliceShiftOp::new("slice shift", shifts.clone(), f64::NAN)?),
        ]))?,
        None => a.pixels(Chain::parallel(
            vec![
                Chain::op(SliceNormaliseOp::new(
                    "slice normalise",
                    mapping.clone(),
                    true,
                )),
                Chain::source(ImageId::from(0usize), Dtype::U16),
            ],
            join("padding to NaN", 2, Dtype::F64, |x| {
                if x[1] == 0.0 {
                    f64::NAN
                } else {
                    x[0]
                }
            })?,
        )?)?,
    };
    let values_img = values_phase.image()?;
    let m = &params.membrane;
    let scales = m
        .scales
        .iter()
        .map(|&s| [s / m.spacing[0] * m.spacing[1], s, s])
        .collect();
    let space = ScaleSpace::new(scales, 3.0, m.gamma)?;
    let plate = PlateResponse::new(m.plate[0], m.plate[1], m.plate[2], Polarity::Valley)?;
    let sheet_phase = a.pixels(Chain::sequence(vec![
        nan_to_zero(),
        Chain::op(RidgeFilterOp::new("sheet", space, plate)),
    ]))?;
    let env_a = run_plan(
        "emseg full: values + sheet",
        a,
        std::slice::from_ref(source),
        &dir_a,
        &[values_img],
        options.workers,
    )?;
    drop(env_a);
    let values_dir = level(&dir_a, values_img);
    let sheet_dir = level(&dir_a, sheet_phase.image()?);
    lap("normalise+align+sheet", &mut clock);

    // ---- the sheet percentile, from the same sample the pipeline takes.
    let sheet_scale = {
        let sheet = Reader::at(&sheet_dir)?;
        let valid = Reader::at(&values_dir)?;
        streamed_percentiles(&sheet, &valid, slab, &[m.sheet_percentile], |v| {
            v.is_finite()
        })?[0]
            .max(1e-9)
    };
    lap("sheet-percentile", &mut clock);

    // ---- plan B: membrane, seeds, distance, masks.
    let dir_b = work.join("b");
    let mut b = PlanBuilder::new(volume, Dtype::F64, grid.clone());
    let v0 = ImageId::from(0usize);
    let sheet_src = ImageId::supplied(0);
    let (w, p) = (m.sheet_weight, sheet_scale);
    let blended = Chain::sequence(vec![
        Chain::parallel(
            vec![
                Chain::source(sheet_src, Dtype::F64),
                Chain::source(v0, Dtype::F64),
            ],
            join("sheet + darkness", 2, Dtype::F64, move |x| {
                if !x[1].is_finite() {
                    return 1.0;
                }
                let sheet = (x[0] / p).min(1.0);
                let dark = (1.0 - x[1]).clamp(0.0, 1.0);
                w * sheet + (1.0 - w) * dark
            })?,
        )?,
        Chain::op(SmoothOp::new("membrane smoothing", gaussian(m.sigma)?)),
    ]);
    let membrane_chain = match &m.forest {
        Some(path) => {
            let (forest, training) = crate::pixel_rf::load(Path::new(path))?;
            let stack = training.stack()?;
            let rf = predict_workflow(
                &stack,
                Arc::new(forest),
                Prediction::Probability { class: 0 },
            )?;
            let fw = m.forest_weight;
            Chain::sequence(vec![
                Chain::parallel(
                    vec![
                        blended,
                        Chain::sequence(vec![Chain::source(v0, Dtype::F64), nan_to_zero(), rf]),
                        Chain::source(v0, Dtype::F64),
                    ],
                    join("forest blend", 3, Dtype::F64, move |x| {
                        if x[2].is_finite() {
                            fw * x[1] + (1.0 - fw) * x[0]
                        } else {
                            1.0
                        }
                    })?,
                )?,
                Chain::op(VoxelwiseMapOp::new("clamp", |v: f64| v.clamp(0.0, 1.0))),
            ])
        }
        None => Chain::sequence(vec![
            blended,
            Chain::op(VoxelwiseMapOp::new("clamp", |v: f64| v.clamp(0.0, 1.0))),
        ]),
    };
    let membrane_img = b.pixels(membrane_chain)?.image()?;
    let o = &params.overseg;
    let threshold = o.threshold;
    // Seeds: global regional minima of the smoothed membrane (plateau
    // classes, resolved by a streamed pass, then labelled across block seams).
    let tiled = o.tiles;
    let neg_img = b
        .pixels(Chain::sequence(vec![
            Chain::source(membrane_img, Dtype::F64),
            Chain::op(SmoothOp::new("minima smoothing", gaussian(o.minima_sigma)?)),
            Chain::op(VoxelwiseMapOp::new("negate", |v: f64| -v)),
        ]))?
        .image()?;
    // Regional maxima of the negated smoothed membrane, decided locally
    // (see `PlateauClassOp`); only voxels on multi-voxel plateaus under the
    // threshold are left for the streamed plateau resolution below.
    b.pixels(Chain::op(PlateauClassOp))?;
    let code_img = b
        .pixels(Chain::parallel(
            vec![
                Chain::source(ImageId::from(neg_img.index() + 1), Dtype::U8),
                Chain::source(neg_img, Dtype::F64),
                Chain::source(v0, Dtype::F64),
            ],
            join("seed code", 3, Dtype::U8, move |x| {
                if -x[1] < threshold {
                    x[0] + if x[2].is_finite() {
                        VALID_BIT as f64
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            })?,
        )?)?
        .image()?;
    let (seed_field_img, code_img) = (neg_img, Some(code_img));
    let env_b = run_plan(
        "emseg full: membrane + seed field",
        b,
        &[
            AttachedImage::at(&values_dir),
            AttachedImage::at(&sheet_dir),
        ],
        &dir_b,
        &[membrane_img, seed_field_img],
        options.workers,
    )?;
    drop(env_b);
    let _ = std::fs::remove_dir_all(&sheet_dir);
    let membrane_dir = level(&dir_b, membrane_img);
    let seed_field_dir = level(&dir_b, seed_field_img);
    let code_dir = code_img.map(|c| level(&dir_b, c));
    lap("membrane", &mut clock);

    let approved = match &code_dir {
        Some(code_dir) => {
            let code = Reader::at(code_dir)?;
            let neg = Reader::at(&seed_field_dir)?;
            let approved = resolve_plateaux(&code, &neg, slab)?;
            if tiled.is_none() {
                let _ = std::fs::remove_dir_all(&seed_field_dir);
            }
            eprintln!(
                "[full] tied plateau voxels approved as seeds: {}",
                approved.len()
            );
            Some(approved)
        }
        None => None,
    };
    lap("plateaux", &mut clock);

    let dir_b2 = work.join("b2");
    let first_b2 = code_dir.clone().unwrap_or_else(|| membrane_dir.clone());
    let mut b = PlanBuilder::new(
        volume,
        if approved.is_some() {
            Dtype::U8
        } else {
            Dtype::F64
        },
        grid.clone(),
    );
    let m_src = ImageId::supplied(0);
    let v_src = ImageId::supplied(1);
    let seeds_img = match approved {
        Some(approved) => {
            b.pixels(Chain::op(SeedMaskOp {
                approved: Arc::new(approved),
            }))?;
            let faces = b.fragments(LabelComponentsOp::new(
                "seed labelling",
                "seed-faces",
                Lifecycle::DeleteOnExit,
            ))?;
            Some(
                b.fragments(RelabelComponentsOp::reading(
                    "seed relabelling",
                    "seed-faces",
                    faces,
                    &grid,
                ))?
                .image()?,
            )
        }
        None => None,
    };
    let distance_img = if o.distance_weight != 0.0 {
        b.pixels(Chain::parallel(
            vec![
                Chain::source(m_src, Dtype::F64),
                Chain::source(v_src, Dtype::F64),
            ],
            join("interior", 2, Dtype::Bool, move |x| {
                f64::from(x[1].is_finite() && x[0] < threshold)
            })?,
        )?)?;
        let d = distance::append_to(
            &mut b,
            &DistanceParams::default().with_sampling(o.spacing),
            options.distance_block,
        )?
        .image()?;
        b.regrid(grid.clone());
        Some(d)
    } else {
        None
    };
    let valid_img = b
        .pixels(Chain::sequence(vec![
            Chain::source(v_src, Dtype::F64),
            Chain::op(VoxelwiseMaskOp::new("valid", |v: f64| v.is_finite())),
        ]))?
        .image()?;
    let wants_values = params
        .agglo
        .as_ref()
        .is_some_and(|a| a.appearance_weight > 0.0);
    let wants_appearance = params.refine.as_ref().is_some_and(|r| r.lambda_data > 0.0);
    let values0_img = if wants_values {
        Some(
            b.pixels(Chain::sequence(vec![
                Chain::source(v_src, Dtype::F64),
                nan_to_zero(),
            ]))?
            .image()?,
        )
    } else {
        None
    };
    let appearance_img = if wants_appearance {
        Some(
            b.pixels(Chain::sequence(vec![
                Chain::source(v_src, Dtype::F64),
                nan_to_zero(),
                Chain::op(SmoothOp::new(
                    "appearance smoothing",
                    gaussian([0.5, 1.0, 1.0])?,
                )),
            ]))?
            .image()?,
        )
    } else {
        None
    };
    let mut keep_b = vec![valid_img];
    keep_b.extend(seeds_img);
    keep_b.extend(distance_img);
    keep_b.extend(values0_img);
    keep_b.extend(appearance_img);
    let env_b = run_plan(
        "emseg full: seeds + distance",
        b,
        &[
            AttachedImage::at(&first_b2),
            AttachedImage::at(&membrane_dir),
            AttachedImage::at(&values_dir),
        ],
        &dir_b2,
        &keep_b,
        options.workers,
    )?;
    drop(env_b);
    if let Some(code_dir) = &code_dir {
        let _ = std::fs::remove_dir_all(code_dir);
    }
    let seeds_dir = seeds_img.map(|s| level(&dir_b2, s));
    let valid_dir = level(&dir_b2, valid_img);
    let distance_dir = distance_img.map(|d| level(&dir_b2, d));
    let values0_dir = values0_img.map(|d| level(&dir_b2, d));
    let appearance_dir = appearance_img.map(|d| level(&dir_b2, d));
    lap("seeds+distance", &mut clock);

    let max_distance = match &distance_dir {
        Some(dir) => streamed_max(&Reader::at(dir)?, slab)?,
        None => 1.0,
    };
    lap("max-distance", &mut clock);

    // ---- plan C: cost and watershed.
    let dir_c = work.join("c");
    let mut c = PlanBuilder::new(volume, Dtype::F64, grid.clone());
    // supplied(0): seeds; supplied(1): valid; then the distance and, tiled,
    // the negated seed field.
    let seeds_dir = seeds_dir.expect("global seeds");
    let mut images_c = vec![
        AttachedImage::at(&membrane_dir),
        AttachedImage::at(&seeds_dir),
        AttachedImage::at(&valid_dir),
    ];
    if let Some(dir) = &distance_dir {
        images_c.push(AttachedImage::at(dir));
    }
    let flood_cost = |c: &mut PlanBuilder| -> Result<()> {
        if distance_dir.is_some() {
            let k = o.distance_weight / max_distance;
            c.pixels(Chain::parallel(
                vec![
                    Chain::source(v0, Dtype::F64),
                    Chain::source(ImageId::supplied(2), Dtype::F64),
                ],
                join("flood cost", 2, Dtype::F64, move |x| x[0] - k * x[1])?,
            )?)?;
        }
        Ok(())
    };
    let supervoxel_phase = match tiled {
        Some(tiles) => {
            images_c.push(AttachedImage::at(&seed_field_dir));
            let neg_src = ImageId::supplied(images_c.len() - 2);
            let field_img = c
                .pixels(Chain::sequence(vec![
                    Chain::source(neg_src, Dtype::F64),
                    Chain::op(VoxelwiseMapOp::new("minima field", |v: f64| -v)),
                ]))?
                .image()?;
            if distance_dir.is_some() {
                flood_cost(&mut c)?;
            } else {
                c.pixels(Chain::sequence(vec![
                    Chain::source(v0, Dtype::F64),
                    Chain::op(VoxelwiseMapOp::identity("flood cost")),
                ]))?;
            }
            let op = TiledWatershedOp::new("supervoxel watershed", tiles.config(threshold)?)?
                .seeded_by(field_img)
                .with_seeds(ImageId::supplied(0))
                .within(ImageId::supplied(1));
            let phase = append_tiled_watershed(&mut c, volume, op)?;
            c.regrid(grid.clone());
            phase
        }
        None => {
            flood_cost(&mut c)?;
            c.regrid(BlockGrid::new(volume, volume)?);
            c.pixels(Chain::op(
                ScalableWatershedOp::new(
                    "supervoxel watershed",
                    ImageId::supplied(0),
                    ScalableWatershedConfig {
                        exact_component_max_bbox_voxels: options.exact_max_bbox,
                        block: options.watershed_block,
                        separation: Separation::Adjacent,
                    },
                )
                .within(ImageId::supplied(1)),
            ))?
        }
    };
    let env_c = run_plan(
        "emseg full: watershed",
        c,
        &images_c,
        &dir_c,
        &[],
        options.workers,
    )?;
    drop(env_c);
    let supervoxels_dir = level(&dir_c, supervoxel_phase.image()?);
    lap("watershed", &mut clock);

    // ---- plan D: RAG, partition, relabel.
    let mut rag_nodes = 0;
    let mut rag_edges = 0;
    let mut clusters_n = 0;
    let mut partition = None;
    let mut region_graph = None;
    let agglomerated_dir = match &params.agglo {
        Some(agglo) => {
            let dir_d = work.join("d");
            let mut d = PlanBuilder::new(volume, Dtype::U32, grid.clone());
            let options_rag = RagOptions::new(agglo.spacing, agglo.histogram_bins(), (0.0, 1.0));
            let mut images_d = vec![
                AttachedImage::at(&supervoxels_dir),
                AttachedImage::at(&membrane_dir),
            ];
            let intensity = values0_dir.as_ref().map(|dir| {
                images_d.push(AttachedImage::at(dir));
                RagImage::new(ImageId::supplied(1), Dtype::F64)
            });
            let phases = append_rag_phases(
                &mut d,
                RagImage::new(0usize, Dtype::U32),
                RagImage::new(ImageId::supplied(0), Dtype::F64),
                intensity,
                &options_rag,
                "rag",
                Lifecycle::DeleteOnExit,
            )?;
            let env_d = run_plan(
                "emseg full: rag",
                d,
                &images_d,
                &dir_d,
                &[],
                options.workers,
            )?;
            let graph = collect_rag(&env_d, &phases)?;
            drop(env_d);
            lap("rag", &mut clock);
            let (labels, clusters) = crate::agglo::partition(&graph, agglo)?;
            rag_nodes = graph.node_count();
            rag_edges = graph.edge_count();
            clusters_n = clusters.iter().collect::<BTreeSet<_>>().len();
            let graph_path = work.join("region-graph.bin");
            std::fs::write(&graph_path, graph.to_bytes()).map_err(Error::backend)?;
            region_graph = Some(graph_path);
            drop(graph);
            lap("partition", &mut clock);
            let dir_e = work.join("e");
            let mut e = PlanBuilder::new(volume, Dtype::U32, grid.clone());
            let phase =
                append_relabel_phase(&mut e, RelabelOp::from_partition(&labels, &clusters)?)?;
            partition = Some((labels, clusters));
            drop(run_plan(
                "emseg full: relabel",
                e,
                &[AttachedImage::at(&supervoxels_dir)],
                &dir_e,
                &[],
                options.workers,
            )?);
            lap("relabel", &mut clock);
            Some(level(&dir_e, phase.image()?))
        }
        None => None,
    };

    // ---- refinement.
    let base_dir = agglomerated_dir
        .clone()
        .unwrap_or_else(|| supervoxels_dir.clone());
    let labels_dir = match &params.refine {
        Some(refine) => {
            let with_data = refine.lambda_data > 0.0 && appearance_dir.is_some();
            let (energy, schedule) = crate::refine::energy_and_schedule(refine, with_data)?;
            let temperatures = schedule.temperatures();
            let mut current = base_dir.clone();
            let mut images = vec![AttachedImage::at(&membrane_dir)];
            if with_data {
                images.push(AttachedImage::at(
                    appearance_dir.as_ref().expect("with data"),
                ));
            }
            let f = with_data.then(|| ImageId::supplied(1));
            // Without the data term the means table is unused: all sweeps in
            // one plan. With it, one plan per sweep, the table refreshed
            // between them exactly as `refine_labels` does.
            let groups: Vec<(usize, Vec<f64>)> = if with_data {
                temperatures
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (i, vec![t]))
                    .collect()
            } else {
                vec![(0, temperatures.clone())]
            };
            for (round, (first, temps)) in groups.into_iter().enumerate() {
                if temps.is_empty() {
                    continue;
                }
                let means = if with_data {
                    let l = Reader::at(&current)?;
                    let a = Reader::at(appearance_dir.as_ref().expect("with data"))?;
                    streamed_label_means(&l, &a, slab)?
                } else {
                    HashMap::new()
                };
                let dir_r = work.join(format!("r{round}"));
                let mut r = PlanBuilder::new(volume, Dtype::U32, grid.clone());
                let device = if refine.gpu {
                    DevicePolicy::Auto
                } else {
                    DevicePolicy::Cpu
                };
                let phases = append_label_energy_phases_on(
                    &mut r,
                    &energy,
                    ImageId::supplied(0),
                    f,
                    Arc::new(means),
                    &temps,
                    first,
                    device,
                )?;
                let last = phases.last().expect("one sweep").image()?;
                let mut imgs = vec![AttachedImage::at(&current)];
                imgs.extend(images.iter().cloned());
                drop(run_plan(
                    "emseg full: refine",
                    r,
                    &imgs,
                    &dir_r,
                    &[],
                    options.workers,
                )?);
                if round > 0 {
                    // The previous round's output is no longer needed.
                    let _ = std::fs::remove_dir_all(current.parent().expect("level dir"));
                }
                current = level(&dir_r, last);
            }
            lap("refine", &mut clock);
            current
        }
        None => base_dir,
    };
    timings.push(("total".to_string(), total.elapsed().as_secs_f64()));
    Ok(FullOutput {
        volume,
        membrane: membrane_dir,
        supervoxels: supervoxels_dir,
        agglomerated: agglomerated_dir,
        labels: labels_dir,
        timings,
        shifts: shifts.unwrap_or_default(),
        sheet_scale,
        max_distance,
        rag_nodes,
        rag_edges,
        clusters: clusters_n,
        partition,
        region_graph,
    })
}
