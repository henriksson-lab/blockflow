// SPDX-License-Identifier: MIT
// Original implementation from the masked Poisson likelihood, its gradient,
// and the extrapolation equations of Wang & Miller (ISBI 2012, eqs. 7–9).
// No Deconwolf source code is used in this implementation.

use std::sync::{Mutex, RwLock};
use std::time::Instant;

use ndarray::Array3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::fft::{checked_voxels, Workspace};
use super::psf::{Convolution, Psf};
use crate::budget::MemoryBudget;
use crate::geometry::BlockGrid;
use crate::{Error, Result};

/// Half-open z,y,x region. Region buffers are contiguous in x-fastest order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box3 {
    pub start: [usize; 3],
    pub shape: [usize; 3],
}

impl Box3 {
    pub fn len(self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_empty(self) -> bool {
        self.shape.contains(&0)
    }
    pub(super) fn check(self, volume: [usize; 3]) -> Result<()> {
        if (0..3).any(|a| self.start[a] > volume[a] || self.shape[a] > volume[a] - self.start[a]) {
            return Err(Error::invalid(format!(
                "deconvolution region {self:?} exceeds {volume:?}"
            )));
        }
        Ok(())
    }
}

/// Observations. Implementations must return exactly the requested region,
/// without materializing the complete image as a side effect.
pub trait Source: Sync {
    fn shape(&self) -> [usize; 3];
    fn read(&self, region: Box3) -> Result<Vec<f32>>;
    /// Resident input bytes to include in the memory admission figure.
    fn resident_bytes(&self) -> u64 {
        0
    }
    /// Additional decoding scratch, beyond the returned f32 region.
    fn scratch_bytes(&self, _shape: [usize; 3]) -> u64 {
        0
    }
}

/// Four reusable latent-domain images: three estimate slots and one ratio
/// slot. Reads/writes within a pass can run concurrently; every write owns a
/// disjoint block core. The pass barrier completes all writes before reads.
/// A disk implementation must align its chunks with the solver block grid.
pub trait StateStore: Sync {
    fn shape(&self) -> [usize; 3];
    fn read(&self, slot: usize, region: Box3) -> Result<Vec<f32>>;
    fn write(&self, slot: usize, region: Box3, data: &[f32]) -> Result<()>;
    fn resident_bytes(&self) -> u64 {
        0
    }
    fn scratch_bytes(&self, _shape: [usize; 3]) -> u64 {
        0
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Method {
    RichardsonLucy,
    ScaledHeavyBall,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Initialization {
    Flat,
    Identity,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Stopping {
    Fixed(usize),
    /// Stop after an update when successive *pre-update* Poisson divergences
    /// change by at most `tolerance * max(current, epsilon)`. A single global
    /// metric is used; tiles never stop independently. Reaching `maximum`
    /// returns the result with `Report::converged == false`.
    Relative {
        tolerance: f64,
        minimum: usize,
        maximum: usize,
    },
}

impl Stopping {
    fn maximum(self) -> usize {
        match self {
            Self::Fixed(n) => n,
            Self::Relative { maximum, .. } => maximum,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Options {
    pub method: Method,
    pub initialization: Initialization,
    pub stopping: Stopping,
    /// Minimum latent estimate; this is a positivity floor, not an additive
    /// term in the forward model.
    pub floor: f32,
    /// Added to observations before initialization and solving. Remove it and
    /// clamp to zero when extracting the returned image.
    pub offset: f32,
    pub epsilon: f32,
    /// Latent points with HᵀM at or below this value are held at `floor`.
    pub sensitivity_threshold: f32,
    /// Maximum SHB momentum; iteration t (one-based) uses (t-1)/(t+2).
    pub alpha_max: f32,
    /// Maximum block edges. The regular grid may use slightly smaller edges
    /// to reduce tiny trailing blocks in the expanded latent domain.
    pub block: [usize; 3],
    pub workers: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::ScaledHeavyBall,
            initialization: Initialization::Flat,
            stopping: Stopping::Fixed(20),
            floor: 0.01,
            offset: 0.,
            epsilon: 1e-6,
            sensitivity_threshold: 1e-5,
            alpha_max: 1.,
            block: [64, 128, 128],
            workers: 1,
        }
    }
}

impl Options {
    /// Actual latent-domain grid. Custom stores should align their chunks to
    /// this grid's block shape rather than assuming `block` is used verbatim.
    pub fn grid(&self, observed: [usize; 3], psf: &Psf) -> Result<BlockGrid> {
        balanced_grid(self.latent_shape(observed, psf)?, self.block)
    }
    pub fn validate(&self) -> Result<()> {
        if !self.floor.is_finite()
            || self.floor < 0.
            || !self.offset.is_finite()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || !self.sensitivity_threshold.is_finite()
            || self.sensitivity_threshold < 0.
            || self.sensitivity_threshold >= 1.
            || !self.alpha_max.is_finite()
            || !(0. ..=1.).contains(&self.alpha_max)
            || self.block.contains(&0)
            || self.workers == 0
            || self.stopping.maximum() == 0
        {
            return Err(Error::invalid("invalid deconvolution options: require nonnegative finite floor, finite offset, positive epsilon, sensitivity threshold in [0,1), momentum in [0,1], positive block/workers/iterations"));
        }
        if let Stopping::Relative {
            tolerance,
            minimum,
            maximum,
        } = self.stopping
        {
            if !tolerance.is_finite() || tolerance <= 0. || minimum < 2 || minimum > maximum {
                return Err(Error::invalid("relative stopping requires finite positive tolerance and 2 <= minimum <= maximum"));
            }
        }
        Ok(())
    }
    pub fn latent_shape(&self, observed: [usize; 3], psf: &Psf) -> Result<[usize; 3]> {
        self.validate()?;
        checked_voxels(observed)?;
        let r = psf.radius();
        let mut latent = observed;
        for a in 0..3 {
            latent[a] = observed[a]
                .checked_add(2 * r[a])
                .ok_or_else(|| Error::invalid("latent extent overflow"))?;
        }
        checked_voxels(latent)?;
        Ok(latent)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryUse {
    pub resident_input_and_state_bytes: u64,
    pub psf_bytes: u64,
    pub shared_spectrum_bytes: u64,
    /// Conservative allowance for cached plans, allocator overhead and retained
    /// setup headroom. Workspace and region payloads are counted explicitly.
    /// Workspace and region payloads below are counted explicitly.
    pub plan_allowance_bytes: u64,
    pub bytes_per_worker: u64,
    pub active_workers: usize,
    pub admitted_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub iterations: usize,
    pub converged: bool,
    pub poisson_divergence: f64,
    pub current_slot: usize,
    pub latent_shape: [usize; 3],
    pub observed_start: [usize; 3],
    pub transform_shape: [usize; 3],
    pub block_shape: [usize; 3],
    pub blocks: usize,
    pub memory: MemoryUse,
    pub setup_seconds: f64,
    pub forward_seconds: f64,
    pub adjoint_seconds: f64,
}

pub(super) fn balanced_grid(shape: [usize; 3], maximum: [usize; 3]) -> Result<BlockGrid> {
    let requested = BlockGrid::new(shape, maximum)?;
    let count = requested.blocks_per_axis();
    BlockGrid::new(shape, std::array::from_fn(|a| shape[a].div_ceil(count[a])))
}

#[inline]
fn index(p: [usize; 3], shape: [usize; 3]) -> usize {
    (p[0] * shape[1] + p[1]) * shape[2] + p[2]
}

/// Compute cores by index without allocating an O(number-of-blocks) task list.
pub(super) fn core_at(grid: &BlockGrid, flat: usize) -> Box3 {
    let n = grid.blocks_per_axis();
    let p = [flat / (n[1] * n[2]), flat / n[2] % n[1], flat % n[2]];
    let b = grid.block();
    let v = grid.volume();
    let start = std::array::from_fn(|a| p[a] * b[a]);
    Box3 {
        start,
        shape: std::array::from_fn(|a| b[a].min(v[a] - start[a])),
    }
}

#[inline]
fn points(region: Box3, mut visit: impl FnMut([usize; 3], usize)) {
    let mut i = 0;
    for z in 0..region.shape[0] {
        for y in 0..region.shape[1] {
            for x in 0..region.shape[2] {
                visit(
                    [
                        region.start[0] + z,
                        region.start[1] + y,
                        region.start[2] + x,
                    ],
                    i,
                );
                i += 1;
            }
        }
    }
}

fn observed_part(core: Box3, start: [usize; 3], shape: [usize; 3]) -> Option<Box3> {
    let lo = std::array::from_fn(|a| core.start[a].max(start[a]));
    let hi: [usize; 3] =
        std::array::from_fn(|a| (core.start[a] + core.shape[a]).min(start[a] + shape[a]));
    if (0..3).any(|a| hi[a] <= lo[a]) {
        None
    } else {
        Some(Box3 {
            start: lo,
            shape: std::array::from_fn(|a| hi[a] - lo[a]),
        })
    }
}

fn source_read(source: &dyn Source, region: Box3) -> Result<Vec<f32>> {
    region.check(source.shape())?;
    let data = source.read(region)?;
    if data.len() != region.len() {
        return Err(Error::invalid(
            "deconvolution source returned wrong region size",
        ));
    }
    if data.iter().fold(false, |bad, v| bad | !v.is_finite()) {
        return Err(Error::invalid(
            "deconvolution source contains a nonfinite value",
        ));
    }
    Ok(data)
}
fn state_read(store: &dyn StateStore, slot: usize, region: Box3) -> Result<Vec<f32>> {
    region.check(store.shape())?;
    let data = store.read(slot, region)?;
    if data.len() != region.len() {
        return Err(Error::invalid(
            "deconvolution state returned wrong region size",
        ));
    }
    if data.iter().fold(false, |bad, v| bad | !v.is_finite()) {
        return Err(Error::invalid(
            "deconvolution state contains a nonfinite or unwritten value",
        ));
    }
    Ok(data)
}

#[inline]
fn predictor(current: f32, previous: f32, beta: f32) -> f32 {
    if beta == 0. {
        current
    } else {
        (current + beta * (current - previous)).max(0.)
    }
}

/// Along x, sensitivity is constant wherever the complete PSF x support lies
/// inside the observation box. Evaluate that span once per row, including on
/// z/y boundary faces: no separability or symmetry assumption is needed.
/// The reusable vector never exceeds one block per worker.
fn fill_inverse_sensitivity(
    psf: &Psf,
    observed: [usize; 3],
    core: Box3,
    threshold: f32,
    output: &mut Vec<f32>,
) {
    output.resize(core.len(), 0.);
    let x0 = core.start[2];
    let x1 = x0 + core.shape[2];
    let middle_start = x0.max(2 * psf.radius()[2]).min(x1);
    let middle_end = x1.min(observed[2]).max(middle_start);
    for z in 0..core.shape[0] {
        for y in 0..core.shape[1] {
            let at = (z * core.shape[1] + y) * core.shape[2];
            let row = &mut output[at..at + core.shape[2]];
            let normalization = |x| {
                let sensitivity =
                    psf.sensitivity_in_domain([core.start[0] + z, core.start[1] + y, x], observed);
                if sensitivity > threshold {
                    1. / sensitivity
                } else {
                    0.
                }
            };
            for (x, value) in row[..middle_start - x0].iter_mut().enumerate() {
                *value = normalization(x0 + x);
            }
            if middle_end > middle_start {
                row[middle_start - x0..middle_end - x0].fill(normalization(middle_start));
            }
            for (x, value) in row[middle_end - x0..].iter_mut().enumerate() {
                *value = normalization(middle_end + x);
            }
        }
    }
}

/// Load a convolution window and extrapolate in place. A whole-domain axis
/// needs no halo: its observed box already has a PSF-radius margin and the
/// ratio outside that box is zero. Other axes use overlap-save halos.
fn load_window(
    store: &dyn StateStore,
    slot: usize,
    previous: usize,
    beta: f32,
    core: Box3,
    halo: [usize; 3],
    fft_shape: [usize; 3],
    work: &mut Workspace,
) -> Result<()> {
    work.real.fill(0.);
    let shape = store.shape();
    let lo = std::array::from_fn(|a| core.start[a].saturating_sub(halo[a]));
    let hi: [usize; 3] = std::array::from_fn(|a| {
        (core.start[a] + core.shape[a])
            .saturating_add(halo[a])
            .min(shape[a])
    });
    let region = Box3 {
        start: lo,
        shape: std::array::from_fn(|a| hi[a] - lo[a]),
    };
    let current = state_read(store, slot, region)?;
    let prev = if beta > 0. {
        Some(state_read(store, previous, region)?)
    } else {
        None
    };
    let width = region.shape[2];
    for z in 0..region.shape[0] {
        for y in 0..region.shape[1] {
            let from = (z * region.shape[1] + y) * width;
            let local = [
                lo[0] + z + halo[0] - core.start[0],
                lo[1] + y + halo[1] - core.start[1],
                lo[2] + halo[2] - core.start[2],
            ];
            let to = index(local, fft_shape);
            let output = &mut work.real[to..to + width];
            let input = &current[from..from + width];
            if let Some(previous) = &prev {
                for ((out, &now), &before) in output
                    .iter_mut()
                    .zip(input)
                    .zip(&previous[from..from + width])
                {
                    *out = predictor(now, before, beta);
                }
            } else {
                output.copy_from_slice(input);
            }
        }
    }
    Ok(())
}

/// Solve with region storage. The caller supplies four scratch images of
/// `Options::latent_shape`; their contents are initialized by this function.
/// All active scratch/state/input payloads are admitted against `budget`.
/// Plans use a conservative allowance; codec implementations must declare
/// additional region scratch via their traits. No whole-volume iterative
/// executor buffers are allocated here.
pub fn solve(
    source: &dyn Source,
    store: &dyn StateStore,
    psf: &Psf,
    options: &Options,
    budget: &MemoryBudget,
) -> Result<Report> {
    solve_with_finish(source, store, psf, options, budget, |_| Ok(())).map(|(_, report)| report)
}

fn solve_with_finish<T>(
    source: &dyn Source,
    store: &dyn StateStore,
    psf: &Psf,
    options: &Options,
    budget: &MemoryBudget,
    finish: impl FnOnce(&Report) -> Result<T>,
) -> Result<(T, Report)> {
    let started = Instant::now();
    let observed = source.shape();
    let latent = options.latent_shape(observed, psf)?;
    if store.shape() != latent {
        return Err(Error::invalid(format!(
            "state shape {:?} must equal latent shape {latent:?}",
            store.shape()
        )));
    }
    let radius = psf.radius();
    let grid = options.grid(observed, psf)?;
    let block = grid.block();
    let halo = std::array::from_fn(|a| if block[a] == latent[a] { 0 } else { radius[a] });
    let fft_shape =
        std::array::from_fn(|a| super::super::fft::next_smooth_length(block[a] + 2 * halo[a]));
    let fft_voxels = checked_voxels(fft_shape)? as u64;
    let core_voxels = checked_voxels(block)? as u64;
    let resident = source
        .resident_bytes()
        .saturating_add(store.resident_bytes());
    let plan_allowance = fft_shape
        .into_iter()
        .map(|v| v as u64)
        .sum::<u64>()
        .saturating_mul(256)
        .saturating_add(1 << 20);
    // Before planning (which allocates), refuse a clearly unaffordable block.
    let io = source
        .scratch_bytes(block)
        .max(store.scratch_bytes(fft_shape));
    let lower = resident
        .saturating_add(psf.resident_bytes())
        .saturating_add(plan_allowance)
        .saturating_add(fft_voxels.saturating_mul(24))
        .saturating_add(core_voxels.saturating_mul(32))
        .saturating_add(
            fft_shape
                .into_iter()
                .map(|d| d as u64)
                .sum::<u64>()
                .saturating_mul(64),
        )
        .saturating_add(io);
    if lower > budget.total() {
        return Err(Error::invalid(format!("deconvolution block {block:?} needs at least {lower} bytes; budget {}: reduce block size or use disk state",budget.total())));
    }
    // Admission precedes FFT planning and workspace allocation. Retain this
    // lease while requesting extra worker capacity without blocking: two
    // simultaneous solvers must not each hold setup bytes while waiting for
    // the other's lease to expand their worker pool.
    let _setup_lease = budget.acquire(lower);
    let convolution = Convolution::new(psf, fft_shape)?;
    let fft_shape = convolution.fft.shape();
    let shared = convolution.spectrum_bytes() + plan_allowance + psf.resident_bytes();
    let per_worker = convolution
        .fft
        .workspace_bytes()
        .saturating_add(fft_voxels.saturating_mul(8))
        .saturating_add(core_voxels.saturating_mul(24))
        .saturating_add(io);
    let available = budget
        .total()
        .saturating_sub(resident.saturating_add(shared));
    let mut active = (available / per_worker)
        .min(options.workers as u64)
        .min(grid.n_blocks() as u64) as usize;
    if active == 0 {
        return Err(Error::invalid(format!(
            "deconvolution needs {} bytes for one worker; budget {}: reduce block size",
            resident + shared + per_worker,
            budget.total()
        )));
    }
    let desired = resident + shared + active as u64 * per_worker;
    let extra_lease = if desired > lower {
        budget.try_acquire_reclaiming(desired - lower)
    } else {
        None
    };
    if desired > lower && extra_lease.is_none() {
        active = ((lower - resident - shared) / per_worker).min(active as u64) as usize;
        if active == 0 {
            return Err(Error::invalid(
                "FFT scratch exceeds setup allowance; reduce block size",
            ));
        }
    }
    let admitted = lower + extra_lease.as_ref().map_or(0, |lease| lease.bytes());
    let headroom = admitted - (resident + shared + active as u64 * per_worker);
    let memory = MemoryUse {
        resident_input_and_state_bytes: resident,
        psf_bytes: psf.resident_bytes(),
        shared_spectrum_bytes: convolution.spectrum_bytes(),
        plan_allowance_bytes: plan_allowance + headroom,
        bytes_per_worker: per_worker,
        active_workers: active,
        admitted_bytes: admitted,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(active)
        .build()
        .map_err(Error::backend)?;
    let workspaces: Vec<_> = (0..active)
        .map(|_| {
            // The single-block cache is bounded by the chosen tile and budget.
            // Multi-block runs never retain an image-sized sensitivity field.
            let mut inverse = Vec::new();
            if grid.n_blocks() == 1 {
                let core = core_at(&grid, 0);
                fill_inverse_sensitivity(
                    psf,
                    observed,
                    core,
                    options.sensitivity_threshold,
                    &mut inverse,
                );
            }
            Mutex::new((convolution.fft.workspace(), inverse))
        })
        .collect();
    let mut sum = 0f64;
    let input_grid = BlockGrid::new(observed, block)?;
    for t in 0..input_grid.n_blocks() {
        let data = source_read(source, core_at(&input_grid, t))?;
        for value in data {
            let shifted = value + options.offset;
            if !shifted.is_finite() || shifted < 0. {
                return Err(Error::invalid(
                    "observations plus offset must be finite and nonnegative",
                ));
            }
            sum += shifted as f64;
        }
    }
    let mean = (sum / checked_voxels(observed)? as f64) as f32;
    // Initialization is itself streamed. No image-sized preprocessing copy.
    for t in 0..grid.n_blocks() {
        let core = core_at(&grid, t);
        let mut values = vec![mean.max(options.floor); core.len()];
        if options.initialization == Initialization::Identity {
            values.fill(options.floor);
            if let Some(part) = observed_part(core, radius, observed) {
                let native = Box3 {
                    start: std::array::from_fn(|a| part.start[a] - radius[a]),
                    shape: part.shape,
                };
                let data = source_read(source, native)?;
                points(part, |q, i| {
                    values[index(std::array::from_fn(|a| q[a] - core.start[a]), core.shape)] =
                        (data[i] + options.offset).max(options.floor);
                });
            }
        }
        store.write(0, core, &values)?;
        if options.method == Method::ScaledHeavyBall {
            store.write(1, core, &values)?;
        }
    }
    let setup_seconds = started.elapsed().as_secs_f64();
    let mut current = 0;
    let mut previous = 1;
    let mut next = 2;
    let mut last_error = None;
    let mut report = Report {
        iterations: 0,
        converged: false,
        poisson_divergence: 0.,
        current_slot: 0,
        latent_shape: latent,
        observed_start: radius,
        transform_shape: fft_shape,
        block_shape: block,
        blocks: grid.n_blocks(),
        memory,
        setup_seconds,
        forward_seconds: 0.,
        adjoint_seconds: 0.,
    };
    for iteration in 1..=options.stopping.maximum() {
        // Fixed-count runs expose only the final pre-update divergence. Avoid
        // an unused logarithm per observed voxel on their earlier passes.
        // Relative stopping still evaluates the metric on every pass.
        let measure_error = matches!(options.stopping, Stopping::Relative { .. })
            || iteration == options.stopping.maximum();
        let beta = if options.method == Method::ScaledHeavyBall {
            ((iteration - 1) as f32 / (iteration as f32 + 2.)).min(options.alpha_max)
        } else {
            0.
        };
        let timer = Instant::now();
        let partials = pool.install(|| {
            (0..active)
                .into_par_iter()
                .map(|worker| -> Result<f64> {
                    let mut held = workspaces[worker].lock().map_err(Error::backend)?;
                    let (work, _) = &mut *held;
                    let mut error = 0f64;
                    for t in (worker..grid.n_blocks()).step_by(active) {
                        let core = core_at(&grid, t);
                        load_window(store, current, previous, beta, core, halo, fft_shape, work)?;
                        convolution.apply(work, false)?;
                        let mut ratio = vec![0.; core.len()];
                        if let Some(part) = observed_part(core, radius, observed) {
                            let data = source_read(
                                source,
                                Box3 {
                                    start: std::array::from_fn(|a| part.start[a] - radius[a]),
                                    shape: part.shape,
                                },
                            )?;
                            let width = part.shape[2];
                            for z in 0..part.shape[0] {
                                for y in 0..part.shape[1] {
                                    let local = [
                                        part.start[0] + z - core.start[0],
                                        part.start[1] + y - core.start[1],
                                        part.start[2] - core.start[2],
                                    ];
                                    let prediction_at = index(
                                        std::array::from_fn(|a| local[a] + halo[a]),
                                        fft_shape,
                                    );
                                    let ratio_at = index(local, core.shape);
                                    let data_at = (z * part.shape[1] + y) * width;
                                    let predictions =
                                        &work.real[prediction_at..prediction_at + width];
                                    let values = &data[data_at..data_at + width];
                                    let ratios = &mut ratio[ratio_at..ratio_at + width];
                                    for ((out, &blurred), &raw) in
                                        ratios.iter_mut().zip(predictions).zip(values)
                                    {
                                        *out =
                                            (raw + options.offset) / blurred.max(options.epsilon);
                                    }
                                    if measure_error {
                                        for (&blurred, &raw) in predictions.iter().zip(values) {
                                            let p = blurred.max(options.epsilon) as f64;
                                            let d = (raw + options.offset) as f64;
                                            error +=
                                                if d > 0. { d * (d / p).ln() - d + p } else { p };
                                        }
                                    }
                                }
                            }
                        }
                        store.write(3, core, &ratio)?;
                    }
                    Ok(error)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let error = partials.iter().sum::<f64>().max(0.);
        report.forward_seconds += timer.elapsed().as_secs_f64();
        let timer = Instant::now();
        pool.install(|| {
            (0..active)
                .into_par_iter()
                .map(|worker| -> Result<()> {
                    let mut held = workspaces[worker].lock().map_err(Error::backend)?;
                    let (work, inverse) = &mut *held;
                    for t in (worker..grid.n_blocks()).step_by(active) {
                        let core = core_at(&grid, t);
                        load_window(store, 3, 3, 0., core, halo, fft_shape, work)?;
                        convolution.apply(work, true)?;
                        let mut output = state_read(store, current, core)?;
                        let before = if beta > 0. {
                            Some(state_read(store, previous, core)?)
                        } else {
                            None
                        };
                        if grid.n_blocks() > 1 {
                            fill_inverse_sensitivity(
                                psf,
                                observed,
                                core,
                                options.sensitivity_threshold,
                                inverse,
                            );
                        }
                        let width = core.shape[2];
                        for z in 0..core.shape[0] {
                            for y in 0..core.shape[1] {
                                let at = (z * core.shape[1] + y) * width;
                                let blurred_at =
                                    index([z + halo[0], y + halo[1], halo[2]], fft_shape);
                                let row = &mut output[at..at + width];
                                let correction = &work.real[blurred_at..blurred_at + width];
                                let normalization = &inverse[at..at + width];
                                if let Some(before) = &before {
                                    for (((out, &last), &blurred), &norm) in row
                                        .iter_mut()
                                        .zip(&before[at..at + width])
                                        .zip(correction)
                                        .zip(normalization)
                                    {
                                        *out = if norm > 0. {
                                            (predictor(*out, last, beta) * blurred.max(0.) * norm)
                                                .max(options.floor)
                                        } else {
                                            options.floor
                                        };
                                    }
                                } else {
                                    for ((out, &blurred), &norm) in
                                        row.iter_mut().zip(correction).zip(normalization)
                                    {
                                        *out = if norm > 0. {
                                            (*out * blurred.max(0.) * norm).max(options.floor)
                                        } else {
                                            options.floor
                                        };
                                    }
                                }
                            }
                        }
                        if output.iter().fold(false, |bad, v| bad | !v.is_finite()) {
                            return Err(Error::invalid(
                                "deconvolution estimate overflowed: rescale input intensities",
                            ));
                        }
                        store.write(next, core, &output)?;
                    }
                    Ok(())
                })
                .collect::<Result<Vec<_>>>()
        })?;
        report.adjoint_seconds += timer.elapsed().as_secs_f64();
        let retired = previous;
        previous = current;
        current = next;
        next = retired;
        report.iterations = iteration;
        report.current_slot = current;
        report.poisson_divergence = error;
        if let Stopping::Relative {
            tolerance, minimum, ..
        } = options.stopping
        {
            if iteration >= minimum
                && last_error.is_some_and(|last: f64| {
                    (last - error).abs() <= tolerance * error.max(options.epsilon as f64)
                })
            {
                report.converged = true;
                break;
            }
        }
        last_error = Some(error);
    }
    // In-memory result materialization belongs to the admitted solve, while
    // worker buffers and state are still charged. Disk export is a separately
    // admitted operation because its persistent state occupies no host RAM.
    let output = finish(&report)?;
    Ok((output, report))
}

impl Source for Array3<f32> {
    fn shape(&self) -> [usize; 3] {
        [self.shape()[0], self.shape()[1], self.shape()[2]]
    }
    fn resident_bytes(&self) -> u64 {
        (self.len() * 4) as u64
    }
    fn read(&self, region: Box3) -> Result<Vec<f32>> {
        region.check(Source::shape(self))?;
        let mut data = Vec::with_capacity(region.len());
        if let Some(input) = self.as_slice() {
            let shape = Source::shape(self);
            for z in region.start[0]..region.start[0] + region.shape[0] {
                for y in region.start[1]..region.start[1] + region.shape[1] {
                    let begin = index([z, y, region.start[2]], shape);
                    data.extend_from_slice(&input[begin..begin + region.shape[2]]);
                }
            }
        } else {
            points(region, |q, _| data.push(self[q]));
        }
        Ok(data)
    }
}

struct ResidentState {
    shape: [usize; 3],
    slots: [RwLock<Vec<f32>>; 4],
}
impl StateStore for ResidentState {
    fn shape(&self) -> [usize; 3] {
        self.shape
    }
    fn resident_bytes(&self) -> u64 {
        (self.shape.iter().product::<usize>() * 16) as u64
    }
    fn read(&self, slot: usize, region: Box3) -> Result<Vec<f32>> {
        region.check(self.shape)?;
        let data = self
            .slots
            .get(slot)
            .ok_or_else(|| Error::invalid("unknown state slot"))?
            .read()
            .map_err(Error::backend)?;
        if data.len() != self.shape.iter().product::<usize>() {
            return Err(Error::invalid(
                "resident deconvolution state has not been initialized",
            ));
        }
        let mut result = Vec::with_capacity(region.len());
        for z in region.start[0]..region.start[0] + region.shape[0] {
            for y in region.start[1]..region.start[1] + region.shape[1] {
                let begin = index([z, y, region.start[2]], self.shape);
                result.extend_from_slice(&data[begin..begin + region.shape[2]]);
            }
        }
        Ok(result)
    }
    fn write(&self, slot: usize, region: Box3, values: &[f32]) -> Result<()> {
        region.check(self.shape)?;
        if values.len() != region.len() {
            return Err(Error::invalid("state write size mismatch"));
        }
        let mut data = self
            .slots
            .get(slot)
            .ok_or_else(|| Error::invalid("unknown state slot"))?
            .write()
            .map_err(Error::backend)?;
        if data.is_empty() {
            // Allocate only after solve has acquired its memory lease.
            data.resize(self.shape.iter().product(), f32::NAN);
        }
        if region.is_empty() {
            return Ok(());
        }
        let mut rows = values.chunks_exact(region.shape[2]);
        for z in region.start[0]..region.start[0] + region.shape[0] {
            for y in region.start[1]..region.start[1] + region.shape[1] {
                let begin = index([z, y, region.start[2]], self.shape);
                data[begin..begin + region.shape[2]].copy_from_slice(rows.next().unwrap());
            }
        }
        Ok(())
    }
}

/// Convenience resident adapter. For large images use `solve` with disk state.
/// The budget includes the borrowed input and all four resident state images.
pub fn deconvolve(
    input: &Array3<f32>,
    psf: &Psf,
    options: &Options,
    budget: &MemoryBudget,
) -> Result<(Array3<f32>, Report)> {
    let observed = Source::shape(input);
    let shape = options.latent_shape(observed, psf)?;
    let n = checked_voxels(shape)?;
    if (n as u64)
        .saturating_mul(16)
        .saturating_add(input.resident_bytes())
        > budget.total()
    {
        return Err(Error::invalid(
            "resident deconvolution state exceeds budget: use disk state or a larger budget",
        ));
    }
    let store = ResidentState {
        shape,
        slots: std::array::from_fn(|_| RwLock::new(Vec::new())),
    };
    solve_with_finish(input, &store, psf, options, budget, |report| {
        let mut result = state_read(
            &store,
            report.current_slot,
            Box3 {
                start: report.observed_start,
                shape: observed,
            },
        )?;
        for value in &mut result {
            *value = (*value - options.offset).max(0.);
        }
        Array3::from_shape_vec(observed, result).map_err(Error::backend)
    })
}
