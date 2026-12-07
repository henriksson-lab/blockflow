//! Voxel-level lattice refinement (PLAN.md 4b) of an agglomerated labelling,
//! with blockflow's `ops::label_energy`: membrane-weighted Potts boundary,
//! piecewise-constant appearance, a curvature-like smoothing bias, and the
//! hard topology constraint so thin processes cannot be cut.

use blockflow::ops::label_energy::{
    refine_labels, AnnealingSchedule, LabelEnergy, LabelEnergyParams, SweepStats,
};
use blockflow::Result;
use ndarray::{Array3, ArrayView3};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefineParams {
    pub spacing: [f64; 3],
    pub beta: f64,
    pub alpha: f64,
    pub epsilon: f64,
    /// 0 disables the appearance term.
    pub lambda_data: f64,
    pub sigma_data: f64,
    /// 0 disables the smoothing bias.
    pub lambda_smooth: f64,
    pub smooth_threshold: u32,
    pub topology: bool,
    pub icm_before: usize,
    pub t0: f64,
    pub decay: f64,
    pub annealing: usize,
    pub icm_after: usize,
    /// Run the sweeps on the GPU (`blockflow::gpu::label_energy`, labels
    /// identical to the CPU path). Needs the `gpu` feature; ignored without.
    #[serde(default)]
    pub gpu: bool,
}

impl RefineParams {
    pub fn em_start() -> Self {
        Self {
            spacing: crate::SPACING,
            beta: 1.0,
            alpha: 2.0,
            epsilon: 0.05,
            lambda_data: 0.0,
            sigma_data: 0.15,
            lambda_smooth: 0.3,
            smooth_threshold: 10,
            topology: true,
            icm_before: 2,
            t0: 0.05,
            decay: 0.8,
            annealing: 6,
            icm_after: 2,
            gpu: false,
        }
    }
}

/// The energy and annealing schedule `params` describe; `with_data` turns on
/// the appearance term. Shared with the out-of-core run.
pub fn energy_and_schedule(
    params: &RefineParams,
    with_data: bool,
) -> Result<(LabelEnergy, AnnealingSchedule)> {
    let mut energy_params =
        LabelEnergyParams::new(params.spacing, params.beta, params.alpha, params.epsilon)
            .with_smoothing(params.lambda_smooth, params.smooth_threshold);
    if with_data {
        energy_params = energy_params.with_data(params.lambda_data, params.sigma_data);
    }
    if !params.topology {
        energy_params = energy_params.with_topology(None);
    }
    let energy = LabelEnergy::new(energy_params)?;
    let schedule = AnnealingSchedule::new(
        params.icm_before,
        params.t0,
        params.decay,
        params.annealing,
        params.icm_after,
    )?;
    Ok((energy, schedule))
}

/// `membrane` in [0, 1]; `appearance` e.g. the normalised, smoothed raw.
pub fn refine(
    labels: ArrayView3<'_, u32>,
    membrane: ArrayView3<'_, f64>,
    appearance: Option<ArrayView3<'_, f64>>,
    params: &RefineParams,
) -> Result<(Array3<u32>, Vec<SweepStats>)> {
    let with_data = params.lambda_data > 0.0 && appearance.is_some();
    let (energy, schedule) = energy_and_schedule(params, with_data)?;
    let appearance = if params.lambda_data > 0.0 {
        appearance
    } else {
        None
    };
    #[cfg(feature = "gpu")]
    if params.gpu && blockflow::gpu::available() {
        return blockflow::gpu::label_energy::refine_labels_gpu(
            &energy, labels, membrane, appearance, &schedule,
        );
    }
    refine_labels(&energy, labels, membrane, appearance, &schedule)
}
