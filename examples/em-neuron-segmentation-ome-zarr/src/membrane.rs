//! Preprocessing and membrane evidence (PLAN.md sections 1 and 3).
//!
//! The order is: per-slice intensity normalisation, slice alignment, optional
//! destriping and edge-enhancing diffusion, then a multi-scale *dark-sheet*
//! Hessian response blended with plain darkness. Every step is a blockflow
//! op; this file holds the order and the EM-specific parameters.
//!
//! The membrane map is in [0, 1]: 1 = certainly membrane.

use blockflow::op::Anchor;
use blockflow::ops::destripe::{destripe_into, DestripeParams};
use blockflow::ops::diffuse::{diffuse_into, DiffusionModel, DiffusionParams, Diffusivity};
use blockflow::ops::element::{ElementShape, StructuringElement};
use blockflow::ops::morphology::erode_grey_into;
use blockflow::ops::ridge::{ridge_response_into, PlateResponse, Polarity, ScaleSpace};
use blockflow::ops::slice_normalise::{
    apply_slice_mapping_into, slice_mapping, slice_statistics, SliceStatisticsParams, SliceTarget,
};
use blockflow::ops::stack_align::{
    apply_slice_shifts_into, estimate_slice_shifts, Detrend, SliceShiftParams,
};
use blockflow::Result;
use ndarray::{Array3, ArrayView3, Zip};
use serde::{Deserialize, Serialize};

use crate::baseline::smooth;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreprocessParams {
    /// Percentiles mapped to 0 and 1 per slice.
    pub percentiles: [f64; 2],
    /// Running-median width (odd) of the per-slice levels; 0 maps every slice
    /// to the fixed range directly.
    pub level_smoothing: usize,
    /// Align consecutive slices (translation); `None` skips it.
    pub align_max_shift: Option<usize>,
    /// Destripe stripes running along this in-plane angle (radians from the
    /// row axis); `None` skips it.
    pub destripe_angle: Option<f64>,
    /// Edge-enhancing diffusion iterations; 0 skips it.
    pub diffusion_iterations: usize,
    pub diffusion_contrast: f64,
}

impl PreprocessParams {
    pub fn em_start() -> Self {
        Self {
            percentiles: [0.5, 99.5],
            level_smoothing: 0,
            align_max_shift: Some(8),
            destripe_angle: None,
            diffusion_iterations: 0,
            diffusion_contrast: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MembraneParams {
    pub spacing: [f64; 3],
    /// In-plane scales (voxels); the z scale is divided by the z spacing.
    pub scales: Vec<f64>,
    pub gamma: f64,
    /// PlateResponse sensitivities (line, blob, strength).
    pub plate: [f64; 3],
    /// The sheet response is divided by this percentile of itself.
    pub sheet_percentile: f64,
    /// Weight of the sheet response vs plain darkness:
    /// `m = w * sheet + (1 - w) * darkness`.
    pub sheet_weight: f64,
    /// Sigma of the final smoothing of `m`.
    pub sigma: [f64; 3],
    /// Distractor suppression (PLAN.md 3): dark structures *thicker* than a
    /// membrane survive a grey opening of the darkness with a ball of this
    /// in-plane radius (z radius scaled by spacing); membranes do not. 0
    /// disables it.
    #[serde(default)]
    pub organelle_radius: usize,
    /// Opened darkness above this marks an organelle.
    #[serde(default)]
    pub organelle_darkness: f64,
    /// Inside organelles (dilated by one voxel) the membrane value is
    /// multiplied by `1 - organelle_suppression`.
    #[serde(default)]
    pub organelle_suppression: f64,
    /// A trained pixel forest (`pixel_rf::save`); when set, its membrane
    /// probability is blended in: `m = w * forest + (1 - w) * classical`.
    #[serde(default)]
    pub forest: Option<String>,
    #[serde(default)]
    pub forest_weight: f64,
}

impl MembraneParams {
    pub fn em_start() -> Self {
        Self {
            spacing: crate::SPACING,
            scales: vec![1.0, 1.5, 2.5],
            gamma: 1.0,
            plate: [0.5, 0.5, 0.05],
            sheet_percentile: 99.0,
            sheet_weight: 0.6,
            sigma: [0.5, 0.7, 0.7],
            organelle_radius: 0,
            organelle_darkness: 0.6,
            organelle_suppression: 0.8,
            forest: None,
            forest_weight: 1.0,
        }
    }
}

/// Raw u16 -> preprocessed f64 in roughly [0, 1] (bright cytoplasm high),
/// and the mask of valid (non-padding) voxels after alignment.
pub fn preprocess(
    raw: ArrayView3<'_, u16>,
    params: &PreprocessParams,
) -> Result<(Array3<f64>, Array3<bool>)> {
    let shape = raw.raw_dim();
    let stats = slice_statistics(
        raw,
        None,
        &SliceStatisticsParams::new(params.percentiles[0], params.percentiles[1], true, 1)?,
    )?;
    let target = if params.level_smoothing > 1 {
        SliceTarget::Smoothed {
            width: params.level_smoothing | 1,
        }
    } else {
        SliceTarget::Fixed {
            low: 0.0,
            high: 1.0,
        }
    };
    let mapping = slice_mapping(&stats, target)?;
    let mut normalised = Array3::zeros(shape);
    apply_slice_mapping_into(raw, &mapping, 0, true, normalised.view_mut())?;
    if params.level_smoothing > 1 {
        // Smoothed targets keep the stack's own scale; bring it to [0, 1].
        let valid = raw.mapv(|v| v != 0);
        let p = crate::sample::masked_percentiles(
            normalised.view(),
            valid.view(),
            &params.percentiles,
        )?;
        let span = (p[1] - p[0]).max(1e-9);
        normalised.mapv_inplace(|v| (v - p[0]) / span);
    }
    let mut valid = raw.mapv(|v| v != 0);
    let mut values = normalised;

    if let Some(max_shift) = params.align_max_shift {
        let shifts = estimate_slice_shifts(
            values.view(),
            &SliceShiftParams::new([max_shift; 2], None, Detrend::Linear)?,
        )?;
        let anchor = Anchor::whole([shape[0], shape[1], shape[2]]);
        let mut aligned = Array3::zeros(shape);
        apply_slice_shifts_into(
            values.view(),
            &shifts,
            f64::NAN,
            &anchor,
            aligned.view_mut(),
        )?;
        valid = Zip::from(&aligned)
            .and(&valid)
            .map_collect(|v, _| v.is_finite());
        aligned.mapv_inplace(|v| if v.is_finite() { v } else { 0.0 });
        values = aligned;
    }
    if let Some(angle) = params.destripe_angle {
        let mut out = Array3::zeros(shape);
        destripe_into(
            values.view(),
            &DestripeParams::new(angle, 0.03, 0.03, 0.01, [16, 16])?,
            out.view_mut(),
        )?;
        values = out;
    }
    if params.diffusion_iterations > 0 {
        let model = DiffusionModel::EdgeEnhancing {
            diffusivity: Diffusivity::Weickert,
            contrast: params.diffusion_contrast,
        };
        let spacing = crate::SPACING;
        let dt = 0.9 * blockflow::ops::diffuse::max_stable_dt(&model, spacing);
        let diffusion = DiffusionParams::new(model, [0.5, 1.0, 1.0], spacing, dt, 3.0)?;
        let mut out = Array3::zeros(shape);
        diffuse_into(
            values.view(),
            &diffusion,
            params.diffusion_iterations,
            out.view_mut(),
        )?;
        values = out;
    }
    Zip::from(&mut values).and(&valid).for_each(|v, &keep| {
        if !keep {
            *v = 0.0
        }
    });
    Ok((values, valid))
}

/// Preprocessed intensity -> membrane probability in [0, 1].
pub fn membrane_map(
    values: ArrayView3<'_, f64>,
    valid: ArrayView3<'_, bool>,
    params: &MembraneParams,
) -> Result<Array3<f64>> {
    let scales = params
        .scales
        .iter()
        .map(|&s| [s / params.spacing[0] * params.spacing[1], s, s])
        .collect();
    let space = ScaleSpace::new(scales, 3.0, params.gamma)?;
    let response = PlateResponse::new(
        params.plate[0],
        params.plate[1],
        params.plate[2],
        Polarity::Valley,
    )?;
    let mut sheet = Array3::zeros(values.raw_dim());
    ridge_response_into(values, &space, &response, sheet.view_mut(), None)?;
    let p = crate::sample::masked_percentiles(sheet.view(), valid, &[params.sheet_percentile])?[0]
        .max(1e-9);
    let mut m = Zip::from(&sheet)
        .and(values)
        .and(valid)
        .map_collect(|&s, &v, &keep| {
            if !keep {
                return 1.0;
            }
            let sheet = (s / p).min(1.0);
            let dark = (1.0 - v).clamp(0.0, 1.0);
            params.sheet_weight * sheet + (1.0 - params.sheet_weight) * dark
        });
    if params.organelle_radius > 0 && params.organelle_suppression > 0.0 {
        let organelles = organelle_mask(values, params)?;
        Zip::from(&mut m).and(&organelles).for_each(|v, &inside| {
            if inside {
                *v *= 1.0 - params.organelle_suppression;
            }
        });
    }
    m = smooth(m.view(), params.sigma)?;
    if let Some(path) = &params.forest {
        let (forest, training) = crate::pixel_rf::load(std::path::Path::new(path))?;
        let rf = crate::pixel_rf::predict(values, std::sync::Arc::new(forest), &training)?;
        let w = params.forest_weight;
        Zip::from(&mut m)
            .and(&rf)
            .and(valid)
            .for_each(|v, &p, &keep| {
                *v = if keep { w * p + (1.0 - w) * *v } else { 1.0 };
            });
    }
    m.mapv_inplace(|v| v.clamp(0.0, 1.0));
    Ok(m)
}

/// Voxels of dark structures thicker than a membrane (mitochondria, myelin,
/// dense organelles), dilated by one voxel: the grey opening of the darkness
/// with a ball, thresholded. Uses blockflow's grey erosion (dilation is the
/// erosion of the negation).
pub fn organelle_mask(
    values: ArrayView3<'_, f64>,
    params: &MembraneParams,
) -> Result<Array3<bool>> {
    let r = params.organelle_radius;
    let rz = ((r as f64) * params.spacing[1] / params.spacing[0]).round() as usize;
    let ball = StructuringElement::from_radius(ElementShape::Ellipsoid, [rz, r, r]);
    let dark = smooth(values.mapv(|v| 1.0 - v).view(), [0.3, 0.7, 0.7])?;
    let mut eroded = Array3::zeros(dark.raw_dim());
    erode_grey_into(dark.view(), &ball, eroded.view_mut())?;
    let negated = eroded.mapv(|v| -v);
    let mut opened = Array3::zeros(dark.raw_dim());
    erode_grey_into(negated.view(), &ball, opened.view_mut())?;
    let thick = opened.mapv(|v| -v > params.organelle_darkness);
    // One-voxel dilation so the organelle's own rim is covered too.
    let unit = StructuringElement::from_radius(ElementShape::Box, [1, 1, 1]);
    let as_float = thick.mapv(|t| if t { -1.0 } else { 0.0 });
    let mut grown = Array3::zeros(dark.raw_dim());
    erode_grey_into(as_float.view(), &unit, grown.view_mut())?;
    Ok(grown.mapv(|v| v < -0.5))
}
