// SPDX-License-Identifier: MIT
use super::{fit_gaussian, gaussian_patch, model::size, FitOptions, FitStatus, GaussianFit};
use crate::{
    assemble::ImageId,
    fragment::{
        BlockOutput, BlockView, Coverage, FragmentOp, FragmentOutput, SeamFold, SidecarSize,
    },
    op::SourceInput,
    ops::deconvolution::Psf,
    sidecar::Lifecycle,
    table::{Column, RowBuilder, Schema, Value},
    Dtype, Error, Reach, Result, SourceBlocks,
};
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BeadOptions {
    pub fit: FitOptions,
    pub fit_radius: [usize; 3],
    pub psf_radius: [usize; 3],
    /// Box exclusion radius in pixels: reject both candidates in a crowded pair.
    pub isolation_radius: [usize; 3],
    pub minimum_response: f64,
    pub minimum_flux: f64,
    pub maximum_reduced_deviance: f64,
    /// Pixels at or above this raw intensity reject the entire fitting window.
    pub saturation: Option<f64>,
}
impl Default for BeadOptions {
    fn default() -> Self {
        Self {
            fit: FitOptions::default(),
            fit_radius: [7; 3],
            psf_radius: [4; 3],
            isolation_radius: [15; 3],
            minimum_response: 5.,
            minimum_flux: 100.,
            maximum_reduced_deviance: 5.,
            saturation: None,
        }
    }
}
fn odd(radius: [usize; 3]) -> Result<[usize; 3]> {
    let mut shape = [0; 3];
    for a in 0..3 {
        shape[a] = radius[a]
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| Error::invalid("bead window overflow"))?;
    }
    size(shape)?;
    Ok(shape)
}
impl BeadOptions {
    pub fn validate(&self) -> Result<()> {
        self.fit.validate()?;
        odd(self.fit_radius)?;
        odd(self.psf_radius)?;
        if !self.minimum_response.is_finite()
            || self.minimum_response <= 0.
            || !self.minimum_flux.is_finite()
            || self.minimum_flux <= 0.
            || !self.maximum_reduced_deviance.is_finite()
            || self.maximum_reduced_deviance <= 0.
            || self.saturation.is_some_and(|v| !v.is_finite() || v <= 0.)
            || (0..3).any(|a| {
                self.fit_radius[a] < 2
                    || self.psf_radius[a] == 0
                    || self.isolation_radius[a] < self.fit_radius[a]
                    || self.isolation_radius[a]
                        .checked_add(1)
                        .and_then(|v| v.checked_mul(2))
                        .is_none()
                    || self.fit.maximum_shift >= self.fit_radius[a] as f64
                    || self.psf_radius[a] as f64 + self.fit.maximum_shift + 1.
                        > self.fit_radius[a] as f64
            })
        {
            return Err(Error::invalid("invalid bead selection: positive thresholds, isolation >= fit radius, and fit radius >= PSF radius + maximum shift + 1 required"));
        }
        Ok(())
    }
    pub fn psf_shape(&self) -> Result<[usize; 3]> {
        odd(self.psf_radius)
    }
    pub fn halo(&self) -> [usize; 3] {
        std::array::from_fn(|a| self.fit_radius[a].max(self.isolation_radius[a] + 1))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Rejection {
    Accepted = 0,
    Edge = 1,
    Crowded = 2,
    Saturated = 3,
    InvalidData = 4,
    FitFailed = 5,
    Quality = 6,
}

/// Small mergeable calibration state, independent of image extent and bead count.
/// Beads contribute equal weight after background subtraction and flux scaling.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PsfAccumulator {
    pub version: u32,
    pub shape: [usize; 3],
    pub candidates: u64,
    pub counts: [u64; 7],
    pub sigma_sum: [f64; 3],
    empirical_sum: Vec<f64>,
    model_sum: Vec<f64>,
}
impl PsfAccumulator {
    pub fn new(shape: [usize; 3]) -> Result<Self> {
        if shape.iter().any(|d| d % 2 == 0) {
            return Err(Error::invalid("PSF accumulator needs odd extents"));
        }
        let n = size(shape)?;
        Ok(Self {
            version: 1,
            shape,
            candidates: 0,
            counts: [0; 7],
            sigma_sum: [0.; 3],
            empirical_sum: vec![0.; n],
            model_sum: vec![0.; n],
        })
    }
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        let n = size(self.shape)?;
        if other.version != 1
            || self.version != 1
            || self.shape != other.shape
            || other.empirical_sum.len() != n
            || other.model_sum.len() != n
            || other
                .empirical_sum
                .iter()
                .chain(&other.model_sum)
                .any(|v| !v.is_finite())
        {
            return Err(Error::invalid("incompatible or corrupt PSF accumulator"));
        }
        self.candidates = self
            .candidates
            .checked_add(other.candidates)
            .ok_or_else(|| Error::invalid("bead count overflow"))?;
        for i in 0..7 {
            self.counts[i] = self.counts[i]
                .checked_add(other.counts[i])
                .ok_or_else(|| Error::invalid("bead count overflow"))?;
        }
        for a in 0..3 {
            self.sigma_sum[a] += other.sigma_sum[a];
        }
        for (a, b) in self.empirical_sum.iter_mut().zip(&other.empirical_sum) {
            *a += b;
        }
        for (a, b) in self.model_sum.iter_mut().zip(&other.model_sum) {
            *a += b;
        }
        Ok(())
    }
    /// Return empirical then mean-model PSF. Negative empirical averages are
    /// projected to zero only after pooling, not independently for each bead.
    /// Trilinear patch alignment broadens the measured PSF slightly.
    pub fn psfs(&self) -> Result<(Psf, Psf)> {
        if self.counts[0] == 0 {
            return Err(Error::invalid(
                "no accepted beads; inspect diagnostics and selection settings",
            ));
        }
        let empirical = Psf::from_vec(
            self.shape,
            self.empirical_sum
                .iter()
                .map(|v| v.max(0.) as f32)
                .collect(),
        )?;
        let model = Psf::from_vec(
            self.shape,
            self.model_sum.iter().map(|v| *v as f32).collect(),
        )?;
        Ok((empirical, model))
    }
    pub fn mean_sigma(&self) -> Option<[f64; 3]> {
        (self.counts[0] > 0).then(|| self.sigma_sum.map(|v| v / self.counts[0] as f64))
    }
    fn add(&mut self, patch: &[f64], shape: [usize; 3], fit: &GaussianFit) -> Result<()> {
        let center = self.shape.map(|d| (d / 2) as f64);
        let model = gaussian_patch(self.shape, center, fit.sigma, 1., 0.)?;
        let total: f64 = model.iter().sum();
        let mut i = 0;
        for z in 0..self.shape[0] {
            for y in 0..self.shape[1] {
                for x in 0..self.shape[2] {
                    let q = [z, y, x];
                    let p = std::array::from_fn(|a| fit.center[a] + q[a] as f64 - center[a]);
                    self.empirical_sum[i] += (linear(patch, shape, p)? - fit.background) / fit.flux;
                    self.model_sum[i] += model[i] / total;
                    i += 1;
                }
            }
        }
        for a in 0..3 {
            self.sigma_sum[a] += fit.sigma[a];
        }
        Ok(())
    }
}
fn linear(data: &[f64], shape: [usize; 3], p: [f64; 3]) -> Result<f64> {
    if (0..3).any(|a| !p[a].is_finite() || p[a] < 0. || p[a] + 1. >= shape[a] as f64) {
        return Err(Error::invalid(
            "aligned PSF sampling exceeds fitting window",
        ));
    }
    let lo = p.map(|v| v.floor() as usize);
    let f = std::array::from_fn::<_, 3, _>(|a| p[a] - lo[a] as f64);
    let mut result = 0.;
    for bits in 0..8 {
        let q = std::array::from_fn::<_, 3, _>(|a| lo[a] + usize::from(bits & (1 << a) != 0));
        let w: f64 = (0..3)
            .map(|a| {
                if bits & (1 << a) != 0 {
                    f[a]
                } else {
                    1. - f[a]
                }
            })
            .product();
        result += w * data[(q[0] * shape[1] + q[1]) * shape[2] + q[2]];
    }
    Ok(result)
}
pub fn bead_schema() -> Schema {
    Schema::new(
        ["accepted", "rejection", "fit_status", "iterations"]
            .map(Column::u64)
            .into_iter()
            .chain(
                [
                    "response",
                    "z",
                    "y",
                    "x",
                    "sigma_z",
                    "sigma_y",
                    "sigma_x",
                    "flux",
                    "background",
                    "reduced_deviance",
                    "se_z",
                    "se_y",
                    "se_x",
                ]
                .map(Column::f64),
            )
            .chain([Column::u64("has_uncertainty")])
            .collect(),
    )
    .expect("constant bead schema")
}

/// Detect strict response maxima, reject crowded windows, and fit raw pixels.
/// All candidate decisions use a fixed voxel halo; no global candidate list or
/// volume-sized calibration state is retained. Plateau maxima are not selected.
pub struct BeadFitOp {
    raw: ImageId,
    raw_dtype: Dtype,
    options: BeadOptions,
    rows: String,
    partials: String,
    schema: Schema,
}
impl BeadFitOp {
    pub fn new(
        raw: ImageId,
        raw_dtype: Dtype,
        options: BeadOptions,
        rows: impl Into<String>,
        partials: impl Into<String>,
    ) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            raw,
            raw_dtype,
            options,
            rows: rows.into(),
            partials: partials.into(),
            schema: bead_schema(),
        })
    }
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
}
fn peak(
    response: &Array3<f64>,
    q: [usize; 3],
    origin: [usize; 3],
    volume: [usize; 3],
    threshold: f64,
) -> bool {
    let v = response[q];
    if !v.is_finite() || v < threshold {
        return false;
    }
    let shape = response.shape();
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let d = [dz, dy, dx];
                if d == [0; 3] {
                    continue;
                }
                let p = std::array::from_fn::<_, 3, _>(|a| q[a] as isize + d[a]);
                if (0..3).any(|a| {
                    p[a] + (origin[a] as isize) < 0
                        || p[a] + origin[a] as isize >= volume[a] as isize
                }) {
                    continue;
                }
                if (0..3).any(|a| p[a] < 0 || p[a] >= shape[a] as isize) {
                    return false;
                }
                if response[p.map(|v| v as usize)] >= v {
                    return false;
                }
            }
        }
    }
    true
}
impl FragmentOp for BeadFitOp {
    fn name(&self) -> &'static str {
        "isolated bead PSF fits"
    }
    fn reach(&self, a: usize, _: usize) -> usize {
        self.options.halo()[a]
    }
    fn reads_pixels(&self) -> bool {
        true
    }
    fn writes_pixels(&self) -> bool {
        false
    }
    fn source_inputs(&self, _: [usize; 3]) -> Vec<SourceInput> {
        vec![
            SourceInput::new(self.raw, Reach::symmetric(self.options.halo()))
                .holding(self.raw_dtype),
        ]
    }
    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }
    fn outputs(&self) -> Vec<FragmentOutput> {
        vec![
            FragmentOutput::new(&self.rows, Lifecycle::Persistent, Coverage::EveryBlock)
                .sized(SidecarSize::row_table(&self.schema, 1)),
            FragmentOutput::new(&self.partials, Lifecycle::Persistent, Coverage::EveryBlock),
        ]
    }
    fn scratch_bytes(&self, read: [usize; 3]) -> u64 {
        let n = read
            .into_iter()
            .fold(1u64, |n, d| n.saturating_mul(d as u64));
        n.saturating_mul(128)
            .saturating_add(size(odd(self.options.fit_radius).unwrap()).unwrap() as u64 * 64)
            .saturating_add(size(self.options.psf_shape().unwrap()).unwrap() as u64 * 128)
            .saturating_add(65536)
    }
    fn cost_per_voxel(&self) -> f64 {
        2e-6
    }
    fn apply(&self, _: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid("bead fitting requires raw source pixels"))
    }
    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let response = at.pixels()?.as_array()?.widened();
        let raw = sources.get(self.raw.index())?.as_array()?.widened();
        if response.shape() != raw.shape() {
            return Err(Error::invalid("raw and response fitting windows differ"));
        }
        let origin = std::array::from_fn(|a| at.read.start[a]);
        let volume = at.volume();
        let shape: [usize; 3] = response.shape().try_into().unwrap();
        let mut candidates = Array3::from_elem(shape, false);
        for z in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    let q = [z, y, x];
                    candidates[q] =
                        peak(&response, q, origin, volume, self.options.minimum_response);
                }
            }
        }
        let mut accumulator = PsfAccumulator::new(self.options.psf_shape()?)?;
        let mut rows = RowBuilder::new(Arc::new(self.schema.clone()));
        let fit_shape = odd(self.options.fit_radius)?;
        for z in at.core.start[0]..at.core.start[0] + at.core.shape[0] {
            for y in at.core.start[1]..at.core.start[1] + at.core.shape[1] {
                for x in at.core.start[2]..at.core.start[2] + at.core.shape[2] {
                    let anchor = [z, y, x];
                    let q = std::array::from_fn(|a| anchor[a] - origin[a]);
                    if !candidates[q] {
                        continue;
                    }
                    let mut rejection = Rejection::Accepted;
                    let mut fit = None;
                    if (0..3).any(|a| {
                        anchor[a] < self.options.fit_radius[a]
                            || anchor[a] + self.options.fit_radius[a] >= volume[a]
                    }) {
                        rejection = Rejection::Edge;
                    } else {
                        let lo = std::array::from_fn::<_, 3, _>(|a| {
                            q[a].saturating_sub(self.options.isolation_radius[a])
                        });
                        let hi = std::array::from_fn::<_, 3, _>(|a| {
                            (q[a] + self.options.isolation_radius[a] + 1).min(shape[a])
                        });
                        'crowding: for a in lo[0]..hi[0] {
                            for b in lo[1]..hi[1] {
                                for c in lo[2]..hi[2] {
                                    if [a, b, c] != q && candidates[[a, b, c]] {
                                        rejection = Rejection::Crowded;
                                        break 'crowding;
                                    }
                                }
                            }
                        }
                        if rejection == Rejection::Accepted {
                            let mut patch = Vec::with_capacity(size(fit_shape)?);
                            let start = std::array::from_fn::<_, 3, _>(|a| {
                                q[a] - self.options.fit_radius[a]
                            });
                            for a in 0..fit_shape[0] {
                                for b in 0..fit_shape[1] {
                                    for c in 0..fit_shape[2] {
                                        patch.push(raw[[start[0] + a, start[1] + b, start[2] + c]]);
                                    }
                                }
                            }
                            if patch.iter().any(|v| !v.is_finite() || *v < 0.) {
                                rejection = Rejection::InvalidData;
                            } else if self
                                .options
                                .saturation
                                .is_some_and(|limit| patch.iter().any(|v| *v >= limit))
                            {
                                rejection = Rejection::Saturated;
                            } else {
                                let result = fit_gaussian(&patch, fit_shape, &self.options.fit)?;
                                if result.status != FitStatus::Converged {
                                    rejection = Rejection::FitFailed;
                                } else if result.at_constraint
                                    || result.flux < self.options.minimum_flux
                                    || result.reduced_deviance
                                        > self.options.maximum_reduced_deviance
                                {
                                    rejection = Rejection::Quality;
                                }
                                if rejection == Rejection::Accepted {
                                    accumulator.add(&patch, fit_shape, &result)?;
                                }
                                fit = Some(result);
                            }
                        }
                    }
                    accumulator.candidates += 1;
                    accumulator.counts[rejection as usize] += 1;
                    let mut values = vec![
                        Value::U64(u64::from(rejection == Rejection::Accepted)),
                        Value::U64(rejection as u64),
                        Value::U64(fit.as_ref().map_or(0, |f| match f.status {
                            FitStatus::Converged => 1,
                            FitStatus::IterationLimit => 2,
                            FitStatus::NoSignal => 3,
                            FitStatus::InvalidData => 4,
                            FitStatus::Singular => 5,
                        })),
                        Value::U64(fit.as_ref().map_or(0, |f| f.iterations as u64)),
                        Value::F64(response[q]),
                    ];
                    let center = fit.as_ref().map_or(anchor.map(|v| v as f64), |f| {
                        std::array::from_fn(|a| {
                            anchor[a] as f64 + f.center[a] - self.options.fit_radius[a] as f64
                        })
                    });
                    values.extend(center.map(Value::F64));
                    values.extend(fit.as_ref().map_or([0.; 3], |f| f.sigma).map(Value::F64));
                    values.extend(
                        [
                            fit.as_ref().map_or(0., |f| f.flux),
                            fit.as_ref().map_or(0., |f| f.background),
                            fit.as_ref().map_or(0., |f| f.reduced_deviance),
                        ]
                        .map(Value::F64),
                    );
                    values.extend(
                        fit.as_ref()
                            .and_then(|f| f.position_se)
                            .unwrap_or([0.; 3])
                            .map(Value::F64),
                    );
                    values.push(Value::U64(u64::from(
                        fit.as_ref().is_some_and(|f| f.position_se.is_some()),
                    )));
                    rows.push(anchor, &values)?;
                }
            }
        }
        Ok(
            BlockOutput::fragment(&self.rows, rows.encode()).with_fragment(
                &self.partials,
                serde_json::to_vec(&accumulator).map_err(Error::backend)?,
            ),
        )
    }
}
