// SPDX-License-Identifier: MIT
//! Streaming repeat-frame moments and per-pixel photon-transfer calibration.
//! Intensities are ADU. Gain output is electrons/ADU; dark variance is ADU².
use super::mixing::TupleKernel;
use crate::{Dtype, Error, Result};
use serde::{Deserialize, Serialize};

/// Numerically stable, mergeable scalar moments (unbiased sample variance).
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Moments {
    pub count: u64,
    pub mean: f64,
    pub m2: f64,
}
impl Moments {
    pub fn add(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(Error::invalid("nonfinite moment sample"));
        }
        self.count = self
            .count
            .checked_add(1)
            .filter(|n| *n <= 1 << 53)
            .ok_or_else(|| Error::invalid("moment sample count exceeds exact f64 range"))?;
        let d = value - self.mean;
        self.mean += d / self.count as f64;
        self.m2 += d * (value - self.mean);
        Ok(())
    }
    pub fn merge(&mut self, b: Self) -> Result<()> {
        if b.count == 0 {
            return Ok(());
        }
        if self.count == 0 {
            *self = b;
            return Ok(());
        }
        let n = self
            .count
            .checked_add(b.count)
            .filter(|n| *n <= 1 << 53)
            .ok_or_else(|| Error::invalid("moment count overflow"))?;
        let d = b.mean - self.mean;
        self.m2 += b.m2 + d * d * (self.count as f64 * b.count as f64 / n as f64);
        self.mean += d * b.count as f64 / n as f64;
        self.count = n;
        Ok(())
    }
    pub fn variance(self) -> f64 {
        if self.count < 2 {
            f64::NAN
        } else {
            (self.m2 / (self.count - 1) as f64).max(0.)
        }
    }
}
/// Input tuple: this batch's repeat frames, optionally previous mean/variance/count.
/// Output tuple: mean, unbiased variance, count. Invalid/saturated samples are
/// skipped independently at each pixel; no zero sample is invented.
pub struct RepeatMomentsKernel {
    frames: usize,
    previous: bool,
    saturation: Option<f64>,
}
impl RepeatMomentsKernel {
    pub fn new(frames: usize, previous: bool, saturation: Option<f64>) -> Result<Self> {
        if frames == 0 || frames > 16 || saturation.is_some_and(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "repeat batch must have 1..16 frames and finite saturation threshold",
            ));
        }
        Ok(Self {
            frames,
            previous,
            saturation,
        })
    }
    fn value(&self, inputs: &[&[f64]], i: usize) -> [f64; 3] {
        let mut m = Moments::default();
        if self.previous {
            let n = inputs[self.frames + 2][i];
            if !n.is_finite() || n < 0. || n.fract() != 0. || n > (1u64 << 53) as f64 {
                return [f64::NAN; 3];
            }
            m.count = n as u64;
            if m.count > 0 {
                m.mean = inputs[self.frames][i];
            }
            if m.count > 1 {
                m.m2 = inputs[self.frames + 1][i] * (m.count - 1) as f64;
            }
            if !m.mean.is_finite() || !m.m2.is_finite() || m.m2 < 0. {
                return [f64::NAN; 3];
            }
        }
        for frame in &inputs[..self.frames] {
            let v = frame[i];
            if v.is_finite() && !self.saturation.is_some_and(|s| v >= s) && m.add(v).is_err() {
                return [f64::NAN; 3];
            }
        }
        [
            if m.count == 0 { f64::NAN } else { m.mean },
            m.variance(),
            m.count as f64,
        ]
    }
}
impl TupleKernel for RepeatMomentsKernel {
    fn name(&self) -> &'static str {
        "repeat moments"
    }
    fn accepts(&self, d: Dtype) -> bool {
        d == Dtype::F64
    }
    fn n_inputs(&self) -> usize {
        self.frames + if self.previous { 3 } else { 0 }
    }
    fn n_outputs(&self) -> usize {
        3
    }
    fn cost_per_voxel(&self) -> f64 {
        self.frames as f64 * 8.
    }
    fn apply_f32(&self, _: &[&[f32]], _: &mut [&mut [f32]], _: usize, _: usize) {
        unreachable!("repeat moments require f64");
    }
    fn apply_f64(&self, inputs: &[&[f64]], outputs: &mut [&mut [f64]], from: usize, len: usize) {
        for i in 0..len {
            let v = self.value(inputs, i);
            for (o, out) in outputs.iter_mut().enumerate() {
                out[i] = v[from + o];
            }
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraEstimate {
    pub gain_e_per_adu: f64,
    pub read_noise_e: f64,
    pub variance_intercept: f64,
    pub r_squared: f64,
    pub usable_levels: usize,
    pub valid: bool,
}
/// Fit variance(ADU²) against mean-minus-dark(ADU), with a free intercept.
/// Same exposure/temperature and stable illumination are required across repeats.
pub fn photon_transfer(
    dark_variance: f64,
    levels: &[(f64, f64)],
    minimum_signal: f64,
    minimum_r2: f64,
) -> CameraEstimate {
    let points: Vec<_> = levels
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite() && *x >= minimum_signal && *y >= 0.)
        .collect();
    let mut r = CameraEstimate {
        gain_e_per_adu: f64::NAN,
        read_noise_e: f64::NAN,
        variance_intercept: f64::NAN,
        r_squared: f64::NAN,
        usable_levels: points.len(),
        valid: false,
    };
    if points.len() < 3 || !dark_variance.is_finite() || dark_variance < 0. {
        return r;
    }
    let n = points.len() as f64;
    let mx = points.iter().map(|v| v.0).sum::<f64>() / n;
    let my = points.iter().map(|v| v.1).sum::<f64>() / n;
    let xx = points.iter().map(|v| (v.0 - mx).powi(2)).sum::<f64>();
    let yy = points.iter().map(|v| (v.1 - my).powi(2)).sum::<f64>();
    let xy = points.iter().map(|v| (v.0 - mx) * (v.1 - my)).sum::<f64>();
    if xx <= f64::EPSILON * mx.powi(2).max(1.) || yy <= 0. {
        return r;
    }
    let slope = xy / xx;
    r.variance_intercept = my - slope * mx;
    r.r_squared = (xy * xy / (xx * yy)).clamp(0., 1.);
    if slope > 0. && slope.is_finite() && r.r_squared >= minimum_r2 {
        r.gain_e_per_adu = 1. / slope;
        r.read_noise_e = dark_variance.sqrt() / slope;
        r.valid = r.gain_e_per_adu.is_finite() && r.read_noise_e.is_finite();
    }
    r
}
/// Input: dark mean/variance/count, then mean/variance/count for each flat level.
/// Output: gain e/ADU, offset ADU, read-noise e, variance intercept ADU², R²,
/// number of usable levels, validity (0/1). Invalid estimates remain NaN.
pub struct CameraCalibrationKernel {
    levels: usize,
    minimum_count: usize,
    minimum_signal: f64,
    minimum_r2: f64,
}
impl CameraCalibrationKernel {
    pub fn new(
        levels: usize,
        minimum_count: usize,
        minimum_signal: f64,
        minimum_r2: f64,
    ) -> Result<Self> {
        if !(3..=16).contains(&levels)
            || minimum_count < 2
            || !minimum_signal.is_finite()
            || minimum_signal <= 0.
            || !minimum_r2.is_finite()
            || !(0. ..=1.).contains(&minimum_r2)
        {
            return Err(Error::invalid("camera calibration needs 3..16 flat levels, >=2 repeats, positive signal threshold and R² in [0,1]"));
        }
        Ok(Self {
            levels,
            minimum_count,
            minimum_signal,
            minimum_r2,
        })
    }
}
impl TupleKernel for CameraCalibrationKernel {
    fn name(&self) -> &'static str {
        "camera photon transfer"
    }
    fn accepts(&self, d: Dtype) -> bool {
        d == Dtype::F64
    }
    fn n_inputs(&self) -> usize {
        3 * (self.levels + 1)
    }
    fn n_outputs(&self) -> usize {
        7
    }
    fn cost_per_voxel(&self) -> f64 {
        self.levels as f64 * 20.
    }
    fn apply_f32(&self, _: &[&[f32]], _: &mut [&mut [f32]], _: usize, _: usize) {
        unreachable!("camera calibration requires f64");
    }
    fn apply_f64(&self, input: &[&[f64]], output: &mut [&mut [f64]], from: usize, len: usize) {
        let mut points = Vec::with_capacity(self.levels);
        for i in 0..len {
            points.clear();
            let offset = input[0][i];
            for level in 0..self.levels {
                let at = 3 + 3 * level;
                if input[at + 2][i] >= self.minimum_count as f64 {
                    points.push((input[at][i] - offset, input[at + 1][i]));
                }
            }
            let estimate = photon_transfer(
                if input[2][i] >= self.minimum_count as f64 {
                    input[1][i]
                } else {
                    f64::NAN
                },
                &points,
                self.minimum_signal,
                self.minimum_r2,
            );
            let v = [
                estimate.gain_e_per_adu,
                offset,
                estimate.read_noise_e,
                estimate.variance_intercept,
                estimate.r_squared,
                estimate.usable_levels as f64,
                f64::from(estimate.valid),
            ];
            for (o, out) in output.iter_mut().enumerate() {
                out[i] = v[from + o];
            }
        }
    }
}
/// Inputs: raw ADU, offset ADU, gain e/ADU, calibration-valid. Outputs corrected
/// electrons and validity. Negative dark-corrected values are deliberately kept.
pub struct ApplyCameraKernel {
    saturation: Option<f64>,
}
impl ApplyCameraKernel {
    pub fn new(saturation: Option<f64>) -> Result<Self> {
        if saturation.is_some_and(|v| !v.is_finite()) {
            return Err(Error::invalid("invalid saturation"));
        }
        Ok(Self { saturation })
    }
}
impl TupleKernel for ApplyCameraKernel {
    fn name(&self) -> &'static str {
        "apply camera calibration"
    }
    fn accepts(&self, d: Dtype) -> bool {
        d == Dtype::F64
    }
    fn n_inputs(&self) -> usize {
        4
    }
    fn n_outputs(&self) -> usize {
        2
    }
    fn cost_per_voxel(&self) -> f64 {
        5.
    }
    fn apply_f32(&self, _: &[&[f32]], _: &mut [&mut [f32]], _: usize, _: usize) {
        unreachable!("camera correction requires f64");
    }
    fn apply_f64(&self, input: &[&[f64]], output: &mut [&mut [f64]], from: usize, len: usize) {
        for i in 0..len {
            let valid = input[3][i] == 1.
                && input[..3].iter().all(|v| v[i].is_finite())
                && input[2][i] > 0.
                && !self.saturation.is_some_and(|s| input[0][i] >= s);
            let corrected = (input[0][i] - input[1][i]) * input[2][i];
            let valid = valid && corrected.is_finite();
            let v = [if valid { corrected } else { f64::NAN }, f64::from(valid)];
            for (o, out) in output.iter_mut().enumerate() {
                out[i] = v[from + o];
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moments_merge_high_offset_and_unbiased_variance() {
        let values = [1e10 - 3., 1e10 - 1., 1e10 + 1., 1e10 + 3.];
        let mut a = Moments::default();
        let mut b = a;
        for &v in &values[..2] {
            a.add(v).unwrap();
        }
        for &v in &values[2..] {
            b.add(v).unwrap();
        }
        a.merge(b).unwrap();
        assert_eq!(a.mean, 1e10);
        assert!((a.variance() - 20. / 3.).abs() < 1e-10);
        assert!(Moments::default().variance().is_nan());
        assert!(a.add(f64::NAN).is_err());
    }
    #[test]
    fn transfer_recovers_units_and_rejects_nonphysical_curves() {
        let p = [(10., 21.), (50., 101.), (100., 201.)];
        let r = photon_transfer(1., &p, 1., 0.9);
        assert!(r.valid);
        assert!((r.gain_e_per_adu - 0.5).abs() < 1e-12);
        assert!((r.read_noise_e - 0.5).abs() < 1e-12);
        assert!((r.variance_intercept - 1.).abs() < 1e-12);
        assert!(!photon_transfer(1., &[(1., 3.), (2., 2.), (3., 1.)], 0., 0.).valid);
    }
    #[test]
    fn repeat_batch_counts_and_signed_correction() {
        let k = RepeatMomentsKernel::new(3, false, Some(10.)).unwrap();
        let data = [vec![1., f64::NAN], vec![3., 11.], vec![5., 2.]];
        let input: Vec<_> = data.iter().map(Vec::as_slice).collect();
        let mut m = [0.; 2];
        let mut v = m;
        let mut n = m;
        k.apply_f64(&input, &mut [&mut m, &mut v, &mut n], 0, 2);
        assert_eq!(m, [3., 2.]);
        assert_eq!(n, [3., 1.]);
        assert_eq!(v[0], 4.);
        assert!(v[1].is_nan());
        let mut out = [0.];
        ApplyCameraKernel::new(None).unwrap().apply_f64(
            &[&[9.], &[10.], &[2.], &[1.]],
            &mut [&mut out],
            0,
            1,
        );
        assert_eq!(out, [-2.]);
    }
}
