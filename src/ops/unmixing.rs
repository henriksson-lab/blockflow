// SPDX-License-Identifier: MIT
//! Calibrated nonnegative spectral unmixing with active-set NNLS and QR solves.
use super::mixing::TupleKernel;
use crate::{Dtype, Error, Result};
use serde::{Deserialize, Serialize};

// Modified Gram–Schmidt with a second orthogonalization pass. Small fixed
// spectral matrices only; rank/conditioning checks are explicit at construction.
fn qr(a: &[f64], rows: usize, cols: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut q = a.to_vec();
    let mut r = vec![0.; cols * cols];
    for j in 0..cols {
        for _ in 0..2 {
            for k in 0..j {
                let dot = (0..rows)
                    .map(|i| q[i * cols + k] * q[i * cols + j])
                    .sum::<f64>();
                r[k * cols + j] += dot;
                for i in 0..rows {
                    q[i * cols + j] -= dot * q[i * cols + k];
                }
            }
        }
        let norm = (0..rows)
            .map(|i| q[i * cols + j].powi(2))
            .sum::<f64>()
            .sqrt();
        if !norm.is_finite() || norm <= 1e-14 {
            return None;
        }
        r[j * cols + j] = norm;
        for i in 0..rows {
            q[i * cols + j] /= norm;
        }
    }
    Some((q, r))
}
fn back(r: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.; n];
    for i in (0..n).rev() {
        x[i] = (b[i] - (i + 1..n).map(|j| r[i * n + j] * x[j]).sum::<f64>()) / r[i * n + i];
    }
    x
}
fn triangular_condition(r: &[f64], n: usize) -> f64 {
    let norm = (0..n)
        .map(|j| (0..n).map(|i| r[i * n + j].abs()).sum::<f64>())
        .fold(0., f64::max);
    let inverse = (0..n)
        .map(|j| {
            let mut b = vec![0.; n];
            b[j] = 1.;
            back(r, &b, n).iter().map(|v| v.abs()).sum::<f64>()
        })
        .fold(0., f64::max);
    norm * inverse
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NnlsSolution {
    pub coefficients: Vec<f64>,
    pub residual_norm: f64,
    pub kkt_violation: f64,
    pub iterations: usize,
    pub converged: bool,
}
#[derive(Clone, Debug)]
pub struct NnlsModel {
    rows: usize,
    cols: usize,
    a: Vec<f64>,
    weighted: Vec<f64>,
    sqrt_weights: Vec<f64>,
    condition: f64,
}
impl NnlsModel {
    /// Row-major detector-by-component nonnegative matrix. Weights are detector
    /// residual precisions; the reported residual norm uses those weights.
    pub fn new(
        rows: usize,
        cols: usize,
        a: Vec<f64>,
        weights: Vec<f64>,
        maximum_condition: f64,
    ) -> Result<Self> {
        if rows == 0
            || cols == 0
            || cols > 16
            || rows > 64
            || rows < cols
            || a.len() != rows * cols
            || weights.len() != rows
            || a.iter().any(|v| !v.is_finite() || *v < 0.)
            || weights.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !maximum_condition.is_finite()
            || maximum_condition < 1.
        {
            return Err(Error::invalid("NNLS needs 1..16 components, at most 64 detectors, detectors >= components, finite nonnegative matrix and positive weights"));
        }
        let sqrt_weights: Vec<_> = weights.iter().map(|v| v.sqrt()).collect();
        let mut weighted = a.clone();
        for i in 0..rows {
            for j in 0..cols {
                weighted[i * cols + j] *= sqrt_weights[i];
            }
        }
        let (_, r) = qr(&weighted, rows, cols)
            .ok_or_else(|| Error::invalid("spectral matrix is rank deficient"))?;
        let condition = triangular_condition(&r, cols);
        if !condition.is_finite() || condition > maximum_condition {
            return Err(Error::invalid(format!(
                "spectral QR factor condition {condition} exceeds {maximum_condition}"
            )));
        }
        Ok(Self {
            rows,
            cols,
            a,
            weighted,
            sqrt_weights,
            condition,
        })
    }
    pub fn detectors(&self) -> usize {
        self.rows
    }
    pub fn components(&self) -> usize {
        self.cols
    }
    /// Exact 1-norm condition number of the QR triangular factor, not an SVD
    /// condition number of the rectangular acquisition matrix.
    pub fn triangular_condition_1(&self) -> f64 {
        self.condition
    }
    pub fn matrix(&self) -> &[f64] {
        &self.a
    }
    fn least_squares(&self, b: &[f64], passive: &[bool]) -> Option<Vec<f64>> {
        let indices: Vec<_> = (0..self.cols).filter(|&j| passive[j]).collect();
        let n = indices.len();
        let mut result = vec![0.; self.cols];
        if n == 0 {
            return Some(result);
        }
        let a: Vec<_> = (0..self.rows)
            .flat_map(|i| {
                indices
                    .iter()
                    .map(move |&j| self.weighted[i * self.cols + j])
            })
            .collect();
        let (q, r) = qr(&a, self.rows, n)?;
        let qt: Vec<_> = (0..n)
            .map(|j| (0..self.rows).map(|i| q[i * n + j] * b[i]).sum())
            .collect();
        for (&index, value) in indices.iter().zip(back(&r, &qt, n)) {
            result[index] = value;
        }
        Some(result)
    }
    /// Solve min ||sqrt(W)(A x - b)||², x >= 0. Negative observations after
    /// background subtraction are permitted. Iterates are certified by KKT.
    pub fn solve(&self, observation: &[f64]) -> Result<NnlsSolution> {
        if observation.len() != self.rows || observation.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "NNLS observations must match detector count and be finite",
            ));
        }
        let b: Vec<_> = observation
            .iter()
            .zip(&self.sqrt_weights)
            .map(|(v, w)| v * w)
            .collect();
        if b.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("weighted observations overflow"));
        }
        let norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        let anorm = self.weighted.iter().map(|v| v * v).sum::<f64>().sqrt();
        let tolerance = 1e-10 * (norm * anorm).max(1.);
        let xtol = 1e-12 * norm.max(1.) / anorm.max(1e-20);
        let mut x = vec![0.; self.cols];
        let mut passive = vec![false; self.cols];
        let mut iterations = 0;
        for _ in 0..(30 * self.cols * self.cols) {
            iterations += 1;
            let residual: Vec<_> = (0..self.rows)
                .map(|i| {
                    b[i] - (0..self.cols)
                        .map(|j| self.weighted[i * self.cols + j] * x[j])
                        .sum::<f64>()
                })
                .collect();
            let gradient: Vec<_> = (0..self.cols)
                .map(|j| {
                    (0..self.rows)
                        .map(|i| self.weighted[i * self.cols + j] * residual[i])
                        .sum::<f64>()
                })
                .collect();
            let entering = (0..self.cols)
                .filter(|&j| !passive[j] && gradient[j] > tolerance)
                .max_by(|&j, &k| gradient[j].total_cmp(&gradient[k]));
            let Some(entering) = entering else {
                break;
            };
            passive[entering] = true;
            for _ in 0..(3 * self.cols + 1) {
                let Some(z) = self.least_squares(&b, &passive) else {
                    break;
                };
                if (0..self.cols).all(|j| !passive[j] || z[j] > xtol) {
                    x = z;
                    break;
                }
                let alpha = (0..self.cols)
                    .filter(|&j| passive[j] && z[j] <= xtol)
                    .map(|j| x[j] / (x[j] - z[j]))
                    .filter(|v| v.is_finite())
                    .fold(1., f64::min);
                for j in 0..self.cols {
                    x[j] += alpha * (z[j] - x[j]);
                    if passive[j] && x[j] <= xtol {
                        x[j] = 0.;
                        passive[j] = false;
                    }
                }
            }
        }
        let residual: Vec<_> = (0..self.rows)
            .map(|i| {
                (0..self.cols)
                    .map(|j| self.weighted[i * self.cols + j] * x[j])
                    .sum::<f64>()
                    - b[i]
            })
            .collect();
        let kkt = (0..self.cols)
            .map(|j| {
                let g = (0..self.rows)
                    .map(|i| self.weighted[i * self.cols + j] * residual[i])
                    .sum::<f64>();
                if x[j] > xtol {
                    g.abs()
                } else {
                    (-g).max(0.)
                }
            })
            .fold(0., f64::max);
        let residual_norm = residual.iter().map(|v| v * v).sum::<f64>().sqrt();
        let converged = kkt <= tolerance * 10.
            && x.iter().all(|v| v.is_finite() && *v >= 0.)
            && residual_norm.is_finite();
        Ok(NnlsSolution {
            coefficients: x,
            residual_norm,
            kkt_violation: kkt,
            iterations,
            converged,
        })
    }
}
/// Normalize each blank-subtracted pure-component spectrum to unit detector
/// sum. Abundances then have units of total detected signal over all channels.
/// Small negative control means are projected to zero before normalization.
pub fn calibrate_spectra(background: &[f64], control_means: &[Vec<f64>]) -> Result<Vec<f64>> {
    if background.is_empty()
        || background.iter().any(|v| !v.is_finite())
        || control_means.is_empty()
    {
        return Err(Error::invalid("missing/nonfinite spectral controls"));
    }
    let rows = background.len();
    let cols = control_means.len();
    let mut a = vec![0.; rows * cols];
    for (j, control) in control_means.iter().enumerate() {
        if control.len() != rows || control.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "control channel count mismatch or nonfinite mean",
            ));
        }
        let spectrum: Vec<_> = control
            .iter()
            .zip(background)
            .map(|(v, b)| (v - b).max(0.))
            .collect();
        let sum: f64 = spectrum.iter().sum();
        if !sum.is_finite() || sum <= 0. {
            return Err(Error::invalid("control has no signal above blank"));
        }
        for i in 0..rows {
            a[i * cols + j] = spectrum[i] / sum;
        }
    }
    Ok(a)
}
/// Inputs: raw detector images. Outputs: components, weighted residual norm,
/// KKT violation, optimizer iterations, validity. Invalid/nonconverged abundance
/// estimates are NaN, not silently returned as zero abundance.
pub struct NnlsKernel {
    model: NnlsModel,
    background: Vec<f64>,
    saturation: Option<f64>,
}
impl NnlsKernel {
    pub fn new(model: NnlsModel, background: Vec<f64>, saturation: Option<f64>) -> Result<Self> {
        if background.len() != model.rows
            || background.iter().any(|v| !v.is_finite())
            || saturation.is_some_and(|v| !v.is_finite())
        {
            return Err(Error::invalid("invalid unmixing background or saturation"));
        }
        Ok(Self {
            model,
            background,
            saturation,
        })
    }
}
impl TupleKernel for NnlsKernel {
    fn name(&self) -> &'static str {
        "nonnegative spectral unmixing"
    }
    fn n_inputs(&self) -> usize {
        self.model.rows
    }
    fn n_outputs(&self) -> usize {
        self.model.cols + 4
    }
    fn accepts(&self, d: Dtype) -> bool {
        d == Dtype::F64
    }
    fn cost_per_voxel(&self) -> f64 {
        (self.model.rows * self.model.cols * self.model.cols * 20) as f64
    }
    fn apply_f32(&self, _: &[&[f32]], _: &mut [&mut [f32]], _: usize, _: usize) {
        unreachable!("NNLS requires f64");
    }
    fn apply_f64(&self, input: &[&[f64]], output: &mut [&mut [f64]], from: usize, len: usize) {
        let n = self.model.cols;
        let mut b = vec![0.; self.model.rows];
        let mut result = vec![f64::NAN; n + 4];
        for i in 0..len {
            let valid = input
                .iter()
                .all(|v| v[i].is_finite() && !self.saturation.is_some_and(|s| v[i] >= s));
            result.fill(f64::NAN);
            result[n + 2] = 0.;
            result[n + 3] = 0.;
            if valid {
                for j in 0..self.model.rows {
                    b[j] = input[j][i] - self.background[j];
                }
                if let Ok(s) = self.model.solve(&b) {
                    if s.converged {
                        result[..n].copy_from_slice(&s.coefficients);
                        result[n + 3] = 1.;
                    }
                    result[n] = s.residual_norm;
                    result[n + 1] = s.kkt_violation;
                    result[n + 2] = s.iterations as f64;
                }
            }
            for (o, out) in output.iter_mut().enumerate() {
                out[i] = result[from + o];
            }
        }
    }
}

/// Small calibration reduction over co-located detector images, selecting each
/// position jointly across channels so missing/saturated pixels cannot bias a
/// spectrum by changing one channel's sample population.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpectrumSummary {
    pub count: u64,
    pub rejected: u64,
    pub sums: Vec<f64>,
}
impl SpectrumSummary {
    pub fn new(channels: usize) -> Self {
        Self {
            count: 0,
            rejected: 0,
            sums: vec![0.; channels],
        }
    }
    pub fn merge(&mut self, b: &Self) -> Result<()> {
        if b.sums.len() != self.sums.len() || b.sums.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("incompatible spectrum summary"));
        }
        self.count = self
            .count
            .checked_add(b.count)
            .ok_or_else(|| Error::invalid("control count overflow"))?;
        self.rejected = self
            .rejected
            .checked_add(b.rejected)
            .ok_or_else(|| Error::invalid("control count overflow"))?;
        for (a, b) in self.sums.iter_mut().zip(&b.sums) {
            *a += b;
        }
        Ok(())
    }
    pub fn mean(&self) -> Result<Vec<f64>> {
        if self.count == 0 {
            return Err(Error::invalid("no usable control pixels"));
        }
        Ok(self.sums.iter().map(|v| v / self.count as f64).collect())
    }
}
pub struct SpectrumSummaryOp {
    sources: Vec<crate::assemble::ImageId>,
    background: Vec<f64>,
    minimum_signal: Option<f64>,
    saturation: Option<f64>,
    stream: String,
}
impl SpectrumSummaryOp {
    /// `sources` are all detector images except the primary phase input.
    pub fn new(
        sources: Vec<crate::assemble::ImageId>,
        background: Vec<f64>,
        minimum_signal: Option<f64>,
        saturation: Option<f64>,
        stream: impl Into<String>,
    ) -> Result<Self> {
        if background.len() != sources.len() + 1
            || background.iter().any(|v| !v.is_finite())
            || minimum_signal.is_some_and(|v| !v.is_finite() || v < 0.)
            || saturation.is_some_and(|v| !v.is_finite())
        {
            return Err(Error::invalid("invalid spectral control selection"));
        }
        Ok(Self {
            sources,
            background,
            minimum_signal,
            saturation,
            stream: stream.into(),
        })
    }
}
impl crate::fragment::FragmentOp for SpectrumSummaryOp {
    fn name(&self) -> &'static str {
        "spectral control summary"
    }
    fn reach(&self, _: usize, _: usize) -> usize {
        0
    }
    fn reads_pixels(&self) -> bool {
        true
    }
    fn writes_pixels(&self) -> bool {
        false
    }
    fn source_inputs(&self, _: [usize; 3]) -> Vec<crate::op::SourceInput> {
        self.sources
            .iter()
            .map(|&id| crate::op::SourceInput::voxelwise(id).holding(Dtype::F64))
            .collect()
    }
    fn seam_fold(&self) -> Option<crate::fragment::SeamFold> {
        Some(crate::fragment::SeamFold::Unordered)
    }
    fn outputs(&self) -> Vec<crate::fragment::FragmentOutput> {
        vec![crate::fragment::FragmentOutput::new(
            &self.stream,
            crate::sidecar::Lifecycle::Persistent,
            crate::fragment::Coverage::EveryBlock,
        )]
    }
    fn apply(&self, at: &crate::fragment::BlockView<'_>) -> Result<crate::fragment::BlockOutput> {
        self.apply_with(at, crate::SourceBlocks::none())
    }
    fn apply_with(
        &self,
        at: &crate::fragment::BlockView<'_>,
        sources: crate::SourceBlocks<'_>,
    ) -> Result<crate::fragment::BlockOutput> {
        let mut arrays = vec![at.pixels()?.as_array()?];
        for id in &self.sources {
            arrays.push(sources.get(id.index())?.as_array()?);
        }
        let views = arrays
            .iter()
            .map(|v| v.view::<f64>())
            .collect::<Result<Vec<_>>>()?;
        let slices = views
            .iter()
            .map(|v| {
                v.to_slice()
                    .ok_or_else(|| Error::invalid("noncontiguous control block"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut summary = SpectrumSummary::new(arrays.len());
        for i in 0..slices[0].len() {
            let valid = slices
                .iter()
                .all(|v| v[i].is_finite() && !self.saturation.is_some_and(|s| v[i] >= s));
            let signal = slices
                .iter()
                .zip(&self.background)
                .map(|(v, b)| v[i] - b)
                .sum::<f64>();
            if !valid || self.minimum_signal.is_some_and(|minimum| signal < minimum) {
                summary.rejected += 1;
                continue;
            }
            summary.count += 1;
            for (sum, v) in summary.sums.iter_mut().zip(&slices) {
                *sum += v[i];
            }
        }
        Ok(crate::fragment::BlockOutput::fragment(
            &self.stream,
            serde_json::to_vec(&summary).map_err(Error::backend)?,
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_and_nonnegative_active_constraints() {
        let a = vec![0.8, 0.1, 0.15, 0.3, 0.05, 0.6];
        let m = NnlsModel::new(3, 2, a.clone(), vec![1.; 3], 1e6).unwrap();
        for truth in [[0., 0.], [30., 0.], [0., 42.], [12., 19.]] {
            let b: Vec<_> = (0..3)
                .map(|i| a[2 * i] * truth[0] + a[2 * i + 1] * truth[1])
                .collect();
            let s = m.solve(&b).unwrap();
            assert!(s.converged, "{s:?}");
            for (x, y) in s.coefficients.iter().zip(truth) {
                assert!((x - y).abs() < 1e-8);
            }
        }
        let s = m.solve(&[-2., -1., -3.]).unwrap();
        assert!(s.converged);
        assert_eq!(s.coefficients, vec![0., 0.]);
        assert!(NnlsModel::new(2, 2, vec![1., 1., 2., 2.], vec![1.; 2], 1e6).is_err());
        assert!(m.solve(&[f64::NAN, 1., 1.]).is_err());
    }
    #[test]
    fn two_component_oracle_enumerates_all_active_faces() {
        let a = [1., 0.4, 0.2, 1., 0.5, 0.3];
        let m = NnlsModel::new(3, 2, a.to_vec(), vec![1.; 3], 1e6).unwrap();
        for k in 0..50 {
            let b = [
                (k % 7) as f64 - 2.,
                (k % 11) as f64 - 3.,
                (k % 5) as f64 - 1.,
            ];
            let aa = a.iter().step_by(2).map(|v| v * v).sum::<f64>();
            let bb = a.iter().skip(1).step_by(2).map(|v| v * v).sum::<f64>();
            let ab = (0..3).map(|i| a[2 * i] * a[2 * i + 1]).sum::<f64>();
            let ay = (0..3).map(|i| a[2 * i] * b[i]).sum::<f64>();
            let by = (0..3).map(|i| a[2 * i + 1] * b[i]).sum::<f64>();
            let mut choices = vec![[0., 0.], [(ay / aa).max(0.), 0.], [0., (by / bb).max(0.)]];
            let both = [
                (ay * bb - by * ab) / (aa * bb - ab * ab),
                (by * aa - ay * ab) / (aa * bb - ab * ab),
            ];
            if both.iter().all(|v| *v >= 0.) {
                choices.push(both);
            }
            let objective = |x: [f64; 2]| {
                (0..3)
                    .map(|i| (a[2 * i] * x[0] + a[2 * i + 1] * x[1] - b[i]).powi(2))
                    .sum::<f64>()
            };
            let best = choices
                .into_iter()
                .map(objective)
                .fold(f64::INFINITY, f64::min);
            let s = m.solve(&b).unwrap();
            assert!(s.converged);
            assert!((s.residual_norm.powi(2) - best).abs() < 1e-8, "{s:?}");
        }
    }
    #[test]
    fn control_calibration_units_and_conditioning() {
        let a = calibrate_spectra(&[10., 20.], &[vec![90., 40.], vec![20., 110.]]).unwrap();
        assert_eq!(a, vec![0.8, 0.1, 0.2, 0.9]);
        assert!(calibrate_spectra(&[10., 20.], &[vec![9., 19.]]).is_err());
        assert!(NnlsModel::new(2, 2, vec![1., 1., 1., 1.00000001], vec![1.; 2], 100.).is_err());
    }
}
