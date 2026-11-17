// SPDX-License-Identifier: MIT
//! Independent damped Fisher-scoring fit of a pixel-integrated Gaussian.
use super::model::{axis, size};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
const P: usize = 8;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitOptions {
    /// Initial z,y,x widths in pixels; all three widths are fitted independently.
    pub initial_sigma: [f64; 3],
    pub minimum_sigma: f64,
    pub maximum_sigma: [f64; 3],
    /// Maximum allowed center displacement from the supplied integer candidate.
    pub maximum_shift: f64,
    pub maximum_iterations: usize,
    pub tolerance: f64,
}
impl Default for FitOptions {
    fn default() -> Self {
        Self {
            initial_sigma: [1.6, 1., 1.],
            minimum_sigma: 0.4,
            maximum_sigma: [3.; 3],
            maximum_shift: 1.5,
            maximum_iterations: 80,
            tolerance: 1e-7,
        }
    }
}
impl FitOptions {
    pub fn validate(&self) -> Result<()> {
        if !self.minimum_sigma.is_finite()
            || self.minimum_sigma < 0.4
            || !self.maximum_shift.is_finite()
            || self.maximum_shift <= 0.
            || self.maximum_iterations == 0
            || !self.tolerance.is_finite()
            || self.tolerance <= 0.
            || (0..3).any(|a| {
                !self.maximum_sigma[a].is_finite()
                    || self.maximum_sigma[a] <= self.minimum_sigma
                    || !self.initial_sigma[a].is_finite()
                    || self.initial_sigma[a] < self.minimum_sigma
                    || self.initial_sigma[a] > self.maximum_sigma[a]
            })
        {
            return Err(Error::invalid(
                "invalid Gaussian fitting widths, shift, iteration limit or tolerance",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FitStatus {
    Converged,
    IterationLimit,
    NoSignal,
    InvalidData,
    Singular,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GaussianFit {
    pub status: FitStatus,
    pub iterations: usize,
    /// Center within the supplied patch, in z,y,x pixel coordinates.
    pub center: [f64; 3],
    pub sigma: [f64; 3],
    pub flux: f64,
    pub background: f64,
    pub reduced_deviance: f64,
    /// Approximate standard errors under the fitted independent Poisson model.
    /// Not corrected for camera gain/read noise, finite bead size or model mismatch.
    pub position_se: Option<[f64; 3]>,
    pub at_constraint: bool,
}

fn solve(mut h: [[f64; P]; P], mut b: [f64; P]) -> Option<[f64; P]> {
    for k in 0..P {
        let pivot = (k..P).max_by(|&a, &b| h[a][k].abs().total_cmp(&h[b][k].abs()))?;
        if !h[pivot][k].is_finite() || h[pivot][k].abs() < 1e-15 {
            return None;
        }
        h.swap(k, pivot);
        b.swap(k, pivot);
        let scale = h[k][k];
        for j in k..P {
            h[k][j] /= scale;
        }
        b[k] /= scale;
        for i in 0..P {
            if i != k {
                let m = h[i][k];
                for j in k..P {
                    h[i][j] -= m * h[k][j];
                }
                b[i] -= m * b[k];
            }
        }
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

// Parameters: log(background), log(flux), center z,y,x, log(sigma z,y,x).
fn evaluate(data: &[f64], shape: [usize; 3], p: &[f64; P]) -> (f64, [f64; P], [[f64; P]; P]) {
    let bg = p[0].exp();
    let flux = p[1].exp();
    let axes: [Vec<[f64; 3]>; 3] = std::array::from_fn(|a| {
        (0..shape[a])
            .map(|q| axis(q as f64, p[2 + a], p[5 + a].exp()))
            .collect()
    });
    let mut error = 0.;
    let mut gradient = [0.; P];
    let mut fisher = [[0.; P]; P];
    let mut i = 0;
    for z in &axes[0] {
        for y in &axes[1] {
            for x in &axes[2] {
                let signal = flux * z[0] * y[0] * x[0];
                let mu = (bg + signal).max(1e-20);
                let d = data[i];
                i += 1;
                error += if d > 0. {
                    mu - d + d * (d / mu).ln()
                } else {
                    mu
                };
                let j = [
                    bg,
                    signal,
                    flux * z[1] * y[0] * x[0],
                    flux * z[0] * y[1] * x[0],
                    flux * z[0] * y[0] * x[1],
                    flux * z[2] * y[0] * x[0],
                    flux * z[0] * y[2] * x[0],
                    flux * z[0] * y[0] * x[2],
                ];
                for a in 0..P {
                    gradient[a] += j[a] * (1. - d / mu);
                    for b in 0..=a {
                        fisher[a][b] += j[a] * j[b] / mu;
                    }
                }
            }
        }
    }
    for a in 0..P {
        for b in 0..a {
            fisher[b][a] = fisher[a][b];
        }
    }
    (error.max(0.), gradient, fisher)
}

/// Fit one isolated 3D spot. Observations must be finite, nonnegative and in
/// count-like units. No observation clipping or background subtraction occurs.
/// Windows are odd-sized and centers are constrained around their middle voxel.
pub fn fit_gaussian(data: &[f64], shape: [usize; 3], options: &FitOptions) -> Result<GaussianFit> {
    options.validate()?;
    let n = size(shape)?;
    if n != data.len()
        || shape.iter().any(|&d| d < 5 || d % 2 == 0)
        || (0..3).any(|a| options.maximum_shift >= (shape[a] / 2) as f64)
    {
        return Err(Error::invalid(
            "Gaussian fit needs matching odd 3D windows >= 5 and shift smaller than radius",
        ));
    }
    let mid = shape.map(|d| (d / 2) as f64);
    let mut result = GaussianFit {
        status: FitStatus::InvalidData,
        iterations: 0,
        center: mid,
        sigma: options.initial_sigma,
        flux: 0.,
        background: 0.,
        reduced_deviance: 0.,
        position_se: None,
        at_constraint: false,
    };
    if data.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Ok(result);
    }
    let mut faces = Vec::new();
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                if z == 0
                    || y == 0
                    || x == 0
                    || z + 1 == shape[0]
                    || y + 1 == shape[1]
                    || x + 1 == shape[2]
                {
                    faces.push(data[(z * shape[1] + y) * shape[2] + x]);
                }
            }
        }
    }
    let middle = faces.len() / 2;
    faces.select_nth_unstable_by(middle, |a, b| a.total_cmp(b));
    let bg = faces[middle].max(1e-6);
    let signal: f64 = data.iter().map(|v| (v - bg).max(0.)).sum();
    if signal <= 1e-8 || data.iter().copied().fold(0., f64::max) <= bg + 1e-8 {
        result.status = FitStatus::NoSignal;
        result.background = bg;
        return Ok(result);
    }
    let mut p = [
        bg.ln(),
        signal.ln(),
        mid[0],
        mid[1],
        mid[2],
        options.initial_sigma[0].ln(),
        options.initial_sigma[1].ln(),
        options.initial_sigma[2].ln(),
    ];
    let mut lambda = 1e-3;
    let mut state = evaluate(data, shape, &p);
    result.status = FitStatus::IterationLimit;
    for iteration in 1..=options.maximum_iterations {
        result.iterations = iteration;
        let mut h = state.2;
        for a in 0..P {
            h[a][a] += lambda * h[a][a].max(1e-8);
        }
        let Some(step) = solve(h, state.1.map(|v| -v)) else {
            result.status = FitStatus::Singular;
            break;
        };
        let mut trial = std::array::from_fn(|a| p[a] + step[a]);
        trial[0] = trial[0].clamp(-20., 50.);
        trial[1] = trial[1].clamp(-20., 60.);
        for a in 0..3 {
            trial[2 + a] = trial[2 + a].clamp(
                mid[a] - options.maximum_shift,
                mid[a] + options.maximum_shift,
            );
            trial[5 + a] =
                trial[5 + a].clamp(options.minimum_sigma.ln(), options.maximum_sigma[a].ln());
        }
        let next = evaluate(data, shape, &trial);
        if next.0.is_finite() && next.0 <= state.0 + 1e-12 {
            let improvement = (state.0 - next.0).abs();
            let distance = (0..P).map(|a| (trial[a] - p[a]).abs()).fold(0., f64::max);
            p = trial;
            state = next;
            lambda = (lambda * 0.25).max(1e-10);
            if distance < options.tolerance.sqrt()
                && improvement <= options.tolerance * (1. + state.0)
            {
                result.status = FitStatus::Converged;
                break;
            }
        } else {
            lambda *= 10.;
            if lambda > 1e12 {
                break;
            }
        }
    }
    result.center = std::array::from_fn(|a| p[2 + a]);
    result.sigma = std::array::from_fn(|a| p[5 + a].exp());
    result.flux = p[1].exp();
    result.background = p[0].exp();
    result.reduced_deviance = 2. * state.0 / (n - P) as f64;
    result.at_constraint = (0..3).any(|a| {
        (result.center[a] - mid[a]).abs() >= options.maximum_shift - 1e-5
            || result.sigma[a] <= options.minimum_sigma + 1e-5
            || result.sigma[a] >= options.maximum_sigma[a] - 1e-5
    });
    let mut variance = [0.; 3];
    let mut valid = true;
    for a in 0..3 {
        let mut unit = [0.; P];
        unit[2 + a] = 1.;
        match solve(state.2, unit) {
            Some(column) if column[2 + a] > 0. => variance[a] = column[2 + a].sqrt(),
            _ => valid = false,
        }
    }
    result.position_se = valid.then_some(variance);
    Ok(result)
}
