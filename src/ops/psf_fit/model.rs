// SPDX-License-Identifier: MIT
//! Pixel-integrated axis-aligned Gaussian, evaluated by Gauss–Legendre quadrature.
use crate::{Error, Result};

// Eight-point Gauss–Legendre rule on [-1/2, 1/2]. At sigma >= 0.4 pixels
// the smooth integrand is accurately resolved without a platform erf dependency.
const NODES: [f64; 8] = [
    -0.4801449282487681,
    -0.3983332387068134,
    -0.2627662049581645,
    -0.0917173212478249,
    0.0917173212478249,
    0.2627662049581645,
    0.3983332387068134,
    0.4801449282487681,
];
const WEIGHTS: [f64; 8] = [
    0.0506142681451881,
    0.1111905172266872,
    0.1568533229389437,
    0.181341891689181,
    0.181341891689181,
    0.1568533229389437,
    0.1111905172266872,
    0.0506142681451881,
];

/// Integral over one unit-width pixel: value, position derivative, log-width derivative.
pub(super) fn axis(pixel: f64, center: f64, sigma: f64) -> [f64; 3] {
    let mut result = [0.; 3];
    for (&node, &weight) in NODES.iter().zip(&WEIGHTS) {
        let d = (pixel + node - center) / sigma;
        let value = weight * (-0.5 * d * d).exp() / (std::f64::consts::TAU.sqrt() * sigma);
        result[0] += value;
        result[1] += value * d / sigma;
        result[2] += value * (d * d - 1.);
    }
    result
}

pub(super) fn size(shape: [usize; 3]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(Error::invalid("PSF dimensions must be positive"));
    }
    shape.into_iter().try_fold(1usize, |n, d| {
        n.checked_mul(d)
            .filter(|&n| n <= isize::MAX as usize / 128)
            .ok_or_else(|| Error::invalid("PSF extent overflow"))
    })
}

/// Integrated Gaussian samples on a z,y,x pixel grid. Flux is the integral on
/// the infinite domain, not the sum of an arbitrarily cropped fitting window.
pub fn gaussian_patch(
    shape: [usize; 3],
    center: [f64; 3],
    sigma: [f64; 3],
    flux: f64,
    background: f64,
) -> Result<Vec<f64>> {
    let n = size(shape)?;
    if center.iter().any(|v| !v.is_finite())
        || sigma.iter().any(|v| !v.is_finite() || *v < 0.4)
        || !flux.is_finite()
        || flux < 0.
        || !background.is_finite()
        || background < 0.
    {
        return Err(Error::invalid(
            "Gaussian requires finite center, widths >= 0.4 pixels, nonnegative flux/background",
        ));
    }
    let axes: [Vec<f64>; 3] = std::array::from_fn(|a| {
        (0..shape[a])
            .map(|q| axis(q as f64, center[a], sigma[a])[0])
            .collect()
    });
    let mut output = Vec::with_capacity(n);
    for &z in &axes[0] {
        for &y in &axes[1] {
            for &x in &axes[2] {
                output.push(background + flux * z * y * x);
            }
        }
    }
    Ok(output)
}
