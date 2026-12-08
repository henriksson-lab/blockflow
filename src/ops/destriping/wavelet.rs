// SPDX-License-Identifier: MIT
//
// Original work for this crate.
//
// Orthogonal Daubechies wavelets and a periodised, multilevel 2-D discrete
// wavelet transform.
//
// The filters are computed, not tabulated
// ---------------------------------------
// The Daubechies filter with `N` vanishing moments (length `2N`) is an
// extremal-phase spectral factor of
//
//   |H(ω)|² = 2 cos²ᴺ(ω/2) P(sin²(ω/2)),   P(y) = Σ_{k<N} C(N-1+k, k) yᵏ
//
// (Daubechies, *Ten Lectures on Wavelets*, 1992, §6.1). Each root `yⱼ` of `P`
// gives the two roots of `z² - (2 - 4yⱼ) z + 1` (from `y = (2 - z - 1/z)/4` on
// the unit circle). Keeping the one inside the unit circle and multiplying by
// `(1 + z)ᴺ` gives the filter up to a scale, fixed by `Σ h = √2`. The
// polynomial is `Σ hₙ zⁿ`, so with zeros inside the unit circle the filter is
// **maximum**-phase in the usual `z⁻¹` convention: the time reverse of
// Daubechies's tabulated (minimum-phase) filter, its energy at the end. For
// db2 that is `[1 - √3, 3 - √3, 3 + √3, 1 + √3] / (4√2)`, as PyWavelets'
// `dec_lo`. The analysis below correlates with it. The roots of
// `P` are found by Durand–Kerner iteration. A typed table can carry a typo that
// only a test of orthonormality catches. Here that test is the check on the
// computation, run for every order offered, and it holds to about `1e-12` up
// to [`MAX_ORDER`]. Beyond that, `P`'s roots are ill-conditioned in `f64`.
//
// Periodisation
// -------------
// The transform wraps each signal circularly. For orthonormal filters and an
// even length the periodised analysis matrix is orthogonal at every length, so
// synthesis is the transpose and reconstruction is exact to rounding. The
// caller decides what the wrap joins. The destripers mirror-pad their planes,
// which makes the plane's own edges continuous, but the wrap still joins the
// two ends of the padding, reflections of opposite edges, and jumps by
// whatever the image changes across the plane. Only a wide enough margin
// keeps that jump's coefficients off the plane (`wavelet_fourier`'s header
// measures how wide).

use ndarray::{Array2, ArrayViewMut2};
use rustfft::num_complex::Complex;

use crate::error::{Error, Result};

/// The highest Daubechies order [`Daubechies::new`] accepts.
pub const MAX_ORDER: usize = 10;

/// An orthonormal Daubechies scaling filter and its quadrature mirror.
#[derive(Debug, Clone, PartialEq)]
pub struct Daubechies {
    low: Vec<f64>,
    high: Vec<f64>,
}

impl Daubechies {
    /// The filter with `order` vanishing moments (`db1` is Haar), length
    /// `2 · order`. `1 ..= MAX_ORDER`.
    pub fn new(order: usize) -> Result<Self> {
        if order == 0 || order > MAX_ORDER {
            return Err(Error::InvalidArgument(format!(
                "a Daubechies order must be 1 to {MAX_ORDER}; got {order}"
            )));
        }
        let low = daubechies_low(order);
        let m = low.len();
        let high = (0..m)
            .map(|n| {
                let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                sign * low[m - 1 - n]
            })
            .collect();
        Ok(Self { low, high })
    }

    pub fn low(&self) -> &[f64] {
        &self.low
    }

    pub fn high(&self) -> &[f64] {
        &self.high
    }

    pub fn len(&self) -> usize {
        self.low.len()
    }

    pub fn is_empty(&self) -> bool {
        self.low.is_empty()
    }
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

/// The roots of the real polynomial `Σ cᵢ xⁱ` (`c` lowest order first, the
/// last coefficient non-zero), by Durand–Kerner iteration.
fn polynomial_roots(c: &[f64]) -> Vec<Complex<f64>> {
    let degree = c.len() - 1;
    if degree == 0 {
        return Vec::new();
    }
    let lead = c[degree];
    let monic: Vec<f64> = c.iter().map(|v| v / lead).collect();
    let eval = |x: Complex<f64>| {
        monic
            .iter()
            .rev()
            .fold(Complex::new(0.0, 0.0), |acc, &v| acc * x + v)
    };
    // Start on a circle that bounds the roots (Cauchy), at angles off the axes.
    let radius = 1.0 + monic[..degree].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let mut roots: Vec<Complex<f64>> = (0..degree)
        .map(|k| {
            Complex::from_polar(
                radius,
                0.4 + 2.0 * std::f64::consts::PI * k as f64 / degree as f64,
            )
        })
        .collect();
    for _ in 0..2000 {
        let mut largest = 0.0f64;
        for i in 0..degree {
            let mut denominator = Complex::new(1.0, 0.0);
            for j in 0..degree {
                if i != j {
                    denominator *= roots[i] - roots[j];
                }
            }
            let step = eval(roots[i]) / denominator;
            roots[i] -= step;
            largest = largest.max(step.norm() / roots[i].norm().max(1.0));
        }
        if largest < 1e-15 {
            break;
        }
    }
    roots
}

fn daubechies_low(order: usize) -> Vec<f64> {
    let p: Vec<f64> = (0..order).map(|k| binomial(order - 1 + k, k)).collect();
    // Polynomial in z, lowest order first, built by multiplying factors.
    let mut poly = vec![Complex::new(1.0, 0.0)];
    let mut times = |root: Complex<f64>| {
        let mut next = vec![Complex::new(0.0, 0.0); poly.len() + 1];
        for (i, &a) in poly.iter().enumerate() {
            next[i + 1] += a;
            next[i] -= a * root;
        }
        poly = next;
    };
    for y in polynomial_roots(&p) {
        // z² - (2 - 4y) z + 1 = 0; the roots multiply to 1.
        let b = Complex::new(2.0, 0.0) - y * 4.0;
        let disc = (b * b - 4.0).sqrt();
        let (z1, z2) = ((b + disc) / 2.0, (b - disc) / 2.0);
        times(if z1.norm() < z2.norm() { z1 } else { z2 });
    }
    for _ in 0..order {
        times(Complex::new(-1.0, 0.0));
    }
    let real: Vec<f64> = poly.iter().map(|c| c.re).collect();
    let sum: f64 = real.iter().sum();
    let scale = std::f64::consts::SQRT_2 / sum;
    real.iter().map(|v| v * scale).collect()
}

/// One analysis step along a lane of even length `n` held in `src`, writing
/// the approximation to `dst[..n/2]` and the detail to `dst[n/2..n]`.
fn analyse(src: &[f64], dst: &mut [f64], w: &Daubechies) {
    let n = src.len();
    let half = n / 2;
    for k in 0..half {
        let (mut a, mut d) = (0.0, 0.0);
        for (t, (&h, &g)) in w.low.iter().zip(&w.high).enumerate() {
            let x = src[(2 * k + t) % n];
            a += h * x;
            d += g * x;
        }
        dst[k] = a;
        dst[half + k] = d;
    }
}

/// The inverse of [`analyse`].
fn synthesise(src: &[f64], dst: &mut [f64], w: &Daubechies) {
    let n = src.len();
    let half = n / 2;
    dst.iter_mut().for_each(|v| *v = 0.0);
    for k in 0..half {
        let (a, d) = (src[k], src[half + k]);
        for (t, (&h, &g)) in w.low.iter().zip(&w.high).enumerate() {
            dst[(2 * k + t) % n] += h * a + g * d;
        }
    }
}

/// Apply `step` to every lane along `axis` of the top-left `rows x cols`
/// corner of `plane`.
fn lanes(
    plane: &mut ArrayViewMut2<'_, f64>,
    rows: usize,
    cols: usize,
    axis: usize,
    w: &Daubechies,
    step: fn(&[f64], &mut [f64], &Daubechies),
) {
    let (count, length) = if axis == 0 {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let mut src = vec![0.0; length];
    let mut dst = vec![0.0; length];
    for lane in 0..count {
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = if axis == 0 {
                plane[[i, lane]]
            } else {
                plane[[lane, i]]
            };
        }
        step(&src, &mut dst, w);
        for (i, &v) in dst.iter().enumerate() {
            if axis == 0 {
                plane[[i, lane]] = v;
            } else {
                plane[[lane, i]] = v;
            }
        }
    }
}

/// The in-place multilevel 2-D transform ("Mallat layout"): after `levels`
/// steps the coarsest approximation is the top-left `rows / 2ᴸ x cols / 2ᴸ`
/// corner, and level `j`'s three detail bands sit beside it. Both sides
/// must be divisible by `2ᴸ`.
pub fn forward_2d(plane: &mut Array2<f64>, levels: usize, w: &Daubechies) -> Result<()> {
    check_shape(plane.dim(), levels)?;
    let (mut rows, mut cols) = plane.dim();
    let mut view = plane.view_mut();
    for _ in 0..levels {
        lanes(&mut view, rows, cols, 1, w, analyse);
        lanes(&mut view, rows, cols, 0, w, analyse);
        rows /= 2;
        cols /= 2;
    }
    Ok(())
}

/// The inverse of [`forward_2d`].
pub fn inverse_2d(plane: &mut Array2<f64>, levels: usize, w: &Daubechies) -> Result<()> {
    check_shape(plane.dim(), levels)?;
    let (full_rows, full_cols) = plane.dim();
    let mut view = plane.view_mut();
    for level in (0..levels).rev() {
        let (rows, cols) = (full_rows >> level, full_cols >> level);
        lanes(&mut view, rows, cols, 0, w, synthesise);
        lanes(&mut view, rows, cols, 1, w, synthesise);
    }
    Ok(())
}

/// Where level `level`'s (`0` = finest) detail band lies that is **high-pass
/// along `high_axis` and low-pass along the other**: `(row range, col range)`.
pub fn detail_band(
    shape: (usize, usize),
    level: usize,
    high_axis: usize,
) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let (rows, cols) = (shape.0 >> level, shape.1 >> level);
    let (hr, hc) = (rows / 2, cols / 2);
    if high_axis == 1 {
        (0..hr, hc..cols)
    } else {
        (hr..rows, 0..hc)
    }
}

fn check_shape((rows, cols): (usize, usize), levels: usize) -> Result<()> {
    let unit = 1usize << levels;
    if levels == 0 || rows % unit != 0 || cols % unit != 0 || rows == 0 || cols == 0 {
        return Err(Error::InvalidArgument(format!(
            "a {levels}-level wavelet transform needs both sides divisible by {unit} and at \
             least one level; got {rows} x {cols}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_order_is_orthonormal_with_its_vanishing_moments() {
        for order in 1..=MAX_ORDER {
            let w = Daubechies::new(order).unwrap();
            let (h, g) = (w.low(), w.high());
            assert_eq!(h.len(), 2 * order);
            for shift in 0..order {
                let auto: f64 = (0..h.len() - 2 * shift)
                    .map(|n| h[n] * h[n + 2 * shift])
                    .sum();
                let want = if shift == 0 { 1.0 } else { 0.0 };
                assert!(
                    (auto - want).abs() < 1e-11,
                    "db{order} shift {shift}: {auto}"
                );
            }
            for moment in 0..order {
                let m: f64 = g
                    .iter()
                    .enumerate()
                    .map(|(n, v)| v * (n as f64).powi(moment as i32))
                    .sum();
                let scale = (h.len() as f64).powi(moment as i32);
                assert!(m.abs() < 1e-9 * scale, "db{order} moment {moment}: {m}");
            }
        }
        // db2 in closed form
        let s3 = 3f64.sqrt();
        let want = [1.0 + s3, 3.0 + s3, 3.0 - s3, 1.0 - s3].map(|v| v / (4.0 * 2f64.sqrt()));
        // the time reverse of Daubechies's table (see the header)
        let got = Daubechies::new(2).unwrap();
        let reversed: Vec<f64> = got.low().iter().rev().copied().collect();
        let close = |a: &[f64]| a.iter().zip(&want).all(|(x, y)| (x - y).abs() < 1e-12);
        assert!(close(&reversed), "{:?}", got.low());
        // every order is ordered the same way: most of the energy in the
        // second half
        for order in 2..=MAX_ORDER {
            let h = Daubechies::new(order).unwrap().low().to_vec();
            let late: f64 = h[order..].iter().map(|v| v * v).sum();
            assert!(late > 0.5, "db{order}: {h:?}");
        }
        assert!(Daubechies::new(0).is_err());
        assert!(Daubechies::new(MAX_ORDER + 1).is_err());
    }

    #[test]
    fn the_transform_reconstructs_exactly_and_preserves_energy() {
        let w = Daubechies::new(4).unwrap();
        let plane = Array2::from_shape_fn((48, 40), |(i, j)| {
            ((i * 7 + j * 13) % 17) as f64 + (i as f64 * 0.3).sin()
        });
        let mut t = plane.clone();
        forward_2d(&mut t, 3, &w).unwrap();
        let e0: f64 = plane.iter().map(|v| v * v).sum();
        let e1: f64 = t.iter().map(|v| v * v).sum();
        assert!((e0 - e1).abs() < 1e-9 * e0);
        inverse_2d(&mut t, 3, &w).unwrap();
        let err = plane
            .iter()
            .zip(&t)
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        assert!(err < 1e-10, "{err}");
        assert!(forward_2d(&mut Array2::zeros((12, 10)), 2, &w).is_err());
    }

    /// A pattern constant down the columns and varying across them puts its
    /// detail energy only in the bands that are high-pass along axis 1.
    #[test]
    fn vertical_stripes_land_in_the_axis_1_bands() {
        let w = Daubechies::new(3).unwrap();
        let mut t = Array2::from_shape_fn((32, 32), |(_, j)| ((j * 5) % 7) as f64);
        forward_2d(&mut t, 2, &w).unwrap();
        for level in 0..2 {
            let (r, c) = detail_band((32, 32), level, 0);
            let e: f64 = t.slice(ndarray::s![r, c]).iter().map(|v| v * v).sum();
            assert!(e < 1e-18, "level {level} axis-0 band energy {e}");
            let (r, c) = detail_band((32, 32), level, 1);
            let e: f64 = t.slice(ndarray::s![r, c]).iter().map(|v| v * v).sum();
            assert!(e > 1.0);
        }
    }
}
