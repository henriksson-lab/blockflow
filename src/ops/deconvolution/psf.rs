// SPDX-License-Identifier: MIT
// Original code from the definition of discrete convolution and its adjoint.

use std::sync::Arc;

use ndarray::Array3;
use rustfft::num_complex::Complex32;

use super::fft::{checked_voxels, RealFft3, Workspace};
use crate::{Error, Result};

/// A finite nonnegative 3D point-spread function, in z,y,x order.
///
/// The center is the middle sample of each odd-sized axis. Weights are
/// normalized using a double-precision sum, then stored as f32. Arbitrary
/// asymmetry and nonseparability are supported. Zero padding is allowed;
/// the stated extent determines the conservative convolution halo.
#[derive(Clone, Debug)]
pub struct Psf {
    shape: [usize; 3],
    weights: Vec<f32>,
    // Integral volume with a zero low face on every axis. Sensitivity at a
    // boundary is a rectangular PSF sum, evaluated in O(1), not O(PSF size).
    integral: Vec<f64>,
}

impl Psf {
    pub fn new(weights: Array3<f32>) -> Result<Self> {
        let shape = [weights.shape()[0], weights.shape()[1], weights.shape()[2]];
        Self::from_vec(shape, weights.iter().copied().collect())
    }

    pub fn from_vec(shape: [usize; 3], mut weights: Vec<f32>) -> Result<Self> {
        let count = checked_voxels(shape)?;
        if shape.iter().any(|d| d % 2 == 0) || weights.len() != count {
            return Err(Error::InvalidArgument(format!(
                "PSF requires odd z,y,x dimensions and matching weights: {shape:?}, {} weights",
                weights.len()
            )));
        }
        if weights.iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err(Error::InvalidArgument(
                "PSF weights must be finite and nonnegative".into(),
            ));
        }
        let sum: f64 = weights.iter().map(|&v| v as f64).sum();
        if sum <= 0. || !sum.is_finite() {
            return Err(Error::InvalidArgument(
                "PSF must have a positive finite sum".into(),
            ));
        }
        for v in &mut weights {
            *v = (*v as f64 / sum) as f32;
        }
        let integral_shape = shape.map(|d| d + 1);
        let mut integral = vec![0.; checked_voxels(integral_shape)?];
        let index = |p: [usize; 3]| (p[0] * integral_shape[1] + p[1]) * integral_shape[2] + p[2];
        for z in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    integral[index([z + 1, y + 1, x + 1])] =
                        weights[(z * shape[1] + y) * shape[2] + x] as f64;
                }
            }
        }
        for axis in 0..3 {
            for z in 1..integral_shape[0] {
                for y in 1..integral_shape[1] {
                    for x in 1..integral_shape[2] {
                        let p = [z, y, x];
                        let mut before = p;
                        before[axis] -= 1;
                        let v = integral[index(before)];
                        integral[index(p)] += v;
                    }
                }
            }
        }
        Ok(Self {
            shape,
            weights,
            integral,
        })
    }

    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }
    pub fn radius(&self) -> [usize; 3] {
        self.shape.map(|d| d / 2)
    }
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Owned PSF payload, including the integral volume used at boundaries.
    pub fn resident_bytes(&self) -> u64 {
        self.weights.len() as u64 * 4 + self.integral.len() as u64 * 8
    }

    pub(super) fn sensitivity_in_domain(&self, point: [usize; 3], observed: [usize; 3]) -> f32 {
        let r = self.radius();
        let lo = std::array::from_fn(|a| (2 * r[a]).saturating_sub(point[a]).min(self.shape[a]));
        let hi = std::array::from_fn(|a| (observed[a] + 2 * r[a] - point[a]).min(self.shape[a]));
        self.box_sum(lo, hi)
    }

    /// HᵀM at `point`, where observations occupy the half-open box
    /// `[observed_start, observed_start + observed_shape)`. Coordinates refer
    /// to the expanded latent domain. Returns zero where no observation can
    /// depend on that latent voxel.
    pub fn sensitivity(
        &self,
        point: [usize; 3],
        observed_start: [usize; 3],
        observed_shape: [usize; 3],
    ) -> f32 {
        let r = self.radius();
        let lo: [usize; 3] = std::array::from_fn(|a| {
            (observed_start[a] as i128 - point[a] as i128 + r[a] as i128)
                .clamp(0, self.shape[a] as i128) as usize
        });
        let hi: [usize; 3] = std::array::from_fn(|a| {
            (observed_start[a] as i128 + observed_shape[a] as i128 - point[a] as i128
                + r[a] as i128)
                .clamp(0, self.shape[a] as i128) as usize
        });
        self.box_sum(lo, hi)
    }

    fn box_sum(&self, lo: [usize; 3], hi: [usize; 3]) -> f32 {
        if lo == [0; 3] && hi == self.shape {
            return *self.integral.last().unwrap() as f32;
        }
        if (0..3).any(|a| lo[a] >= hi[a]) {
            return 0.;
        }
        let mut sum = 0.;
        for bits in 0u8..8 {
            let p: [usize; 3] =
                std::array::from_fn(|a| if bits & (1 << a) != 0 { hi[a] } else { lo[a] });
            let sign = if bits.count_ones() % 2 == 1 { 1. } else { -1. };
            sum += sign
                * self.integral[(p[0] * (self.shape[1] + 1) + p[1]) * (self.shape[2] + 1) + p[2]];
        }
        sum.max(0.) as f32
    }
}

/// One shared PSF spectrum and cached real FFT plans for a chosen working
/// extent. Callers provide zero-padded, halo-grown real windows. Only their
/// valid core is retained, so circular arithmetic cannot cross tile seams.
pub(super) struct Convolution {
    pub fft: RealFft3,
    spectrum: Arc<Vec<Complex32>>,
}

impl Convolution {
    pub fn new(psf: &Psf, shape: [usize; 3]) -> Result<Self> {
        if (0..3).any(|a| shape[a] < psf.shape[a]) {
            return Err(Error::InvalidArgument(format!(
                "FFT extent {shape:?} is smaller than PSF {:?}",
                psf.shape
            )));
        }
        let fft = RealFft3::new(shape)?;
        let mut work = fft.workspace();
        let r = psf.radius();
        for z in 0..psf.shape[0] {
            for y in 0..psf.shape[1] {
                for x in 0..psf.shape[2] {
                    let q = [z, y, x];
                    let p: [usize; 3] =
                        std::array::from_fn(|a| (q[a] + shape[a] - r[a]) % shape[a]);
                    work.real[(p[0] * shape[1] + p[1]) * shape[2] + p[2]] =
                        psf.weights[(z * psf.shape[1] + y) * psf.shape[2] + x];
                }
            }
        }
        fft.forward(&mut work)?;
        Ok(Self {
            fft,
            spectrum: Arc::new(work.spectrum),
        })
    }

    pub fn spectrum_bytes(&self) -> u64 {
        (self.spectrum.len() * 8) as u64
    }

    pub fn apply(&self, work: &mut Workspace, adjoint: bool) -> Result<()> {
        self.fft.forward(work)?;
        for (value, factor) in work.spectrum.iter_mut().zip(self.spectrum.iter()) {
            *value *= if adjoint { factor.conj() } else { *factor };
        }
        self.fft.inverse(work)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asymmetric() -> Psf {
        Psf::from_vec(
            [3, 3, 5],
            (0..45).map(|i| ((i * 7 + 3) % 13) as f32).collect(),
        )
        .unwrap()
    }

    #[test]
    fn sensitivity_is_the_transpose_of_the_observation_mask() {
        let psf = asymmetric();
        let observed = [2, 3, 6];
        let start = psf.radius();
        let latent: [usize; 3] = std::array::from_fn(|a| observed[a] + 2 * start[a]);
        for z in 0..latent[0] {
            for y in 0..latent[1] {
                for x in 0..latent[2] {
                    let point = [z, y, x];
                    let mut expected = 0f64;
                    for kz in 0..3 {
                        for ky in 0..3 {
                            for kx in 0..5 {
                                let tap = [kz, ky, kx];
                                let measurement: [isize; 3] = std::array::from_fn(|a| {
                                    point[a] as isize + tap[a] as isize - start[a] as isize
                                });
                                if (0..3).all(|a| {
                                    measurement[a] >= start[a] as isize
                                        && measurement[a] < (start[a] + observed[a]) as isize
                                }) {
                                    expected += psf.weights[(kz * 3 + ky) * 5 + kx] as f64;
                                }
                            }
                        }
                    }
                    assert!(
                        (psf.sensitivity(point, start, observed) as f64 - expected).abs() < 1e-7
                    );
                }
            }
        }
        assert_eq!(psf.sensitivity([100, 100, 100], start, observed), 0.);
    }

    #[test]
    fn halo_fft_convolution_matches_zero_extended_direct_operator() {
        let psf = asymmetric();
        let shape = [7, 9, 13];
        let input = Array3::from_shape_fn(shape, |(z, y, x)| {
            ((z * 71 + y * 17 + x * 7) % 97) as f32 / 13.
        });
        let core = [3, 4, 5];
        let r = psf.radius();
        let extent: [usize; 3] = std::array::from_fn(|a| core[a] + 2 * r[a]);
        let plan = Convolution::new(&psf, extent).unwrap();
        for origin in [[0, 0, 0], [2, 3, 5], [5, 7, 10]] {
            for adjoint in [false, true] {
                let mut work = plan.fft.workspace();
                for z in 0..extent[0] {
                    for y in 0..extent[1] {
                        for x in 0..extent[2] {
                            let local = [z, y, x];
                            let q: [isize; 3] = std::array::from_fn(|a| {
                                origin[a] as isize + local[a] as isize - r[a] as isize
                            });
                            if (0..3).all(|a| q[a] >= 0 && q[a] < shape[a] as isize) {
                                work.real[(z * extent[1] + y) * extent[2] + x] =
                                    input[[q[0] as usize, q[1] as usize, q[2] as usize]];
                            }
                        }
                    }
                }
                plan.apply(&mut work, adjoint).unwrap();
                for z in 0..core[0].min(shape[0] - origin[0]) {
                    for y in 0..core[1].min(shape[1] - origin[1]) {
                        for x in 0..core[2].min(shape[2] - origin[2]) {
                            let point = [origin[0] + z, origin[1] + y, origin[2] + x];
                            let mut expected = 0.;
                            for kz in 0..3 {
                                for ky in 0..3 {
                                    for kx in 0..5 {
                                        let tap = [kz, ky, kx];
                                        let q: [isize; 3] = std::array::from_fn(|a| {
                                            let delta = tap[a] as isize - r[a] as isize;
                                            point[a] as isize + if adjoint { delta } else { -delta }
                                        });
                                        if (0..3).all(|a| q[a] >= 0 && q[a] < shape[a] as isize) {
                                            expected += psf.weights[(kz * 3 + ky) * 5 + kx] as f64
                                                * input
                                                    [[q[0] as usize, q[1] as usize, q[2] as usize]]
                                                    as f64;
                                        }
                                    }
                                }
                            }
                            let got = work.real
                                [((z + r[0]) * extent[1] + y + r[1]) * extent[2] + x + r[2]];
                            assert!(
                                (got as f64 - expected).abs() < 5e-6,
                                "{point:?}, adjoint={adjoint}: {got} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
        assert!(plan.spectrum_bytes() > 0);
    }

    #[test]
    fn invalid_psfs_are_rejected() {
        for (shape, weights) in [
            ([1, 1, 1], vec![0.]),
            ([1, 1, 1], vec![-1.]),
            ([1, 1, 1], vec![f32::NAN]),
            ([1, 1, 1], vec![f32::INFINITY]),
            ([1, 1, 2], vec![1., 1.]),
            ([1, 1, 3], vec![1.]),
        ] {
            assert!(Psf::from_vec(shape, weights).is_err());
        }
        let padded = Psf::from_vec([1, 1, 3], vec![0., 2., 0.]).unwrap();
        assert_eq!(padded.weights(), &[0., 1., 0.]);
    }
}
