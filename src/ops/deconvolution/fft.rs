// SPDX-License-Identifier: MIT
// Original implementation from the separable DFT and real-input symmetry.
// Plans and scratch are reused; no Deconwolf implementation is used here.

use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};

use crate::{Error, Result};

/// Shared plans for a row-major z,y,x real volume. Only the x half-spectrum
/// exists during the two remaining complex passes. It is stored as half-x,y,z
/// after the forward transform; the inverse reverses those permutations.
/// Keeping the transformed axes contiguous cuts strided gather/scatter traffic.
/// The additional half-spectrum buffer is tile-sized and charged to the budget.
pub(super) struct RealFft3 {
    shape: [usize; 3],
    half: usize,
    forward_x: Arc<dyn RealToComplex<f32>>,
    inverse_x: Arc<dyn ComplexToReal<f32>>,
    forward_y: Arc<dyn Fft<f32>>,
    inverse_y: Arc<dyn Fft<f32>>,
    forward_z: Arc<dyn Fft<f32>>,
    inverse_z: Arc<dyn Fft<f32>>,
    scratch: usize,
}

pub(super) struct Workspace {
    pub real: Vec<f32>,
    pub spectrum: Vec<Complex32>,
    row: Vec<f32>,
    transposed: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}

pub(super) fn checked_voxels(shape: [usize; 3]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(invalid(format!(
            "deconvolution requires nonempty dimensions, got {shape:?}"
        )));
    }
    shape.into_iter().try_fold(1usize, |n, d| {
        n.checked_mul(d)
            .filter(|&v| v <= isize::MAX as usize / 8)
            .ok_or_else(|| invalid(format!("deconvolution dimensions overflow: {shape:?}")))
    })
}

impl RealFft3 {
    pub fn new(shape: [usize; 3]) -> Result<Self> {
        checked_voxels(shape)?;
        let mut real = RealFftPlanner::<f32>::new();
        let mut complex = FftPlanner::<f32>::new();
        let forward_x = real.plan_fft_forward(shape[2]);
        let inverse_x = real.plan_fft_inverse(shape[2]);
        let forward_y = complex.plan_fft_forward(shape[1]);
        let inverse_y = complex.plan_fft_inverse(shape[1]);
        let forward_z = complex.plan_fft_forward(shape[0]);
        let inverse_z = complex.plan_fft_inverse(shape[0]);
        let scratch = [
            forward_x.get_scratch_len(),
            inverse_x.get_scratch_len(),
            forward_y.get_inplace_scratch_len(),
            inverse_y.get_inplace_scratch_len(),
            forward_z.get_inplace_scratch_len(),
            inverse_z.get_inplace_scratch_len(),
        ]
        .into_iter()
        .max()
        .unwrap();
        Ok(Self {
            shape,
            half: shape[2] / 2 + 1,
            forward_x,
            inverse_x,
            forward_y,
            inverse_y,
            forward_z,
            inverse_z,
            scratch,
        })
    }

    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Exact payload of one workspace, excluding allocator metadata and plans.
    pub fn workspace_bytes(&self) -> u64 {
        let [z, y, x] = self.shape;
        (4 * (z * y * x + x) + 8 * (2 * z * y * self.half + self.scratch)) as u64
    }

    pub fn workspace(&self) -> Workspace {
        let [z, y, x] = self.shape;
        Workspace {
            real: vec![0.; z * y * x],
            spectrum: vec![Complex32::default(); z * y * self.half],
            row: vec![0.; x],
            transposed: vec![Complex32::default(); z * y * self.half],
            scratch: vec![Complex32::default(); self.scratch],
        }
    }

    pub fn forward(&self, work: &mut Workspace) -> Result<()> {
        let [z, y, x] = self.shape;
        for (input, output) in work
            .real
            .chunks_exact(x)
            .zip(work.spectrum.chunks_exact_mut(self.half))
        {
            work.row.copy_from_slice(input);
            self.forward_x
                .process_with_scratch(&mut work.row, output, &mut work.scratch)
                .map_err(|e| invalid(format!("deconvolution forward real FFT: {e}")))?;
        }
        for (input, output) in work
            .spectrum
            .chunks_exact(y * self.half)
            .zip(work.transposed.chunks_exact_mut(y * self.half))
        {
            transpose(input, output, y, self.half);
        }
        self.forward_y
            .process_with_scratch(&mut work.transposed, &mut work.scratch);
        transpose(&work.transposed, &mut work.spectrum, z, y * self.half);
        self.forward_z
            .process_with_scratch(&mut work.spectrum, &mut work.scratch);
        Ok(())
    }

    /// Consumes the spectrum, writing the normalized real inverse to `real`.
    pub fn inverse(&self, work: &mut Workspace) -> Result<()> {
        let [z, y, x] = self.shape;
        self.inverse_z
            .process_with_scratch(&mut work.spectrum, &mut work.scratch);
        transpose(&work.spectrum, &mut work.transposed, y * self.half, z);
        self.inverse_y
            .process_with_scratch(&mut work.transposed, &mut work.scratch);
        for (input, output) in work
            .transposed
            .chunks_exact(y * self.half)
            .zip(work.spectrum.chunks_exact_mut(y * self.half))
        {
            transpose(input, output, self.half, y);
        }
        let scale = 1. / (z * y * x) as f32;
        for (spectrum, output) in work
            .spectrum
            .chunks_exact_mut(self.half)
            .zip(work.real.chunks_exact_mut(x))
        {
            // These bins are real after the other inverse axes. Discard only
            // imaginary roundoff in the exact Hermitian symmetry constraints.
            spectrum[0].im = 0.;
            if x % 2 == 0 {
                spectrum[self.half - 1].im = 0.;
            }
            self.inverse_x
                .process_with_scratch(spectrum, output, &mut work.scratch)
                .map_err(|e| invalid(format!("deconvolution inverse real FFT: {e}")))?;
            for value in output {
                *value *= scale;
            }
        }
        Ok(())
    }
}

// Cache-sized tiles bound the working set on both sides of the permutation.
// This is a matrix transpose, independent of the FFT and PSF algorithms.
fn transpose(input: &[Complex32], output: &mut [Complex32], rows: usize, cols: usize) {
    for rb in (0..rows).step_by(16) {
        for cb in (0..cols).step_by(16) {
            for r in rb..(rb + 16).min(rows) {
                let row = &input[r * cols + cb..r * cols + (cb + 16).min(cols)];
                for (c, &v) in row.iter().enumerate() {
                    output[(cb + c) * rows + r] = v;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_transform_roundtrips_even_odd_and_singleton_axes() {
        for shape in [
            [1, 1, 1],
            [1, 3, 7],
            [4, 5, 6],
            [5, 4, 9],
            [9, 11, 18],
            [2, 17, 33],
        ] {
            let plan = RealFft3::new(shape).unwrap();
            let mut work = plan.workspace();
            let input: Vec<f32> = (0..work.real.len())
                .map(|i| ((i * 37 % 101) as f32 - 20.) / 13.)
                .collect();
            work.real.copy_from_slice(&input);
            plan.forward(&mut work).unwrap();
            let sum = input.iter().map(|&v| v as f64).sum::<f64>();
            assert!((work.spectrum[0].re as f64 - sum).abs() < 1e-4 * sum.abs().max(1.));
            plan.inverse(&mut work).unwrap();
            let worst = input
                .iter()
                .zip(&work.real)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(worst < 4e-6, "{shape:?}: {worst}");
            // Reuse both plans and the same buffers a second time.
            plan.forward(&mut work).unwrap();
            plan.inverse(&mut work).unwrap();
            assert!(input
                .iter()
                .zip(&work.real)
                .all(|(&a, &b)| (a - b).abs() < 8e-6));
            assert!(
                plan.workspace_bytes() >= (work.real.len() * 4 + work.spectrum.len() * 8) as u64
            );
        }
        assert!(RealFft3::new([0, 1, 1]).is_err());
        assert!(RealFft3::new([usize::MAX, 2, 1]).is_err());
    }

    #[test]
    fn asymmetric_circular_convolution_and_adjoint_match_direct_sums() {
        let shape = [3, 4, 7];
        let plan = RealFft3::new(shape).unwrap();
        let mut kernel = plan.workspace();
        // An asymmetric, genuinely 3D stencil.
        let taps = [([0, 0, 0], 0.5), ([1, 2, 3], 0.3), ([2, 0, 6], 0.2)];
        for (p, w) in taps {
            kernel.real[(p[0] * shape[1] + p[1]) * shape[2] + p[2]] = w;
        }
        plan.forward(&mut kernel).unwrap();
        let input: Vec<f32> = (0..shape.iter().product())
            .map(|i| (i * 13 % 31) as f32 / 31.)
            .collect();
        for adjoint in [false, true] {
            let mut work = plan.workspace();
            work.real.copy_from_slice(&input);
            plan.forward(&mut work).unwrap();
            for (v, h) in work.spectrum.iter_mut().zip(&kernel.spectrum) {
                *v *= if adjoint { h.conj() } else { *h };
            }
            plan.inverse(&mut work).unwrap();
            for z in 0..shape[0] {
                for y in 0..shape[1] {
                    for x in 0..shape[2] {
                        let q = [z, y, x];
                        let expected: f32 = taps
                            .iter()
                            .map(|(p, w)| {
                                let s: [usize; 3] = std::array::from_fn(|a| {
                                    if adjoint {
                                        (q[a] + p[a]) % shape[a]
                                    } else {
                                        (q[a] + shape[a] - p[a]) % shape[a]
                                    }
                                });
                                w * input[(s[0] * shape[1] + s[1]) * shape[2] + s[2]]
                            })
                            .sum();
                        assert!(
                            (work.real[(z * shape[1] + y) * shape[2] + x] - expected).abs() < 1e-6
                        );
                    }
                }
            }
        }
    }
}
