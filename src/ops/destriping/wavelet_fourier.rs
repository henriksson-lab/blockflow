// SPDX-License-Identifier: MIT
//
// Original work for this crate, written from the published description:
// Münch, Trtik, Marone & Stampanoni (2009), "Stripe and ring artifact removal
// with combined wavelet–Fourier filtering", Optics Express 17(10):8567.
//
// The method
// ----------
// A stripe running along plane axis `s` is constant along `s` and narrow
// across it. In a 2-D wavelet decomposition its detail energy lands only in
// the bands that are **high-pass across** the stripe and **low-pass along**
// it. Within such a band the stripe is still constant along `s`, so a 1-D
// Fourier transform along `s` puts it at (and near) zero frequency. The method
// multiplies each such band's 1-D spectrum along `s` by
//
//   g(f) = 1 - exp(-f² / (2σ²))
//
// and transforms back. The image's own detail in those bands loses only its
// slowly varying part along `s`. The other bands, and the coarsest
// approximation, are untouched, so structure across the stripe direction
// survives better than with a plain Fourier wedge.
//
// One departure from the paper, stated because it changes the meaning of σ.
// Münch et al. give σ in frequency *bins* of each band, which is a different
// physical frequency at each level. Here `σ` is in **cycles per pixel of the
// original plane**. A band sample at level `j` (0 = finest) spans `2^(j+1)`
// pixels, and the band's FFT index `k` over its `n_j` samples is
// `k / (n_j · 2^(j+1)) = k / N` cycles per pixel, where `N` is the padded
// length along `s`. The same σ therefore damps stripes longer than about
// `1 / σ` pixels at every level.
//
// Margins
// -------
// The transform and the band FFTs are periodic over the padded plane. Mirror
// padding makes the plane continuous across its own edges, but where the
// padding wraps around it joins the reflection of one edge to the
// reflection of the other, and those differ by however much the image does
// (a gradient across the plane, for one). The jump spreads over the support
// of the coarsest band, and so into the plane unless the margin keeps it
// away. Measured on a smooth 200 x 150 scene with a gradient of 0.5 per
// pixel and column stripes (input RMS error 3.39), RMS error out at margins
// 0 / 8 / 16 / 32 / 128: db4, 4 levels 2.49 / 0.72 / 0.72 / 0.68 / 0.68;
// db2, 4 levels 3.54 / 1.49 / 0.89 / 0.74 / 0.74; db4, 2 levels 1.92 / 1.70 /
// 1.70 / 1.70 / 1.70. The error settles once the margin is about two
// coarsest-band samples, `2^(levels + 1)`, whatever the order, so
// [`WaveletFourierParams`] raises a smaller margin to that. (Extending the
// plane symmetrically to twice its size removes the jump at any margin, but
// doubles the work per axis.) The levels are limited to `log2` of the
// plane's shorter side plus its margins, so the padding stays a bounded
// multiple of the plane.
//
// Limits: the stripes must be parallel to a plane axis, and stripes wider than
// `2^levels` pixels stay in the untouched approximation. Even a one-pixel
// stripe leaves `2^-levels` of its energy there, so `L` levels remove at most
// `1 - 2^-L` of it: the residual amplitude is at least `2^(-L/2)`, about 0.35
// at three levels and 0.25 at four. Measured on the tests' scene: 2.4x
// reduction at three levels, more than 3x at four.

use std::sync::Arc;

use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::mirror_pad;
use super::wavelet::{detail_band, forward_2d, inverse_2d, Daubechies, MAX_ORDER};
use super::PlaneDestriper;
use crate::error::{Error, Result};
use crate::ops::fft::next_smooth_length;
use crate::ops::shapes_agree;

/// The parameters of a wavelet–Fourier destriping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveletFourierParams {
    along: usize,
    order: usize,
    levels: usize,
    sigma: f64,
    margin: [usize; 2],
}

impl WaveletFourierParams {
    /// * `along`: the plane axis (0 or 1) the stripes **run along**. Stripes
    ///   constant down each column run along axis 0.
    /// * `order`: the Daubechies wavelet's vanishing moments, `1 ..= 10`.
    /// * `levels`: decomposition levels, `>= 1`; stripes up to about `2^levels`
    ///   pixels wide are treated.
    /// * `sigma`: damping width in cycles per pixel, `> 0`. Smaller removes
    ///   only longer stripes.
    /// * `margin`: mirror margin per plane axis, pixels. Raised to at least
    ///   [`Self::min_margin`] where it is less (see the module header).
    pub fn new(
        along: usize,
        order: usize,
        levels: usize,
        sigma: f64,
        margin: [usize; 2],
    ) -> Result<Self> {
        if along > 1 {
            return Err(Error::InvalidArgument(format!(
                "stripes run along plane axis 0 or 1; got {along}"
            )));
        }
        if order == 0 || order > MAX_ORDER {
            return Err(Error::InvalidArgument(format!(
                "the wavelet order must be 1 to {MAX_ORDER}; got {order}"
            )));
        }
        if levels == 0 || levels > 16 {
            return Err(Error::InvalidArgument(format!(
                "the wavelet levels must be 1 to 16; got {levels}"
            )));
        }
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "the damping sigma must be finite and positive; got {sigma}"
            )));
        }
        Ok(Self {
            along,
            order,
            levels,
            sigma,
            margin,
        })
    }

    pub fn levels(&self) -> usize {
        self.levels
    }

    /// The least margin used: `2^(levels + 1)` pixels, two samples of the
    /// coarsest band.
    pub fn min_margin(&self) -> usize {
        2usize << self.levels
    }

    /// The margin used per plane axis: the one given, raised to
    /// [`Self::min_margin`].
    pub fn margin(&self) -> [usize; 2] {
        self.margin.map(|m| m.max(self.min_margin()))
    }
}

/// The padded length along one axis: at least `least`, a multiple of
/// `2^levels`, and `5`-smooth so the band FFTs are fast.
fn padded_length(least: usize, levels: usize) -> usize {
    let unit = 1usize << levels;
    unit * next_smooth_length(least.div_ceil(unit))
}

pub(crate) fn cost_per_voxel(p: &WaveletFourierParams) -> f64 {
    // Two DWTs of 2·len taps per level (geometric in the levels) plus the band FFTs.
    8.0 * (2 * p.order) as f64 + 20.0
}

/// A planned wavelet–Fourier destriper for planes of one shape.
pub struct WaveletFourier {
    shape: [usize; 2],
    params: WaveletFourierParams,
    wavelet: Daubechies,
    padded: Array2<f64>,
    /// One forward and one inverse plan per level, along the stripe axis.
    plans: Vec<(Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>)>,
}

impl WaveletFourier {
    pub fn new(shape: [usize; 2], params: &WaveletFourierParams) -> Result<Self> {
        if shape[0] == 0 || shape[1] == 0 {
            return Err(Error::InvalidArgument(format!(
                "destriping needs a non-empty plane, got {shape:?}"
            )));
        }
        let p = *params;
        // The coarsest band must hold at least one sample of the plane and
        // its given margins; beyond that, levels only grow the padding (by
        // the minimum margin) without treating wider stripes.
        let side = (0..2)
            .map(|a| shape[a] + 2 * p.margin[a])
            .min()
            .unwrap_or(0);
        let most = side.ilog2() as usize;
        if p.levels > most {
            return Err(Error::InvalidArgument(format!(
                "{} wavelet levels need a plane side (plus twice its margin) of at least {}; \
                 this {} x {} plane with margins {:?} allows at most {most}",
                p.levels,
                1usize << p.levels,
                shape[0],
                shape[1],
                p.margin
            )));
        }
        let margin = p.margin();
        let padded_shape = [
            padded_length(shape[0] + 2 * margin[0], p.levels),
            padded_length(shape[1] + 2 * margin[1], p.levels),
        ];
        let mut planner = FftPlanner::new();
        let plans = (0..p.levels)
            .map(|level| {
                let n = padded_shape[p.along] >> (level + 1);
                (planner.plan_fft_forward(n), planner.plan_fft_inverse(n))
            })
            .collect();
        Ok(Self {
            shape,
            params: p,
            wavelet: Daubechies::new(p.order)?,
            padded: Array2::zeros((padded_shape[0], padded_shape[1])),
            plans,
        })
    }

    fn damp_bands(&mut self) {
        let p = self.params;
        let across = 1 - p.along;
        let dim = self.padded.dim();
        let full = [dim.0, dim.1][p.along] as f64;
        let two_sigma2 = 2.0 * p.sigma * p.sigma;
        for level in 0..p.levels {
            let (rows, cols) = detail_band(dim, level, across);
            let (forward, inverse) = &self.plans[level];
            let n = forward.len();
            let weights: Vec<f64> = (0..n)
                .map(|k| {
                    let signed = if k <= n / 2 {
                        k as f64
                    } else {
                        k as f64 - n as f64
                    };
                    let f = signed / full;
                    (1.0 - (-f * f / two_sigma2).exp()) / n as f64
                })
                .collect();
            let mut band = self.padded.slice_mut(ndarray::s![rows, cols]);
            let mut buffer = vec![Complex::new(0.0, 0.0); n];
            let lanes = band.len_of(ndarray::Axis(across));
            for lane in 0..lanes {
                let mut line = band.index_axis_mut(ndarray::Axis(across), lane);
                for (slot, &v) in buffer.iter_mut().zip(line.iter()) {
                    *slot = Complex::new(v, 0.0);
                }
                forward.process(&mut buffer);
                for (slot, &w) in buffer.iter_mut().zip(&weights) {
                    *slot *= w;
                }
                inverse.process(&mut buffer);
                for (v, slot) in line.iter_mut().zip(&buffer) {
                    *v = slot.re;
                }
            }
        }
    }
}

impl PlaneDestriper for WaveletFourier {
    fn destripe(
        &mut self,
        input: ArrayView2<'_, f64>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        shapes_agree(
            input.shape(),
            &self.shape,
            "wavelet-Fourier destripe (plane)",
        )?;
        shapes_agree(
            input.shape(),
            out.shape(),
            "wavelet-Fourier destripe (output)",
        )?;
        let [m0, m1] = self.params.margin();
        mirror_pad(input, [m0, m1], &mut self.padded);
        forward_2d(&mut self.padded, self.params.levels, &self.wavelet)?;
        self.damp_bands();
        inverse_2d(&mut self.padded, self.params.levels, &self.wavelet)?;
        out.assign(
            &self
                .padded
                .slice(ndarray::s![m0..m0 + self.shape[0], m1..m1 + self.shape[1]]),
        );
        Ok(())
    }
}
