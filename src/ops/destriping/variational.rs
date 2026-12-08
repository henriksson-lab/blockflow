// SPDX-License-Identifier: MIT
//
// Original work for this crate, written from the published model:
// Fehrenbach, Weiss & Lorenzo (2012), "Variational algorithms to remove
// stationary noise: applications to microscopy imaging", IEEE Trans. Image
// Process. 21(10):4420 ("VSNR"). The solver is Chambolle & Pock (2011), "A
// first-order primal-dual algorithm for convex problems with applications to
// imaging", J. Math. Imaging Vis. 40:120, Algorithms 1 and 2.
//
// The model
// ---------
// The observation is `u0 = u + ψ * λ`, where `u` is the image, `ψ` is a known
// elongated kernel, and `λ` is an unknown random field. The convolution with
// `ψ` turns a sparse or white `λ` into streaks of the kernel's length. A
// stripe of finite length is a short line of `λ` convolved with `ψ`, so
// stripes that start at an absorber are in the model. Stripes that cross the
// whole plane are a special case. The estimate is
//
//   λ* = argmin_λ  ‖∇(u0 - ψ * λ)‖_{2,1} + φ(λ)
//
// The first term is the isotropic total variation of the restored image. It
// is cheap when the image is piecewise smooth and expensive when streaks cross
// it. `φ` is the prior on the noise: `α/2 ‖λ‖²` for a Gaussian field
// ([`StripePrior::Gaussian`]), `α ‖λ‖₁` for an impulsive one
// ([`StripePrior::Laplace`]). The output is `u0 - ψ * λ*`.
//
// The solver
// ----------
// With `K = ∇ ∘ (ψ *)` and `F(q) = ‖q - ∇u0‖_{2,1}`, this is
// `min F(Kλ) + φ(λ)`. Chambolle–Pock alternates
//
//   y  ← proj_{‖·‖≤1}(y + σ (K λ̄ - ∇u0))       (prox of σF*)
//   λ' ← prox_{τφ}(λ - τ Kᵀ y)
//   λ̄  ← λ' + θ (λ' - λ)
//
// with `στ ‖K‖² < 1`. All the convolutions are diagonal in the Fourier domain
// of the (mirror-padded, periodic) plane, so `‖K‖²` is computed exactly as
// the maximum over frequencies of `(|D₀|² + |D₁|²) ψ̂²`. Here `Dᵢ` are the
// periodic forward differences. The Gaussian prior is `α`-strongly convex, so
// that case uses the accelerated step sizes (Algorithm 2, `γ = α`). Each
// iteration is six real FFTs of the padded plane.
//
// The kernel
// ----------
// `ψ` is defined by its Fourier transform, so it needs no sampling and any
// angle is exact. It sums to one. `f_a`, `f_c` are the frequency components
// along and across the stripe direction at `angle`.
// * [`StripeKernel::Gaussian`]: `ψ̂ = exp(-2π² (σ_a² f_a² + σ_c² f_c²))`,
//   symmetric. For stripes that extend both ways from wherever they are
//   seeded (FIB curtains, detector lines). `σ_a` is about the stripes' length
//   and `σ_c` their width.
// * [`StripeKernel::OneSided`]: an exponential of length `ℓ` running in the
//   `+angle` direction only, times the Gaussian across. Its transform is
//   `exp(-2π² σ_c² f_c²) / (1 + 2πi ℓ f_a)`. This is a light-sheet shadow:
//   it starts at the absorber and fades downstream as scattered light refills
//   it. The kernel is not symmetric, so `ψ̂` is complex and the adjoint uses
//   its conjugate.
//
// Scale
// -----
// The total variation scales with the intensity and the Gaussian prior with
// its square, so `α` is not dimensionless. For intensities of order `s`,
// `α ≈ 1/s` is a reasonable start. In the multiplicative domain the values
// are logarithms, `s ≈ 1`.

use ndarray::{Array2, ArrayView2, ArrayViewMut2, Zip};
use rustfft::num_complex::Complex;

use super::{mirror_pad, PlaneDestriper};
use crate::error::{Error, Result};
use crate::ops::fft::{next_smooth_length, RealTransform2, Spectrum};
use crate::ops::shapes_agree;

/// The prior on the noise field `λ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StripePrior {
    /// `α/2 ‖λ‖²`: stripes from a Gaussian field.
    Gaussian(f64),
    /// `α ‖λ‖₁`: stripes from sparse impulses.
    Laplace(f64),
}

impl StripePrior {
    fn weight(self) -> f64 {
        match self {
            Self::Gaussian(a) | Self::Laplace(a) => a,
        }
    }
}

/// The shape of the stripe kernel `ψ`, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StripeKernel {
    /// A symmetric Gaussian, widths `along > 0` and `across >= 0`.
    Gaussian { along: f64, across: f64 },
    /// An exponential of `length > 0` in the `+angle` direction only, and a
    /// Gaussian of width `across >= 0` across it.
    OneSided { length: f64, across: f64 },
}

impl StripeKernel {
    fn check(self) -> Result<()> {
        let (long, across) = match self {
            Self::Gaussian { along, across } => (along, across),
            Self::OneSided { length, across } => (length, across),
        };
        if !long.is_finite() || long <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "the kernel's extent along the stripes must be positive; got {long}"
            )));
        }
        if !across.is_finite() || across < 0.0 {
            return Err(Error::InvalidArgument(format!(
                "the kernel's width across the stripes must not be negative; got {across}"
            )));
        }
        Ok(())
    }

    /// `ψ̂` at frequency components `fa` (along) and `fc` (across).
    fn transform(self, fa: f64, fc: f64) -> Complex<f64> {
        let tau = 2.0 * std::f64::consts::PI;
        match self {
            Self::Gaussian { along, across } => Complex::new(
                (-0.5 * tau * tau * (along * along * fa * fa + across * across * fc * fc)).exp(),
                0.0,
            ),
            Self::OneSided { length, across } => {
                let side = (-0.5 * tau * tau * across * across * fc * fc).exp();
                Complex::new(side, 0.0) / Complex::new(1.0, tau * length * fa)
            }
        }
    }
}

/// The parameters of a variational destriping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariationalParams {
    angle: f64,
    kernel: StripeKernel,
    prior: StripePrior,
    iterations: usize,
    margin: [usize; 2],
}

impl VariationalParams {
    /// * `angle`: the direction the stripes run along, radians, from plane
    ///   axis 0 towards axis 1 (as in [`crate::ops::destripe::DestripeParams`]).
    /// * `kernel`: the stripe kernel's shape and size.
    /// * `prior`: the noise prior and its weight `α > 0`.
    /// * `iterations`: Chambolle–Pock iterations, `>= 1`.
    /// * `margin`: mirror margin per plane axis, pixels.
    pub fn new(
        angle: f64,
        kernel: StripeKernel,
        prior: StripePrior,
        iterations: usize,
        margin: [usize; 2],
    ) -> Result<Self> {
        if !angle.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "the stripe angle must be finite; got {angle}"
            )));
        }
        kernel.check()?;
        let alpha = prior.weight();
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "the prior weight must be finite and positive; got {alpha}"
            )));
        }
        if iterations == 0 {
            return Err(Error::InvalidArgument(
                "a variational destriping needs at least one iteration".into(),
            ));
        }
        Ok(Self {
            angle,
            kernel,
            prior,
            iterations,
            margin,
        })
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }
}

pub(crate) fn cost_per_voxel(p: &VariationalParams) -> f64 {
    // Six transforms per iteration, each about a sixth of the wedge's two.
    20.0 * 6.0 * p.iterations as f64
}

/// A planned variational destriper for planes of one shape.
pub struct Variational {
    shape: [usize; 2],
    params: VariationalParams,
    transform: RealTransform2,
    /// `ψ̂`.
    psi: Array2<Complex<f64>>,
    /// The forward-difference symbols along each axis.
    d0: Array2<Complex<f64>>,
    d1: Array2<Complex<f64>>,
    /// `‖K‖²`.
    norm2: f64,
    spectrum: [Spectrum; 2],
}

impl Variational {
    pub fn new(shape: [usize; 2], params: &VariationalParams) -> Result<Self> {
        if shape[0] == 0 || shape[1] == 0 {
            return Err(Error::InvalidArgument(format!(
                "destriping needs a non-empty plane, got {shape:?}"
            )));
        }
        let p = *params;
        let padded = [
            next_smooth_length(shape[0] + 2 * p.margin[0]),
            next_smooth_length(shape[1] + 2 * p.margin[1]),
        ];
        let transform = RealTransform2::new(padded)?;
        let [rows, width] = transform.spectrum_shape();
        let (along, across) = (
            [p.angle.cos(), p.angle.sin()],
            [-p.angle.sin(), p.angle.cos()],
        );
        let tau = 2.0 * std::f64::consts::PI;
        let frequency = |r: usize, c: usize| {
            let n0 = padded[0] as isize;
            let signed = if (r as isize) <= n0 / 2 {
                r as isize
            } else {
                r as isize - n0
            };
            [
                signed as f64 / padded[0] as f64,
                c as f64 / padded[1] as f64,
            ]
        };
        let psi = Array2::from_shape_fn((rows, width), |(r, c)| {
            let f = frequency(r, c);
            let fa = f[0] * along[0] + f[1] * along[1];
            let fc = f[0] * across[0] + f[1] * across[1];
            p.kernel.transform(fa, fc)
        });
        let d0 = Array2::from_shape_fn((rows, width), |(r, _)| {
            Complex::from_polar(1.0, tau * r as f64 / padded[0] as f64) - 1.0
        });
        let d1 = Array2::from_shape_fn((rows, width), |(_, c)| {
            Complex::from_polar(1.0, tau * c as f64 / padded[1] as f64) - 1.0
        });
        let mut norm2 = 0.0f64;
        Zip::from(&psi).and(&d0).and(&d1).for_each(|s, a, b| {
            norm2 = norm2.max((a.norm_sqr() + b.norm_sqr()) * s.norm_sqr());
        });
        Ok(Self {
            shape,
            params: p,
            spectrum: [transform.spectrum(), transform.spectrum()],
            transform,
            psi,
            d0,
            d1,
            norm2,
        })
    }

    /// `ψ * λ`, into `out`.
    fn smear(&mut self, lambda: &Array2<f64>, out: &mut Array2<f64>) -> Result<()> {
        let [s, _] = &mut self.spectrum;
        self.transform.forward(lambda.view(), s)?;
        Zip::from(&mut *s).and(&self.psi).for_each(|v, &w| *v *= w);
        self.transform.inverse(s, out)
    }

    /// `K λ = ∇(ψ * λ)`, into `g0`, `g1`.
    fn apply_k(
        &mut self,
        lambda: &Array2<f64>,
        g0: &mut Array2<f64>,
        g1: &mut Array2<f64>,
    ) -> Result<()> {
        let [s0, s1] = &mut self.spectrum;
        self.transform.forward(lambda.view(), s0)?;
        Zip::from(&mut *s0)
            .and(&mut *s1)
            .and(&self.psi)
            .and(&self.d0)
            .and(&self.d1)
            .for_each(|a, b, &w, &e0, &e1| {
                let v = *a * w;
                *a = v * e0;
                *b = v * e1;
            });
        self.transform.inverse(s0, g0)?;
        self.transform.inverse(s1, g1)
    }

    /// `Kᵀ y = ψ * ∇ᵀ y`, into `out`.
    fn apply_kt(
        &mut self,
        y0: &Array2<f64>,
        y1: &Array2<f64>,
        out: &mut Array2<f64>,
    ) -> Result<()> {
        let [s0, s1] = &mut self.spectrum;
        self.transform.forward(y0.view(), s0)?;
        self.transform.forward(y1.view(), s1)?;
        Zip::from(&mut *s0)
            .and(&*s1)
            .and(&self.psi)
            .and(&self.d0)
            .and(&self.d1)
            .for_each(|a, &b, &w, &e0, &e1| {
                *a = (*a * e0.conj() + b * e1.conj()) * w.conj();
            });
        self.transform.inverse(s0, out)
    }
}

/// Periodic forward differences of `u` along both axes.
fn gradient(u: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (n0, n1) = u.dim();
    let g0 = Array2::from_shape_fn((n0, n1), |(i, j)| u[[(i + 1) % n0, j]] - u[[i, j]]);
    let g1 = Array2::from_shape_fn((n0, n1), |(i, j)| u[[i, (j + 1) % n1]] - u[[i, j]]);
    (g0, g1)
}

impl PlaneDestriper for Variational {
    fn destripe(
        &mut self,
        input: ArrayView2<'_, f64>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        shapes_agree(input.shape(), &self.shape, "variational destripe (plane)")?;
        shapes_agree(input.shape(), out.shape(), "variational destripe (output)")?;
        let [p0, p1] = self.transform.shape();
        let mut u0 = Array2::zeros((p0, p1));
        mirror_pad(input, self.params.margin, &mut u0);
        let (b0, b1) = gradient(&u0);

        let mut lambda = Array2::<f64>::zeros((p0, p1));
        let mut bar = lambda.clone();
        let (mut y0, mut y1) = (lambda.clone(), lambda.clone());
        let (mut k0, mut k1) = (lambda.clone(), lambda.clone());
        let mut kt = lambda.clone();
        let norm = self.norm2.sqrt().max(f64::MIN_POSITIVE);
        let (mut tau, mut sigma) = (0.99 / norm, 0.99 / norm);
        let prior = self.params.prior;

        for _ in 0..self.params.iterations {
            self.apply_k(&bar, &mut k0, &mut k1)?;
            Zip::from(&mut y0)
                .and(&mut y1)
                .and(&k0)
                .and(&k1)
                .and(&b0)
                .and(&b1)
                .for_each(|y0, y1, &k0, &k1, &b0, &b1| {
                    let v0 = *y0 + sigma * (k0 - b0);
                    let v1 = *y1 + sigma * (k1 - b1);
                    let scale = v0.hypot(v1).max(1.0);
                    *y0 = v0 / scale;
                    *y1 = v1 / scale;
                });
            self.apply_kt(&y0, &y1, &mut kt)?;
            let theta = match prior {
                StripePrior::Gaussian(alpha) => 1.0 / (1.0 + 2.0 * alpha * tau).sqrt(),
                StripePrior::Laplace(_) => 1.0,
            };
            Zip::from(&mut lambda)
                .and(&mut bar)
                .and(&kt)
                .for_each(|l, b, &g| {
                    let v = *l - tau * g;
                    let next = match prior {
                        StripePrior::Gaussian(alpha) => v / (1.0 + tau * alpha),
                        StripePrior::Laplace(alpha) => {
                            let t = tau * alpha;
                            v.signum() * (v.abs() - t).max(0.0)
                        }
                    };
                    *b = next + theta * (next - *l);
                    *l = next;
                });
            tau *= theta;
            sigma /= theta;
        }

        let mut stripes = Array2::zeros((p0, p1));
        self.smear(&lambda, &mut stripes)?;
        let [m0, m1] = self.params.margin;
        Zip::from(&mut out)
            .and(&input)
            .and(&stripes.slice(ndarray::s![m0..m0 + self.shape[0], m1..m1 + self.shape[1]]))
            .for_each(|o, &v, &s| *o = v - s);
        Ok(())
    }
}
