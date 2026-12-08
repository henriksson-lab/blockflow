// SPDX-License-Identifier: MIT
//
// Original work for this crate.
//
// Destriping, several ways, on planes of any orientation.
//
// What a stripe is, and why there is more than one method
// -------------------------------------------------------
// A stripe is an artefact that is (nearly) constant along one direction in a
// plane and narrow across it. Microscopes make several kinds:
// * light-sheet shadows, where an absorber attenuates the sheet downstream of
//   it, so the stripe starts at the absorber and multiplies the signal;
// * FIB-SEM curtaining;
// * detector fixed-pattern noise;
// * tomographic rings in a sinogram.
// The methods here differ in what they assume about the stripe:
//
// | method | stripe model | cost | from |
// |---|---|---|---|
// | [`DestripeMethod::Wedge`] | infinitely long, at any angle; all its energy on one line of the spectrum | 2 FFTs | `ops::destripe` |
// | [`DestripeMethod::WaveletFourier`] | infinitely long, axis-aligned, at the scales of the chosen wavelet levels | a DWT and a 1-D FFT per band | Münch, Trtik, Marone & Stampanoni 2009, *Opt. Express* 17:8567 |
// | [`DestripeMethod::Variational`] | a random field smeared by an elongated kernel: stripes of **finite** length at any angle; the image piecewise smooth (total variation) | `6 x iterations` FFTs | Fehrenbach, Weiss & Lorenzo 2012, *IEEE TIP* 21:4420 ("VSNR") |
//
// A filter removes a band of frequencies whether or not a stripe put energy
// there. The variational method instead asks how much of the image can be
// explained as smeared stripe noise without paying in total variation. It is
// the one to use when stripes start and stop, as light-sheet shadows do. It is
// also the slowest.
//
// Additive or multiplicative
// --------------------------
// A shadow multiplies the signal: the observation is `offset + A · S`, where
// `offset` is the camera's dark level and `S ≤ 1` is the sheet's
// transmission. [`StripeDomain::Multiplicative`] runs any method on
// `ln(v - offset)` and applies what it removed as a **factor**:
// `out = offset + (v - offset) · exp(w' - w)`. A voxel the method leaves alone
// is returned unchanged, including voxels at or below the offset, where the
// logarithm is clamped at `floor`.
//
// Orientation
// -----------
// [`PlaneAxes`] picks the planes. `Yx` gives ordinary sections. `Zy` and `Zx`
// give planes that contain the axial direction, where streaks that persist
// through depth (detector fixed pattern, axial smear) appear as stripes along
// axis 0 of the plane. Every angle and axis below is measured in the plane's
// own axes: its first axis is the lower-numbered volume axis.
//
// Planes are independent, so the op reaches nothing along the plane normal
// and the whole extent of both in-plane axes.

pub mod variational;
pub mod wavelet;
pub mod wavelet_fourier;

use ndarray::{Array2, ArrayView2, ArrayView3, ArrayViewMut2, ArrayViewMut3, Axis};
use rayon::prelude::*;

use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::op::{Anchor, BlockOp, Slicing};
use crate::reach::{AxisReach, Reach};
use crate::voxels::Voxels;

use super::destripe::{DestripeParams, Destriper};
use super::ridge::Boundary;
use super::shapes_agree;

pub use variational::{StripeKernel, StripePrior, VariationalParams};
pub use wavelet_fourier::WaveletFourierParams;

/// Which planes of a `z, y, x` volume are destriped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneAxes {
    /// `y, x` planes, one per `z`: ordinary sections.
    Yx,
    /// `z, x` planes, one per `y`.
    Zx,
    /// `z, y` planes, one per `x`.
    Zy,
}

impl PlaneAxes {
    /// The volume axis the planes are stacked along.
    pub fn normal(self) -> usize {
        match self {
            Self::Yx => 0,
            Self::Zx => 1,
            Self::Zy => 2,
        }
    }

    /// The plane's first and second axes, as volume axes.
    pub fn in_plane(self) -> [usize; 2] {
        match self {
            Self::Yx => [1, 2],
            Self::Zx => [0, 2],
            Self::Zy => [0, 1],
        }
    }
}

/// Whether the stripes add to the signal or multiply it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StripeDomain {
    Additive,
    /// Stripes multiply `v - offset`. `floor > 0` bounds the logarithm below.
    Multiplicative {
        offset: f64,
        floor: f64,
    },
}

impl StripeDomain {
    pub fn multiplicative(offset: f64, floor: f64) -> Result<Self> {
        if !offset.is_finite() || !floor.is_finite() || floor <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "a multiplicative stripe model needs a finite offset and a positive floor; got \
                 offset {offset}, floor {floor}"
            )));
        }
        Ok(Self::Multiplicative { offset, floor })
    }
}

/// A destriper of planes of one shape, built once and reused per plane.
pub trait PlaneDestriper: Send {
    /// Destripe one plane of the planned shape into `out`.
    fn destripe(&mut self, input: ArrayView2<'_, f64>, out: ArrayViewMut2<'_, f64>) -> Result<()>;
}

impl PlaneDestriper for Destriper {
    fn destripe(&mut self, input: ArrayView2<'_, f64>, out: ArrayViewMut2<'_, f64>) -> Result<()> {
        self.destripe_plane_into(input, out)
    }
}

/// One of the destriping methods, with its parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum DestripeMethod {
    Wedge(DestripeParams),
    WaveletFourier(WaveletFourierParams),
    Variational(VariationalParams),
}

impl DestripeMethod {
    /// Plan the method for planes of `shape` (the plane's first, second axis).
    pub fn planner(&self, shape: [usize; 2]) -> Result<Box<dyn PlaneDestriper>> {
        Ok(match self {
            Self::Wedge(p) => Box::new(Destriper::new(shape, p)?),
            Self::WaveletFourier(p) => Box::new(wavelet_fourier::WaveletFourier::new(shape, p)?),
            Self::Variational(p) => Box::new(variational::Variational::new(shape, p)?),
        })
    }

    /// Estimated work per voxel, in the units of [`BlockOp::cost_per_voxel`].
    pub fn cost_per_voxel(&self) -> f64 {
        match self {
            Self::Wedge(_) => 40.0,
            Self::WaveletFourier(p) => wavelet_fourier::cost_per_voxel(p),
            Self::Variational(p) => variational::cost_per_voxel(p),
        }
    }
}

/// Mirror-extend `input` into `padded`, with `margin` reflected rows and
/// columns before it and the rest of `padded` after it, reflected (and
/// reflected back, past a whole reflection).
///
/// The padded plane is continuous across the input's edges, but **not
/// across its own**: a periodic transform of it joins the end of the
/// trailing padding to the start of the leading one, two reflections of
/// opposite edges that differ by what the image does across the plane. The
/// margin is what keeps that jump away from the input; each method says how
/// much it needs.
pub(crate) fn mirror_pad(input: ArrayView2<'_, f64>, margin: [usize; 2], padded: &mut Array2<f64>) {
    let (rows, cols) = input.dim();
    let [m0, m1] = [margin[0] as isize, margin[1] as isize];
    for ((r, c), slot) in padded.indexed_iter_mut() {
        let i = Boundary::Reflect.index(r as isize - m0, rows);
        let j = Boundary::Reflect.index(c as isize - m1, cols);
        *slot = input[[i, j]];
    }
}

/// Destripe every plane of `input` (stacked along `plane.normal()`) into
/// `out`, in the given domain, planes in parallel.
pub fn destripe_volume_into<T>(
    input: ArrayView3<'_, T>,
    plane: PlaneAxes,
    domain: StripeDomain,
    method: &DestripeMethod,
    mut out: ArrayViewMut3<'_, f64>,
) -> Result<()>
where
    T: Copy + Into<f64> + Sync,
{
    shapes_agree(input.shape(), out.shape(), "destripe_volume_into")?;
    let normal = plane.normal();
    let [a, b] = plane.in_plane();
    let shape = [input.len_of(Axis(a)), input.len_of(Axis(b))];
    let count = input.len_of(Axis(normal));
    if count == 0 || shape[0] == 0 || shape[1] == 0 {
        return Ok(());
    }
    // Fail on bad parameters once, before any thread starts.
    drop(method.planner(shape)?);
    let planes: Vec<Result<Array2<f64>>> = (0..count)
        .into_par_iter()
        .map_init(
            || method.planner(shape),
            |planner, index| {
                let planner = planner
                    .as_mut()
                    .map_err(|e| Error::invalid(e.to_string()))?;
                let source = input.index_axis(Axis(normal), index);
                let values = source.mapv(|v| v.into());
                destripe_one(values.view(), domain, planner.as_mut())
            },
        )
        .collect();
    for (index, result) in planes.into_iter().enumerate() {
        out.index_axis_mut(Axis(normal), index).assign(&result?);
    }
    Ok(())
}

fn destripe_one(
    values: ArrayView2<'_, f64>,
    domain: StripeDomain,
    planner: &mut dyn PlaneDestriper,
) -> Result<Array2<f64>> {
    let mut result = Array2::zeros(values.dim());
    match domain {
        StripeDomain::Additive => planner.destripe(values, result.view_mut())?,
        StripeDomain::Multiplicative { offset, floor } => {
            let logs = values.mapv(|v| (v - offset).max(floor).ln());
            planner.destripe(logs.view(), result.view_mut())?;
            ndarray::Zip::from(&mut result)
                .and(&values)
                .and(&logs)
                .for_each(|r, &v, &w| *r = offset + (v - offset) * (*r - w).exp());
        }
    }
    Ok(result)
}

/// [`destripe_volume_into`] as a [`BlockOp`]: it reaches the whole of the
/// two in-plane axes and nothing along the normal. Output is `f64`.
pub struct DestripingOp {
    name: &'static str,
    plane: PlaneAxes,
    domain: StripeDomain,
    method: DestripeMethod,
    cost: f64,
}

impl DestripingOp {
    pub fn new(
        name: &'static str,
        plane: PlaneAxes,
        domain: StripeDomain,
        method: DestripeMethod,
    ) -> Self {
        let cost = method.cost_per_voxel();
        Self {
            name,
            plane,
            domain,
            method,
            cost,
        }
    }

    pub fn method(&self) -> &DestripeMethod {
        &self.method
    }

    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = cost;
        self
    }
}

impl BlockOp for DestripingOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, axis: usize, volume_len: usize) -> usize {
        if axis == self.plane.normal() {
            0
        } else {
            volume_len
        }
    }

    fn reach_spec(&self, _volume: [usize; 3]) -> Reach {
        let mut axes = [AxisReach::All, AxisReach::All, AxisReach::All];
        axes[self.plane.normal()] = AxisReach::none();
        Reach::per_axis(axes)
    }

    fn slicing(&self) -> Slicing {
        Slicing::Whole(
            "each plane is destriped as a whole (a Fourier transform or a global variational \
             solve), so a cut inside a plane changes every output voxel of it",
        )
    }

    fn accepts(&self, dtype: Dtype) -> bool {
        dtype != Dtype::F16
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::F64
    }

    fn apply(&self, input: &Voxels, out: &mut Voxels, at: &Anchor) -> Result<()> {
        let shape = input.shape();
        for axis in self.plane.in_plane() {
            if at.offset[axis] != 0 || shape[axis] != at.volume[axis] {
                return Err(Error::InvalidArgument(format!(
                    "{}: destriping works on whole planes, so the buffer must span axis {axis} \
                     (all {} voxels from 0); it starts at {} and spans {}",
                    self.name, at.volume[axis], at.offset[axis], shape[axis]
                )));
            }
        }
        let out = out.view_mut::<f64>()?;
        dispatch_f64_input!(
            input,
            Error::InvalidArgument(format!("{}: no buffer holds half-precision", self.name)),
            |view| { destripe_volume_into(view, self.plane, self.domain, &self.method, out) }
        )
    }

    /// Not declared: the methods return a constant only to rounding.
    fn constant_maps_to(&self, _value: f64) -> Option<f64> {
        None
    }

    fn cost_per_voxel(&self) -> f64 {
        self.cost
    }
}

#[cfg(test)]
mod tests;
