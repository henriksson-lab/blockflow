// SPDX-License-Identifier: MIT
//! Interpolating cubic B-spline coefficients, with clamped coefficient extension.
//! At integer nodes `f[i]=(c[i-1]+4c[i]+c[i+1])/6`. Replicating coefficients at
//! true image boundaries gives endpoint diagonals 5 instead of 4. Solving this
//! tridiagonal system is global along one axis; three separable passes produce
//! coefficients for `TransformInterpolation::CubicBSpline`.
use crate::{
    fragment::{BlockOutput, BlockView, FragmentOp, SeamFold},
    Dtype, Error, Result,
};
use ndarray::{ArrayView3, ArrayViewMut3, Axis};

pub fn coefficients_axis(
    input: ArrayView3<'_, f64>,
    mut output: ArrayViewMut3<'_, f64>,
    axis: usize,
) -> Result<()> {
    if axis >= 3 || input.shape() != output.shape() || input.shape().contains(&0) {
        return Err(Error::invalid(
            "spline coefficients require matching nonempty shapes and an axis in 0..3",
        ));
    }
    let n = input.shape()[axis];
    let mut diagonal = vec![0.; n];
    let mut values = vec![0.; n];
    for (source, mut target) in input
        .lanes(Axis(axis))
        .into_iter()
        .zip(output.lanes_mut(Axis(axis)))
    {
        if source.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "B-spline coefficient preparation requires finite input",
            ));
        }
        if n == 1 {
            target[0] = source[0];
            continue;
        }
        for i in 0..n {
            diagonal[i] = if i == 0 || i + 1 == n { 5. } else { 4. };
            values[i] = 6. * source[i];
        }
        for i in 1..n {
            let factor = 1. / diagonal[i - 1];
            diagonal[i] -= factor;
            values[i] -= factor * values[i - 1];
        }
        values[n - 1] /= diagonal[n - 1];
        for i in (0..n - 1).rev() {
            values[i] = (values[i] - values[i + 1]) / diagonal[i];
        }
        for (out, &v) in target.iter_mut().zip(&values) {
            *out = v;
        }
    }
    Ok(())
}
pub struct SplineCoefficientsOp {
    axis: usize,
}
impl SplineCoefficientsOp {
    pub fn new(axis: usize) -> Result<Self> {
        if axis >= 3 {
            return Err(Error::invalid("spline axis must be in 0..3"));
        }
        Ok(Self { axis })
    }
}
impl FragmentOp for SplineCoefficientsOp {
    fn name(&self) -> &'static str {
        "cubic spline coefficient line solve"
    }
    fn reach(&self, axis: usize, len: usize) -> usize {
        if axis == self.axis {
            len
        } else {
            0
        }
    }
    fn reads_pixels(&self) -> bool {
        true
    }
    fn writes_pixels(&self) -> bool {
        true
    }
    fn produces(&self, _: Dtype) -> Dtype {
        Dtype::F64
    }
    fn scratch_bytes(&self, read: [usize; 3]) -> u64 {
        (read[self.axis] as u64).saturating_mul(16)
    }
    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }
    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        if at.read.start[self.axis] != 0 || at.read.shape[self.axis] != at.volume()[self.axis] {
            return Err(Error::invalid(
                "spline prefilter must read complete coefficient lines",
            ));
        }
        let input = at.pixels()?.as_array()?.view::<f64>()?;
        let mut output = at.output_buffer(0.)?;
        coefficients_axis(
            input,
            output
                .as_array_mut()
                .ok_or_else(|| Error::invalid("spline output is not resident"))?
                .view_mut::<f64>()?,
            self.axis,
        )?;
        Ok(BlockOutput::nothing().with_pixels(output))
    }
}
