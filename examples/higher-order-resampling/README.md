# Higher-order intensity resampling

Compare linear, **Keys cubic convolution (a = −0.5)**, **Lanczos-3** and
**interpolating cubic B-spline** resampling of an OME-Zarr image. The example
uses the existing planned warp framework with explicit source footprints,
including a proper coefficient prefilter for B-splines.

```bash
cargo run --release -p blockflow-higher-order-resampling -- \
  prepare --out /tmp/resample-demo
cargo run --release -p blockflow-higher-order-resampling -- \
  run --config /tmp/resample-demo/config.json --out /tmp/resample-demo/resampled
```

`prepare` creates a smooth analytic intensity field. Edit the configuration's
`input`, `output_shape` and `runtime` for your data. The input selection has
`input`, `channel`, `time` and `level`; output shapes and block sizes use z,y,x.
Only scale/translation physical metadata are supported; unsupported transforms
are rejected. Existing output directories are never overwritten.

## Geometry and kernels

The inverse map is the centered, half-voxel resize convention:

```text
source_coordinate = (output_index + 0.5) * input_shape/output_shape - 0.5
output_spacing = input_spacing * input_shape/output_shape
output_origin = input_origin + 0.5*(input_shape/output_shape - 1)*input_spacing
```

This preserves voxel-center geometry when image shape changes. Sampling extends
the input at true boundaries by clamping; internal block edges use the source
footprint declared by the planner. Results are f64 intensities. Cubic/Lanczos
weights can overshoot the input range, and outputs are deliberately not clipped.
Use nearest-neighbor sampling for categorical labels.

| Output group | Method |
| --- | --- |
| `linear/0` | Linear interpolation baseline |
| `cubic/0` | Catmull–Rom/Keys convolution, four taps per axis |
| `lanczos3/0` | Normalized `sinc(x)*sinc(x/3)`, six taps per axis |
| `bspline3/0` | Cubic B-spline evaluation of prefiltered coefficients |
| `summary.json` | Coordinates, physical frames, block counts and source-footprint bounds |

Each output group has OME metadata preserving spatial units and carrying the
new scale and translation. Whole-volume and tiled evaluation use the same
sampling weights and global coordinates.

**Interpolation alone is not anti-aliasing.** Before substantial minification,
compose an explicit low-pass filter appropriate to the target spacing. This
example point-samples and does not silently choose a smoothing scale. Smoother
looking output is not evidence that detail or noise statistics were preserved.

## B-spline coefficient preparation

Raw samples are not cubic B-spline coefficients. At integer positions, the
coefficients satisfy:

```text
sample[i] = (coefficient[i-1] + 4*coefficient[i] + coefficient[i+1]) / 6
```

[`ops::spline`](../../src/ops/spline.rs) solves this tridiagonal system along
each axis. Boundary coefficients are replicated, giving endpoint diagonal 5
instead of 4; a singleton line is unchanged. This matches the clamped coefficient
extension used by the evaluator.

The prefilter has a **whole-line dependency**, not a four-pixel halo. The example
runs three planned line-strip passes, with one whole axis per strip and a bounded
cross-section. Cross-section block edges are reduced to fit the memory cap.
`SplineCoefficientsOp` declares its dependency and line scratch explicitly.
A single coefficient line that cannot fit is refused. Finite input is required
for the coefficient solve; missing-data reconstruction needs a different model.

[`ops::transform`](../../src/ops/transform.rs) now exposes
`TransformInterpolation::{Cubic,Lanczos3,CubicBSpline}`. Use
`append_warp_phase` for output-grid execution. These kernels also apply to the
existing affine/projective warp interface, not only resizing. The original
rational `ops::resample::Interpolation` nearest/linear API is unchanged.

## Validation

```bash
cargo test --release -p blockflow --features zarr --test higher_order_warp
cargo test --release -p blockflow-higher-order-resampling
```

Independent checks cover cubic polynomial reproduction, an explicit Lanczos
support-sum oracle, boundary extension, exact integer interpolation, and avoidance
of zero-weight NaN neighbors. B-spline tests independently reconstruct the
tridiagonal stencil and recover all original integer samples after three-axis
prefiltering, including singleton axes. The CLI test checks all four outputs
across block grids and worker counts, physical origin/spacing, memory refusal
and output protection. Cubic interpolation improves interior error over linear
on the smooth analytic fixture; this does not imply a universal quality ranking.
