# Camera calibration from repeated dark and flat frames

Estimate per-pixel **offset (ADU), conversion gain (electrons/ADU), and read
noise (electrons)** from repeated dark frames and at least three illuminated
levels. Apply those maps to a sample without clipping negative corrected values.
All image processing runs through planned Blockflow operations on prepared
OME-Zarr inputs; a fixed-size repeat batch bounds memory independently of the
number of repeats.

```bash
cargo run --release -p blockflow-camera-calibration -- \
  prepare --out /tmp/camera-demo
cargo run --release -p blockflow-camera-calibration -- \
  run --config /tmp/camera-demo/config.json --out /tmp/camera-demo/calibrated
```

`prepare` writes a small **moment-controlled synthetic fixture**, not measured
camera data. Eight balanced repeats have exactly specified sample means and
variances, with spatially varying offset/gain/read noise and a saturated pixel.
The sample includes a negative dark-corrected value. `truth.json` gives the
formulas, and the release CLI test verifies recovery across repeat batch sizes,
block grids and worker counts.

## Real acquisitions and configuration

Use the prepared `config.json` as a template. Each selection is:

```json
{"input":"/data/camera.ome.zarr","channel":0,"time":12,"level":0}
```

An input can therefore be a selected time/channel from one OME-Zarr stack, or a
separate OME image per acquisition. Spatial axes must be z,y,x, with **singleton
z for a sensor plane**. Every selection must have the same spatial shape,
composed scale/translation and axis units. Numeric input images are widened to
f64 through planned conversion phases.

| Configuration field | Meaning |
| --- | --- |
| `dark` | Array of repeated dark-frame selections |
| `flats` | Array of illumination levels, each an array of repeat selections |
| `sample` | Sample image to correct |
| `batch_frames` | 1–16 frames resident per planned statistics batch; default fixture uses 3 |
| `minimum_repeats` | Minimum usable observations per pixel per level, at least 2 |
| `saturation` | Raw ADU threshold; pixels at/above it are excluded from moments |
| `minimum_signal` | Minimum flat mean minus dark mean, in ADU |
| `minimum_r2` | Minimum variance-versus-mean fit R² |
| `runtime` | `block`, `workers`, `memory_mb`; vectors use z,y,x |

Acquire repeats with stable illumination, and vary **illumination intensity**
between levels while holding exposure, temperature and camera settings fixed.
Otherwise changes in dark current or gain can be confounded with photon noise.
Enough repeats are needed for useful sample variances; the minimum is an input
validity guard, not a recommendation for acquisition precision. Avoid clipping,
bleaching, source flicker and scene motion in calibration frames.

The simplified photon-transfer model is:

```text
variance_ADU² = intercept_ADU² + signal_mean_ADU / gain_electrons_per_ADU
read_noise_electrons = sqrt(dark_variance_ADU²) * gain_electrons_per_ADU
corrected_electrons = (sample_ADU - dark_mean_ADU) * gain_electrons_per_ADU
```

The regression has a free intercept, reported separately from measured dark
variance. It uses per-pixel repeat variance, not variance across spatial pixels,
so fixed illumination patterns are not mistaken for temporal shot noise.
This is a basic linear photon-transfer calibration, not a complete camera
characterization standard, automatic dark-current model or flat-field correction.
The noise map is temporal dark noise converted to electrons. Interpret it as
read noise alone only when dark-current shot noise and other temporal fluctuations
are negligible; ordinary dark exposures can include those additional terms.

## Outputs and reusable operations

Outputs are f64 OME-Zarr groups, each with an array at `0` and the source spatial
metadata:

- `gain-e-per-adu`, `offset`, `read-noise-e`.
- `variance-intercept`, `r-squared`, `usable-levels`, `valid`.
- `corrected-electrons` and `corrected-valid` for the sample.
- `dark/{mean,variance,count}` and `flats/level-N/{mean,variance,count}`.
- `summary.json` records the configuration, units and assumptions.

Invalid gain/read-noise estimates remain NaN and have `valid == 0`; they are not
replaced by an arbitrary default gain. The sample validity also excludes missing
or saturated observations. Negative corrected electrons are retained: clipping
them would bias background/noise measurements. A Poisson-only downstream fitter
must not interpret read-noise-contaminated negative values as photon counts.

[`ops::camera`](../../src/ops/camera.rs) contains:

- `Moments`: stable scalar Welford moments and a merge operation.
- `RepeatMomentsKernel`: batched per-pixel mean, unbiased variance and count,
  updating previous disk-backed maps through the existing `TupleOp` shell.
- `CameraCalibrationKernel` and the scalar `photon_transfer` fitter.
- `ApplyCameraKernel`: signed correction plus a validity output.

Only the current batch and three previous moment maps are attached to a statistics
run. Superseded batch work is removed after its successor completes. All batches
use the same block grid; their working image payload does not grow with repeat
count. Flat-level maps are retained for the final calibration; the number of
levels is explicitly limited to 3–16. Runtime admission controls concurrency,
and a conservative block guard refuses configurations that cannot fit the cap.
Output directories must be new; inputs are not modified.

```bash
cargo test --release -p blockflow --features zarr --lib ops::camera
cargo test --release -p blockflow-camera-calibration
```

Validation includes an independent high-offset moment calculation, exact gain/unit
recovery, saturation/count handling, preservation of negative corrected samples,
physical metadata, multiple grids/batch sizes and rejection of an insufficient
memory cap. Real-camera accuracy has not been validated by the synthetic fixture.
