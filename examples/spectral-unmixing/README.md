# Calibrated nonnegative spectral unmixing

Measure spectral signatures from a blank and single-component controls, then
unmix a multi-channel OME-Zarr sample using **nonnegative least squares (NNLS)**.
The example exports abundances, residuals and optimizer validity as images,
along with the calibrated matrix and conditioning diagnostics.

```bash
cargo run --release -p blockflow-spectral-unmixing -- \
  prepare --out /tmp/unmix-demo
cargo run --release -p blockflow-spectral-unmixing -- \
  run --config /tmp/unmix-demo/config.json --out /tmp/unmix-demo/unmixed
```

The prepared noiseless fixture has three detector channels, two components,
known spectral cross-talk, per-channel blank offsets and a saturated sample
pixel. The test recovers its spectra and abundance fields independently of the
block grid and worker count.

## Inputs and calibration

Edit the prepared configuration for your own experiment:

| Field | Meaning |
| --- | --- |
| `blank` | One image selection per detector channel |
| `controls` | One pure-component control, containing the same detector-channel selections, per component |
| `sample` | Sample selections in the same detector order |
| `weights` | Positive detector residual precisions; use all ones for ordinary least squares |
| `maximum_condition` | Maximum allowed 1-norm condition of the QR triangular factor |
| `minimum_control_signal` | Minimum sum of blank-subtracted detector signals used for control selection |
| `saturation` | Common raw intensity saturation threshold, or null |
| `runtime` | z,y,x `block`, `workers`, `memory_mb` |

A selection has `input`, `channel`, `time` and `level`, for example:

```json
{"input":"/data/control.ome.zarr","channel":2,"time":0,"level":0}
```

Detector channels within each blank/control/sample acquisition must share
spatial shape, composed scale/translation and axis units. Separate controls and
the sample may have different fields of view, shapes and origins. Use registered
channels within each acquisition when needed. Inputs are
widened to f64 through normal planned phases. Source images remain unchanged.

The blank estimates one **constant offset per detector channel**. Blank pixels
are selected jointly across channels for finiteness/saturation and include signed
values; they are not thresholded by apparent signal. Controls use a joint signal
threshold, so every channel's spectral mean has the same contributing population.
The spectrum of each pure component is its blank-subtracted channel mean,
projected to nonnegative values and normalized to unit detector sum. Any channels
projected to zero are recorded in `calibration.json`.

Consequently, abundance is **total detected signal across the supplied channels**,
not an absolute fluorophore concentration. Controls must be pure, representative,
unsaturated, and acquired with the same channel responses as the sample.
Spatially varying backgrounds and camera offsets should be corrected upstream.
This example does not discover endmembers, correct nonlinear responses or infer
noise precisions automatically.

## Solver and outputs

[`ops::unmixing`](../../src/ops/unmixing.rs) provides the small `NnlsModel`,
`NnlsKernel`, control-summary op and spectrum-calibration helper. The model solves:

```text
minimize sum_channel weight[channel] * (A*x - (sample-blank))²
subject to x >= 0
```

It uses an active set and QR least-squares solves with reorthogonalization,
rather than forming normal equations. A KKT check certifies the returned
solution. Full-rank and conditioning checks happen when the model is built.
The reported condition number is specifically that of **R in QR**, not a
claimed singular-value condition number of the rectangular acquisition matrix.
Matrices support up to 64 detector channels and 16 components, with at least
as many detectors as components.

Each output is a f64 OME-Zarr group with array `0`, preserving the sample frame:

- `component-0`, `component-1`, …: nonnegative abundances.
- `residual`: weighted residual norm, `sqrt(sum(weight * error²))`.
- `kkt-violation` and `iterations`: solver diagnostics.
- `valid`: 1 for a usable converged result, otherwise 0.
- `calibration.json`: matrix, blank, control sample counts and condition number.

Negative blank-subtracted observations are valid NNLS inputs. Missing or saturated
raw observations and nonconverged solutions instead produce NaN abundances with
`valid == 0`; they are not silently assigned zero concentration. A genuine
zero-signal solution can have zero abundance and `valid == 1`.

Control summaries are reduced from small per-block fragments. Unmixing uses the
existing multi-input/multi-output `TupleOp`, processing channel tuples within a
block. Memory depends on the block and explicit channel/component counts,
not the full sample volume. Block admission checks the configured cap. Existing
output directories are refused.

```bash
cargo test --release -p blockflow --features zarr --lib ops::unmixing
cargo test --release -p blockflow-spectral-unmixing
```

Numerical tests compare against an independent enumeration of all active faces
for two-component systems, test KKT conditions and rank/conditioning rejection.
The CLI tests cover calibrated spectra, mixed and zero abundances, saturation,
one-channel controls, metadata, multiple grids and refusal to overwrite.
These are synthetic software checks, not validation on a particular stain panel.
