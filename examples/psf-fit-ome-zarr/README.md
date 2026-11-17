# Estimate a PSF from calibration beads

Fit isolated beads in a **3D OME-Zarr image** and export two finite PSFs that
can be passed directly to the [deconvolution example](../deconvolution-ome-zarr/README.md):

- **Measured PSF:** average raw bead patches after subpixel alignment, fitted
  background subtraction and flux normalization. Retains asymmetry and departures
  from a Gaussian, within the selected output window.
- **Gaussian PSF:** average fitted, pixel-integrated Gaussian models. Smoother,
  but assumes an axis-aligned Gaussian shape with independent z/y/x widths.

Use small, isolated, unsaturated fluorescent beads acquired with the same
objective, imaging channel and voxel spacing as the intended images. The beads
should be substantially smaller than the resolution being measured. This estimates
the **observed bead response**; it does not remove finite bead diameter, perform
blind deconvolution or calibrate the camera. A single output represents one
spatially invariant PSF; fit different calibration regions separately when needed.

## Try the complete example

Run from the repository root. Builds and runs must use release mode.

```bash
cargo run --release -p blockflow-psf-fit-ome-zarr -- \
  prepare --out /tmp/psf-demo

cargo run --release -p blockflow-psf-fit-ome-zarr -- \
  run --input /tmp/psf-demo/beads --out /tmp/psf-demo/fitted \
  --saturation 4095 --workers 2 --memory-mb 512
```

`prepare` writes a seeded Poisson fixture with four isolated beads, a crowded
pair, an edge bead, one saturated bead and known parameters in `truth.json`.
Preparation is separate from the planned processing path. `run` selects a
channel/time/level, attaches its source to `ZarrEnvironment`, and executes a
normal two-phase Blockflow plan. It never reads the complete calibration image
into an array or collects a global list of beads.

Use your own calibration stack by replacing `--input`. Destination directories
must be new; existing calibration outputs are never overwritten.

```bash
cargo run --release -p blockflow-psf-fit-ome-zarr -- \
  run --input /data/calibration.ome.zarr --out /data/fitted-psf \
  --channel 0 --time 0 --level 0 \
  --sigma 2.0,1.2,1.2 --maximum-sigma 4,3,3 \
  --fit-radius 9,7,7 --psf-radius 6,4,4 \
  --isolation-radius 19,15,15 --minimum-response 5 \
  --minimum-flux 100 --maximum-deviance 5 --minimum-beads 3 \
  --saturation 65535 --block 16,32,32 --workers 2 --memory-mb 512
```

All vector arguments use **z,y,x**. Widths, radii and fitted coordinates use pixels
of the selected pyramid level. Initial widths determine the detection filter;
all three widths are then fitted independently. Enlarge windows and upper width
bounds together for broad axial PSFs. Prefer an isolation radius at least twice
the fitting radius to avoid overlapping fitting windows. The default 9×9×9 output is a finite crop:
inspect tail support and enlarge it if appreciable response reaches its faces.
`summary.json` also reports the Gaussian mass inside the crop at the mean fitted
widths, before unit-sum normalization; a value well below one signals truncation.

`--minimum-response` is an explicit LoG response threshold in the input's
intensity scale, not an automatically calibrated significance level. Start above
background responses, then inspect the candidate and rejection counts. A low
threshold can cause noise peaks to reject genuine beads as crowded. The
saturation threshold also uses raw input units and should reflect acquisition
saturation, which can be below the container dtype's maximum.

## Outputs

| Path under `--out` | Contents |
| --- | --- |
| `psf/level0` | Nonnegative, unit-sum measured f32 PSF Zarr array |
| `gaussian-psf/level0` | Nonnegative, unit-sum fitted-model f32 PSF Zarr array |
| `psf/zarr.json`, `gaussian-psf/zarr.json` | OME metadata preserving selected-level spacing and axis units; the center voxel has physical displacement zero |
| `beads.csv` | Every detected candidate, including rejected candidates and available fit diagnostics |
| `summary.json` | Parameters, source selection, spatial frame, rejection counts, mean widths and execution information |
| `work/` | Persistent diagnostic/calibration fragments from planned execution |

The CSV includes integer detection anchors, fitted subpixel positions, independent
axis widths, flux, background, reduced Poisson deviance and approximate position
standard errors. `z/y/x`, `sigma_*` and `se_*` are in pixels. `physical_*` and
`fwhm_*` use each spatial axis's metadata unit. FWHM is `2√(2 ln 2) × sigma`.
Dataset and global scale/translation transforms are composed in order; source
translation is used for bead positions, while PSFs are centered displacements.
Other transform types are rejected rather than silently losing calibration.
Units remain unspecified when the input does not declare them; the example
never assumes a conversion to micrometers.

`rejection` codes are: 0 accepted, 1 edge, 2 crowded, 3 saturated, 4 invalid data,
5 fit failure, 6 quality. `fit_status` is 0 when no fit was attempted, otherwise
1 converged, 2 iteration limit, 3 no signal, 4 invalid data, 5 singular system.
Unset fit fields are zero; consult those flags before interpreting them.
Uncertainty fields additionally require `has_uncertainty == 1`.

If fewer than `--minimum-beads` are accepted, the command fails **after saving
diagnostics** and does not publish a PSF. Use the diagnostics to distinguish
selection problems from genuine fitting failures.

Feed either PSF into deconvolution, with matching target voxel spacing:

```bash
cargo run --release -p blockflow-deconvolution-ome-zarr -- \
  run --input /data/sample.ome.zarr \
  --psf /tmp/psf-demo/fitted/psf/level0 \
  --out /data/deconvolved --iterations 20 --block 32,128,128
```

Use `gaussian-psf/level0` instead to compare the fitted model. Calibration and
sample channels must also correspond. PSFs are not automatically resampled to
the sample grid by this command.

## Reusable operations

The library implementation is [`ops::psf_fit`](../../src/ops/psf_fit/mod.rs):

1. Existing `BlobResponseOp` produces a LoG response image.
2. `BeadFitOp` identifies strict 26-neighbor response maxima, rejects candidates
   with another above-threshold maximum in a stated isolation box, and fits the
   **raw** source window. Every anchor belongs to one block, including seams.
   Plateau maxima are deliberately ignored. Both members of a crowded pair are
   rejected; brightest-first suppression is not used for calibration.
3. `fit_gaussian` is a resident, bounded-window numerical kernel, reusable for
   supplied candidate positions independently of the detector.
4. `PsfAccumulator` merges small empirical/model accumulators. Export streams one
   fragment at a time. Each accepted bead has equal weight after flux scaling.

The fitter minimizes Poisson I-divergence for a constant background plus a
pixel-integrated Gaussian. It uses analytic derivatives and damped Fisher scoring,
positive log-parameters for background/flux/widths, and explicit center/width
bounds. Unit-pixel integration uses eight-point Gauss–Legendre quadrature;
widths below 0.4 pixels are unsupported. This is independent MIT implementation,
not copied from Deconwolf or dependent on its libraries.

Fitting windows containing nonfinite/negative pixels or saturation are rejected.
Constrained or unconverged fits, low flux, and excessive reduced deviance are also
rejected. Signal photon counts and position errors have a quantitative Poisson
interpretation **only when the intensity units and noise model support it**.
A fitted constant background is not a camera gain/read-noise calibration.
Position standard errors come from the fitted Fisher matrix; they do not include
finite bead size, detector calibration errors or model mismatch.

Measured patches use trilinear subpixel alignment, which introduces some extra
smoothing. Negative background-subtracted values are retained during averaging;
only the final pooled PSF is projected to nonnegative values and normalized.
Model PSFs avoid that interpolation broadening but omit non-Gaussian structure.
Inspect both outputs rather than assuming one is universally more accurate.

## Memory and validation

The fitting halo is the maximum of the fitting radius and isolation radius plus
one pixel for maxima detection. Fitting must leave `PSF radius + maximum shift +
1` pixels of support for aligned sampling. The image payloads, candidate mask,
per-block rows, one fitting window and small PSF accumulators are bounded by the
chosen block, halo and PSF sizes. `scratch_bytes` declares widened buffers and
conservative row/fit/export allowances. The example admits its final streamed
export against the shared budget too. Planner and fragment-key metadata still
scale with the number of blocks; there is no global candidate array.

```bash
cargo test --release -p blockflow --features zarr --lib ops::psf_fit
cargo test --release -p blockflow-psf-fit-ome-zarr
cargo clippy --release -p blockflow --features zarr --lib -- -D warnings
cargo clippy --release -p blockflow-psf-fit-ome-zarr --all-targets -- -D warnings
```

Tests check Gaussian recovery, an independent Simpson-quadrature oracle,
derivatives, invalid data, optimizer constraints/limits and accumulator
compatibility. The CLI test checks noisy bead recovery, rejection diagnostics,
two block grids and worker counts, physical metadata including a nonzero selected
level and global transforms, PSF normalization and use by the deconvolution
solver, refusal to overwrite, and failure without publishing an empty PSF.
These are synthetic software checks; no real-bead accuracy result is claimed.

On the included seeded fixture, eight candidates produce four accepted beads,
two crowded rejections, one edge rejection and one saturation rejection. Mean
fitted z/y/x widths are **1.7925, 1.1463, 1.4030 pixels**, against the known
**1.8, 1.15, 1.4**. The default output crop contains about 98.65% of the Gaussian
mass at those mean widths. A separate CLI run passes the fitted PSF directly
into the disk-backed deconvolution example successfully.
