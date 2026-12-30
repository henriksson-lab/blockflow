<!-- SPDX-License-Identifier: MIT -->

# Future support from the image analysis course

The [image-analysis course](../../../course/imageanalysis/overview.qmd) suggests
that the most useful additions to Blockflow would be **calibrated PSFs and spot
fits, constrained spectral unmixing, spatial statistics, and stronger restoration
and evaluation tools**. Much of the course's segmentation and measurement
material already has implementations here. This is a candidate list for future
work, checked against current source on 2026-11-13; it does not commit to adding
all course topics.

Course links assume the local layout `github/course/imageanalysis` beside
`github/software/blockflow`, corresponding to the requested checkout at
`/home/mahogny/github/course/imageanalysis`. Blockflow links stay inside this
repository. The older [ops survey](ops-survey/README.md) describes useful design
constraints, but some of its original absence claims have been overtaken by code.

## Capabilities already present

These should be reused rather than added as new implementations:

| Course material | Current Blockflow support |
| --- | --- |
| Filtering, scale space, Canny, Hessian and structure tensor | [`smooth`](../src/ops/smooth.rs), [`edges`](../src/ops/edges.rs), [`interest`](../src/ops/interest.rs), [`structure_tensor`](../src/ops/structure_tensor.rs), [`features`](../src/ops/features.rs) |
| Histogram equalisation, CLAHE, histogram matching | [`exposure`](../src/ops/exposure.rs), including planned global equalisation and CLAHE |
| Thresholding, morphology, reconstruction, distance, watershed, skeletons | Existing ops under [`ops`](../src/ops/mod.rs), including exact distance sweeps and several watershed routes |
| Region properties, GLCM texture, Hu and Zernike moments | [`Measurements`](../src/ops/measure.rs): directed and multi-offset GLCMs, 25 derived texture features, shape and moment families |
| Pearson, Manders, Costes and rank-weighted colocalisation | [`measure`](../src/ops/measure.rs) and the runnable [colocalisation example](../examples/colocalization/README.md) |
| Nonlinear diffusion and total-variation denoising | [`diffuse`](../src/ops/diffuse.rs), including `TvParams` and `tv_denoise_into` |
| Graph cuts, random walker and level sets | [`graph_cut`](../src/graph_cut.rs), [`random_walker`](../src/ops/random_walker.rs), [`level_set`](../src/ops/level_set.rs) |
| Stitching, spatial registration and tracking | [Tile stitching](../examples/tile-stitching/README.md), affine/B-spline fitting in [`align`](../src/ops/align.rs), frame linking and lineage machinery in [`track`](../src/track/mod.rs) |
| Segmentation and tracking evaluation | [`segmentation_metrics`](../src/segmentation_metrics.rs): VOI, adapted Rand, edit counts, boundary F1, skeleton scores; [`track::matching`](../src/track/matching.rs) and [`track::evaluation`](../src/track/evaluation.rs) |
| Known finite-PSF Richardson–Lucy and SHB deconvolution | [`deconvolution`](../src/ops/deconvolution/mod.rs) and its [OME-Zarr example](../examples/deconvolution-ome-zarr/README.md) |
| Camera offset/gain/read-noise estimation | [Camera calibration example](../examples/camera-calibration/README.md), stable repeat moments and photon-transfer kernels |
| Control-derived spectral NNLS | [Unmixing example](../examples/spectral-unmixing/README.md), QR active-set solves and residual/conditioning diagnostics |
| Cubic/Lanczos and interpolating B-spline images | [Higher-order resampling](../examples/higher-order-resampling/README.md), explicit footprints and complete-line coefficient preparation |

This table establishes existence, not that every route above already has bounded
memory at arbitrarily large volume sizes. The gaps below distinguish missing
algorithms from missing scalable or calibrated workflows.

## Candidates to prioritise

### Camera calibration, measured PSFs and quantitative spot fitting

The course connects [camera noise](../../../course/imageanalysis/cameranoise/lec.qmd),
[PSFs measured from beads](../../../course/imageanalysis/resolution/lec.qmd),
[noise-based detection thresholds](../../../course/imageanalysis/spot-threshold/lec.qmd)
and [sub-pixel fitting with uncertainty](../../../course/imageanalysis/spot-fit/lec.qmd).
Peak positions and object centroids remain distinct from statistical spot
fits; fitting also requires an explicit intensity/noise model.
The [bead calibration example](../examples/psf-fit-ome-zarr/README.md) now adds
isolated pixel-integrated Gaussian Poisson fits, approximate position errors,
and empirical/model PSF accumulation. The [camera example](../examples/camera-calibration/README.md)
now estimates offset, gain and read noise from dark/flat repeats with bounded
batches and applies signed electron correction.

A remaining extension is propagating calibrated read-noise maps into the spot
likelihood. Current spot fitting assumes Poisson count-like data; camera-corrected
negative noisy pixels cannot simply be passed to that model. Richer spot models,
finite-bead correction and spatially varying PSFs remain separate extensions.

Crops and nonlinear fits are bounded by a stated fitting window. Emit each spot
once using its anchor's owning block, including spots across seams. Reduce bead
crops to a small PSF accumulator rather than retaining every crop. Crowded
multi-emitter fitting and spatially varying PSFs can follow after the isolated
case has an independent numerical oracle.

### Calibrated and constrained spectral unmixing

The course covers [least-squares unmixing](../../../course/imageanalysis/lsunmix/lec.qmd),
[NNLS and endmembers](../../../course/imageanalysis/endmembers/lec.qmd),
[compensation controls](../../../course/imageanalysis/crosstalk/lec.qmd) and
[stain separation](../../../course/imageanalysis/stain-unmixing/lec.qmd).
[`mixing::LinearMap`](../src/ops/mixing.rs) applies supplied linear maps. The
[calibrated unmixing example](../examples/spectral-unmixing/README.md) now adds
pure-control spectrum estimation, matrix conditioning checks and QR-based NNLS,
with static detector weights and residual/KKT/validity maps. Detector channels
must be registered within each acquisition; different controls can use different
fields of view.

Signal-dependent Poisson fitting, endmember discovery and stain-vector discovery
remain possible extensions, driven by representative data rather than added as
new high-level workflows speculatively.

### Spatial statistics and colocalisation significance

[Nearest-neighbour functions](../../../course/imageanalysis/nn-functions/lec.qmd),
[Ripley's K/L and pair correlation](../../../course/imageanalysis/ripley-k/lec.qmd),
[marked patterns](../../../course/imageanalysis/marked-patterns/lec.qmd) and
[simulation envelopes](../../../course/imageanalysis/envelopes/lec.qmd) would add
interpretation to existing object tables: clustering, exclusion and associations
between cell types. Existing nearest-point distances and neighbourhood access
are building blocks; they do not implement these statistics with observation-window
edge corrections and null models.

Use the [physical feature index](physical-feature-index.md) for bounded-radius
pair enumeration, count each pair once, and reduce into radius bins. Explicit
window geometry and edge correction are essential, especially for tissue masks.
Seed simulations reproducibly and stream their summaries; avoid a dense all-pairs
distance matrix or retaining all simulated point sets.

For [colocalisation null tests](../../../course/imageanalysis/coloc-null/lec.qmd),
add spatially meaningful shifts or block randomisations, confidence intervals and
recorded null-model parameters. Existing Costes thresholding is not a randomisation
significance test. Its `CostesColocalizationOp` also requests whole-volume sources;
the planned pair-and-merge route retains exact intensity pairs. Making threshold
estimation bounded would need an external-memory method or an explicitly
approximate histogram method, not just replacing the fetch geometry.

### Restoration beyond the current solvers

The course's [bilateral and non-local means](../../../course/imageanalysis/bilateral-nlm/lec.qmd),
[wavelet shrinkage](../../../course/imageanalysis/shrinkage/lec.qmd) and
[linear deconvolution](../../../course/imageanalysis/deconv/lec.qmd) are useful
alternatives for different noise models. Diffusion, TV denoising and RL/SHB already
exist; general bilateral/NLM filters, a wavelet transform and general Wiener or
Tikhonov image deconvolution were not found in current source. The specialised
Tikhonov inverse in [`dic`](../src/ops/dic.rs) is already present.

A bounded-support bilateral filter is a straightforward first addition. NLM must
state both patch and search radii and price their work. Finite-filter wavelet
passes can use bounded halos at each scale, with a defined decimation origin and
synthesis boundary convention. An inverse frequency-domain filter generally has
long spatial support: a finite PSF alone does not justify treating Wiener output
as independent fixed-halo tiles. Global solves or a declared approximation need
separate designs. TV-regularised deconvolution could reuse the new solver's
bounded state approach; blind deconvolution is a later, distinct estimation task.

### Higher-order image interpolation

The [spline interpolation lesson](../../../course/imageanalysis/spline-images/lec.qmd)
shows why repeated linear resampling loses detail. The
[higher-order example](../examples/higher-order-resampling/README.md) now supplies
Keys cubic, Lanczos-3 and interpolating cubic B-splines through the explicit
footprint warp planner. B-spline coefficients are prepared with declared
whole-axis line solves over bounded strips. Registration's metric interpolator
still uses linear sampling; B-spline deformation fitting remains a separate
concept from image interpolation.

Keep nearest sampling for labels, allow explicit intensity overshoot, and compose
transforms before resampling when possible. Minification needs a separate
anti-aliasing filter; a wider interpolation kernel does not supply that policy.

### Evaluation of restoration, classifiers and scored detections

The course's [pixel evaluation](../../../course/imageanalysis/seg-eval/lec.qmd),
[object evaluation](../../../course/imageanalysis/object-eval/lec.qmd) and
[image quality metrics](../../../course/imageanalysis/jpeg/lec.qmd) suggest useful
additions above the existing segmentation scores and IoU matching: reusable
MSE/PSNR/SSIM, binary confusion/Dice/ROC/precision–recall summaries, and scored
object detection average precision under an explicit matching convention.

Implement associative accumulators for scalar metrics and bounded histograms for
score curves, declaring quantisation where approximate. SSIM needs a stated local
window, data range and boundary rule. Reuse sparse overlap tables and
[`match_overlaps`](../src/track/matching.rs) rather than dense object-pair matrices,
and distinguish per-threshold object F1 from confidence-ranked average precision.
These additions would make both restoration and detection benchmarks easier to
compare without embedding private metric code in every example.

## More specialised future support

- **FRET and FLIM:** [sensitised emission](../../../course/imageanalysis/sensitised-emission/lec.qmd),
  [lifetime fitting](../../../course/imageanalysis/lifetime/lec.qmd) and
  [phasors](../../../course/imageanalysis/phasor/lec.qmd). Channel arithmetic is
  available, but calibrated correction coefficients, IRF-aware lifetime fitting,
  phasor calibration and uncertainty are missing workflows. These need an explicit
  contract for decay-bin coordinates and timing; decay bins are not ordinary
  movie frames. A phasor reduction over bins is an attractive first bounded pass.
- **Dense motion and track statistics:** the [optical-flow constraint](../../../course/imageanalysis/flow-constraint/lec.qmd)
  suggests local motion fields beyond object linking and spatial registration.
  Motion-model filtering, localisation-error-aware mean squared displacement and
  migration summaries would complement existing tracks. Optical flow needs
  three component images, coherent coarse-to-fine geometry and iterative halos.
- **Feature matching and geometric detection:** [keypoints](../../../course/imageanalysis/keypoints/lec.qmd)
  and [Hough voting](../../../course/imageanalysis/hough-lines/lec.qmd) are useful
  when intensity registration or blob peaks are insufficient. Existing corner/blob
  responses and specialised ellipse RANSAC are reusable; general descriptors,
  descriptor matching and robust transform fitting remain separate additions.
- **Tomography and compressed sensing:** course material provides a future
  direction, but projectors/backprojectors and their adjoints are new operators
  with acquisition geometry and global dependencies. A scientific use case
  should drive them. Rendering, ray tracing, general camera reconstruction and
  codec implementations have lower priority than the microscopy gaps above.

## Development status

The bead fitting, camera calibration, calibrated NNLS and higher-order resampling
priorities now have runnable planned examples with synthetic numerical and CLI
validation. Further additions should be driven by concrete datasets and examples.
Image-quality helpers, spatial statistics, advanced denoisers and FRET/FLIM remain
candidates rather than commitments; much of their workflow can reuse existing
operations.
