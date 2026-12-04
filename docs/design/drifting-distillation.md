# Drifting distillation translation plan

Build a Rust workspace crate that first reproduces the upstream image
implementation on ordinary class-organized image datasets. Establish numerical
and benchmark comparisons before adding Blockflow inputs or changing memory
behavior. This ordering is the agreed scope: **faithful translation first,
Blockflow integration afterward**.

## Pinned upstream and provenance

- Repository: <https://github.com/GeorgeCazenavette/drifting-distillation>.
- Baseline commit: **`9615f037562c2ea57cf163381d7103bd01a778a2`**.
- Commit date: 2026-11-13; inspected 2026-11-17.
- File hashes and Git blob IDs: [upstream snapshot manifest](drifting-distillation-upstream.json).
- Core license: [MIT](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/LICENSE).

The eventual crate should contain `UPSTREAM.json`, the upstream license/notice,
and a source-to-source translation map. Each translated module records its
upstream path and baseline commit. Every output manifest, checkpoint and benchmark
record includes both this upstream revision and the Blockflow workspace revision.
Upstream updates must be deliberate changes to this baseline, with new fixtures
and an explanation of behavior changes; tracking a moving branch is insufficient.

The upstream README lists evaluation files with no stated upstream license:
[`src/evaluation/train_dc.py`](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/src/evaluation/train_dc.py), `dc_utils.py`, and `edc_utils.py`. Exclude these
from translation. Preserve separate notices for any other third-party code that
is eventually included. Model weights have their own terms and content identities;
the source license does not establish permission or availability for every weight.

## What is being translated

The image algorithm synthesizes a small image bank per class/distribution. It
optimizes image parameters so their augmented views match real-image features
under a frozen encoder. It is dataset distillation, not compression or fine-tuning
of the encoder's weights. Frozen weights must still permit gradients with respect
to the synthetic input pixels.

Translate the image path in recognizable modules:

| Rust module, proposed | Upstream responsibility |
| --- | --- |
| `drifting` | [`src/distillation/drifting.py`](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/src/distillation/drifting.py): feature normalization, two-axis affinities, attractive/repulsive field, detached target and diagnostics |
| `pyramid` and `upsample` | [`src/pyramid/image_pyramid.py`](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/src/pyramid/image_pyramid.py), `matmul_upsample.py`: learned levels, fixed interpolation matrices, decoding and progressive growth |
| `pixels` | [`src/pyramid/pixel_parameterization.py`](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/src/pyramid/pixel_parameterization.py): the raw-pixel ablation |
| `augmentation` | [`src/augmentation/ops.py`](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/src/augmentation/ops.py) and image cases of its factory |
| `dataset` | ImageFolder-style loading and the preprocessing in [`src/datasets/__init__.py`](https://github.com/GeorgeCazenavette/drifting-distillation/blob/9615f037562c2ea57cf163381d7103bd01a778a2/src/datasets/__init__.py) |
| `extractors` | Image encoder preprocessing, feature selection and layout |
| `optimize_image` | Class-wise optimization, CLI configuration, logging, checkpoint and PNG output |
| `initialization` | Noise initialization first; the RDED-style image initialization next |
| `evaluation` | Clearly licensed coverage and nearest-neighbor helpers, with shared evaluation harnesses for both implementations |

Do not port audio/video, the browser app, download automation or all classifier
training recipes in the first milestone. Within images, expand supported encoders
explicitly rather than accepting flags that silently fall back to another model.

## Crate and backend boundary

Proposed location: `crates/drifting-distillation/`, providing a library and an
independently runnable image-distillation CLI. Keep modules, argument names,
defaults and output organization close to upstream. Start without a dependency on
Blockflow's executor or image storage. Do not add a generic plugin framework or
replace its tensor computations with ordinary image ops during this pass.

Use **LibTorch through Rust bindings as the initial proposed tensor backend**.
It offers the closest operator/autograd correspondence to PyTorch; the binding's
stated purpose is a thin wrapper over that C++ API
([tch documentation](https://github.com/LaurentMazare/tch-rs)). Pin a binding and
LibTorch pair compatible with the baseline's PyTorch 2.10.0 environment; verify
the pair rather than bypassing the version check. CPU numerical tests and CUDA
training are separate supported configurations.

A short backend spike comes before committing to the full port: verify pairwise
distances, both softmax axes, detach semantics, bilinear grid-sampling gradients,
convolution/pooling input gradients, Adam state, CUDA mixed precision/scaling,
and per-operation full-f32 matmul control. If a necessary binding is missing,
add a narrow bridge or report the limitation; do not silently change the math.
The current Candle checkout, for example, rejects bilinear-upsample backward
and some overlapping max-pool backward configurations
([pinned backprop implementation](https://github.com/mahogny/candle/blob/0998c8c655ae84330149ddbff509916254b887a1/candle-core/src/backprop.rs#L371)). Choosing another backend
now would introduce additional algorithm-porting work before establishing parity.

Start with a directly translated ResNet-18 feature path and exact checkpoint
mapping. Add DINOv3, the upstream default, after that vertical slice. A frozen
exported model may be a compatibility route for further image encoders, but it
must preserve input gradients and pass feature/VJP comparisons; an inference-only
or inference-optimized artifact is not sufficient. Record native versus exported
execution in benchmarks. Python can prepare reference fixtures and model exports;
the Rust distillation loop must not call a Python optimizer.

## Behaviors that must remain faithful

1. **Loss layout and gradients.** Preserve sample/location/channel ordering,
   per-feature loss summation, normalization over both target and synthetic axes,
   affinity floors, temperatures, field RMS normalization and stop-gradient
   placement. The normalization scale includes synthetic self-distances before
   they are masked; that ordering is observable.
2. **Pyramid interpolation.** Preserve PyTorch's bicubic sampling coefficients,
   boundaries and antialias settings. The current Blockflow cubic interpolator
   is not a drop-in replacement. Upstream constructs a fixed matrix by
   interpolating basis vectors and uses matrix products for forward and backward;
   retain that performance-relevant design and its full-f32 precision behavior.
3. **Progressive growth.** Preserve level order, initialization scaling, rescaling
   of old levels and the fresh Adam optimizer created when a level is added.
4. **Augmentation.** Preserve the actual affine-grid/grid-sampling crop, zero
   padding, flip/noise probabilities and repeated-view ordering. Do not substitute
   torchvision's random-crop recipe for the synthetic crop: real-image RDED
   selection and synthetic augmentation have different implementations.
5. **Inputs and features.** Preserve sorted class/file order, RGB conversion,
   resize and center-crop stages, extractor-owned normalization, register-token
   exclusion and feature standardization where configured.
6. **Run defaults.** Use actual source/script settings, including 10,000 steps
   for default noise-initialized runs, rather than the differing iteration count
   mentioned in the paper. Match autocast, loss scaling and compilation settings.
7. **Resume behavior.** Preserve and document optimizer and level state. Upstream
   image checkpoints do not save the random-generator state, so interruption is
   not evidence of an identical uninterrupted trajectory. A stronger RNG-complete
   checkpoint format should be an explicit versioned extension, not an unreported
   translation change.

## Delivery stages and acceptance gates

### 1. Freeze a runnable reference

Create a reference environment from the pinned repository and requirements.
Record compiler/runtime, CUDA, hardware and model-weight hashes. Export small
fixed tensors, real preprocessed images, augmentation parameters and model
features so tests do not depend on reproducing random streams in another language.
Record any reference-harness adaptations separately from the unmodified upstream.

### 2. Translate and compare the numerical core

Implement loss, pyramid/matrix upsampling, pixel parameters, augmentations and
Adam/growth behavior. Compare forward values, diagnostics, input gradients and
one optimizer update against the Python fixtures. Include multi-location and
multi-feature cases, self masking, degenerate distances, pyramid growth and
nontrivial crop boundaries. Set dtype-specific numerical tolerances before
accepting results. A deterministic tiny differentiable encoder is a numerical
fixture, not a substitute for the real-encoder benchmark.

### 3. Complete the first real image workflow

Run ordinary `class_name/*.jpg|png` image folders through the translated
ResNet-18 image path, including upstream-compatible feature modes. Produce the
same class-wise image-bank layout, metadata, checkpoints and diagnostics. Validate
noise/pyramid runs first, then pixel and real-image initialization. Extend to
DINOv3 and subsequent image backbones with explicit supported-mode and input-gradient
tests. An ImageNette subset gives a manageable comparison before full class sets.

### 4. Establish the benchmark before optimization

Use the protocol below as a gate, then investigate measured bottlenecks. Keep a
reference-compatible mode while adding any optimization. Do not call a sampled
positive bank, altered augmentation, smaller backbone or early stopping the same
benchmark task.

### 5. Add Blockflow input adapters

Only after the standalone implementation is validated, add an optional adapter or
separate example that reads selected OME-Zarr images/regions through Blockflow.
Both ImageFolder data and microscopy crops must reach the same distillation core.
Keep the upstream ImageFolder path permanently usable for regression benchmarks.

The adapter will need explicit channel/time/level selection, class or collection
assignment, bounded crop reads, normalization and grayscale/multichannel-to-encoder
mapping. Start with 2D patches or declared z-plane selection; volumetric distillation
is a separate algorithmic extension. Do not pretend the global image-bank
optimization is an independent per-spatial-block filter.

## Benchmark protocol

Publish a report and raw records reachable from the crate README, linked from
Blockflow's benchmark documentation once results exist.

- **Same task:** exact input-file/split hashes, class order, model/weight identity,
  feature mode, real-example count, synthetic images per class, view count,
  resolutions, initialization, temperatures, optimizer and step count.
- **Same numerical regime:** distinguish full-f32 and mixed-precision runs,
  TensorFloat-32 policy and loss scaling. Use replayed initial tensors and
  augmentation parameters for trajectory comparisons, plus independent seeds
  for quality/stability comparisons.
- **Two upstream baselines:** report eager and upstream `torch.compile` execution
  separately. The shipped compiled path is the primary throughput comparison;
  do not claim a win by comparing only against eager Python. If the Rust model
  export/compiler differs, label it explicitly.
- **Separate timed regions:** input loading/preprocessing, real-feature extraction,
  model loading/compilation, warm optimization steps, checkpoint/export, and total
  wall time. Synchronize CUDA at measurement boundaries, warm up, repeat runs and
  report variation. Rust uses release builds only.
- **Memory:** record CPU RSS and GPU peak allocation/reservation alongside real
  feature-bank size and the pairwise-distance/affinity workspace. The upstream
  stores all positive features on-device; streaming raw files does not bound
  this memory. Distances scale with locations × generated views × real examples.
- **Correctness and utility:** compare core values/gradients and short trajectories;
  then compare held-out coverage/nearest-neighbor quality and one shared downstream
  classifier evaluation. A visually plausible image or normalized loss near one
  is not sufficient evidence of successful distillation.
- **Fair evaluation:** use the same evaluation code and held-out data for both
  synthetic banks. Clearly licensed upstream Python evaluation can remain the
  common oracle; translating every evaluation trainer is not a prerequisite.
  Do not import the unlicensed helper files to obtain a score.

For CPU tests, the upstream numerical functions can run in a small adapted harness;
the production image CLI is CUDA-oriented. Report that adaptation rather than
presenting it as an unmodified CPU training command. Do not promise a speed ratio
before measurements. Investigate and report a regression before proceeding to
Blockflow integration.

## Deferred scalability changes

The first translation intentionally preserves upstream's all-positive feature
bank and global pairwise operations. Very large microscopy inputs will eventually
need a separate design for stored feature banks and exact blocked reductions,
or explicitly approximate sampling. Both row and column normalization matter,
so averaging losses over independent positive minibatches is not generally the
same objective. Treat such changes as later measured extensions, keeping the
faithful implementation as the reference.

## Completion definition for the first port

A standalone Rust crate can distill a real class-organized image dataset with a
verified encoder, match the pinned implementation's numerical fixtures and
short-run behavior, save/load its documented state, and produce a reproducible
performance/quality report against upstream. Source provenance and license
notices ship with it. Blockflow adapters begin after this gate passes.


## Implementation status (2026-11-17)

The standalone [crate](../../crates/drifting-distillation/README.md) now implements
the image loss, pyramid/pixel parameters, augmentations, ImageFolder preprocessing,
frozen native ResNet-18 and verified TorchScript adapters, noise/RDED initialization,
CLI training, atomic image/Adam/AMP checkpoints and feature-space evaluation.
`UPSTREAM.json` ships source hashes and the translation map. Release numerical
fixtures and short complete-loop/CLI trajectories execute the pinned Python source.
The crate now shares the main workspace and a single PyTorch 2.10 / tch 0.23
runtime with the pinned Burn backend through a narrow compatibility patch.

The [benchmark report](../../crates/drifting-distillation/benchmark/README.md)
records exploratory real ImageNette runs against both eager and compiled upstream
components. Full production-length convergence, downstream learned-classifier
quality, multiple-seed stability and gated DINOv3 checkpoint validation remain
follow-up work. These short diagnostics do not establish those properties.
[Blockflow adapters](../../examples/drifting-distillation-ome-zarr/README.md) now
read explicit native-resolution 2D OME-Zarr patches in-process or export lossless
float patches for remote/offline training. Global feature-bank scalability
changes remain deferred.
