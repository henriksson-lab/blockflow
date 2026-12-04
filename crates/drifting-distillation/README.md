# Drifting distillation in Rust

A standalone Rust/LibTorch port of the image path in
[Dataset Distillation via Drifting](https://github.com/GeorgeCazenavette/drifting-distillation/tree/9615f037562c2ea57cf163381d7103bd01a778a2),
pinned to **`9615f037562c2ea57cf163381d7103bd01a778a2`**. The first goal is a
recognizable translation with numerical reference tests and fair benchmarks.
[Blockflow adapters](../../examples/drifting-distillation-ome-zarr/README.md)
read explicit OME-Zarr patches directly or import a lossless float export.
Global optimization retains the upstream memory behavior.

[UPSTREAM.json](UPSTREAM.json) records the commit, source hashes, Git blob IDs
and Rust-to-Python source mapping. [LICENSE-UPSTREAM](LICENSE-UPSTREAM)
retains the upstream MIT notice. Upstream identifies additional third-party
licenses; importing an optional encoder does not remove its own licensing or
weight-access conditions.

## What is implemented

- The drifting feature-space loss, its multi-temperature combination and
  diagnostic values, retaining input autograd.
- Progressive bicubic image pyramids, tileable boundaries, RGB decorrelation,
  raw-pixel ablation, initialization by image fitting and image-parameter Adam.
- RDED factor-1 real-image initialization: seeded image subsampling, square
  random resized crops, teacher cross-entropy selection, then image fitting.
- Class-directory image loading and upstream-style resize/crop behavior;
  standard differentiable image augmentation.
- Native frozen ResNet-18 features and classifier, plus an ordered TorchScript
  encoder adapter that preserves gradients with respect to images. Exported
  artifacts carry checked hashes, normalization and feature-order metadata.
- Feature-space coverage and k-nearest-neighbor evaluation. These preserve
  upstream's dense distance matrices and are not out-of-core algorithms.
- Validated, atomic image/Adam checkpoint generations.

The crate is part of Blockflow's workspace. Both it and Burn's optional LibTorch
backend use **tch/torch-sys 0.23.0 and PyTorch/LibTorch 2.10.0**. The narrow
[Burn compatibility patch](../../vendor/burn-tch/UPSTREAM.md) updates the pinned
backend's dependency without changing its tensor implementation. LibTorch is
still optional for ordinary Blockflow builds. Native C++ is limited to the
LibTorch/autograd bridge and precision/state helpers; training logic is Rust.
Python exports artifacts and regenerates reference fixtures; it is not called
from the Rust training loop.

Audio/video branches, downstream model-training evaluation suites and
volumetric distillation are outside this implementation. Frozen TorchScript
encoders can represent additional upstream backbones, but only ResNet-18 has a
native Rust implementation. DINOv3 export follows upstream and requires the
relevant checkpoint permissions; it is not silently replaced by another model.

## Install the reference environment

Run these commands from the repository root on Linux. The checked local
reference environment uses Python 3.12, PyTorch 2.10.0, torchvision 0.25.0 and
release Rust builds. A C++17 compiler is required; the wrapper prefers `clang++`
when available.

```sh
python3.12 -m venv /tmp/drifting-env
/tmp/drifting-env/bin/python -m pip install --upgrade pip
/tmp/drifting-env/bin/python -m pip install \
  torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cpu
/tmp/drifting-env/bin/python -m pip install \
  einops==0.8.2 typed-argument-parser==1.11.0 \
  numpy==2.4.4 pillow==11.3.0 safetensors==0.8.0 tqdm==4.67.3

git clone https://github.com/GeorgeCazenavette/drifting-distillation /tmp/drifting-upstream
git -C /tmp/drifting-upstream checkout 9615f037562c2ea57cf163381d7103bd01a778a2

/tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo test --release --manifest-path crates/drifting-distillation/Cargo.toml
```

The wrapper checks the exact PyTorch version and supplies `LIBTORCH_USE_PYTORCH`,
Python discovery and shared-library search paths. Use the same wrapper when
running binaries. The CPU test workflow installs CPU PyTorch and exercises committed fixtures,
the live/exported adapter and the patched Burn backend, without downloading
model weights or checking out the drifting reference.

For CUDA, install the matching PyTorch/torchvision CUDA wheels supported by the
machine instead of the CPU wheels. A working driver and the wheel's CUDA runtime
are required. CUDA allocator telemetry also needs complete CUDA headers; the
build discovers the Triton headers bundled with CUDA PyTorch installations.
CPU wheels do not need CUDA headers. Do not skip LibTorch's version check to
build against another PyTorch release.

## Export a frozen encoder

Native ResNet-18 is the simplest reference target. Its weights are the ordinary
torchvision ImageNet-1K V1 weights; the first export downloads them.

```sh
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/export_encoder.py \
  --upstream /tmp/drifting-upstream \
  --backbone resnet18 --mode cls_grid2 --native-resnet \
  --out /tmp/drifting-models/resnet18.safetensors \
  --fixture-out /tmp/drifting-models/resnet18-reference
```

This writes the artifact and `resnet18.safetensors.json` manifest. Keep both.
The manifest pins the upstream revision, weight source, artifact SHA-256,
normalization, feature names/order and export runtime. Rust verifies these
contracts on load. Do not normalize inputs a second time: normalization belongs
to the extractor.

To export the same encoder as TorchScript, omit `--native-resnet` and use a
`.pt` output path. The exporter checks a nonzero input gradient and compares the
traced input VJP against eager Python before writing the artifact. It does not
use inference-mode optimizations that would discard input autograd.
`--random-weights` exists for development fixtures and is not a pretrained
benchmark. Additional backbones need their upstream Python dependencies and
weights; see the pinned upstream requirements rather than assuming that the
minimal ResNet environment covers every backbone.

## Train on ordinary image data

Arrange files as `DATA/class-name/image.png`. Class names and image paths are
sorted; class IDs are the resulting zero-based directory indices. Images are
converted to RGB and supplied in `[0,1]`. The tests cover grayscale, alpha and
16-bit PNG inputs as well as odd-sized resize/crop cases. Supported decoding
formats include PNG, JPEG, TIFF, BMP, WebP and PNM.

The training command is a release binary in the repository's `target/release`
directory. An example two-class CPU run with a pretrained native encoder is:

```sh
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo run --release --manifest-path crates/drifting-distillation/Cargo.toml -- \
  train --data-dir /path/to/DATA --out-dir /tmp/drifting-run \
  --encoder native-resnet18 \
  --encoder-artifact /tmp/drifting-models/resnet18.safetensors \
  --classes 0,1 --num-images 10 --steps 1000 \
  --res 256 --crop-res 224 --syn-res 256 --start-res 8 \
  --parameterization pyramid --extend-every 200 --lr 0.001 \
  --augs-per-batch 10 --pos-batch 100 --temps 0.5 \
  --aug-syn standard --device cpu
```

Use `--encoder torchscript` with an exported `.pt` artifact to select the
TorchScript adapter. `--encoder-manifest` overrides the default sidecar path.
Use `--parameterization pixel` for the raw-pixel ablation; it has no progressive
levels. `--device cuda:0` selects a GPU; `--amp` requests the supported CUDA
mixed-precision path. Consult `train --help` for the full sampler, augmentation,
temperature, initialization and output options.

`--seed` overrides the default per-class seed (the class index).
`--threads 0` keeps LibTorch's default CPU thread count; set an explicit value
when comparing benchmarks. `--tf32` is an explicit opt-in, separate from AMP;
both are off by default. `--log-every 100` and `--checkpoint-every 1000` control
progress reporting and checkpoint cadence. Initialization defaults to noise.
Use `--init rded` for upstream's factor-1 real-image initialization. It requires
a native ResNet-18 teacher artifact, defaults to the native encoder when
available, and accepts `--rded-teacher-artifact` for a separate teacher. Selection
uses `--rded-mipc 300`, `--rded-num-crop 5` and `--rded-batch-size 300` by default,
then fits with `--init-fit-steps 300 --init-fit-lr 0.05`. Real initialization runs
only for fresh training, before distillation. Other RDED stitching factors are
not implemented. To convert a dataset-specific torchvision ResNet-18 teacher,
pass `--weights-checkpoint /path/to/teacher.pt` to `tools/export_encoder.py`
with `--native-resnet`. The exporter accepts a raw state dictionary or a
`{"model": state_dict}` checkpoint, infers the classifier width, loads strictly,
and records the source checkpoint SHA-256.
Teacher output indices must correspond to the dataset's sorted class IDs;
selecting a subset of ImageNet classes does not automatically remap a
1000-class teacher's logits. ImageNette/ImageWoof need a matching teacher in
sorted-folder label order rather than the default ImageNet-1K classifier.

RDED crop selection preserves the caller's CPU RNG stream. A small deliberate
improvement over upstream is that its temporary seed affects only the CPU
generator, avoiding the upstream `torch.manual_seed` side effect on CUDA RNG.
Selection is synchronous; concurrent unrelated CPU random draws must not run
inside its isolated sampling interval.

The output root contains `class_names.json` and `run.json`. Each selected class
gets a zero-padded directory such as `0000/` containing:

- `0000.png`, `0001.png`, …: decoded synthetic images.
- `images.safetensors`: the decoded `images` tensor, preserving float values.
- `checkpoint/`: trainable parameters, Adam and optional AMP state for resume.
- `timing.json`: synchronized step timings and run timing metadata.
- `done.json`: completion metadata.

To resume, rerun the same command with `--resume`; increase `--steps` to extend
the run. Keep the dataset, encoder artifact and behavior-changing options
consistent with the checkpoint identity. `--benchmark-warmup` excludes the
requested initial steps from the warmed timing summary; it defaults to zero.

The resolution controls are distinct: `res` is the real-image load/resize
resolution, `syn-res` is the decoded synthetic image resolution and `crop-res`
is the crop supplied to the encoder. `start-res` is the finest initial pyramid
level. Growing a pyramid rescales existing levels, initializes the new level
and starts a fresh Adam optimizer, matching upstream. It is not a resize of one
already-decoded image.

## Checkpoint and resume contract

[checkpoint.rs](src/checkpoint.rs) exposes `save_checkpoint` and
`load_checkpoint`. A checkpoint stores the parameterization/configuration,
ordered image parameters, Adam first/second moments, Adam step/LR, completed
training steps, the upstream commit and caller-supplied identity metadata.
`save_checkpoint_with_scaler` / `load_checkpoint_with_scaler` include optional
CUDA AMP scale and growth-tracker state in the same atomic generation. The
dynamic scaler uses PyTorch's defaults and skips nonfinite-gradient updates;
AMP state is not a separately published sidecar that can lag image parameters.

Each save writes and syncs a new generation directory containing
`tensors.safetensors` and `metadata.json`. Only after that succeeds does an
atomic rename publish the `CURRENT` pointer. Earlier generations remain on disk;
a failed save leaves the previously published checkpoint readable. The pointer
hashes its metadata and the metadata hashes the tensor file. Loading checks
hashes, version/pin, exact caller identity, configuration, tensor count, names,
shapes and dtypes before changing live parameters.

Resume metadata should identify dataset contents, encoder weights, sampler and
all behavior-changing training settings. A requested final step count can be
excluded so an existing run can be extended. Changing an identity field must
fail rather than silently resume a different experiment. The checkpoint API
accepts this identity as a JSON value; callers are responsible for constructing
it from their actual configuration.

**Sampling RNG state is not stored by the checkpoint format.** The manifest
explicitly records `rng_state_saved: false`. Image/Adam state and the next update
with fixed inputs are restored exactly, as the tests verify. A resumed sequence
of randomly sampled/augmented batches is not claimed to match an uninterrupted
run bit for bit.

## Numerical validation

The committed JSON fixtures are generated from the **unmodified pinned Python
source**, not from a second implementation of the formulas. Release tests cover:

| Area | Reference checks |
|---|---|
| Drifting loss | Values, diagnostics, feature gradients, temperatures, spatial features and degenerate cases |
| Matrix upsampling | Forward/backward values and restoration of global precision policy |
| Pyramid and pixels | Exact seeded initialization/RNG consumption, decoding, gradients, Adam moments/updates, both growth modes, tileable boundaries |
| Image preprocessing | RGB/grayscale/alpha/16-bit PNGs, resize and center-crop edge cases |
| Encoder adapter | Ordered frozen features and input VJP, artifact/contract rejection |
| Evaluation | Coverage and k-NN, boundaries/ties and invalid-input checks |
| RDED initialization | Seeded sampling/crop ordering, teacher ranking, antialiased resize, ten-attempt fallback and RNG restoration |
| Complete execution | Four-step reference trajectory through encoder, augmentation, loss, Adam and progressive growth |
| CUDA AMP | Autocast losses/diagnostics/input gradients, dynamic scaling and nonfinite-update rejection (optional GPU tests) |
| Complete loop | Four updates through augmentation, frozen encoder, loss, Adam and pyramid growth; CPU CLI also matches upstream DataLoader seed consumption |
| Checkpoints | Progressive/pixel state, exact next deterministic update, corrupt/incompatible state rejection without mutation |

The training reports include actual CPU thread count, TF32 policy, exact
LibTorch version, arguments and build revision/dirty status. GPU allocator peaks
are recorded separately for real-feature precomputation and optimization; the
optimization peak is reset after initialization, matching the reference harness.
The CPU CLI consumes the same base-seed draw as upstream's DataLoader iterator
before initializing synthetic parameters.

The usual release test command uses only the small checked-in fixtures. To
regenerate the core/pyramid/dataset/evaluation fixtures, pass the pinned clone
to the matching `tools/generate_*_reference.py --upstream /tmp/drifting-upstream`.
Encoder oracle regeneration uses `tools/export_encoder.py`.

A separate ignored test exercises actual pretrained ResNet-18 native and scripted
artifacts outside the source tree. Generate artifacts with `--fixture-out`, then
follow the environment-variable instructions in
[encoder_parity.rs](tests/encoder_parity.rs). Large weights and reference tensors
are deliberately not committed. The native pretrained input-gradient comparison
has been checked locally; this does not establish end-to-end training-quality or
throughput parity for every encoder/device.

For example, export native and scripted fixtures to
`/tmp/drifting-validation/native` and `/tmp/drifting-validation/script`
respectively, then run:

```sh
DRIFTING_ENCODER_VALIDATION_ROOT=/tmp/drifting-validation \
  /tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo test --release --manifest-path crates/drifting-distillation/Cargo.toml \
  --test encoder_parity pretrained_resnet18 -- --ignored
```

Run CUDA oracle and overflow checks separately on a GPU:

```sh
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo test --release --manifest-path crates/drifting-distillation/Cargo.toml \
  --test amp --test cuda_parity -- --ignored
```

Small floating-point tolerances permit expected CPU reduction rounding;
initial RNG values and deterministic checkpoint continuation are checked exactly.
The image-pyramid matrix operator retains the upstream full-f32 matmul policy
rather than allowing TF32 to alter its forward or backward path. Native Adam
preserves PyTorch's scalar operation order, bias correction and default
`0.9/0.999/1e-8` hyperparameters.

## Benchmarks and limitations

The [saved ImageNette comparison](benchmark/README.md) includes raw eager,
compiled and Rust measurements, dataset hashes, environment details and
held-out feature diagnostics. It is an exploratory short-run baseline.


[tools/benchmark_reference.py](tools/benchmark_reference.py) prepares a canonical
real-image subset and runs the unmodified upstream components in an explicitly reconstructed timing loop in eager or compiled
mode. Preparation downloads the official Imagenette-160 archive, chooses the
first two sorted classes and 20 train/20 validation images per class by default,
and writes canonical PNGs plus a SHA-256 manifest. Both runtimes should read
these same decoded pixels; JPEG decoder differences should not decide a parity
test.

```sh
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/benchmark_reference.py \
  prepare --out /tmp/drifting-imagenette

/tmp/drifting-env/bin/python crates/drifting-distillation/tools/benchmark_reference.py \
  run --upstream /tmp/drifting-upstream \
  --data-dir /tmp/drifting-imagenette/train --val-dir /tmp/drifting-imagenette/val \
  --out /tmp/upstream-eager.json --mode eager --device cuda:0
```

Repeat with `--mode compiled` and a separate output path. Match the Rust CLI
to every reported setting: default harness values include IPC 2, two
augmentations, positive batch 20, learning rate 0.01, resolution 256/crop 224,
30 steps and five warmup steps. Select the matching encoder feature mode and
standardization at export. The harness defaults to `cls` without feature
standardization; the earlier `cls_grid2` export example must be changed for
this benchmark. FP32/AMP and TF32 flags must also agree.

The report includes separate setup/first-step/steady timing, synchronized step
durations, GPU allocation statistics, peak CPU RSS and weight identity. The
`evaluate` subcommand accepts synthetic `.npy` or Rust `.safetensors` files and
reports feature-space 1-NN and coverage against the held-out images. These are
diagnostics, not a trained downstream classifier or a convergence claim.

Use release builds and identical pretrained weights, input data, batch/crop
sizes, feature mode, number of augmentations, precision and device. Report setup
and compilation separately from warmed training steps; synchronize CUDA around
timed regions. Compare against both eager and `torch.compile` upstream runs.
A faster step using a smaller feature bank, different encoder or omitted
augmentation is not a fair replacement for upstream.

Numerical unit parity does not establish equal optimization trajectories across
random samplers or compiled kernels. No blanket speed or distilled-dataset
quality claim is made here. Dense feature-distance matrices and full decoded
image tensors remain resident; this version does not promise bounded memory on
large multidimensional microscopy data. Those are questions for a later,
work on the global feature bank and pairwise reductions. The input adapters
only bound source-window reads.


## Blockflow input adapters

The [OME-Zarr example](../../examples/drifting-distillation-ome-zarr/README.md)
provides an analytic acquisition, selection specification, live training and
lossless export commands. Build with `--features blockflow` and select
`train --input-format blockflow --data-dir PATCH_SPEC.json` for direct input.
`train --input-format patches --data-dir EXPORTED_DIRECTORY` reads the same
float32 patches without requiring Zarr in the trainer. Ordinary photos remain
`--input-format image-folder` (default).

The public [TrainingImages](src/inputs.rs) interface feeds every input mode into
the same optimizer and supports RDED's raw-image callback. Declared class order,
explicit RGB normalization, selected time/level/z/region and input content hashes
are preserved. Float input resize is tensor bilinear with antialiasing, without
8-bit quantization. No global distillation math or augmentation is changed.
