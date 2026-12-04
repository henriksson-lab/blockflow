# Dataset distillation from OME-Zarr patches

This example connects Blockflow's selected OME-Zarr reader to the pinned Rust
[drifting trainer](../../crates/drifting-distillation/README.md). It supports
native-resolution 2D patches from Blockflow's Zarr v3 reader with explicit
time/channel/level/z selections,
including 2D OME arrays with a singleton z axis. It optimizes one synthetic bank
per declared class; a class is a user-defined collection of patches, not a label
inferred from intensity. No independent per-block distillation op is introduced.

## Shared runtime

The repository uses **PyTorch/LibTorch 2.10.0 and tch/torch-sys 0.23.0** for both
this trainer and Burn's optional LibTorch backend. See the narrow
[Burn compatibility patch](../../vendor/burn-tch/UPSTREAM.md). LibTorch remains
optional for Blockflow: ordinary `--features zarr` builds do not need it.
Follow the trainer's environment setup, then use its `tools/with_libtorch.py`
wrapper for Rust commands involving the tensor runtime. Binaries now live in
the repository's `target/release/` directory.

## Prepare an analytic acquisition

From the repository root:

```sh
cargo run --release -p blockflow --features zarr --bin blockflow-drifting-export -- \
  prepare-demo /tmp/drifting-microscopy
```

This prepares a small TCZYX float acquisition and `patches.json`. The two class
names group explicit z-plane selections; there are two time points per class.
It is a software fixture, not evidence that distillation works biologically.
Change the source path, immutable source revision, patch list and channel
normalization ranges to describe your own acquisition. Relative source paths
are resolved against the JSON configuration directory.

Every patch declares `time`, `level`, `z`, half-open `start_yx`/`shape_yx`, and
three RGB channel mappings `{index, low, high}`. Repeating a mapping replicates
a grayscale channel. Intensities use `clamp((value-low)/(high-low), 0, 1)`;
clipping counts and selections are recorded. There is no automatic percentile
normalization, projection, padding, scale selection or channel inference.
An optional `mask_channel` in the same acquisition must be positive throughout
the patch. Nonfinite intensities or unsupported mask samples reject the patch.
Without a mask, stored numerical fill values remain values; this does not
establish biological tissue or acquisition coverage.

## Train directly from Blockflow

Export a pretrained native ResNet-18 or differentiable TorchScript encoder as
described in the trainer README. Then run:

```sh
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo run --release -p drifting-distillation --features blockflow -- \
  train --input-format blockflow --data-dir /tmp/drifting-microscopy/patches.json \
  --out-dir /tmp/drifting-microscopy-run --encoder native-resnet18 \
  --encoder-artifact /tmp/drifting-models/resnet18.safetensors \
  --classes 0,1 --num-images 2 --augs-per-batch 2 --steps 30 --threads 1
```

The live adapter reads only selected windows, one patch/channel at a time.
Observed normalized patch hashes, source metadata hashes and the selection specification bind
checkpoint identity; reads reject changed normalized inputs or metadata. Source revisions
must describe immutable snapshots: the adapter does not lock an acquisition
against concurrent writers. Class indices follow **declared JSON class order**;
ImageFolder inputs retain sorted-directory class order.

Float patches stay float32 through tensor antialiased bilinear resize of the
shorter side to `--res`, followed by centre crop. They do not pass through PNG
or 8-bit quantization. The subsequent real crop, frozen encoder, augmentation,
loss, progressive optimization, checkpoints and evaluation path are shared
with ordinary image inputs. RDED initialization can use either patch adapter,
provided the teacher's class indices follow the declared class order.

## Export once for an offline or remote trainer

```sh
cargo run --release -p blockflow --features zarr --bin blockflow-drifting-export -- \
  /tmp/drifting-microscopy/patches.json /tmp/drifting-float-patches
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo run --release -p drifting-distillation -- \
  train --input-format patches --data-dir /tmp/drifting-float-patches \
  --out-dir /tmp/drifting-export-run --encoder native-resnet18 \
  --encoder-artifact /tmp/drifting-models/resnet18.safetensors \
  --num-images 2 --augs-per-batch 2 --steps 30 --threads 1
```

Export writes canonical little-endian CHW float32 `.npy` files and a versioned
`blockflow-dataset.json` manifest with hashes and provenance. A staging directory
is published only when every patch succeeds; existing output is refused. The
trainer checks relative paths, byte hashes, headers, shape and finite `[0,1]`
values, including when resuming or checking completed output. Export requires
Blockflow/Zarr but no LibTorch; importing the exported dataset needs no Zarr.

## Memory and validation

`limits.max_working_bytes` accounts for one RGB output, a source ROI, its f64
conversion and one decoded physical source chunk. The separate
`max_source_chunk_bytes` guards chunks that include extra channel/time samples.
Reads are serial and reuse Blockflow's selected-volume reader. These checks
exclude codec-internal scratch, allocator overhead and unrelated process memory;
they are not an RSS or GPU-training cap. Patch count increases IO and eventual
feature-bank memory, not the size of one source read.

Training still retains all positive features and global pairwise affinities on
the selected device. This adapter avoids loading the full acquisition; it does
not make the original optimization out of core. Volumetric distillation,
oblique plane extraction, learned channel mapping and automatic patch sampling
are separate extensions.

Release tests cover TCZYX/level/z/RGB selection, clipping/normalization, masks,
bounds and read limits, failed-export cleanup, float preservation, live/exported
training equality, resume, and changed-content rejection. Run:

```sh
cargo test --release -p blockflow --features zarr --test drifting_adapter
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/with_libtorch.py \
  cargo test --release -p drifting-distillation --features blockflow --test blockflow_inputs
```


Locally checked on 2026-11-17: direct and exported inputs give bit-identical
CPU training through resume; changed files/selected voxels are rejected. A
pretrained native ResNet-18 two-class run from the prepared acquisition also
completed on CUDA with AMP. Burn's CPU suite and a direct-tch/Burn CUDA tensor
round trip pass using the same LibTorch version. These are software integration
checks, not biological or long-run distillation-quality validation.
