# ImageNette reference comparison

Measured 2026-11-17. This is an **exploratory standalone-port baseline**, using
real images and pretrained weights. It verifies runnable comparison machinery;
it does not establish production-length convergence or general speed parity.
The Rust implementation is release-built, with native ResNet-18. The Python
baselines execute unchanged pinned upstream components in a reconstructed timing
loop, separately in eager and `torch.compile` modes.

## Exact task and environment

- Upstream commit: `9615f037562c2ea57cf163381d7103bd01a778a2`.
- [Environment](environment.json): Xeon Gold 6138, Quadro RTX 5000 16 GiB,
  driver 615.71.10, PyTorch 2.10.0+cu128 / torchvision 0.25.0+cu128,
  `tch =0.23.0`, Rust 1.98.1. Shared host; no hardware clock controls changed.
- [Dataset manifest](records/dataset.json): first two sorted ImageNette classes,
  20 sorted training images and 20 held-out images per class. The official
  ImageNette160 JPEGs were converted once to RGB PNG without resizing, so both
  implementations read identical decoded pixels. Archive, source-file and PNG
  SHA-256 hashes are recorded. No dataset images or pretrained weights are
  redistributed in this benchmark directory.
- torchvision ResNet-18 ImageNet-1K V1 weights, `cls` features, **standardization
  off in both implementations**. This is a supported image ablation, not the
  upstream default DINOv3 recipe. Artifact/weight identities are in the raw
  records. Native and scripted pretrained feature/input-VJP checks pass.
- IPC 2, two augmented views per image, all 20 real positive images on-device,
  real/synthetic resolution 256, encoder crop 224, initial finest level 8,
  pyramid growth every 200 steps, Adam LR 0.01, temperature 0.5. Other
  augmentation settings match upstream defaults. Seeds are class indices.
- Initial comparison: 30 steps, eight CPU threads, discard first five timings.
  FP32 disables autocast/scaling and TF32 in both implementations. AMP uses
  fp16 autocast, dynamic scaling and the upstream TF32 policy. Upstream's
  production CLI always uses AMP; the FP32 reference is an explicit harness
  adaptation. Rust runs the optimization loop itself, without Python calls.

## Step timing and memory

Each step is CUDA-synchronized at both boundaries. Startup, feature extraction,
compilation and checkpoint/export are outside warmed step timings. Compilation
caches were **not purged**: recorded setup and first-step times describe those
observed processes, not guaranteed empty-cache compilation costs.

The longer controlled FP32 run used one CPU thread, 200 steps, and excluded the
first 20 steps. These are individual run distributions, not confidence intervals:

| Implementation | Median ms/step | p10–p90 ms | Peak GPU allocated, MB |
|---|---:|---:|---:|
| Rust native | 16.83 | 11.01–18.20 | 195.2 |
| Upstream eager | 21.96 | 16.47–26.51 | 192.0 |
| Upstream compiled | 19.76 | 16.90–21.73 | 146.5 |

Rust took 0.85 times the compiled baseline's median step time in that run.
Reducing CPU threads did not explain the original timing variability. The
30-step records also contain identical-shape class timings near 7–11 ms in
some processes versus 17–23 ms in others; the cause remains unresolved. Retain
those observations when assessing the result rather than selecting one regime.

For the 30-step class-zero FP32 comparison, median-of-three run medians was
16.80 ms Rust, 19.65 ms eager and 20.37 ms compiled. Class-zero AMP medians were
20.08, 23.43 and 21.75 ms respectively, with one run each. The compiled AMP
baseline is the primary comparison for upstream's shipped numerical regime;
these short samples do not justify a general throughput claim.

GPU allocation peaks above cover **optimization after real-feature extraction
and initialization**, including resident weights/positive features. Rust also
records precomputation separately (about 320 MB FP32). Reserved allocator pools
are reported separately and retain setup allocations. Native live allocation is
close to eager Python but exceeds the compiled graph's allocation. CPU RSS,
setup/first-step costs, per-step timings and reservation are retained in raw
records. Rust precompute timing includes file decoding; the reference loads
its CPU real-image bank before that timer. Their precompute/total timers are
therefore diagnostic, not directly interchangeable end-to-end measurements.

## Numerical and held-out diagnostics

The tight numerical tests compare loss/diagnostics, input gradients, optimizer
updates, seeded initialization, image processing and four complete CPU updates.
GPU training trajectories are not bitwise identical. After 30 steps, native
versus eager decoded-image RMSE is about 0.0014–0.0019 FP32 and 0.0027–0.0033
AMP on values in `[0,1]`; full errors are saved in [comparison.json](comparison.json).

At 200 steps, native versus either upstream path has RMSE about 0.020 and max
absolute error about 0.10. Upstream eager versus compiled itself has RMSE about
0.020, with max error 0.059. These observations provide numerical context; they
do not prove equivalent long-run optimization behavior.

The same unchanged upstream evaluator and 40 held-out examples give:

| Bank | FP32 1-NN | AMP 1-NN | Coverage k=5, both classes |
|---|---:|---:|---:|
| Rust native | 97.5% | 97.5% | 0 |
| Upstream eager | 97.5% | 100% | 0 |
| Upstream compiled | 97.5% | 100% | 0 |

The AMP difference is one held-out example. This two-class feature-space test
is small, and zero coverage shows that these short runs do not establish the
intended real-distribution coverage. A normalized drifting loss near one is
expected by construction and is not a convergence or utility score. Full-length
runs, multiple seeds, additional encoders and a shared learned-classifier
assessment remain follow-up work before claiming downstream quality parity.

## Reproduce and inspect

Use the pinned environment and build/export instructions in the
[crate README](../README.md). Export the benchmark encoder with
`--backbone resnet18 --mode cls --no-standardize --native-resnet`.
[Raw reference records](records/reference/) contain every effective Python
setting. [Raw Rust records](records/rust/) include full CLI invocations,
arguments, actual thread count, precision, build revision/dirty status, encoder
hash, dataset identity and timing metadata. The quality table uses the
`quality-rust-final-*` records; earlier pilot quality records are also retained. [Output hashes](records/output-sha256.json)
identify the observed banks; CUDA reruns need not reproduce those hashes.

Example class-zero reference command from the repository root:

```sh
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/benchmark_reference.py prepare \
  --out /tmp/blockflow-imagenette-canonical --classes 2 --train-count 20 --val-count 20
/tmp/drifting-env/bin/python crates/drifting-distillation/tools/benchmark_reference.py run \
  --upstream /tmp/drifting-upstream \
  --data-dir /tmp/blockflow-imagenette-canonical/train \
  --val-dir /tmp/blockflow-imagenette-canonical/val \
  --out /tmp/reference/compiled-fp32-class0.json \
  --mode compiled --class-index 0 --seed 0 --threads 8 \
  --steps 30 --warmup 5 --num-images 2 --augs-per-batch 2 \
  --lr .01 --feature-mode cls --pos-batch 20
```

Repeat with `--mode eager`; for class one use `--class-index 1 --seed 1`.
Add `--amp --tf32` to both implementations for the AMP comparison. Native Rust
invocations are recorded verbatim in `records/rust/*/command.json`; substitute
your environment/model paths and choose a new output directory. For the longer
run set 200 steps, one thread and 20 warm-up steps in each implementation.

`tools/benchmark_reference.py evaluate` accepts native `images.safetensors`
banks and reference `.npy` banks, using the same held-out evaluator.
`compare --reference-dir ... --rust-dir ... --out comparison.json` checks
matched settings and assembles the saved comparison. Reference filenames and
Rust subdirectory conventions are shown in the raw records; the combined
comparison also detects `controlled-fp32/` automatically. Dataset preparation,
model export and Rust compilation happen before optimization timing.


These historical records were collected before workspace consolidation. Their
recorded commands use `crates/drifting-distillation/target/release`; current
workspace builds use `target/release`. The pre-consolidation dependency lock is
retained under [historical/](historical/README.md). Input adapters do not alter
these ImageFolder benchmark tasks; their IO is not timed in this report.
