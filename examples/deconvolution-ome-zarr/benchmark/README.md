# Deconvolution benchmark results

Original **Deconwolf C** is the primary performance reference. The earlier
comparison against **deconwolf-rs** is a separate, weaker baseline. All results
below are synthetic CPU measurements on an Intel Xeon Gold 6138 running Linux,
recorded on 2026-11-13. They do not cover GPU execution or biological accuracy.

## Current optimized CPU implementation

The small one-worker CPU cases now reach **C-level iteration throughput**:
24.34 versus 24.84 ms for SHB and 25.59 versus 26.99 ms for RL. Treat these
2–5% differences as parity rather than a large throughput win. Eight-tile SHB
on the smaller fixture retains a 14% iteration-cost penalty versus C's
whole-volume four-thread FFT, while reaching the shared quality target sooner.

The same comparison was rerun after optimizing region copies, voxel loops,
boundary sensitivity and FFT memory access. These are **medians of five runs**,
serially interleaved with unmodified native-release C, on the same CPU and
fixtures as the initial comparison below. C retains warmed FFTW_MEASURE wisdom.
Both use the same worker counts, f32 observations and PSF, floor, offset,
sensitivity cutoff and missing-data boundary model described below. The smaller
fixture uses a 5,7,9 PSF; the larger fixture uses a 7,9,11 PSF (z,y,x).

### Time to the shared quality target

The target and fastest qualifying point are selected from each full iteration
curve using the same rule as the initial comparison. Setup, initialization and
result extraction remain included. C/Blockflow greater than one favors Blockflow.

| Case (image z,y,x; workers) | Target MSE | Blockflow updates / MSE | C requested updates / MSE | Blockflow | C | C/Blockflow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHB, 56,90,120; 1 worker | 0.484885 | 3 / 0.480084 | 5 / 0.422108 | 0.1457 s | 0.2120 s | 1.46x |
| RL, 56,90,120; 1 worker | 0.419825 | 4 / 0.415668 | 4 / 0.415668 | 0.1451 s | 0.1507 s | 1.04x |
| SHB, 56,90,120; 4 workers | 0.484885 | 3 / 0.480084 | 4 / 0.456651 | 0.0698 s | 0.1045 s | 1.50x |
| SHB, 64,128,192; 4 workers | 0.328741 | 3 / 0.325487 | 4 / 0.292356 | 0.2437 s | 0.3410 s | 1.40x |

### Iteration throughput

The slope between the first and last sampled count excludes the fixed setup
term. It compares the implementations as shipped and does not equate their
SHB iteration counters. Fixed-count Blockflow now calculates the returned
pre-update divergence only on the final pass; relative stopping still evaluates
it on every pass. These throughput results concern fixed-count runs.

| Case | Blockflow ms/update | C ms/requested update | C/Blockflow |
| --- | ---: | ---: | ---: |
| SHB, 56,90,120; 1 worker | 24.34 | 24.84 | 1.02x |
| RL, 56,90,120; 1 worker | 25.59 | 26.99 | 1.05x |
| SHB, 56,90,120; 4 workers | 10.03 | 8.77 | 0.87x |
| SHB, 64,128,192; 4 workers | 33.84 | 45.89 | 1.36x |

### Implementation changes and validation

- Resident regions use contiguous row copies, with a fallback for strided ndarray
  inputs. Prediction, ratio and estimate updates use row slices, removing repeated
  coordinate calculations and enabling vectorization. Finite-value checks remain.
- FFT axes are transposed into contiguous batches. A second, reusable half-spectrum
  buffer replaces strided lane gathering. It is **bounded by the chosen block**
  and included in `workspace_bytes` and memory admission; no full-image buffer is
  added to a tiled or disk solve. The transformed spectrum remains in half-x,y,z
  order through multiplication, avoiding unnecessary transposes.
- Sensitivity is evaluated once over each constant x span of a row, including
  z/y boundary faces. This follows from the finite observation support and works
  for arbitrary nonseparable PSFs. Sensitivity scratch is at most one core per worker.
- Fixed-count runs skip unused earlier divergence logarithms while returning the
  same final metric. Relative stopping, update equations and iteration counts
  are unchanged. No Deconwolf code or GPL dependency was added.

Release validation passed all 14 deconvolution tests, including the independent
f64 matrix oracle, asymmetric PSFs, whole/tiled/disk agreement, clipped chunks,
strided inputs, relative/fixed final metrics and concurrent memory admission.
The CLI integration test and library/example Clippy checks also passed.
All 61 sampled whole/tiled outputs across the four rerun curves are **bitwise
identical** to the corresponding initial Blockflow outputs. Timing noise can
change the fastest qualifying requested count; the complete repetitions are
retained rather than assuming elapsed time is monotonic with iteration count.

The [updated streamed-memory measurement](optimized/memory.json) retains a
16 MiB budget as observation volume grows 81.6x (latent volume 64x), and as the
iteration count grows from two to eight. Its admitted footprint remains constant:
4.95 MiB; measured process RSS ranges from 10.31 to 11.25 MiB.

### Saved records and reproduction

Complete curves, every repetition, output MSE, peak RSS, warmups, build options,
source SHA-256 hashes and binary SHA-256 are saved in
[SHB one worker](optimized/shb-1.json), [RL one worker](optimized/rl-1.json),
[SHB four workers](optimized/shb-4.json) and [larger SHB four workers](optimized/large-4.json).
The four-worker primary comparisons still use eight resident Blockflow tiles;
the one-worker whole-volume diagnostic is retained separately in those files.

Use the four commands below with `--repeats 5` to reproduce the current comparison
on the checked-out source. The script records source and binary hashes because
future source edits can change the result. For updated memory and storage costs:

```bash
python3 tools/measure_deconvolution_memory.py --out /tmp/deconvolution-memory
```

The initial C and Rust-port measurements below predate these optimizations.

## Initial comparison against original Deconwolf C

Before the CPU optimizations above, original C was faster per iteration in all
four measured cases and reached the common quality target faster in three.
These initial measurements are preserved to show the previous performance gap.
The Rust-port speedups alone did not establish parity with original C.

### Time to a common quality target

Times include each resident solve's setup, initialization, iterations and
result extraction. Fixture reads and result writes are excluded. FFTW planning
wisdom is primed before the repeated measurements; its cold cost is reported
separately below. Each entry is a median of three runs, with process order
alternated. Dimensions and PSF extents use z,y,x order.

The target is **1.01 times the worst of the best sampled phantom MSEs across
the compared configurations**. Both implementations must meet that same
threshold. The table uses the fastest qualifying median from each recorded
iteration curve. Lower MSE is better. This is a shared minimum quality
requirement, not a claim that returned images or MSEs are identical.

| Method, image, PSF | Workers | Target MSE | Blockflow updates / MSE | C requested updates / MSE | Blockflow | Original C | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SHB, 56,90,120; 5,7,9 | 1 | 0.484885 | 3 / 0.480084 | 4 / 0.456651 | 0.217 s | 0.154 s | C 1.41x faster |
| RL, 56,90,120; 5,7,9 | 1 | 0.419825 | 4 / 0.415668 | 4 / 0.415668 | 0.259 s | 0.151 s | C 1.71x faster |
| SHB, 56,90,120; 5,7,9 | 4 | 0.484885 | 3 / 0.480084 | 4 / 0.456651 | 0.109 s | 0.074 s | C 1.46x faster |
| SHB, 64,128,192; 7,9,11 | 4 | 0.328741 | 3 / 0.325487 | 4 / 0.292356 | 0.256 s | 0.291 s | Blockflow 1.14x faster |

One-worker Blockflow uses its whole-volume resident path. Four-worker
Blockflow uses eight resident tiles; C uses a whole-volume threaded FFT in
both cases. Blockflow's whole-volume path currently has one active worker
regardless of the requested worker count. That one-worker diagnostic is also
saved in the four-thread raw records, but is not used for the four-worker
comparisons above. Tiled Blockflow and C both use four workers there.

### Iteration throughput

The incremental cost is the slope between the first and last requested count
in each measured curve. It removes the separately measured fixed setup term;
it does not assume that iteration counters return numerically matching images.

| Case | Blockflow ms per requested update | C ms per requested update | Original C throughput advantage |
| --- | ---: | ---: | ---: |
| SHB, smaller, one worker | 53.17 | 25.67 | 2.07x |
| RL, smaller, one worker | 43.97 | 22.48 | 1.96x |
| SHB, smaller, four workers | 19.11 | 8.30 | 2.30x |
| SHB, larger, four workers | 57.02 | 47.41 | 1.20x |

At 20 requested updates, the corresponding Blockflow/C solve times were
1.082/0.529 s, 0.952/0.523 s, 0.442/0.212 s and 1.229/1.081 s. These are
matched-count timing diagnostics, not equal-quality restoration claims. More
iterations eventually amplify noise: the best sampled MSE occurs early on
these phantoms. A late, overfitted iterate is therefore a poor quality target.

### Build and numerical controls

- Original source: [`elgw/deconwolf` at `76c7bbe1d0713a9ed330740dd2052afd3b84741d`](https://github.com/elgw/deconwolf/tree/76c7bbe1d0713a9ed330740dd2052afd3b84741d), version 0.4.7. Its tracked source diff was empty for every run.
- Original build: upstream CMake **Release**, GCC 11.4, native CPU optimization
  enabled, upstream LTO enabled, FFTW 3.3.8, OpenMP, GPU disabled.
- Blockflow build: ordinary `cargo build --release`, Rust 1.98.1, runtime FFT
  SIMD dispatch. No `target-cpu=native` or LTO override was added. This compares
  Blockflow's current packaged release against an optimized native C target;
  it is not a study with identical compiler optimization flags.
- Both use f32 image arithmetic, the identical seeded Poisson input and finite
  nonseparable PSF, zero observation offset, explicit 0.01 estimate floor,
  **0.01 boundary-sensitivity cutoff**, and normalized missing-data boundaries.
  The cutoff is explicitly matched to original C; Blockflow's usual default
  and the older Rust-port comparison use 1e-5 instead.
- Neither solver performs PSF autocropping, preprocessing or output autoscaling
  in this test. The PSF maximum is verified to coincide with its stated center.
- Requested CPU counts are one or four. C's FFT and OpenMP counts are both set;
  Blockflow's actual active-worker counts and geometries are in the raw report.
- C's unmodified solver functions are linked from the official CMake object
  files into a temporary external caller. No C algorithm is copied, changed,
  linked into Blockflow, or added to its production dependencies. Three linker
  wrappers redirect only FFTW cache I/O into the benchmark directory and stop
  cache-directory creation in the user's home directory.

Both choose flat initialization, but their definitions differ: C divides the
observed sum by the expanded voxel count, while Blockflow uses the observed
mean. SHB extrapolation/indexing and projection conventions also differ; C RL
uses a small nonzero ratio outside observations where Blockflow uses zero.
Those differences are preserved, rather than patching C to resemble Blockflow.

There is a particularly visible SHB counter distinction in this C revision:
a one-count call returns a constant flat image, while a two-count call agrees
with Blockflow's one-update output to RMSE 1.2e-6–1.9e-6. The original solver
is measured as shipped. This is why the quality comparison evaluates actual
returned images rather than equating the iteration counters. The RL images
at the selected four-update point agree to essentially the same MSE.

### Cold FFTW planning

The first one-count solve in a new, isolated wisdom directory took:

| Case | Blockflow | Original C |
| --- | ---: | ---: |
| SHB, smaller, one worker | 0.112 s | 1.127 s |
| RL, smaller, one worker | 0.116 s | 1.135 s |
| SHB, smaller, four workers | 0.060 s | 1.213 s |
| SHB, larger, four workers | 0.139 s | 4.009 s |

These cold observations are single runs, not medians or equal-quality results.
The primary tables allow C to retain its normal FFTW_MEASURE wisdom, which is
appropriate for repeated images of the same geometry. Cold first-use behavior
can favor Blockflow; it should not be confused with iteration throughput.

### Raw records and reproduction

[SHB one worker](original/shb-1.json), [RL one worker](original/rl-1.json),
[SHB four workers](original/shb-4.json), and
[larger SHB four workers](original/large-4.json) contain the complete curves,
per-run MSE, elapsed solve time, peak RSS, initialization warmups, compiler/link
commands, configuration and source revision.

```bash
python3 tools/benchmark_deconvolution_original.py \
  --original /path/to/original/deconwolf --build /tmp/deconwolf-c-release \
  --out /tmp/deconwolf-c-shb-1 --method shb --threads 1 --repeats 3

python3 tools/benchmark_deconvolution_original.py \
  --original /path/to/original/deconwolf --build /tmp/deconwolf-c-release \
  --out /tmp/deconwolf-c-rl-1 --method rl --threads 1 --repeats 3 \
  --counts 1,2,4,8,12,16,20,24,32,48,64

python3 tools/benchmark_deconvolution_original.py \
  --original /path/to/original/deconwolf --build /tmp/deconwolf-c-release \
  --out /tmp/deconwolf-c-shb-4 --method shb --threads 4 --repeats 3

python3 tools/benchmark_deconvolution_original.py \
  --original /path/to/original/deconwolf --build /tmp/deconwolf-c-release \
  --out /tmp/deconwolf-c-large-4 --method shb --threads 4 --repeats 3 \
  --shape 64,128,192 --psf-shape 7,9,11
```

Requires NumPy, CMake, a C compiler, FFTW/OpenMP and the original package's
normal CPU build dependencies. Run the cases serially without compiler jobs
or other performance measurements in the background. No GPU result is implied.

## Earlier Rust port and memory measurements

The [implementation example report](../README.md#validation-and-performance)
contains the earlier 1.49–2.31x speedups against deconwolf-rs, memory scaling,
split/storage overhead, and reproduction commands. Raw records:
[SHB](shb.json), [RL](rl.json), [larger SHB](large.json), and
[memory and storage](memory.json).

Those Rust-port results are matched-count solver timings. They show close
numerical agreement between those implementations, but do not establish the
fastest time to a useful reconstruction or parity with original Deconwolf C.
The quality-curve comparison above is the stronger performance target.
