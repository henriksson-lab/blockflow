# Finite PSF deconvolution on OME Zarr images

This example runs the independently written Blockflow Richardson–Lucy (RL)
and scaled heavy-ball (SHB) solver on one selected image channel, time point
and pyramid level. It writes a new f32 OME-Zarr image and a JSON run report.
The implementation adds no Deconwolf or GPL dependency. The published
mathematics and implementation provenance are recorded in
[docs/plans/DECONVOLUTION_PLAN.md](../../docs/plans/DECONVOLUTION_PLAN.md).

```bash
cargo build --release -p blockflow-deconvolution-ome-zarr --bins

target/release/blockflow-deconvolution-ome-zarr prepare --out /tmp/deconvolution-demo

target/release/blockflow-deconvolution-ome-zarr run \
  --input /tmp/deconvolution-demo/input-store \
  --psf /tmp/deconvolution-demo/psf-store/level0 \
  --out /tmp/deconvolution-demo/restored \
  --method shb --iterations 20 --block 8,16,20 --workers 2 --memory-mb 512
```

For real input, pass the OME image group and a 3D PSF. Select `--channel`,
`--time` and `--level` as needed. The PSF must be sampled on the selected
level's voxel grid; there is no automatic PSF resampling, and a PSF whose voxel
size differs from the level's (by more than 0.1 %, after unit conversion) is
refused. Its voxel size is read from its OME metadata when `--psf` is an
OME-Zarr image or a level array inside one (as the bead calibration example
writes); a bare array needs `--psf-voxel-size z,y,x` in the input's units.
Axis order is z,y,x throughout. The output's only dataset transform is the
selected level's composed frame (its own scale/translation followed by any
multiscale-wide transforms), and its axes keep the input's spatial units. It
does not construct additional output pyramid levels.

The output path and scratch path must be new. By default scratch is
`.<out name>.scratch` beside the output — never inside the published image —
and is removed after a successful export; an explicit `--work` location is
retained for inspection. A failed run can leave partial scratch/output files;
no resume protocol is implemented. Root OME metadata is published after all
output chunks have been exported.

## Numerical model

A PSF has odd, nonempty dimensions, finite nonnegative weights and a positive
sum. Its integer center is the middle sample on each axis. The solver
normalizes the weights; asymmetric, anisotropic and nonseparable PSFs are
supported. The forward operator is `H u[v] = sum_o h[o] u[v-o]`; the adjoint
uses the opposite displacement. The support of the supplied PSF determines
the convolution halo. Cropping a PSF to remove weak tails changes the model
and is an explicit input preparation choice.

The latent domain extends by one PSF radius on each side of the observation
box. Pixels outside the observation box are missing data. Updates divide the
back-projection by `H^T mask` to account for boundary sensitivity, rather
than treating missing observations as zero-intensity measurements. Internal
tile boundaries exchange real results between convolution passes.

All image/FFT computation uses f32; PSF normalization, integral PSF weights
and global error accumulation use f64. Different FFT dimensions can change
roundoff. Agreement across block grids is numerical, not bitwise.

`--method rl` selects ordinary RL. SHB adds a pointwise extrapolation from the
current and previous estimates before each RL update. Iteration `t`, counted
from one, uses momentum `(t-1)/(t+2)`, capped by the library's `alpha_max`.
The extrapolated estimate is clamped to zero and the updated estimate to
`floor`. This particular projected iteration is not claimed to inherit a
convergence theorem for every noisy input and parameter setting.

The default initialization is a global flat mean. `--identity-start` starts
with the observations inside their box and the positivity floor outside.
`--floor` defaults to 0.01: it is a lower bound on the estimate, not additive
background in the forward model. `--offset` defaults to zero. When set, it
is added to observations before initialization/solving and subtracted once
from the exported result, which is clamped to zero. Observations plus offset
must be finite and nonnegative. No automatic background estimation,
flat-field correction, Gaussian prefilter or output intensity autoscaling
is performed.

The library uses a denominator floor of `1e-6` and holds latent points with
sensitivity at or below `1e-5` at the positivity floor. These thresholds are
explicit `Options` fields. Large integer and f64 input is converted to f32;
exact integer counts above 2^24 cannot all be represented.

`--iterations N` completes exactly N updates. Adding `--relative T` selects
a global relative Poisson-divergence stopping rule, with N as the maximum
and at least two updates. The divergence is measured on the extrapolated
estimate **before** the update; a stopping decision is applied after that
update. Reaching the maximum returns a valid result with
`report.converged = false`. A fixed-count run also leaves that flag false.
Tiles never make independent stopping decisions.

## Memory and storage

The solver runs two bounded convolution passes per iteration. The forward
pass reads the current/previous estimate halo, computes the prediction and
stores a ratio image. The adjoint pass reads the ratio halo and writes the
next estimate. Pointwise extrapolation is recomputed in the second pass,
which saves a fifth scratch image. Three estimate images rotate throughout
the run; together with the ratio image, scratch storage is roughly
`16 * latent_voxels` bytes, excluding chunk padding and filesystem/metadata overhead. The input
and exported output require additional storage.

RAM depends on tile/FFT dimensions, active workers, the PSF and codec
scratch. It does not hold the four whole latent volumes when using Zarr.
The tile halo does not grow with iteration count. Increasing `--workers`
uses more independent tiles concurrently; admission reduces active workers
when their working sets would exceed the budget. An unaffordable single
block is refused with a message asking for a smaller block. The report
separates resident source/state bytes, PSF payload, shared spectra, a plan allowance,
worker scratch, active workers and admitted bytes. These are buffer payloads
and allowances, not an operating-system RSS limit; the process cap also
keeps a reserve for runtime overhead.

The requested block edges are maxima. The solver adjusts regular block sizes
to reduce very thin trailing blocks in the expanded domain; `Options::grid`
and `report.block_shape` expose the actual lattice. Scratch chunks match those
cores, so writes from different workers never share a chunk. They are uncompressed to avoid repeated encode/decode costs.
Input is read through Blockflow's axis-aware cached metadata reader. Chunk
decoding is serial inside each solver worker; allowances include unselected
channel/time elements that share a physical chunk. The worker pool supplies
parallelism. The solver deliberately does not use `IterativeOp`, whose
current executor holds whole-volume private buffers.

The resident library helper, `deconvolution::deconvolve`, uses the same
numerical passes with in-memory state and is intended for images that fit
in RAM. For the OME pipeline, use `solve` with `ZarrSource`/`ZarrState` as in
`src/main.rs`. A later segmentation plan can attach `<out>/0` with the usual
`AttachedImage` interface.

## Validation and performance

The [benchmark index and original C comparison](benchmark/README.md) is the
primary performance report, including the current CPU optimizations and
preserved initial measurements. It uses actual reconstruction-quality curves
because the original's numerical and iteration conventions differ. The older
Rust-port results below predate those optimizations and do not establish
parity with original C.

Release tests compare the solver with an independent f64 observation-matrix
implementation, including asymmetric nonseparable PSFs, genuine image
boundaries, multiple block grids, both initialization modes, RL and SHB,
fixed counts, global stopping and invalid inputs. A Zarr test compares
streamed and resident execution over a windowed u16 input with clipped
chunks and verifies that only four scratch arrays remain.

```bash
cargo test --release -p blockflow --features zarr --lib ops::deconvolution

# Requires NumPy for generating a noisy phantom and checking output quality.
# The external reference checkout is used only in a temporary benchmark binary.
python3 tools/benchmark_deconvolution.py \
  --deconwolf /path/to/deconwolf-rs --out /tmp/deconvolution-comparison \
  --shape 32,64,96 --psf-shape 5,7,9 --iterations 12 --method shb --repeats 3
```

The comparison tool records the reference revision, per-process peak RSS,
median solve times including setup, an iteration-time slope from separate
one-iteration runs, output differences and reconstruction MSE against a
known phantom. Reads/writes of benchmark fixtures are outside solve timing.
It fails if Blockflow is slower or reconstruction MSE differs by more than
1%. That threshold is a performance acceptance check, not a biological
validation claim. The following measurements were collected on 2026-11-13 on an Intel Xeon
Gold 6138, Linux x86-64, Rust 1.98.1. Both implementations used ordinary Cargo
release builds and one thread, flat initialization, a 0.01 positivity floor,
zero offset and normalized missing-data boundaries. The reference was
`de0efd403c737269e4d171e82cbeb1fb9a19d44a` of deconwolf-rs. Builds and
measurements ran serially. These results compare the Rust port, not the
original C/OpenCL implementation.

| Method and image z,y,x | PSF | Updates | Blockflow solve | Rust port solve | Port / Blockflow | Blockflow / port ms per extra update |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SHB 56,90,120 | 5,7,9 | 20 | 1.178 s | 1.759 s | 1.49x | 55.4 / 83.0 |
| RL 56,90,120 | 5,7,9 | 20 | 1.095 s | 1.647 s | 1.50x | 51.4 / 78.3 |
| SHB 64,128,192 | 7,9,11 | 12 | 2.016 s | 4.655 s | 2.31x | 156.2 / 361.1 |

The first two rows are medians of five runs; the third is a median of three.
The smaller geometry gives both implementations the same FFT dimensions
(60,96,128). The larger case benefits additionally from Blockflow's smooth
FFT lengths. In all three cases, reconstruction MSE relative to the known
phantom agrees within 1.1e-7 **relative**, so the matched-update solve times
also compare equivalent reconstruction quality at those counts. They do not
measure the fastest time to the best restoration: late iterates on this noisy
phantom can overfit. Worst output RMSE against
the reference is 3.04e-5; worst absolute voxel deviation is 0.00156. Raw
records, setup/pass timings, RSS and per-run quality are saved in
[SHB](benchmark/shb.json), [RL](benchmark/rl.json), and
[larger SHB](benchmark/large.json). This is a synthetic software benchmark;
it establishes neither biological accuracy nor a universal speedup.

The separate memory/overhead driver uses streamed synthetic observations
and real uncompressed Zarr state. Its disk cases use a 16 MiB working
budget, two workers and 16,32,48 cores. Observation dimensions deliberately
leave latent dimensions that are multiples of those cores, keeping the work
unit fixed across sizes.

| Observed shape | Latent shape | Updates | Peak process RSS | Admitted payload and allowances |
| --- | --- | ---: | ---: | ---: |
| 28,58,88 | 32,64,96 | 2 | 9.69 MiB | 4.58 MiB |
| 60,122,184 | 64,128,192 | 2 | 10.31 MiB | 4.58 MiB |
| 124,250,376 | 128,256,384 | 2 | 10.94 MiB | 4.58 MiB |
| 60,122,184 | 64,128,192 | 8 | 10.63 MiB | 4.58 MiB |

Observed volume grows 81.6x (latent state volume 64x), while RSS grows 1.13x.
The largest observation would occupy 44.5 MiB as f32, exceeding the 16 MiB
working budget; its source is generated by bounded region reads. Increasing
updates from two to eight does not increase the state image count or the
admitted footprint. The largest run writes about 192 MiB of scratch state.
This verifies the bounded state/exchange path; input-codec memory for actual
OME images additionally depends on their physical chunks.

On the 64,128,192 overhead fixture, four SHB updates took 0.797 s whole,
0.977 s with resident tiles, and 2.039 s with disk state: tiling cost 23%,
and disk added another 2.09x over resident tiling. Requested core maxima
32,64,96 became balanced 23,45,67 cores. Smaller 16,32,48 maxima on the
32,64,96 fixture cost 62% for resident tiling and a further 2.95x for disk.
These overhead cases are individual measurements, not throughput medians.
Choose the largest useful cores that fit the budget, and place scratch on
fast local storage. The raw measurements and exact geometries are in
[memory and overhead records](benchmark/memory.json).

```bash
python3 tools/measure_deconvolution_memory.py --out /tmp/deconvolution-memory
```

Validation on the final implementation: 1,578 Zarr-enabled library tests
passed (26 ignored), 1,533 default library tests passed (25 ignored), and
the CLI end-to-end test passed. Clippy with warnings denied, strict docs in
both configurations, formatting, and portable manifest checks also passed.
The 13 deconvolution tests include the full physical-chunk allowance for a
selected 5D channel/time view and admission under a competing memory lease.


## Obtaining a measured PSF

The [bead calibration example](../psf-fit-ome-zarr/README.md) fits isolated beads
from an OME-Zarr calibration stack and exports measured and Gaussian PSF arrays.
Pass either output array as `--psf`, using calibration data with the same voxel
spacing and imaging conditions as the sample. Its per-bead diagnostics help
exclude crowded, clipped, saturated and poorly fitted beads before averaging.
