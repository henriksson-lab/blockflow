# Independent large image deconvolution

The goal is an independently written Blockflow implementation of Richardson–Lucy
(RL) with scaled heavy-ball (SHB) acceleration, using published mathematics and
Blockflow's own infrastructure. No Deconwolf source is to be copied, translated,
or linked into the implementation. This is new MIT code; provenance must be
recorded without claiming that an algorithm citation alone establishes legal
clearance.

## Acceptance criteria

- Finite, nonnegative, normalized 3D PSFs, including asymmetric and
  nonseparable kernels and anisotropic extents.
- RAM bounded by the chosen tile, workers, FFT plans and cache, independently
  of image volume and iteration count. Chunked disk storage for the estimates
  and exchange of halos between iterations or convolution passes.
- A fast resident path and a runnable OME-Zarr pipeline. Explicit initialization,
  background floor, observation offset, boundary model, precision, iteration
  count and global stopping semantics.
- Independent direct small-volume reference tests, adjoint tests, asymmetric
  PSFs, volume boundaries, multiple block grids, fixed and adaptive iteration
  tests, and measured RAM scaling.
- On comparable data that fits in RAM, match or beat deconwolf-rs runtime with
  matched numerical settings and reconstruction accuracy. Compare both time
  per iteration and time to equivalent quality. Report setup and file I/O
  separately. Splitting a large image may cost additional time; measure halo,
  synchronization and storage costs instead of hiding them in a total.
- Appropriate release-mode tests and benchmarks, documented commands, numerical
  tolerances, results and practical limits. No debug performance measurements.

## Mathematical specification

The forward operator H is convolution by a PSF with a specified integer center;
its adjoint reverses the displacement of each tap. The observation occupies a
known box in an expanded latent domain, with mask M equal to one in the box
and zero elsewhere. Unobserved space is missing data, not a dark observation.
The sensitivity is HᵀM. One normalized RL update is

```text
prediction = H p
ratio = M * observation / prediction
next = p * Hᵀ ratio / (Hᵀ M)
```

Division and sensitivity thresholds, positivity constraints, initialization and
the SHB extrapolation must be stated in the implementation. SHB carries the
current and previous estimates; its extrapolation is pointwise. Global error
metrics are reductions over observed voxels, never separate stopping tests per
tile. A finite PSF gives each convolution a bounded halo. A complete independent
n-step tile solve generally needs a halo proportional to n; exchanging stored
outputs between steps avoids that growth.

References for the numerical specification:

- Wang and Miller, *Scaled Heavy-Ball Acceleration of the Richardson-Lucy
  Algorithm for 3D Microscopy Image Restoration* (2014),
  [DOI](https://doi.org/10.1109/TIP.2013.2291324).
  The authors' earlier [ISBI 2012 paper](https://iacl.ece.jhu.edu/proceedings/isbi2012/pdfs/0001743.pdf)
  supplies accessible extrapolation and gradient formulas in equations 7–9.
- Bertero and Boccacci, *A simple method for the reduction of boundary effects
  in the Richardson–Lucy approach to image deconvolution* (2005),
  [DOI](https://doi.org/10.1051/0004-6361:20052717).
- Wernersson et al., *Deconwolf enables high-performance deconvolution of
  widefield fluorescence microscopy images* (2024),
  [DOI](https://doi.org/10.1038/s41592-024-02294-7).

## Implementation constraints found during investigation

Blockflow already has cached FFT plans, real transforms, bounded transform
convolution and a process memory budget. Its existing transform kernels are
f64; deconvolution should have a deliberate f32 path for the comparable-data
performance target. Plans, PSF spectra and working buffers should be reused.

The current `strategy::run_iterative_phase` allocates two whole-volume private
voxel buffers through `Environment::constant`, including with Zarr storage. It
is not an out-of-core iteration executor. Do not route the new large-image
solver through it without fixing that limitation. SHB also needs more history
than its single-running-operand interface supplies.

The upstream follow-up note is saved in the existing deconwolf-rs checkout as
`PERFORMANCE_FOLLOWUP.md`. It records repeated FFT planning, full complex
temporary volumes, ignored FFT threading, placeholder FFTW/GPU support,
whole-volume allocations in tiled processing, incomplete options, and limits
of the README benchmark comparison. It is investigation evidence, not a source
for translating the implementation.

## Completed implementation and verification

The independent solver is implemented in `src/ops/deconvolution`. It uses
cached f32 real FFTs, normalized arbitrary finite 3D PSFs, integral-PSF boundary
sensitivity, RL/SHB updates, and explicit fixed/global relative stopping.
The two-pass iteration exchanges a ratio image and rotates three estimates;
Zarr storage reuses exactly four arrays. Regular block sizes are adjusted to
reduce thin trailing FFT windows. A resident helper and a runnable OME-Zarr
CLI are included. Source decoding accounts for every physical chunk axis,
including unselected time/channel elements.

Memory admission covers planning, lazy resident allocation, worker regions,
PSF payload, and result materialization/export. A competing-lease regression
verifies concurrency reduction without overcommit. The whole-volume private
buffers of the existing IterativeOp executor are not used.

Final release validation (2026-11-13):

- 1,578 Zarr library tests passed, 26 ignored; 1,533 default library tests
  passed, 25 ignored. Thirteen deconvolution tests cover the independent f64
  matrix oracle, RL/SHB, asymmetric/nonseparable PSFs, boundaries, multiple
  grids and initializations, global stopping, fixed counts, invalid input,
  streamed/resident parity, selected 5D chunk accounting, and memory pressure.
- CLI end-to-end validation passed for RL and SHB, including units,
  dataset/global transforms, uppercase input axes and overwrite refusal.
- Library/example Clippy with warnings denied, strict docs with and without
  Zarr, formatting, diff whitespace and portable manifests passed. Existing
  relative rustdoc links in collection/pyramid/time-series documentation were
  made explicit so strict documentation builds pass.
- Three final serial comparisons against deconwolf-rs revision
  `de0efd403c737269e4d171e82cbeb1fb9a19d44a` met the speed/quality target:
  1.49x and 1.50x for 20 SHB/RL updates on 56x90x120 data, and 2.31x for
  12 SHB updates on 64x128x192 data. These are release, one-thread, matched
  numerical settings; phantom MSE agrees within 1.1e-7 relative. Setup is
  included; fixture I/O is excluded. Both solve time and incremental
  iteration throughput were measured.
- Disk-backed state RSS stayed 9.69–10.94 MiB as observed volume grew 81.6x
  (latent state 64x), under a 16 MiB working budget. The admitted footprint
  stayed 4.58 MiB across sizes and from two to eight updates. Four state
  arrays remained. On the medium overhead fixture, resident tiling cost
  23%; disk added 2.09x over resident tiling. These are measured synthetic
  fixtures, not guarantees for every codec, disk or biological dataset.
- The requested upstream follow-up note is saved in the existing
  deconwolf-rs checkout as `PERFORMANCE_FOLLOWUP.md`.

Usage, numerical conventions, exact benchmark commands, limitations and raw
measurements are in
[`examples/deconvolution-ome-zarr/README.md`](../../examples/deconvolution-ome-zarr/README.md)
and its `benchmark/` directory. No original C/GPU speed claim or biological
validation is made. No implementation or validation work remains for this goal.

## Original C benchmark follow up

The subsequent original-Deconwolf comparison is saved and linked from the
main README through `examples/deconvolution-ome-zarr/benchmark/README.md`.
It supersedes the Rust port as the primary performance target. Original C
wins per-iteration throughput in all four measured CPU cases and time to a
common quality target in three; four-worker tiled Blockflow reaches the
larger fixture's target slightly sooner by needing fewer requested updates.
The original C parity target is not generally met. The original implementation
was not modified; numerical conventions are preserved and actual returned
images are evaluated. Warm FFTW_MEASURE results, cold planning, raw curves,
exact build options and reproduction commands are all recorded separately.


## CPU optimization follow up

The smaller one-worker cases now reach original-C iteration throughput in
release measurements: SHB 24.34 versus 24.84 ms/update and RL 25.59 versus
26.99 ms/update, using five repeats with unmodified native C. These small
2–5% differences are treated as parity. At a shared quality target, the
recorded C/Blockflow time ratios are 1.46x (small SHB, one worker), 1.04x
(small RL, one worker), 1.50x (small SHB, four workers), and 1.40x (larger
SHB, four workers). Small four-worker/eight-tile SHB still costs 14% more per
iteration than C's whole-volume threaded FFT; splitting has a measurable cost.
The larger tiled case is 1.36x faster per requested update.

The changes are contiguous region copies and row update loops, contiguous
batched FFTs with a budgeted tile-sized half-spectrum permutation buffer,
reuse of sensitivity across constant row spans, and skipping unused divergence
logarithms on earlier fixed-count passes. Relative stopping still calculates
the divergence every pass. Equations, returned results and iteration counts
are unchanged; all 61 sampled output arrays are bitwise identical to the
initial implementation. No Deconwolf source or GPL dependency was added.

All 14 release deconvolution tests, the CLI integration test, and library/example
Clippy checks passed. The new streamed-Zarr experiment retains a constant
4.95 MiB admitted footprint and 10.31–11.25 MiB RSS under the 16 MiB budget
as observed volume grows 81.6x and iterations grow from two to eight.
The README-linked benchmark report preserves the initial comparisons and saves
the new curves, repetitions, source/binary hashes and memory data under
`examples/deconvolution-ome-zarr/benchmark/optimized/`.
