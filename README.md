<p align="center"><img src="docs/blockflow-logo.svg" alt="Blockflow logo" width="144"></p>

# blockflow

**Ready to be used by early adopters. Have your code depend on a particular git commit as API is not yet frozen**

This is an **experimental** crate for processing of large scale imaging data.
Modern microscopes are able to churn out TB-scale datasets, making it impossible
to load them into memory at once and using old bases. The solution is
(1) "out of core processing", where only a part of the data is present in memory
at once. Furthermore, (2) multithreading, GPUs and computing on multiple computers
in parallel is required.

Figuring out the optimal compute order is hard (likely NP-hard). The following factors
need to be taken into account:

* How much memory is available?
* How many threads are available, and what CPU/how much cache memory?
* How many computers are available?
* Is a GPU available? And if so, what type, and which compute nodes have them?
* How much time does it take to read data?
* How much time does it take to write data?
* How much time does it take to compress data?
* How well does the data compress?
* What operations are performed, and in which order?
* What precision does the data need to be stored in?

This crate aims to resolve the problem using the following ingredients:

* Operations are represented as a DAG (direct acyclic graph), representing dependencies
* Borrowing from database query planners, statistics about compute times are gathered during execution 
* A dependency-aware scheduler orders ready tasks and adapts concurrency within the planned spatial block geometry
* Designed for multiple compute nodes, GPUs and heterogenous compute environments from day one
* OME-Zarr is used to enable distributed computing on chunks of image data

## Documentation

The [documentation website](https://henriksson-lab.github.io/blockflow/) covers
basic use, available operations and the execution design: dependencies and
halos, fusion, scheduling, memory and parallelism. Website sources live in
[`website/`](website/README.md); GitHub Actions renders and deploys them.
The [website plan](website/PLAN.md) records the first-pass scope and follow-up work.

## Drifting dataset distillation

The standalone [drifting-distillation crate](crates/drifting-distillation/README.md)
translates the upstream image algorithm to Rust/LibTorch, with pinned source
provenance, ImageFolder inputs, encoder exports and numerical reference tests.
[Blockflow adapters](examples/drifting-distillation-ome-zarr/README.md) supply
explicit OME-Zarr patches directly or through lossless float exports. The global
distillation optimizer runs separately from the spatial block scheduler.

## Benchmarks

In the [current example benchmarks](docs/benchmarks/BENCHMARKS.md), Blockflow's planned Zarr
pipelines were approximately:

* **5× faster than ImgLib2** on 10-image segmentation batches
* **4.5× faster than OpenCV** on the same batches
* **9× faster than scikit-image** on the same batches
* **3× faster than Dask-image** on two larger images
* **5.3× faster than Python StarDist** end to end on a real DAPI subset
* **1.2× faster than Python Cellpose** end to end on a real DAPI subset
* **1.11× faster than original YOLOv11** on matched FP32 CUDA inference
* **1.97× faster than the initial YOLO-SliceFuse3D run** with equivalent output
* **within 7% of Python Cellpose3D**, with matching object counts on two real crops
* **1.24× faster than Python StarDist3D** on the crowded crop and within 8% on the isolated crop, with exact labels

These are ratios for the specified workloads, excluding fixture preparation and
compilation. See [docs/benchmarks/BENCHMARKS.md](docs/benchmarks/BENCHMARKS.md) for each run's timed region,
counts, measurements, output checks, and reproduction commands. Earlier
results are archived in [docs/benchmarks/OLD_BENCHMARKS.md](docs/benchmarks/OLD_BENCHMARKS.md).

## Deconvolution

[Finite-PSF RL and SHB deconvolution](examples/deconvolution-ome-zarr/README.md)
includes an OME-Zarr runner, explicit numerical conventions, and
[saved benchmark report and raw measurements](examples/deconvolution-ome-zarr/benchmark/README.md).
Original **Deconwolf C** is the primary reference. The report compares the
optimized CPU implementation using matched inputs, reconstruction-quality
targets and worker counts, and preserves the initial measurements.
The earlier 1.49–2.31x speedups are against **deconwolf-rs**, not original C.
On the smaller CPU fixture (56×90×120 image, 5×7×9 PSF), the optimized
one-worker implementation matches C iteration throughput:

| Method | Blockflow ms/update | Original C ms/update |
| --- | ---: | ---: |
| SHB | 24.34 | 24.84 |
| RL | 25.59 | 26.99 |

These 2–5% differences are treated as parity. Eight-tile, four-worker SHB
retains a 14% iteration-cost penalty, while reaching the shared quality target
faster. All 61 sampled outputs remain bitwise identical to the initial
Blockflow implementation. See the
[current benchmark results](examples/deconvolution-ome-zarr/benchmark/README.md#current-optimized-cpu-implementation)
for five-run measurements, quality curves, cold/warm timing, memory scaling,
raw records and reproduction commands.

## PSF fitting from calibration beads

The [bead PSF-fitting example](examples/psf-fit-ome-zarr/README.md) detects and
fits isolated beads in an OME-Zarr calibration stack, reports per-bead quality
and rejection diagnostics, and exports both a measured PSF and a fitted
Gaussian PSF for the deconvolution example. Processing uses bounded fitting
windows and planned block execution. A prepared noisy fixture demonstrates the
complete workflow.

## Camera calibration, spectral unmixing and resampling

Three prepared OME-Zarr examples exercise reusable numerical operations:

- [Camera calibration](examples/camera-calibration/README.md): batched repeat
  statistics, per-pixel offset/gain/read-noise maps, and signed electron correction.
- [Spectral unmixing](examples/spectral-unmixing/README.md): pure-control spectrum
  calibration and QR-based NNLS, with conditioning, residual and validity maps.
- [Higher-order resampling](examples/higher-order-resampling/README.md): cubic,
  Lanczos-3 and correctly prefiltered cubic B-splines, with planned source
  footprints and physical voxel-center metadata.

## Whole-slide StarDist annotation example

[`examples/stardist-ome-zarr`](examples/stardist-ome-zarr) shows normal
out-of-core use on an OME-Zarr channel: attach the DAPI plane, price the real
StarDist phase with the planner, execute it, and write a multiscale label layer
plus an ID-linked measurement table. The result is discovered directly by
newvolim and preserves the cell IDs needed for later per-channel measurements.

## Whole-slide Cellpose annotation example

[`examples/cellpose-ome-zarr`](examples/cellpose-ome-zarr) runs the same normal
OME-Zarr reader, planner, executor, multiscale label writer, and linked table
flow with Cellpose. It supports CPU and an optional CUDA build and writes a
second annotation layer that newvolim discovers directly.

Volumetric fluorescence uses the axis-aware variants:
[`cellpose-3d-ome-zarr`](examples/cellpose-3d-ome-zarr),
[`stardist-3d-ome-zarr`](examples/stardist-3d-ome-zarr), and the separate
[`yolo-3d-ome-zarr`](examples/yolo-3d-ome-zarr) distillation, training, and
inference workflow. All commands in those examples use `cargo run --release`.

## Volume-EM neuron segmentation example

The [EM neuron segmentation example](examples/em-neuron-segmentation-ome-zarr/README.md)
builds watershed supervoxels, merges them with a region-graph multicut, and
publishes multiscale OME-Zarr labels with proofreading artifacts.

## Design notes

Details about the design are located in [`docs/design/`](docs/design) ; docs need cleaning

* [dimensions and modules](docs/design/dimensions-and-modules.md)
* [writing an op](docs/design/writing-an-op.md)
* [executing a run](docs/design/executing-a-run.md)
* [images and phases](docs/design/images-and-phases.md) 


## Testing

```
cargo test --release
cargo test --release --features gui,distributed,zarr,model-segment
```

Use release builds for local tests and examples. This keeps execution behavior
and performance measurements consistent with the documented benchmarks.

The suite that asserts is the suite that runs. The 39 `#[ignore]`d tests are
**measurements** — tables of nanoseconds per voxel, of resident bytes, of how
far repetitions moved — and they print rather than assert, because nothing in
this crate asserts on a duration. Run them deliberately, on a quiet machine:

```
cargo test --release -- --ignored --nocapture
```

The features CI does not cover are the ones a hosted runner cannot: `fftw`
wants a system `libfftw3` (Linux and macOS jobs install one; there is no
Windows job), and everything `*-cuda` wants a device.

## License

MIT (but note that the code is AI generated so no guarantees about provenance)
