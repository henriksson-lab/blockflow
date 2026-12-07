# EM neuron segmentation in OME-Zarr

This example segments dense volume-EM images using a membrane response,
seeded watershed supervoxels, and region-graph multicut. The pipeline also
supports random-forest scores and voxel-level label refinement. The
full-volume runner uses Blockflow phases for disk-backed image processing
and holds the region graph in memory.

From the Blockflow workspace, run the CPU pipeline on a uint16 OME-Zarr image:

```sh
cargo run --release -p blockflow-em-neuron-segmentation-ome-zarr -- \
  --zarr /path/to/volume.ome.zarr --out out/emseg --workers 8
```

The runner reads level 0. Use `--channel` and `--time` to select a plane of
a multichannel or time-series image. Use `--params path/to/params.json`
to override the built-in EM parameters, and `--work` to put intermediate
arrays on a fast local filesystem. Use a dedicated scratch directory for
`--work`. It is deleted after a successful run unless you pass `--keep-work`.

A full run writes `labels/<layer>` and `labels/<layer>-supervoxels` with
nearest-neighbor pyramids. The supervoxel layer includes the segment map and
region graph for proofreading. The label layers go in an OME-Zarr mirror
under `--out`, or in the input image with `--in-place`. Parameters and stage
timings go in `--out`. For CUDA refinement, add `--features gpu` to the
Cargo command and enable refinement in the parameters.

To compare the out-of-core and in-memory pipelines on a small crop, add
`--crop-start 0,0,0 --crop-shape 32,128,128 --validate`. The comparison
prints membrane differences and variation of information for the labels.
Crop runs keep arrays only when given `--keep-work`.

The same package provides the `emseg` binary for crop segmentation, QC,
metrics, synthetic data and forest training. Run it with
`cargo run --release -p blockflow-em-neuron-segmentation-ome-zarr --bin emseg -- --help`.
The `emseg-public` and `emseg-openorganelle` binaries prepare public
benchmark crops. Devendra-specific configs, ground truth and benchmark
results are in the imaging_devendra project.
