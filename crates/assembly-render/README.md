# assembly-render

`assembly-render render MANIFEST.json --pitch UM --out X.ome.zarr [--region x0,y0,z0,x1,y1,z1] [--labels] [--source-channel] [--blend mean|feather] [--threads N] ...`

Renders an assembly of pieces into one sharded multiscale OME-Zarr 0.5. Each piece is a source OME-Zarr pyramid with a
rigid pose, disk stacking and a vertical-only flattening map, all described by an `assembly_render_manifest_v1`
(produced by the imaging repository's `disk_fit/assembly_manifest.py`). This is a standalone tool, not a blockflow
op/pipeline.

## Geometry

For an output voxel centre (X, Y, Z) in µm:

1. `q = M_p · (X, Y, Z, 1)` is the composed affine: canvas → piece flat frame (G_p), height in the disk → w (top face hi
   or lo), and the flattening map's rigid part.
2. `p = (q_x, q_y, q_z + off_p(q))`, where `off_p` is the tabulated inverse of the camera-z displacement (float32
   `.npy`, trilinear).
3. `source_um = anchor + 1000 p` is converted to a voxel index at the chosen source level using that level's
   scale/translation. The level is the coarsest with voxel ≤ 1.05 × pitch, or `--source-level`.

A piece contributes only:
- inside its clip box (tissue bbox ± 1 mm, as `organ_mosaic.py`);
- within its disk's rows, with height h ≤ T;
- inside its source array;
- and only where the sample is non-zero in some channel.

## Algorithm

- **Blocks.** Output blocks are one shard (default 64 × 256 × 256 voxels, every channel) at every level.
- **Octree.** A level-l block is computed from its eight level-(l−1) children, in parallel. It writes itself (its inner
  chunks zstd-compressed in parallel) and passes its 2× downsample up to its parent. So the pyramid is built in the
  same pass, and nothing is read back.
- **Leaf.** For each piece whose box meets the block:
  - map a 5³ lattice to find the source footprint;
  - gather that footprint from source chunks, read and decompressed in parallel through a striped, byte-bounded LRU
    cache;
  - sample all channels trilinearly per voxel, with z planes processed in parallel.
- **Fusion.**
  - `--blend feather` (default): weighted mean, weight 1 + distance in output voxels to the piece's clip/source box in
    XY (tile-stitching's `fuse.rs` weighting).
  - `--blend mean`: unweighted mean, as `ref3h_single.py`.
- **Piece index.**
  - `--source-channel` appends a uint16 channel `source_piece` holding the dominant (highest-weight) piece's index
    (0 = none).
  - `--labels` writes `labels/pieces` (uint8).
  - Both downsample by mode, never by mean.
  - `source_index` in the attrs (and in the labels' image-label properties) maps each index to its piece and source
    zarr.
- **Empty space.** Blocks no piece box meets are never visited. All-zero inner chunks are never stored.
- **Resume.** A journal (`--work DIR/journal.txt`) records written and empty nodes. Rerunning with identical
  arguments skips them. The output is built under `.tmp_<name>` and renamed when complete.
- **Metadata.** OME 0.5 TCZYX, µm scale and translation as the review layers (`organ_mosaic.py`):
  - level k: scale pitch·2^k, translation origin + pitch(2^k − 1)/2;
  - level shape ceil(n/2).

The zarr I/O is a small module of its own (`zarr`): v3, uint8/uint16, bytes/zstd/gzip/crc32c and `sharding_indexed`.
