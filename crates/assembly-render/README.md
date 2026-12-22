# assembly-render

`assembly-render render MANIFEST.json --pitch UM --out X.ome.zarr [--region x0,y0,z0,x1,y1,z1] [--labels] [--source-channel] [--blend mean|feather] [--intensity FILE] [--threads N] ...`

`assembly-render probe MANIFEST.json field_probe.json` (the per-piece map against the exporter's reference chain)

Renders an assembly of pieces into one sharded multiscale OME-Zarr 0.5. Each piece is a source OME-Zarr pyramid with a
rigid pose, disk stacking and a vertical-only flattening map, all described by an `assembly_render_manifest_v1`
(produced by the imaging repository's `disk_fit/assembly_manifest.py`). This is a standalone tool, not a blockflow
op/pipeline.

## Geometry

For an output voxel centre (X, Y, Z) in µm:

1. `q = M_p · (X, Y, Z, 1)` is the composed affine (a piece with a finishing field: see below): canvas → piece flat frame (G_p), height in the disk → w (top face hi
   or lo), and the flattening map's rigid part.
2. `p = (q_x, q_y, q_z + off_p(q))`, where `off_p` is the tabulated inverse of the camera-z displacement (float32
   `.npy`, trilinear).
3. `source_um = anchor + 1000 p` is converted to a voxel index at the chosen source level using that level's
   scale/translation. The level is the coarsest with voxel ≤ 1.05 × pitch, or `--source-level`.

### Finishing fields

A piece entry with a `field` (written when the exporter is given the finishing fields) replaces step 1 by the finish
frame's chain:

```text
L  = out_um_to_layer_um · (X, Y, Z, 1)     the piece's review-layer point (µm, frame layer_physical_um)
L' = L + D(L)                              D: the bspline_displacement_v1 document fields/<piece>.json, all its axes
                                           (ROZT's pull semantics; two-axis documents are constant in z, D_z = 0)
q  = layer_um_to_q_mm · (L', 1)            then steps 2-3 as without a field
```

`D` is evaluated from the format's published convention (uniform cubic B-spline, knot origin offset −1, controls
outside the grid zero, base grid plus levels summed; nested or `f64le/f32le_shuffle_zlib_base64` grids), pinned to
ROZT's evaluator by `tests/field_chain.rs` (same numbers as the imaging repository's `ulf_core::manifest` test). Each
document is read once per piece when the manifest is loaded; nothing is evaluated per tile beyond the per-voxel chain.
`assembly-render probe MANIFEST field_probe.json` compares the renderer's map with the exporter's reference chain
(`PieceChain::source_um`) at its probe points. Manifests without fields render exactly as before (byte-identical).

Mirrored pieces (final pose mirrored against the review layer) take the z flip of the finish frame the fields were
fitted in, encoded in `out_um_to_layer_um` by the exporter (`ulf_core::frames::MirrorFrame`). Under the `legacy`
mirror rule that frame places a mirrored piece `nrow − T/pitch` rows (40–120 µm) higher than a re-render of the
review layers in the final frame (organ_mosaic) and than the field-free chain; under the `thickness` rule they agree.
This is a known difference of legacy-frame results, not of the renderer.

A piece contributes only:
- inside its clip box (tissue bbox ± 1 mm, as `organ_mosaic.py`; z half-open on voxel centres);
- within its disk's gate, Z in [z_base, z_base + T] (also limited by the clip z);
- inside its source array;
- and only where the sample is non-zero in some channel.

## Disk stacking

The manifest decides where each disk sits in z (`gate.z_base_um`, `clip_um.z`). With `canvas.stacking = contiguous`
(the imaging exporter's default since manifest v2) disk d fills Z in [base_d, base_d + T_d) with base_d = sum of T
below, so consecutive disks abut: no empty row and no row rendered by both, at any pitch (tested at 7, 10, 13, 80 µm
on a synthetic assembly, `tests/stacking_intensity.rs`). `canvas.disk_z_um` gives the exact ranges; the output's
`whole_organ.disk_rows` are computed from it at the render pitch. Older `grid80` manifests (organ_mosaic.py review-layer
frame) leave a 42–119 µm empty layer above each disk; `canvas.z_shift_from_review_frame` maps that frame to the new one.

## Intensity correction

`--intensity FILE` (`assembly_intensity_v1`, written by the imaging repository's `disk_fit/intensity_fit.py`) corrects
every sample of a piece, per channel, before fusion: `out = offset + gain (raw − offset)`, clamped to [0, 65535]; a raw
0 (channel not acquired there) stays 0.
Piece ids and channel labels must match the manifest (unknown ids or labels are an error; pieces the file does not list
stay unchanged). The coverage test (all channels 0 = unacquired) uses the raw sample; `source_piece` and the labels are
untouched. The applied table, the file's sha256 and its provenance go into `assembly_render.intensity` in the attrs, and
the sha256 into the resume parameters.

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
