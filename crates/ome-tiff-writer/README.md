# ome-tiff-writer

`zarr2tiff IN.ome.zarr OUT.ome.tif [--tile 512] [--split z:N] [--compression zstd|deflate] [--level N] [--threads N]`

Streams a multiscale OME-Zarr (axes t, c, z, y, x by name, T = 1, uint8 or uint16 — written as the same pixel type; e.g. an `assembly-render` output) into a tiled BigTIFF OME-TIFF.

- **Layout.** One IFD per (z, c) plane, XYCZT order. Tiles are `--tile` square (default 512). Compression is zstd
  (TIFF code 50000, as tifffile/libtiff) or deflate (8, the most widely readable).
- **Pyramid.** XY-only SubIFDs, one per zarr level: SubIFD k of plane z is the zarr level-k plane covering
  z, from the level's z scale relative to level 0 (`z >> k` for a z-halving pyramid, `z` for an XY-only one). Level-k
  tiles are written once and shared by offset across the planes that use them.
- **Sparse.** Every all-zero tile points at one shared compressed zero tile.
- **Parallel.** Per slab (one inner-chunk depth of z × one tile row of y), zarr chunks are decoded in parallel and tiles
  cut and compressed in parallel (rayon). A single writer appends the results in order, overlapped with the next slab
  through a bounded channel. Memory is about one slab (`z_chunk × tile × X × C × 2` bytes) plus compressed tiles.
- **OME-XML** (first IFD of each file):
  - physical sizes from the composed level-0 frame (dataset then multiscale `scale`/`translation`, looked up by type)
    in the axes' own units (`nm`, `µm`, ...), omitted when an axis declares no length unit; channel names (omero labels);
  - a provenance MapAnnotation (`ome-tiff-writer/provenance`): source zarr, origin, assembly and fusion;
  - when the zarr has `source_index`, a MapAnnotation `ome-tiff-writer/source_index` mapping each piece index to
    `piece=<id>;disk=<d>;source=<zarr>` (plus `channel`, the index of the `source_piece` channel).
- **Multi-file.** `--split z:N` writes `<stem>_z<start>.ome.tif` per N planes. Each file carries the full OME-XML with
  UUID'd `TiffData` for every file (the multi-file OME-TIFF convention), so any one file opens the whole series.

The zarr reader is `assembly_render::zarr`: zarr v3 with bytes, zstd, gzip, crc32c and `sharding_indexed`.
