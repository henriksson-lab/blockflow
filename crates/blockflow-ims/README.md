# blockflow-ims

`blockflow-ims IN.ome.zarr OUT.ims [--time T[,T...]] [--start 'YYYY-MM-DD HH:MM:SS[.fff]'] [--interval S] [--gzip 0-9] [--shuffle] [--unit-mb MB] [--hdf5-110] [--name NAME] [--quiet]`

Exports a volume to an **Imaris 5.5 `.ims`** file (HDF5) with a full resolution pyramid, in pure Rust
(`hdf5-pure-rust`, no libhdf5), chunk by chunk, so the volume may be larger than memory.

- **Input.** Any blockflow `RegionSource<T>` per time point and channel (`T` = `u8`, `u16`, `u32` or `f32`, the
  format's four voxel types, all stored natively), through `write_ims_series(path, &sources[t][c], &metadata,
  &options)` (`write_ims` for one time point). The command reads every channel and time point of an OME-Zarr image's
  level 0 (`OmeZarrExport`, Zarr v2/v3, sharded or not): spacing and origin from the composed level-0 transforms,
  converted to µm; time spacing from the `t` axis scale and unit; channel names, colours and display windows from
  `omero`. `--time` selects time points, `--start` and `--interval` set the times. A stitched assembly is exported the same way once
  `assembly-render` has written it as an OME-Zarr; a lazily composed assembly only needs a `RegionSource`.
- **File.** `DataSet/ResolutionLevel r/TimePoint t/Channel c/{Data, Histogram, Histogram1024}` with
  `ImageSizeX/Y/Z`, `HistogramMin/Max(1024)`; `DataSetInfo/{ImarisDataSet, Image, Channel c, Log, TimeInfo}`;
  `DataSetTimes/{Time, TimeBegin}` with the types and conventions of Imaris-written files (ns `Birth`/`Death` after
  `TimeBegin`); a 256 × 256 RGBA MIP
  `Thumbnail`; root `ImarisDataSet`, `ImarisVersion` `5.5.0`, `DataSetDirectoryName`, `DataSetInfoDirectoryName`,
  `ThumbnailDirectoryName`, `NumberOfDataSets` (u32). Text attributes are character arrays (1-D, 1-byte NULLTERM
  strings) as Imaris writes them. `Data` is gzip (level 2 by default), padded with zeros to whole chunks. Only
  HDF5 1.8 structures are used (v2 superblock, v1 B-tree chunk indexes; layout message v3), as Bitplane's
  ImarisWriter does, so old Imaris versions can read it; `--hdf5-110` uses fixed-array indexes instead.
- **Pyramid.** Imaris' rule: halve (floor) each axis not under a tenth of the geometric mean of the other two, until a
  level holds ≤ 1 MiB, per time point. Mean of the 2×2×2 window, summed in f64 and truncated to the type.
- **Histograms.** Exact, per level, time point and channel: 256 and 1024 bins over `[min, max]`, bin
  `floor((v − min)·bins/(max − min))`, max in the last bin. u8/u16: the level's own range, one pass. u32/f32: the time
  point's level-0 range, from one extra min/max read. Chunks
  are ~1 MiB, powers of two, chosen per level by ImarisWriter's cost rule (fewest chunks under the three orthogonal
  slices, then most cubic) and never below half the previous level's chunk.
- **Memory.** Level-0 chunks are visited in an order that nests every level's chunk footprint, so each coarser chunk
  completes from one contiguous run and at most one partial chunk per level and channel is held. Input is read in
  units of the largest footprint within `--unit-mb` (default 256 MiB, all channels), one unit ahead on a reader
  thread; chunks are compressed in parallel and written in order. Peak RSS on a 4.3 GB two-channel volume: 1.2 GB.
- **Coordinates.** `ExtMin = origin − spacing/2` (outer edge of voxel 0; OME `translation` is the voxel centre),
  `ExtMax = ExtMin + n·spacing`, in µm; index 0 = x.

`Data` with `--gzip 0` has no filter at all. Object headers are written as libhdf5 writes them
(`ImsOptions::header_style`, default `HeaderStyle::libhdf5()`): ASCII link names, timestamps, attribute-info messages,
constant message flags, group links and attributes in the first header chunk, version-3 compound types, stored maximum
dimensions, incremental allocation for chunked datasets. **Attribute-info messages are required:** Imaris 11 (HDF5
2.0.0) refuses a file in which an object with attributes has none ("Unknown File Format"), although libhdf5 itself
reads it; a ladder bisection on 2026-12-10 isolated it, so it is always written and a test checks it.

**Compatibility ladder.** `examples/ims_ladder.rs` writes small rungs (64³ u8 raw, gzip, pyramid, u16 two-channel,
an OME-Zarr crop, time series, f32, u32) for stepping up one feature at a time in Imaris; `tools/ims_ladder_l0.py
IN.ims OUT.ims` re-writes a file's content through libhdf5 (h5py) the way ImarisWriter does, as a known-good twin.

`validate_ims.py OUT.ims [--zarr IN.ome.zarr] [--times T,...] [--reader]` checks a file with h5py: structure and
attribute types, TimeInfo against DataSetTimes, padding, both histograms recomputed exactly, every pyramid level
against the 2× mean of the level above, level 0 of every time point against the zarr, and (with `--reader`) reading
through the independent `imaris_ims_file_reader` package. `examples/time_series_demo.rs` writes a three-time-point
file from one OME-Zarr through the API.

Its own Cargo workspace: it depends on the sibling `hdf5-pure-rust` checkout by path, which blockflow's workspace
(and CI) must never resolve. Build with `cargo build --release --manifest-path crates/blockflow-ims/Cargo.toml`.
