# blockflow-ims

`blockflow-ims IN.ome.zarr OUT.ims [--time T] [--gzip 0-9] [--shuffle] [--unit-mb MB] [--hdf5-110] [--name NAME] [--quiet]`

Exports a volume to an **Imaris 5.5 `.ims`** file (HDF5) with a full resolution pyramid, in pure Rust
(`hdf5-pure-rust`, no libhdf5), chunk by chunk, so the volume may be larger than memory.

- **Input.** Any blockflow `RegionSource<T>` per channel (`T` = `u8`, `u16` or `f32`), through
  `write_ims(path, &sources, &metadata, &options)`. The command reads every channel of an OME-Zarr image's level 0
  (`OmeZarrExport`, Zarr v2/v3, sharded or not): spacing and origin from the composed level-0 transforms, converted
  to µm; channel names, colours and display windows from `omero`. A stitched assembly is exported the same way once
  `assembly-render` has written it as an OME-Zarr; a lazily composed assembly only needs a `RegionSource`.
- **File.** `DataSet/ResolutionLevel r/TimePoint 0/Channel c/{Data, Histogram}` with `ImageSizeX/Y/Z`,
  `HistogramMin/Max`; `DataSetInfo/{ImarisDataSet, Image, Channel c, Log, TimeInfo}`; a 256 × 256 RGBA MIP
  `Thumbnail`; root `ImarisDataSet`, `ImarisVersion` `5.5.0`, `DataSetDirectoryName`, `DataSetInfoDirectoryName`,
  `ThumbnailDirectoryName`, `NumberOfDataSets` (u32). Text attributes are character arrays (1-D, 1-byte NULLTERM
  strings) as Imaris writes them. `Data` is gzip (level 2 by default), padded with zeros to whole chunks. Only
  HDF5 1.8 structures are used (v2 superblock, v1 B-tree chunk indexes; layout message v3), as Bitplane's
  ImarisWriter does, so old Imaris versions can read it; `--hdf5-110` uses fixed-array indexes instead.
- **Pyramid.** Imaris' rule: halve (floor) each axis not under a tenth of the geometric mean of the other two, until a
  level holds ≤ 1 MiB. Mean of the 2×2×2 window, summed in f32 and truncated to the type (as ImarisWriter). Chunks
  are ~1 MiB, powers of two, chosen per level by ImarisWriter's cost rule (fewest chunks under the three orthogonal
  slices, then most cubic) and never below half the previous level's chunk.
- **Memory.** Level-0 chunks are visited in an order that nests every level's chunk footprint, so each coarser chunk
  completes from one contiguous run and at most one partial chunk per level and channel is held. Input is read in
  units of the largest footprint within `--unit-mb` (default 256 MiB, all channels), one unit ahead on a reader
  thread; chunks are compressed in parallel and written in order. Peak RSS on a 4.3 GB two-channel volume: 1.2 GB.
- **Coordinates.** `ExtMin = origin − spacing/2` (outer edge of voxel 0; OME `translation` is the voxel centre),
  `ExtMax = ExtMin + n·spacing`, in µm; index 0 = x.

`validate_ims.py OUT.ims [--zarr IN.ome.zarr] [--reader]` checks a file with h5py: structure and attribute types,
padding, histograms, every pyramid level against the 2× mean of the level above, level 0 against the zarr, and
(with `--reader`) reading through the independent `imaris_ims_file_reader` package.

Its own Cargo workspace: it depends on the sibling `hdf5-pure-rust` checkout by path, which blockflow's workspace
(and CI) must never resolve. Build with `cargo build --release --manifest-path crates/blockflow-ims/Cargo.toml`.
