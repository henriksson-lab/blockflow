// SPDX-License-Identifier: MIT
//
// Original work for this crate (blockflow-ims). The file layout, the attribute conventions, the
// pyramid rule and the chunk-shape rule follow Bitplane's published Imaris 5.5
// file format description and the behaviour of its Apache-2.0 reference writer
// (ImarisWriter); no code was copied from it.

//! Streaming export of a volume to an **Imaris 5.5 (`.ims`)** file.
//!
//! An `.ims` file is HDF5. This module writes it with the pure-Rust
//! `hdf5-pure-rust` crate (no libhdf5), chunk by chunk, so a volume larger
//! than memory can be exported: the input is one [`RegionSource`] per time
//! point and channel ([`write_ims_series`]; any blockflow source, an OME-Zarr
//! image with or without a `t` axis through [`OmeZarrExport`]) and the peak
//! memory is a few read units plus one chunk per pyramid level, whatever the
//! volume size or number of time points. Voxels are `u8`, `u16`, `u32` or
//! `f32`, stored natively: the four types of the format.
//!
//! # What is written
//!
//! ```text
//! /                       ImarisDataSet, ImarisVersion "5.5.0", DataSetDirectoryName,
//!                         DataSetInfoDirectoryName, ThumbnailDirectoryName, NumberOfDataSets (u32 [1])
//! /DataSet/ResolutionLevel r/TimePoint t/Channel c/
//!                         ImageSizeX/Y/Z, HistogramMin/Max, HistogramMin1024/Max1024
//!     Data                [z, y, x] chunked + gzip, padded to whole chunks
//!     Histogram           u64 [256]
//!     Histogram1024       u64 [1024] (16- and 32-bit data)
//! /DataSetInfo/ImarisDataSet   Creator, NumberOfImages, Version
//! /DataSetInfo/Image           Description, ExtMin0-2, ExtMax0-2, Name, Noc, RecordingDate,
//!                              ResampleDimensionX/Y/Z, Unit "um", X, Y, Z
//! /DataSetInfo/Channel c       Color, ColorMode, ColorOpacity, ColorRange, Description,
//!                              GammaCorrection, Name
//! /DataSetInfo/Log             Entries "0"
//! /DataSetInfo/TimeInfo        DatasetTimePoints, FileTimePoints,
//!                              TimePoint1..N (YYYY-MM-DD HH:MM:SS.mmm)
//! /DataSetTimes/Time           {ID, Birth, Death, IDTimeBegin} i64 per time point, ns
//! /DataSetTimes/TimeBegin      {ID i64, ObjectTimeBegin char[256]}
//! /Thumbnail/Data              u8 [256, 1024]: 256 x 256 RGBA, maximum projection along z
//! ```
//!
//! Every attribute except `NumberOfDataSets` is text stored the way Imaris
//! stores it: a one-dimensional array of single-byte `H5T_C_S1` strings,
//! null-terminated padding, one element per character. The HDF5 objects use
//! only HDF5 1.8 formats (v2 superblock, v1 B-tree chunk indexes), which is
//! what Bitplane's writer produces with `H5Pset_libver_bounds(V18, V18)`; see
//! [`ImsOptions::hdf5_18_compatible`].
//!
//! # Pyramid and chunks
//!
//! Level 0 is the input. Each further level halves (floor) every axis whose
//! size is not under a tenth of the geometric mean of the other two, until a
//! level holds at most 1 MiB, or no axis may be halved; a voxel of level `r` is
//! the mean of the 2 x 2 x 2 (or 2 x 2, ...) voxels it covers in level `r - 1`,
//! summed in f64 and truncated to the element type (as Imaris' own writer
//! truncates; its f32 sum gives the same u8/u16 levels but is inexact for
//! large u32 values). Chunk shapes are
//! powers of two of about 1 MiB chosen per level by the reference writer's cost
//! rule (fewest chunks touched by the three orthogonal slices, then the most
//! cubic), and never less than half the previous level's chunk on a halved
//! axis, so every chunk of level `r` covers whole chunks of level `r - 1`.
//!
//! # Order and memory
//!
//! Level-0 chunks are visited in an order that nests the level-0 footprints of
//! every level's chunks, so each coarser chunk is completed by one contiguous
//! run of level-0 chunks and at most one partly filled chunk per level and
//! channel is held at any time. The input is read in **units**: the largest
//! level-`k` chunk footprint that fits [`ImsOptions::read_unit_bytes`]. Units
//! are read on a separate thread one ahead of the one being encoded; chunks are
//! compressed in parallel and written in order from one thread.
//!
//! # Histograms
//!
//! Every (level, time point, channel) has exact histograms: 256 and 1024
//! equal bins over `[HistogramMin, HistogramMax]`, value `v` in bin
//! `floor((v - min) * bins / (max - min))` with the maximum in the last bin
//! ([`histogram_bin`]). For u8 and u16 the range is that level's data range,
//! counted per value in one pass. For u32 and f32 a min/max pass over the time
//! point (one extra read) fixes the range to the time point's level-0 range,
//! which bounds every level; non-finite floats are not counted.
//!
//! # Time
//!
//! Time points are exported one after another; each one's chunk indexes are
//! written before the next is read. `TimeInfo/TimePoint{t+1}` is
//! `TimeBegin + Birth[t]` to the millisecond; `DataSetTimes` has the layout of
//! Imaris-written files: `Time` rows `{ID = t, Birth, Death = next Birth,
//! IDTimeBegin = 0}` in ns after `TimeBegin` (the last point lives as long as
//! the interval before it, 1 s for a single point), `TimeBegin` one row
//! `{0, "YYYY-MM-DD HH:MM:SS.fffffffff"}`. See [`ImsTimes`].
//!
//! # Coordinates
//!
//! Physical sizes are in micrometres. `ExtMin` is the outer edge of voxel 0:
//! with a voxel-centre origin `o` (OME-NGFF `translation`) and spacing `s`,
//! `ExtMin = o - s / 2` and `ExtMax = ExtMin + n s`. Index 0 is x, 1 is y, 2 is z.

// Index loops over parallel per-level / per-channel arrays read more plainly
// than zipped iterators here.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::time::Instant;

pub use hdf5_pure_rust::HeaderStyle;
use hdf5_pure_rust::{ChunkIndexChoice, ChunkedDatasetStream, H5Type, WritableFile};
use ndarray::{ArrayD, ArrayViewD};
use rayon::prelude::*;

use blockflow::error::{Error, Result};
use blockflow::region::{Region, RegionSource};

/// Bytes a level may hold before another level is added below it, and the
/// target size of one chunk: both 1 MiB, as in Imaris' own writer.
const LEVEL_AND_CHUNK_BYTES: usize = 1 << 20;
/// Bins of a stored histogram.
const HISTOGRAM_BINS: usize = 256;
/// Bins of the `Histogram1024` dataset (16- and 32-bit data).
const HISTOGRAM_BINS_1024: usize = 1024;
/// Width and height of the thumbnail.
const THUMBNAIL_SIZE: usize = 256;

fn h5(error: hdf5_pure_rust::Error) -> Error {
    Error::backend(format!("HDF5: {error}"))
}

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

/// A voxel type Imaris reads, and only those: `u8`, `u16`, `u32` and `f32`
/// (the HDF5 types `H5T_NATIVE_UCHAR`, `USHORT`, `UINT32`, `FLOAT` of the
/// format description, and the four types Bitplane's ImarisWriter maps to
/// HDF5). Imaris has no signed or 64-bit voxel type.
pub trait ImsElement:
    Copy + Default + Send + Sync + PartialOrd + H5Type + std::fmt::Debug + 'static
{
    /// `Some(n)` when the type has few enough values (`n`) to histogram by
    /// exact counts in one pass (u8, u16). Otherwise (u32, f32) a min/max
    /// pass over each time point fixes the histogram range first.
    const DISTINCT: Option<usize>;
    /// An integer type: histogram bins split the `max - min + 1` values.
    const INTEGER: bool;
    fn to_f64(self) -> f64;
    /// The mean of a pyramid window, converted as C++ `static_cast` does
    /// (truncation toward zero for integers).
    fn from_mean(mean: f64) -> Self;
    /// The exact-histogram index of an integer value.
    fn index(self) -> usize;
}

impl ImsElement for u8 {
    const DISTINCT: Option<usize> = Some(256);
    const INTEGER: bool = true;
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_mean(mean: f64) -> Self {
        mean as u8
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}

impl ImsElement for u16 {
    const DISTINCT: Option<usize> = Some(65536);
    const INTEGER: bool = true;
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_mean(mean: f64) -> Self {
        mean as u16
    }
    fn index(self) -> usize {
        usize::from(self)
    }
}

impl ImsElement for u32 {
    const DISTINCT: Option<usize> = None;
    const INTEGER: bool = true;
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_mean(mean: f64) -> Self {
        mean as u32
    }
    fn index(self) -> usize {
        0
    }
}

impl ImsElement for f32 {
    const DISTINCT: Option<usize> = None;
    const INTEGER: bool = false;
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_mean(mean: f64) -> Self {
        mean as f32
    }
    fn index(self) -> usize {
        0
    }
}

// ---------------------------------------------------------------------------
// Options and metadata
// ---------------------------------------------------------------------------

/// One channel's display metadata.
#[derive(Clone, Debug)]
pub struct ImsChannel {
    pub name: String,
    /// Base colour, red/green/blue in 0..=1.
    pub color: [f32; 3],
    /// Display range (`ColorRange`); the channel's data range when `None`.
    pub range: Option<(f64, f64)>,
    pub description: String,
}

impl ImsChannel {
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            color: [1.0, 1.0, 1.0],
            range: None,
            description: String::new(),
        }
    }
}

/// Default colours for `count` channels: white for one, otherwise green,
/// magenta, cyan, yellow, red, blue, repeating.
pub fn default_colors(count: usize) -> Vec<[f32; 3]> {
    if count == 1 {
        return vec![[1.0, 1.0, 1.0]];
    }
    const PALETTE: [[f32; 3]; 6] = [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    (0..count).map(|c| PALETTE[c % PALETTE.len()]).collect()
}

/// Physical frame and descriptive metadata of the exported image.
#[derive(Clone, Debug)]
pub struct ImsMetadata {
    /// Image name (`DataSetInfo/Image/Name`).
    pub name: String,
    pub description: String,
    /// Voxel spacing in micrometres, `[z, y, x]`.
    pub voxel_size_um: [f64; 3],
    /// Centre of voxel 0 in micrometres, `[z, y, x]` (OME-NGFF translation).
    pub origin_um: [f64; 3],
    /// One entry per channel, in source order.
    pub channels: Vec<ImsChannel>,
    /// Start of the series (`DataSetTimes/TimeBegin`, and `RecordingDate`
    /// when the first offset is 0), `YYYY-MM-DD HH:MM:SS[.fff]`; the export
    /// time when `None`.
    pub recording_date: Option<String>,
    /// Seconds from the start to each time point (one per time point,
    /// strictly increasing by at least 1 ms); `time_interval_s` apart from 0
    /// when `None`.
    pub time_offsets_s: Option<Vec<f64>>,
    /// Spacing of time points in seconds when `time_offsets_s` is `None`.
    pub time_interval_s: f64,
}

impl ImsMetadata {
    /// Unit spacing, origin 0, channels named `Channel c` in default colours.
    pub fn plain(channels: usize) -> Self {
        let colors = default_colors(channels);
        Self {
            name: String::from("image"),
            description: String::new(),
            voxel_size_um: [1.0; 3],
            origin_um: [0.0; 3],
            channels: (0..channels)
                .map(|c| ImsChannel {
                    color: colors[c],
                    ..ImsChannel::named(format!("Channel {c}"))
                })
                .collect(),
            recording_date: None,
            time_offsets_s: None,
            time_interval_s: 1.0,
        }
    }
}

/// Export settings.
#[derive(Clone, Debug)]
pub struct ImsOptions {
    /// Gzip level, 0-9 (Imaris' own writer defaults to 2); 0 writes the
    /// chunks uncompressed, with no filter (and no shuffle).
    pub gzip_level: u32,
    /// Byte-shuffle before gzip: better compression of 16- and 32-bit data;
    /// a standard HDF5 filter Imaris reads. Off by default, as in Imaris.
    pub shuffle: bool,
    /// Bytes of input read at once per unit (all channels together); two
    /// units are in memory at a time. At least one chunk is always read.
    pub read_unit_bytes: usize,
    /// Write only HDF5 1.8 structures (v1 B-tree chunk indexes), as Imaris'
    /// writer does, so every Imaris version can open the file. When false,
    /// chunk indexes are HDF5 1.10 fixed arrays.
    pub hdf5_18_compatible: bool,
    /// Object-header layout. The default, [`HeaderStyle::libhdf5`], writes
    /// headers as libhdf5 (and so Imaris and ImarisWriter) does: timestamps,
    /// attribute-info messages, constant message flags, each group's links
    /// and attributes in its first header chunk, version-3 compound types,
    /// stored maximum dimensions.
    ///
    /// `attr_info` is always written whatever this says: Imaris 11 (HDF5
    /// 2.0.0) rejects a file ("Unknown File Format", no thumbnail) when an
    /// object with attributes has no attribute-info message; the 2026-12-10
    /// bisection (`examples/ims_ladder.rs bisect`) showed it is the one
    /// option that matters. The others only match libhdf5 more closely.
    pub header_style: HeaderStyle,
    /// Override the resolution levels' sizes; testing only.
    pub max_levels: Option<usize>,
    /// Report progress to stderr.
    pub verbose: bool,
}

impl Default for ImsOptions {
    fn default() -> Self {
        Self {
            gzip_level: 2,
            shuffle: false,
            read_unit_bytes: 256 << 20,
            hdf5_18_compatible: true,
            header_style: HeaderStyle::libhdf5(),
            max_levels: None,
            verbose: false,
        }
    }
}

/// What an export wrote.
#[derive(Clone, Debug)]
pub struct ImsReport {
    /// `[z, y, x]` size of each resolution level.
    pub level_sizes: Vec<[usize; 3]>,
    /// `[z, y, x]` chunk shape of each resolution level.
    pub chunk_shapes: Vec<[usize; 3]>,
    /// Per channel: `(min, max)` of the level-0 data over all time points.
    pub ranges: Vec<(f64, f64)>,
    pub time_points: usize,
    /// Chunks written over all levels and channels.
    pub chunks: usize,
    /// Bytes of the finished file.
    pub file_bytes: u64,
    pub seconds: f64,
}

// ---------------------------------------------------------------------------
// Pyramid and chunk geometry (sizes are [x, y, z] in this section)
// ---------------------------------------------------------------------------

/// Level sizes, `[x, y, z]`: halve (floor) every axis that is not under a
/// tenth of the geometric mean of the other two, while the level holds more
/// than `max_voxels` voxels.
pub fn pyramid_sizes(size: [usize; 3], max_voxels: usize) -> Vec<[usize; 3]> {
    let mut out = vec![size];
    let mut s = size.map(|v| v as u128);
    while s[0] * s[1] * s[2] > max_voxels as u128 {
        let reduce = [
            s[0] > 1 && (10 * s[0]) * (10 * s[0]) > s[1] * s[2],
            s[1] > 1 && (10 * s[1]) * (10 * s[1]) > s[0] * s[2],
            s[2] > 1 && (10 * s[2]) * (10 * s[2]) > s[0] * s[1],
        ];
        if !reduce.iter().any(|&r| r) {
            break;
        }
        for axis in 0..3 {
            if reduce[axis] {
                s[axis] /= 2;
            }
        }
        out.push(s.map(|v| v as usize));
    }
    out
}

/// A power-of-two chunk shape `[x, y, z]` of `block_elements` voxels (a time
/// factor absorbs the rest, as in the reference rule) for an image of `size`,
/// no smaller than `min` per axis. Candidates: square in x/y with z > 2 for a
/// volume; x/y within a factor 4 and z = 1 for a plane. Ranked by the chunks
/// three orthogonal slices touch, then surface area, then memory waste; the
/// best one wasting at most 2x memory wins when the first wastes more.
pub fn chunk_shape(block_elements: usize, size: [usize; 3], min: [usize; 3]) -> [usize; 3] {
    let block = 1usize << (usize::BITS - 1 - block_elements.max(1).leading_zeros());
    let total = (size[0] * size[1] * size[2]) as f64;
    // (slice cost, geometry cost, memory cost, shape)
    let mut candidates: Vec<(f64, f64, f64, [usize; 3])> = Vec::new();
    let mut bx = 1;
    while bx <= block {
        let mut by = 1;
        while by * bx <= block {
            let mut bz = 1;
            while bz * by * bx <= block {
                let bt = block / (bx * by * bz);
                let shape_ok = if size[2] > 1 {
                    bx == by && bz > 2
                } else {
                    bx <= 4 * by && by <= 4 * bx && bz == 1
                };
                if shape_ok && bx >= min[0] && by >= min[1] && bz >= min[2] {
                    let n = [
                        size[0].div_ceil(bx) as f64,
                        size[1].div_ceil(by) as f64,
                        size[2].div_ceil(bz) as f64,
                    ];
                    let slice = 1.0 + n[0] * n[1] + n[0] * n[2] + n[1] * n[2] - n[0] - n[1] - n[2];
                    let geometry = (bx * by + bx * bz + by * bz) as f64;
                    let memory =
                        n[0] * bx as f64 * n[1] * by as f64 * n[2] * bz as f64 * bt as f64 / total;
                    candidates.push((slice, geometry, memory, [bx, by, bz]));
                }
                bz *= 2;
            }
            by *= 2;
        }
        bx *= 2;
    }
    let chosen = if candidates.is_empty() {
        // No candidate meets the minimum: split the block evenly instead.
        let log = block.trailing_zeros() as usize;
        let lz = log / 3;
        let ly = (log - lz) / 2;
        [1 << (log - lz - ly), 1 << ly, 1 << lz]
    } else {
        candidates.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.total_cmp(&b.2))
        });
        let best = candidates[0];
        if best.2 > 2.0 {
            candidates
                .iter()
                .find(|c| c.2 <= 2.0)
                .copied()
                .unwrap_or(best)
                .3
        } else {
            best.3
        }
    };
    // The minimum is load-bearing for the streaming order; keep it even when
    // the fallback ignored it.
    [0, 1, 2].map(|a| chosen[a].max(min[a].next_power_of_two()))
}

/// The pyramid: per level its `[z, y, x]` size and chunk shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImsLayout {
    pub sizes: Vec<[usize; 3]>,
    pub chunks: Vec<[usize; 3]>,
}

impl ImsLayout {
    /// The layout Imaris' writer would choose for a `[z, y, x]` volume of
    /// `element_bytes`-byte voxels.
    pub fn new(size_zyx: [usize; 3], element_bytes: usize, max_levels: Option<usize>) -> Self {
        let elements = LEVEL_AND_CHUNK_BYTES / element_bytes;
        let mut sizes_xyz = pyramid_sizes([size_zyx[2], size_zyx[1], size_zyx[0]], elements);
        if let Some(max) = max_levels {
            sizes_xyz.truncate(max.max(1));
        }
        let mut chunks_xyz: Vec<[usize; 3]> = Vec::with_capacity(sizes_xyz.len());
        for (level, size) in sizes_xyz.iter().enumerate() {
            let min = if level == 0 {
                [1, 1, 1]
            } else {
                let prev = sizes_xyz[level - 1];
                let prev_chunk = chunks_xyz[level - 1];
                [0, 1, 2].map(|a| {
                    if prev[a] / 2 == size[a] && prev[a] != size[a] {
                        (prev_chunk[a] / 2).max(1)
                    } else {
                        prev_chunk[a]
                    }
                })
            };
            chunks_xyz.push(chunk_shape(elements, *size, min));
        }
        Self {
            sizes: sizes_xyz.iter().map(|s| [s[2], s[1], s[0]]).collect(),
            chunks: chunks_xyz.iter().map(|c| [c[2], c[1], c[0]]).collect(),
        }
    }

    pub fn levels(&self) -> usize {
        self.sizes.len()
    }

    /// Per level and axis, 2 when the axis is halved going from level
    /// `r - 1` to `r`, else 1 (level 0: all 1).
    fn steps(&self) -> Vec<[usize; 3]> {
        (0..self.levels())
            .map(|r| {
                if r == 0 {
                    [1; 3]
                } else {
                    [0, 1, 2].map(|a| {
                        if self.sizes[r][a] == self.sizes[r - 1][a] {
                            1
                        } else {
                            2
                        }
                    })
                }
            })
            .collect()
    }

    /// Per level, the level-0 extent of one chunk (chunk x cumulative step).
    fn footprints(&self) -> Vec<[usize; 3]> {
        let steps = self.steps();
        let mut factor = [1usize; 3];
        (0..self.levels())
            .map(|r| {
                for a in 0..3 {
                    factor[a] *= steps[r][a];
                }
                [0, 1, 2].map(|a| self.chunks[r][a] * factor[a])
            })
            .collect()
    }

    /// `[z, y, x]` shape of level `r`'s stored dataset: whole chunks.
    pub fn padded(&self, r: usize) -> [usize; 3] {
        [0, 1, 2].map(|a| self.sizes[r][a].div_ceil(self.chunks[r][a]) * self.chunks[r][a])
    }
}

// ---------------------------------------------------------------------------
// Histograms
// ---------------------------------------------------------------------------

/// Bin of `v` among `bins` equal bins over the closed range `[lo, hi]`:
/// `floor((v - lo) * bins / (hi - lo))`, the maximum folded into the last
/// bin, so the first bin holds `lo` and the last `hi` (as the format asks).
/// Integers are binned in exact integer arithmetic, floats in f64. A full
/// u8 range `[0, 255]` with 256 bins puts each value in its own bin.
pub fn histogram_bin(v: f64, lo: f64, hi: f64, bins: usize, integer: bool) -> usize {
    if hi <= lo {
        return 0;
    }
    let bin = if integer {
        let (v, lo, hi) = (v as u128, lo as u128, hi as u128);
        ((v - lo) * bins as u128 / (hi - lo)) as usize
    } else {
        ((v - lo) / (hi - lo) * bins as f64) as usize
    };
    bin.min(bins - 1)
}

/// One (level, time point, channel) histogram, exact in both cases.
#[derive(Clone, Debug)]
enum Histogram {
    /// Counts per value (u8, u16); the range is the data's own.
    Exact(Vec<u64>),
    /// Counts in 256 and 1024 bins over a range fixed beforehand (u32, f32:
    /// the time point's level-0 range, which bounds every level). Non-finite
    /// floats are not counted.
    Ranged {
        lo: f64,
        hi: f64,
        integer: bool,
        bins: Vec<u64>,
        bins1024: Vec<u64>,
    },
}

/// A finished histogram: `(min, max)` and its 256- and 1024-bin counts.
struct HistogramOut {
    min: f64,
    max: f64,
    bins: Vec<u64>,
    bins1024: Vec<u64>,
}

impl Histogram {
    /// `range` is used by the ranged kind only.
    fn new<T: ImsElement>(range: (f64, f64)) -> Self {
        match T::DISTINCT {
            Some(n) => Histogram::Exact(vec![0; n]),
            None => Histogram::Ranged {
                lo: range.0,
                hi: range.1,
                integer: T::INTEGER,
                bins: vec![0; HISTOGRAM_BINS],
                bins1024: vec![0; HISTOGRAM_BINS_1024],
            },
        }
    }

    fn add<T: ImsElement>(&mut self, values: impl Iterator<Item = T>) {
        match self {
            Histogram::Exact(counts) => {
                for v in values {
                    counts[v.index()] += 1;
                }
            }
            Histogram::Ranged {
                lo,
                hi,
                integer,
                bins,
                bins1024,
            } => {
                for v in values {
                    let v = v.to_f64();
                    if v.is_finite() {
                        bins[histogram_bin(v, *lo, *hi, HISTOGRAM_BINS, *integer)] += 1;
                        bins1024[histogram_bin(v, *lo, *hi, HISTOGRAM_BINS_1024, *integer)] += 1;
                    }
                }
            }
        }
    }

    fn merge(&mut self, other: &Histogram) {
        match (self, other) {
            (Histogram::Exact(a), Histogram::Exact(b)) => {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
            }
            (
                Histogram::Ranged { bins, bins1024, .. },
                Histogram::Ranged {
                    bins: b,
                    bins1024: b1024,
                    ..
                },
            ) => {
                for (x, y) in bins.iter_mut().zip(b) {
                    *x += y;
                }
                for (x, y) in bins1024.iter_mut().zip(b1024) {
                    *x += y;
                }
            }
            _ => unreachable!("histograms of one channel share a kind"),
        }
    }

    /// An empty histogram finishes as `(0, 0, zeros)`.
    fn finish(&self) -> HistogramOut {
        match self {
            Histogram::Exact(counts) => {
                let mut out = HistogramOut {
                    min: 0.0,
                    max: 0.0,
                    bins: vec![0; HISTOGRAM_BINS],
                    bins1024: vec![0; HISTOGRAM_BINS_1024],
                };
                let Some(first) = counts.iter().position(|&c| c > 0) else {
                    return out;
                };
                let last = counts.iter().rposition(|&c| c > 0).unwrap_or(first);
                out.min = first as f64;
                out.max = last as f64;
                for (v, &c) in counts.iter().enumerate().take(last + 1).skip(first) {
                    out.bins[histogram_bin(v as f64, out.min, out.max, HISTOGRAM_BINS, true)] += c;
                    out.bins1024
                        [histogram_bin(v as f64, out.min, out.max, HISTOGRAM_BINS_1024, true)] += c;
                }
                out
            }
            Histogram::Ranged {
                lo,
                hi,
                bins,
                bins1024,
                ..
            } => {
                let empty = lo > hi;
                HistogramOut {
                    min: if empty { 0.0 } else { *lo },
                    max: if empty { 0.0 } else { *hi },
                    bins: bins.clone(),
                    bins1024: bins1024.clone(),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Small array helpers ([z, y, x], C order)
// ---------------------------------------------------------------------------

fn volume(shape: [usize; 3]) -> usize {
    shape[0] * shape[1] * shape[2]
}

/// Copy the `shape` box at `from` of `src` (shape `src_shape`) to `to` in
/// `dst` (shape `dst_shape`).
fn copy_box<T: Copy>(
    src: &[T],
    src_shape: [usize; 3],
    from: [usize; 3],
    dst: &mut [T],
    dst_shape: [usize; 3],
    to: [usize; 3],
    shape: [usize; 3],
) {
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            let s = ((from[0] + z) * src_shape[1] + from[1] + y) * src_shape[2] + from[2];
            let d = ((to[0] + z) * dst_shape[1] + to[1] + y) * dst_shape[2] + to[2];
            dst[d..d + shape[2]].copy_from_slice(&src[s..s + shape[2]]);
        }
    }
}

/// Mean-downsample `src` (shape `src_shape`) by `step` per axis into a
/// `shape` result; window `i` covers source voxels `i * step .. (i + 1) * step`.
fn downsample<T: ImsElement>(
    src: &[T],
    src_shape: [usize; 3],
    step: [usize; 3],
    shape: [usize; 3],
) -> Vec<T> {
    let mut out = vec![T::default(); volume(shape)];
    let norm = (step[0] * step[1] * step[2]) as f64;
    let plane = (shape[1] * shape[2]).max(1);
    out.par_chunks_mut(plane).enumerate().for_each(|(z, out)| {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                // Summed in f64: exact for every u8/u16/u32 window (Imaris'
                // writer sums in f32, which gives the same u8/u16 levels but
                // loses u32 precision above 2^24).
                let mut sum = 0.0f64;
                for dz in 0..step[0] {
                    for dy in 0..step[1] {
                        let row = ((z * step[0] + dz) * src_shape[1] + y * step[1] + dy)
                            * src_shape[2]
                            + x * step[2];
                        for dx in 0..step[2] {
                            sum += src[row + dx].to_f64();
                        }
                    }
                }
                out[y * shape[2] + x] = T::from_mean(sum / norm);
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// The streaming writer
// ---------------------------------------------------------------------------

/// A finished chunk with its valid (unpadded) voxels.
struct Block<T> {
    level: usize,
    channel: usize,
    /// Origin in level coordinates, `[z, y, x]`.
    origin: [usize; 3],
    /// Valid extent, `[z, y, x]`.
    shape: [usize; 3],
    data: Vec<T>,
}

/// A level-`r` chunk being filled from level `r - 1` blocks.
struct Accumulator<T> {
    /// Level `r - 1` origin of the parent box.
    box_origin: [usize; 3],
    /// Level `r - 1` extent of the parent box within level `r - 1`.
    box_shape: [usize; 3],
    data: Vec<T>,
    filled: usize,
    /// The level-`r` chunk: origin and valid extent.
    origin: [usize; 3],
    shape: [usize; 3],
}

struct Cascade<T> {
    layout: ImsLayout,
    steps: Vec<[usize; 3]>,
    /// Per level (index r >= 1) and channel: open accumulators by chunk index.
    open: Vec<Vec<HashMap<[usize; 3], Accumulator<T>>>>,
    max_open: usize,
}

impl<T: ImsElement> Cascade<T> {
    fn new(layout: &ImsLayout, channels: usize) -> Self {
        Self {
            steps: layout.steps(),
            open: (0..layout.levels())
                .map(|_| (0..channels).map(|_| HashMap::new()).collect())
                .collect(),
            layout: layout.clone(),
            max_open: 0,
        }
    }

    /// Feed a finished block of level `block.level`; every block of a coarser
    /// level it completes (recursively) is appended to `done`.
    fn push(&mut self, block: &Block<T>, done: &mut Vec<Block<T>>) {
        let r = block.level + 1;
        if r >= self.layout.levels() {
            return;
        }
        let step = self.steps[r];
        let chunk = self.layout.chunks[r];
        let size = self.layout.sizes[r];
        let prev_size = self.layout.sizes[r - 1];
        let index = [0, 1, 2].map(|a| block.origin[a] / (chunk[a] * step[a]));
        let origin = [0, 1, 2].map(|a| index[a] * chunk[a]);
        if (0..3).any(|a| origin[a] >= size[a]) {
            // Only feeds voxels an odd-sized level drops.
            return;
        }
        let open = &mut self.open[r][block.channel];
        let acc = open.entry(index).or_insert_with(|| {
            let box_origin = [0, 1, 2].map(|a| origin[a] * step[a]);
            let box_shape =
                [0, 1, 2].map(|a| (chunk[a] * step[a]).min(prev_size[a] - box_origin[a]));
            Accumulator {
                box_origin,
                box_shape,
                data: vec![T::default(); volume(box_shape)],
                filled: 0,
                origin,
                shape: [0, 1, 2].map(|a| chunk[a].min(size[a] - origin[a])),
            }
        });
        let to = [0, 1, 2].map(|a| block.origin[a] - acc.box_origin[a]);
        copy_box(
            &block.data,
            block.shape,
            [0; 3],
            &mut acc.data,
            acc.box_shape,
            to,
            block.shape,
        );
        acc.filled += volume(block.shape);
        let open_now: usize = self.open.iter().flatten().map(HashMap::len).sum();
        self.max_open = self.max_open.max(open_now);
        let open = &mut self.open[r][block.channel];
        if open[&index].filled < volume(open[&index].box_shape) {
            return;
        }
        let acc = open.remove(&index).expect("present");
        let data = downsample(&acc.data, acc.box_shape, step, acc.shape);
        let finished = Block {
            level: r,
            channel: block.channel,
            origin: acc.origin,
            shape: acc.shape,
            data,
        };
        self.push(&finished, done);
        done.push(finished);
    }

    fn unfinished(&self) -> usize {
        self.open.iter().flatten().map(HashMap::len).sum()
    }
}

/// An encoded chunk ready to be written.
struct Encoded {
    level: usize,
    channel: usize,
    origin: [usize; 3],
    payload: Vec<u8>,
    histogram: Histogram,
}

/// Encode a block: pad to the level's chunk with zeros, histogram the valid
/// voxels, compress.
fn encode<T: ImsElement>(
    block: &Block<T>,
    layout: &ImsLayout,
    streams: &[Vec<ChunkedDatasetStream>],
    ranges: &[(f64, f64)],
) -> Result<Encoded> {
    let chunk = layout.chunks[block.level];
    let mut histogram = Histogram::new::<T>(ranges[block.channel]);
    histogram.add(block.data.iter().copied());
    let payload = if block.shape == chunk {
        streams[block.level][block.channel].encode_chunk(&block.data)
    } else {
        let mut padded = vec![T::default(); volume(chunk)];
        copy_box(
            &block.data,
            block.shape,
            [0; 3],
            &mut padded,
            chunk,
            [0; 3],
            block.shape,
        );
        streams[block.level][block.channel].encode_chunk(&padded)
    }
    .map_err(h5)?;
    Ok(Encoded {
        level: block.level,
        channel: block.channel,
        origin: block.origin,
        payload,
        histogram,
    })
}

/// The level-0 chunk origins of one read unit, `[z, y, x]`, in streaming
/// order; and the units themselves in order.
fn ordered_units(layout: &ImsLayout, unit_level: usize) -> Vec<([usize; 3], Vec<[usize; 3]>)> {
    let footprints = layout.footprints();
    let size = layout.sizes[0];
    let c0 = layout.chunks[0];
    let counts = [0, 1, 2].map(|a| size[a].div_ceil(c0[a]));
    let mut origins = Vec::with_capacity(counts[0] * counts[1] * counts[2]);
    for z in 0..counts[0] {
        for y in 0..counts[1] {
            for x in 0..counts[2] {
                origins.push([z * c0[0], y * c0[1], x * c0[2]]);
            }
        }
    }
    let key = |p: &[usize; 3]| -> Vec<[usize; 3]> {
        (0..layout.levels())
            .rev()
            .map(|r| [0, 1, 2].map(|a| p[a] / footprints[r][a]))
            .collect()
    };
    origins.sort_by_cached_key(key);
    let unit = footprints[unit_level];
    let mut units: Vec<([usize; 3], Vec<[usize; 3]>)> = Vec::new();
    for p in origins {
        let u = [0, 1, 2].map(|a| p[a] / unit[a] * unit[a]);
        match units.last_mut() {
            Some((last, members)) if *last == u => members.push(p),
            _ => units.push((u, vec![p])),
        }
    }
    units
}

/// Format like C++ `std::fixed << std::setprecision(digits)`.
fn fixed(value: f64, digits: usize) -> String {
    format!("{value:.digits$}")
}

const NS_PER_DAY: i64 = 86_400_000_000_000;

/// `YYYY-MM-DD HH:MM:SS.fff` (with `digits` fraction digits, truncated) of
/// `ns` nanoseconds since 1970-01-01 00:00:00 (no time zone, as Imaris).
pub fn format_datetime(ns: i64, digits: usize) -> String {
    let (days, rem) = (ns.div_euclid(NS_PER_DAY), ns.rem_euclid(NS_PER_DAY));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let secs = rem / 1_000_000_000;
    let mut out = format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    );
    if digits > 0 {
        let frac = format!("{:09}", rem % 1_000_000_000);
        out.push('.');
        out.push_str(&frac[..digits.min(9)]);
    }
    out
}

/// Nanoseconds since 1970-01-01 of `YYYY-MM-DD HH:MM:SS[.fraction]` (a `T`
/// in place of the space is accepted).
pub fn parse_datetime(text: &str) -> Result<i64> {
    let bad = || {
        Error::invalid(format!(
            "not a date-time YYYY-MM-DD HH:MM:SS[.fff]: {text:?}"
        ))
    };
    let text = text.trim();
    let (date, time) = text.split_once([' ', 'T']).ok_or_else(bad)?;
    let d: Vec<i64> = date
        .split('-')
        .map(|v| v.parse().map_err(|_| bad()))
        .collect::<Result<_>>()?;
    let (hms, frac) = time.split_once('.').unwrap_or((time, ""));
    let t: Vec<i64> = hms
        .split(':')
        .map(|v| v.parse().map_err(|_| bad()))
        .collect::<Result<_>>()?;
    if d.len() != 3 || t.len() != 3 || frac.len() > 9 || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let (year, month, day) = (d[0], d[1], d[2]);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || t[0] > 23 || t[1] > 59 || t[2] > 60
    {
        return Err(bad());
    }
    // Days from civil (Howard Hinnant's algorithm).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let frac_ns = if frac.is_empty() {
        0
    } else {
        format!("{frac:0<9}").parse::<i64>().map_err(|_| bad())?
    };
    Ok(days * NS_PER_DAY + ((t[0] * 60 + t[1]) * 60 + t[2]) * 1_000_000_000 + frac_ns)
}

/// `YYYY-MM-DD HH:MM:SS.000` of the current UTC time.
#[cfg(test)]
fn now_string() -> String {
    format_datetime(now_ns() / 1_000_000_000 * 1_000_000_000, 3)
}

fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// The time points of an export: `TimeBegin` and each point's offset from
/// it, in nanoseconds; the strings Imaris stores.
#[derive(Clone, Debug, PartialEq)]
pub struct ImsTimes {
    /// `DataSetTimes/TimeBegin`, ns since 1970.
    pub begin_ns: i64,
    /// `Birth` of each time point: ns after `begin_ns`, strictly increasing.
    pub birth_ns: Vec<i64>,
    /// `Death` of each time point: the next point's birth; the last lives as
    /// long as the interval before it (one second for a single point).
    pub death_ns: Vec<i64>,
}

impl ImsTimes {
    /// Times for `count` points from the metadata: offsets or interval,
    /// starting at `recording_date` (the export time when absent).
    pub fn from_metadata(metadata: &ImsMetadata, count: usize) -> Result<Self> {
        let begin_ns = match &metadata.recording_date {
            Some(text) => parse_datetime(text)?,
            None => now_ns() / 1_000_000 * 1_000_000,
        };
        let offsets: Vec<f64> = match &metadata.time_offsets_s {
            Some(offsets) => {
                if offsets.len() != count {
                    return Err(Error::invalid(format!(
                        "{} time offsets for {count} time points",
                        offsets.len()
                    )));
                }
                offsets.clone()
            }
            None => (0..count)
                .map(|t| t as f64 * metadata.time_interval_s)
                .collect(),
        };
        let birth_ns: Vec<i64> = offsets.iter().map(|s| (s * 1e9).round() as i64).collect();
        for t in 1..count {
            // TimePoint strings have millisecond resolution and must increase.
            if (begin_ns + birth_ns[t]) / 1_000_000 <= (begin_ns + birth_ns[t - 1]) / 1_000_000 {
                return Err(Error::invalid(format!(
                    "time points must be at least 1 ms apart and increasing; offsets {offsets:?} s"
                )));
            }
        }
        if offsets.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("time offsets must be finite"));
        }
        let last_duration = if count > 1 {
            birth_ns[count - 1] - birth_ns[count - 2]
        } else {
            1_000_000_000
        };
        let death_ns = (0..count)
            .map(|t| {
                birth_ns
                    .get(t + 1)
                    .copied()
                    .unwrap_or(birth_ns[t] + last_duration)
            })
            .collect();
        Ok(Self {
            begin_ns,
            birth_ns,
            death_ns,
        })
    }

    /// `TimeInfo/TimePoint{t+1}`: begin + birth, to the millisecond.
    pub fn time_point(&self, t: usize) -> String {
        format_datetime(self.begin_ns + self.birth_ns[t], 3)
    }
}

fn read_unit<T: ImsElement>(
    sources: &[&dyn RegionSource<T>],
    region: &Region,
) -> Result<Vec<ArrayD<T>>> {
    sources
        .par_iter()
        .map(|source| {
            let array = source.read_region(region)?;
            if array.shape() != region.shape.as_slice() {
                return Err(Error::ShapeMismatch {
                    expected: region.shape.clone(),
                    got: array.shape().to_vec(),
                });
            }
            Ok(if array.is_standard_layout() {
                array
            } else {
                array.as_standard_layout().into_owned()
            })
        })
        .collect()
}

/// Export `sources` (one per channel, `[z, y, x]`, equal shapes) as a single
/// time point; see [`write_ims_series`].
pub fn write_ims<T: ImsElement>(
    path: &Path,
    sources: &[&dyn RegionSource<T>],
    metadata: &ImsMetadata,
    options: &ImsOptions,
) -> Result<ImsReport> {
    write_ims_series(path, &[sources.to_vec()], metadata, options)
}

/// Per-channel `(min, max)` of the finite values of one time point: the
/// histogram range of u32 and f32 data, read in the export's units.
fn value_ranges<T: ImsElement>(
    sources: &[&dyn RegionSource<T>],
    regions: &[Region],
) -> Result<Vec<(f64, f64)>> {
    let mut ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); sources.len()];
    for region in regions {
        let arrays = read_unit(sources, region)?;
        let found: Vec<(f64, f64)> = arrays
            .par_iter()
            .map(|array| {
                let data = array.as_slice().expect("standard layout");
                data.par_chunks(1 << 16)
                    .map(|part| {
                        part.iter()
                            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                                let v = v.to_f64();
                                if v.is_finite() {
                                    (lo.min(v), hi.max(v))
                                } else {
                                    (lo, hi)
                                }
                            })
                    })
                    .reduce(
                        || (f64::INFINITY, f64::NEG_INFINITY),
                        |a, b| (a.0.min(b.0), a.1.max(b.1)),
                    )
            })
            .collect();
        for (range, f) in ranges.iter_mut().zip(found) {
            *range = (range.0.min(f.0), range.1.max(f.1));
        }
    }
    Ok(ranges)
}

/// Export a time series to an Imaris 5.5 file at `path` (overwritten):
/// `sources[t][c]` is channel `c` of time point `t`, every one `[z, y, x]` of
/// one shape. Time points are exported one after the other; nothing of a
/// time point is held once it is written, so memory does not grow with the
/// number of time points. Times come from `metadata` (see [`ImsTimes`]).
pub fn write_ims_series<T: ImsElement>(
    path: &Path,
    sources: &[Vec<&dyn RegionSource<T>>],
    metadata: &ImsMetadata,
    options: &ImsOptions,
) -> Result<ImsReport> {
    let started = Instant::now();
    let time_points = sources.len();
    if time_points == 0 || sources[0].is_empty() {
        return Err(Error::invalid(
            "an Imaris export needs at least one time point and one channel",
        ));
    }
    let channels = sources[0].len();
    if metadata.channels.len() != channels {
        return Err(Error::invalid(format!(
            "{} channel descriptions for {channels} sources",
            metadata.channels.len(),
        )));
    }
    if options.gzip_level > 9 {
        return Err(Error::invalid("gzip level must be 0-9"));
    }
    let shape = sources[0][0].shape().to_vec();
    if shape.len() != 3 || shape.contains(&0) {
        return Err(Error::invalid(format!(
            "an Imaris export needs non-empty [z, y, x] sources, got {shape:?}"
        )));
    }
    for (t, row) in sources.iter().enumerate() {
        if row.len() != channels {
            return Err(Error::invalid(format!(
                "time point {t} has {} channels, time point 0 has {channels}",
                row.len()
            )));
        }
        for source in row {
            if source.shape() != shape.as_slice() {
                return Err(Error::invalid(format!(
                    "source shapes differ: {:?} at time point {t} and {shape:?}",
                    source.shape()
                )));
            }
        }
    }
    let times = ImsTimes::from_metadata(metadata, time_points)?;
    let size = [shape[0], shape[1], shape[2]];
    let element_bytes = std::mem::size_of::<T>();
    let layout = ImsLayout::new(size, element_bytes, options.max_levels);
    let levels = layout.levels();

    // The read unit: the largest level footprint within the byte budget.
    let footprints = layout.footprints();
    let mut unit_level = 0;
    for (r, fp) in footprints.iter().enumerate() {
        let clipped = [0, 1, 2].map(|a| fp[a].min(size[a]));
        if volume(clipped) * element_bytes * channels <= options.read_unit_bytes {
            unit_level = r;
        }
    }
    let units = ordered_units(&layout, unit_level);
    let c0 = layout.chunks[0];
    let unit_regions: Vec<Region> = units
        .iter()
        .map(|(_, members)| {
            let lo = members
                .iter()
                .fold([usize::MAX; 3], |m, p| [0, 1, 2].map(|a| m[a].min(p[a])));
            let hi = members.iter().fold([0usize; 3], |m, p| {
                [0, 1, 2].map(|a| m[a].max((p[a] + c0[a]).min(size[a])))
            });
            Region::new(&lo, &[hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]])
        })
        .collect();

    // Imaris needs attribute-info messages (see `ImsOptions::header_style`).
    let style = HeaderStyle {
        attr_info: true,
        ..options.header_style
    };
    let mut file = WritableFile::create_with_style(path, style).map_err(h5)?;
    let index = if options.hdf5_18_compatible {
        ChunkIndexChoice::BTreeV1
    } else {
        ChunkIndexChoice::Auto
    };
    let channel_group = |r: usize, t: usize, c: usize| {
        format!("/DataSet/ResolutionLevel {r}/TimePoint {t}/Channel {c}")
    };
    let top = levels - 1;
    let top_size = layout.sizes[top];
    // Thumbnail: the first time point's top level, projected along z.
    let mut mips: Vec<Vec<f64>> =
        vec![vec![f64::NEG_INFINITY; top_size[1] * top_size[2]]; channels];
    // Display ranges: level 0 over all time points.
    let mut ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); channels];
    let mut chunks_written = 0usize;
    let total_units = units.len() * time_points;
    // Seconds waiting for reads, cutting blocks + pyramid, encoding, writing.
    let mut timing = [0.0f64; 4];
    let mut max_open = 0usize;

    for t in 0..time_points {
        let row: &[&dyn RegionSource<T>] = &sources[t];
        // u32 / f32: a min/max pass fixes this time point's histogram range.
        let hist_ranges = if T::DISTINCT.is_none() {
            let clock = Instant::now();
            let found = value_ranges(row, &unit_regions)?;
            timing[0] += clock.elapsed().as_secs_f64();
            found
        } else {
            vec![(0.0, 0.0); channels]
        };
        let mut streams: Vec<Vec<ChunkedDatasetStream>> = Vec::with_capacity(levels);
        for r in 0..levels {
            let padded = layout.padded(r).map(|v| v as u64);
            let chunk = layout.chunks[r].map(|v| v as u64);
            let mut level_streams = Vec::with_capacity(channels);
            for c in 0..channels {
                file.create_groups(&channel_group(r, t, c)).map_err(h5)?;
                let mut stream = ChunkedDatasetStream::new::<T>(
                    &channel_group(r, t, c),
                    "Data",
                    &padded,
                    &chunk,
                )
                .map_err(h5)?
                .chunk_index(index);
                // Level 0 means no filter at all (as ImarisWriter writes
                // uncompressed data), not a deflate filter that stores.
                if options.gzip_level > 0 {
                    if options.shuffle {
                        stream = stream.shuffle();
                    }
                    stream = stream.deflate(options.gzip_level);
                }
                level_streams.push(stream);
            }
            streams.push(level_streams);
        }
        let mut histograms: Vec<Vec<Histogram>> = (0..levels)
            .map(|_| {
                (0..channels)
                    .map(|c| Histogram::new::<T>(hist_ranges[c]))
                    .collect()
            })
            .collect();
        // One cascade per channel, so channels build their pyramids in parallel.
        let mut cascades: Vec<Cascade<T>> = (0..channels)
            .map(|_| Cascade::<T>::new(&layout, channels))
            .collect();

        // Reads run one unit ahead on their own thread.
        let result: Result<()> = std::thread::scope(|scope| {
            let (sender, receiver) = sync_channel::<Result<Vec<ArrayD<T>>>>(1);
            let regions = &unit_regions;
            scope.spawn(move || {
                for region in regions {
                    if sender.send(read_unit(row, region)).is_err() {
                        return;
                    }
                }
            });
            for (unit_index, ((_, members), region)) in units.iter().zip(&unit_regions).enumerate()
            {
                let mut clock = Instant::now();
                let mut lap = |slot: usize, clock: &mut Instant| {
                    timing[slot] += clock.elapsed().as_secs_f64();
                    *clock = Instant::now();
                };
                let arrays = receiver
                    .recv()
                    .map_err(|_| Error::backend("the reader thread stopped"))??;
                lap(0, &mut clock);
                let unit_start = [region.start[0], region.start[1], region.start[2]];
                let unit_shape = [region.shape[0], region.shape[1], region.shape[2]];
                // Level-0 blocks of this unit, channel-major within each origin.
                let blocks: Vec<Block<T>> = members
                    .iter()
                    .flat_map(|&origin| (0..channels).map(move |c| (origin, c)))
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|(origin, c)| {
                        let shape = [0, 1, 2].map(|a| c0[a].min(size[a] - origin[a]));
                        let mut data = vec![T::default(); volume(shape)];
                        let src = arrays[c].as_slice().expect("standard layout");
                        copy_box(
                            src,
                            unit_shape,
                            [0, 1, 2].map(|a| origin[a] - unit_start[a]),
                            &mut data,
                            shape,
                            [0; 3],
                            shape,
                        );
                        Block {
                            level: 0,
                            channel: c,
                            origin,
                            shape,
                            data,
                        }
                    })
                    .collect();
                drop(arrays);
                // Coarser blocks these complete, in order.
                let finished: Vec<Block<T>> = cascades
                    .par_iter_mut()
                    .enumerate()
                    .flat_map_iter(|(c, cascade)| {
                        let mut done = Vec::new();
                        for block in blocks.iter().filter(|b| b.channel == c) {
                            cascade.push(block, &mut done);
                        }
                        done
                    })
                    .collect();
                if t == 0 {
                    let tops = finished
                        .iter()
                        .chain(blocks.iter())
                        .filter(|b| b.level == top);
                    for block in tops {
                        let mip = &mut mips[block.channel];
                        for z in 0..block.shape[0] {
                            for y in 0..block.shape[1] {
                                for x in 0..block.shape[2] {
                                    let v = block.data
                                        [(z * block.shape[1] + y) * block.shape[2] + x]
                                        .to_f64();
                                    let at =
                                        (block.origin[1] + y) * top_size[2] + block.origin[2] + x;
                                    if v > mip[at] {
                                        mip[at] = v;
                                    }
                                }
                            }
                        }
                    }
                }
                lap(1, &mut clock);
                let encoded: Vec<Encoded> = blocks
                    .par_iter()
                    .chain(finished.par_iter())
                    .map(|block| encode(block, &layout, &streams, &hist_ranges))
                    .collect::<Result<_>>()?;
                drop(blocks);
                drop(finished);
                lap(2, &mut clock);
                for e in encoded {
                    streams[e.level][e.channel]
                        .write_encoded_chunk(&mut file, &e.origin.map(|v| v as u64), &e.payload)
                        .map_err(h5)?;
                    histograms[e.level][e.channel].merge(&e.histogram);
                    chunks_written += 1;
                }
                lap(3, &mut clock);
                if options.verbose {
                    let elapsed = started.elapsed().as_secs_f64();
                    let done = t * units.len() + unit_index + 1;
                    eprintln!(
                        "ims: time point {}/{time_points}, unit {}/{}, {chunks_written} chunks, \
                         {elapsed:.1} s, eta {:.0} s",
                        t + 1,
                        unit_index + 1,
                        units.len(),
                        elapsed / done as f64 * (total_units - done) as f64
                    );
                }
            }
            Ok(())
        });
        result?;
        let unfinished: usize = cascades.iter().map(Cascade::unfinished).sum();
        max_open = max_open.max(cascades.iter().map(|c| c.max_open).sum());
        if unfinished != 0 {
            return Err(Error::backend(format!(
                "internal: {unfinished} pyramid chunks of time point {t} were left incomplete"
            )));
        }
        // This time point's chunk indexes, sizes and histograms.
        for (r, level_streams) in streams.into_iter().enumerate() {
            for (c, stream) in level_streams.into_iter().enumerate() {
                let expected = [0, 1, 2]
                    .map(|a| layout.sizes[r][a].div_ceil(layout.chunks[r][a]))
                    .iter()
                    .product::<usize>();
                if stream.chunks_written() != expected {
                    return Err(Error::backend(format!(
                        "internal: level {r} time point {t} channel {c} has {} of {expected} chunks",
                        stream.chunks_written()
                    )));
                }
                stream.finish(&mut file).map_err(h5)?;
            }
        }
        for r in 0..levels {
            for c in 0..channels {
                let out = histograms[r][c].finish();
                if r == 0 && out.min <= out.max && out.bins.iter().any(|&n| n > 0) {
                    ranges[c] = (ranges[c].0.min(out.min), ranges[c].1.max(out.max));
                }
                let mut group = file.group(&channel_group(r, t, c)).map_err(h5)?;
                let s = layout.sizes[r];
                for (name, value) in [
                    ("ImageSizeX", s[2].to_string()),
                    ("ImageSizeY", s[1].to_string()),
                    ("ImageSizeZ", s[0].to_string()),
                    ("HistogramMin", fixed(out.min, 3)),
                    ("HistogramMax", fixed(out.max, 3)),
                ] {
                    group.add_char_array_attr(name, &value).map_err(h5)?;
                }
                group
                    .new_dataset_builder("Histogram")
                    .shape(&[HISTOGRAM_BINS as u64])
                    .write::<u64>(&out.bins)
                    .map_err(h5)?;
                // The format asks for a 1024-bin histogram beside the
                // 256-bin one for 16-bit data; ImarisWriter writes it for
                // every type but 8-bit, and so does this.
                if element_bytes > 1 {
                    group
                        .add_char_array_attr("HistogramMin1024", &fixed(out.min, 3))
                        .map_err(h5)?;
                    group
                        .add_char_array_attr("HistogramMax1024", &fixed(out.max, 3))
                        .map_err(h5)?;
                    group
                        .new_dataset_builder("Histogram1024")
                        .shape(&[HISTOGRAM_BINS_1024 as u64])
                        .write::<u64>(&out.bins1024)
                        .map_err(h5)?;
                }
            }
        }
        if options.verbose {
            eprintln!(
                "ims: time point {}/{time_points} written at {:.1} s",
                t + 1,
                started.elapsed().as_secs_f64()
            );
        }
    }
    for range in ranges.iter_mut() {
        if range.0 > range.1 {
            *range = (0.0, 0.0);
        }
    }
    if options.verbose {
        eprintln!(
            "ims: at most {max_open} partial pyramid chunks were open at once; seconds reading \
             (incl. range passes) {:.1}, cutting + pyramid {:.1}, compressing {:.1}, writing {:.1}",
            timing[0], timing[1], timing[2], timing[3]
        );
    }

    write_info(&mut file, metadata, &layout, &ranges, &times)?;
    write_times(&mut file, &times)?;
    write_thumbnail(&mut file, metadata, &ranges, &mips, top_size)?;

    file.add_char_array_attr("ImarisDataSet", "ImarisDataSet")
        .map_err(h5)?;
    file.add_char_array_attr("ImarisVersion", "5.5.0")
        .map_err(h5)?;
    file.add_char_array_attr("DataSetInfoDirectoryName", "DataSetInfo")
        .map_err(h5)?;
    file.add_char_array_attr("ThumbnailDirectoryName", "Thumbnail")
        .map_err(h5)?;
    file.add_char_array_attr("DataSetDirectoryName", "DataSet")
        .map_err(h5)?;
    file.add_attr_array::<u32>("NumberOfDataSets", &[1])
        .map_err(h5)?;
    file.flush().map_err(h5)?;
    drop(file);
    if options.verbose {
        eprintln!(
            "ims: file closed at {:.1} s",
            started.elapsed().as_secs_f64()
        );
    }

    Ok(ImsReport {
        level_sizes: layout.sizes.clone(),
        chunk_shapes: layout.chunks.clone(),
        ranges,
        time_points,
        chunks: chunks_written,
        file_bytes: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// `DataSetTimes` as Imaris writes it: `Time` = compound `{ID, Birth,
/// Death, IDTimeBegin}` (all i64; Birth/Death in ns after `TimeBegin`), one
/// row per time point, and `TimeBegin` = compound `{ID i64, ObjectTimeBegin
/// 256-byte NULLTERM string}` with one row `{0, "YYYY-MM-DD HH:MM:SS.fffffffff"}`.
fn write_times(file: &mut WritableFile, times: &ImsTimes) -> Result<()> {
    use hdf5_pure_rust::engine::writer::{CompoundFieldSpec, DtypeSpec};
    let field = |name: &str, offset: u32, dtype: DtypeSpec| CompoundFieldSpec {
        name: name.to_string(),
        offset,
        dtype,
    };
    let time_type = DtypeSpec::Compound {
        size: 32,
        fields: vec![
            field("ID", 0, DtypeSpec::I64),
            field("Birth", 8, DtypeSpec::I64),
            field("Death", 16, DtypeSpec::I64),
            field("IDTimeBegin", 24, DtypeSpec::I64),
        ],
    };
    let mut rows = Vec::with_capacity(32 * times.birth_ns.len());
    for t in 0..times.birth_ns.len() {
        for v in [t as i64, times.birth_ns[t], times.death_ns[t], 0] {
            rows.extend_from_slice(&v.to_le_bytes());
        }
    }
    let begin_type = DtypeSpec::Compound {
        size: 8 + 256,
        fields: vec![
            field("ID", 0, DtypeSpec::I64),
            field(
                "ObjectTimeBegin",
                8,
                DtypeSpec::FixedAsciiString {
                    len: 256,
                    padding: 0,
                },
            ),
        ],
    };
    let mut begin = vec![0u8; 8 + 256];
    let text = format_datetime(times.begin_ns, 9);
    begin[8..8 + text.len()].copy_from_slice(text.as_bytes());
    let mut group = file.create_groups("/DataSetTimes").map_err(h5)?;
    group
        .new_dataset_builder("Time")
        .shape(&[times.birth_ns.len() as u64])
        .write_raw_with_dtype(time_type, &rows)
        .map_err(h5)?;
    let mut group = file.group("/DataSetTimes").map_err(h5)?;
    group
        .new_dataset_builder("TimeBegin")
        .shape(&[1])
        .write_raw_with_dtype(begin_type, &begin)
        .map_err(h5)?;
    Ok(())
}

fn nonempty(value: &str, fallback: &str) -> String {
    if value.is_empty() {
        fallback.to_string()
    } else {
        value.to_string()
    }
}

fn write_info(
    file: &mut WritableFile,
    metadata: &ImsMetadata,
    layout: &ImsLayout,
    ranges: &[(f64, f64)],
    times: &ImsTimes,
) -> Result<()> {
    let date = times.time_point(0);
    let size = layout.sizes[0];
    let sections: Vec<(String, Vec<(String, String)>)> = {
        let mut out = Vec::new();
        out.push((
            String::from("ImarisDataSet"),
            vec![
                ("Creator".into(), "blockflow-ims".into()),
                ("NumberOfImages".into(), "1".into()),
                ("Version".into(), env!("CARGO_PKG_VERSION").into()),
            ],
        ));
        let mut image = vec![
            (
                "Description".into(),
                nonempty(&metadata.description, "(description not specified)"),
            ),
            (
                "Name".into(),
                nonempty(&metadata.name, "(name not specified)"),
            ),
            ("Noc".into(), metadata.channels.len().to_string()),
            ("RecordingDate".into(), date.clone()),
            ("ResampleDimensionX".into(), "true".into()),
            ("ResampleDimensionY".into(), "true".into()),
            ("ResampleDimensionZ".into(), "true".into()),
            ("Unit".into(), "um".into()),
            ("X".into(), size[2].to_string()),
            ("Y".into(), size[1].to_string()),
            ("Z".into(), size[0].to_string()),
        ];
        for (index, axis) in [(0usize, 2usize), (1, 1), (2, 0)] {
            let lo = metadata.origin_um[axis] - 0.5 * metadata.voxel_size_um[axis];
            let hi = lo + size[axis] as f64 * metadata.voxel_size_um[axis];
            image.push((format!("ExtMin{index}"), fixed(lo, 9)));
            image.push((format!("ExtMax{index}"), fixed(hi, 9)));
        }
        out.push((String::from("Image"), image));
        for (c, channel) in metadata.channels.iter().enumerate() {
            let (lo, hi) = channel.range.unwrap_or(ranges[c]);
            out.push((
                format!("Channel {c}"),
                vec![
                    (
                        "Color".into(),
                        channel.color.map(|v| fixed(f64::from(v), 3)).join(" "),
                    ),
                    ("ColorMode".into(), "BaseColor".into()),
                    ("ColorOpacity".into(), fixed(1.0, 3)),
                    (
                        "ColorRange".into(),
                        format!("{} {}", fixed(lo, 3), fixed(hi, 3)),
                    ),
                    (
                        "Description".into(),
                        nonempty(&channel.description, "(description not specified)"),
                    ),
                    ("GammaCorrection".into(), fixed(1.0, 3)),
                    (
                        "Name".into(),
                        nonempty(&channel.name, "(name not specified)"),
                    ),
                ],
            ));
        }
        out.push((String::from("Log"), vec![("Entries".into(), "0".into())]));
        // `DatasetTimePoints` is what Imaris and ImarisWriter write (the
        // format description's `DataSetTimePoints` is not written by either).
        let count = times.birth_ns.len().to_string();
        let mut time_info = vec![
            ("DatasetTimePoints".to_string(), count.clone()),
            ("FileTimePoints".to_string(), count),
        ];
        for t in 0..times.birth_ns.len() {
            time_info.push((format!("TimePoint{}", t + 1), times.time_point(t)));
        }
        out.push((String::from("TimeInfo"), time_info));
        out
    };
    for (section, attrs) in sections {
        // `/` in a section name is encoded as in Imaris' writer.
        let name = section.replace('%', "%p").replace('/', "%s");
        let mut group = file
            .create_groups(&format!("/DataSetInfo/{name}"))
            .map_err(h5)?;
        for (key, value) in attrs {
            group.add_char_array_attr(&key, &value).map_err(h5)?;
        }
    }
    Ok(())
}

/// A 256 x 256 RGBA maximum projection of the coarsest level, channels in
/// their colours over their display ranges, summed and clamped; the image is
/// fitted into the square keeping its aspect ratio.
fn write_thumbnail(
    file: &mut WritableFile,
    metadata: &ImsMetadata,
    ranges: &[(f64, f64)],
    mips: &[Vec<f64>],
    top_size: [usize; 3],
) -> Result<()> {
    let n = THUMBNAIL_SIZE;
    let (h, w) = (top_size[1], top_size[2]);
    let scale = (n as f64 / h.max(w) as f64).min(f64::MAX);
    let (th, tw) = (
        ((h as f64 * scale).round() as usize).clamp(1, n),
        ((w as f64 * scale).round() as usize).clamp(1, n),
    );
    let (oy, ox) = ((n - th) / 2, (n - tw) / 2);
    let mut rgba = vec![0u8; n * n * 4];
    for ty in 0..th {
        for tx in 0..tw {
            let sy = (ty * h / th).min(h - 1);
            let sx = (tx * w / tw).min(w - 1);
            let mut rgb = [0f64; 3];
            for (c, channel) in metadata.channels.iter().enumerate() {
                let (lo, hi) = channel.range.unwrap_or(ranges[c]);
                let v = mips[c][sy * w + sx];
                let t = if hi > lo && v.is_finite() {
                    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for k in 0..3 {
                    rgb[k] += t * f64::from(channel.color[k]);
                }
            }
            let at = ((oy + ty) * n + ox + tx) * 4;
            for k in 0..3 {
                rgba[at + k] = (rgb[k].min(1.0) * 255.0).round() as u8;
            }
            rgba[at + 3] = 255;
        }
    }
    let mut group = file.create_groups("/Thumbnail").map_err(h5)?;
    group
        .new_dataset_builder("Data")
        .shape(&[n as u64, (n * 4) as u64])
        .write::<u8>(&rgba)
        .map_err(h5)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// In-memory sources (tests, small volumes)
// ---------------------------------------------------------------------------

/// A borrowed in-memory `[z, y, x]` volume as a [`RegionSource`].
pub struct ArraySource<'a, T> {
    view: ArrayViewD<'a, T>,
    shape: Vec<usize>,
}

impl<'a, T> ArraySource<'a, T> {
    pub fn new(view: ArrayViewD<'a, T>) -> Self {
        let shape = view.shape().to_vec();
        Self { view, shape }
    }
}

impl<T: Clone + Send + Sync> RegionSource<T> for ArraySource<'_, T> {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn read_region(&self, region: &Region) -> Result<ArrayD<T>> {
        region.check_within(&self.shape, "ArraySource")?;
        let view = self.view.slice_each_axis(|axis| {
            let a = axis.axis.index();
            ndarray::Slice::from(region.start[a]..region.start[a] + region.shape[a])
        });
        Ok(view.to_owned())
    }
}

// ---------------------------------------------------------------------------
// OME-Zarr input
// ---------------------------------------------------------------------------

#[cfg(feature = "zarr")]
mod ome {
    use super::*;
    use blockflow::dtype::Dtype;
    use blockflow::ome_zarr::OmeVolumePyramid;
    use blockflow::voxels::VoxelElement;
    use blockflow::zarr_env::AttachedImage;
    use std::path::PathBuf;

    /// One channel of an OME-Zarr image's level 0 as a [`RegionSource`].
    pub struct OmeZarrChannel<T> {
        image: AttachedImage,
        shape: Vec<usize>,
        element: std::marker::PhantomData<fn() -> T>,
    }

    impl<T: VoxelElement + Clone> RegionSource<T> for OmeZarrChannel<T> {
        fn shape(&self) -> &[usize] {
            &self.shape
        }

        fn read_region(&self, region: &Region) -> Result<ArrayD<T>> {
            let voxels = self.image.read_region(
                [region.start[0], region.start[1], region.start[2]],
                [region.shape[0], region.shape[1], region.shape[2]],
            )?;
            Ok(voxels.view::<T>()?.to_owned().into_dyn())
        }

        fn describe(&self) -> String {
            format!("OME-Zarr channel {:?}", self.shape)
        }
    }

    /// An OME-Zarr image opened for export: its level-0 channels, element
    /// type and Imaris metadata (spacing and origin in µm, channel names,
    /// colours and display windows from `omero` when present).
    pub struct OmeZarrExport {
        pub root: PathBuf,
        pub dtype: Dtype,
        pub shape: [usize; 3],
        pub metadata: ImsMetadata,
        /// The image's time point indices exported, in order.
        pub times: Vec<usize>,
        /// `[time][channel]`.
        images: Vec<Vec<AttachedImage>>,
    }

    fn hex_color(hex: &str) -> Option<[f32; 3]> {
        let hex = hex.trim_start_matches('#');
        if hex.len() < 6 {
            return None;
        }
        let byte = |i: usize| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok();
        Some([
            f32::from(byte(0)?) / 255.0,
            f32::from(byte(2)?) / 255.0,
            f32::from(byte(4)?) / 255.0,
        ])
    }

    /// The `omero` block of an image group's attributes, Zarr v3 or v2.
    fn omero(root: &Path) -> Option<serde_json::Value> {
        let read = |name: &str| -> Option<serde_json::Value> {
            serde_json::from_str(&std::fs::read_to_string(root.join(name)).ok()?).ok()
        };
        if let Some(v3) = read("zarr.json") {
            let attrs = &v3["attributes"];
            for candidate in [&attrs["ome"]["omero"], &attrs["omero"]] {
                if candidate.is_object() {
                    return Some(candidate.clone());
                }
            }
        }
        read(".zattrs").and_then(|v2| v2.get("omero").cloned())
    }

    /// Seconds per unit of an OME-NGFF time axis unit.
    pub fn seconds_per_unit(unit: &str) -> Option<f64> {
        Some(match unit.trim() {
            "second" | "s" => 1.0,
            "millisecond" | "ms" => 1e-3,
            "microsecond" | "us" | "µs" => 1e-6,
            "nanosecond" | "ns" => 1e-9,
            "minute" | "min" => 60.0,
            "hour" | "h" => 3600.0,
            "day" | "d" => 86400.0,
            _ => return None,
        })
    }

    impl OmeZarrExport {
        /// Open time point `time` of the image at `root`, every channel.
        pub fn open(root: impl Into<PathBuf>, time: usize) -> Result<Self> {
            Self::open_times(root, Some(vec![time]))
        }

        /// Open every time point of the image at `root` (one when it has no
        /// `t` axis), every channel.
        pub fn open_series(root: impl Into<PathBuf>) -> Result<Self> {
            Self::open_times(root, None)
        }

        /// Open the listed time points (all when `None`), every channel.
        /// Time point spacing comes from the `t` axis scale and unit (a
        /// missing unit is read as seconds; no `t` scale gives 1 s).
        pub fn open_times(root: impl Into<PathBuf>, times: Option<Vec<usize>>) -> Result<Self> {
            let root = root.into();
            let probe = OmeVolumePyramid::open(
                root.clone(),
                0,
                times
                    .as_ref()
                    .map_or(0, |t| t.first().copied().unwrap_or(0)),
            )?;
            let image = probe.image();
            let axis_of = |name: &str| {
                image
                    .axes()
                    .iter()
                    .position(|axis| axis.name.eq_ignore_ascii_case(name))
            };
            let dataset0 = &image.datasets()[0];
            let channel_count = axis_of("c").map(|a| dataset0.shape[a]).unwrap_or(1);
            let time_axis = axis_of("t");
            let time_count = time_axis.map(|a| dataset0.shape[a]).unwrap_or(1);
            let times = times.unwrap_or_else(|| (0..time_count).collect());
            if times.is_empty() {
                return Err(Error::invalid("no time points selected"));
            }
            if let Some(&bad) = times.iter().find(|&&t| t >= time_count) {
                return Err(Error::invalid(format!(
                    "time point {bad} requested, the image has {time_count}"
                )));
            }
            let interval_s = match time_axis {
                Some(a) => {
                    let unit = image.axes()[a].unit.as_deref().unwrap_or("second");
                    let per_unit = seconds_per_unit(unit).ok_or_else(|| {
                        Error::invalid(format!("time axis unit {unit:?} is not a time unit"))
                    })?;
                    let scale = dataset0.scale.get(a).copied().unwrap_or(1.0);
                    if scale > 0.0 {
                        scale * per_unit
                    } else {
                        1.0
                    }
                }
                None => 1.0,
            };
            let level = &probe.levels()[0];
            // A level without length units is taken to be in micrometres.
            let voxel_size_um = level.scale_um().unwrap_or(level.scale);
            let factor = [0, 1, 2].map(|a| voxel_size_um[a] / level.scale[a]);
            let origin_um = [0, 1, 2].map(|a| level.translation[a] * factor[a]);
            let image_root = probe.image_root().to_path_buf();
            let mut images = Vec::with_capacity(times.len());
            let mut dtype = None;
            for &t in &times {
                let mut row = Vec::with_capacity(channel_count);
                for c in 0..channel_count {
                    let pyramid = OmeVolumePyramid::open(root.clone(), c, t)?;
                    let attached = pyramid.attached_level(0)?;
                    let (d, _) = attached.metadata()?;
                    if dtype.is_some_and(|known| known != d) {
                        return Err(Error::invalid("channels differ in element type"));
                    }
                    dtype = Some(d);
                    row.push(attached);
                }
                images.push(row);
            }
            let omero = omero(&image_root);
            let colors = default_colors(channel_count);
            let channels = (0..channel_count)
                .map(|c| {
                    let entry = omero
                        .as_ref()
                        .and_then(|o| o["channels"].get(c).cloned())
                        .unwrap_or(serde_json::Value::Null);
                    let name = entry["label"]
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("Channel {c}"));
                    let color = entry["color"]
                        .as_str()
                        .and_then(hex_color)
                        .unwrap_or(colors[c]);
                    let window = &entry["window"];
                    let range = match (window["start"].as_f64(), window["end"].as_f64()) {
                        (Some(lo), Some(hi)) if hi > lo => Some((lo, hi)),
                        _ => None,
                    };
                    ImsChannel {
                        name,
                        color,
                        range,
                        description: String::new(),
                    }
                })
                .collect();
            let name = image
                .multiscale()
                .get("name")
                .and_then(|n| n.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    image_root
                        .file_name()
                        .map(|n| {
                            n.to_string_lossy()
                                .trim_end_matches(".zarr")
                                .trim_end_matches(".ome")
                                .to_string()
                        })
                        .unwrap_or_else(|| String::from("image"))
                });
            let t0 = times[0] as f64;
            Ok(Self {
                root: image_root,
                dtype: dtype.unwrap_or(Dtype::U16),
                shape: level.shape,
                metadata: ImsMetadata {
                    name,
                    description: format!("exported from {}", root.display()),
                    voxel_size_um,
                    origin_um,
                    channels,
                    recording_date: None,
                    time_offsets_s: Some(
                        times
                            .iter()
                            .map(|&t| (t as f64 - t0) * interval_s)
                            .collect(),
                    ),
                    time_interval_s: interval_s,
                },
                times,
                images,
            })
        }

        /// Sources of one time point (index into [`Self::times`]), one per
        /// channel.
        pub fn channels<T: VoxelElement + Clone>(&self, time: usize) -> Vec<OmeZarrChannel<T>> {
            self.images[time]
                .iter()
                .map(|image| OmeZarrChannel {
                    image: image.clone(),
                    shape: self.shape.to_vec(),
                    element: std::marker::PhantomData,
                })
                .collect()
        }

        /// Export to `path` with this image's metadata (as edited by the
        /// caller). Imaris stores u8, u16, u32 and f32 voxels; other element
        /// types are refused.
        pub fn write(&self, path: &Path, options: &ImsOptions) -> Result<ImsReport> {
            fn go<T: ImsElement + VoxelElement>(
                this: &OmeZarrExport,
                path: &Path,
                options: &ImsOptions,
            ) -> Result<ImsReport> {
                let channels: Vec<Vec<OmeZarrChannel<T>>> = (0..this.times.len())
                    .map(|t| this.channels::<T>(t))
                    .collect();
                let sources: Vec<Vec<&dyn RegionSource<T>>> = channels
                    .iter()
                    .map(|row| row.iter().map(|c| c as &dyn RegionSource<T>).collect())
                    .collect();
                write_ims_series(path, &sources, &this.metadata, options)
            }
            match self.dtype {
                Dtype::U8 => go::<u8>(self, path, options),
                Dtype::U16 => go::<u16>(self, path, options),
                Dtype::U32 => go::<u32>(self, path, options),
                Dtype::F32 => go::<f32>(self, path, options),
                other => Err(Error::invalid(format!(
                    "Imaris stores u8, u16, u32 or f32 voxels (the format has no other \
                     voxel type); this image is {other:?}"
                ))),
            }
        }
    }
}

#[cfg(feature = "zarr")]
pub use ome::{seconds_per_unit, OmeZarrChannel, OmeZarrExport};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyramid_rule_matches_the_reference() {
        // 1 MiB of u16 = 512 Ki voxels.
        let sizes = pyramid_sizes([930, 930, 1233], 1 << 19);
        assert_eq!(
            sizes,
            vec![
                [930, 930, 1233],
                [465, 465, 616],
                [232, 232, 308],
                [116, 116, 154],
                [58, 58, 77]
            ]
        );
        // A thin z: z is kept while it is under a tenth of x and y.
        let thin = pyramid_sizes([4096, 4096, 30], 1 << 20);
        assert_eq!(thin[1], [2048, 2048, 30]);
        assert_eq!(pyramid_sizes([10, 10, 10], 1 << 20).len(), 1);
    }

    #[test]
    fn chunk_footprints_nest() {
        for (size, bytes) in [
            ([1233, 930, 930], 2),
            ([30, 4096, 4096], 1),
            ([7, 5, 300], 4),
            ([1, 700, 900], 2),
        ] {
            let layout = ImsLayout::new(size, bytes, None);
            let fp = layout.footprints();
            for r in 1..layout.levels() {
                for a in 0..3 {
                    assert!(
                        fp[r][a] >= fp[r - 1][a] && fp[r][a].is_multiple_of(fp[r - 1][a]),
                        "{size:?} {layout:?}"
                    );
                }
            }
            for c in &layout.chunks {
                assert!(c.iter().all(|v| v.is_power_of_two()));
                assert!(volume(*c) * bytes <= LEVEL_AND_CHUNK_BYTES);
            }
        }
    }

    #[test]
    fn exact_histogram_bins_min_and_max_at_the_ends() {
        let mut h = Histogram::new::<u16>((0.0, 0.0));
        h.add([10u16, 10, 20, 1000].into_iter());
        let out = h.finish();
        assert_eq!((out.min, out.max), (10.0, 1000.0));
        assert_eq!(out.bins[0], 2);
        assert_eq!(out.bins[255], 1);
        assert_eq!(out.bins.iter().sum::<u64>(), 4);
        assert_eq!(out.bins1024[1023], 1);
    }

    #[test]
    fn ranged_histograms_are_exact_over_the_given_range() {
        let mut h = Histogram::new::<f32>((-100.0, 50.0));
        h.add([-100.0f32, 50.0, 0.0, f32::NAN].into_iter());
        let out = h.finish();
        assert_eq!((out.min, out.max), (-100.0, 50.0));
        assert_eq!(out.bins.iter().sum::<u64>(), 3);
        assert_eq!((out.bins[0], out.bins[255]), (1, 1));
        assert_eq!(out.bins[histogram_bin(0.0, -100.0, 50.0, 256, false)], 1);
        let mut h = Histogram::new::<u32>((5.0, 4_000_000_000.0));
        h.add([5u32, 4_000_000_000, 2_000_000_002].into_iter());
        let out = h.finish();
        assert_eq!((out.bins[0], out.bins[127], out.bins[255]), (1, 1, 1));
        assert_eq!(out.bins1024[1023], 1);
    }

    #[test]
    fn date_times_round_trip() {
        let ns = parse_datetime("2018-10-22 13:11:02.181").unwrap();
        assert_eq!(format_datetime(ns, 3), "2018-10-22 13:11:02.181");
        assert_eq!(format_datetime(ns, 9), "2018-10-22 13:11:02.181000000");
        assert_eq!(
            format_datetime(parse_datetime("2000-02-29T23:59:59").unwrap(), 3),
            "2000-02-29 23:59:59.000"
        );
        assert_eq!(parse_datetime("1970-01-01 00:00:00").unwrap(), 0);
        assert!(parse_datetime("2018-13-01 00:00:00").is_err());
    }

    #[test]
    fn times_from_offsets_and_interval() {
        let mut m = ImsMetadata::plain(1);
        m.recording_date = Some("2018-10-22 13:11:02.181".into());
        m.time_offsets_s = Some(vec![1.114, 3.947, 6.443]);
        let t = ImsTimes::from_metadata(&m, 3).unwrap();
        assert_eq!(
            t.birth_ns,
            vec![1_114_000_000, 3_947_000_000, 6_443_000_000]
        );
        assert_eq!(
            t.death_ns,
            vec![3_947_000_000, 6_443_000_000, 8_939_000_000]
        );
        assert_eq!(t.time_point(0), "2018-10-22 13:11:03.295");
        m.time_offsets_s = None;
        m.time_interval_s = 0.5;
        assert_eq!(
            ImsTimes::from_metadata(&m, 2).unwrap().time_point(1),
            "2018-10-22 13:11:02.681"
        );
        m.time_interval_s = 0.0;
        assert!(ImsTimes::from_metadata(&m, 2).is_err());
    }

    #[test]
    fn date_format() {
        let s = now_string();
        assert_eq!(s.len(), 23);
        assert!(s.starts_with("20"));
    }
}
