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
//! than memory can be exported: the input is one [`RegionSource`] per channel
//! (any blockflow source; an OME-Zarr image through [`OmeZarrChannel`]) and the
//! peak memory is a few read units plus one chunk per pyramid level, whatever
//! the volume size.
//!
//! # What is written
//!
//! ```text
//! /                       ImarisDataSet, ImarisVersion "5.5.0", DataSetDirectoryName,
//!                         DataSetInfoDirectoryName, ThumbnailDirectoryName, NumberOfDataSets (u32 [1])
//! /DataSet/ResolutionLevel r/TimePoint 0/Channel c/
//!                         ImageSizeX/Y/Z, HistogramMin/Max
//!     Data                [z, y, x] chunked + gzip, padded to whole chunks
//!     Histogram           u64 [256]
//! /DataSetInfo/ImarisDataSet   Creator, NumberOfImages, Version
//! /DataSetInfo/Image           Description, ExtMin0-2, ExtMax0-2, Name, Noc, RecordingDate,
//!                              ResampleDimensionX/Y/Z, Unit "um", X, Y, Z
//! /DataSetInfo/Channel c       Color, ColorMode, ColorOpacity, ColorRange, Description,
//!                              GammaCorrection, Name
//! /DataSetInfo/Log             Entries "0"
//! /DataSetInfo/TimeInfo        DatasetTimePoints, FileTimePoints, TimePoint1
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
//! truncated to the element type as Imaris' own writer does. Chunk shapes are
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
/// Bins of the running histogram for float data.
const FLOAT_HISTOGRAM_BINS: usize = 4096;
/// Width and height of the thumbnail.
const THUMBNAIL_SIZE: usize = 256;

fn h5(error: hdf5_pure_rust::Error) -> Error {
    Error::backend(format!("HDF5: {error}"))
}

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

/// A voxel type Imaris reads: `u8`, `u16` or `f32`.
pub trait ImsElement:
    Copy + Default + Send + Sync + PartialOrd + H5Type + std::fmt::Debug + 'static
{
    /// `Some(n)` for an integer type with `n` distinct values (exact
    /// histograms); `None` for floats.
    const DISTINCT: Option<usize>;
    fn to_f64(self) -> f64;
    /// The mean of a pyramid window, converted as C++ `static_cast` does
    /// (truncation toward zero for integers).
    fn from_mean(mean: f64) -> Self;
    /// The exact-histogram index of an integer value.
    fn index(self) -> usize;
}

impl ImsElement for u8 {
    const DISTINCT: Option<usize> = Some(256);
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

impl ImsElement for f32 {
    const DISTINCT: Option<usize> = None;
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
    /// `RecordingDate` and `TimePoint1`, `YYYY-MM-DD HH:MM:SS.mmm`; the
    /// export time when `None`.
    pub recording_date: Option<String>,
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
        }
    }
}

/// Export settings.
#[derive(Clone, Debug)]
pub struct ImsOptions {
    /// Gzip level, 0-9 (Imaris' own writer defaults to 2).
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
    /// Per channel: `(min, max)` of the level-0 data.
    pub ranges: Vec<(f64, f64)>,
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

/// A running histogram: exact counts per value for integers, an adaptive
/// fixed-bin histogram (bins double in width to cover new values) for floats.
#[derive(Clone, Debug)]
enum Histogram {
    Exact(Vec<u64>),
    Adaptive {
        lo: f64,
        width: f64,
        bins: Vec<u64>,
        total: u64,
        min: f64,
        max: f64,
    },
}

impl Histogram {
    fn new<T: ImsElement>() -> Self {
        match T::DISTINCT {
            Some(n) => Histogram::Exact(vec![0; n]),
            None => Histogram::Adaptive {
                lo: 0.0,
                width: 0.0,
                bins: vec![0; FLOAT_HISTOGRAM_BINS],
                total: 0,
                min: f64::INFINITY,
                max: f64::NEG_INFINITY,
            },
        }
    }

    fn add<T: ImsElement>(&mut self, values: impl Iterator<Item = T> + Clone) {
        match self {
            Histogram::Exact(counts) => {
                for v in values {
                    counts[v.index()] += 1;
                }
            }
            Histogram::Adaptive { .. } => {
                let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
                for v in values.clone() {
                    let v = v.to_f64();
                    if v.is_finite() {
                        a = a.min(v);
                        b = b.max(v);
                    }
                }
                if a > b {
                    return;
                }
                self.cover(a, b);
                for v in values {
                    let v = v.to_f64();
                    if v.is_finite() {
                        self.add_float(v, 1);
                    }
                }
            }
        }
    }

    fn add_float(&mut self, v: f64, count: u64) {
        if let Histogram::Adaptive {
            lo,
            width,
            bins,
            total,
            min,
            max,
        } = self
        {
            let bin = if *width > 0.0 {
                (((v - *lo) / *width) as usize).min(bins.len() - 1)
            } else {
                0
            };
            bins[bin] += count;
            *total += count;
            *min = min.min(v);
            *max = max.max(v);
        }
    }

    /// Grow the float range to cover `[a, b]`.
    fn cover(&mut self, a: f64, b: f64) {
        let Histogram::Adaptive {
            lo,
            width,
            bins,
            total,
            ..
        } = self
        else {
            return;
        };
        let n = bins.len();
        if *width == 0.0 {
            // All counts so far are exactly `lo`.
            let (new_lo, new_hi) = if *total == 0 {
                (a, b)
            } else {
                (a.min(*lo), b.max(*lo))
            };
            if new_hi > new_lo {
                let old = (*lo, bins[0]);
                bins.iter_mut().for_each(|c| *c = 0);
                *lo = new_lo;
                *width = (new_hi - new_lo) / n as f64 * (1.0 + 1e-9);
                if *width == 0.0 || !width.is_finite() {
                    *width = f64::MIN_POSITIVE;
                }
                let bin = (((old.0 - *lo) / *width) as usize).min(n - 1);
                bins[bin] += old.1;
            } else {
                *lo = new_lo;
            }
            return;
        }
        while a < *lo {
            let mut merged = vec![0u64; n];
            for i in 0..n {
                merged[n / 2 + i / 2] += bins[i];
            }
            *lo -= n as f64 * *width;
            *width *= 2.0;
            *bins = merged;
        }
        while b >= *lo + n as f64 * *width {
            let mut merged = vec![0u64; n];
            for i in 0..n {
                merged[i / 2] += bins[i];
            }
            *width *= 2.0;
            *bins = merged;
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
                this @ Histogram::Adaptive { .. },
                Histogram::Adaptive {
                    lo,
                    width,
                    bins,
                    total,
                    min,
                    max,
                },
            ) => {
                if *total == 0 {
                    return;
                }
                this.cover(*min, *max);
                for (i, &count) in bins.iter().enumerate() {
                    if count > 0 {
                        let centre = (lo + (i as f64 + 0.5) * width).clamp(*min, *max);
                        this.add_float(centre, count);
                    }
                }
                if let Histogram::Adaptive {
                    min: m0, max: m1, ..
                } = this
                {
                    *m0 = m0.min(*min);
                    *m1 = m1.max(*max);
                }
            }
            _ => unreachable!("histograms of one channel share a kind"),
        }
    }

    /// `(min, max, 256 bins)`: the first bin counts the minimum, the last
    /// the maximum. An empty histogram is `(0, 0, zeros)`.
    fn finish(&self) -> (f64, f64, Vec<u64>) {
        let mut out = vec![0u64; HISTOGRAM_BINS];
        match self {
            Histogram::Exact(counts) => {
                let Some(first) = counts.iter().position(|&c| c > 0) else {
                    return (0.0, 0.0, out);
                };
                let last = counts.iter().rposition(|&c| c > 0).unwrap_or(first);
                let span = last - first + 1;
                for (v, &c) in counts.iter().enumerate().take(last + 1).skip(first) {
                    out[(v - first) * HISTOGRAM_BINS / span] += c;
                }
                (first as f64, last as f64, out)
            }
            Histogram::Adaptive {
                lo,
                width,
                bins,
                total,
                min,
                max,
            } => {
                if *total == 0 {
                    return (0.0, 0.0, out);
                }
                for (i, &count) in bins.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    let centre = (lo + (i as f64 + 0.5) * width).clamp(*min, *max);
                    let bin = if max > min {
                        ((centre - min) / (max - min) * HISTOGRAM_BINS as f64) as usize
                    } else {
                        0
                    };
                    out[bin.min(HISTOGRAM_BINS - 1)] += count;
                }
                (*min, *max, out)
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
    let norm = (step[0] * step[1] * step[2]) as f32;
    let plane = (shape[1] * shape[2]).max(1);
    out.par_chunks_mut(plane).enumerate().for_each(|(z, out)| {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                // Summed in f32 as Imaris' writer does, so float levels match.
                let mut sum = 0.0f32;
                for dz in 0..step[0] {
                    for dy in 0..step[1] {
                        let row = ((z * step[0] + dz) * src_shape[1] + y * step[1] + dy)
                            * src_shape[2]
                            + x * step[2];
                        for dx in 0..step[2] {
                            sum += src[row + dx].to_f64() as f32;
                        }
                    }
                }
                out[y * shape[2] + x] = T::from_mean(f64::from(sum / norm));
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
) -> Result<Encoded> {
    let chunk = layout.chunks[block.level];
    let mut histogram = Histogram::new::<T>();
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

/// `YYYY-MM-DD HH:MM:SS.000` of the current UTC time.
fn now_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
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
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}.000",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    )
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

/// Export `sources` (one per channel, `[z, y, x]`, equal shapes) to an
/// Imaris 5.5 file at `path` (overwritten). See the module documentation.
pub fn write_ims<T: ImsElement>(
    path: &Path,
    sources: &[&dyn RegionSource<T>],
    metadata: &ImsMetadata,
    options: &ImsOptions,
) -> Result<ImsReport> {
    let started = Instant::now();
    if sources.is_empty() {
        return Err(Error::invalid(
            "an Imaris export needs at least one channel",
        ));
    }
    if metadata.channels.len() != sources.len() {
        return Err(Error::invalid(format!(
            "{} channel descriptions for {} sources",
            metadata.channels.len(),
            sources.len()
        )));
    }
    if options.gzip_level > 9 {
        return Err(Error::invalid("gzip level must be 0-9"));
    }
    let shape = sources[0].shape().to_vec();
    if shape.len() != 3 || shape.contains(&0) {
        return Err(Error::invalid(format!(
            "an Imaris export needs non-empty [z, y, x] sources, got {shape:?}"
        )));
    }
    for source in sources {
        if source.shape() != shape.as_slice() {
            return Err(Error::invalid(format!(
                "channel shapes differ: {:?} and {shape:?}",
                source.shape()
            )));
        }
    }
    let size = [shape[0], shape[1], shape[2]];
    let channels = sources.len();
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

    let mut file = WritableFile::create(path).map_err(h5)?;
    let index = if options.hdf5_18_compatible {
        ChunkIndexChoice::BTreeV1
    } else {
        ChunkIndexChoice::Auto
    };
    let channel_group =
        |r: usize, c: usize| format!("/DataSet/ResolutionLevel {r}/TimePoint 0/Channel {c}");
    let mut streams: Vec<Vec<ChunkedDatasetStream>> = Vec::with_capacity(levels);
    for r in 0..levels {
        let padded = layout.padded(r).map(|v| v as u64);
        let chunk = layout.chunks[r].map(|v| v as u64);
        let mut row = Vec::with_capacity(channels);
        for c in 0..channels {
            file.create_groups(&channel_group(r, c)).map_err(h5)?;
            let mut stream =
                ChunkedDatasetStream::new::<T>(&channel_group(r, c), "Data", &padded, &chunk)
                    .map_err(h5)?
                    .deflate(options.gzip_level)
                    .chunk_index(index);
            if options.shuffle {
                stream = stream.shuffle();
            }
            row.push(stream);
        }
        streams.push(row);
    }

    let mut histograms: Vec<Vec<Histogram>> = (0..levels)
        .map(|_| (0..channels).map(|_| Histogram::new::<T>()).collect())
        .collect();
    let top = levels - 1;
    let top_size = layout.sizes[top];
    let mut mips: Vec<Vec<f64>> =
        vec![vec![f64::NEG_INFINITY; top_size[1] * top_size[2]]; channels];
    // One cascade per channel, so channels build their pyramids in parallel.
    let mut cascades: Vec<Cascade<T>> = (0..channels)
        .map(|_| Cascade::<T>::new(&layout, channels))
        .collect();
    let mut chunks_written = 0usize;
    let total_units = units.len();
    let c0 = layout.chunks[0];

    // Reads run one unit ahead on their own thread.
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
    // Seconds waiting for reads, cutting blocks + pyramid, encoding, writing.
    let mut timing = [0.0f64; 4];
    let result: Result<()> = std::thread::scope(|scope| {
        let (sender, receiver) = sync_channel::<Result<Vec<ArrayD<T>>>>(1);
        let regions = &unit_regions;
        scope.spawn(move || {
            for region in regions {
                if sender.send(read_unit(sources, region)).is_err() {
                    return;
                }
            }
        });
        for (unit_index, ((_, members), region)) in units.iter().zip(&unit_regions).enumerate() {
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
            for block in finished.iter().filter(|b| b.level == top) {
                let mip = &mut mips[block.channel];
                for z in 0..block.shape[0] {
                    for y in 0..block.shape[1] {
                        for x in 0..block.shape[2] {
                            let v =
                                block.data[(z * block.shape[1] + y) * block.shape[2] + x].to_f64();
                            let at = (block.origin[1] + y) * top_size[2] + block.origin[2] + x;
                            if v > mip[at] {
                                mip[at] = v;
                            }
                        }
                    }
                }
            }
            // A single-level pyramid's level 0 is its top.
            if top == 0 {
                for block in &blocks {
                    let mip = &mut mips[block.channel];
                    for z in 0..block.shape[0] {
                        for y in 0..block.shape[1] {
                            for x in 0..block.shape[2] {
                                let v = block.data[(z * block.shape[1] + y) * block.shape[2] + x]
                                    .to_f64();
                                let at = (block.origin[1] + y) * top_size[2] + block.origin[2] + x;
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
                .map(|block| encode(block, &layout, &streams))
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
                let done = unit_index + 1;
                eprintln!(
                    "ims: unit {done}/{total_units}, {chunks_written} chunks, {:.1} s, eta {:.0} s",
                    elapsed,
                    elapsed / done as f64 * (total_units - done) as f64
                );
            }
        }
        Ok(())
    });
    result?;
    let unfinished: usize = cascades.iter().map(Cascade::unfinished).sum();
    let max_open: usize = cascades.iter().map(|c| c.max_open).sum();
    if unfinished != 0 {
        return Err(Error::backend(format!(
            "internal: {} pyramid chunks were left incomplete",
            unfinished
        )));
    }
    if options.verbose {
        eprintln!(
            "ims: at most {} partial pyramid chunks were open at once; seconds waiting for \
             reads {:.1}, cutting + pyramid {:.1}, compressing {:.1}, writing {:.1}",
            max_open, timing[0], timing[1], timing[2], timing[3]
        );
    }
    let stage = |what: &str| {
        if options.verbose {
            eprintln!("ims: {what} at {:.1} s", started.elapsed().as_secs_f64());
        }
    };
    stage("chunks written");
    for (r, row) in streams.into_iter().enumerate() {
        for (c, stream) in row.into_iter().enumerate() {
            let expected = [0, 1, 2]
                .map(|a| layout.sizes[r][a].div_ceil(layout.chunks[r][a]))
                .iter()
                .product::<usize>();
            if stream.chunks_written() != expected {
                return Err(Error::backend(format!(
                    "internal: level {r} channel {c} has {} of {expected} chunks",
                    stream.chunks_written()
                )));
            }
            stream.finish(&mut file).map_err(h5)?;
        }
    }

    stage("chunk indexes written");
    // Per-level channel groups: sizes and histograms.
    let mut ranges = Vec::with_capacity(channels);
    for r in 0..levels {
        for c in 0..channels {
            let (min, max, bins) = histograms[r][c].finish();
            if r == 0 {
                ranges.push((min, max));
            }
            let mut group = file.group(&channel_group(r, c)).map_err(h5)?;
            let s = layout.sizes[r];
            group
                .add_char_array_attr("ImageSizeX", &s[2].to_string())
                .map_err(h5)?;
            group
                .add_char_array_attr("ImageSizeY", &s[1].to_string())
                .map_err(h5)?;
            group
                .add_char_array_attr("ImageSizeZ", &s[0].to_string())
                .map_err(h5)?;
            group
                .add_char_array_attr("HistogramMin", &fixed(min, 3))
                .map_err(h5)?;
            group
                .add_char_array_attr("HistogramMax", &fixed(max, 3))
                .map_err(h5)?;
            group
                .new_dataset_builder("Histogram")
                .shape(&[HISTOGRAM_BINS as u64])
                .write::<u64>(&bins)
                .map_err(h5)?;
        }
    }

    write_info(&mut file, metadata, &layout, &ranges)?;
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
    stage("metadata queued");
    file.flush().map_err(h5)?;
    drop(file);
    stage("file closed");

    Ok(ImsReport {
        level_sizes: layout.sizes.clone(),
        chunk_shapes: layout.chunks.clone(),
        ranges,
        chunks: chunks_written,
        file_bytes: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
        seconds: started.elapsed().as_secs_f64(),
    })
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
) -> Result<()> {
    let date = metadata.recording_date.clone().unwrap_or_else(now_string);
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
        out.push((
            String::from("TimeInfo"),
            vec![
                ("DatasetTimePoints".into(), "1".into()),
                ("FileTimePoints".into(), "1".into()),
                ("TimePoint1".into(), date),
            ],
        ));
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
        images: Vec<AttachedImage>,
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

    impl OmeZarrExport {
        /// Open time point `time` of the image at `root`, every channel.
        pub fn open(root: impl Into<PathBuf>, time: usize) -> Result<Self> {
            let root = root.into();
            let first = OmeVolumePyramid::open(root.clone(), 0, time)?;
            let image_root = first.image_root().to_path_buf();
            let channel_count = first
                .image()
                .axes()
                .iter()
                .position(|axis| axis.name.eq_ignore_ascii_case("c"))
                .map(|axis| first.image().datasets()[0].shape[axis])
                .unwrap_or(1);
            let level = &first.levels()[0];
            // A level without length units is taken to be in micrometres.
            let voxel_size_um = level.scale_um().unwrap_or(level.scale);
            let factor = [0, 1, 2].map(|a| voxel_size_um[a] / level.scale[a]);
            let origin_um = [0, 1, 2].map(|a| level.translation[a] * factor[a]);
            let mut images = Vec::with_capacity(channel_count);
            let mut dtype = None;
            for c in 0..channel_count {
                let pyramid = if c == 0 {
                    first.clone()
                } else {
                    OmeVolumePyramid::open(root.clone(), c, time)?
                };
                let image = pyramid.attached_level(0)?;
                let (d, _) = image.metadata()?;
                if dtype.is_some_and(|known| known != d) {
                    return Err(Error::invalid("channels differ in element type"));
                }
                dtype = Some(d);
                images.push(image);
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
            let name = first
                .image()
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
                },
                images,
            })
        }

        /// Level-0 channels as typed sources.
        pub fn channels<T: VoxelElement + Clone>(&self) -> Vec<OmeZarrChannel<T>> {
            self.images
                .iter()
                .map(|image| OmeZarrChannel {
                    image: image.clone(),
                    shape: self.shape.to_vec(),
                    element: std::marker::PhantomData,
                })
                .collect()
        }

        /// Export to `path` with this image's metadata (as edited by the
        /// caller). Integer types other than u8/u16 and f64 are refused:
        /// convert them first.
        pub fn write(&self, path: &Path, options: &ImsOptions) -> Result<ImsReport> {
            fn go<T: ImsElement + VoxelElement>(
                this: &OmeZarrExport,
                path: &Path,
                options: &ImsOptions,
            ) -> Result<ImsReport> {
                let channels = this.channels::<T>();
                let sources: Vec<&dyn RegionSource<T>> =
                    channels.iter().map(|c| c as &dyn RegionSource<T>).collect();
                write_ims(path, &sources, &this.metadata, options)
            }
            match self.dtype {
                Dtype::U8 => go::<u8>(self, path, options),
                Dtype::U16 => go::<u16>(self, path, options),
                Dtype::F32 => go::<f32>(self, path, options),
                other => Err(Error::invalid(format!(
                    "Imaris stores u8, u16, u32 or f32 voxels; {other:?} is not exported"
                ))),
            }
        }
    }
}

#[cfg(feature = "zarr")]
pub use ome::{OmeZarrChannel, OmeZarrExport};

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
        let mut h = Histogram::new::<u16>();
        h.add([10u16, 10, 20, 1000].into_iter());
        let (min, max, bins) = h.finish();
        assert_eq!((min, max), (10.0, 1000.0));
        assert_eq!(bins[0], 2);
        assert_eq!(bins[255], 1);
        assert_eq!(bins.iter().sum::<u64>(), 4);
    }

    #[test]
    fn float_histogram_grows_both_ways() {
        let mut h = Histogram::new::<f32>();
        h.add([1.0f32, 1.0].into_iter());
        h.add([0.5f32, 2.0].into_iter());
        let mut other = Histogram::new::<f32>();
        other.add([-100.0f32, 50.0, f32::NAN].into_iter());
        h.merge(&other);
        let (min, max, bins) = h.finish();
        assert_eq!((min, max), (-100.0, 50.0));
        assert_eq!(bins.iter().sum::<u64>(), 6);
        assert_eq!(bins[0], 1);
        assert_eq!(bins[255], 1);
    }

    #[test]
    fn date_format() {
        let s = now_string();
        assert_eq!(s.len(), 23);
        assert!(s.starts_with("20"));
    }
}
