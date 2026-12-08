// SPDX-License-Identifier: MIT
//
// Original work for this crate. Written against the `zarrs` API; nothing here is
// derived from any other consumer of it.
//
// A **storage** environment: images are Zarr v3 arrays on a filesystem store.
//
// Why this exists
// ---------------
// The other environments — `ArrayEnvironment` (real values, whole volumes in
// memory), `AccountingEnvironment` (costs only) and the multi-node
// `SharedVolumes` — all work on arrays already allocated in full, which is
// exactly the case out-of-core execution exists to avoid.
//
// This is the missing half, and its acceptance criterion is stated as a
// negative: **the storage layer must be invisible to the answer.** A chain run
// through this environment must produce, byte for byte, what the same chain
// produces through `ArrayEnvironment`. `tests/zarr_env.rs` asserts exactly that
// over `synthetic::Scene` data, at several block sizes.
//
// Images are arrays
// -----------------
// Image `l` is the array at `root/level<l>`. Image 0 is the workflow input and
// is created by [`ZarrEnvironment::create`]; [`Environment::prepare`] creates
// images 1..=n from the plan, each at **its own** `volume_at` and `dtype_at`,
// because a phase owns its volume and its element type and an environment that
// allocated one shape for every image could not host a plan that changes either.
//
// The fill value is `Voxels::unwritten`'s sentinel — NaN for the floats, the
// maximum for the integers — so that an image read back before it was written is
// loud in storage for the same reason it is loud in memory. Zarr gives this for
// free: a chunk nobody wrote is not a file, and reads back as the fill value.
//
// The bug this is arranged against
// --------------------------------
// `zarrs` 0.23.13 **loses data on concurrent partial-chunk writes**. In
// `array_sync_readable_writable.rs` the author scaffolded a per-chunk lock and
// left it commented out (`// Lock the chunk`, four lines, at the top of
// `store_chunk_subset_opt`'s slow branch). The path underneath it is a literal
// read-modify-write: decode the whole chunk, patch the requested sub-box into
// the decoded buffer, re-encode and overwrite the whole chunk. Two threads doing
// that to two halves of one chunk both read the old chunk and both write a
// whole one; the loser's half is gone, with no error and no diagnostic.
//
// That matters more here than in most places, because this crate's executor
// writes blocks from a rayon pool **by design**, and a block's valid region is
// the plan's business, not the chunk grid's — so partial-chunk writes are the
// ordinary case, not an edge case. `tests` below provokes the race and watches
// it fail without the guard.
//
// What the guard is, and what it costs
// ------------------------------------
// **Serialise per chunk, and only where read-modify-write is what will happen.**
// Before a write, the chunks the region touches are split into those it covers
// *entirely* and those it covers only in part:
//
// * A chunk covered entirely is written by `store_chunk` — a blind overwrite,
//   no decode, nothing to lose — and, under this trait's disjoint-write
//   contract, no other writer can be touching it. **No lock is taken.** That is
//   what makes a chunk-aligned write the fast path in a way that is load-bearing
//   rather than advisory.
// * A chunk covered in part is the read-modify-write above. Its lock is taken
//   for the duration of the store.
//
// The locks are a fixed stripe array rather than a map keyed by chunk, so
// nothing is allocated or evicted on the write path and there is no map lock to
// contend on. Two unrelated chunks may collide on a stripe; the cost of a
// collision is that two writes which could have run at once do not, which is
// performance, never correctness — the same trade this crate makes everywhere
// else. Stripes are locked in ascending index order after deduplication, which
// is a total order, so a write that touches several chunks cannot deadlock
// against another that touches an overlapping set.
//
// Chunk-exclusive writing, and why it is a mandate now
// ----------------------------------------------------
// **Every chunk of an image is written by exactly one task.** That is a
// system-wide invariant, not an optimisation, and
// [`check_chunk_exclusive_writes`] refuses a plan that breaks it —
// [`Environment::prepare`] is where it runs, because that is the first place
// that holds both the plan and the chunk shapes.
//
// It is nearly free, because for an image nobody outside the run reads, *the
// chunk shape is ours to choose*: derive it from the writing phase's block grid
// ([`chunk_for_block`]) and the invariant holds by construction. The dependency
// only runs the other way — block grid quantised to the chunk grid — where a
// caller dictates a layout for downstream consumers, which is the output image
// and nothing else ([`ZarrEnvironment::with_output_chunk`]).
//
// What that leaves the locks doing. Two things, and neither is the hazard the
// invariant removed:
//
// * **side outputs.** An `Output` is addressed by name and by a region of its
//   own; nothing in the plan tiles it, several phases may contribute to one, and
//   `side_chunk` picks its chunking from its extent. No invariant covers those
//   writes, so they are the case the guard now exists for.
// * **anything outside `prepare`.** Image 0 is written by `create` before a plan
//   exists, and a caller may write an image directly. The guard is a property of
//   the store's write path rather than a consequence of the planner, which is
//   what keeps it true for callers the planner never saw.
//
// [`ZarrEnvironment::serialised_writes`] therefore stops meaning "your blocks
// straddle chunks" — under the invariant they cannot — and means only "this
// write read-modify-wrote a chunk", which for a conforming plan is the chunk
// that overhangs the volume's far edge and nothing else. See that accessor.
//
// **What the guard does not cover**, stated rather than implied: a read
// concurrent with a write of the same array. Reads take no locks. The contract
// this environment is written to is the executor's — an image is written by one
// phase, sealed by `finish`, and read by the next — and `RegionSink` already
// documents writes as disjoint. A caller who reads an array while another thread
// is writing it is outside that contract and this guard does not rescue them.
//
// Compression, and why it is per image
// ------------------------------------
// [`Compression`] says how an image's chunks are encoded; [`CompressionPolicy`]
// says which image gets which. Per image rather than per environment, because
// the images of one plan are not one kind of data: a `bool` mask and the
// `float64` it was thresholded out of sit in the same run and want opposite
// answers, and a single switch would have to be wrong for one of them.
//
// The default is **derived, not configured**: the element type is the single
// best predictor of whether deflate will pay, so [`Compression::for_dtype`]
// reads the plan's `Decomposition::dtype_at` rather than asking the caller. The
// derivation and the evidence for it are on `Compression::for_dtype`.
//
// Compression does not weaken the guard above — it makes it matter more. A
// partly covered chunk was already decode-patch-encode; under compression that
// becomes decompress-patch-recompress over the whole chunk, **inside the lock**,
// so the serialised section is now the dominant cost of such a write rather than
// a rounding error on it. [`Self::serialised_writes`] counts those writes and is
// the number a caller who can align their block grid should watch;
// `unaligned_reads` likewise, since a partial read now pays a decompress of the
// whole chunk to keep a corner of it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockWriteGuard};

use ndarray::{Array3, ArrayD, IxDyn};

use zarrs::array::codec::api::BytesToBytesCodecTraits;
use zarrs::array::codec::{BloscCodec, GzipCodec, ZstdCodec};
use zarrs::array::data_type;
use zarrs::array::{
    Array as ZarrArray, ArrayBuilder, ArraySubset, DataType, Element, ElementOwned, FillValue,
};
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::{StorePrefix, WritableStorageTraits};

use crate::assemble::{describe_image, is_supplied_image, ImageId};
use crate::cache::{ArrayPolicy, CacheElement, CacheStats, CachingSource, ChunkCache};
use crate::decomposition::{check_chunk_exclusive_writes, Decomposition, Visibility};
use crate::dtype::Dtype;
use crate::env::{block_shape, BlockBuf, EnvCounters, Environment};
use crate::error::{Error, Result};
use crate::geometry::{chunks_touched, region_within};
use crate::op::{Chain, Output, Placement};
use crate::prefetch::{BlockPlan, Prefetcher};
use crate::region::{Region, RegionSource};
use crate::sidecar::{FileSidecars, Sidecars};
use crate::voxels::{SideBuf, VoxelElement, Voxels};

/// The store this environment is written against.
type Store = FilesystemStore;

/// One Zarr array: an image, or one of the arrays an op writes beside its result.
type Stored = ZarrArray<Store>;

// ------------------------------------------------------------- data types --

/// The Zarr v3 data type an element type is stored as.
///
/// **All eleven `Voxels` variants have one**, and the mapping is the identity on
/// names: `Dtype::numpy_name` and the Zarr v3 data-type name are the same string
/// for every one of them, which is not a coincidence — Zarr v3 took its names
/// from NumPy's.
///
/// The one refusal is [`Dtype::F16`], and it is refused for the reason
/// [`Voxels::filled`] refuses it rather than for a reason about Zarr: Zarr *has*
/// `float16`, and a `float16` array could be created here quite happily. What
/// could not happen is a block being read out of it, because Rust has no native
/// 16-bit float and this crate's dependency list is deliberately short. Creating
/// an array nothing can read would be worse than saying so; widening it to
/// `float32` would be worse still, because every consumer downstream would be
/// right to believe the declared element type.
pub fn zarr_data_type(dtype: Dtype) -> Result<DataType> {
    Ok(match dtype {
        Dtype::Bool => data_type::bool(),
        Dtype::U8 => data_type::uint8(),
        Dtype::U16 => data_type::uint16(),
        Dtype::U32 => data_type::uint32(),
        Dtype::U64 => data_type::uint64(),
        Dtype::I8 => data_type::int8(),
        Dtype::I16 => data_type::int16(),
        Dtype::I32 => data_type::int32(),
        Dtype::I64 => data_type::int64(),
        Dtype::F32 => data_type::float32(),
        Dtype::F64 => data_type::float64(),
        Dtype::F16 => {
            return Err(Error::InvalidArgument(
                "half-precision is refused rather than widened: Zarr has a float16 data type, but \
                 this crate has no buffer that can hold one — Rust has no native 16-bit float and \
                 the dependency list is deliberately short — so an array created at float16 would \
                 be one nothing here could read a block out of. Widening it to float32 would \
                 write a file whose declared element type is not the plan's, which every reader \
                 downstream would be right to believe."
                    .to_string(),
            ))
        }
    })
}

/// `value` as `dtype`'s fill value, refused unless it is exactly representable
/// — a background that rounded would read back as something no op wrote.
fn background_fill(dtype: Dtype, value: f64) -> Result<FillValue> {
    macro_rules! exact {
        ($t:ty) => {{
            let cast = value as $t;
            if cast as f64 == value || (value.is_nan() && (cast as f64).is_nan()) {
                FillValue::from(cast)
            } else {
                return Err(Error::InvalidArgument(format!(
                    "a background of {value} is not exactly a {} value",
                    dtype.numpy_name()
                )));
            }
        }};
    }
    Ok(match dtype {
        Dtype::Bool => {
            if value == 0.0 || value == 1.0 {
                FillValue::from(value == 1.0)
            } else {
                return Err(Error::InvalidArgument(format!(
                    "a background of {value} is not a bool"
                )));
            }
        }
        Dtype::U8 => exact!(u8),
        Dtype::U16 => exact!(u16),
        Dtype::U32 => exact!(u32),
        Dtype::U64 => exact!(u64),
        Dtype::I8 => exact!(i8),
        Dtype::I16 => exact!(i16),
        Dtype::I32 => exact!(i32),
        Dtype::I64 => exact!(i64),
        Dtype::F32 => exact!(f32),
        Dtype::F64 => FillValue::from(value),
        Dtype::F16 => return zarr_data_type(Dtype::F16).map(|_| unreachable!()),
    })
}

/// An array's fill value as `f64`, or `None` when it is NaN (a NaN block is
/// never uniform) or not one of the element types read here.
fn fill_as_f64(dtype: Dtype, fill: &FillValue) -> Option<f64> {
    let bytes = fill.as_ne_bytes();
    macro_rules! decode {
        ($t:ty) => {{
            let raw: [u8; std::mem::size_of::<$t>()] = bytes.try_into().ok()?;
            <$t>::from_ne_bytes(raw) as f64
        }};
    }
    let value = match dtype {
        Dtype::Bool => f64::from(*bytes.first()? != 0),
        Dtype::U8 => decode!(u8),
        Dtype::U16 => decode!(u16),
        Dtype::U32 => decode!(u32),
        Dtype::U64 => decode!(u64),
        Dtype::I8 => decode!(i8),
        Dtype::I16 => decode!(i16),
        Dtype::I32 => decode!(i32),
        Dtype::I64 => decode!(i64),
        Dtype::F32 => decode!(f32),
        Dtype::F64 => decode!(f64),
        Dtype::F16 => return None,
    };
    (!value.is_nan()).then_some(value)
}

/// The value a voxel nobody wrote reads back as.
///
/// The same sentinel [`Voxels::unwritten`] uses, and for the same argument: an
/// unwritten voxel must be loud. Zarr makes this cheaper than memory does — a
/// chunk nobody wrote is not a file at all, and reads back as this.
fn unwritten_fill(dtype: Dtype) -> Result<FillValue> {
    Ok(match dtype {
        Dtype::Bool => FillValue::from(true),
        Dtype::U8 => FillValue::from(u8::MAX),
        Dtype::U16 => FillValue::from(u16::MAX),
        Dtype::U32 => FillValue::from(u32::MAX),
        Dtype::U64 => FillValue::from(u64::MAX),
        Dtype::I8 => FillValue::from(i8::MAX),
        Dtype::I16 => FillValue::from(i16::MAX),
        Dtype::I32 => FillValue::from(i32::MAX),
        Dtype::I64 => FillValue::from(i64::MAX),
        Dtype::F32 => FillValue::from(f32::NAN),
        Dtype::F64 => FillValue::from(f64::NAN),
        Dtype::F16 => return zarr_data_type(Dtype::F16).map(|_| unreachable!()),
    })
}

// ------------------------------------------------------------ compression --

/// How one array's chunks are encoded on the way to the store.
///
/// A **bytes-to-bytes** choice: it sits after the `bytes` codec, so it changes
/// how many bytes a chunk occupies and nothing else. The element type, the
/// element order, the fill value and the chunk grid are all unaffected, which is
/// what makes the byte-identity claim in `tests/zarr_env.rs` a claim about
/// storage rather than about arithmetic.
///
/// Three variants and no more, deliberately. Zarr v3 has a long list of codecs and
/// `zarrs` can build most of them; what this environment exposes is the subset
/// that is a **core** Zarr codec (so a reader in another language is not being
/// asked to implement an extension), **lossless** (so the byte-identity claim
/// survives). `gzip` is the original one because `flate2` is already here for
/// `cache::DeflateCodec`. Zstd and Blosc are supported because they are what
/// real OME-Zarr 0.5 input is written with (Bio-Formats, bf2zarr, zarrs,
/// ome-zarr-py), usually inside a `sharding_indexed` shard — see
/// [`crate::zarr_layout::StorageLayout`] for the shard half of that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// The `bytes` codec alone: elements in native byte order, verbatim.
    ///
    /// The right answer for data whose low bits are noise — see
    /// [`Compression::for_dtype`].
    None,
    /// The Zarr v3 `gzip` codec at a deflate level of 0..=9, clamped on the way
    /// in so a caller cannot build an array `zarrs` will refuse.
    Gzip(u32),
    /// The Zarr v3 `zstd` codec. The level and frame-checksum flag are retained
    /// when describing an attached array.
    Zstd(i32, bool),
    /// The Zarr v3 `blosc` codec. `typesize` is not a field: it is the element
    /// size, supplied when the codec is built for a concrete element type.
    Blosc {
        cname: BloscCname,
        clevel: u8,
        shuffle: BloscShuffle,
    },
}

/// The inner compressor of a [`Compression::Blosc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloscCname {
    BloscLz,
    Lz4,
    Lz4hc,
    Snappy,
    Zlib,
    Zstd,
}

impl BloscCname {
    /// The name the Zarr v3 `blosc` configuration uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BloscLz => "blosclz",
            Self::Lz4 => "lz4",
            Self::Lz4hc => "lz4hc",
            Self::Snappy => "snappy",
            Self::Zlib => "zlib",
            Self::Zstd => "zstd",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "blosclz" => Self::BloscLz,
            "lz4" => Self::Lz4,
            "lz4hc" => Self::Lz4hc,
            "snappy" => Self::Snappy,
            "zlib" => Self::Zlib,
            "zstd" => Self::Zstd,
            _ => return None,
        })
    }
}

/// The shuffle filter of a [`Compression::Blosc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloscShuffle {
    None,
    Byte,
    Bit,
}

impl BloscShuffle {
    /// The name the Zarr v3 `blosc` configuration uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "noshuffle",
            Self::Byte => "shuffle",
            Self::Bit => "bitshuffle",
        }
    }

    /// Accepts the v3 names and the numcodecs integers (`0`, `1`, `2`).
    pub fn parse(value: &serde_json::Value) -> Option<Self> {
        match value {
            serde_json::Value::String(name) => match name.as_str() {
                "noshuffle" => Some(Self::None),
                "shuffle" => Some(Self::Byte),
                "bitshuffle" => Some(Self::Bit),
                _ => None,
            },
            serde_json::Value::Number(number) => match number.as_i64()? {
                0 => Some(Self::None),
                1 => Some(Self::Byte),
                2 => Some(Self::Bit),
                _ => None,
            },
            _ => None,
        }
    }
}

impl Compression {
    /// **The derived default: compress the integers and the `bool`s, leave the
    /// floats alone.**
    ///
    /// | element type | default | why |
    /// |---|---|---|
    /// | `bool` | `Gzip(1)` | one byte per voxel holding one bit of information, in long runs. This is the case compression exists for. |
    /// | `uint8`…`int64` | `Gzip(1)` | images and label volumes: bounded range, spatial correlation, and — for labels — long runs. |
    /// | `float32`, `float64` | `None` | an IEEE mantissa over continuous data is close to incompressible byte-wise, and deflate charges full price to discover that. |
    ///
    /// **The evidence.** `compression_pays_for_bool_and_not_for_float` in
    /// `tests/zarr_env.rs` runs a chain over a 64³ `synthetic::Scene` through
    /// this environment under six policies and prints stored bytes and elapsed
    /// time per image. A release build, one run, chunk 32³:
    ///
    /// | policy | image 0 (`float64`) | image 1 (`bool`) | run | break-even |
    /// |---|---|---|---|---|
    /// | no compression | 2 097 152 B | 262 144 B | 7 ms | — |
    /// | `gzip1` everywhere | 1 978 908 B (1.06x) | 22 845 B (11.5x) | 42 ms | 10.4 MB/s |
    /// | `gzip9` everywhere | 1 982 399 B (1.06x) | 10 188 B (25.7x) | 92 ms | 4.3 MB/s |
    /// | **derived (this function)** | 2 097 152 B (1.00x) | 22 845 B (11.5x) | **11 ms** | **73.7 MB/s** |
    /// | derived, `bool` at `gzip6` | 2 097 152 B | 10 685 B (24.5x) | 25 ms | 14.5 MB/s |
    /// | derived, `bool` at `gzip9` | 2 097 152 B | 10 188 B (25.7x) | 64 ms | 4.5 MB/s |
    ///
    /// **break-even** is the number the defaults are actually chosen on: bytes
    /// saved divided by CPU seconds spent saving them, which is the store
    /// throughput below which compressing is faster end to end. Read it as *"do
    /// this if your store is slower than X"*. Three readings, and each one is a
    /// default:
    ///
    /// * **Compressing `float64` costs 31 ms to save 118 kB** — the step from
    ///   the derived row to `gzip1` everywhere, a break-even of **3.8 MB/s**,
    ///   which no store this framework will ever be pointed at is slower than.
    ///   That is why the floats default to [`Compression::None`], and at a 20x
    ///   margin against even a slow spinning disk it is not a close call.
    /// * **Compressing `bool` costs 4 ms to save 239 kB** — the step from no
    ///   compression to the derived row, **73.7 MB/s**, which most network
    ///   stores, most shared filesystems and any disk under concurrent load are
    ///   slower than. It is close to free, and 11.5x is a great deal of space
    ///   not to be holding.
    /// * **Turning `bool` up from level 1 to level 6** doubles the ratio again
    ///   (11.5x to 24.5x) but the *incremental* trade is 12 kB for 14 ms — 0.9
    ///   MB/s, worse than the `float64` case it just refused. So level 1, not
    ///   because higher levels do not compress but because past level 1 this
    ///   data is already mostly runs and deflate is only working harder to find
    ///   the same ones. `cache::DeflateCodec` defaults to 1 on the identical
    ///   argument.
    ///
    /// The integers are the weakest of the three and are stated as such. The
    /// same test writes a twelve-bit quantisation of the same scene as `uint16`:
    /// **1.36x at `gzip1`**, 5 ms for 139 kB, a break-even of ~28 MB/s — and
    /// higher gzip levels are *worse* on it, at 1.34x. That is a good trade on
    /// network storage and roughly a wash on a fast local NVMe. Two things
    /// decide it in favour of compressing anyway: this crate's own earlier
    /// measurement on **real** acquisitions, **2.09x** on raw `uint16` (against
    /// **19.7x** on `bool`, the pair `cache::DeflateCodec` was chosen on), where
    /// the ratio is better than synthetic noise gives; and that stored bytes are
    /// a standing cost while CPU seconds are paid once. A caller who disagrees
    /// says [`CompressionPolicy::uniform`] with [`Compression::None`] and is
    /// done.
    ///
    /// One free win that is *not* compression and should not be credited to it:
    /// a chunk every element of which equals the fill value is not written at
    /// all. On a `bool` image whose fill value is `true`, an entirely-`true`
    /// region costs nothing whatever the codec. The test above thresholds before
    /// masking precisely so that this does not flatter the numbers above.
    ///
    /// The float refusal is not that floats never compress — a float volume that
    /// is mostly one value does, and a caller who has one should say
    /// `Compression::Gzip(1)`. It is that deflate over a *byte* stream cannot
    /// see that the interesting bits of an `f64` are in byte 7 and the noise is
    /// in byte 0. The codec that fixes that is a byte shuffle, and the one
    /// `zarrs` carries is marked experimental and outside Zarr v3 core — fine
    /// for a caller to opt into, not for a library to write by default.
    ///
    /// `float16` has no case here at all: it is refused before an array exists
    /// (see [`zarr_data_type`]), and this returns [`Compression::None`] for it
    /// only so that this function is total.
    pub fn for_dtype(dtype: Dtype) -> Self {
        match dtype {
            // A byte per bit, in runs.
            Dtype::Bool => Self::Gzip(1),
            // Bounded range and spatial correlation; labels are runs outright.
            Dtype::U8
            | Dtype::U16
            | Dtype::U32
            | Dtype::U64
            | Dtype::I8
            | Dtype::I16
            | Dtype::I32
            | Dtype::I64 => Self::Gzip(1),
            // Mantissa noise: deflate pays full price to find nothing.
            Dtype::F32 | Dtype::F64 | Dtype::F16 => Self::None,
        }
    }

    /// The codecs `zarrs` should put after the `bytes` codec.
    ///
    /// Empty for [`Compression::None`], which is exactly the pipeline this
    /// environment wrote before compression existed — so an array built with
    /// `None` is byte-for-byte the array the previous version built, metadata
    /// included.
    fn bytes_to_bytes(self, dtype: Dtype) -> Result<Vec<Arc<dyn BytesToBytesCodecTraits>>> {
        Ok(match self {
            Self::None => Vec::new(),
            Self::Gzip(level) => {
                let codec = GzipCodec::new(level.min(9)).map_err(Error::backend)?;
                vec![Arc::new(codec)]
            }
            Self::Zstd(level, checksum) => vec![Arc::new(ZstdCodec::new(level, checksum))],
            Self::Blosc { .. } => {
                let configuration = self
                    .codec_json(dtype)
                    .and_then(|codec| codec.get("configuration").cloned())
                    .expect("blosc always has a configuration");
                let configuration =
                    serde_json::from_value(configuration).map_err(Error::backend)?;
                let codec =
                    BloscCodec::new_with_configuration(&configuration).map_err(Error::backend)?;
                vec![Arc::new(codec)]
            }
        })
    }

    /// The Zarr v3 metadata entry for this codec, or `None` for
    /// [`Compression::None`] (which is the `bytes` codec alone).
    pub fn codec_json(self, dtype: Dtype) -> Option<serde_json::Value> {
        Some(match self {
            Self::None => return None,
            Self::Gzip(level) => {
                serde_json::json!({"name": "gzip", "configuration": {"level": level.min(9)}})
            }
            Self::Zstd(level, checksum) => serde_json::json!({
                "name": "zstd",
                "configuration": {"level": level, "checksum": checksum}
            }),
            Self::Blosc {
                cname,
                clevel,
                shuffle,
            } => serde_json::json!({
                "name": "blosc",
                "configuration": {
                    "cname": cname.as_str(),
                    "clevel": clevel.min(9),
                    "shuffle": shuffle.as_str(),
                    "typesize": dtype.size_of(),
                    "blocksize": 0
                }
            }),
        })
    }

    /// What the metadata will call it, for the counters and for a message.
    pub fn name(self) -> String {
        match self {
            Self::None => "bytes".to_string(),
            Self::Gzip(level) => format!("gzip{}", level.min(9)),
            Self::Zstd(level, checksum) => format!("zstd{level}-checksum{checksum}"),
            Self::Blosc {
                cname,
                clevel,
                shuffle,
            } => format!(
                "blosc-{}{}-{}",
                cname.as_str(),
                clevel.min(9),
                shuffle.as_str()
            ),
        }
    }
}

/// Which [`Compression`] each image gets.
///
/// Three ways to say it, in the order they should be reached for:
///
/// * [`CompressionPolicy::derived`] — the default. Every image gets
///   [`Compression::for_dtype`] of **its own** element type, which the plan
///   already knows. Nothing to configure and nothing to keep in step with the
///   plan when the plan changes.
/// * [`CompressionPolicy::uniform`] — one answer for the whole run. For a
///   caller who is measuring, or who knows something about their data that the
///   element type does not say.
/// * [`CompressionPolicy::with_image`] — an override for one image, on top of
///   either of the above. This is the knob the per-image design exists for: the
///   image a plan reads once and deletes can be left raw while the mask beside
///   it is compressed, without the caller having to restate the other images.
///
/// Images are numbered as they are everywhere else here: image 0 is the input,
/// image `p+1` is what phase `p` wrote. An override naming an image the plan does
/// not have is not an error — it simply never applies, because a policy is
/// written before the plan is known and refusing it would make the two orders of
/// construction disagree.
#[derive(Clone, Debug, Default)]
pub struct CompressionPolicy {
    /// `None` means "derive from the element type", which is the default.
    everywhere: Option<Compression>,
    at_image: BTreeMap<usize, Compression>,
}

impl CompressionPolicy {
    /// Every image gets [`Compression::for_dtype`] of its own element type.
    pub fn derived() -> Self {
        Self::default()
    }

    /// Every image gets the same thing, whatever it holds.
    pub fn uniform(compression: Compression) -> Self {
        Self {
            everywhere: Some(compression),
            at_image: BTreeMap::new(),
        }
    }

    /// One image, said explicitly, overriding whatever this policy would
    /// otherwise have chosen for it.
    #[must_use]
    pub fn with_image(mut self, image: usize, compression: Compression) -> Self {
        self.at_image.insert(image, compression);
        self
    }

    /// What image `image`, holding `dtype`, is stored as.
    pub fn at(&self, image: usize, dtype: Dtype) -> Compression {
        match self.at_image.get(&image) {
            Some(&explicit) => explicit,
            None => self
                .everywhere
                .unwrap_or_else(|| Compression::for_dtype(dtype)),
        }
    }

    /// What a side output holding `dtype` is stored as.
    ///
    /// A side output is not an image and has no image number, so a per-image
    /// override cannot name one — but a `uniform` policy is a statement about
    /// the run and does apply. Otherwise it is derived from the declared element
    /// type, exactly as an image is.
    pub fn for_side(&self, dtype: Dtype) -> Compression {
        self.everywhere
            .unwrap_or_else(|| Compression::for_dtype(dtype))
    }
}

/// `match` over every element type with one body, binding `$element` to the Rust
/// type that holds it.
///
/// The dispatch happens once per read and once per write rather than once per
/// voxel, which is why a tag is affordable at all. `Dtype::F16` is not an arm:
/// it is refused by [`zarr_data_type`] before an array exists, and by
/// [`Voxels::filled`] before a buffer does.
macro_rules! by_dtype {
    ($dtype:expr, |$element:ident| $body:expr) => {{
        crate::dtype_dispatch!(
            $dtype,
            |$element| $body,
            f16 => return zarr_data_type(Dtype::F16).map(|_| unreachable!())
        )
    }};
}

// ------------------------------------------------------------ chunk locks --

/// Which chunks a region covers only in part.
///
/// Those are the chunks a write will read-modify-write, and therefore the only
/// ones that need serialising. A chunk covered *entirely* is overwritten
/// wholesale, so two disjoint writes cannot both be inside it.
///
/// The comparison is against the **full** chunk extent, not the extent clipped
/// to the array — which is what `zarrs` compares against too. So the last chunk
/// on an axis is partial unless the array's extent is a multiple of the chunk's,
/// and that is the correct answer: `zarrs` will decode and re-encode it.
///
/// Rank-generic, because a side output has its own rank.
fn partly_covered_chunks(region: &Region, chunk: &[usize]) -> Vec<Vec<u64>> {
    let rank = region.ndim();
    if rank == 0 || region.voxels() == 0 {
        return Vec::new();
    }
    // Per axis: the chunk indices the region touches, and which of them it
    // covers from edge to edge.
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(rank);
    let mut fully: Vec<(u64, u64)> = Vec::with_capacity(rank);
    for axis in 0..rank {
        let edge = chunk.get(axis).copied().unwrap_or(1).max(1) as u64;
        let lo = region.start[axis] as u64;
        let hi = lo + region.shape[axis] as u64;
        spans.push((lo / edge, (hi - 1) / edge + 1));
        // The first chunk is fully covered when the region starts on its edge;
        // the last when the region ends on one.
        let first_full = lo.div_ceil(edge);
        let last_full = hi / edge;
        fully.push((first_full, last_full.max(first_full)));
    }

    let mut found = Vec::new();
    let mut index: Vec<u64> = spans.iter().map(|&(lo, _)| lo).collect();
    loop {
        let whole = (0..rank).all(|axis| {
            let (lo, hi) = fully[axis];
            index[axis] >= lo && index[axis] < hi
        });
        if !whole {
            found.push(index.clone());
        }
        // Odometer over the touched chunk box.
        let mut axis = rank;
        loop {
            if axis == 0 {
                return found;
            }
            axis -= 1;
            index[axis] += 1;
            if index[axis] < spans[axis].1 {
                break;
            }
            index[axis] = spans[axis].0;
        }
    }
}

/// A fixed set of locks, one stripe per hash of `(array, chunk)`.
///
/// Fixed rather than a map keyed by chunk: nothing is allocated on the write
/// path, there is no map lock to contend on, and there is nothing to evict. The
/// price is that two unrelated chunks may share a stripe and serialise when they
/// need not have, which costs a write's worth of latency and no correctness.
#[derive(Debug)]
struct ChunkLocks {
    stripes: Vec<RwLock<()>>,
}

/// Enough that collisions are rare at the thread counts this crate schedules
/// (measured runs use up to 40), and small enough to be a rounding error at
/// construction.
const STRIPES: usize = 1024;

impl ChunkLocks {
    fn new() -> Self {
        Self {
            stripes: (0..STRIPES).map(|_| RwLock::new(())).collect(),
        }
    }

    /// FNV-1a over the array id and the chunk index. Any spreading hash does;
    /// what matters is that it is a pure function of the key, so two threads
    /// naming one chunk always name one stripe.
    fn stripe(array: u64, chunk: &[u64]) -> usize {
        let mut hash = 0xcbf29ce484222325u64;
        for value in std::iter::once(array).chain(chunk.iter().copied()) {
            for byte in value.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100000001b3);
            }
        }
        (hash % STRIPES as u64) as usize
    }

    /// Hold every stripe a partial write of `region` will read-modify-write.
    ///
    /// Sorted and deduplicated before acquisition, so the acquisition order is a
    /// total order over stripes and two writes with overlapping chunk sets
    /// cannot deadlock against one another.
    fn hold(&self, array: u64, region: &Region, chunk: &[usize]) -> Vec<RwLockWriteGuard<'_, ()>> {
        let mut wanted: Vec<usize> = partly_covered_chunks(region, chunk)
            .iter()
            .map(|index| Self::stripe(array, index))
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        wanted
            .into_iter()
            .map(|stripe| {
                self.stripes[stripe]
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect()
    }
}

// --------------------------------------------------------------- the array --

/// One array in the store, with everything needed to read and write it.
struct StoredArray {
    array: Stored,
    /// A stable id for the lock stripes. Distinct per array, and stable for the
    /// life of the environment.
    id: u64,
    /// Canonical identity of an attached immutable array. Created intermediates have no shared
    /// identity because another environment cannot assume that their bytes are identical.
    cache_identity: Option<String>,
    dtype: Dtype,
    /// **The image's** shape, which is the array's only when the image is the
    /// whole array. See [`Window`].
    shape: Vec<usize>,
    /// Where the image starts inside the array. `[0, 0, 0]` for every array
    /// this environment creates, because it creates them at the image's shape.
    offset: [usize; 3],
    /// Source-array axes which become the image's `[z, y, x]` axes. Created
    /// arrays and ordinary rank-three attachments use `[0, 1, 2]`. `None` is a
    /// virtual singleton: an image axis of extent one with no source axis, the
    /// `z` of a `(t, c, y, x)` array.
    axes: [Option<usize>; 3],
    /// Source-array indices held fixed while exposing a rank-three image.
    /// `None` entries are the three axes above.
    fixed: Vec<Option<usize>>,
    chunk: Vec<usize>,
    /// What this array's chunks are encoded with. Kept so that
    /// [`ZarrEnvironment::compression_at`] can answer without re-reading the
    /// metadata, and so a message can name it.
    compression: Compression,
    /// What a chunk absent from the store reads back as, when that is a value
    /// worth trusting: the declared background of an image this environment
    /// created, or the fill value of an attached array. `None` for an image
    /// stored with the unwritten sentinel, whose absent chunks are a fault
    /// rather than data.
    background: Option<f64>,
}

/// How large a chunk cache a [`ZarrEnvironment`] gets when nobody says: **as
/// large as the process's memory cap leaves after the blocks in flight**.
///
/// The figure is the [`crate::budget::process_budget`]'s total — the cap's
/// usable bytes — and the cache leases every entry from that same budget,
/// opportunistically. Compute leases its blocks in flight from it too, so the
/// two cannot both have the bytes: while the active set is small the cache may
/// grow into the rest, and when a wave of blocks needs more, the executor's
/// lease makes the cache evict ([`crate::budget::Reclaim`]). That replaces a
/// fixed quarter of the budget, which under a cap was a quarter the planner
/// had to subtract from the active set, and without one was a quarter that
/// could not grow into idle memory.
///
/// **A caller who knows their plan can still say so** with
/// [`ZarrEnvironment::with_cache`]: that capacity is then a ceiling under the
/// same shared budget.
pub fn default_cache_bytes() -> u64 {
    crate::budget::process_budget().total().max(1 << 20)
}

fn default_cache() -> Arc<ChunkCache> {
    ChunkCache::in_process_budget(default_cache_bytes())
}

/// A [`StoredArray`] as a [`RegionSource`], so that [`CachingSource::attach`]
/// has something to attach to.
///
/// The cache sits *below* `Voxels`, at the per-array chunk lattice, because a
/// cache keyed by the extent a caller asked for gives different keys over the
/// same data — a halo re-read is precisely two overlapping boxes.
/// `docs/design/cache-and-prefetch.md` §1.2 settles that placement.
struct StoredArraySource<T> {
    array: Arc<StoredArray>,
    element: std::marker::PhantomData<fn() -> T>,
}

impl<T> StoredArraySource<T> {
    fn new(array: Arc<StoredArray>) -> Self {
        Self {
            array,
            element: std::marker::PhantomData,
        }
    }
}

impl<T> RegionSource<T> for StoredArraySource<T>
where
    T: ElementOwned + VoxelElement + Send + Sync + 'static,
{
    fn shape(&self) -> &[usize] {
        &self.array.shape
    }

    fn read_region(&self, region: &Region) -> Result<ArrayD<T>> {
        let subset = self.array.subset(region)?;
        let data: Vec<T> = self
            .array
            .array
            .retrieve_array_subset(&subset)
            .map_err(Error::backend)?;
        let shape = block_shape(region)?;
        ArrayD::from_shape_vec(ndarray::IxDyn(&shape), data).map_err(|_| Error::ShapeMismatch {
            expected: region.shape.clone(),
            got: vec![],
        })
    }

    fn describe(&self) -> String {
        format!("zarr array {} {:?}", self.array.id, self.array.shape)
    }
}

impl StoredArray {
    fn create(
        store: &Arc<Store>,
        path: &str,
        id: u64,
        dtype: Dtype,
        shape: &[usize],
        chunk: &[usize],
        compression: Compression,
    ) -> Result<Self> {
        Self::create_with_background(store, path, id, dtype, shape, chunk, compression, None)
    }

    /// [`Self::create`], stored with `background` as its fill value when one is
    /// declared (see `PhaseDecomposition::background`): a chunk that is all
    /// background is then not written, and reads back the same.
    #[allow(clippy::too_many_arguments)]
    fn create_with_background(
        store: &Arc<Store>,
        path: &str,
        id: u64,
        dtype: Dtype,
        shape: &[usize],
        chunk: &[usize],
        compression: Compression,
        background: Option<f64>,
    ) -> Result<Self> {
        let fill = match background {
            Some(value) => {
                // Blocks that are all background are not written, so a chunk
                // left by an earlier run under this path would be read as this
                // run's; a background array starts from an empty prefix.
                let prefix = StorePrefix::new(format!("{}/", path.trim_start_matches('/')))
                    .map_err(Error::backend)?;
                store.erase_prefix(&prefix).map_err(Error::backend)?;
                background_fill(dtype, value)?
            }
            None => unwritten_fill(dtype)?,
        };
        let zarr_shape: Vec<u64> = shape.iter().map(|&value| value as u64).collect();
        let zarr_chunk: Vec<u64> = chunk
            .iter()
            .map(|&value| value.max(1) as u64)
            .collect::<Vec<_>>();
        let mut builder = ArrayBuilder::new(zarr_shape, zarr_chunk, zarr_data_type(dtype)?, fill);
        // Left unset for `Compression::None`, rather than set to an empty list:
        // an array built with `None` must be the array this environment built
        // before compression existed, metadata document included.
        let codecs = compression.bytes_to_bytes(dtype)?;
        if !codecs.is_empty() {
            builder.bytes_to_bytes_codecs(codecs);
        }
        let array = builder.build(store.clone(), path).map_err(Error::backend)?;
        array.store_metadata().map_err(Error::backend)?;
        Ok(Self {
            array,
            id,
            cache_identity: None,
            dtype,
            shape: shape.to_vec(),
            offset: [0, 0, 0],
            axes: [Some(0), Some(1), Some(2)],
            fixed: vec![None; 3],
            chunk: chunk.iter().map(|&value| value.max(1)).collect(),
            compression,
            background,
        })
    }

    /// Bind to an array that already exists, rather than creating one.
    ///
    /// Everything the environment needs — shape, element type, chunking, codec
    /// — is read off the array's own metadata, because the array is the
    /// authority on all four and a caller restating them is a caller who can be
    /// wrong.
    fn open(
        store: &Arc<Store>,
        path: &str,
        id: u64,
        window: Option<Window>,
        selection: Option<VolumeSelection>,
        cache_identity: Option<String>,
    ) -> Result<Self> {
        let array = ZarrArray::open(store.clone(), path).map_err(Error::backend)?;
        let array_shape: Vec<usize> = array.shape().iter().map(|&value| value as usize).collect();
        let (axes, fixed) = match selection {
            Some(selection) => selection.resolve(path, &array_shape)?,
            None if array_shape.len() == 3 => ([Some(0), Some(1), Some(2)], vec![None; 3]),
            None => {
                return Err(Error::InvalidArgument(format!(
                    "attached array {path} has rank {}; select its `[z, y, x]` axes and fix every other axis with `AttachedImage::volume`",
                    array_shape.len()
                )))
            }
        };

        let dtype = dtype_from_zarr(array.data_type(), path)?;
        // **The read lattice, which for a sharded array is the inner chunk.**
        // The cache and the alignment counters are keyed by this shape, and a
        // shard (often hundreds of MB) is the wrong unit for either: `zarrs`
        // decodes a region of a shard by its inner chunks. An attached array is
        // never written by this environment, so the write lock granularity —
        // which would be the shard — never applies to it.
        let source_chunk: Vec<usize> = crate::zarr_layout::read_chunk_shape(&array)?;
        let chunk = axes
            .iter()
            .map(|&axis| axis.map_or(1, |axis| source_chunk[axis]))
            .collect();
        let compression = compression_of(&array, path)?;
        let background = fill_as_f64(dtype, array.fill_value());

        let view_shape = axes.map(|axis| axis.map_or(1, |axis| array_shape[axis]));
        let (offset, shape) = match window {
            None => ([0, 0, 0], view_shape.to_vec()),
            Some(window) => {
                for axis in 0..3 {
                    let end = window.start[axis] + window.shape[axis];
                    if window.shape[axis] == 0 || end > view_shape[axis] {
                        return Err(Error::InvalidArgument(format!(
                            "window {:?}..{:?} does not fit inside {path}'s selected volume, which is {view_shape:?}",
                            window.start,
                            [
                                window.start[0] + window.shape[0],
                                window.start[1] + window.shape[1],
                                window.start[2] + window.shape[2],
                            ],
                        )));
                    }
                }
                (window.start, window.shape.to_vec())
            }
        };

        Ok(Self {
            array,
            id,
            cache_identity,
            dtype,
            shape,
            offset,
            axes,
            fixed,
            chunk,
            compression,
            background,
        })
    }

    /// The value `region` (image coordinates) is known to hold without reading
    /// it: every chunk under it is absent from the store and absent chunks are
    /// [`Self::background`]. One metadata lookup per chunk, no decoding.
    fn known_uniform(&self, region: &Region) -> Option<f64> {
        let background = self.background?;
        let subset = self.subset(region).ok()?;
        let chunks = self.array.chunks_in_array_subset(&subset).ok()??;
        let storage = self.array.storage();
        for indices in chunks.indices().iter() {
            let key = self.array.chunk_key(&indices);
            if zarrs::storage::ReadableStorageTraits::size_key(&*storage, &key)
                .ok()?
                .is_some()
            {
                return None;
            }
        }
        Some(background)
    }

    /// `region`, stated in the image's coordinates, in the array's.
    ///
    /// The identity for every array this environment created. For an attached
    /// one it is where the window puts it — and it is derived in **one** place
    /// so that the read, the write and the lock stripes cannot disagree about
    /// which chunks a block touches.
    fn stored_region(&self, region: &Region) -> Region {
        if self.offset == [0, 0, 0] {
            return region.clone();
        }
        let mut moved = region.clone();
        for (axis, start) in moved.start.iter_mut().enumerate() {
            *start += self.offset.get(axis).copied().unwrap_or(0);
        }
        moved
    }

    fn subset(&self, region: &Region) -> Result<ArraySubset> {
        let region = self.stored_region(region);
        let mut start = vec![0u64; self.fixed.len()];
        let mut shape = vec![1u64; self.fixed.len()];
        for (axis, fixed) in self.fixed.iter().copied().enumerate() {
            if let Some(index) = fixed {
                start[axis] = index as u64;
            }
        }
        for image_axis in 0..3 {
            match self.axes[image_axis] {
                Some(source_axis) => {
                    start[source_axis] = region.start[image_axis] as u64;
                    shape[source_axis] = region.shape[image_axis] as u64;
                }
                // A virtual singleton has one index and no source axis; any
                // region inside the image has start 0 and extent 1 on it.
                None if region.start[image_axis] == 0 && region.shape[image_axis] <= 1 => {}
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "region {:?}+{:?} leaves the virtual singleton axis {image_axis}",
                        region.start, region.shape
                    )))
                }
            }
        }
        ArraySubset::new_with_start_shape(start, shape).map_err(Error::backend)
    }

    /// Read `region` as `T`.
    ///
    /// One call, both alignments. `zarrs`'s own `retrieve_array_subset` already
    /// dispatches a region that lands exactly on one chunk to a whole-chunk
    /// decode, a region inside one chunk to a partial decode, and a multi-chunk
    /// region to a parallel per-chunk assembly — so a chunk-aligned read is the
    /// fast path without a second implementation of it here, and a second
    /// implementation is exactly the shape of the off-by-one this crate exists
    /// to remove. What is added here is the *visible* half:
    /// [`ZarrEnvironment::unaligned_reads`] counts the reads that took the
    /// partial-decode path, so a caller who can align their blocks can see
    /// whether they did.
    fn read_as<T: ElementOwned + VoxelElement>(&self, region: &Region) -> Result<Voxels> {
        self.read_as_opt::<T>(region, &zarrs::array::codec::api::CodecOptions::default())
    }

    fn read_as_opt<T: ElementOwned + VoxelElement>(
        &self,
        region: &Region,
        options: &zarrs::array::codec::api::CodecOptions,
    ) -> Result<Voxels> {
        let subset = self.subset(region)?;
        let data: Vec<T> = self
            .array
            .retrieve_array_subset_opt(&subset, options)
            .map_err(Error::backend)?;
        let shape = block_shape(region)?;
        let array = Array3::from_shape_vec((shape[0], shape[1], shape[2]), data).map_err(|_| {
            Error::ShapeMismatch {
                expected: region.shape.clone(),
                got: vec![],
            }
        })?;
        Ok(T::wrap(array))
    }

    /// Write `data` — already in C order, `region`'s extent — into `region`.
    ///
    /// `locks` is `None` only in the test that watches the race happen. There is
    /// no way to reach that from outside this module, deliberately: a guard that
    /// can be switched off in production is a guard that will be.
    ///
    /// The guards are held across `store_array_subset` and therefore across
    /// whatever `zarrs` does inside it — which, on a compressed array, includes
    /// a **decompress and a recompress of every partly covered chunk**. That is
    /// the critical section growing, not the guard weakening: the same chunks
    /// are serialised, for longer, and the write that avoids the section
    /// entirely is still the one that covers its chunks from edge to edge.
    fn write_as<T: Element>(
        &self,
        region: &Region,
        data: &[T],
        locks: Option<&ChunkLocks>,
    ) -> Result<bool> {
        let subset = self.subset(region)?;
        let stored = self.stored_region(region);
        let guards = locks.map(|locks| locks.hold(self.id, &stored, &self.chunk));
        let serialised = guards.as_ref().is_some_and(|held| !held.is_empty());
        let outcome = self
            .array
            .store_array_subset(&subset, data)
            .map_err(Error::backend);
        drop(guards);
        outcome.map(|()| serialised)
    }
}

/// The Zarr data type, as this crate's element type.
///
/// The inverse of [`zarr_data_type`], and stated as a separate function rather
/// than derived from it because the interesting half is the failure: an array
/// whose element type this crate has no buffer for is refused **by name**, at
/// the moment it is attached, rather than at the first read of the first block.
fn dtype_from_zarr(data_type: &DataType, path: &str) -> Result<Dtype> {
    for &candidate in Dtype::voxel_types() {
        if zarr_data_type(candidate)? == *data_type {
            return Ok(candidate);
        }
    }
    Err(Error::InvalidArgument(format!(
        "attached array {path} holds {:?}, which is not an element type a block can hold. \
         `float16` is the expected case and is refused for the reason `zarr_data_type` gives.",
        data_type
    )))
}

/// What an existing array is compressed with, in this environment's terms.
///
/// Read off the metadata document rather than the built codec chain: the
/// chain's contents are private, the document is `serde`, and the document is
/// what a person looking at the file sees. A `sharding_indexed` array is
/// described by the codecs **inside** its shards; `transpose`, `crc32c` and the
/// `bytes` codec are layout and integrity, not compression.
///
/// The refusal stays the point: a codec outside the list is refused here, by
/// name, at attach time, rather than as a decode error half way through a run.
fn compression_of(array: &Stored, path: &str) -> Result<Compression> {
    let metadata = serde_json::to_value(array.metadata())
        .map_err(|error| Error::backend(format!("{path}: {error}")))?;
    if metadata
        .get("zarr_format")
        .and_then(serde_json::Value::as_u64)
        == Some(2)
    {
        // Zarr v2 (OME-Zarr 0.4): one numcodecs `compressor`, or none. Its
        // configuration keys are the v3 codec's; `zlib` is described as gzip.
        let codecs = match metadata.get("compressor") {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(compressor) => {
                let mut configuration = compressor.clone();
                let id = configuration
                    .as_object_mut()
                    .and_then(|object| object.remove("id"))
                    .and_then(|id| id.as_str().map(str::to_owned))
                    .unwrap_or_default();
                let name = if id == "zlib" { "gzip".into() } else { id };
                vec![serde_json::json!({"name": name, "configuration": configuration})]
            }
        };
        return compression_of_codecs(&codecs, path);
    }
    let codecs = metadata
        .get("codecs")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            Error::InvalidArgument(format!("attached array {path} declares no codec chain"))
        })?;
    compression_of_codecs(codecs, path)
}

/// [`compression_of`] over a Zarr v3 `codecs` list, recursing into
/// `sharding_indexed`.
pub(crate) fn compression_of_codecs(
    codecs: &[serde_json::Value],
    path: &str,
) -> Result<Compression> {
    let mut found = Compression::None;
    for codec in codecs {
        let name = codec
            .as_str()
            .or_else(|| codec.get("name").and_then(serde_json::Value::as_str))
            .unwrap_or("");
        let configuration = codec.get("configuration");
        let field = |key: &str| configuration.and_then(|configuration| configuration.get(key));
        match name {
            "bytes" | "transpose" | "crc32c" => {}
            "gzip" => {
                let level = field("level")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(1) as u32;
                found = Compression::Gzip(level);
            }
            "zstd" => {
                let level = field("level")
                    .and_then(serde_json::Value::as_i64)
                    .and_then(|level| i32::try_from(level).ok())
                    .unwrap_or(0);
                let checksum = field("checksum")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                found = Compression::Zstd(level, checksum);
            }
            "blosc" => {
                let cname = field("cname")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("blosclz");
                let cname = BloscCname::parse(cname).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "attached array {path} uses blosc with unknown compressor `{cname}`"
                    ))
                })?;
                let clevel = field("clevel")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(5)
                    .min(9) as u8;
                let shuffle = match field("shuffle") {
                    None => BloscShuffle::None,
                    Some(value) => BloscShuffle::parse(value).ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "attached array {path} uses blosc with unknown shuffle {value}"
                        ))
                    })?,
                };
                found = Compression::Blosc {
                    cname,
                    clevel,
                    shuffle,
                };
            }
            "sharding_indexed" => {
                let inner = field("codecs")
                    .and_then(serde_json::Value::as_array)
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!(
                            "attached array {path} is sharded but declares no inner codecs"
                        ))
                    })?;
                found = compression_of_codecs(inner, path)?;
            }
            other => {
                return Err(Error::InvalidArgument(format!(
                    "attached array {path} uses the `{other}` codec ({codec}), which this crate \
                     does not describe. Supported: `bytes`, `transpose`, `crc32c`, `gzip`, \
                     `zstd`, `blosc`, and `sharding_indexed` around any of them."
                )))
            }
        }
    }
    Ok(found)
}

/// The sub-box of a stored array that one image is.
///
/// Three quite different needs turn out to be this one thing, which is why it
/// is a window and not three features:
///
/// * **one channel of a multi-channel array.** An OME-Zarr level is `[c, y, x]`;
///   the image is one `c`, so the window is `start = [c, 0, 0]`,
///   `shape = [1, height, width]`;
/// * **a region of a large image**, to iterate on a piece of it without
///   converting or copying a smaller one;
/// * **a pyramid level**, which is just attaching to a different array.
///
/// A window costs nothing at read time — it is an addition on the region's
/// start — and it costs at *chunk* time, which is the part worth knowing: a
/// window whose start is not a whole number of chunks makes every read a
/// partial-chunk decode. `ZarrEnvironment::unaligned_reads` counts them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// Lower corner of the image inside the array.
    pub start: [usize; 3],
    /// The image's extent.
    pub shape: [usize; 3],
}

/// A rank-three `[z, y, x]` view of a higher-rank stored array.
///
/// OME-Zarr commonly stores a level as `[c, z, y, x]` or
/// `[t, c, z, y, x]`, while blockflow deliberately presents every operation
/// with one rank-three image. `spatial_axes` names the source axes that become
/// `[z, y, x]`; `fixed` selects one index on every remaining axis.
///
/// The spatial axes must occur in increasing source order. This is the order
/// used by OME-Zarr and lets a decoded C-order subset be exposed without a
/// transpose or another full-volume allocation.
///
/// An image axis may also be a [`SpatialAxis::Singleton`]: extent one, no
/// source axis. That is how a `(t, c, y, x)` array — 2-D, no `z` — is exposed
/// as `[1, Y, X]`, rather than by naming some other source axis as `z` and
/// hoping its length is one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeSelection {
    pub axes: [SpatialAxis; 3],
    pub fixed: Vec<(usize, usize)>,
}

/// Where one image axis comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpatialAxis {
    /// This source-array axis.
    Source(usize),
    /// No source axis; the image has extent one here.
    Singleton,
}

impl VolumeSelection {
    pub fn new(spatial_axes: [usize; 3], fixed: Vec<(usize, usize)>) -> Self {
        Self {
            axes: spatial_axes.map(SpatialAxis::Source),
            fixed,
        }
    }

    /// A selection whose image axes may include virtual singletons.
    pub fn with_axes(axes: [SpatialAxis; 3], fixed: Vec<(usize, usize)>) -> Self {
        Self { axes, fixed }
    }

    fn sources(&self) -> Vec<usize> {
        self.axes
            .iter()
            .filter_map(|axis| match axis {
                SpatialAxis::Source(axis) => Some(*axis),
                SpatialAxis::Singleton => None,
            })
            .collect()
    }

    fn resolve(
        &self,
        path: &str,
        shape: &[usize],
    ) -> Result<([Option<usize>; 3], Vec<Option<usize>>)> {
        let sources = self.sources();
        if sources.is_empty()
            || sources.windows(2).any(|pair| pair[0] >= pair[1])
            || sources.iter().any(|&axis| axis >= shape.len())
        {
            return Err(Error::InvalidArgument(format!(
                "volume selection for {path} has spatial axes {:?}; the source axes must be distinct, increasing and within rank {}",
                self.axes,
                shape.len()
            )));
        }
        let mut selected = vec![None; shape.len()];
        for &(axis, index) in &self.fixed {
            if axis >= shape.len() || sources.contains(&axis) {
                return Err(Error::InvalidArgument(format!(
                    "volume selection for {path} fixes axis {axis}, but it is absent or spatial"
                )));
            }
            if index >= shape[axis] || selected[axis].replace(index).is_some() {
                return Err(Error::InvalidArgument(format!(
                    "volume selection for {path} has an invalid or repeated index {index} for axis {axis} of shape {shape:?}"
                )));
            }
        }
        for axis in 0..shape.len() {
            if !sources.contains(&axis) && selected[axis].is_none() {
                return Err(Error::InvalidArgument(format!(
                    "volume selection for {path} does not fix non-spatial axis {axis} of shape {shape:?}"
                )));
            }
        }
        let axes = self.axes.map(|axis| match axis {
            SpatialAxis::Source(axis) => Some(axis),
            SpatialAxis::Singleton => None,
        });
        Ok((axes, selected))
    }
}

/// One image of a run, bound to an array that already exists on a disk.
///
/// `dir` is the array's own directory — the thing holding its `zarr.json` —
/// rather than a path inside a shared root, because the arrays a run is handed
/// need not live together and generally do not: an OME-Zarr's level 0 and level
/// 1, or four channels of one acquisition, or an input and a mask written by a
/// different tool on a different day.
#[derive(Clone, Debug)]
pub struct AttachedImage {
    dir: PathBuf,
    window: Option<Window>,
    selection: Option<VolumeSelection>,
}

impl AttachedImage {
    /// Cached metadata and serial chunk decoding for bounded iterative reads.
    pub(crate) fn region_reader(&self) -> Result<AttachedRegionReader> {
        let array = self.open(0)?;
        // Decoding a selected channel/time can still materialize a whole
        // physical chunk. Include all axes, not just its projected z,y,x view.
        let decoded_chunk_bytes = crate::zarr_layout::read_chunk_shape(&array.array)?
            .into_iter()
            .fold(array.dtype.size_of() as u64, |bytes, d| {
                bytes.saturating_mul(d as u64)
            });
        Ok(AttachedRegionReader {
            array,
            decoded_chunk_bytes,
        })
    }
    /// The whole of the array in `dir`.
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            window: None,
            selection: None,
        }
    }

    /// A sub-box of its exposed `[z, y, x]` image. See [`Window`].
    ///
    /// This composes with [`Self::volume`]: non-spatial axes are fixed first,
    /// then the window is applied in the selected volume's coordinates.
    pub fn window(mut self, start: [usize; 3], shape: [usize; 3]) -> Self {
        self.window = Some(Window { start, shape });
        self
    }

    /// Expose a `[z, y, x]` volume from a higher-rank array.
    ///
    /// For `[t, c, z, y, x]`, channel 2 at time 0 is
    /// `volume([2, 3, 4], vec![(0, 0), (1, 2)])`.
    pub fn volume(mut self, spatial_axes: [usize; 3], fixed: Vec<(usize, usize)>) -> Self {
        self.selection = Some(VolumeSelection::new(spatial_axes, fixed));
        self
    }

    /// [`Self::volume`] with image axes that may be virtual singletons. A
    /// `(t, c, y, x)` array at channel 1, time 4 is
    /// `selected([Singleton, Source(2), Source(3)], vec![(0, 4), (1, 1)])`.
    pub fn selected(mut self, axes: [SpatialAxis; 3], fixed: Vec<(usize, usize)>) -> Self {
        self.selection = Some(VolumeSelection::with_axes(axes, fixed));
        self
    }

    /// One index of axis 0 — the channel, for an OME-Zarr `[c, y, x]` level —
    /// and the whole of the other two.
    ///
    /// `shape` is the array's `[y, x]` extent, which the caller has because it
    /// is the image they mean to process.
    pub fn plane(self, index: usize, shape: [usize; 2]) -> Self {
        self.window([index, 0, 0], [1, shape[0], shape[1]])
    }

    /// Read the image extent and element type from the array metadata.
    ///
    /// This opens only metadata and applies this image's optional window; it
    /// does not read chunk contents.
    pub fn metadata(&self) -> Result<(Dtype, [usize; 3])> {
        let array = self.open(0)?;
        let shape = block_shape(&Region::whole(&array.shape))?;
        Ok((array.dtype, shape))
    }

    /// The voxels of `shape` at `start` in this image's exposed `[z, y, x]`
    /// coordinates (after any window and selection), read straight from the
    /// array: no run, no work directory, no cache.
    ///
    /// For a caller that wants voxels on the host — a crop to inspect, one
    /// z-slab of a stored result to reduce — rather than a plan. A plan reads
    /// through its environment instead, which is what charges and caches reads.
    pub fn read_region(&self, start: [usize; 3], shape: [usize; 3]) -> Result<Voxels> {
        let array = self.open(0)?;
        let region = Region::new(&start, &shape);
        region_within(&region, &array.shape, "AttachedImage::read_region")?;
        by_dtype!(array.dtype, |Element| array.read_as::<Element>(&region))
    }

    /// The whole image, as [`Self::read_region`] reads a region.
    pub fn read(&self) -> Result<Voxels> {
        let (_, shape) = self.metadata()?;
        self.read_region([0; 3], shape)
    }

    fn open(&self, id: u64) -> Result<StoredArray> {
        let canonical = self.dir.canonicalize().map_err(Error::backend)?;
        let identity = format!(
            "zarr:{}:window={:?}:selection={:?}",
            canonical.display(),
            self.window,
            self.selection
        );
        let store = Arc::new(FilesystemStore::new(&canonical).map_err(Error::backend)?);
        StoredArray::open(
            &store,
            "/",
            id,
            self.window,
            self.selection.clone(),
            Some(identity),
        )
    }
}

pub(crate) struct AttachedRegionReader {
    array: StoredArray,
    decoded_chunk_bytes: u64,
}

impl AttachedRegionReader {
    pub(crate) fn shape(&self) -> [usize; 3] {
        std::array::from_fn(|a| self.array.shape[a])
    }

    pub(crate) fn decoded_chunk_bytes(&self) -> u64 {
        self.decoded_chunk_bytes
    }

    pub(crate) fn dtype(&self) -> Dtype {
        self.array.dtype
    }

    pub(crate) fn read(&self, region: &Region) -> Result<Voxels> {
        region_within(region, &self.array.shape, "attached region reader")?;
        let options = zarrs::array::codec::api::CodecOptions::default().with_concurrent_target(1);
        by_dtype!(self.array.dtype, |Element| self
            .array
            .read_as_opt::<Element>(region, &options))
    }
}

/// A storage-level image pyramid.
///
/// This is deliberately not a list of plan images. A [`Decomposition`] image is
/// an execution value; a multiscale level is a stored view of the same scene at a
/// different lattice, usable by a later run and by a viewer. Keeping the two
/// words apart is what lets an optimizer run one blockflow plan per level
/// without making OME-Zarr level numbering collide with workflow image
/// numbering.
#[derive(Clone, Debug)]
pub struct MultiscaleImage {
    levels: Vec<AttachedImage>,
    scale: Vec<[usize; 3]>,
}

impl MultiscaleImage {
    pub fn new(levels: Vec<AttachedImage>, scale: Vec<[usize; 3]>) -> Result<Self> {
        if levels.is_empty() {
            return Err(Error::InvalidArgument(
                "a multiscale image needs at least level 0".to_string(),
            ));
        }
        if levels.len() != scale.len() {
            return Err(Error::InvalidArgument(format!(
                "a multiscale image has {} level path(s) but {} scale entry(s)",
                levels.len(),
                scale.len()
            )));
        }
        if scale[0] != [1, 1, 1] {
            return Err(Error::InvalidArgument(format!(
                "multiscale level 0 must have scale [1, 1, 1], got {:?}",
                scale[0]
            )));
        }
        for (index, factor) in scale.iter().enumerate() {
            if factor.contains(&0) {
                return Err(Error::InvalidArgument(format!(
                    "multiscale level {index} has scale {factor:?}; scale factors are positive"
                )));
            }
        }
        Ok(Self { levels, scale })
    }

    pub fn levels(&self) -> &[AttachedImage] {
        &self.levels
    }

    pub fn scale(&self) -> &[[usize; 3]] {
        &self.scale
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    pub fn level(&self, index: usize) -> Option<&AttachedImage> {
        self.levels.get(index)
    }
}

/// How to build storage pyramid levels from a full-resolution image.
#[derive(Clone, Debug, PartialEq)]
pub struct PyramidSpec {
    factors: Vec<[usize; 3]>,
    chunk: Option<[usize; 3]>,
    physical: Option<PhysicalFrame>,
}

/// Where a pyramid's level 0 sits in physical space, for its OME metadata.
///
/// Per axis in `[z, y, x]` order: the size of one voxel and the position of the
/// centre of voxel 0, both in `unit`. A coarser level's voxel is the block mean
/// of `factor` level-0 voxels, so its scale is `factor * voxel_size` and its
/// first voxel's centre sits half a block in, at
/// `origin + (factor - 1) / 2 * voxel_size`. Boolean pyramids select the first
/// sample instead and retain `origin`. Without a physical frame, the same
/// rules apply with unit pitch and a zero level-zero origin.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalFrame {
    pub voxel_size: [f64; 3],
    pub origin: [f64; 3],
    /// An OME unit name such as `"micrometer"`; `None` writes no unit.
    pub unit: Option<String>,
}

impl PhysicalFrame {
    /// `voxel_size` per axis, voxel 0 at the origin.
    pub fn new(voxel_size: [f64; 3], unit: Option<&str>) -> Self {
        Self {
            voxel_size,
            origin: [0.0; 3],
            unit: unit.map(str::to_owned),
        }
    }

    #[must_use]
    pub fn with_origin(mut self, origin: [f64; 3]) -> Self {
        self.origin = origin;
        self
    }
}

impl PyramidSpec {
    /// Per-step decimation factors. Level 0 is implicit, so `[[2, 2, 2]; 3]`
    /// builds levels 0, 1, 2 and 3.
    pub fn new(factors: Vec<[usize; 3]>) -> Result<Self> {
        if factors
            .iter()
            .any(|factor| factor.contains(&0) || factor == &[1, 1, 1])
        {
            return Err(Error::InvalidArgument(format!(
                "pyramid decimation factors must be positive and must shrink at least one axis, \
                 got {factors:?}"
            )));
        }
        Ok(Self {
            factors,
            chunk: None,
            physical: None,
        })
    }

    pub fn powers_of_two(levels: usize) -> Result<Self> {
        if levels == 0 {
            return Err(Error::InvalidArgument(
                "a pyramid with zero levels has no base image".to_string(),
            ));
        }
        Self::new(vec![[2, 2, 2]; levels.saturating_sub(1)])
    }

    #[must_use]
    pub fn with_chunk(mut self, chunk: [usize; 3]) -> Self {
        self.chunk = Some(chunk);
        self
    }

    /// Write physical scale, translation and unit into the image's metadata
    /// instead of the default unit voxels.
    #[must_use]
    pub fn with_physical(mut self, frame: PhysicalFrame) -> Self {
        self.physical = Some(frame);
        self
    }

    pub fn physical(&self) -> Option<&PhysicalFrame> {
        self.physical.as_ref()
    }

    pub fn levels(&self) -> usize {
        self.factors.len() + 1
    }

    pub fn factors(&self) -> &[[usize; 3]] {
        &self.factors
    }
}

// ---------------------------------------------------------- the environment --

/// Images as Zarr v3 arrays under one root.
///
/// The storage counterpart of `ArrayEnvironment`, and held to the same standard:
/// `tests/zarr_env.rs` runs the same chains over the same data through both and
/// asserts the outputs agree voxel for voxel.
pub struct ZarrEnvironment {
    root: PathBuf,
    store: Arc<Store>,
    volume: [usize; 3],
    /// **Image 0's chunking, and nothing else's.**
    ///
    /// Image 0 is the workflow input: somebody else's array, arriving with the
    /// layout it already has, read by this run and written by nobody. It is the
    /// one image the chunk-exclusive invariant says nothing about, which is why
    /// a caller states it and every other image derives one.
    input_chunk: [usize; 3],
    /// A layout dictated for the **output** image, when a caller has downstream
    /// consumers to satisfy.
    ///
    /// `None` — the default — means the output image is chunked like every other
    /// image a phase writes: derived from the block grid that writes it. Saying
    /// otherwise is a real constraint and is treated as one: the block grid then
    /// has to be a whole multiple of it, and a plan where it is not is refused by
    /// `prepare` rather than quietly given straddling writes.
    output_chunk: Option<[usize; 3]>,
    /// An existing array — or one selected plane of one — that the published
    /// output is written into instead of an array this environment creates.
    /// See [`Self::with_output_target`].
    output_target: Option<AttachedImage>,
    /// The image `prepare` bound to `output_target`; `usize::MAX` for none.
    targeted: AtomicUsize,
    /// Image `l` at index `l`. Image 0 exists from construction; `prepare` adds
    /// the rest, because only the plan knows their shapes and element types.
    images: RwLock<Vec<Arc<StoredArray>>>,
    /// The arrays the run was handed besides its input, in the order they were
    /// handed over: `supplied[i]` is `ImageId::supplied(i)`.
    ///
    /// Beside `images` rather than appended to it because the two are addressed
    /// in disjoint ranges and `images` is indexed by the image number. Written
    /// once, by the constructor, and never again: no phase writes a supplied
    /// input and nothing frees one.
    supplied: RwLock<Vec<Arc<StoredArray>>>,
    /// Images erased from the store by `discard_image`. Held separately from
    /// `images` because the fact worth recording is "this was freed", and an
    /// absent handle would be indistinguishable from one `prepare` never made.
    discarded: RwLock<BTreeSet<usize>>,
    /// The arrays ops write beside their primary result, by declared name.
    ///
    /// A `BTreeMap` rather than a `HashMap` so that iteration is declaration
    /// order, matching `ArrayEnvironment`.
    side: RwLock<BTreeMap<String, Arc<StoredArray>>>,
    /// Which image is stored with which codec. Consulted by `prepare`, which is
    /// where every image but image 0 is created.
    compression: CompressionPolicy,
    locks: ChunkLocks,
    /// Writes that had to read-modify-write at least one chunk, and reads that
    /// could not be served by whole-chunk decodes. Diagnostics, not correctness:
    /// both are zero for a decomposition whose blocks land on the chunk grid.
    serialised_writes: AtomicU64,
    unaligned_reads: AtomicU64,
    counters: EnvCounters,
    /// On disk, to match the images. An environment whose volumes are shared
    /// between processes must not offer fragments that are not.
    sidecars: Sidecars,
    /// The read-through chunk cache. `None` only if a caller asked for none.
    ///
    /// **On by default**, at [`default_cache_bytes`], on the measurement in
    /// `tests/zarr_cache.rs`:
    /// `a_bigger_cache_reads_strictly_fewer_bytes_from_the_store` shows that on
    /// a plan of overlapping halo windows a cache holding the volume reads
    /// **3.09x fewer bytes** from the store than one holding a single chunk,
    /// and at that capacity reads every byte exactly once. A halo re-read is a
    /// read this crate *knows* is coming, so declining to hold the bytes for it
    /// is choosing to fetch them twice. [`Self::without_cache`] is the way out,
    /// and it says what it costs.
    cache: Option<Arc<ChunkCache>>,
    /// The [`CachingSource`] registered for each cacheable image, type-erased
    /// because its element type is the image's `Dtype` and that is not known
    /// until the `by_dtype!` dispatch inside [`Environment::read`].
    ///
    /// Erased with `Any` rather than an enum over the eleven widths: the
    /// downcast is checked, it happens where `T` is already fixed statically by
    /// the macro, and an enum here would be a second place the dtype list has to
    /// be kept complete.
    cached: RwLock<BTreeMap<usize, (crate::cache::ArrayId, Arc<dyn std::any::Any + Send + Sync>)>>,
    /// The prefetcher, or `None`. Requires a cache: there is nowhere to put a
    /// chunk fetched ahead without one.
    prefetcher: Option<Prefetcher>,
    /// How far down a submitted plan to reach. See [`Self::with_prefetch`] for
    /// why this is a different number from the prefetcher's thread count.
    lookahead: usize,
}

impl ZarrEnvironment {
    /// Create the store at `root` and write `input` as image 0.
    ///
    /// `root` is created if it does not exist. The remaining images are not
    /// created here — [`Environment::prepare`] does that, from the plan, because
    /// a phase owns its volume, its element type **and its chunking** and this
    /// constructor knows none of the three.
    ///
    /// `chunk` is image 0's, and image 0's only. It used to be every image's,
    /// which made the storage's grid an input to every write the plan made; see
    /// [`chunk_for_block`] for what replaced it and [`Self::with_output_chunk`]
    /// for the one case where a caller still dictates one.
    ///
    /// Compression is [`CompressionPolicy::derived`]: every image is stored as
    /// [`Compression::for_dtype`] of its own element type. See
    /// [`Self::create_with_compression`] to say otherwise.
    pub fn create(root: impl Into<PathBuf>, input: &Voxels, chunk: [usize; 3]) -> Result<Self> {
        Self::create_with_compression(root, input, chunk, CompressionPolicy::derived())
    }

    /// Build a storage-level multiscale image rooted at `root`.
    ///
    /// The arrays are written as `root/0`, `root/1`, ... and a root
    /// `zarr.json` records OME-Zarr-style `multiscales` metadata. This is not a
    /// workflow environment: no plan image is named here, and no execution image
    /// path (`level<N>`) is created. A caller that wants to process one level
    /// attaches the returned [`MultiscaleImage`] level into a separate
    /// [`ZarrEnvironment::attach`] run.
    pub fn build_multiscale(
        root: impl Into<PathBuf>,
        input: &Voxels,
        spec: &PyramidSpec,
    ) -> Result<MultiscaleImage> {
        Self::build_multiscale_with_compression(root, input, spec, CompressionPolicy::derived())
    }

    /// [`Self::build_multiscale`], with an explicit compression policy.
    ///
    /// Written by a [`MultiscaleWriter`] in slabs of whole level-0 chunk rows:
    /// each level is built from the rows handed to the one above, chunks are
    /// encoded in parallel as the cap allows, and no level is read back.
    pub fn build_multiscale_with_compression(
        root: impl Into<PathBuf>,
        input: &Voxels,
        spec: &PyramidSpec,
        compression: CompressionPolicy,
    ) -> Result<MultiscaleImage> {
        multiscale::write_resident(&root.into(), input, spec, &compression)
    }

    /// The builder [`MultiscaleWriter`] replaced, kept as the reference its
    /// bytes are checked against: one chunk at a time, each level re-read from
    /// the store to build the next.
    #[cfg(test)]
    pub(crate) fn build_multiscale_reference(
        root: impl Into<PathBuf>,
        input: &Voxels,
        spec: &PyramidSpec,
        compression: CompressionPolicy,
    ) -> Result<MultiscaleImage> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(Error::backend)?;
        let store = Arc::new(FilesystemStore::new(&root).map_err(Error::backend)?);
        let locks = ChunkLocks::new();
        let mut shape = input.shape();
        let mut chunk = spec
            .chunk
            .unwrap_or_else(|| chunk_for_extent(shape, input.dtype()));
        let image0 = StoredArray::create(
            &store,
            "/0",
            0,
            input.dtype(),
            &shape,
            &chunk,
            compression.at(0, input.dtype()),
        )?;
        let whole = Region::whole(&shape);
        by_dtype!(input.dtype(), |Element| {
            let view = input.view::<Element>()?;
            let standard = view.as_standard_layout();
            let data = standard.as_slice().expect("standard layout is contiguous");
            image0.write_as::<Element>(&whole, data, Some(&locks))?;
        });
        let mut previous = Arc::new(image0);
        let mut levels = vec![AttachedImage::at(root.join("0"))];
        let mut scales = vec![[1, 1, 1]];

        for (index, factor) in spec.factors.iter().copied().enumerate() {
            let next_shape = downsampled_shape(shape, factor, index + 1)?;
            chunk = spec
                .chunk
                .unwrap_or_else(|| chunk_for_extent(next_shape, input.dtype()));
            let next = StoredArray::create(
                &store,
                &format!("/{}", index + 1),
                (index + 1) as u64,
                input.dtype(),
                &next_shape,
                &chunk,
                compression.at(index + 1, input.dtype()),
            )?;
            write_downsampled_level(&previous, &next, factor, &next_shape, &chunk, &locks)?;
            previous = Arc::new(next);
            shape = next_shape;
            let mut cumulative = *scales.last().expect("level 0 exists");
            for axis in 0..3 {
                cumulative[axis] *= factor[axis];
            }
            scales.push(cumulative);
            levels.push(AttachedImage::at(root.join((index + 1).to_string())));
        }

        write_multiscales_metadata(&root, &scales, spec.physical(), input.dtype())?;
        MultiscaleImage::new(levels, scales)
    }

    /// Attach one level of each multiscale image as a normal run input.
    ///
    /// `inputs[0]` becomes image 0; `inputs[1..]` become supplied inputs in the
    /// usual order. The selected level of every image must have the same shape,
    /// exactly as [`Self::attach`] requires.
    pub fn attach_multiscale_level(
        work: impl Into<PathBuf>,
        inputs: &[&MultiscaleImage],
        level: usize,
    ) -> Result<Self> {
        let mut images = Vec::with_capacity(inputs.len());
        for (which, image) in inputs.iter().enumerate() {
            let Some(attached) = image.level(level) else {
                return Err(Error::InvalidArgument(format!(
                    "multiscale input {which} has {} level(s), so level {level} is absent",
                    image.len()
                )));
            };
            images.push(attached.clone());
        }
        Self::attach(work, &images)
    }

    /// Read through **no** cache at all.
    ///
    /// The default is a cache of [`default_cache_bytes`]; this is the way back
    /// to the behaviour this environment had before that default, and it costs
    /// what the measurement says: on a plan of overlapping halo windows, 3.09x
    /// the bytes off the store.
    ///
    /// Two callers legitimately want it. One is measuring the store itself —
    /// `tests/zarr_cache.rs` uses a single-chunk capacity as its no-cache
    /// baseline for exactly this reason, and a caller counting bytes wants the
    /// count to be of their plan rather than of their cache. The other is
    /// running where the memory is genuinely spoken for by something this
    /// process cannot see.
    pub fn without_cache(mut self) -> Self {
        self.cache = None;
        self.prefetcher = None;
        self
    }

    /// Use a cache owned by the surrounding process.
    ///
    /// Attached arrays use canonical storage identities, so independently opened viewer and job
    /// environments hit the same entries. Intermediates remain environment-local registrations
    /// and are invalidated on writes as before.
    pub fn with_shared_cache(mut self, cache: Arc<ChunkCache>) -> Self {
        self.cache = Some(cache);
        self.prefetcher = None;
        self.cached
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self
    }

    /// Read through a chunk cache of at most `capacity_bytes`.
    ///
    /// Every image is cached, intermediates included; see
    /// [`Environment::write`] for what keeps a written one from going stale.
    ///
    /// # Why this exists on `ZarrEnvironment` and on no other
    ///
    /// The same note's §1.3 refuses the alternatives by name, and both refusals
    /// are kept:
    ///
    /// * **`ArrayEnvironment` must not be cached at all.** Its read is a slice
    ///   copy out of a volume already entirely resident, so a cache over it
    ///   would hold a second copy of bytes the process has — the opposite of
    ///   the purpose. `tests/halo_cost.rs` measured what warmth is worth there
    ///   (`0.309x` at `32^3`, `0.687x` at `64^3`) and that discount belongs to
    ///   the **CPU** cache, which no software cache can add to.
    /// * **`AccountingEnvironment` must not be cached**, because it fabricates:
    ///   a cache in front of it would report hits against data never read, and
    ///   the distributed locality harness would start measuring the cache
    ///   instead of the handout.
    pub fn with_cache(mut self, capacity_bytes: u64) -> Self {
        // A ceiling, under the process budget every other cache and the
        // executor's blocks in flight share: see [`default_cache_bytes`].
        self.cache = Some(ChunkCache::in_process_budget(capacity_bytes));
        self
    }

    /// Fetch coming reads ahead, on `depth` threads.
    ///
    /// **Requires a cache**, and refuses without one by name rather than
    /// silently doing nothing: there is nowhere to put a chunk fetched ahead,
    /// so a prefetcher without a cache is a thread pool that discards its work.
    ///
    /// # Two levers, and they are not the same number
    ///
    /// This is worth stating because one word covers both and they behave
    /// differently:
    ///
    /// * **`threads`** — how many fetches are in flight at once.
    ///   [`Prefetcher::new`]'s own `depth`. One thread hides latency against
    ///   compute; several are genuinely several concurrent requests to storage,
    ///   which on a networked filesystem is a throughput gain and not only a
    ///   latency one.
    /// * **`lookahead`** — how far down the plan a submission reaches, through
    ///   [`BlockPlan::head`]. This is what decides how early a chunk arrives,
    ///   and therefore how likely it is to be evicted before the block that
    ///   wanted it runs.
    ///
    /// **The simulator's answer is about `lookahead` and not about `threads`.**
    /// Scheduler sweeps found `1` optimal in every configuration where prefetch
    /// can act at all, `2` already behind it, and `4` and up worse than not
    /// prefetching — two mechanisms, a prefetched chunk evicting one that was
    /// about to be used, and a run of
    /// fetches ahead making the next demand fetch queue behind all of it. That
    /// model has **one serial IO channel and therefore cannot say anything about
    /// `threads` at all**, which is exactly the quantity a real store's
    /// concurrency would decide.
    ///
    /// So: take the lookahead figure as a starting point and measure `threads`
    /// here, against `PrefetchStats` and the cache's waste counters.
    pub fn with_prefetch(mut self, threads: usize, lookahead: usize) -> Result<Self> {
        let Some(cache) = self.cache.as_ref() else {
            return Err(Error::InvalidArgument(
                "a prefetcher needs a cache to fetch into — without one it is a pool of threads                  that read bytes and discard them. Call `with_cache` first, with the budget the                  prefetched chunks are to be held in."
                    .to_string(),
            ));
        };
        self.prefetcher = Some(Prefetcher::new(Arc::clone(cache), threads));
        self.lookahead = lookahead;
        Ok(self)
    }

    /// What the prefetcher has done, or `None` where there is none.
    pub fn prefetch_stats(&self) -> Option<crate::prefetch::PrefetchStats> {
        self.prefetcher.as_ref().map(|p| p.stats())
    }

    /// Block until the prefetcher has nothing queued or in flight.
    ///
    /// **For a caller reading counters, and for nothing else.** `Prefetcher`
    /// runs on its own threads and its own doc is explicit that a reader which
    /// waited for it would be the coupling the component exists to avoid — so
    /// this is not on the read path and must not become one. What it is for is
    /// the other thing that doc names: a test, where the counters have to be
    /// about a *finished* run rather than about the instant the assertion was
    /// reached.
    ///
    /// Without it a stats assertion is a race against a background thread, and
    /// one that a fast machine wins and a loaded CI runner loses:
    /// `the_prefetch_sweep_has_a_control_at_both_ends` passed here and failed
    /// there, on the arm whose whole claim is that *something* was fetched
    /// ahead. Its own comment said to drain; there was nothing to call.
    pub fn drain_prefetch(&self) {
        if let Some(prefetcher) = &self.prefetcher {
            prefetcher.drain();
        }
    }

    /// What the cache has done, or `None` where there is no cache.
    ///
    /// **The counter that makes a cached run checkable.** A cached run and an
    /// uncached one must produce identical voxels, which is necessary and not
    /// sufficient: identical voxels are also what a cache that never serves
    /// anything produces. `hits` is what separates the two.
    pub fn cache_stats(&self) -> Option<CacheStats> {
        self.cache.as_ref().map(|cache| cache.stats())
    }

    /// Whether `image` may be read through the cache.
    ///
    /// **Every image**, intermediates included: the image phase `N` writes is
    /// read by phase `N + 1` **with a halo**, so it is re-read exactly the way
    /// the source is, and
    /// `a_bigger_cache_reads_strictly_fewer_bytes_from_the_store` measures what
    /// that is worth on the source at 3.09x. What makes it safe is that
    /// [`Environment::write`] invalidates what it writes — see there for why it
    /// does so on *both* sides of the write rather than relying on phase order,
    /// and [`ChunkCache::invalidate`] for the per-array invalidation this needs.
    fn cacheable(&self, _image: usize) -> bool {
        self.cache.is_some()
    }

    /// Drop the cached chunks `region` of `image` touches, if it is cached.
    ///
    /// `Ok(0)` where there is no cache, the image was never registered with one,
    /// or nothing of it was resident — all three are "nothing to do" and none is
    /// an error.
    fn invalidate(&self, image: usize, region: &Region) -> Result<usize> {
        let Some(cache) = self.cache.as_ref() else {
            return Ok(0);
        };
        let registered = self
            .cached
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some((id, _)) = registered.get(&image) else {
            return Ok(0);
        };
        cache.invalidate(*id, region)
    }

    /// The registered [`CachingSource`] for `image`, registering it on first use.
    ///
    /// `None` where there is no cache, which is the caller's signal to read
    /// directly.
    fn caching_source<T>(
        &self,
        image: usize,
        array: &Arc<StoredArray>,
    ) -> Option<Arc<CachingSource<T>>>
    where
        T: ElementOwned + VoxelElement + CacheElement + Send + Sync + 'static,
    {
        if !self.cacheable(image) {
            return None;
        }
        {
            let registered = self
                .cached
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some((_, any)) = registered.get(&image) {
                // The downcast cannot fail: `T` is fixed by the `by_dtype!`
                // dispatch on this array's own `dtype`, and an array's dtype
                // does not change. It is still checked rather than assumed —
                // a `None` here reads as "not cached" and costs a direct read,
                // where an `unwrap` would cost the run.
                return any.clone().downcast::<CachingSource<T>>().ok();
            }
        }
        let cache = self.cache.as_ref()?;
        let chunk =
            // **The array's own chunk shape, and it has to be.** A cache whose
            // lattice differs from the store's decodes units the store does not
            // hold, so every entry would be a partial chunk assembled from
            // several — which is the shape `cache.rs` refuses by name. The value
            // exists here because `StoredArray` keeps it.
            &array.chunk;
        // `Tier::Decoded`, `retain: true` — the default, and stated rather
        // than taken.
        //
        // **Decoded is right for the read this serves.** A halo re-read
        // wants the neighbour's chunks back without paying the codec again,
        // and this cache only ever holds the source, which is read many
        // times over.
        //
        // The alternative is real and is not chosen: `Tier::Encoded` holds
        // roughly **19.7x** more chunks in the same bytes on a compressed
        // `bool` volume, per `cache.rs`'s own figure, at a decode per hit.
        // That trade is worth making where the volume is far larger than
        // the budget and the codec is cheap, and it is a per-array decision
        // — which is exactly why `ArrayPolicy` is a parameter. Choosing it
        // per image needs a measurement this file does not have.
        let policy = ArrayPolicy::default();
        let backend = StoredArraySource::<T>::new(Arc::clone(array));
        let source = if let Some(identity) = array.cache_identity.as_deref() {
            CachingSource::<T>::attach_shared(Arc::clone(cache), identity, chunk, policy, backend)
        } else {
            CachingSource::<T>::attach(
                Arc::clone(cache),
                &format!("environment-{}-image-{image}", self.root.display()),
                chunk,
                policy,
                backend,
            )
        }
        .ok()?;
        let source = Arc::new(source);
        let mut registered = self
            .cached
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Another thread may have registered while this one built; keep theirs,
        // so the cache holds one entry per image rather than one per race.
        let entry = registered.entry(image).or_insert_with(|| {
            (
                source.array(),
                source.clone() as Arc<dyn std::any::Any + Send + Sync>,
            )
        });
        entry.1.clone().downcast::<CachingSource<T>>().ok()
    }

    /// [`Self::create`], with the codec of every image said explicitly.
    ///
    /// The policy is kept for the life of the environment, because
    /// [`Environment::prepare`] creates images 1..=n later and has to ask it the
    /// same question this constructor asks it about image 0.
    pub fn create_with_compression(
        root: impl Into<PathBuf>,
        input: &Voxels,
        chunk: [usize; 3],
        compression: CompressionPolicy,
    ) -> Result<Self> {
        let root = root.into();
        std::fs::create_dir_all(&root).map_err(Error::backend)?;
        let store = Arc::new(FilesystemStore::new(&root).map_err(Error::backend)?);
        let volume = input.shape();
        let image0 = StoredArray::create(
            &store,
            &image_path(0),
            0,
            input.dtype(),
            &volume,
            &chunk,
            compression.at(0, input.dtype()),
        )?;
        let locks = ChunkLocks::new();
        let whole = Region::whole(&volume);
        by_dtype!(input.dtype(), |Element| {
            let view = input.view::<Element>()?;
            // `Cow`, so a block that is already contiguous — which every
            // `Voxels` this crate builds is — costs nothing here.
            let standard = view.as_standard_layout();
            let data = standard.as_slice().expect("standard layout is contiguous");
            image0.write_as::<Element>(&whole, data, Some(&locks))?;
        });
        let sidecars = Sidecars::new(FileSidecars::at(root.join("sidecars"))?);
        Ok(Self {
            root,
            store,
            volume,
            input_chunk: chunk,
            output_chunk: None,
            output_target: None,
            targeted: AtomicUsize::new(usize::MAX),
            images: RwLock::new(vec![Arc::new(image0)]),
            supplied: RwLock::new(Vec::new()),
            side: RwLock::new(BTreeMap::new()),
            discarded: RwLock::new(BTreeSet::new()),
            compression,
            locks,
            serialised_writes: AtomicU64::new(0),
            unaligned_reads: AtomicU64::new(0),
            counters: EnvCounters::default(),
            sidecars,
            cache: Some(default_cache()),
            cached: RwLock::new(BTreeMap::new()),
            prefetcher: None,
            lookahead: 0,
        })
    }

    /// **Bind to arrays that already exist**, instead of writing one in.
    ///
    /// Every other constructor here takes `input: &Voxels` — the whole of image
    /// 0, in memory. For a crate whose subject is out-of-core execution that is
    /// a gap with a sharp edge: the one case it cannot start from is data that
    /// is already too large to hold, which is the case it exists for. A slide at
    /// `66048 x 157440 x 4` is 41 GB before anything is computed.
    ///
    /// `images[0]` is image 0 and `images[1..]` are the supplied inputs, in
    /// order, exactly as [`Self::create_with_inputs`] arranges them — including
    /// the rule that a supplied input is read at the reading block's own fetch
    /// region and so must be in image 0's coordinate space, which is checked
    /// here.
    ///
    /// `work` is where everything the *run* creates goes: the intermediate
    /// images `prepare` makes, the side outputs, the sidecars. It is separate
    /// from the attached arrays' own directories, and deliberately: writing
    /// `level1` into somebody's OME-Zarr would leave an array beside its
    /// pyramid that no `multiscales` mentions.
    ///
    /// Nothing about a run changes: an attached image is read, charged and
    /// priced exactly as a created one is, and `tests/zarr_env.rs` asserts that
    /// a chain over an array written by `create` and re-opened by `attach`
    /// produces what the same chain produces without the round trip.
    pub fn attach(work: impl Into<PathBuf>, images: &[AttachedImage]) -> Result<Self> {
        Self::attach_with_compression(work, images, CompressionPolicy::derived())
    }

    /// [`Self::attach`], with the codec policy for the images the *run*
    /// creates. The attached arrays keep whatever they were written with, which
    /// is read off them and reported by [`Self::compression_at`].
    pub fn attach_with_compression(
        work: impl Into<PathBuf>,
        images: &[AttachedImage],
        compression: CompressionPolicy,
    ) -> Result<Self> {
        let Some((first, rest)) = images.split_first() else {
            return Err(Error::InvalidArgument(
                "attach: no images. A run reads image 0, so there is at least one.".to_string(),
            ));
        };

        let work = work.into();
        std::fs::create_dir_all(&work).map_err(Error::backend)?;
        let store = Arc::new(FilesystemStore::new(&work).map_err(Error::backend)?);

        let image0 = first.open(0)?;
        let volume: [usize; 3] = [image0.shape[0], image0.shape[1], image0.shape[2]];
        let input_chunk: [usize; 3] = [image0.chunk[0], image0.chunk[1], image0.chunk[2]];

        let mut supplied = Vec::with_capacity(rest.len());
        for (which, image) in rest.iter().enumerate() {
            // Ids are the array's identity for the lock stripes. Attached
            // arrays are never written, but two of them may be windows on one
            // file, and an id that collided would serialise writes to unrelated
            // intermediates.
            let array = image.open(u64::MAX - which as u64)?;
            if array.shape != image0.shape {
                return Err(Error::InvalidArgument(format!(
                    "attach: {} is {:?} and image 0 is {:?}. A supplied input is read at the \
                     reading block's own fetch region, so it is in image 0's coordinate space and \
                     no other — window it to that extent if the array is larger.",
                    describe_image(ImageId::supplied(which).index()),
                    array.shape,
                    image0.shape
                )));
            }
            supplied.push(Arc::new(array));
        }

        let sidecars = Sidecars::new(FileSidecars::at(work.join("sidecars"))?);
        Ok(Self {
            root: work,
            store,
            volume,
            input_chunk,
            output_chunk: None,
            output_target: None,
            targeted: AtomicUsize::new(usize::MAX),
            images: RwLock::new(vec![Arc::new(image0)]),
            supplied: RwLock::new(supplied),
            side: RwLock::new(BTreeMap::new()),
            discarded: RwLock::new(BTreeSet::new()),
            compression,
            locks: ChunkLocks::new(),
            serialised_writes: AtomicU64::new(0),
            unaligned_reads: AtomicU64::new(0),
            counters: EnvCounters::default(),
            sidecars,
            cache: Some(default_cache()),
            cached: RwLock::new(BTreeMap::new()),
            prefetcher: None,
            lookahead: 0,
        })
    }

    /// [`Self::create`], **and the arrays the run is handed besides its input**.
    ///
    /// `supplied[i]` becomes [`ImageId::supplied(i)`] and is written to
    /// `root/input{i}` with the same chunking and codec image 0 gets. It is a
    /// image like any other — read through `Environment::read` at the reading
    /// block's own fetch region, charged the same bytes, named by a
    /// `Chain::Source` leaf or a `BlockOp::source_input` — with the one
    /// difference that no phase writes it and nothing can rebuild it, so a write
    /// to it and a discard of it are both refused by name.
    ///
    /// Their shapes are checked against image 0's here rather than at
    /// `prepare`, because a reach-0 operand is read at the reading block's fetch
    /// region and this constructor already holds both arrays. Their element
    /// types are their own, and `prepare` checks each against what the plan's
    /// readers declared — which is the first moment a plan exists to be checked
    /// against.
    ///
    /// [`ImageId::supplied(i)`]: crate::assemble::ImageId::supplied
    pub fn create_with_inputs(
        root: impl Into<PathBuf>,
        input: &Voxels,
        supplied: &[&Voxels],
        chunk: [usize; 3],
    ) -> Result<Self> {
        let env = Self::create(root, input, chunk)?;
        let volume = input.shape();
        let mut held = Vec::with_capacity(supplied.len());
        for (which, array) in supplied.iter().enumerate() {
            if array.shape() != volume {
                return Err(Error::InvalidArgument(format!(
                    "zarr environment: {} is {:?} and its input is {volume:?}. A supplied input \
                     is read at the reading block's own fetch region, so it is in image 0's \
                     coordinate space and no other.",
                    describe_image(ImageId::supplied(which).index()),
                    array.shape()
                )));
            }
            let stored = StoredArray::create(
                &env.store,
                &input_path(which),
                0,
                array.dtype(),
                &volume,
                &chunk,
                env.compression.at(0, array.dtype()),
            )?;
            let whole = Region::whole(&volume);
            by_dtype!(array.dtype(), |Element| {
                let view = array.view::<Element>()?;
                let standard = view.as_standard_layout();
                let data = standard.as_slice().expect("standard layout is contiguous");
                stored.write_as::<Element>(&whole, data, Some(&env.locks))?;
            });
            held.push(Arc::new(stored));
        }
        *env.supplied
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = held;
        Ok(env)
    }

    /// Where the arrays live.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Dictate the **output** image's chunking, for a consumer outside the run.
    ///
    /// This is the one place a chunk grid is allowed to constrain a block grid
    /// rather than the other way round, and it is stated as a builder call so
    /// that a plan carrying the constraint is visible in a grep. The cost is
    /// real: the last phase's blocks must then be whole multiples of `chunk` on
    /// every axis, and [`Environment::prepare`] refuses the plan if they are
    /// not, naming the chunk and the two blocks that would share it.
    ///
    /// There is deliberately no equivalent for an internal image. Nobody outside
    /// the run reads one, so a layout for it could only be a preference, and a
    /// preference that can make a plan illegal is worse than no knob.
    #[must_use]
    pub fn with_output_chunk(mut self, chunk: [usize; 3]) -> Self {
        self.output_chunk = Some(chunk);
        self
    }

    /// Write the published output into `target` — an array that already
    /// exists, typically one plane of a higher-rank staging array selected with
    /// [`AttachedImage::selected`] — instead of an array of this environment's
    /// own.
    ///
    /// This is how one frame of a time series writes its labels straight into
    /// plane `t` of a `[t, y, x]` array: the result is produced once, where it
    /// will be published, with no copy afterwards. The target is **owned by
    /// the run**, not an attached input made writable: it must be distinct
    /// from every input, and the caller is responsible for no other run
    /// writing the same chunks at the same time — for a time series, a stored
    /// time chunk of one makes every plane its own set of chunks.
    ///
    /// The target's selected chunk shape becomes the dictated output layout,
    /// exactly as [`Self::with_output_chunk`], so a plan whose last-phase
    /// blocks would share a chunk is refused by `prepare`. Sharded targets are
    /// refused: their write unit is the shard, which this environment's chunk
    /// locks do not model. `prepare` also checks the element type and extent.
    pub fn with_output_target(mut self, target: AttachedImage) -> Result<Self> {
        let array = target.open(u64::MAX)?;
        let metadata = serde_json::to_value(array.array.metadata()).map_err(Error::backend)?;
        let sharded = metadata
            .get("codecs")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|codecs| {
                codecs.iter().any(|codec| {
                    codec.get("name").and_then(serde_json::Value::as_str)
                        == Some("sharding_indexed")
                })
            });
        if sharded {
            return Err(Error::InvalidArgument(format!(
                "output target {} is sharded; write into an unsharded staging array and reshard \
                 when publishing",
                target.dir.display()
            )));
        }
        let canonical = target.dir.canonicalize().map_err(Error::backend)?;
        for input in self
            .supplied
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .chain(self.images_guard().iter().take(1))
        {
            if input.cache_identity.as_deref().is_some_and(|identity| {
                identity.starts_with(&format!("zarr:{}:", canonical.display()))
            }) {
                return Err(Error::InvalidArgument(format!(
                    "output target {} is also an input of this run",
                    canonical.display()
                )));
            }
        }
        let chunk = [array.chunk[0], array.chunk[1], array.chunk[2]];
        self.output_chunk = Some(chunk);
        self.output_target = Some(target);
        Ok(self)
    }

    /// The chunk shape this environment will give each image of `decomposition`,
    /// indexed by image.
    ///
    /// Public so that a caller can check a plan **before** running it: pair it
    /// with [`check_chunk_exclusive_writes`] and the refusal `prepare` would
    /// have raised is available while there is still time to choose another
    /// block grid.
    pub fn chunk_plan(&self, decomposition: &Decomposition) -> Vec<[usize; 3]> {
        let mut chunks = Vec::with_capacity(decomposition.n_images());
        chunks.push(self.input_chunk);
        for image in 1..decomposition.n_images() {
            let phase = &decomposition.phases[image - 1];
            let derived = chunk_for_grid(&phase.grid, decomposition.dtype_at(image));
            chunks.push(match decomposition.image_visibility(image) {
                // Nobody outside the run reads it, so its layout is ours and the
                // invariant is free.
                Visibility::Internal => derived,
                // The output. Dictated only if a caller said so; otherwise it is
                // derived like any other image a phase writes.
                Visibility::Published => self.output_chunk.unwrap_or(derived),
            });
        }
        chunks
    }

    /// What one image's chunks are actually shaped, read off the array rather
    /// than recomputed — so it answers what was built, not what would be built
    /// now. The same argument as [`Self::compression_at`].
    pub fn chunk_at(&self, image: usize) -> Result<[usize; 3]> {
        let array = self.image_array(image)?;
        block_shape(&Region::whole(&array.chunk))
    }

    /// How many writes had to read-modify-write at least one chunk.
    ///
    /// Zero says every write covered its chunks from edge to edge and took the
    /// lock-free path. Since the chunk-exclusive invariant makes a *shared*
    /// chunk impossible for an image, what is left for this to count is the
    /// chunk that **overhangs the volume's far edge** — `zarrs` compares against
    /// the unclipped chunk extent, so a volume the chunk shape does not divide
    /// pays a decode and re-encode on its last chunk per axis. That is a cost
    /// with no hazard behind it, and it is a *performance* fact about the plan:
    /// the answer is the same either way, which is the whole design of this
    /// layer.
    pub fn serialised_writes(&self) -> u64 {
        self.serialised_writes.load(Ordering::SeqCst)
    }

    /// How many reads asked for something other than whole chunks.
    ///
    /// Such a read is correct — `zarrs` decodes the chunk and crops — but it
    /// pays a decode for data it discards, which is the over-read the block
    /// planner's alignment advice exists to avoid.
    pub fn unaligned_reads(&self) -> u64 {
        self.unaligned_reads.load(Ordering::SeqCst)
    }

    /// The one output image an output target binds, if a target was given.
    fn targeted_image(&self, decomposition: &Decomposition) -> Result<Option<usize>> {
        if self.output_target.is_none() {
            return Ok(None);
        }
        let outputs: Vec<usize> = (1..decomposition.n_images())
            .filter(|&image| {
                decomposition.image_kind(image) == crate::decomposition::ImageKind::Output
            })
            .collect();
        match outputs.as_slice() {
            [image] => Ok(Some(*image)),
            _ => Err(Error::InvalidArgument(format!(
                "an output target binds exactly one output image; this plan has {}",
                outputs.len()
            ))),
        }
    }

    fn images_guard(&self) -> std::sync::RwLockReadGuard<'_, Vec<Arc<StoredArray>>> {
        self.images
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether `image` has been erased from the store.
    pub fn is_discarded(&self, image: usize) -> bool {
        self.discarded
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains(&image)
    }

    /// One image, or an error saying how many there are.
    ///
    /// The guard is taken **once**. Reading an `RwLock` twice in one expression
    /// — which is what an `ok_or_else` closure that reaches for the length
    /// again would do — is a recursive read, and `std` is explicit that a
    /// recursive read may deadlock against a waiting writer.
    fn image_array(&self, image: usize) -> Result<Arc<StoredArray>> {
        if let Some(which) = ImageId::from(image).supplied_index() {
            let supplied = self
                .supplied
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            return match supplied.get(which) {
                Some(array) => Ok(array.clone()),
                None => Err(Error::InvalidArgument(format!(
                    "this environment was handed {} array(s) besides its input and {} was asked \
                     for; `ZarrEnvironment::create_with_inputs` is what seeds them",
                    supplied.len(),
                    describe_image(image)
                ))),
            };
        }
        if self.is_discarded(image) {
            return Err(Error::InvalidArgument(format!(
                "image {image} was discarded — the phase that reads it finished, so the plan \
                 says nothing wants it again, and its arrays are gone from the store. Pin it \
                 with `Hints::keep_images` if something does."
            )));
        }
        let images = self.images_guard();
        match images.get(image) {
            Some(array) => Ok(array.clone()),
            None => Err(Error::InvalidArgument(format!(
                "this environment holds {} image(s) and image {image} was asked for; \
                 `Environment::prepare` creates the images a plan writes, and is called once \
                 before any task",
                images.len()
            ))),
        }
    }

    /// The shape of one image, which is not `volume()` once a phase changes it.
    pub fn image_shape(&self, image: usize) -> Result<[usize; 3]> {
        let array = self.image_array(image)?;
        block_shape(&Region::whole(&array.shape))
    }

    /// The element type of one image.
    pub fn image_dtype(&self, image: usize) -> Result<Dtype> {
        Ok(self.image_array(image)?.dtype)
    }

    /// What one image's chunks are actually stored as.
    ///
    /// Read off the array rather than recomputed from the policy, so it answers
    /// what was built and not what would be built now.
    pub fn compression_at(&self, image: usize) -> Result<Compression> {
        Ok(self.image_array(image)?.compression)
    }

    /// How many bytes one image occupies on the disk.
    ///
    /// **The measurement compression exists to move**, and an accessor rather
    /// than a number in a document because it is the only honest way to compare
    /// two policies: run both and weigh the directories. Chunk files only — the
    /// `zarr.json` metadata document is excluded, because it is a fixed few
    /// hundred bytes that would swamp a small array and vanish in a large one,
    /// and either way it is not what a codec changes.
    ///
    /// A chunk nobody wrote is not a file, so this counts what was written and
    /// not what was declared. That is the same convention `EnvCounters`'
    /// `write_bytes` uses for the *uncompressed* side, which makes the pair of
    /// them a ratio without any further bookkeeping.
    pub fn stored_bytes(&self, image: usize) -> Result<u64> {
        // Named to check the image exists, so a typo is an error and not a zero.
        let _ = self.image_array(image)?;
        Ok(directory_bytes(&self.root.join(format!("level{image}"))))
    }

    /// How many bytes one side output occupies on the disk, or `None` if nothing
    /// declared that name. Same accounting as [`Self::stored_bytes`].
    pub fn stored_side_bytes(&self, name: &str) -> Option<u64> {
        let known = self
            .side
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(name);
        known.then(|| directory_bytes(&self.root.join("side").join(name)))
    }

    /// One whole image, read back.
    ///
    /// For inspection and for the byte-identity comparison; it deliberately does
    /// **not** touch the counters, which are the run's, not the assertion's.
    pub fn image(&self, image: usize) -> Result<Voxels> {
        let array = self.image_array(image)?;
        let whole = Region::whole(&array.shape);
        by_dtype!(array.dtype, |Element| array.read_as::<Element>(&whole))
    }

    /// The last image: the workflow output.
    pub fn output(&self) -> Result<Voxels> {
        let last = self.images_guard().len().saturating_sub(1);
        self.image(last)
    }

    /// One side output, by declared name, or `None` if nothing declared it.
    ///
    /// Widened to `f64` on the way out, matching `SideBuf`'s own element type
    /// and `ArrayEnvironment::side_output`'s signature. What is *stored* is the
    /// declared type — see [`Self::put_side`].
    pub fn side_output(&self, name: &str) -> Result<Option<ArrayD<f64>>> {
        let Some(array) = self
            .side
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(name)
            .cloned()
        else {
            return Ok(None);
        };
        let whole = Region::whole(&array.shape);
        let subset = array.subset(&whole)?;
        let widened = by_dtype!(array.dtype, |Element| {
            let data: Vec<Element> = array
                .array
                .retrieve_array_subset(&subset)
                .map_err(Error::backend)?;
            data.into_iter()
                .map(VoxelElement::into_f64)
                .collect::<Vec<f64>>()
        });
        ArrayD::from_shape_vec(IxDyn(&array.shape), widened)
            .map(Some)
            .map_err(Error::backend)
    }

    /// Every declared side output's name, in declaration order.
    pub fn side_output_names(&self) -> Vec<String> {
        self.side
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    /// Whether `region` covers every chunk it touches from edge to edge.
    fn aligned(&self, region: &Region, chunk: &[usize]) -> bool {
        partly_covered_chunks(region, chunk).is_empty()
    }

    /// Add to a chunk-exclusivity refusal the thing only this environment knows:
    /// whether the caller's **dictated** output layout is what made the plan
    /// illegal, and therefore which of the two grids they can move.
    ///
    /// Established by asking the guard again with that one image derived instead
    /// of dictated, rather than by reading the message it already produced. A
    /// refusal that says "drop this and the plan is legal" should have checked
    /// that it is, or it is advice that may be false — and the plan is refused
    /// either way, so the check costs nothing anybody is waiting on.
    fn blame_the_dictated_layout(
        &self,
        err: Error,
        decomposition: &Decomposition,
        chunks: &[[usize; 3]],
    ) -> Error {
        let Some(dictated) = self.output_chunk else {
            return err;
        };
        let output = decomposition.n_images() - 1;
        if output == 0 {
            return err;
        }
        let mut derived = chunks.to_vec();
        derived[output] = chunk_for_grid(
            &decomposition.phases[output - 1].grid,
            decomposition.dtype_at(output),
        );
        if check_chunk_exclusive_writes(decomposition, &derived).is_err() {
            // Something other than the dictate is wrong — an internal image
            // whose valid regions are not its phase's cores. Blaming the caller
            // for that would send them to fix the one thing that is fine.
            return err;
        }
        Error::InvalidArgument(format!(
            "{err} This plan is legal with the output image chunked {:?}, derived from the blocks \
             that write it; it is illegal only because {dictated:?} was dictated for it \
             (`with_output_chunk`). So it is the **block grid** that has to give here — and if that \
             phase's block extent is itself mandated by one of its ops (`BlockConstraint::Extent`, \
             a fixed input window), the two are hard constraints in direct collision and no \
             re-blocking resolves it: one of them must be dropped.",
            derived[output]
        ))
    }
}

/// Every chunk file under `at`, added up.
///
/// Recursive, because the default chunk key encoding nests one directory per
/// axis. `zarr.json` is skipped wherever it appears — see [`ZarrEnvironment::stored_bytes`].
/// A directory that does not exist is zero rather than an error: an array whose
/// chunks were all left unwritten is a legitimate state, and it stores nothing.
fn directory_bytes(at: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(at) else {
        return 0;
    };
    let mut total = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            total += directory_bytes(&path);
        } else if path.file_name().is_some_and(|name| name != "zarr.json") {
            total += entry.metadata().map(|meta| meta.len()).unwrap_or(0);
        }
    }
    total
}

/// `root/level0`, `root/level1`, …
///
/// A leading `/` because a Zarr node path is absolute within its store, and the
/// store's own root is the directory.
fn image_path(image: usize) -> String {
    format!("/level{image}")
}

/// `root/input<i>`: where the `i`th array handed to the run is stored.
///
/// A separate prefix from `level<n>` and not a continuation of it, because the
/// two are numbered independently — a supplied input's index does not move when
/// a phase is added — and because `discard_image` erases a `level<n>/` prefix
/// and must never be able to name one of these.
fn input_path(which: usize) -> String {
    format!("/input{which}")
}

/// `root/side/<name>`. The name is the op's declaration and is used verbatim, so
/// that what a reader finds on disk is what the plan called it.
fn side_path(name: &str) -> String {
    format!("/side/{name}")
}

// ------------------------------------------------------ derived chunking --

/// The largest chunk that is still a sensible unit to encode, decode and cache.
///
/// A chunk is the quantum of every one of those, so an oversized one is paid
/// three times over: a halo read that wants a face of it decompresses the whole
/// thing, the cache tiers cannot hold a working set of them, and a write that
/// touches part of one re-encodes all of it. Four megabytes is roughly where a
/// single chunk is still one sequential read on any store this is pointed at.
const MAX_CHUNK_BYTES: u128 = 4 << 20;

fn downsampled_shape(shape: [usize; 3], factor: [usize; 3], level: usize) -> Result<[usize; 3]> {
    let mut out = [0usize; 3];
    for axis in 0..3 {
        out[axis] = shape[axis] / factor[axis];
        if out[axis] == 0 {
            return Err(Error::InvalidArgument(format!(
                "pyramid level {level} would shrink axis {axis} from {} by factor {} to zero \
                 voxels",
                shape[axis], factor[axis]
            )));
        }
    }
    Ok(out)
}

#[cfg(test)]
fn write_downsampled_level(
    source: &StoredArray,
    target: &StoredArray,
    factor: [usize; 3],
    target_shape: &[usize],
    target_chunk: &[usize],
    locks: &ChunkLocks,
) -> Result<()> {
    let regions = chunk_regions(target_shape, target_chunk);
    by_dtype!(source.dtype, |Element| {
        for target_region in &regions {
            let source_region = source_region_for_decimation(target_region, factor);
            let input = source.read_as::<Element>(&source_region)?;
            let output = downsample_region::<Element>(&input, factor, &target_region.shape)?;
            let standard = output.as_standard_layout();
            let data = standard.as_slice().expect("standard layout is contiguous");
            target.write_as::<Element>(target_region, data, Some(locks))?;
        }
        Ok(())
    })
}

#[cfg(test)]
fn chunk_regions(shape: &[usize], chunk: &[usize]) -> Vec<Region> {
    let mut regions = Vec::new();
    let mut z = 0;
    while z < shape[2] {
        let mut y = 0;
        let dz = chunk[2].min(shape[2] - z);
        while y < shape[1] {
            let mut x = 0;
            let dy = chunk[1].min(shape[1] - y);
            while x < shape[0] {
                let dx = chunk[0].min(shape[0] - x);
                regions.push(Region::new(&[x, y, z], &[dx, dy, dz]));
                x += dx;
            }
            y += dy;
        }
        z += dz;
    }
    regions
}

#[cfg(test)]
fn source_region_for_decimation(target: &Region, factor: [usize; 3]) -> Region {
    Region::new(
        &[
            target.start[0] * factor[0],
            target.start[1] * factor[1],
            target.start[2] * factor[2],
        ],
        &[
            target.shape[0] * factor[0],
            target.shape[1] * factor[1],
            target.shape[2] * factor[2],
        ],
    )
}

fn downsample_region<T>(input: &Voxels, factor: [usize; 3], output: &[usize]) -> Result<Array3<T>>
where
    T: VoxelElement,
{
    let values = T::peek(input).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "pyramid builder read {:?}, but the typed decimator was asked for {:?}",
            input.dtype(),
            T::DTYPE
        ))
    })?;
    Ok(Array3::from_shape_fn(
        (output[0], output[1], output[2]),
        |(x, y, z)| {
            if T::DTYPE == Dtype::Bool {
                return values[[x * factor[0], y * factor[1], z * factor[2]]];
            }
            let mut sum = 0.0;
            let mut count = 0usize;
            for dz in 0..factor[2] {
                for dy in 0..factor[1] {
                    for dx in 0..factor[0] {
                        sum += values[[x * factor[0] + dx, y * factor[1] + dy, z * factor[2] + dz]]
                            .into_f64();
                        count += 1;
                    }
                }
            }
            T::nearest_from_f64(sum / count as f64)
        },
    ))
}

fn write_multiscales_metadata(
    root: &Path,
    scales: &[[usize; 3]],
    physical: Option<&PhysicalFrame>,
    dtype: Dtype,
) -> Result<()> {
    use crate::pyramid_geometry::{pyramid_axis_transform, PyramidSampling};
    let sampling = if dtype == Dtype::Bool {
        PyramidSampling::FirstSample
    } else {
        PyramidSampling::WindowCentre
    };
    let datasets = scales
        .iter()
        .enumerate()
        .map(|(index, scale)| {
            // `scale` is per axis in the arrays' own `[z, y, x]` order, the
            // order the axes below are listed in.
            let coordinates: [(f64, f64); 3] = std::array::from_fn(|axis| {
                let pitch = physical.map_or(1.0, |frame| frame.voxel_size[axis]);
                let origin = physical.map_or(0.0, |frame| frame.origin[axis]);
                pyramid_axis_transform(origin, pitch, scale[axis], sampling)
            });
            let size = coordinates.map(|(pitch, _)| pitch);
            let at = coordinates.map(|(_, origin)| origin);
            // Keep integral voxel-unit scales for backwards-compatible metadata.
            let size = if physical.is_some() {
                serde_json::json!(size)
            } else {
                serde_json::json!(scale)
            };
            let mut transformations = vec![serde_json::json!({"type": "scale", "scale": size})];
            if physical.is_some() || at.iter().any(|&value| value != 0.0) {
                transformations.push(serde_json::json!({"type": "translation", "translation": at}));
            }
            serde_json::json!({
                "path": index.to_string(),
                "coordinateTransformations": transformations
            })
        })
        .collect::<Vec<_>>();
    let axis = |name: &str| match physical {
        None => serde_json::json!({"name": name, "type": "space"}),
        Some(PhysicalFrame {
            unit: Some(unit), ..
        }) => serde_json::json!({"name": name, "type": "space", "unit": unit}),
        Some(PhysicalFrame { unit: None, .. }) => {
            serde_json::json!({"name": name, "type": "space"})
        }
    };
    let metadata = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [
                    {
                        "version": "0.5",
                        "axes": [axis("z"), axis("y"), axis("x")],
                        "datasets": datasets
                    }
                ]
            }
        }
    });
    let bytes = serde_json::to_vec_pretty(&metadata).map_err(Error::backend)?;
    std::fs::write(root.join("zarr.json"), bytes).map_err(Error::backend)
}

/// The size below which a chunk stops being worth splitting further.
///
/// Under this, the per-chunk costs — a file, a key, a codec header, an index
/// entry — start to rival the payload, and deflate has too little context to
/// find anything. So [`chunk_for_block`] will leave a chunk *above*
/// [`MAX_CHUNK_BYTES`] rather than take it below this: the byte range is a
/// preference, and the divisor lattice does not always contain a member of it.
const MIN_CHUNK_BYTES: u128 = 256 << 10;

/// **The chunk shape for an image, derived from the block grid that writes it.**
///
/// The rule, and why it is this one:
///
/// 1. **Start at the block extent.** The block grid's cores start at multiples
///    of it and its valid regions are those cores, so a chunk shape that divides
///    it exactly cannot be cut by a valid-region boundary — which is
///    [`check_chunk_exclusive_writes`] satisfied by construction rather than by
///    luck.
/// 2. **Divide it down, never off it.** A block is chosen for a memory budget
///    and is usually far too large to be one compression unit. So the extent is
///    reduced by replacing an axis with its **largest proper divisor** — a halve
///    where the extent is even, whatever the divisor lattice allows where it is
///    not — which keeps the exact-divisor property at every step, since a
///    divisor of a divisor of the block is a divisor of the block.
/// 3. **Longest axis first**, ties to the lowest axis. A chunk near cubic
///    minimises the surface a halo read has to cross, and the tie rule is there
///    so that the answer is a function of the block and not of iteration order.
/// 4. **Stop at the byte range.** Reduce while the chunk is over
///    [`MAX_CHUNK_BYTES`]; never make a reduction that would take it under
///    [`MIN_CHUNK_BYTES`]. A prime block extent has only itself and 1, so a
///    plan can land outside the range on an axis; that costs bytes moved, and
///    the alternative — a chunk that is not a divisor — costs correctness.
///
/// The element type is a term because the range is in bytes: one block holding
/// `bool` and the same block holding `float64` differ eightfold in what a chunk
/// of them costs to move, so a rule stated in voxels would be calibrated for one
/// element type and wrong for the other ten.
pub fn chunk_for_block(block: [usize; 3], dtype: Dtype) -> [usize; 3] {
    reduce_chunk(block, dtype, [false; 3])
}

/// The chunk shape for a **whole array** of `shape`: [`chunk_for_block`]'s
/// rule, except that a prime extent is halved (rounding up) rather than cut
/// to one voxel or left whole.
///
/// A block's chunk must divide the block, so a prime block extent has only
/// itself and 1 to offer; an array written whole has no such constraint (its
/// last chunk along an axis may be partial), and a one-voxel axis there is a
/// chunk of one row — `[281, 1, 570]` for a `[1686, 1839, 570]` volume —
/// which every plane read then crosses a thousand times over — or, where one
/// voxel would fall under the byte floor, a prime axis left whole and a chunk
/// far over the ceiling (`[521, 181, 163]`, 30 MB). Only the step that would
/// have gone to one changes, so any extent without a large prime factor is
/// chunked exactly as [`chunk_for_block`] chunks it.
pub fn chunk_for_extent(shape: [usize; 3], dtype: Dtype) -> [usize; 3] {
    reduce_chunk(shape, dtype, [true; 3])
}

/// The chunk shape for an image written by blocks of `grid`: an axis the grid
/// does not cut is chunked as [`chunk_for_extent`] chunks it, since no block
/// boundary crosses it, and every other axis as [`chunk_for_block`].
pub fn chunk_for_grid(grid: &crate::geometry::BlockGrid, dtype: Dtype) -> [usize; 3] {
    let counts = grid.blocks_per_axis();
    reduce_chunk(grid.block(), dtype, std::array::from_fn(|a| counts[a] <= 1))
}

/// The reduction behind [`chunk_for_block`]; on a `free` axis a step to one
/// voxel halves instead (rounding up).
fn reduce_chunk(block: [usize; 3], dtype: Dtype, free: [bool; 3]) -> [usize; 3] {
    let element = dtype.size_of().max(1) as u128;
    let bytes =
        |chunk: &[usize; 3]| chunk.iter().map(|&edge| edge as u128).product::<u128>() * element;
    let mut chunk = [block[0].max(1), block[1].max(1), block[2].max(1)];
    while bytes(&chunk) > MAX_CHUNK_BYTES {
        let mut order = [0usize, 1, 2];
        // Stable, so equal extents keep their axis order.
        order.sort_by_key(|&axis| std::cmp::Reverse(chunk[axis]));
        let mut reduced = false;
        for axis in order {
            let smaller = largest_proper_divisor(chunk[axis]);
            if smaller == chunk[axis] {
                continue;
            }
            let mut candidate = chunk;
            candidate[axis] = if smaller == 1 && free[axis] {
                chunk[axis].div_ceil(2)
            } else {
                smaller
            };
            if bytes(&candidate) < MIN_CHUNK_BYTES {
                continue;
            }
            chunk = candidate;
            reduced = true;
            break;
        }
        if !reduced {
            break;
        }
    }
    chunk
}

/// `n / smallest prime factor of n`, or `n` itself when there is no smaller
/// divisor to move to.
///
/// Trial division: the numbers here are block extents, so the loop runs a few
/// dozen times at most and is paid once per image per run.
fn largest_proper_divisor(n: usize) -> usize {
    if n <= 1 {
        return n;
    }
    let mut factor = 2;
    while factor * factor <= n {
        if n % factor == 0 {
            return n / factor;
        }
        factor += 1;
    }
    // Prime: the only proper divisor is 1.
    1
}

/// A chunk shape for an array of arbitrary rank.
///
/// A side output's rank and extent are its own — one row per object, one score
/// per class per position — so the image chunk shape does not apply and there is
/// nothing to inherit. 256 per axis is a chunk of a few megabytes at eight bytes
/// an element, which is the size the rest of this crate is tuned around, capped
/// at the extent so a small array is one chunk.
fn side_chunk(shape: &[usize]) -> Vec<usize> {
    shape.iter().map(|&dim| dim.clamp(1, 256)).collect()
}

impl Environment for ZarrEnvironment {
    fn volume(&self) -> [usize; 3] {
        self.volume
    }

    /// Create images 1..=n at the plan's per-phase volume, element type **and
    /// chunking**, and check that image 0 is what the plan says it read.
    ///
    /// Idempotent in the only sense that matters: called twice with the same
    /// plan it rebuilds the same arrays over the same metadata. It is called
    /// once, before any task.
    ///
    /// **This is where the chunk-exclusive invariant is enforced**, and it is
    /// here for the reason `check_dtypes` runs in the executor rather than in
    /// `Decomposition::check`: the plan does not know how an image is chunked and
    /// this is the first place that holds both halves. A caller who wants the
    /// answer earlier has [`Self::chunk_plan`] and
    /// [`check_chunk_exclusive_writes`].
    fn prepare(&self, decomposition: &Decomposition) -> Result<()> {
        let held = self.image_shape(0)?;
        let wanted = decomposition.volume_at(0);
        if held != wanted {
            return Err(Error::InvalidArgument(format!(
                "zarr environment holds image 0 as {held:?} and the decomposition reads it as \
                 {wanted:?}"
            )));
        }
        let held = self.image_dtype(0)?;
        let wanted = decomposition.dtype_at(0);
        if held != wanted {
            return Err(Error::InvalidArgument(format!(
                "zarr environment holds image 0 as {} and the decomposition reads it as {}",
                held.numpy_name(),
                wanted.numpy_name()
            )));
        }
        let wanted = decomposition.supplied_input_images();
        let held = self
            .supplied
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if held.len() != wanted.len() {
            return Err(Error::InvalidArgument(format!(
                "zarr environment holds {} supplied input(s) and the decomposition reads {}. \
                 `ZarrEnvironment::create_with_inputs` is what seeds them.",
                held.len(),
                wanted.len()
            )));
        }
        for (which, array) in held.iter().enumerate() {
            let image = ImageId::supplied(which).index();
            if !wanted.contains(&image) {
                return Err(Error::InvalidArgument(format!(
                    "zarr environment holds {} and the decomposition does not read it. Supplied \
                     inputs are addressed from zero in the order they are handed over, so a gap \
                     in the list moves every array after it.",
                    describe_image(image)
                )));
            }
            let shape = block_shape(&Region::whole(&array.shape))?;
            if shape != decomposition.volume_at(image) {
                return Err(Error::InvalidArgument(format!(
                    "zarr environment holds {} as {shape:?} and the decomposition reads it as \
                     {:?}",
                    describe_image(image),
                    decomposition.volume_at(image)
                )));
            }
            if array.dtype != decomposition.dtype_at(image) {
                return Err(Error::InvalidArgument(format!(
                    "zarr environment holds {} as {} and the plan's readers declare {}. Nothing \
                     folds an element type for an array no phase wrote, so the declaration is \
                     the only statement there is and it has to be the array's own.",
                    describe_image(image),
                    array.dtype.numpy_name(),
                    decomposition.dtype_at(image).numpy_name()
                )));
            }
        }
        drop(held);

        let chunks = self.chunk_plan(decomposition);
        if let Err(err) = check_chunk_exclusive_writes(decomposition, &chunks) {
            return Err(self.blame_the_dictated_layout(err, decomposition, &chunks));
        }

        let mut images = Vec::with_capacity(decomposition.n_images());
        images.push(self.image_array(0)?);
        let targeted = self.targeted_image(decomposition)?;
        self.targeted
            .store(targeted.unwrap_or(usize::MAX), Ordering::SeqCst);
        for image in 1..decomposition.n_images() {
            // The plan's own element type for this image, asked twice: once for
            // what to store and once for how. Deriving the codec here rather
            // than at construction is the whole reason the policy is per image
            // — image 0 is the only one whose type this environment knew before
            // it saw a plan.
            let dtype = decomposition.dtype_at(image);
            if Some(image) == targeted {
                let target = self
                    .output_target
                    .as_ref()
                    .expect("targeted implies a target");
                let mut array = target.open(image as u64)?;
                // Written by this run, so never shared with another
                // environment's cache under the input's identity.
                array.cache_identity = None;
                let shape = block_shape(&Region::whole(&array.shape))?;
                if shape != decomposition.volume_at(image) || array.dtype != dtype {
                    return Err(Error::InvalidArgument(format!(
                        "output target {} is {} {shape:?}; the plan's output is {} {:?}",
                        target.dir.display(),
                        array.dtype.numpy_name(),
                        dtype.numpy_name(),
                        decomposition.volume_at(image)
                    )));
                }
                images.push(Arc::new(array));
                continue;
            }
            images.push(Arc::new(StoredArray::create_with_background(
                &self.store,
                &image_path(image),
                image as u64,
                dtype,
                &decomposition.volume_at(image),
                &chunks[image],
                self.compression.at(image, dtype),
                decomposition.background_at(image),
            )?));
        }
        *self
            .images
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = images;
        Ok(())
    }

    fn read(&self, image: usize, region: &Region) -> Result<BlockBuf> {
        let array = self.image_array(image)?;
        region_within(region, &array.shape, "block-op read")?;
        // Alignment is a fact about where the read lands on the *array's* chunk
        // grid, so it is asked of the stored region. A window whose start is not
        // a whole number of chunks makes every read partial, which is a real
        // cost and one `unaligned_reads` should report rather than hide.
        if !self.aligned(&array.stored_region(region), &array.chunk) {
            self.unaligned_reads.fetch_add(1, Ordering::SeqCst);
        }
        // **The one line the cache changes.** `caching_source` answers `None`
        // for a run with no cache at all, and then this is exactly the read it
        // always was.
        let block = by_dtype!(array.dtype, |Element| {
            match self.caching_source::<Element>(image, &array) {
                Some(source) => source
                    .read_region(region)
                    .and_then(|values| {
                        values.into_dimensionality::<ndarray::Ix3>().map_err(|_| {
                            Error::ShapeMismatch {
                                expected: region.shape.clone(),
                                got: vec![],
                            }
                        })
                    })
                    .map(Element::wrap),
                None => array.read_as::<Element>(region),
            }
        })?;
        self.counters.reads.fetch_add(1, Ordering::SeqCst);
        self.counters
            .read_voxels
            .fetch_add(block.len() as u64, Ordering::SeqCst);
        self.counters
            .read_bytes
            .fetch_add(block.bytes(), Ordering::SeqCst);
        // The image's own chunk shape, not the environment's: since an image
        // derives its chunking from the phase that writes it, charging every
        // read against image 0's grid would price most of them against a grid
        // they never touch.
        self.counters.chunks_read.fetch_add(
            chunks_touched(&array.stored_region(region), &array.chunk),
            Ordering::SeqCst,
        );
        self.counters.add_resident(block.bytes());
        Ok(BlockBuf::Array(block))
    }

    /// Identical to `ArrayEnvironment::apply`, and identical on purpose: where
    /// the bytes live has nothing to do with what an op computes, and the moment
    /// this diverges the byte-identity claim stops being about storage.
    /// Both entry points, one body: see `crate::env::apply_chain_to_block`.
    fn apply(
        &self,
        slot: &Chain,
        input: &BlockBuf,
        sources: &[(usize, BlockBuf)],
        at: &Placement,
    ) -> Result<BlockBuf> {
        self.apply_sliced(slot, input, sources, at, 1)
            .map(|(out, _)| out)
    }

    fn apply_sliced(
        &self,
        slot: &Chain,
        input: &BlockBuf,
        sources: &[(usize, BlockBuf)],
        at: &Placement,
        slabs: usize,
    ) -> Result<(BlockBuf, usize)> {
        let (out, ran) =
            crate::env::apply_chain_to_block(&self.counters, slot, input, sources, at, slabs)?;
        self.counters.add_resident(out.bytes());
        Ok((BlockBuf::Array(out), ran))
    }

    fn write(&self, image: usize, within: &Region, valid: &Region, buf: &BlockBuf) -> Result<()> {
        if is_supplied_image(image) {
            return Err(Error::InvalidArgument(format!(
                "block-op write: {} was handed to the run. An input is not the run's to \
                 overwrite, and a plan that wrote one would change what a re-run reads.",
                describe_image(image)
            )));
        }
        let block = buf.as_array()?;
        let array = self.image_array(image)?;
        region_within(valid, &array.shape, "block-op write")?;
        if valid.voxels() == 0 {
            return Ok(());
        }
        if block.dtype() != array.dtype {
            return Err(Error::InvalidArgument(format!(
                "image write: this block holds {} and image {image} holds {}",
                block.dtype().numpy_name(),
                array.dtype.numpy_name()
            )));
        }
        let source = block.slice_region(within)?;
        if source.shape() != [valid.shape[0], valid.shape[1], valid.shape[2]] {
            return Err(Error::ShapeMismatch {
                expected: valid.shape.clone(),
                got: source.shape().to_vec(),
            });
        }
        // **Invalidate on both sides of the write.**
        //
        // Before, so that a reader arriving while the bytes are going down finds
        // nothing cached and goes to the store; after, so that anything such a
        // reader cached from a half-written chunk does not survive the write
        // that finished it.
        //
        // One of the two would do if reads of an image could not overlap writes
        // of it — phases run in order, so phase `N + 1` reads what phase `N`
        // finished writing, and within phase `N` nothing reads image `N` at all.
        // That argument is almost certainly correct and it is exactly the shape
        // of argument that hid `ChunkCache::claim`'s dropped-chunk race for as
        // long as it did: a window nobody could reach, until the cache was
        // switched on and it was reached immediately. Two lock acquisitions per
        // block write is not a price worth an argument.
        self.invalidate(image, valid)?;
        let serialised = by_dtype!(array.dtype, |Element| {
            let view = source.view::<Element>()?;
            let standard = view.as_standard_layout();
            let data = standard.as_slice().expect("standard layout is contiguous");
            array.write_as::<Element>(valid, data, Some(&self.locks))
        })?;
        self.invalidate(image, valid)?;
        if serialised {
            self.serialised_writes.fetch_add(1, Ordering::SeqCst);
        }
        self.counters.writes.fetch_add(1, Ordering::SeqCst);
        self.counters
            .write_voxels
            .fetch_add(valid.voxels() as u64, Ordering::SeqCst);
        self.counters
            .write_bytes
            .fetch_add(source.bytes(), Ordering::SeqCst);
        Ok(())
    }

    /// Create the array, filled with the unwritten sentinel, and refuse a second
    /// declaration that disagrees with the first.
    ///
    /// Two ops writing one name is legitimate — a phase and a later phase may
    /// both contribute — but only if they agree about what the array *is*.
    fn declare_side_output(&self, output: &Output) -> Result<()> {
        let mut outer = self
            .side
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = outer.get(&output.name) {
            if existing.shape != output.shape {
                return Err(Error::InvalidArgument(format!(
                    "side output {:?} was declared as {:?} and is now declared as {:?}",
                    output.name, existing.shape, output.shape
                )));
            }
            if existing.dtype != output.dtype {
                return Err(Error::InvalidArgument(format!(
                    "side output {:?} was declared as {} and is now declared as {}",
                    output.name,
                    existing.dtype.numpy_name(),
                    output.dtype.numpy_name()
                )));
            }
            return Ok(());
        }
        // Ids above the image range, so a side array and an image can never
        // collide on the lock stripes for the wrong reason.
        let id = 1u64 << 32 | outer.len() as u64;
        let array = StoredArray::create(
            &self.store,
            &side_path(&output.name),
            id,
            output.dtype,
            &output.shape,
            &side_chunk(&output.shape),
            self.compression.for_side(output.dtype),
        )?;
        outer.insert(output.name.clone(), Arc::new(array));
        Ok(())
    }

    /// Store one block's slice of a side output, **at the declared element
    /// type**.
    ///
    /// `SideBuf` is `f64` — it is the one buffer in the crate whose rank is
    /// unknown, and `f64` is the crate's numeric lingua franca — but the
    /// `Output` that declared the array says what the array *is*, and that is
    /// also what `write_side` charges for. Storing it at anything else would
    /// make the accounting and the file disagree. The narrowing is Rust's
    /// saturating cast, the same one [`Voxels::filled`] documents.
    fn put_side(
        &self,
        output: &Output,
        _phase: usize,
        region: &Region,
        buf: &SideBuf,
    ) -> Result<()> {
        let Some(values) = buf.as_array() else {
            return Err(Error::InvalidArgument(
                "side buffer holds no data: this is a simulated run".to_string(),
            ));
        };
        let array = self
            .side
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&output.name)
            .cloned()
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "side output {:?} was written before it was declared; the executor declares \
                     every output of every phase before it runs a task",
                    output.name
                ))
            })?;
        region.check_within(&array.shape, "side-output write")?;
        if region.voxels() == 0 {
            return Ok(());
        }
        if values.shape() != region.shape.as_slice() {
            return Err(Error::ShapeMismatch {
                expected: region.shape.clone(),
                got: values.shape().to_vec(),
            });
        }
        let standard = values.as_standard_layout();
        let source = standard
            .as_slice()
            .expect("as_standard_layout is contiguous");
        by_dtype!(array.dtype, |Element| {
            let data: Vec<Element> = source
                .iter()
                .map(|&value| <Element as VoxelElement>::from_f64(value))
                .collect();
            array.write_as::<Element>(region, &data, Some(&self.locks))
        })?;
        Ok(())
    }

    fn known_uniform(&self, image: usize, region: &Region) -> Option<f64> {
        self.image_array(image).ok()?.known_uniform(region)
    }

    fn background(&self, image: usize) -> Option<f64> {
        self.image_array(image).ok()?.background
    }

    fn uniform(&self, buf: &BlockBuf) -> Option<f64> {
        match buf {
            BlockBuf::Array(array) => array.uniform(),
            BlockBuf::Accounted { uniform, .. } => *uniform,
        }
    }

    fn constant(&self, dtype: Dtype, region: &Region, value: f64) -> Result<BlockBuf> {
        let shape = block_shape(region)?;
        let array = Voxels::filled(dtype, shape, value)?;
        self.counters.add_resident(array.bytes());
        Ok(BlockBuf::Array(array))
    }

    fn release(&self, buf: &BlockBuf) {
        self.counters.drop_resident(buf.bytes());
    }

    /// Erase the image's arrays from the store.
    ///
    /// **This is where the saving is measured in disk rather than in memory.**
    /// An `N`-phase chain over a real volume writes `N` full copies of it; only
    /// two are ever live, and until now every one of them survived to the end of
    /// the run.
    ///
    /// The prefix is erased rather than the chunks enumerated: an image is a Zarr
    /// group of its own (`/levelN`), so its metadata document goes with its
    /// chunks and what is left behind is nothing rather than an array with no
    /// data — which a reader would otherwise find and read as fill values.
    fn discard_image(&self, image: usize) -> Result<()> {
        if self.targeted.load(Ordering::SeqCst) == image {
            return Err(Error::InvalidArgument(format!(
                "cannot discard image {image}: it is written into an output target outside this \
                 environment's store"
            )));
        }
        // An intermediate may be dropped and rebuilt by re-running the phase
        // that wrote it; an input cannot be rebuilt at any price, because no
        // phase produces it. See `decomposition::ImageKind`.
        if is_supplied_image(image) {
            return Err(Error::InvalidArgument(format!(
                "cannot discard {}: it was handed to the run and no phase writes it, so nothing \
                 could rebuild it. Only an image the run produces may be freed.",
                describe_image(image)
            )));
        }
        let mut discarded = self
            .discarded
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !discarded.insert(image) {
            return Ok(());
        }
        drop(discarded);
        let prefix = StorePrefix::new(format!("level{image}/")).map_err(Error::backend)?;
        self.store.erase_prefix(&prefix).map_err(Error::backend)?;
        // The handle in `images` stays where it is. Removing it would shift
        // every index above it, and `image_array` consults `discarded` first
        // anyway — so a read of a freed image fails with a message about the
        // plan rather than with whatever the store says about a missing key.
        Ok(())
    }

    /// Everything written to `image` is durable.
    ///
    /// A `FilesystemStore` write is a completed `write` to a file by the time
    /// `store_array_subset` returns, so there is nothing here to flush. It is
    /// still an override point rather than an omission: a store with a write-back
    /// cache would need one, and a caller must be able to write the barrier
    /// without knowing which store it has.
    fn finish(&self, _image: usize) -> Result<()> {
        Ok(())
    }

    /// Fetch coming reads of `image` ahead, ranked by their position here.
    ///
    /// **Only where there is a cache to fetch into.** Prefetching into an array
    /// the cache refuses would read bytes and drop them.
    ///
    /// Registration is lazy — a `CachingSource` is created on first read — so
    /// this registers on the way past, through the same `by_dtype!` dispatch
    /// the read uses. Otherwise the very reads that most want warming, the ones
    /// before the first demand read, would be the ones that could not be.
    fn prefetch(&self, image: usize, regions: &[Region]) -> Result<()> {
        let Some(prefetcher) = self.prefetcher.as_ref() else {
            return Ok(());
        };
        if regions.is_empty() || !self.cacheable(image) {
            return Ok(());
        }
        let array = self.image_array(image)?;
        // Registers on first call, and the returned handle is discarded: what
        // is wanted from it here is the side effect of registration, so that
        // `ArrayId` below resolves.
        by_dtype!(array.dtype, |Element| {
            let _ = self.caching_source::<Element>(image, &array);
            Ok::<(), Error>(())
        })?;
        let registered = self
            .cached
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some((id, _)) = registered.get(&image) else {
            // Registration declined — a duplicate name from a racing thread, or
            // a dtype the cache cannot hold. A demand read still serves it.
            return Ok(());
        };
        // `in_order` ranks by position, which is the plan's visit order, which
        // is what `Environment::prefetch` documents this slice to be.
        // `head` is the lookahead, and it is bounded rather than "submit
        // everything": the queue is rank-ordered, so an unbounded submission
        // still fetches in plan order — but it fetches *early*, and a chunk
        // that arrives long before the block that wants it is a chunk the cache
        // evicts before it is used. That is `prefetch_wasted_evicted`, and it
        // is the cost the lookahead bounds.
        let plan = BlockPlan::in_order(*id, regions.iter().cloned()).head(self.lookahead);
        prefetcher.submit(&plan);
        Ok(())
    }

    fn prefetch_prepared(&self, image: usize, regions: &[(u32, Region)]) -> Result<()> {
        let Some(prefetcher) = self.prefetcher.as_ref() else {
            return Ok(());
        };
        if regions.is_empty() || !self.cacheable(image) {
            return Ok(());
        }
        let array = self.image_array(image)?;
        // Registers on first call, and the returned handle is discarded: what
        // is wanted from it here is the side effect of registration, so that
        // `ArrayId` below resolves.
        by_dtype!(array.dtype, |Element| {
            let _ = self.caching_source::<Element>(image, &array);
            Ok::<(), Error>(())
        })?;
        let registered = self
            .cached
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some((id, _)) = registered.get(&image) else {
            // Registration declined — a duplicate name from a racing thread, or
            // a dtype the cache cannot hold. A demand read still serves it.
            return Ok(());
        };
        let requests: Vec<crate::prefetch::RegionRequest> = regions
            .iter()
            .take(self.lookahead)
            .map(|(rank, region)| crate::prefetch::RegionRequest::new(*id, region.clone(), *rank))
            .collect();
        prefetcher.submit(&requests);
        Ok(())
    }

    fn counters(&self) -> &EnvCounters {
        &self.counters
    }

    /// Image 0's chunk shape.
    ///
    /// The trait has room for one triple and images no longer share one, so this
    /// answers for the image every plan reads and no plan writes. It feeds the
    /// per-task `chunks` figure in the observability record, which is an
    /// estimate of IO granularity rather than an input to anything;
    /// [`Self::chunk_at`] is the exact answer, per image.
    fn chunk_shape(&self) -> [usize; 3] {
        self.input_chunk
    }

    fn sidecars(&self) -> Option<&Sidecars> {
        Some(&self.sidecars)
    }
}

mod multiscale;
pub use multiscale::{level_chunk, slab_rows_under, sweep_axis, MultiscaleWriter, PyramidElement};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A directory nobody else is using, removed by the caller.
    fn scratch(name: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let unique = NEXT.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "blockflow-zarr-{}-{name}-{unique}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    /// A block whose values are a function of position, so a misplaced voxel is
    /// visible rather than plausible. Kept inside every type's range.
    fn ramp(dtype: Dtype, shape: [usize; 3]) -> Voxels {
        fill_ramp(dtype, shape).expect("every tested type has a buffer")
    }

    fn fill_ramp(dtype: Dtype, shape: [usize; 3]) -> Result<Voxels> {
        let mut block = Voxels::zeros(dtype, shape)?;
        by_dtype!(dtype, |Element| {
            let mut view = block.view_mut::<Element>()?;
            for (flat, value) in view.iter_mut().enumerate() {
                *value = <Element as VoxelElement>::from_f64((flat % 100) as f64);
            }
        });
        Ok(block)
    }

    // ------------------------------------------------------- data types --

    #[test]
    fn every_element_type_a_block_can_hold_has_a_zarr_data_type() {
        for &dtype in Dtype::voxel_types() {
            assert!(zarr_data_type(dtype).is_ok(), "{dtype:?}");
            assert!(unwritten_fill(dtype).is_ok(), "{dtype:?}");
        }
    }

    #[test]
    fn half_precision_is_refused_by_name_rather_than_widened() {
        let err = zarr_data_type(Dtype::F16).unwrap_err().to_string();
        assert!(err.contains("half-precision"), "got: {err}");
        assert!(
            err.contains("float16") && err.contains("float32"),
            "got: {err}"
        );
    }

    // ------------------------------------------------------- compression --

    /// The derived default, spelled out: the small-alphabet types compress, the
    /// floats do not.
    ///
    /// A table test rather than a comment, because the defaults are the part of
    /// this that a reader has to take on trust — this at least makes the claim
    /// checkable and makes a change to it visible in a diff.
    #[test]
    fn the_derived_default_compresses_the_integers_and_bool_and_leaves_floats_raw() {
        for dtype in [
            Dtype::Bool,
            Dtype::U8,
            Dtype::U16,
            Dtype::U32,
            Dtype::U64,
            Dtype::I8,
            Dtype::I16,
            Dtype::I32,
            Dtype::I64,
        ] {
            assert_eq!(
                Compression::for_dtype(dtype),
                Compression::Gzip(1),
                "{dtype:?}"
            );
        }
        for dtype in [Dtype::F16, Dtype::F32, Dtype::F64] {
            assert_eq!(
                Compression::for_dtype(dtype),
                Compression::None,
                "{dtype:?}"
            );
        }
    }

    /// The three ways to say it, and which one wins where.
    #[test]
    fn a_per_image_override_beats_a_uniform_policy_which_beats_the_derivation() {
        let derived = CompressionPolicy::derived();
        assert_eq!(derived.at(0, Dtype::F64), Compression::None);
        assert_eq!(derived.at(1, Dtype::Bool), Compression::Gzip(1));

        // A `uniform` policy speaks for every image, including the ones the
        // derivation would have left alone.
        let everywhere = CompressionPolicy::uniform(Compression::Gzip(6));
        assert_eq!(everywhere.at(0, Dtype::F64), Compression::Gzip(6));
        assert_eq!(everywhere.at(7, Dtype::Bool), Compression::Gzip(6));

        // And an image named explicitly wins over either.
        let mixed = CompressionPolicy::derived()
            .with_image(0, Compression::Gzip(9))
            .with_image(2, Compression::None);
        assert_eq!(mixed.at(0, Dtype::F64), Compression::Gzip(9));
        assert_eq!(mixed.at(1, Dtype::Bool), Compression::Gzip(1));
        assert_eq!(mixed.at(2, Dtype::Bool), Compression::None);
        // An image the plan does not have is not an error; it simply never fires.
        assert_eq!(
            CompressionPolicy::derived()
                .with_image(99, Compression::Gzip(9))
                .at(3, Dtype::F32),
            Compression::None
        );

        // Side outputs have no image number, so an override cannot name one, but
        // a statement about the whole run does apply to them.
        assert_eq!(mixed.for_side(Dtype::F64), Compression::None);
        assert_eq!(everywhere.for_side(Dtype::F64), Compression::Gzip(6));
    }

    /// An image out of `zarrs`'s range is clamped rather than refused, and the
    /// array is still built.
    ///
    /// Clamped and not refused because the number is a dial, not an identity: a
    /// caller who writes 12 meant "as hard as it goes", and failing the whole
    /// run over it would be pedantry. What is *not* clamped anywhere is an
    /// element type — see [`zarr_data_type`] — because that one changes what the
    /// file means.
    #[test]
    fn an_out_of_range_compression_level_is_clamped_rather_than_refused() {
        assert_eq!(Compression::Gzip(12).name(), "gzip9");
        assert!(Compression::Gzip(12).bytes_to_bytes(Dtype::U8).is_ok());
        let root = scratch("clamped");
        let input = ramp(Dtype::U8, [4, 4, 4]);
        let env = ZarrEnvironment::create_with_compression(
            &root,
            &input,
            [2, 2, 2],
            CompressionPolicy::uniform(Compression::Gzip(12)),
        )
        .unwrap();
        assert_eq!(env.image(0).unwrap(), input);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The metadata says `gzip` when it should and says nothing when it should
    /// not.
    ///
    /// This is the half of the claim `stored_bytes` cannot make: a reader in
    /// another language opens `zarr.json`, and what it finds there has to be the
    /// truth about the bytes beside it.
    /// A direct read gives the stored voxels, through a window, without a run.
    #[test]
    fn an_attached_image_reads_its_voxels_directly() {
        let root = scratch("direct-read");
        let input = ramp(Dtype::U16, [4, 5, 6]);
        ZarrEnvironment::create(&root, &input, [2, 2, 2]).unwrap();
        let level0 = root.join("level0");
        let whole = AttachedImage::at(&level0).read().unwrap();
        assert_eq!(whole, input);
        let windowed = AttachedImage::at(&level0).window([1, 1, 2], [2, 3, 4]);
        let region = windowed.read_region([1, 0, 1], [1, 2, 2]).unwrap();
        let expected = input
            .view::<u16>()
            .unwrap()
            .slice(ndarray::s![2..3, 1..3, 3..5])
            .to_owned();
        assert_eq!(region.view::<u16>().unwrap(), expected.view());
        assert!(
            windowed.read_region([1, 0, 1], [2, 2, 2]).is_err(),
            "outside the window"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_stored_metadata_names_the_codec_and_omits_it_when_there_is_none() {
        for (compression, expect_gzip) in [(Compression::None, false), (Compression::Gzip(4), true)]
        {
            let root = scratch("metadata");
            let input = ramp(Dtype::U16, [4, 4, 4]);
            ZarrEnvironment::create_with_compression(
                &root,
                &input,
                [2, 2, 2],
                CompressionPolicy::uniform(compression),
            )
            .unwrap();
            let json = std::fs::read_to_string(root.join("level0").join("zarr.json")).unwrap();
            assert_eq!(
                json.contains("gzip"),
                expect_gzip,
                "{} metadata: {json}",
                compression.name()
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    /// Compression is a fact about the disk and not about the counters.
    ///
    /// `EnvCounters::write_bytes` is what the plan moved; `stored_bytes` is what
    /// landed. Keeping them separate is what lets a caller divide one by the
    /// other, and it is also why compression cannot quietly change the budget or
    /// the cost model — those read the counters.
    #[test]
    fn compression_moves_stored_bytes_and_leaves_the_counters_alone() {
        let shape = [16, 16, 16];
        let mut sizes = Vec::new();
        let mut counted = Vec::new();
        for compression in [Compression::None, Compression::Gzip(1)] {
            let root = scratch("stored-bytes");
            // Every voxel the same: the most compressible thing there is, so the
            // direction of the comparison cannot be in doubt.
            let input = Voxels::filled(Dtype::U8, shape, 3.0).unwrap();
            let env = ZarrEnvironment::create_with_compression(
                &root,
                &input,
                [8, 8, 8],
                CompressionPolicy::uniform(compression),
            )
            .unwrap();
            sizes.push(env.stored_bytes(0).unwrap());
            counted.push(env.counters().byte_snapshot());
            assert_eq!(env.image(0).unwrap(), input, "{}", compression.name());
            let _ = std::fs::remove_dir_all(&root);
        }
        assert_eq!(sizes[0], 16 * 16 * 16, "raw uint8 is one byte a voxel");
        // Eight rather than the ~14x this actually gets: the gzip header and
        // trailer are 18 bytes a chunk and the chunks here are 512 bytes, so the
        // ratio at this size is dominated by framing. The assertion is about the
        // direction; the *measurement* is in `tests/zarr_env.rs`, at a size
        // where framing is a rounding error.
        assert!(
            sizes[1] * 8 < sizes[0],
            "a constant uint8 volume stored {} bytes compressed against {} raw",
            sizes[1],
            sizes[0]
        );
        assert_eq!(
            counted[0], counted[1],
            "the counters report the bytes the plan moved, which compression does not change"
        );
    }

    // -------------------------------------------------------- round trip --

    /// Every supported element type, several chunk shapes, **both codecs**, and
    /// reads that both land on the chunk grid and deliberately do not.
    ///
    /// The codec axis is the point of the compression work: an element that came
    /// back wrong under `gzip` and right under `bytes` would be a decode bug,
    /// and it would show here for every type at once rather than in whichever
    /// integration test happened to use that type.
    #[test]
    fn every_element_type_round_trips_at_several_chunk_shapes_aligned_and_not() {
        let shape = [8, 6, 10];
        for &dtype in Dtype::voxel_types() {
            for chunk in [[8, 6, 10], [4, 3, 5], [2, 2, 2], [3, 4, 7], [16, 16, 16]] {
                for compression in [
                    Compression::None,
                    Compression::Gzip(1),
                    Compression::Gzip(9),
                ] {
                    let root = scratch("round-trip");
                    let input = ramp(dtype, shape);
                    let env = ZarrEnvironment::create_with_compression(
                        &root,
                        &input,
                        chunk,
                        CompressionPolicy::uniform(compression),
                    )
                    .unwrap();
                    assert_eq!(env.compression_at(0).unwrap(), compression);

                    // The whole volume, which is chunk-aligned by construction.
                    let whole = env.image(0).unwrap();
                    assert_eq!(whole, input, "{dtype:?} at chunk {chunk:?}");

                    // A read that lands on the grid where the grid divides it, and a
                    // read chosen to straddle chunks on every axis.
                    for region in [
                        Region::new(&[0, 0, 0], &[4, 3, 5]),
                        Region::new(&[1, 1, 1], &[5, 4, 7]),
                        Region::new(&[3, 2, 4], &[1, 1, 1]),
                        Region::new(&[7, 5, 9], &[1, 1, 1]),
                    ] {
                        let got = env.read(0, &region).unwrap();
                        let want = input.slice_region(&region).unwrap();
                        assert_eq!(
                            got.as_array().unwrap(),
                            &want,
                            "{dtype:?} at chunk {chunk:?}, region {region:?}, {}",
                            compression.name()
                        );
                    }
                    let _ = std::fs::remove_dir_all(&root);
                }
            }
        }
    }

    /// A misaligned write is still exactly the box it was given: nothing outside
    /// it moves, including inside the chunks it half-covers.
    #[test]
    fn a_misaligned_write_touches_exactly_its_own_box() {
        let root = scratch("misaligned-write");
        let shape = [8, 8, 8];
        let input = ramp(Dtype::U16, shape);
        let env = ZarrEnvironment::create(&root, &input, [4, 4, 4]).unwrap();

        let region = Region::new(&[1, 2, 3], &[3, 3, 3]);
        let patch = Voxels::filled(Dtype::U16, [3, 3, 3], 7.0).unwrap();
        env.write(
            0,
            &Region::whole(&[3, 3, 3]),
            &region,
            &BlockBuf::Array(patch),
        )
        .unwrap();
        assert!(env.serialised_writes() > 0, "this write straddles chunks");

        let got = env.image(0).unwrap();
        let got = got.view::<u16>().unwrap();
        let want = input.view::<u16>().unwrap();
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    let inside = (1..4).contains(&i) && (2..5).contains(&j) && (3..6).contains(&k);
                    let expected = if inside { 7 } else { want[[i, j, k]] };
                    assert_eq!(got[[i, j, k]], expected, "at {i},{j},{k}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An unwritten voxel reads back as the sentinel a `Voxels` would hold, not
    /// as a convincing zero.
    #[test]
    fn an_unwritten_image_reads_back_as_the_unwritten_sentinel() {
        let root = scratch("unwritten");
        let input = Voxels::zeros(Dtype::F64, [4, 4, 4]).unwrap();
        let env = ZarrEnvironment::create(&root, &input, [2, 2, 2]).unwrap();
        // An image the plan creates and nothing writes.
        let array = StoredArray::create(
            &env.store,
            &image_path(9),
            9,
            Dtype::F64,
            &[4, 4, 4],
            &[2, 2, 2],
            Compression::for_dtype(Dtype::F64),
        )
        .unwrap();
        let block = array.read_as::<f64>(&Region::whole(&[4, 4, 4])).unwrap();
        assert!(block
            .view::<f64>()
            .unwrap()
            .iter()
            .all(|value| value.is_nan()));
        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------ derived chunking --

    /// **The property the invariant rests on**: the derived chunk divides the
    /// block extent exactly, on every axis, for every block grid and every
    /// element type.
    ///
    /// This is what makes `check_chunk_exclusive_writes` pass by construction
    /// rather than by luck — cores start at multiples of the block extent, so a
    /// chunk that divides it cannot be cut by one of their boundaries. Asserted
    /// over blocks chosen for what they break: powers of two, primes (whose only
    /// proper divisor is 1), a prime multiple, and blocks large enough that the
    /// reduction really runs.
    #[test]
    fn the_derived_chunk_divides_the_block_extent_exactly_on_every_axis() {
        let blocks = [
            [1, 1, 1],
            [4, 4, 4],
            [7, 7, 7],
            [12, 12, 12],
            [16, 24, 20],
            [64, 64, 64],
            [128, 96, 100],
            [256, 256, 256],
            [512, 512, 512],
            [1024, 7, 13],
            [1000, 1000, 1000],
            [97, 512, 33],
        ];
        for block in blocks {
            for &dtype in Dtype::voxel_types() {
                let chunk = chunk_for_block(block, dtype);
                for axis in 0..3 {
                    assert!(chunk[axis] > 0, "{block:?} {dtype:?} axis {axis}");
                    assert_eq!(
                        block[axis] % chunk[axis],
                        0,
                        "chunk {chunk:?} does not divide block {block:?} on axis {axis} \
                         ({dtype:?}); the chunk-exclusive invariant depends on it doing so"
                    );
                }
            }
        }
    }

    /// The byte range is a preference and the divisor lattice is the mandate,
    /// which is exactly what this asserts in both directions.
    ///
    /// A block that is already small is left alone whole — splitting it would
    /// buy nothing and cost files. A large one is brought under the ceiling. And
    /// a block whose extents are all prime has a divisor lattice with **no**
    /// member inside the range, so it lands outside it rather than shattering to
    /// a chunk of one voxel: that case is the one a rule stated as "always fit
    /// the range" would get wrong.
    #[test]
    fn the_derived_chunk_lands_in_the_byte_range_wherever_the_divisors_allow() {
        let bytes = |chunk: [usize; 3], dtype: Dtype| {
            chunk.iter().map(|&edge| edge as u128).product::<u128>() * dtype.size_of() as u128
        };
        // Small enough to be one chunk: nothing to gain by cutting it.
        assert_eq!(chunk_for_block([16, 24, 20], Dtype::F64), [16, 24, 20]);
        // 512³ of float64 is a gigabyte; the reduction takes the longest axis
        // first, so what comes back is near cubic and inside the range.
        let chunk = chunk_for_block([512, 512, 512], Dtype::F64);
        assert!(
            bytes(chunk, Dtype::F64) <= MAX_CHUNK_BYTES
                && bytes(chunk, Dtype::F64) >= MIN_CHUNK_BYTES,
            "{chunk:?}"
        );
        assert!(chunk.iter().all(|&edge| 512 % edge == 0), "{chunk:?}");
        // The same block holding `bool` is an eighth of the data, so it stops
        // eight times earlier — the rule is in bytes and not in voxels.
        assert!(
            chunk_for_block([512, 512, 512], Dtype::Bool)
                .iter()
                .product::<usize>()
                > chunk.iter().product::<usize>()
        );
        // Prime extents: every step of the lattice is a factor of 1009, so no
        // chunk of this block is inside the range at all. What must not happen
        // is a collapse to a chunk of a few bytes, and it does not — the floor
        // stops the second reduction, leaving one over the ceiling rather than
        // one below the floor.
        let prime = chunk_for_block([1009, 1009, 1009], Dtype::F64);
        assert!(prime.iter().all(|&edge| 1009 % edge == 0), "{prime:?}");
        assert!(bytes(prime, Dtype::F64) > MAX_CHUNK_BYTES, "{prime:?}");
        assert!(bytes(prime, Dtype::F64) >= MIN_CHUNK_BYTES, "{prime:?}");
        // A block small enough to be one chunk is one chunk however prime it is.
        assert_eq!(chunk_for_block([7, 7, 7], Dtype::F64), [7, 7, 7]);
    }

    /// A whole array never gets a one-voxel axis from a prime extent; an
    /// extent without one is chunked as a block of it would be.
    #[test]
    fn a_whole_array_halves_a_prime_extent_instead_of_cutting_it_to_one_row() {
        // 1839 = 3 x 613: the block rule takes 613 to 1, a chunk of one row.
        assert_eq!(
            chunk_for_block([1686, 1839, 570], Dtype::U16),
            [281, 1, 570]
        );
        let whole = chunk_for_extent([1686, 1839, 570], Dtype::U16);
        assert!(whole.iter().all(|&edge| edge > 1), "{whole:?}");
        // And a prime axis is not left whole when one voxel is under the
        // floor: the chunk ends inside the byte range.
        let bytes = |chunk: [usize; 3]| chunk.iter().product::<usize>() * 2;
        assert_eq!(
            chunk_for_block([521, 1810, 1141], Dtype::U16),
            [521, 181, 163]
        );
        let whole = chunk_for_extent([521, 1810, 1141], Dtype::U16);
        assert!(bytes(whole) as u128 <= MAX_CHUNK_BYTES, "{whole:?}");
        // Extents without a large prime factor are chunked as blocks are.
        for (shape, dtype) in [
            ([512, 640, 640], Dtype::U16),
            ([512, 512, 512], Dtype::F64),
            ([400, 1200, 900], Dtype::F32),
        ] {
            assert_eq!(
                chunk_for_extent(shape, dtype),
                chunk_for_block(shape, dtype),
                "{shape:?}"
            );
        }
        // A grid that does not cut an axis leaves it free; one that does keeps
        // the chunk a divisor of the block.
        use crate::geometry::BlockGrid;
        let uncut = BlockGrid::new([1686, 1839, 570], [64, 1839, 570]).unwrap();
        let chunk = chunk_for_grid(&uncut, Dtype::U16);
        assert!(
            chunk.iter().all(|&edge| edge > 1) && 64 % chunk[0] == 0,
            "{chunk:?}"
        );
        let cut = BlockGrid::new([1686, 3678, 570], [1686, 1839, 570]).unwrap();
        assert_eq!(chunk_for_grid(&cut, Dtype::U16), [281, 1, 570]);
    }

    /// An image's chunking follows the phase that writes it; image 0 keeps
    /// whatever the caller's array already had; and a dictated output layout is
    /// heard only for the output.
    #[test]
    fn the_chunk_plan_derives_every_image_a_phase_writes() {
        use crate::decomposition::PhaseDecomposition;
        use crate::geometry::BlockGrid;

        let root = scratch("chunk-plan");
        let volume = [32, 24, 20];
        let input = Voxels::zeros(Dtype::F64, volume).unwrap();
        let env = ZarrEnvironment::create(&root, &input, [5, 5, 5]).unwrap();
        let phases: Vec<PhaseDecomposition> = [8usize, 4]
            .into_iter()
            .map(|edge| {
                PhaseDecomposition::derive(
                    vec![0],
                    vec!["op".to_string()],
                    [0, 0, 0],
                    [0, 0, 0],
                    BlockGrid::along(volume, &[0, 1, 2], edge).unwrap(),
                )
            })
            .collect();
        let plan = Decomposition {
            volume,
            dtype: Dtype::F64,
            phases,
            chain_reach: [0, 0, 0],
        };
        assert_eq!(
            env.chunk_plan(&plan),
            vec![[5, 5, 5], [8, 8, 8], [4, 4, 4]],
            "image 0 keeps the caller's layout; each other image takes its phase's block"
        );
        let dictated = env.with_output_chunk([2, 2, 2]);
        assert_eq!(
            dictated.chunk_plan(&plan),
            vec![[5, 5, 5], [8, 8, 8], [2, 2, 2]],
            "a dictated layout speaks for the output image and for nothing else"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------ chunk cover --

    #[test]
    fn a_region_on_the_grid_covers_every_chunk_it_touches() {
        assert!(partly_covered_chunks(&Region::new(&[0, 0, 0], &[4, 4, 4]), &[4, 4, 4]).is_empty());
        assert!(partly_covered_chunks(&Region::new(&[4, 8, 0], &[8, 4, 4]), &[4, 4, 4]).is_empty());
        // One voxel short on one axis and the two end chunks of that axis go.
        assert_eq!(
            partly_covered_chunks(&Region::new(&[0, 0, 0], &[3, 4, 4]), &[4, 4, 4]).len(),
            1
        );
        // A box wholly inside one chunk is that one chunk, partial.
        assert_eq!(
            partly_covered_chunks(&Region::new(&[1, 1, 1], &[2, 2, 2]), &[4, 4, 4]),
            vec![vec![0, 0, 0]]
        );
        // Rank-generic, for the side outputs.
        assert!(partly_covered_chunks(&Region::new(&[0, 0], &[6, 4]), &[3, 4]).is_empty());
    }

    // ------------------------------------------------------- the race --

    /// Two threads, two halves of one chunk, forty times.
    ///
    /// This is the measurement the guard exists for. `written` is what the two
    /// threads between them wrote; `readable` is what came back. Without the
    /// guard the second writer's decode-patch-encode overwrites the first's
    /// whole chunk and a half of the data is simply gone — no error, no
    /// diagnostic, a complete well-formed wrong array.
    ///
    /// The two arms run **the same code**, differing only in whether the locks
    /// are passed, so what is being compared is the guard and not two
    /// implementations.
    ///
    /// `compression` is the second axis, and it is here because compression
    /// changes the *shape* of the thing being raced: decode-patch-encode becomes
    /// decompress-patch-recompress, which is a longer window and, if anything,
    /// an easier one to lose data in. A guard verified only on raw arrays would
    /// not have been verified where it now matters most.
    fn partial_chunk_race(guarded: bool, compression: Compression) -> usize {
        const TRIALS: usize = 40;
        let root = scratch(&format!(
            "race-{}-{}",
            if guarded { "guarded" } else { "open" },
            compression.name()
        ));
        let store = Arc::new(FilesystemStore::new(&root).unwrap());
        let locks = ChunkLocks::new();
        let mut lost = 0;

        for trial in 0..TRIALS {
            // One chunk, exactly. Two disjoint halves of it, written at once.
            let shape = [16, 16, 16];
            let array = StoredArray::create(
                &store,
                &format!("/race{trial}"),
                trial as u64,
                Dtype::U32,
                &shape,
                &shape,
                compression,
            )
            .unwrap();
            let halves = [
                (Region::new(&[0, 0, 0], &[8, 16, 16]), 1u32),
                (Region::new(&[8, 0, 0], &[8, 16, 16]), 2u32),
            ];
            // A barrier, so the two decode-patch-encode windows actually
            // overlap. Without one the second thread's spawn latency often
            // lets the first finish, and the test would under-report a race
            // that is entirely real — the failure this whole module exists
            // for is precisely one that looks fine when it is not provoked.
            let start = std::sync::Barrier::new(halves.len());
            std::thread::scope(|scope| {
                for (region, value) in &halves {
                    let array = &array;
                    let locks = &locks;
                    let start = &start;
                    scope.spawn(move || {
                        let data = vec![*value; region.voxels()];
                        start.wait();
                        array
                            .write_as::<u32>(region, &data, guarded.then_some(locks))
                            .unwrap();
                    });
                }
            });

            let back: Voxels = array.read_as::<u32>(&Region::whole(&shape)).unwrap();
            let back = back.view::<u32>().unwrap();
            let lower_kept = back[[0, 0, 0]] == 1;
            let upper_kept = back[[8, 0, 0]] == 2;
            if !(lower_kept && upper_kept) {
                lost += 1;
            }
        }
        let _ = std::fs::remove_dir_all(&root);
        lost
    }

    /// **The guard, watched failing.** Without it, concurrent partial-chunk
    /// writes lose a whole half; with it, none of forty trials does.
    ///
    /// The unguarded arm asserts `> 0` rather than a rate: it is a race, and a
    /// scheduler that happened to serialise all forty would make a fixed
    /// threshold a flaky test rather than a stronger one. What is not negotiable
    /// is the guarded arm, which must be exactly zero.
    ///
    /// **The unguarded arm needs a second CPU, and asks for one rather than
    /// assuming it.** The two writers are made to overlap by a `Barrier`, but a
    /// barrier only releases them together — it cannot make them *run* together
    /// on a machine with one core to give, and there the first writer finishes
    /// its whole decode-patch-encode before the second is scheduled, so the
    /// second reads the first's result and nothing is lost. Measured here:
    /// **39/40 and 40/40** trials lose a half-chunk on a 40-core machine,
    /// **0/40** with the same binary pinned to one CPU with `taskset -c 0`. That
    /// is not the guard working and not `zarrs` fixed; it is the race not being
    /// run. So when `available_parallelism` reports one, this arm reports that
    /// it could not measure and declines to conclude — which is the honest
    /// reading, and stops a single-core CI container from failing the build with
    /// a diagnostic pointing at two causes that are both innocent. It counts
    /// cgroup quota and CPU affinity, which is what a CI container restricts.
    ///
    /// **Run on both a raw and a compressed array**, and the compressed arm is
    /// not a formality: it is the configuration this environment now writes by
    /// default for an integer image, so a guard that had only ever been measured
    /// on raw arrays would be a guard measured somewhere nobody runs.
    #[test]
    fn concurrent_partial_chunk_writes_lose_data_without_the_guard_and_not_with_it() {
        for compression in [Compression::None, Compression::Gzip(1)] {
            let what = compression.name();
            let guarded = partial_chunk_race(true, compression);
            assert_eq!(
                guarded, 0,
                "{guarded} of 40 guarded trials lost a half-chunk on a {what} array; the guard is \
                 not closing the race"
            );

            let open = partial_chunk_race(false, compression);
            // Printed rather than only asserted: the number is the evidence, and
            // a reader who wants to know how badly it fails should not have to
            // edit the test to find out. `cargo test -- --nocapture`.
            eprintln!(
                "partial-chunk race ({what}): {open}/40 trials lost a half-chunk unguarded, \
                 {guarded}/40 guarded"
            );
            let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
            if cpus < 2 {
                // Say it on the same stream as the numbers above, so a run that
                // proved less than it looks like it proved says so where the
                // numbers are read.
                eprintln!(
                    "partial-chunk race ({what}): unguarded arm not measured — \
                     available_parallelism is {cpus}, and two writers cannot overlap on one CPU"
                );
                continue;
            }
            assert!(
                open > 0,
                "40 unguarded trials on a {what} array lost nothing, on a machine reporting \
                 {cpus} CPUs. Either `zarrs` has grown the chunk lock its source still has \
                 commented out, in which case this test has done its job and the guard can be \
                 reconsidered on evidence — or the two writers are not actually overlapping a \
                 chunk any more, in which case this test has stopped measuring anything and must \
                 be fixed before it is trusted."
            );
        }
    }

    /// A chunk-aligned write takes no locks at all, which is what makes
    /// alignment worth advising.
    #[test]
    fn an_aligned_write_is_lock_free_and_a_straddling_one_is_not() {
        let root = scratch("aligned");
        let input = Voxels::zeros(Dtype::U8, [8, 8, 8]).unwrap();
        let env = ZarrEnvironment::create(&root, &input, [4, 4, 4]).unwrap();
        assert_eq!(
            env.serialised_writes(),
            0,
            "the input write covers the grid"
        );

        let block = Voxels::filled(Dtype::U8, [4, 4, 4], 1.0).unwrap();
        env.write(
            0,
            &Region::whole(&[4, 4, 4]),
            &Region::new(&[4, 4, 4], &[4, 4, 4]),
            &BlockBuf::Array(block),
        )
        .unwrap();
        assert_eq!(env.serialised_writes(), 0);

        let block = Voxels::filled(Dtype::U8, [2, 2, 2], 2.0).unwrap();
        env.write(
            0,
            &Region::whole(&[2, 2, 2]),
            &Region::new(&[1, 1, 1], &[2, 2, 2]),
            &BlockBuf::Array(block),
        )
        .unwrap();
        assert_eq!(env.serialised_writes(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------- accounting --

    /// The counters are filled the way the other environments fill them, which
    /// is what keeps the budget and the cost model working across environments.
    #[test]
    fn the_counters_agree_with_the_in_memory_environment() {
        use crate::env::ArrayEnvironment;

        let root = scratch("counters");
        let input = ramp(Dtype::U16, [8, 8, 8]);
        let region = Region::new(&[1, 1, 1], &[4, 4, 4]);

        let memory = ArrayEnvironment::new(input.clone(), 1, [4, 4, 4]).unwrap();
        let buf = memory.read(0, &region).unwrap();
        memory
            .write(1, &Region::whole(&[4, 4, 4]), &region, &buf)
            .unwrap();

        let storage = ZarrEnvironment::create(&root, &input, [4, 4, 4]).unwrap();
        // One phase, so one image beside the input, at the same shape and type.
        let extra = StoredArray::create(
            &storage.store,
            &image_path(1),
            1,
            Dtype::U16,
            &[8, 8, 8],
            &[4, 4, 4],
            Compression::for_dtype(Dtype::U16),
        )
        .unwrap();
        storage.images.write().unwrap().push(Arc::new(extra));
        let buf = storage.read(0, &region).unwrap();
        storage
            .write(1, &Region::whole(&[4, 4, 4]), &region, &buf)
            .unwrap();

        assert_eq!(memory.counters().snapshot(), storage.counters().snapshot());
        assert_eq!(
            memory.counters().byte_snapshot(),
            storage.counters().byte_snapshot()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An image allocated at one type and written at another is refused, rather
    /// than silently converted — the same guard `ArrayEnvironment` carries.
    #[test]
    fn writing_an_image_in_the_wrong_element_type_is_refused_by_name() {
        let root = scratch("wrong-type");
        let input = Voxels::zeros(Dtype::F64, [2, 2, 2]).unwrap();
        let env = ZarrEnvironment::create(&root, &input, [2, 2, 2]).unwrap();
        let region = Region::whole(&[2, 2, 2]);
        let wrong = BlockBuf::Array(Voxels::zeros(Dtype::U16, [2, 2, 2]).unwrap());
        let err = env
            .write(0, &region, &region, &wrong)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("uint16") && err.contains("float64"),
            "got: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

mod tile_writer;
pub use tile_writer::TileWriter;

mod block_decimation;
pub use block_decimation::downsample_block;
