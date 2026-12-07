//! Fetch and convert public volume-EM crops with dense instance labels
//! (neuroglancer precomputed: jpeg image + compressed_segmentation labels,
//! sharded or unsharded) into our layout:
//!
//! `<out>/<name>/raw.zarr` (u16), `truth.zarr` (u32, consecutive, 0 =
//! unlabelled), `info.json`, `raw.png`, `truth.png`, and optionally
//! `<out>/<name>_z15/` resampled in z (`--z-step 1.5`).
//!
//! Downloads go through `curl` (one file per chunk / byte range) into
//! `<downloads>/<name>/`, and are reused when present. Everything downloaded is
//! treated as untrusted: sizes and offsets are bounds-checked before use.

use std::collections::{BTreeSet, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};

use blockflow::{Error, Result, Voxels};
use clap::Parser;
use emseg::fetch::curl;
use emseg::io::write_multiscale;
use emseg::qc;
use ndarray::{s, Array3};
use rayon::prelude::*;
use serde_json::{json, Value};

#[derive(Parser, Debug)]
#[command(
    about = "Fetch a public precomputed EM crop + segmentation and convert it to raw.zarr/truth.zarr"
)]
struct Args {
    /// Crop name (directory under --downloads and --out).
    #[arg(long)]
    name: String,
    /// Base URL of the precomputed image volume (https://storage.googleapis.com/...).
    #[arg(long)]
    image: String,
    /// Base URL of the precomputed segmentation volume.
    #[arg(long)]
    seg: String,
    /// Crop origin in level-0 voxels, x,y,z (precomputed order).
    #[arg(long, value_delimiter = ',', required = true)]
    offset: Vec<usize>,
    /// Crop shape in voxels, x,y,z.
    #[arg(long, value_delimiter = ',', required = true)]
    shape: Vec<usize>,
    /// Invert intensities (use when the source has bright membranes).
    #[arg(long)]
    invert: bool,
    /// Licence string recorded in info.json.
    #[arg(long, default_value = "unknown")]
    licence: String,
    /// Free-text note / citation recorded in info.json.
    #[arg(long, default_value = "")]
    note: String,
    /// Also write a z-resampled variant `<name>_z<step without dot>` (e.g.
    /// 1.5 -> `_z15`) with z step `step` source slices, mimicking anisotropy.
    #[arg(long)]
    z_step: Option<f64>,
    #[arg(long, default_value = "out/public-cache")]
    downloads: PathBuf,
    #[arg(long, default_value = "out/public")]
    out: PathBuf,
    /// Index into the info "scales" list (0 = full resolution); offset and
    /// shape are then in that scale's voxels. Coarse scales are for picking
    /// crop locations.
    #[arg(long, default_value_t = 0)]
    scale: usize,
    /// Parallel curl downloads.
    #[arg(long, default_value_t = 8)]
    jobs: usize,
}

const MAX_CHUNK_BYTES: u64 = 64 << 20;

fn err(msg: impl Into<String>) -> Error {
    Error::invalid(msg.into())
}

/// Fetch `url` (optionally a byte range, inclusive) to `path` unless present.
fn maybe_gunzip(bytes: Vec<u8>) -> Result<Vec<u8>> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut out = Vec::new();
        flate2::read::MultiGzDecoder::new(&bytes[..])
            .take(MAX_CHUNK_BYTES)
            .read_to_end(&mut out)
            .map_err(Error::backend)?;
        Ok(out)
    } else {
        Ok(bytes)
    }
}

fn u64s(v: &Value, what: &str) -> Result<Vec<u64>> {
    v.as_array()
        .ok_or_else(|| err(format!("{what}: not an array")))?
        .iter()
        .map(|x| {
            x.as_u64()
                .ok_or_else(|| err(format!("{what}: not an integer")))
        })
        .collect()
}

#[derive(Debug, Clone)]
struct Sharding {
    preshift: u32,
    minishard_bits: u32,
    shard_bits: u32,
    data_gzip: bool,
    index_gzip: bool,
}

#[derive(Debug, Clone)]
struct Scale {
    base: String,
    key: String,
    size: [u64; 3],
    voxel_offset: [u64; 3],
    chunk: [u64; 3],
    resolution: [f64; 3],
    encoding: String,
    block: [u64; 3],
    sharding: Option<Sharding>,
    data_type: String,
}

impl Scale {
    fn load(base: &str, dl: &Path, label: &str, index: usize) -> Result<Self> {
        let bytes = curl(
            &format!("{base}/info"),
            None,
            &dl.join(format!("{label}_info.json")),
        )?;
        let info: Value = serde_json::from_slice(&bytes).map_err(Error::backend)?;
        let scale = &info["scales"][index];
        if !scale.is_object() {
            return Err(err(format!("{label}: no scale {index}")));
        }
        let three = |v: &Value, what: &str| -> Result<[u64; 3]> {
            let v = u64s(v, what)?;
            if v.len() != 3 {
                return Err(err(format!("{what}: expected 3 values")));
            }
            Ok([v[0], v[1], v[2]])
        };
        let res = scale["resolution"]
            .as_array()
            .ok_or_else(|| err("resolution"))?;
        let resolution = [0, 1, 2].map(|i| res.get(i).and_then(Value::as_f64).unwrap_or(f64::NAN));
        let key = scale["key"].as_str().ok_or_else(|| err("key"))?.to_string();
        if key.contains("..") || key.starts_with('/') {
            return Err(err("suspicious scale key"));
        }
        let chunk = three(&scale["chunk_sizes"][0], "chunk_sizes")?;
        if chunk.iter().any(|&c| c == 0 || c > 512) {
            return Err(err("unreasonable chunk size"));
        }
        let sharding = match scale.get("sharding") {
            Some(sh) if sh.is_object() => {
                if sh["@type"] != "neuroglancer_uint64_sharded_v1" || sh["hash"] != "identity" {
                    return Err(err(
                        "unsupported sharding (need uint64_sharded_v1 / identity hash)",
                    ));
                }
                let bits = |k: &str| {
                    sh[k]
                        .as_u64()
                        .filter(|&b| b < 64)
                        .map(|b| b as u32)
                        .ok_or_else(|| err(k.to_string()))
                };
                Some(Sharding {
                    preshift: bits("preshift_bits")?,
                    minishard_bits: bits("minishard_bits")?,
                    shard_bits: bits("shard_bits")?,
                    data_gzip: sh["data_encoding"] == "gzip",
                    index_gzip: sh["minishard_index_encoding"] == "gzip",
                })
            }
            _ => None,
        };
        Ok(Self {
            base: base.to_string(),
            key,
            size: three(&scale["size"], "size")?,
            voxel_offset: if scale["voxel_offset"].is_null() {
                [0; 3]
            } else {
                three(&scale["voxel_offset"], "voxel_offset")?
            },
            chunk,
            resolution,
            encoding: scale["encoding"].as_str().unwrap_or("").to_string(),
            block: if scale["compressed_segmentation_block_size"].is_null() {
                [8; 3]
            } else {
                three(&scale["compressed_segmentation_block_size"], "block")?
            },
            sharding,
            data_type: info["data_type"].as_str().unwrap_or("").to_string(),
        })
    }

    fn grid(&self) -> [u64; 3] {
        [0, 1, 2].map(|d| self.size[d].div_ceil(self.chunk[d]))
    }

    /// Clipped chunk box (start, shape) in absolute voxel coords, x,y,z.
    fn chunk_box(&self, c: [u64; 3]) -> ([u64; 3], [u64; 3]) {
        let start = [0, 1, 2].map(|d| self.voxel_offset[d] + c[d] * self.chunk[d]);
        let shape =
            [0, 1, 2].map(|d| self.chunk[d].min(self.voxel_offset[d] + self.size[d] - start[d]));
        (start, shape)
    }

    fn morton(&self, c: [u64; 3]) -> u64 {
        let grid = self.grid();
        let bits = grid.map(|g| 64 - (g.max(1) - 1).leading_zeros());
        let mut out = 0u64;
        let mut j = 0;
        for i in 0..bits.iter().copied().max().unwrap_or(0) {
            for d in 0..3 {
                if i < bits[d] {
                    out |= ((c[d] >> i) & 1) << j;
                    j += 1;
                }
            }
        }
        out
    }

    /// Raw (possibly still gzip-encoded) bytes of one chunk; None = absent (all zero).
    fn fetch_chunk(&self, c: [u64; 3], dl: &Path) -> Result<Option<Vec<u8>>> {
        let dir = dl.join(&self.key);
        match &self.sharding {
            None => {
                let (start, shape) = self.chunk_box(c);
                let name = format!(
                    "{}-{}_{}-{}_{}-{}",
                    start[0],
                    start[0] + shape[0],
                    start[1],
                    start[1] + shape[1],
                    start[2],
                    start[2] + shape[2]
                );
                let url = format!("{}/{}/{}", self.base, self.key, name);
                match curl(&url, None, &dir.join(&name)) {
                    Ok(b) => Ok(Some(maybe_gunzip(b)?)),
                    Err(e) => Err(e),
                }
            }
            Some(sh) => {
                let id = self.morton(c);
                let hashed = id >> sh.preshift;
                let minishard = hashed & ((1u64 << sh.minishard_bits) - 1);
                let shard = (hashed >> sh.minishard_bits) & ((1u64 << sh.shard_bits) - 1);
                let digits = sh.shard_bits.div_ceil(4) as usize;
                let shard_name = format!("{:0digits$x}.shard", shard);
                let url = format!("{}/{}/{}", self.base, self.key, shard_name);
                let index_len = 16u64 << sh.minishard_bits;
                let index = curl(
                    &url,
                    Some((0, index_len - 1)),
                    &dir.join(format!("{shard_name}.index")),
                )?;
                let rd = |b: &[u8], i: usize| {
                    u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
                };
                let (ms_start, ms_end) = (
                    rd(&index, 2 * minishard as usize),
                    rd(&index, 2 * minishard as usize + 1),
                );
                if ms_end <= ms_start {
                    return Ok(None);
                }
                if ms_end - ms_start > MAX_CHUNK_BYTES {
                    return Err(err("minishard index too large"));
                }
                let ms = curl(
                    &url,
                    Some((index_len + ms_start, index_len + ms_end - 1)),
                    &dir.join(format!("{shard_name}.ms{minishard}")),
                )?;
                let ms = if sh.index_gzip { maybe_gunzip(ms)? } else { ms };
                if ms.len() % 24 != 0 {
                    return Err(err("bad minishard index length"));
                }
                let n = ms.len() / 24;
                let mut cid = 0u64;
                let mut off = 0u64;
                for i in 0..n {
                    cid = cid.wrapping_add(rd(&ms, i));
                    let start = off.wrapping_add(rd(&ms, n + i));
                    let size = rd(&ms, 2 * n + i);
                    off = start.wrapping_add(size);
                    if cid == id {
                        if size == 0 {
                            return Ok(None);
                        }
                        if size > MAX_CHUNK_BYTES {
                            return Err(err("chunk too large"));
                        }
                        let a = index_len + start;
                        let bytes = curl(
                            &url,
                            Some((a, a + size - 1)),
                            &dir.join(format!("chunk_{id:016x}")),
                        )?;
                        return Ok(Some(if sh.data_gzip {
                            maybe_gunzip(bytes)?
                        } else {
                            bytes
                        }));
                    }
                }
                Ok(None)
            }
        }
    }
}

/// Decode a jpeg chunk (x fastest, then y, then z) into a z,y,x array.
fn decode_jpeg(bytes: &[u8], shape: [u64; 3]) -> Result<Array3<u8>> {
    let mut decoder = jpeg_decoder::Decoder::new(bytes);
    let pixels = decoder.decode().map_err(Error::backend)?;
    let info = decoder.info().ok_or_else(|| err("jpeg without info"))?;
    let n = (shape[0] * shape[1] * shape[2]) as usize;
    if info.pixel_format != jpeg_decoder::PixelFormat::L8 || pixels.len() != n {
        return Err(err(format!(
            "jpeg chunk: format {:?}, {} pixels, expected {n}",
            info.pixel_format,
            pixels.len()
        )));
    }
    Array3::from_shape_vec(
        (shape[2] as usize, shape[1] as usize, shape[0] as usize),
        pixels,
    )
    .map_err(Error::backend)
}

/// Decode a single-channel uint64 compressed_segmentation chunk into z,y,x.
fn decode_cseg(bytes: &[u8], shape: [u64; 3], block: [u64; 3]) -> Result<Array3<u64>> {
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let word = |i: usize| {
        words
            .get(i)
            .copied()
            .ok_or_else(|| err("compressed_segmentation: offset out of range"))
    };
    let base = word(0)? as usize; // channel 0 offset
    let gb = [0, 1, 2].map(|d| shape[d].div_ceil(block[d]) as usize);
    let (sx, sy, sz) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    let (bx, by, bz) = (block[0] as usize, block[1] as usize, block[2] as usize);
    let mut out = Array3::<u64>::zeros((sz, sy, sx));
    for gz in 0..gb[2] {
        for gy in 0..gb[1] {
            for gx in 0..gb[0] {
                let bi = gx + gb[0] * (gy + gb[1] * gz);
                let h0 = word(base + 2 * bi)?;
                let h1 = word(base + 2 * bi + 1)?;
                let table = base + (h0 & 0xFF_FFFF) as usize;
                let bits = (h0 >> 24) as usize;
                let values = base + h1 as usize;
                if bits > 32 {
                    return Err(err("compressed_segmentation: bad bit width"));
                }
                for z in 0..bz {
                    for y in 0..by {
                        for x in 0..bx {
                            let (ax, ay, az) = (gx * bx + x, gy * by + y, gz * bz + z);
                            if ax >= sx || ay >= sy || az >= sz {
                                continue;
                            }
                            let idx = if bits == 0 {
                                0
                            } else {
                                let k = (x + bx * (y + by * z)) * bits;
                                ((word(values + k / 32)? >> (k % 32)) & ((1u64 << bits) - 1) as u32)
                                    as usize
                            };
                            let lo = word(table + 2 * idx)? as u64;
                            let hi = word(table + 2 * idx + 1)? as u64;
                            out[[az, ay, ax]] = lo | (hi << 32);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Assemble the crop (x,y,z offset/shape) from all touching chunks; z,y,x out.
fn assemble<T: Copy + Default + Send + Sync>(
    scale: &Scale,
    offset: [u64; 3],
    shape: [u64; 3],
    dl: &Path,
    decode: impl Fn(&[u8], [u64; 3]) -> Result<Array3<T>> + Sync,
) -> Result<Array3<T>> {
    for d in 0..3 {
        if offset[d] < scale.voxel_offset[d]
            || offset[d] + shape[d] > scale.voxel_offset[d] + scale.size[d]
        {
            return Err(err(format!("crop outside volume on axis {d}")));
        }
    }
    let lo = [0, 1, 2].map(|d| (offset[d] - scale.voxel_offset[d]) / scale.chunk[d]);
    let hi = [0, 1, 2].map(|d| (offset[d] + shape[d] - scale.voxel_offset[d] - 1) / scale.chunk[d]);
    let mut coords = Vec::new();
    for cz in lo[2]..=hi[2] {
        for cy in lo[1]..=hi[1] {
            for cx in lo[0]..=hi[0] {
                coords.push([cx, cy, cz]);
            }
        }
    }
    eprintln!("{}: {} chunks", scale.base, coords.len());
    let chunks: Vec<([u64; 3], Option<Array3<T>>)> = coords
        .par_iter()
        .map(|&c| -> Result<_> {
            let (_, cshape) = scale.chunk_box(c);
            let data = scale.fetch_chunk(c, dl)?;
            Ok((c, data.map(|b| decode(&b, cshape)).transpose()?))
        })
        .collect::<Result<_>>()?;
    let mut out = Array3::<T>::from_elem(
        (shape[2] as usize, shape[1] as usize, shape[0] as usize),
        T::default(),
    );
    for (c, data) in chunks {
        let Some(data) = data else { continue };
        let (cstart, cshape) = scale.chunk_box(c);
        let a = [0, 1, 2].map(|d| cstart[d].max(offset[d]));
        let b = [0, 1, 2].map(|d| (cstart[d] + cshape[d]).min(offset[d] + shape[d]));
        let src = data.slice(s![
            (a[2] - cstart[2]) as usize..(b[2] - cstart[2]) as usize,
            (a[1] - cstart[1]) as usize..(b[1] - cstart[1]) as usize,
            (a[0] - cstart[0]) as usize..(b[0] - cstart[0]) as usize
        ]);
        out.slice_mut(s![
            (a[2] - offset[2]) as usize..(b[2] - offset[2]) as usize,
            (a[1] - offset[1]) as usize..(b[1] - offset[1]) as usize,
            (a[0] - offset[0]) as usize..(b[0] - offset[0]) as usize
        ])
        .assign(&src);
    }
    Ok(out)
}

/// Resample along z by `step` source slices per output slice, with
/// blockflow's resampler: linear for raw, nearest for labels. `step` is taken
/// as a ratio with a denominator of at most 16 (1.5 -> 2/3).
fn resample_z(
    raw: &Array3<u16>,
    truth: &Array3<u32>,
    step: f64,
) -> Result<(Array3<u16>, Array3<u32>)> {
    use blockflow::op::Anchor;
    use blockflow::ops::resample::{
        resample_linear_into, resample_nearest_into, Interpolation, Ratio, Resample,
    };
    let (down, up) = (1..=16usize)
        .map(|d| ((step * d as f64).round() as usize, d))
        .find(|&(n, d)| (n as f64 / d as f64 - step).abs() < 1e-9)
        .ok_or_else(|| err("--z-step must be a ratio with a denominator of at most 16"))?;
    let ratios = [Ratio::new(up, down)?, Ratio::new(1, 1)?, Ratio::new(1, 1)?];
    let (nz, ny, nx) = raw.dim();
    let shape = Resample::new(ratios, Interpolation::Linear).output_volume([nz, ny, nx])?;
    let at = Anchor::whole([nz, ny, nx]);
    let mut r = Array3::<u16>::zeros((shape[0], shape[1], shape[2]));
    let mut t = Array3::<u32>::zeros((shape[0], shape[1], shape[2]));
    resample_linear_into(raw.view(), &at, &ratios, r.view_mut())?;
    resample_nearest_into(truth.view(), &at, &ratios, t.view_mut())?;
    Ok((r, t))
}

fn write_crop(
    dir: &Path,
    raw: &Array3<u16>,
    truth: &Array3<u32>,
    info: &Value,
    z_stretch: u32,
) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(Error::backend)?;
    write_multiscale(&dir.join("raw.zarr"), &Voxels::from(raw.clone()), 1)?;
    write_multiscale(&dir.join("truth.zarr"), &Voxels::from(truth.clone()), 1)?;
    std::fs::write(
        dir.join("info.json"),
        serde_json::to_string_pretty(info).unwrap(),
    )
    .map_err(Error::backend)?;
    let values = raw.mapv(f64::from);
    let p = emseg::sample::masked_percentiles(
        values.view(),
        emseg::baseline::valid_mask(raw.view()).view(),
        &[0.5, 99.5],
    )?;
    qc::save(
        &qc::sheet(values.view(), None, z_stretch, (p[0], p[1])),
        &dir.join("raw.png"),
    )?;
    qc::save(
        &qc::sheet(values.view(), Some(truth.view()), z_stretch, (p[0], p[1])),
        &dir.join("truth.png"),
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.jobs.max(1))
        .build_global()
        .ok();
    if args.name.contains('/') || args.name.contains("..") {
        return Err(err("bad name"));
    }
    if args.offset.len() != 3 || args.shape.len() != 3 {
        return Err(err("--offset and --shape take x,y,z"));
    }
    let offset = [
        args.offset[0] as u64,
        args.offset[1] as u64,
        args.offset[2] as u64,
    ];
    let shape = [
        args.shape[0] as u64,
        args.shape[1] as u64,
        args.shape[2] as u64,
    ];
    if shape.iter().product::<u64>() > 1 << 28 {
        return Err(err("crop too large"));
    }
    let dl = args.downloads.join(&args.name);
    let image = Scale::load(&args.image, &dl.join("image"), "image", args.scale)?;
    let seg = Scale::load(&args.seg, &dl.join("seg"), "seg", args.scale)?;
    if image.encoding != "jpeg" || image.data_type != "uint8" {
        return Err(err(format!(
            "image: need uint8 jpeg, got {} {}",
            image.data_type, image.encoding
        )));
    }
    if seg.encoding != "compressed_segmentation" || seg.data_type != "uint64" {
        return Err(err(format!(
            "seg: need uint64 compressed_segmentation, got {} {}",
            seg.data_type, seg.encoding
        )));
    }
    if image.resolution != seg.resolution {
        return Err(err("image and segmentation resolutions differ"));
    }

    let raw8 = assemble(&image, offset, shape, &dl.join("image"), decode_jpeg)?;
    let block = seg.block;
    let labels = assemble(&seg, offset, shape, &dl.join("seg"), move |b, sh| {
        decode_cseg(b, sh, block)
    })?;

    let raw: Array3<u16> = raw8.mapv(|v| {
        let v = if args.invert { 255 - v } else { v };
        v as u16 * 256 + 128 // never 0: 0 marks invalid voxels in our pipeline
    });
    let ids: BTreeSet<u64> = labels.iter().copied().filter(|&v| v != 0).collect();
    if ids.len() >= u32::MAX as usize {
        return Err(err("too many labels"));
    }
    let map: HashMap<u64, u32> = ids
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as u32 + 1))
        .collect();
    let truth: Array3<u32> = labels.mapv(|v| if v == 0 { 0 } else { map[&v] });
    let labelled = truth.iter().filter(|&&v| v != 0).count() as f64 / truth.len() as f64;

    let res = image.resolution; // x,y,z nm
    let mut info = json!({
        "name": args.name,
        "image_source": args.image,
        "image_scale_key": image.key,
        "segmentation_source": args.seg,
        "segmentation_scale_key": seg.key,
        "offset_xyz": offset,
        "shape_zyx": [shape[2], shape[1], shape[0]],
        "voxel_size_nm_zyx": [res[2], res[1], res[0]],
        "licence": args.licence,
        "note": args.note,
        "inverted": args.invert,
        "raw_mapping": "u16 = u8 * 256 + 128 (after optional inversion)",
        "labels": ids.len(),
        "labelled_fraction": labelled,
        "relabelling": "source uint64 ids sorted ascending -> 1..n, 0 = unlabelled",
        "generated_by": "emseg-public",
    });
    let out = args.out.join(&args.name);
    write_crop(
        &out,
        &raw,
        &truth,
        &info,
        (res[2] / res[0]).round().max(1.0) as u32,
    )?;
    println!(
        "{}: shape_zyx={:?} labels={} labelled_fraction={:.3} -> {}",
        args.name,
        raw.dim(),
        ids.len(),
        labelled,
        out.display()
    );

    if let Some(step) = args.z_step {
        if !(step > 1.0 && step <= 8.0) {
            return Err(err("--z-step must be in (1, 8]"));
        }
        let suffix = format!("_z{}", format!("{step}").replace('.', ""));
        let (raw2, truth2) = resample_z(&raw, &truth, step)?;
        // Relabel consecutively again (some ids vanish with the dropped slices).
        let ids2: BTreeSet<u32> = truth2.iter().copied().filter(|&v| v != 0).collect();
        let map2: HashMap<u32, u32> = ids2
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32 + 1))
            .collect();
        let truth2 = truth2.mapv(|v| if v == 0 { 0 } else { map2[&v] });
        let name2 = format!("{}{suffix}", args.name);
        info["name"] = json!(name2);
        info["z_resample"] = json!({
            "step_source_slices": step,
            "raw": "blockflow resample_linear_into, z ratio 1/step",
            "truth": "blockflow resample_nearest_into, same ratio",
            "xy": "unchanged (source xy resolution kept; not resampled to 10 nm)",
        });
        info["shape_zyx"] = json!(raw2.shape());
        info["voxel_size_nm_zyx"] = json!([res[2] * step, res[1], res[0]]);
        info["labels"] = json!(ids2.len());
        info["labelled_fraction"] =
            json!(truth2.iter().filter(|&&v| v != 0).count() as f64 / truth2.len() as f64);
        let out2 = args.out.join(&name2);
        write_crop(
            &out2,
            &raw2,
            &truth2,
            &info,
            (step * res[2] / res[0]).round().max(1.0) as u32,
        )?;
        println!(
            "{name2}: shape_zyx={:?} labels={} -> {}",
            raw2.dim(),
            ids2.len(),
            out2.display()
        );
    }
    Ok(())
}
