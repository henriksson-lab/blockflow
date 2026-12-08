// SPDX-License-Identifier: MIT
//! A streaming OME-TIFF writer for multiscale OME-Zarr images (TCZYX, T = 1).
//!
//! * BigTIFF, tiled, zstd (50000) or deflate (8) tiles, one IFD per (z, c)
//!   plane in XYCZT order; the XY pyramid is SubIFDs (NewSubfileType 1), one per
//!   zarr level: SubIFD k of plane z is the zarr level-k plane covering z, from
//!   the level's z scale relative to level 0 (the zarr pyramid is 3-D; its
//!   planes are reused, so level-k tile data is written once and shared by
//!   offset across the planes it covers).
//! * Tiles are cut and compressed in parallel (rayon) per slab (one inner-chunk
//!   depth of z, one tile row of y), and a single writer appends them in order;
//!   reading/compression and writing overlap through a bounded channel.
//! * Every all-zero tile points at one shared compressed zero tile.
//! * OME-XML (first IFD of each file): physical sizes, channel names, and
//!   MapAnnotations for the zarr provenance and, when the zarr has one, the
//!   `source_index` table (piece index -> piece / source).
//! * `split_z = N` writes one file per N planes of z, each carrying the full
//!   OME-XML with UUID'd TiffData for every file (multi-file OME-TIFF).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

use assembly_render::zarr::{err, read_json, Error, Result, ZArray};
use rayon::prelude::*;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compression {
    Zstd(i32),
    Deflate(u32),
}

#[derive(Clone, Debug)]
pub struct Options {
    pub tile: usize,
    pub split_z: Option<usize>,
    pub compression: Compression,
    pub max_levels: Option<usize>,
}

pub struct Source {
    pub dir: PathBuf,
    pub levels: Vec<ZArray>,
    pub attrs: Value,
    /// Level-0 voxel size, composed from the dataset's and the multiscale's
    /// `scale`/`translation` transforms (looked up by type).
    pub scale_zyx: [f64; 3],
    pub origin_zyx: [f64; 3],
    /// The spatial axes' units as declared (`None` when absent).
    pub units_zyx: [Option<String>; 3],
    /// Per level, how many level-0 planes one plane spans along z (1 when
    /// the pyramid does not downsample z).
    pub z_factors: Vec<f64>,
    pub channels: Vec<String>,
    pub name: String,
}

/// `(scale, translation)` over `rank` axes of a dataset's transforms followed
/// by the multiscale's, with `sequence`s flattened and types looked up by name.
/// The dataset must declare a scale; vectors must match the rank.
fn compose(dataset: &Value, multiscale: &Value, rank: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    fn walk(t: &Value, out: &mut Vec<(bool, Vec<f64>)>) -> Result<()> {
        match t["type"].as_str() {
            Some(kind @ ("scale" | "translation")) => {
                let v = t[kind]
                    .as_array()
                    .ok_or(Error(format!("{kind} transform without values")))?
                    .iter()
                    .map(|x| x.as_f64().filter(|x| x.is_finite()))
                    .collect::<Option<Vec<f64>>>()
                    .ok_or(Error(format!("{kind} transform with a non-number")))?;
                out.push((kind == "scale", v));
            }
            Some("identity") => {}
            Some("sequence") => {
                for n in t["transformations"].as_array().into_iter().flatten() {
                    walk(n, out)?;
                }
            }
            other => return err(format!("unsupported coordinate transform {other:?}")),
        }
        Ok(())
    }
    let mut own = vec![];
    for t in dataset["coordinateTransformations"]
        .as_array()
        .into_iter()
        .flatten()
    {
        walk(t, &mut own)?;
    }
    if !own.iter().any(|(is_scale, _)| *is_scale) {
        return err("a dataset has no scale transform");
    }
    let mut global = vec![];
    for t in multiscale["coordinateTransformations"]
        .as_array()
        .into_iter()
        .flatten()
    {
        walk(t, &mut global)?;
    }
    let (mut scale, mut translation) = (vec![1.0; rank], vec![0.0; rank]);
    for (is_scale, v) in own.iter().chain(&global) {
        if v.len() != rank {
            return err(format!(
                "a transform has {} entries for {rank} axes",
                v.len()
            ));
        }
        for a in 0..rank {
            if *is_scale {
                if v[a] <= 0.0 {
                    return err("non-positive scale");
                }
                scale[a] *= v[a];
                translation[a] *= v[a];
            } else {
                translation[a] += v[a];
            }
        }
    }
    Ok((scale, translation))
}

/// The OME-XML `UnitsLength` symbol for an NGFF length unit.
pub fn ome_xml_length_unit(unit: &str) -> Option<&'static str> {
    Some(match unit {
        "angstrom" => "Å",
        "picometer" => "pm",
        "nanometer" => "nm",
        "micrometer" | "micron" | "µm" | "um" => "µm",
        "millimeter" => "mm",
        "centimeter" => "cm",
        "meter" => "m",
        "kilometer" => "km",
        "inch" => "in",
        "foot" => "ft",
        "yard" => "yd",
        "mile" => "mi",
        _ => return None,
    })
}

impl Source {
    pub fn open(dir: &Path) -> Result<Self> {
        let g = read_json(&dir.join("zarr.json"))?;
        let attrs = g["attributes"].clone();
        let ms = &attrs["ome"]["multiscales"][0];
        // Axes by name, not position: this writer needs t, c, z, y, x in order.
        let names: Vec<String> = ms["axes"]
            .as_array()
            .ok_or(Error("no multiscales axes".into()))?
            .iter()
            .map(|a| {
                a["name"]
                    .as_str()
                    .or(a.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
            })
            .collect();
        if names != ["t", "c", "z", "y", "x"] {
            return err(format!("expected t, c, z, y, x axes; found {names:?}"));
        }
        let units_zyx: [Option<String>; 3] =
            std::array::from_fn(|a| ms["axes"][2 + a]["unit"].as_str().map(String::from));
        let mut levels = vec![];
        let mut frames = vec![];
        for d in ms["datasets"]
            .as_array()
            .ok_or(Error("no multiscales datasets".into()))?
        {
            let path = d["path"]
                .as_str()
                .ok_or(Error("a dataset has no path".into()))?;
            levels.push(ZArray::open(dir.join(path))?);
            frames.push(compose(d, ms, 5).map_err(|e| Error(format!("level {path}: {}", e.0)))?);
        }
        if levels.is_empty() {
            return err("no multiscales datasets");
        }
        for l in &levels {
            if l.ndim() != 5 || l.shape[0] != 1 {
                return err("expected TCZYX arrays with T = 1");
            }
            if l.dtype != levels[0].dtype {
                return err("pyramid levels differ in data type");
            }
        }
        let z_factors = frames
            .iter()
            .map(|(scale, _)| scale[2] / frames[0].0[2])
            .collect();
        let nc = levels[0].shape[1];
        let channels = (0..nc)
            .map(|c| {
                attrs["ome"]["omero"]["channels"][c]["label"]
                    .as_str()
                    .map(String::from)
                    .unwrap_or(format!("C{c}"))
            })
            .collect();
        let (scale, origin) = &frames[0];
        Ok(Source {
            dir: dir.to_path_buf(),
            levels,
            scale_zyx: [scale[2], scale[3], scale[4]],
            origin_zyx: [origin[2], origin[3], origin[4]],
            units_zyx,
            z_factors,
            channels,
            name: ms["name"].as_str().unwrap_or("image").to_string(),
            attrs,
        })
    }

    /// The level-`k` plane holding level-0 plane `z`: the one whose extent
    /// (`z_factors[k]` level-0 planes) contains it, clamped to the level.
    pub fn level_plane(&self, k: usize, z: usize) -> usize {
        let f = self.z_factors[k].max(f64::MIN_POSITIVE);
        let plane = ((z as f64 + 0.5) / f).floor() as usize;
        plane.min(self.levels[k].shape[2] - 1)
    }
}

fn uuid() -> String {
    let mut b = [0u8; 16];
    if let Ok(mut f) = File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut b);
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: Vec<String> = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "urn:uuid:{}-{}-{}-{}-{}",
        h[0..4].concat(),
        h[4..6].concat(),
        h[6..8].concat(),
        h[8..10].concat(),
        h[10..16].concat()
    )
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// One output file: its z range, name and UUID.
#[derive(Clone)]
pub struct Part {
    pub path: PathBuf,
    pub z0: usize,
    pub z1: usize,
    pub uuid: String,
}

pub fn ome_xml(src: &Source, parts: &[Part], this: usize) -> String {
    let s0 = &src.levels[0].shape;
    let (c, z, y, x) = (s0[1], s0[2], s0[3], s0[4]);
    let mut o = String::new();
    o.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    o.push_str(&format!(
        "<OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" \
         xsi:schemaLocation=\"http://www.openmicroscopy.org/Schemas/OME/2016-06 http://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd\" \
         UUID=\"{}\" Creator=\"ome-tiff-writer {}\">",
        parts[this].uuid,
        env!("CARGO_PKG_VERSION")
    ));
    o.push_str(&format!(
        "<Image ID=\"Image:0\" Name=\"{}\">",
        esc(&src.name)
    ));
    let (pixel_type, bits) = match src.levels[0].dtype {
        assembly_render::zarr::Dtype::U8 => ("uint8", 8),
        assembly_render::zarr::Dtype::U16 => ("uint16", 16),
    };
    // A physical size is written only with a length unit OME-XML knows; an
    // unstated unit would otherwise read as the default, µm.
    let mut physical = String::new();
    for (axis, letter) in [(2, "X"), (1, "Y"), (0, "Z")] {
        if let Some(symbol) = src.units_zyx[axis].as_deref().and_then(ome_xml_length_unit) {
            physical.push_str(&format!(
                " PhysicalSize{letter}=\"{}\" PhysicalSize{letter}Unit=\"{}\"",
                src.scale_zyx[axis],
                esc(symbol)
            ));
        }
    }
    o.push_str(&format!(
        "<Pixels ID=\"Pixels:0\" DimensionOrder=\"XYCZT\" Type=\"{pixel_type}\" SignificantBits=\"{bits}\" BigEndian=\"false\" Interleaved=\"false\" \
         SizeX=\"{x}\" SizeY=\"{y}\" SizeZ=\"{z}\" SizeC=\"{c}\" SizeT=\"1\"{physical}>"
    ));
    for (i, n) in src.channels.iter().enumerate() {
        o.push_str(&format!(
            "<Channel ID=\"Channel:0:{i}\" Name=\"{}\" SamplesPerPixel=\"1\"/>",
            esc(n)
        ));
    }
    if parts.len() == 1 {
        o.push_str(&format!("<TiffData IFD=\"0\" PlaneCount=\"{}\"/>", z * c));
    } else {
        for p in parts {
            o.push_str(&format!(
                "<TiffData IFD=\"0\" FirstZ=\"{}\" FirstC=\"0\" FirstT=\"0\" PlaneCount=\"{}\"><UUID FileName=\"{}\">{}</UUID></TiffData>",
                p.z0,
                (p.z1 - p.z0) * c,
                esc(&p.path.file_name().unwrap().to_string_lossy()),
                p.uuid
            ));
        }
    }
    o.push_str("</Pixels>");
    let has_index = src.attrs.get("source_index").is_some();
    o.push_str("<AnnotationRef ID=\"Annotation:0\"/>");
    if has_index {
        o.push_str("<AnnotationRef ID=\"Annotation:1\"/>");
    }
    o.push_str("</Image><StructuredAnnotations>");
    o.push_str(
        "<MapAnnotation ID=\"Annotation:0\" Namespace=\"ome-tiff-writer/provenance\"><Value>",
    );
    let mut kv = vec![
        ("source_zarr".to_string(), src.dir.display().to_string()),
        ("origin_x".into(), src.origin_zyx[2].to_string()),
        ("origin_y".into(), src.origin_zyx[1].to_string()),
        ("origin_z".into(), src.origin_zyx[0].to_string()),
        (
            "origin_unit".into(),
            src.units_zyx[2].clone().unwrap_or_else(|| "none".into()),
        ),
        (
            "pyramid".into(),
            "SubIFD k = zarr level k, the plane covering z (XY sizes of level k)".into(),
        ),
    ];
    if let Some(ar) = src.attrs.get("assembly_render") {
        if let Some(a) = ar["provenance"]["assembly"].as_str() {
            kv.push(("assembly".into(), a.into()));
        }
        if let Some(a) = ar["provenance"]["assembly_sha256"].as_str() {
            kv.push(("assembly_sha256".into(), a.into()));
        }
        if let Some(a) = ar["params"]["manifest"].as_str() {
            kv.push(("manifest".into(), a.into()));
        }
        if let Some(a) = ar["fusion"].as_str() {
            kv.push(("fusion".into(), a.into()));
        }
    }
    for (k, v) in &kv {
        o.push_str(&format!("<M K=\"{}\">{}</M>", esc(k), esc(v)));
    }
    o.push_str("</Value></MapAnnotation>");
    if let Some(si) = src.attrs.get("source_index").and_then(|v| v.as_object()) {
        let ch = src.channels.iter().position(|c| c == "source_piece");
        o.push_str(
            "<MapAnnotation ID=\"Annotation:1\" Namespace=\"ome-tiff-writer/source_index\"><Value>",
        );
        if let Some(ch) = ch {
            o.push_str(&format!("<M K=\"channel\">{ch}</M>"));
        }
        let mut keys: Vec<&String> = si.keys().collect();
        keys.sort_by_key(|k| k.parse::<u64>().unwrap_or(u64::MAX));
        for k in keys {
            let e = &si[k];
            let v = match e["piece"].as_str() {
                Some(p) => format!(
                    "piece={p};disk={};source={}",
                    e["disk"],
                    e["source"].as_str().unwrap_or("")
                ),
                None => "none".to_string(),
            };
            o.push_str(&format!("<M K=\"{}\">{}</M>", esc(k), esc(&v)));
        }
        o.push_str("</Value></MapAnnotation>");
    }
    o.push_str("</StructuredAnnotations></OME>");
    o
}

/// (offset, bytecount) per tile, y-major.
type Tiles = Vec<(u64, u64)>;

struct Batch {
    /// (level, zk, c) -> tile row index -> compressed tiles (None = zero tile)
    items: Vec<((usize, usize, usize), usize, Vec<Option<Vec<u8>>>)>,
}

fn compress(c: Compression, raw: &[u8]) -> Result<Vec<u8>> {
    Ok(match c {
        Compression::Zstd(l) => zstd::bulk::compress(raw, l)?,
        Compression::Deflate(l) => {
            let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(l));
            e.write_all(raw)?;
            e.finish()?
        }
    })
}

pub struct Report {
    pub files: Vec<PathBuf>,
    pub bytes: u64,
    pub tiles: u64,
    pub zero_tiles: u64,
}

pub fn convert(input: &Path, output: &Path, opt: &Options) -> Result<Report> {
    let src = Source::open(input)?;
    let s0 = src.levels[0].shape.clone();
    let nz = s0[2];
    let name = output.file_name().unwrap().to_string_lossy().to_string();
    let stem = name
        .strip_suffix(".ome.tif")
        .or(name.strip_suffix(".ome.tiff"))
        .unwrap_or(&name)
        .to_string();
    let dir = output.parent().unwrap_or(Path::new("."));
    let parts: Vec<Part> = match opt.split_z {
        None => vec![Part {
            path: output.to_path_buf(),
            z0: 0,
            z1: nz,
            uuid: uuid(),
        }],
        Some(n) => (0..nz.div_ceil(n))
            .map(|i| Part {
                path: dir.join(format!("{stem}_z{:05}.ome.tif", i * n)),
                z0: i * n,
                z1: ((i + 1) * n).min(nz),
                uuid: uuid(),
            })
            .collect(),
    };
    let mut rep = Report {
        files: vec![],
        bytes: 0,
        tiles: 0,
        zero_tiles: 0,
    };
    for (i, p) in parts.iter().enumerate() {
        let (b, t, zt) = write_part(&src, &parts, i, opt)?;
        rep.files.push(p.path.clone());
        rep.bytes += b;
        rep.tiles += t;
        rep.zero_tiles += zt;
        eprintln!("wrote {} ({:.2} GB)", p.path.display(), b as f64 / 1e9);
    }
    Ok(rep)
}

fn write_part(src: &Source, parts: &[Part], this: usize, opt: &Options) -> Result<(u64, u64, u64)> {
    let part = &parts[this];
    let nl = opt.max_levels.unwrap_or(usize::MAX).min(src.levels.len());
    let nc = src.levels[0].shape[1];
    let t = opt.tile;
    let tmp = part.path.with_file_name(format!(
        ".{}.part",
        part.path.file_name().unwrap().to_string_lossy()
    ));
    let mut f = BufWriter::with_capacity(64 << 20, File::create(&tmp)?);
    // header: II, 43, 8, 0, first IFD offset (patched)
    f.write_all(&[b'I', b'I', 43, 0, 8, 0, 0, 0])?;
    f.write_all(&0u64.to_le_bytes())?;
    let mut pos: u64 = 16;
    let bytes_per_sample = src.levels[0].dtype.size();
    let zero = compress(opt.compression, &vec![0u8; t * t * bytes_per_sample])?;
    let zero_at = (pos, zero.len() as u64);
    f.write_all(&zero)?;
    pos += zero.len() as u64;
    let mut table: HashMap<(usize, usize, usize), Tiles> = HashMap::new();
    let (mut ntiles, mut nzero) = (0u64, 0u64);
    // producer: slabs (level, z group, tile row) -> compressed tiles, in parallel
    let (tx, rx) = sync_channel::<Result<Batch>>(2);
    std::thread::scope(|s| -> Result<()> {
        s.spawn(move || {
            for k in 0..nl {
                let a = &src.levels[k];
                let (zk, yk, xk) = (a.shape[2], a.shape[3], a.shape[4]);
                let (zlo, zhi) = (
                    src.level_plane(k, part.z0),
                    src.level_plane(k, part.z1 - 1).min(zk - 1),
                );
                let iz = a.inner[2].max(1);
                let ty = yk.div_ceil(t);
                let txn = xk.div_ceil(t);
                let mut g = zlo / iz;
                while g * iz <= zhi {
                    let z0 = (g * iz).max(zlo);
                    let z1 = ((g + 1) * iz).min(zhi + 1);
                    for tyi in 0..ty {
                        let y0 = tyi * t;
                        let y1 = (y0 + t).min(yk);
                        let res = (|| -> Result<Batch> {
                            let r = a.read_region_u16(
                                &[0, 0, z0, y0, 0],
                                &[1, nc, z1 - z0, y1 - y0, xk],
                            )?;
                            let jobs: Vec<(usize, usize, usize)> = (z0..z1)
                                .flat_map(|z| {
                                    (0..nc).flat_map(move |c| (0..txn).map(move |x| (z, c, x)))
                                })
                                .collect();
                            let enc: Vec<Option<Vec<u8>>> = jobs
                                .par_iter()
                                .map(|&(z, c, xi)| {
                                    let mut tile = vec![0u16; t * t];
                                    let x0 = xi * t;
                                    let x1 = (x0 + t).min(xk);
                                    let mut any = false;
                                    for yy in 0..y1 - y0 {
                                        let o = ((c * (z1 - z0) + (z - z0)) * (y1 - y0) + yy) * xk;
                                        let row = &r[o + x0..o + x1];
                                        if !any && row.iter().any(|&v| v != 0) {
                                            any = true;
                                        }
                                        tile[yy * t..yy * t + (x1 - x0)].copy_from_slice(row);
                                    }
                                    if !any {
                                        return Ok(None);
                                    }
                                    let raw: Vec<u8> = if bytes_per_sample == 1 {
                                        tile.iter().map(|&v| v as u8).collect()
                                    } else {
                                        tile.iter().flat_map(|v| v.to_le_bytes()).collect()
                                    };
                                    compress(opt.compression, &raw).map(Some)
                                })
                                .collect::<Result<_>>()?;
                            let mut items = vec![];
                            let mut it = enc.into_iter();
                            for z in z0..z1 {
                                for c in 0..nc {
                                    items.push(((k, z, c), tyi, (&mut it).take(txn).collect()));
                                }
                            }
                            Ok(Batch { items })
                        })();
                        let bad = res.is_err();
                        if tx.send(res).is_err() || bad {
                            return;
                        }
                    }
                    g += 1;
                }
            }
        });
        // consumer: sequential writes
        for b in rx {
            let b = b?;
            for (key, tyi, tiles) in b.items {
                let a = &src.levels[key.0];
                let txn = a.shape[4].div_ceil(t);
                let tyn = a.shape[3].div_ceil(t);
                let e = table.entry(key).or_insert_with(|| vec![(0, 0); tyn * txn]);
                for (xi, tl) in tiles.into_iter().enumerate() {
                    ntiles += 1;
                    e[tyi * txn + xi] = match tl {
                        None => {
                            nzero += 1;
                            zero_at
                        }
                        Some(d) => {
                            f.write_all(&d)?;
                            let at = (pos, d.len() as u64);
                            pos += d.len() as u64;
                            at
                        }
                    };
                }
            }
        }
        Ok(())
    })?;
    // IFDs: sub IFDs first, then the main chain
    let desc = ome_xml(src, parts, this);
    let mut first_main = 0u64;
    let mut prev_next_ptr: Option<u64> = None;
    let comp_tag: u16 = match opt.compression {
        Compression::Zstd(_) => 50000,
        Compression::Deflate(_) => 8,
    };
    for z in part.z0..part.z1 {
        for c in 0..nc {
            let mut subs = vec![];
            for k in 1..nl {
                let a = &src.levels[k];
                let zk = src.level_plane(k, z);
                let tiles = table
                    .get(&(k, zk, c))
                    .ok_or(Error(format!("missing tiles level {k} z {zk} c {c}")))?;
                let (off, _) = write_ifd(
                    &mut f,
                    &mut pos,
                    1,
                    a.shape[4],
                    a.shape[3],
                    t,
                    8 * bytes_per_sample as u16,
                    comp_tag,
                    tiles,
                    None,
                    &[],
                )?;
                subs.push(off);
            }
            let a = &src.levels[0];
            let tiles = table
                .get(&(0, z, c))
                .ok_or(Error(format!("missing tiles z {z} c {c}")))?;
            let d = if z == part.z0 && c == 0 {
                Some(desc.as_str())
            } else {
                None
            };
            let (off, next_ptr) = write_ifd(
                &mut f,
                &mut pos,
                0,
                a.shape[4],
                a.shape[3],
                t,
                8 * bytes_per_sample as u16,
                comp_tag,
                tiles,
                d,
                &subs,
            )?;
            match prev_next_ptr {
                None => first_main = off,
                Some(p) => {
                    f.flush()?;
                    let file = f.get_mut();
                    file.seek(SeekFrom::Start(p))?;
                    file.write_all(&off.to_le_bytes())?;
                    file.seek(SeekFrom::Start(pos))?;
                }
            }
            prev_next_ptr = Some(next_ptr);
        }
    }
    f.flush()?;
    let mut file = f.into_inner().map_err(|e| Error(e.to_string()))?;
    file.seek(SeekFrom::Start(8))?;
    file.write_all(&first_main.to_le_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, &part.path)?;
    Ok((pos, ntiles, nzero))
}

/// Append one IFD (+ its out-of-line values) at `pos`. Returns (IFD offset, offset of its next-IFD pointer).
#[allow(clippy::too_many_arguments)]
fn write_ifd(
    f: &mut BufWriter<File>,
    pos: &mut u64,
    subfile: u32,
    w: usize,
    h: usize,
    tile: usize,
    bits: u16,
    comp: u16,
    tiles: &Tiles,
    desc: Option<&str>,
    subifds: &[u64],
) -> Result<(u64, u64)> {
    // out-of-line data first
    let mut blob: Vec<u8> = vec![];
    let base = *pos;
    let mut ext = |data: &[u8]| -> u64 {
        let at = base + blob.len() as u64;
        blob.extend_from_slice(data);
        if blob.len() % 2 == 1 {
            blob.push(0);
        }
        at
    };
    // (tag, type, count, inline value bytes or external offset)
    let mut e: Vec<(u16, u16, u64, [u8; 8])> = vec![];
    let inl = |v: &[u8]| {
        let mut b = [0u8; 8];
        b[..v.len()].copy_from_slice(v);
        b
    };
    let short = |v: u16| inl(&v.to_le_bytes());
    let long = |v: u32| inl(&v.to_le_bytes());
    e.push((254, 4, 1, long(subfile)));
    e.push((256, 4, 1, long(w as u32)));
    e.push((257, 4, 1, long(h as u32)));
    e.push((258, 3, 1, short(bits)));
    e.push((259, 3, 1, short(comp)));
    e.push((262, 3, 1, short(1)));
    if let Some(d) = desc {
        let mut b = d.as_bytes().to_vec();
        b.push(0);
        let off = ext(&b);
        e.push((270, 2, b.len() as u64, off.to_le_bytes()));
    }
    e.push((277, 3, 1, short(1)));
    e.push((284, 3, 1, short(1)));
    let sw = b"ome-tiff-writer\0";
    let off = ext(sw);
    e.push((305, 2, sw.len() as u64, off.to_le_bytes()));
    e.push((322, 3, 1, short(tile as u16)));
    e.push((323, 3, 1, short(tile as u16)));
    let n = tiles.len() as u64;
    let offs: Vec<u8> = tiles.iter().flat_map(|t| t.0.to_le_bytes()).collect();
    let cnts: Vec<u8> = tiles.iter().flat_map(|t| t.1.to_le_bytes()).collect();
    if n == 1 {
        e.push((324, 16, 1, offs[..8].try_into().unwrap()));
        e.push((325, 16, 1, cnts[..8].try_into().unwrap()));
    } else {
        let o1 = ext(&offs);
        e.push((324, 16, n, o1.to_le_bytes()));
        let o2 = ext(&cnts);
        e.push((325, 16, n, o2.to_le_bytes()));
    }
    if !subifds.is_empty() {
        let b: Vec<u8> = subifds.iter().flat_map(|o| o.to_le_bytes()).collect();
        let v = if subifds.len() == 1 {
            b[..8].try_into().unwrap()
        } else {
            ext(&b).to_le_bytes()
        };
        e.push((330, 18, subifds.len() as u64, v));
    }
    e.push((339, 3, 1, short(1)));
    f.write_all(&blob)?;
    *pos += blob.len() as u64;
    let ifd_at = *pos;
    let mut ifd = Vec::with_capacity(8 + e.len() * 20 + 8);
    ifd.extend_from_slice(&(e.len() as u64).to_le_bytes());
    for (tag, ty, cnt, val) in &e {
        ifd.extend_from_slice(&tag.to_le_bytes());
        ifd.extend_from_slice(&ty.to_le_bytes());
        ifd.extend_from_slice(&cnt.to_le_bytes());
        ifd.extend_from_slice(val);
    }
    let next_ptr = ifd_at + ifd.len() as u64;
    ifd.extend_from_slice(&0u64.to_le_bytes());
    f.write_all(&ifd)?;
    *pos += ifd.len() as u64;
    Ok((ifd_at, next_ptr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn array(dir: &Path, shape: [usize; 5], dtype: &str) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("zarr.json"),
            json!({
                "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": dtype,
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": shape}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
            })
            .to_string(),
        )
        .unwrap();
    }

    /// Multiscale-level transforms, transforms in non-canonical order,
    /// uppercase axis names, nanometres, uint8 and an XY-only pyramid.
    #[test]
    fn metadata_is_read_by_type_and_name_with_units_dtype_and_z_factor() {
        let dir = std::env::temp_dir().join(format!("ome-tiff-writer-meta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let axes = ["T", "C", "Z", "Y", "X"]
            .iter()
            .map(|n| match *n {
                "T" => json!({"name": n, "type": "time"}),
                "C" => json!({"name": n, "type": "channel"}),
                _ => json!({"name": n, "type": "space", "unit": "nanometer"}),
            })
            .collect::<Vec<_>>();
        std::fs::write(
            dir.join("zarr.json"),
            json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {"version": "0.5",
            "multiscales": [{"axes": axes,
                "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 2, 2, 2]}],
                "datasets": [
                    {"path": "0", "coordinateTransformations": [
                        {"type": "sequence", "transformations": [
                            {"type": "scale", "scale": [1, 1, 300, 100, 100]},
                            {"type": "translation", "translation": [0, 0, 5, 6, 7]}]}]},
                    {"path": "1", "coordinateTransformations": [
                        {"type": "scale", "scale": [1, 1, 300, 200, 200]}]}
                ]}]}}})
            .to_string(),
        )
        .unwrap();
        array(&dir.join("0"), [1, 1, 8, 16, 16], "uint8");
        array(&dir.join("1"), [1, 1, 8, 8, 8], "uint8");
        let src = Source::open(&dir).unwrap();
        assert_eq!(src.scale_zyx, [600.0, 200.0, 200.0]);
        assert_eq!(src.origin_zyx, [10.0, 12.0, 14.0]);
        assert_eq!(src.z_factors, vec![1.0, 1.0]);
        assert_eq!(
            src.level_plane(1, 5),
            5,
            "an XY-only level keeps every plane"
        );
        let part = Part {
            path: dir.join("x.ome.tif"),
            z0: 0,
            z1: 8,
            uuid: "u".into(),
        };
        let xml = ome_xml(&src, &[part], 0);
        assert!(xml.contains("Type=\"uint8\""), "{xml}");
        assert!(
            xml.contains("PhysicalSizeZ=\"600\" PhysicalSizeZUnit=\"nm\""),
            "{xml}"
        );

        // A dataset without a scale is refused rather than read as zero.
        let mut group = read_json(&dir.join("zarr.json")).unwrap();
        group["attributes"]["ome"]["multiscales"][0]["datasets"][1]["coordinateTransformations"] =
            json!([{"type": "identity"}]);
        std::fs::write(dir.join("zarr.json"), group.to_string()).unwrap();
        assert!(Source::open(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_z_halving_level_maps_planes_by_its_scale() {
        let dir = std::env::temp_dir().join(format!("ome-tiff-writer-z-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let axes = ["t", "c", "z", "y", "x"]
            .iter()
            .map(|n| json!({"name": n}))
            .collect::<Vec<_>>();
        std::fs::write(
            dir.join("zarr.json"),
            json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
                "multiscales": [{"axes": axes, "datasets": [
                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1, 1, 1]}]},
                    {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 2, 2, 2]}]}
                ]}]}}})
            .to_string(),
        )
        .unwrap();
        array(&dir.join("0"), [1, 1, 8, 16, 16], "uint16");
        array(&dir.join("1"), [1, 1, 4, 8, 8], "uint16");
        let src = Source::open(&dir).unwrap();
        assert_eq!((src.level_plane(1, 5), src.level_plane(1, 7)), (2, 3));
        let xml = ome_xml(
            &src,
            &[Part {
                path: dir.join("x.ome.tif"),
                z0: 0,
                z1: 8,
                uuid: "u".into(),
            }],
            0,
        );
        assert!(
            !xml.contains("PhysicalSize"),
            "unitless axes get no physical size"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
