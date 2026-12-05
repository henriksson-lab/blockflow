// SPDX-License-Identifier: MIT
//! A deliberately small zarr v3 reader and writer: `uint8` / `uint16`
//! little-endian arrays, the `bytes`, `zstd`, `gzip` and `crc32c` codecs, and
//! `sharding_indexed` (index at the end or the start) around them. This is all
//! the assembly sources (BLAZE piece pyramids) and our own outputs use, and it
//! keeps chunk I/O fully under our control: every read is a positional read of
//! one inner chunk, every decode runs on the calling (rayon) thread.

use std::fs::File;
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde_json::{json, Value};

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(format!("io: {e}"))
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error(format!("json: {e}"))
    }
}
pub type Result<T> = std::result::Result<T, Error>;
pub fn err<T>(m: impl Into<String>) -> Result<T> {
    Err(Error(m.into()))
}

#[derive(Debug, Clone, PartialEq)]
pub enum Codec {
    Bytes,
    Zstd(i32),
    Gzip(u32),
    Crc32c,
    Sharding {
        inner: Vec<usize>,
        codecs: Vec<Codec>,
        index_codecs: Vec<Codec>,
        index_at_end: bool,
    },
}

fn parse_codecs(v: &Value) -> Result<Vec<Codec>> {
    let mut out = Vec::new();
    for c in v.as_array().ok_or(Error("codecs not a list".into()))? {
        let name = c["name"].as_str().unwrap_or("");
        let cfg = &c["configuration"];
        out.push(match name {
            "bytes" => {
                if cfg["endian"].as_str().unwrap_or("little") != "little" {
                    return err("big-endian arrays are not supported");
                }
                Codec::Bytes
            }
            "zstd" => Codec::Zstd(cfg["level"].as_i64().unwrap_or(0) as i32),
            "gzip" => Codec::Gzip(cfg["level"].as_u64().unwrap_or(6) as u32),
            "crc32c" => Codec::Crc32c,
            "sharding_indexed" => Codec::Sharding {
                inner: shape_of(&cfg["chunk_shape"])?,
                codecs: parse_codecs(&cfg["codecs"])?,
                index_codecs: parse_codecs(&cfg["index_codecs"])?,
                index_at_end: cfg["index_location"].as_str().unwrap_or("end") == "end",
            },
            other => return err(format!("unsupported codec {other}")),
        });
    }
    Ok(out)
}

fn codecs_json(c: &[Codec]) -> Value {
    Value::Array(
        c.iter()
            .map(|c| match c {
                Codec::Bytes => json!({"name": "bytes", "configuration": {"endian": "little"}}),
                Codec::Zstd(l) => json!({"name": "zstd", "configuration": {"level": l, "checksum": false}}),
                Codec::Gzip(l) => json!({"name": "gzip", "configuration": {"level": l}}),
                Codec::Crc32c => json!({"name": "crc32c"}),
                Codec::Sharding { inner, codecs, index_codecs, index_at_end } => json!({
                    "name": "sharding_indexed",
                    "configuration": {"chunk_shape": inner, "codecs": codecs_json(codecs),
                        "index_codecs": codecs_json(index_codecs), "index_location": if *index_at_end {"end"} else {"start"}}}),
            })
            .collect(),
    )
}

fn shape_of(v: &Value) -> Result<Vec<usize>> {
    v.as_array()
        .ok_or(Error("shape not a list".into()))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|x| x as usize)
                .ok_or(Error("bad shape".into()))
        })
        .collect()
}

/// Decode bytes-to-bytes codecs (in reverse order), returning raw little-endian bytes.
fn decode_b2b(mut data: Vec<u8>, codecs: &[Codec]) -> Result<Vec<u8>> {
    for c in codecs.iter().rev() {
        data = match c {
            Codec::Bytes => data,
            Codec::Zstd(_) => zstd::bulk::decompress(&data, 1 << 31)
                .or_else(|_| zstd::stream::decode_all(&data[..]))?,
            Codec::Gzip(_) => {
                let mut o = Vec::new();
                flate2::read::GzDecoder::new(&data[..]).read_to_end(&mut o)?;
                o
            }
            Codec::Crc32c => {
                if data.len() < 4 {
                    return err("crc32c: short");
                }
                let n = data.len() - 4;
                let want = u32::from_le_bytes(data[n..].try_into().unwrap());
                if crc32c::crc32c(&data[..n]) != want {
                    return err("crc32c mismatch");
                }
                data.truncate(n);
                data
            }
            Codec::Sharding { .. } => return err("nested sharding is not supported"),
        };
    }
    Ok(data)
}

fn encode_b2b(mut data: Vec<u8>, codecs: &[Codec]) -> Result<Vec<u8>> {
    for c in codecs {
        data = match c {
            Codec::Bytes => data,
            Codec::Zstd(l) => zstd::bulk::compress(&data, *l)?,
            Codec::Gzip(l) => {
                let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(*l));
                e.write_all(&data)?;
                e.finish()?
            }
            Codec::Crc32c => {
                let c = crc32c::crc32c(&data);
                data.extend_from_slice(&c.to_le_bytes());
                data
            }
            Codec::Sharding { .. } => return err("nested sharding is not supported"),
        };
    }
    Ok(data)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    U8,
    U16,
}
impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Dtype::U8 => 1,
            Dtype::U16 => 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Dtype::U8 => "uint8",
            Dtype::U16 => "uint16",
        }
    }
}

/// An open zarr v3 array (or a v2 array with zstd/no compressor, for old sources).
#[derive(Debug, Clone)]
pub struct ZArray {
    pub dir: PathBuf,
    pub shape: Vec<usize>,
    /// The chunk grid's chunk (a shard when sharded).
    pub chunk: Vec<usize>,
    /// The chunk that is encoded on its own (inner chunk when sharded, else `chunk`).
    pub inner: Vec<usize>,
    pub dtype: Dtype,
    pub fill: u64,
    sep: String,
    v2: bool,
    /// codecs applied to an inner chunk (bytes-to-bytes after `bytes`).
    inner_codecs: Vec<Codec>,
    index_codecs: Vec<Codec>,
    sharded: bool,
    index_at_end: bool,
}

pub fn read_json(p: &Path) -> Result<Value> {
    let s = std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
    Ok(serde_json::from_str(&s)?)
}

impl ZArray {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let zj = dir.join("zarr.json");
        if zj.exists() {
            let m = read_json(&zj)?;
            let shape = shape_of(&m["shape"])?;
            let chunk = shape_of(&m["chunk_grid"]["configuration"]["chunk_shape"])?;
            let dtype = match m["data_type"].as_str() {
                Some("uint16") => Dtype::U16,
                Some("uint8") => Dtype::U8,
                o => return err(format!("{}: unsupported dtype {o:?}", dir.display())),
            };
            let fill = m["fill_value"].as_u64().unwrap_or(0);
            let enc = &m["chunk_key_encoding"];
            let (sep, v2) = match enc["name"].as_str() {
                Some("v2") => (
                    enc["configuration"]["separator"]
                        .as_str()
                        .unwrap_or(".")
                        .to_string(),
                    true,
                ),
                _ => (
                    enc["configuration"]["separator"]
                        .as_str()
                        .unwrap_or("/")
                        .to_string(),
                    false,
                ),
            };
            let codecs = parse_codecs(&m["codecs"])?;
            let (inner, inner_codecs, index_codecs, sharded, index_at_end) = match codecs.as_slice()
            {
                [Codec::Sharding {
                    inner,
                    codecs,
                    index_codecs,
                    index_at_end,
                }] => (
                    inner.clone(),
                    codecs.clone(),
                    index_codecs.clone(),
                    true,
                    *index_at_end,
                ),
                _ => (chunk.clone(), codecs, vec![], false, true),
            };
            Ok(ZArray {
                dir,
                shape,
                chunk,
                inner,
                dtype,
                fill,
                sep,
                v2,
                inner_codecs,
                index_codecs,
                sharded,
                index_at_end,
            })
        } else {
            err(format!(
                "{}: no zarr.json (zarr v2 is not supported)",
                dir.display()
            ))
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    fn key(&self, idx: &[usize]) -> PathBuf {
        let parts: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
        if self.v2 {
            self.dir.join(parts.join(&self.sep))
        } else {
            self.dir
                .join(format!("c{}{}", self.sep, parts.join(&self.sep)))
        }
    }

    pub fn inner_elems(&self) -> usize {
        self.inner.iter().product()
    }

    /// Inner chunks per shard along each axis.
    fn per_shard(&self) -> Vec<usize> {
        self.chunk
            .iter()
            .zip(&self.inner)
            .map(|(c, i)| c / i)
            .collect()
    }

    /// The shard index (`n` pairs offset/nbytes) of the shard file, or None if absent.
    pub fn shard_index(&self, shard: &[usize]) -> Result<Option<(File, Vec<(u64, u64)>)>> {
        let path = self.key(shard);
        let f = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let n: usize = self.per_shard().iter().product();
        let mut ilen = 16 * n;
        if self.index_codecs.contains(&Codec::Crc32c) {
            ilen += 4;
        }
        let size = f.metadata()?.len();
        if (size as usize) < ilen {
            return err(format!("{}: shard shorter than its index", path.display()));
        }
        let mut buf = vec![0u8; ilen];
        f.read_exact_at(
            &mut buf,
            if self.index_at_end {
                size - ilen as u64
            } else {
                0
            },
        )?;
        let raw = decode_b2b(buf, &self.index_codecs)?;
        let idx = raw
            .chunks_exact(16)
            .map(|c| {
                (
                    u64::from_le_bytes(c[..8].try_into().unwrap()),
                    u64::from_le_bytes(c[8..].try_into().unwrap()),
                )
            })
            .collect();
        Ok(Some((f, idx)))
    }

    /// Raw little-endian bytes of one inner chunk (full inner-chunk shape), or None (fill).
    pub fn read_inner(&self, idx: &[usize]) -> Result<Option<Vec<u8>>> {
        if !self.sharded {
            let path = self.key(idx);
            let data = match std::fs::read(&path) {
                Ok(d) => d,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(e.into()),
            };
            return self.decode_inner(data).map(Some);
        }
        let ps = self.per_shard();
        let shard: Vec<usize> = idx.iter().zip(&ps).map(|(i, p)| i / p).collect();
        match self.shard_index(&shard)? {
            None => Ok(None),
            Some((f, index)) => self.read_from_shard(&f, &index, idx),
        }
    }

    /// Read inner chunk `idx` (global inner-chunk grid indices) from an opened shard.
    pub fn read_from_shard(
        &self,
        f: &File,
        index: &[(u64, u64)],
        idx: &[usize],
    ) -> Result<Option<Vec<u8>>> {
        let ps = self.per_shard();
        let mut lin = 0usize;
        for (i, p) in idx.iter().zip(&ps) {
            lin = lin * p + i % p;
        }
        let (off, n) = index[lin];
        if off == u64::MAX && n == u64::MAX {
            return Ok(None);
        }
        let mut buf = vec![0u8; n as usize];
        f.read_exact_at(&mut buf, off)?;
        self.decode_inner(buf).map(Some)
    }

    fn decode_inner(&self, data: Vec<u8>) -> Result<Vec<u8>> {
        let raw = decode_b2b(data, &self.inner_codecs)?;
        if raw.len() != self.inner_elems() * self.dtype.size() {
            return err(format!(
                "{}: decoded chunk has {} bytes, expected {}",
                self.dir.display(),
                raw.len(),
                self.inner_elems() * self.dtype.size()
            ));
        }
        Ok(raw)
    }

    /// Read a 5-D (or n-D) box as u16 (u8 arrays are widened), chunks decoded in parallel.
    pub fn read_region_u16(&self, start: &[usize], shape: &[usize]) -> Result<Vec<u16>> {
        let nd = self.ndim();
        assert_eq!(start.len(), nd);
        let total: usize = shape.iter().product();
        let mut out = vec![self.fill as u16; total];
        if total == 0 {
            return Ok(out);
        }
        // inner chunks touching the box
        let lo: Vec<usize> = (0..nd).map(|a| start[a] / self.inner[a]).collect();
        let hi: Vec<usize> = (0..nd)
            .map(|a| (start[a] + shape[a] - 1) / self.inner[a])
            .collect();
        let mut chunks = vec![];
        let mut cur = lo.clone();
        loop {
            chunks.push(cur.clone());
            let mut a = nd;
            loop {
                if a == 0 {
                    break;
                }
                a -= 1;
                cur[a] += 1;
                if cur[a] <= hi[a] {
                    break;
                }
                cur[a] = lo[a];
                if a == 0 {
                    a = usize::MAX;
                    break;
                }
            }
            if a == usize::MAX {
                break;
            }
        }
        // group by shard so each shard index is read once
        let ps = self.per_shard();
        let mut groups: std::collections::BTreeMap<Vec<usize>, Vec<Vec<usize>>> =
            Default::default();
        for c in chunks {
            let s: Vec<usize> = if self.sharded {
                c.iter().zip(&ps).map(|(i, p)| i / p).collect()
            } else {
                c.clone()
            };
            groups.entry(s).or_default().push(c);
        }
        let groups: Vec<_> = groups.into_iter().collect();
        let decoded: Vec<(Vec<usize>, Vec<u16>)> = groups
            .par_iter()
            .map(|(s, cs)| -> Result<Vec<(Vec<usize>, Vec<u16>)>> {
                let mut v = vec![];
                if self.sharded {
                    if let Some((f, index)) = self.shard_index(s)? {
                        let r: Vec<Result<Option<(Vec<usize>, Vec<u16>)>>> = cs
                            .par_iter()
                            .map(|c| {
                                Ok(self
                                    .read_from_shard(&f, &index, c)?
                                    .map(|b| (c.clone(), self.widen(&b))))
                            })
                            .collect();
                        for x in r {
                            if let Some(x) = x? {
                                v.push(x);
                            }
                        }
                    }
                } else if let Some(b) = self.read_inner(&cs[0])? {
                    v.push((cs[0].clone(), self.widen(&b)));
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();
        // copy: rows of the last axis
        let ostr = strides(shape);
        let istr = strides(&self.inner);
        let row = shape[nd - 1];
        let map: std::collections::HashMap<&[usize], &Vec<u16>> =
            decoded.iter().map(|(k, v)| (k.as_slice(), v)).collect();
        out.par_chunks_mut(row).enumerate().for_each(|(r, orow)| {
            // global coordinate of this output row (all axes but last)
            let mut g = vec![0usize; nd];
            let mut rem = r;
            for a in 0..nd - 1 {
                let s = ostr[a] / row;
                g[a] = start[a] + rem / s;
                rem %= s;
            }
            let mut ci: Vec<usize> = (0..nd).map(|a| g[a] / self.inner[a]).collect();
            let x0 = start[nd - 1];
            let x1 = x0 + row;
            let mut x = x0;
            while x < x1 {
                ci[nd - 1] = x / self.inner[nd - 1];
                let cx0 = ci[nd - 1] * self.inner[nd - 1];
                let cx1 = (cx0 + self.inner[nd - 1]).min(x1);
                if let Some(data) = map.get(ci.as_slice()) {
                    let mut o = 0;
                    for a in 0..nd - 1 {
                        o += (g[a] - ci[a] * self.inner[a]) * istr[a];
                    }
                    o += x - cx0;
                    orow[x - x0..cx1 - x0].copy_from_slice(&data[o..o + (cx1 - x)]);
                }
                x = cx1;
            }
        });
        Ok(out)
    }

    fn widen(&self, b: &[u8]) -> Vec<u16> {
        match self.dtype {
            Dtype::U16 => b
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            Dtype::U8 => b.iter().map(|&v| v as u16).collect(),
        }
    }
}

pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for a in (0..shape.len().saturating_sub(1)).rev() {
        s[a] = s[a + 1] * shape[a + 1];
    }
    s
}

// ------------------------------------------------------------------ writing

/// How a written array is laid out: grid chunk (= shard when sharded) and inner chunk.
#[derive(Debug, Clone)]
pub struct Layout {
    pub shape: Vec<usize>,
    pub chunk: Vec<usize>,
    pub inner: Vec<usize>,
    pub sharded: bool,
    pub dtype: Dtype,
    pub zstd_level: i32,
}

impl Layout {
    pub fn array_json(&self, dimension_names: &[&str]) -> Value {
        let inner_codecs = vec![Codec::Bytes, Codec::Zstd(self.zstd_level)];
        let codecs = if self.sharded {
            vec![Codec::Sharding {
                inner: self.inner.clone(),
                codecs: inner_codecs,
                index_codecs: vec![Codec::Bytes, Codec::Crc32c],
                index_at_end: true,
            }]
        } else {
            inner_codecs
        };
        json!({
            "zarr_format": 3, "node_type": "array", "shape": self.shape, "data_type": self.dtype.name(),
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": if self.sharded { &self.chunk } else { &self.inner }}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0, "codecs": codecs_json(&codecs), "attributes": {}, "dimension_names": dimension_names,
        })
    }

    pub fn create(&self, dir: &Path, dimension_names: &[&str]) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        write_atomic(
            &dir.join("zarr.json"),
            serde_json::to_string_pretty(&self.array_json(dimension_names))?.as_bytes(),
        )
    }

    /// Write one grid chunk (a shard, or the group of unsharded chunks it spans) from a
    /// buffer of the full `chunk` shape in C order. Inner chunks that are all zero (or
    /// lie wholly outside the array) are not stored. Inner chunks are encoded in
    /// parallel. Returns stored bytes.
    pub fn write_block(&self, dir: &Path, block: &[usize], data: &[u16]) -> Result<u64> {
        let nd = self.shape.len();
        let per: Vec<usize> = (0..nd).map(|a| self.chunk[a] / self.inner[a]).collect();
        let n: usize = per.iter().product();
        let cstr = strides(&self.chunk);
        let istr = strides(&self.inner);
        let ielems: usize = self.inner.iter().product();
        let row = self.inner[nd - 1];
        let enc: Vec<Option<Vec<u8>>> = (0..n)
            .into_par_iter()
            .map(|lin| -> Result<Option<Vec<u8>>> {
                let mut ii = vec![0usize; nd];
                let mut rem = lin;
                for a in (0..nd).rev() {
                    ii[a] = rem % per[a];
                    rem /= per[a];
                }
                // wholly outside the array?
                for a in 0..nd {
                    if block[a] * self.chunk[a] + ii[a] * self.inner[a] >= self.shape[a] {
                        return Ok(None);
                    }
                }
                let mut buf = Vec::with_capacity(ielems * self.dtype.size());
                let mut any = false;
                for r in 0..ielems / row {
                    let mut o = 0;
                    let mut rem = r * row;
                    for a in 0..nd - 1 {
                        let k = rem / istr[a];
                        rem %= istr[a];
                        o += (ii[a] * self.inner[a] + k) * cstr[a];
                    }
                    o += ii[nd - 1] * self.inner[nd - 1];
                    let src = &data[o..o + row];
                    if !any && src.iter().any(|&v| v != 0) {
                        any = true;
                    }
                    match self.dtype {
                        Dtype::U16 => src
                            .iter()
                            .for_each(|v| buf.extend_from_slice(&v.to_le_bytes())),
                        Dtype::U8 => src.iter().for_each(|&v| buf.push(v as u8)),
                    }
                }
                if !any {
                    return Ok(None);
                }
                Ok(Some(encode_b2b(
                    buf,
                    &[Codec::Bytes, Codec::Zstd(self.zstd_level)],
                )?))
            })
            .collect::<Result<_>>()?;
        if enc.iter().all(|e| e.is_none()) {
            return Ok(0);
        }
        if self.sharded {
            let mut out = Vec::with_capacity(
                enc.iter()
                    .map(|e| e.as_ref().map_or(0, |e| e.len()))
                    .sum::<usize>()
                    + 16 * n
                    + 4,
            );
            let mut index = Vec::with_capacity(16 * n);
            for e in &enc {
                match e {
                    Some(b) => {
                        index.extend_from_slice(&(out.len() as u64).to_le_bytes());
                        index.extend_from_slice(&(b.len() as u64).to_le_bytes());
                        out.extend_from_slice(b);
                    }
                    None => {
                        index.extend_from_slice(&u64::MAX.to_le_bytes());
                        index.extend_from_slice(&u64::MAX.to_le_bytes());
                    }
                }
            }
            out.extend_from_slice(&encode_b2b(index, &[Codec::Bytes, Codec::Crc32c])?);
            let parts: Vec<String> = block.iter().map(|i| i.to_string()).collect();
            let path = dir.join("c").join(parts.join("/"));
            write_atomic(&path, &out)?;
            Ok(out.len() as u64)
        } else {
            let mut total = 0u64;
            for (lin, e) in enc.iter().enumerate() {
                if let Some(b) = e {
                    let mut ii = vec![0usize; nd];
                    let mut rem = lin;
                    for a in (0..nd).rev() {
                        ii[a] = rem % per[a];
                        rem /= per[a];
                    }
                    let parts: Vec<String> = (0..nd)
                        .map(|a| (block[a] * per[a] + ii[a]).to_string())
                        .collect();
                    write_atomic(&dir.join("c").join(parts.join("/")), b)?;
                    total += b.len() as u64;
                }
            }
            Ok(total)
        }
    }
}

/// Write via a temporary sibling and rename (a killed writer leaves no half file).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let tmp = path.with_file_name(format!(
        ".{}.part",
        path.file_name().unwrap().to_string_lossy()
    ));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn write_group(dir: &Path, attributes: Value) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    write_atomic(
        &dir.join("zarr.json"),
        serde_json::to_string_pretty(
            &json!({"zarr_format": 3, "node_type": "group", "attributes": attributes}),
        )?
        .as_bytes(),
    )
}
