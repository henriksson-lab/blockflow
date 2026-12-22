// SPDX-License-Identifier: MIT
//! The assembly manifest (`assembly_render_manifest_v1`, written by the
//! imaging repository's `disk_fit/assembly_manifest.py`) and the per-piece
//! inverse map: output voxel centre (um) -> source physical position (um).
//!
//! Per piece: `q = M (X, Y, Z, 1)` (rigid pose, disk stacking and the affine
//! part of a vertical-only flattening map, composed), then
//! `p = (q_x, q_y, q_z + off(q))` with `off` a tabulated inverse of the camera-z
//! displacement (trilinear, clamped), then `source_um = anchor + 1000 p`.
//!
//! A piece with a finishing field (`field` entry, `crate::field`) replaces the affine `q` by the field chain
//! `q = layer_um_to_q_mm (L + D(L), 1)`, `L = out_um_to_layer_um (X, Y, Z, 1)`; the field document is read once per
//! piece at load. Pieces without one (and manifests without fields) take exactly the affine path.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::zarr::{err, read_json, Error, Result, ZArray};

/// A float32 C-order .npy array (z, y, x).
pub struct Grid3 {
    pub data: Vec<f32>,
    pub shape: [usize; 3],
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
}

pub fn read_npy_f32(path: &Path) -> Result<(Vec<f32>, Vec<usize>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return err(format!("{}: not an npy file", path.display()));
    }
    let (hlen, hstart) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize,
            12,
        )
    };
    let h = String::from_utf8_lossy(&b[hstart..hstart + hlen]).to_string();
    if !h.contains("'descr': '<f4'") || h.contains("'fortran_order': True") {
        return err(format!(
            "{}: need little-endian float32 C order, got {h}",
            path.display()
        ));
    }
    let s = h
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or(Error("npy: no shape".into()))?;
    let shape: Vec<usize> = s
        .split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse().unwrap())
        .collect();
    let data: Vec<f32> = b[hstart + hlen..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if data.len() != shape.iter().product::<usize>() {
        return err(format!("{}: size mismatch", path.display()));
    }
    Ok((data, shape))
}

impl Grid3 {
    /// Trilinear, clamped to the grid.
    #[inline]
    pub fn at(&self, q: [f64; 3]) -> f64 {
        let n = [self.shape[2], self.shape[1], self.shape[0]]; // x, y, z
        let mut i = [0usize; 3];
        let mut t = [0f64; 3];
        for a in 0..3 {
            let f = ((q[a] - self.origin[a]) / self.spacing[a]).clamp(0.0, (n[a] - 1) as f64);
            let fl = f.floor();
            i[a] = (fl as usize).min(n[a].saturating_sub(2));
            t[a] = f - i[a] as f64;
        }
        let (sx, sy) = (1usize, n[0]);
        let sz = n[0] * n[1];
        let b = i[2] * sz + i[1] * sy + i[0] * sx;
        let d = &self.data;
        let c = |o: usize| d[b + o] as f64;
        let x00 = c(0) + (c(sx) - c(0)) * t[0];
        let x10 = c(sy) + (c(sy + sx) - c(sy)) * t[0];
        let x01 = c(sz) + (c(sz + sx) - c(sz)) * t[0];
        let x11 = c(sz + sy) + (c(sz + sy + sx) - c(sz + sy)) * t[0];
        let y0 = x00 + (x10 - x00) * t[1];
        let y1 = x01 + (x11 - x01) * t[1];
        y0 + (y1 - y0) * t[2]
    }
}

/// One source pyramid level.
#[derive(Clone)]
pub struct SourceLevel {
    pub path: String,
    pub shape_xyz: [usize; 3],
    pub channels: usize,
    pub scale_um: [f64; 3],
    pub trans_um: [f64; 3],
}

pub struct Piece {
    pub id: String,
    pub label: u16,
    pub disk: i64,
    pub source_path: PathBuf,
    pub levels: Vec<SourceLevel>,
    pub arrays: Vec<ZArray>,
    pub anchor_um: [f64; 3],
    pub m: [[f64; 4]; 3],
    pub off: Grid3,
    /// finishing field chain (`field` entry), if any
    pub field: Option<crate::field::PieceField>,
    pub z_base_um: f64,
    pub thickness_um: f64,
    /// clip box (um): x, y, z half-open on voxel centres
    pub clip: [[f64; 2]; 3],
    /// source box (frame mm), level-0 voxel centres
    pub src_lo: [f64; 3],
    pub src_hi: [f64; 3],
}

pub struct Manifest {
    pub path: PathBuf,
    pub json: Value,
    pub origin_um: [f64; 3],
    pub extent_um: [f64; 3],
    pub channels: Vec<String>,
    pub pieces: Vec<Piece>,
    pub sha256: String,
}

fn f3(v: &Value) -> Result<[f64; 3]> {
    let a = v
        .as_array()
        .ok_or(Error(format!("expected 3-vector, got {v}")))?;
    if a.len() != 3 {
        return err("expected 3-vector");
    }
    Ok([
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    ])
}
fn f2(v: &Value) -> [f64; 2] {
    [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let json = read_json(path)?;
        if json["schema"] != "assembly_render_manifest_v1" {
            return err("manifest schema is not assembly_render_manifest_v1");
        }
        let dir = path.parent().unwrap_or(Path::new("."));
        let cv = &json["canvas"];
        let origin_um = f3(&cv["origin_um_xyz"])?;
        let extent_um = f3(&cv["extent_um_xyz"])?;
        let channels = json["channels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["label"].as_str().unwrap().to_string())
            .collect();
        use rayon::prelude::*;
        let pieces: Vec<Piece> = json["pieces"]
            .as_array()
            .unwrap()
            .par_iter()
            .map(|p| -> Result<Piece> {
                let src = &p["source"];
                let spath = PathBuf::from(src["path"].as_str().unwrap());
                let mut levels = vec![];
                let mut arrays = vec![];
                for l in src["levels"].as_array().unwrap() {
                    let sh = l["shape_tczyx"].as_array().unwrap();
                    let s = f3(&l["scale_zyx_um"])?;
                    let t = f3(&l["translation_zyx_um"])?;
                    let lv = SourceLevel {
                        path: l["path"].as_str().unwrap().to_string(),
                        shape_xyz: [
                            sh[4].as_u64().unwrap() as usize,
                            sh[3].as_u64().unwrap() as usize,
                            sh[2].as_u64().unwrap() as usize,
                        ],
                        channels: sh[1].as_u64().unwrap() as usize,
                        scale_um: [s[2], s[1], s[0]],
                        trans_um: [t[2], t[1], t[0]],
                    };
                    arrays.push(ZArray::open(spath.join(&lv.path))?);
                    levels.push(lv);
                }
                let fl = &p["flatten"]["off"];
                let (data, shape) = read_npy_f32(&dir.join(fl["file"].as_str().unwrap()))?;
                let off = Grid3 {
                    data,
                    shape: [shape[0], shape[1], shape[2]],
                    origin: f3(&fl["origin_mm_xyz"])?,
                    spacing: f3(&fl["spacing_mm_xyz"])?,
                };
                let mj = p["out_um_to_q_mm"].as_array().unwrap();
                let mut m = [[0f64; 4]; 3];
                for r in 0..3 {
                    for c in 0..4 {
                        m[r][c] = mj[r][c].as_f64().unwrap();
                    }
                }
                let clip = &p["clip_um"];
                let field = match p.get("field") {
                    Some(f) if f.is_object() => Some(crate::field::PieceField::load(f, dir)?),
                    _ => None,
                };
                Ok(Piece {
                    id: p["id"].as_str().unwrap().to_string(),
                    label: p["label"].as_u64().unwrap() as u16,
                    disk: p["disk"].as_i64().unwrap_or(0),
                    source_path: spath,
                    levels,
                    arrays,
                    anchor_um: f3(&src["anchor_um_xyz"])?,
                    m,
                    off,
                    field,
                    z_base_um: p["gate"]["z_base_um"].as_f64().unwrap(),
                    thickness_um: p["gate"]["thickness_um"].as_f64().unwrap(),
                    clip: [f2(&clip["x"]), f2(&clip["y"]), f2(&clip["z"])],
                    src_lo: f3(&p["source_box_mm_xyz"]["lo"])?,
                    src_hi: f3(&p["source_box_mm_xyz"]["hi"])?,
                })
            })
            .collect::<Result<_>>()?;
        let sha256 = sha256_file(path)?;
        Ok(Manifest {
            path: path.to_path_buf(),
            json,
            origin_um,
            extent_um,
            channels,
            pieces,
            sha256,
        })
    }
}

/// sha256 via the system `sha256sum` (avoids a crypto dependency for one digest).
pub fn sha256_file(path: &Path) -> Result<String> {
    let o = std::process::Command::new("sha256sum").arg(path).output()?;
    Ok(String::from_utf8_lossy(&o.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string())
}

impl Piece {
    /// Output voxel centre (um) -> q (frame mm): affine, or through the piece's field chain.
    #[inline]
    pub fn q(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        if let Some(f) = &self.field {
            return f.q([x, y, z]);
        }
        let m = &self.m;
        [
            m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
            m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
            m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
        ]
    }
    /// q -> p (frame mm)
    #[inline]
    pub fn p(&self, q: [f64; 3]) -> [f64; 3] {
        [q[0], q[1], q[2] + self.off.at(q)]
    }
    /// p (frame mm) -> continuous voxel index (x, y, z) at source level `l`.
    #[inline]
    pub fn index(&self, l: usize, p: [f64; 3]) -> [f64; 3] {
        let lv = &self.levels[l];
        [
            (self.anchor_um[0] + 1000.0 * p[0] - lv.trans_um[0]) / lv.scale_um[0],
            (self.anchor_um[1] + 1000.0 * p[1] - lv.trans_um[1]) / lv.scale_um[1],
            (self.anchor_um[2] + 1000.0 * p[2] - lv.trans_um[2]) / lv.scale_um[2],
        ]
    }
    /// The output-voxel index box [lo, hi) of this piece at `pitch` (x, y, z), from
    /// the clip box and the disk gate (h in [0, T]).
    pub fn voxel_box(
        &self,
        origin: [f64; 3],
        pitch: f64,
        shape: [usize; 3],
    ) -> Option<[[usize; 2]; 3]> {
        let eps = 1e-6;
        let mut b = [[0usize; 2]; 3];
        for a in 0..3 {
            let (mut lo, hi) = (self.clip[a][0], self.clip[a][1]);
            let mut hi_incl = f64::INFINITY;
            if a == 2 {
                lo = lo.max(self.z_base_um);
                hi_incl = self.z_base_um + self.thickness_um;
            }
            let i0 = ((lo - origin[a]) / pitch - eps).ceil().max(0.0) as usize;
            let mut i1 = ((hi - origin[a]) / pitch - eps).ceil().max(0.0) as usize; // centres < hi
            if hi_incl.is_finite() {
                i1 = i1.min(((hi_incl - origin[a]) / pitch + eps).floor().max(-1.0) as usize + 1);
            }
            let i1 = i1.min(shape[a]);
            if i0 >= i1 {
                return None;
            }
            b[a] = [i0, i1];
        }
        Some(b)
    }
}
