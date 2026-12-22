// SPDX-License-Identifier: MIT
//! Finishing fields of a piece: `bspline_displacement_v1` documents (ROZT's deformation format), evaluated as the
//! manifest's `field` entry prescribes.
//!
//! Written from the format's published convention (newvolim `docs/design/BSPLINE_TRANSFORM_LAYERS.md`, "Exact
//! convention"), not from its code: for a point `p` (um, along the document's axes) and each grid (the base and every
//! level, summed), `t = (p - origin) / spacing`, `b = floor(t)`, `f = t - b`; control indices `b-1 .. b+2` contribute
//! with the uniform cubic B-spline weights `(1-f)^3/6, (3f^3 - 6f^2 + 4)/6, (-3f^3 + 3f^2 + 3f + 1)/6, f^3/6`;
//! controls outside the stored grid are zero. Two-axis documents are constant along the third axis. `ctrl_um` is
//! nested arrays `[component][(z)][y][x]` or the encoded form (`f64le_shuffle_zlib_base64` / `f32le_...`).
//!
//! The chain of a piece with a field (`PieceField::q`): `L = out_um_to_layer_um (X, Y, Z, 1)`, `L' = L + D(L)` (all
//! axes of the document: ROZT's pull semantics), `q = layer_um_to_q_mm (L', 1)`; then the flattening as without a
//! field. The imaging repository's `ulf_core::manifest::PieceChain::source_um` is the reference; `tests/field_chain.rs`
//! pins both to the same numbers.

use std::io::Read;

use serde_json::Value;

use crate::zarr::{err, Error, Result};

/// One control grid over `n` (2 or 3) axes.
#[derive(Clone, Debug)]
struct Grid {
    origin: [f64; 3],
    spacing: [f64; 3],
    /// knots per axis in axis order (x-like first), unused axes 1
    shape: [usize; 3],
    /// component-major: `((c * s2 + k) * s1 + i) * s0 + j` with (j, i, k) along axes 0, 1, 2
    ctrl: Vec<f64>,
}

/// A `bspline_displacement_v1` document.
#[derive(Clone, Debug)]
pub struct Bspline {
    /// the frame axis (0 = x, 1 = y, 2 = z) of each document axis
    axes: Vec<usize>,
    grids: Vec<Grid>,
}

fn nums(v: &Value, what: &str) -> Result<Vec<f64>> {
    v.as_array()
        .ok_or(Error(format!("field: {what} is not an array")))?
        .iter()
        .map(|x| x.as_f64().ok_or(Error(format!("field: {what}: not a number"))))
        .collect()
}

fn b64(s: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut nb) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return err("field: bad base64"),
        } as u32;
        acc = (acc << 6) | v;
        nb += 6;
        if nb >= 8 {
            nb -= 8;
            out.push((acc >> nb) as u8);
        }
    }
    Ok(out)
}

/// `ctrl_um`: nested arrays, or an encoded grid; values in `[component][(z)][y][x]` order and the shape found
fn ctrl_values(v: &Value) -> Result<(Vec<f64>, Vec<usize>)> {
    if let Some(enc) = v.get("encoding").and_then(Value::as_str) {
        let shape: Vec<usize> = nums(&v["shape"], "ctrl_um.shape")?.iter().map(|x| *x as usize).collect();
        let raw = b64(v["data"].as_str().ok_or(Error("field: encoded ctrl_um without data".into()))?)?;
        let mut z = Vec::new();
        flate2::read::ZlibDecoder::new(&raw[..]).read_to_end(&mut z)?;
        let w = match enc {
            "f64le_shuffle_zlib_base64" => 8,
            "f32le_shuffle_zlib_base64" => 4,
            _ => return err(&format!("field: unknown ctrl_um encoding {enc}")),
        };
        let n: usize = shape.iter().product();
        if z.len() != n * w {
            return err("field: encoded ctrl_um size does not match its shape");
        }
        // un-shuffle: byte b of value i is at b * n + i
        let vals = (0..n)
            .map(|i| {
                let mut bytes = [0u8; 8];
                for b in 0..w {
                    bytes[b] = z[b * n + i];
                }
                if w == 8 {
                    f64::from_le_bytes(bytes)
                } else {
                    f32::from_le_bytes(bytes[..4].try_into().unwrap()) as f64
                }
            })
            .collect();
        return Ok((vals, shape));
    }
    let mut shape = vec![];
    let mut cur = v;
    while let Some(a) = cur.as_array() {
        shape.push(a.len());
        if a.is_empty() {
            break;
        }
        cur = &a[0];
    }
    let mut vals = Vec::new();
    fn flat(v: &Value, out: &mut Vec<f64>) -> Result<()> {
        match v {
            Value::Array(a) => a.iter().try_for_each(|x| flat(x, out)),
            x => {
                out.push(x.as_f64().ok_or(Error("field: ctrl_um: not a number".into()))?);
                Ok(())
            }
        }
    }
    flat(v, &mut vals)?;
    Ok((vals, shape))
}

impl Bspline {
    pub fn from_json(doc: &Value) -> Result<Bspline> {
        if doc["type"] != "bspline_displacement_v1" {
            return err("field: not a bspline_displacement_v1 document");
        }
        if doc.get("frame").and_then(Value::as_str).unwrap_or("layer_physical_um") != "layer_physical_um"
            || doc.get("basis").and_then(Value::as_str).unwrap_or("uniform_cubic_bspline") != "uniform_cubic_bspline"
            || doc.get("knot_origin_offset").and_then(Value::as_i64).unwrap_or(-1) != -1
        {
            return err("field: unsupported frame / basis / knot_origin_offset");
        }
        if doc.get("min_reader_version").and_then(Value::as_i64).unwrap_or(1) > 3 {
            return err("field: min_reader_version > 3");
        }
        let axes: Vec<usize> = match doc.get("axes") {
            None => vec![0, 1],
            Some(a) => a
                .as_array()
                .ok_or(Error("field: axes".into()))?
                .iter()
                .map(|x| match x.as_str() {
                    Some("x") => Ok(0),
                    Some("y") => Ok(1),
                    Some("z") => Ok(2),
                    _ => err("field: axes must name x, y, z"),
                })
                .collect::<Result<_>>()?,
        };
        let n = axes.len();
        if !(n == 2 || n == 3) {
            return err("field: 2 or 3 axes");
        }
        let grid = |g: &Value| -> Result<Grid> {
            let o = nums(&g["origin_um"], "origin_um")?;
            let s = nums(&g["spacing_um"], "spacing_um")?;
            // shape is [ny, nx] / [nz, ny, nx]: reversed axis order
            let sh: Vec<usize> = nums(&g["shape"], "shape")?.iter().map(|x| *x as usize).collect();
            if o.len() != n || s.len() != n || sh.len() != n || s.iter().any(|x| !(*x > 0.0)) {
                return err("field: origin / spacing / shape do not match the axes");
            }
            let (ctrl, csh) = ctrl_values(&g["ctrl_um"])?;
            let mut want = vec![n];
            want.extend(sh.iter().copied());
            if csh != want || ctrl.len() != want.iter().product::<usize>() || ctrl.iter().any(|x| !x.is_finite()) {
                return err("field: ctrl_um does not have shape [components][(nz)][ny][nx]");
            }
            let mut shape = [1usize; 3];
            let (mut origin, mut spacing) = ([0.0; 3], [1.0; 3]);
            for a in 0..n {
                shape[a] = sh[n - 1 - a];
                origin[a] = o[a];
                spacing[a] = s[a];
            }
            Ok(Grid { origin, spacing, shape, ctrl })
        };
        let mut grids = vec![grid(doc)?];
        if let Some(ls) = doc.get("levels").and_then(Value::as_array) {
            for l in ls {
                grids.push(grid(l)?);
            }
        }
        Ok(Bspline { axes, grids })
    }

    /// Displacement (um, frame axes x, y, z) at frame point `p` (um).
    pub fn displacement(&self, p: [f64; 3]) -> [f64; 3] {
        let n = self.axes.len();
        let mut out = [0.0; 3];
        for g in &self.grids {
            // per document axis: first contributing control index and the four weights
            let mut b0 = [0i64; 3];
            let mut w = [[0.0f64; 4]; 3];
            for a in 0..3 {
                if a >= n {
                    w[a] = [0.0, 1.0, 0.0, 0.0];
                    b0[a] = -1;
                    continue;
                }
                let t = (p[self.axes[a]] - g.origin[a]) / g.spacing[a];
                let b = t.floor();
                let f = t - b;
                let (f2, f3) = (f * f, f * f * f);
                w[a] = [
                    (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0,
                    (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
                    (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0,
                    f3 / 6.0,
                ];
                b0[a] = b as i64 - 1;
            }
            let [s0, s1, s2] = g.shape;
            let plane = s0 * s1 * s2;
            for c in 0..n {
                let base = c * plane;
                let mut acc = 0.0;
                for dk in 0..4 {
                    let k = b0[2] + dk as i64;
                    if w[2][dk] == 0.0 || k < 0 || k >= s2 as i64 {
                        continue;
                    }
                    for di in 0..4 {
                        let i = b0[1] + di as i64;
                        if i < 0 || i >= s1 as i64 {
                            continue;
                        }
                        let wki = w[2][dk] * w[1][di];
                        let row = base + (k as usize * s1 + i as usize) * s0;
                        for dj in 0..4 {
                            let j = b0[0] + dj as i64;
                            if j < 0 || j >= s0 as i64 {
                                continue;
                            }
                            acc += wki * w[0][dj] * g.ctrl[row + j as usize];
                        }
                    }
                }
                out[self.axes[c]] += acc;
            }
        }
        out
    }
}

/// A piece's field chain (manifest `pieces[].field`).
#[derive(Clone, Debug)]
pub struct PieceField {
    pub file: String,
    pub ka: [[f64; 4]; 3],
    pub kb: [[f64; 4]; 3],
    pub d: Bspline,
    pub mirrored: bool,
}

#[inline]
fn aff(m: &[[f64; 4]; 3], x: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * x[0] + m[0][1] * x[1] + m[0][2] * x[2] + m[0][3],
        m[1][0] * x[0] + m[1][1] * x[1] + m[1][2] * x[2] + m[1][3],
        m[2][0] * x[0] + m[2][1] * x[1] + m[2][2] * x[2] + m[2][3],
    ]
}

pub fn mat34(v: &Value) -> Result<[[f64; 4]; 3]> {
    let mut m = [[0f64; 4]; 3];
    let rows = v.as_array().ok_or(Error("expected a 3 x 4 matrix".into()))?;
    if rows.len() != 3 {
        return err("expected a 3 x 4 matrix");
    }
    for r in 0..3 {
        let a = nums(&rows[r], "matrix row")?;
        if a.len() != 4 {
            return err("expected a 3 x 4 matrix");
        }
        m[r].copy_from_slice(&a);
    }
    Ok(m)
}

impl PieceField {
    /// The manifest entry `field` of a piece; the document is read from `dir/<file>` (once per piece).
    pub fn load(entry: &Value, dir: &std::path::Path) -> Result<PieceField> {
        let file = entry["file"].as_str().ok_or(Error("field: no file".into()))?.to_string();
        if entry.get("frame").and_then(Value::as_str).unwrap_or("layer_physical_um") != "layer_physical_um" {
            return err("field: frame is not layer_physical_um");
        }
        let doc = crate::zarr::read_json(&dir.join(&file))?;
        Ok(PieceField {
            ka: mat34(&entry["out_um_to_layer_um"])?,
            kb: mat34(&entry["layer_um_to_q_mm"])?,
            d: Bspline::from_json(&doc)?,
            mirrored: entry.get("mirrored").and_then(Value::as_bool).unwrap_or(false),
            file,
        })
    }

    /// Layer point (um) of output point X (um), before the field.
    #[inline]
    pub fn layer_um(&self, x: [f64; 3]) -> [f64; 3] {
        aff(&self.ka, x)
    }

    /// q (frame mm) of output point X (um) through the field.
    #[inline]
    pub fn q(&self, x: [f64; 3]) -> [f64; 3] {
        let l = aff(&self.ka, x);
        let d = self.d.displacement(l);
        aff(&self.kb, [l[0] + d[0], l[1] + d[1], l[2] + d[2]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// the format document's worked example (two axes)
    #[test]
    fn worked_example() {
        let mut c = vec![vec![vec![0.0; 4]; 3]; 2];
        c[0][1][2] = 100.0;
        c[1][1][1] = -60.0;
        let doc = json!({"type": "bspline_displacement_v1", "origin_um": [1000.0, 2000.0], "spacing_um": [500.0, 400.0],
                         "shape": [3, 4], "ctrl_um": c});
        let b = Bspline::from_json(&doc).unwrap();
        let d = b.displacement([1875.0, 2500.0, 123.0]);
        assert!((d[0] - 37.45185).abs() < 1e-4 && (d[1] + 11.57023).abs() < 1e-4 && d[2] == 0.0, "{d:?}");
        let k = b.displacement([2000.0, 2400.0, 0.0]);
        assert!((k[0] - 44.444444).abs() < 1e-5 && (k[1] + 6.666667).abs() < 1e-5, "{k:?}");
        // two spacings outside the grid: zero
        assert_eq!(b.displacement([1000.0 - 1000.0, 2000.0, 0.0]), [0.0; 3]);
    }

    #[test]
    fn encoded_equals_nested() {
        // 3 axes, shape [2, 2, 3] (nz, ny, nx), 3 components
        let vals: Vec<f64> = (0..36).map(|i| (i as f64 * 7.3).sin() * 50.0).collect();
        let mut nested = vec![];
        for c in 0..3 {
            let mut zs = vec![];
            for k in 0..2 {
                let mut ys = vec![];
                for i in 0..2 {
                    ys.push((0..3).map(|j| vals[((c * 2 + k) * 2 + i) * 3 + j]).collect::<Vec<_>>());
                }
                zs.push(ys);
            }
            nested.push(zs);
        }
        let n = vals.len();
        let mut sh = vec![0u8; n * 8];
        for (i, v) in vals.iter().enumerate() {
            for (b, x) in v.to_le_bytes().iter().enumerate() {
                sh[b * n + i] = *x;
            }
        }
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut e, &sh).unwrap();
        let z = e.finish().unwrap();
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for ch in z.chunks(3) {
            let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
            let v = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
            for k in 0..4 {
                if k <= ch.len() {
                    s.push(T[(v >> (18 - 6 * k) & 63) as usize] as char);
                } else {
                    s.push('=');
                }
            }
        }
        let base = json!({"type": "bspline_displacement_v1", "axes": ["x", "y", "z"], "origin_um": [0.0, 10.0, -5.0],
                          "spacing_um": [100.0, 120.0, 300.0], "shape": [2, 2, 3]});
        let mut a = base.clone();
        a["ctrl_um"] = json!(nested);
        let mut b = base;
        b["ctrl_um"] = json!({"encoding": "f64le_shuffle_zlib_base64", "shape": [3, 2, 2, 3], "data": s});
        let (fa, fb) = (Bspline::from_json(&a).unwrap(), Bspline::from_json(&b).unwrap());
        for p in [[50.0, 70.0, 100.0], [-30.0, 200.0, 400.0], [130.0, 11.0, -100.0]] {
            assert_eq!(fa.displacement(p), fb.displacement(p));
        }
        assert_ne!(fa.displacement([50.0, 70.0, 100.0]), [0.0; 3]);
    }
}
