// SPDX-License-Identifier: MIT
//! Finishing fields of a piece: `bspline_displacement_v1` documents (ROZT's deformation format), evaluated as the
//! manifest's `field` entry prescribes.
//!
//! The chain of a piece with a field (`PieceField::q`): `L = out_um_to_layer_um (X, Y, Z, 1)`, `L' = L + D(L)` (all
//! axes of the document: ROZT's pull semantics), `q = layer_um_to_q_mm (L', 1)`; then the flattening as without a
//! field. The imaging repository's `ulf_core::manifest::PieceChain::source_um` is the reference; `tests/field_chain.rs`
//! pins both to the same numbers.

use blockflow_bspline::BSplineDisplacementV1;
use serde_json::Value;

use crate::zarr::{err, Error, Result};

/// Adapt the field's declared axis order to the manifest's XYZ coordinates.
#[derive(Clone, Debug)]
pub struct Bspline {
    field: BSplineDisplacementV1,
    axes: Vec<usize>,
}

impl Bspline {
    pub fn from_json(doc: &Value) -> Result<Self> {
        let field: BSplineDisplacementV1 =
            serde::Deserialize::deserialize(doc).map_err(|e| Error(format!("field: {e}")))?;
        field.validate().map_err(|e| Error(format!("field: {e}")))?;
        let axes = field.field_axes().map_err(Error)?;
        Ok(Self { field, axes })
    }

    /// Displacement in frame axes (x, y, z), in micrometres.
    pub fn displacement(&self, p: [f64; 3]) -> [f64; 3] {
        let mut local = [0.0; 3];
        for (i, &axis) in self.axes.iter().enumerate() {
            local[i] = p[axis];
        }
        let displacement = self.field.displacement3(local);
        let mut xyz = [0.0; 3];
        for (i, &axis) in self.axes.iter().enumerate() {
            xyz[axis] = displacement[i];
        }
        xyz
    }
}

fn nums(v: &Value, what: &str) -> Result<Vec<f64>> {
    v.as_array()
        .ok_or(Error(format!("field: {what} is not an array")))?
        .iter()
        .map(|x| {
            x.as_f64()
                .ok_or(Error(format!("field: {what}: not a number")))
        })
        .collect()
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
    let rows = v
        .as_array()
        .ok_or(Error("expected a 3 x 4 matrix".into()))?;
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
        let file = entry["file"]
            .as_str()
            .ok_or(Error("field: no file".into()))?
            .to_string();
        if entry
            .get("frame")
            .and_then(Value::as_str)
            .unwrap_or("layer_physical_um")
            != "layer_physical_um"
        {
            return err("field: frame is not layer_physical_um");
        }
        let doc = crate::zarr::read_json(&dir.join(&file))?;
        Ok(PieceField {
            ka: mat34(&entry["out_um_to_layer_um"])?,
            kb: mat34(&entry["layer_um_to_q_mm"])?,
            d: Bspline::from_json(&doc)?,
            mirrored: entry
                .get("mirrored")
                .and_then(Value::as_bool)
                .unwrap_or(false),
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
        assert!(
            (d[0] - 37.45185).abs() < 1e-4 && (d[1] + 11.57023).abs() < 1e-4 && d[2] == 0.0,
            "{d:?}"
        );
        let k = b.displacement([2000.0, 2400.0, 0.0]);
        assert!(
            (k[0] - 44.444444).abs() < 1e-5 && (k[1] + 6.666667).abs() < 1e-5,
            "{k:?}"
        );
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
                    ys.push(
                        (0..3)
                            .map(|j| vals[((c * 2 + k) * 2 + i) * 3 + j])
                            .collect::<Vec<_>>(),
                    );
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
        b["ctrl_um"] =
            json!({"encoding": "f64le_shuffle_zlib_base64", "shape": [3, 2, 2, 3], "data": s});
        let (fa, fb) = (
            Bspline::from_json(&a).unwrap(),
            Bspline::from_json(&b).unwrap(),
        );
        for p in [
            [50.0, 70.0, 100.0],
            [-30.0, 200.0, 400.0],
            [130.0, 11.0, -100.0],
        ] {
            assert_eq!(fa.displacement(p), fb.displacement(p));
        }
        assert_ne!(fa.displacement([50.0, 70.0, 100.0]), [0.0; 3]);
    }
}
