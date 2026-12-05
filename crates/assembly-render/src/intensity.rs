// SPDX-License-Identifier: MIT
//! Per-piece, per-channel intensity correction (`assembly_intensity_v1`),
//! applied to every source sample of a piece before fusion.
//!
//! Model (affine about a fixed offset, per piece p and channel c):
//!
//! ```text
//! out = offset[p][c] + gain[p][c] * (raw - offset[p][c])      clamped to [0, 65535]
//! ```
//!
//! A raw 0 (that channel not acquired there) stays 0.
//!
//! `offset` is normally the channel's background (camera / unlabelled
//! medium) level, so the background stays where it is and only the signal
//! above it is scaled. The file is written by the imaging repository's
//! `disk_fit/intensity_fit.py`; any manifest works as long as the piece ids
//! and channel labels match. Pieces absent from the file are left unchanged
//! (identity); piece ids the manifest does not have are an error, as is a
//! channel label the manifest does not have.
//!
//! ```json
//! {"schema": "assembly_intensity_v1", "model": "affine_about_offset",
//!  "channels": ["C0", "C1", "C2"],
//!  "pieces": {"4a": {"C0": {"gain": 1.18, "offset": 100.0}, "C1": {...}, "C2": {...}}, ...},
//!  "provenance": {...}}
//! ```
//!
//! The piece-index channel (`source_piece`) and labels are never touched.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::manifest::{sha256_file, Manifest};
use crate::zarr::{err, read_json, Error, Result};

pub const SCHEMA: &str = "assembly_intensity_v1";

/// One channel's correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub gain: f32,
    pub offset: f32,
}

impl Affine {
    pub const IDENTITY: Affine = Affine {
        gain: 1.0,
        offset: 0.0,
    };
    /// A zero sample (channel not acquired there) stays zero.
    #[inline]
    pub fn apply(self, v: f32) -> f32 {
        if v < 0.5 {
            return v;
        }
        (self.offset + self.gain * (v - self.offset)).clamp(0.0, 65535.0)
    }
    pub fn is_identity(self) -> bool {
        self.gain == 1.0
    }
}

/// Corrections in manifest piece order x manifest channel order.
#[derive(Clone, Debug)]
pub struct Intensity {
    pub path: Option<PathBuf>,
    pub sha256: String,
    pub per_piece: Vec<Vec<Affine>>,
    /// manifest pieces with no entry in the file (identity)
    pub identity_pieces: Vec<String>,
    pub model: String,
    pub provenance: Value,
}

impl Intensity {
    pub fn load(path: &Path, man: &Manifest) -> Result<Self> {
        let v = read_json(path)?;
        let ids: Vec<String> = man.pieces.iter().map(|p| p.id.clone()).collect();
        let mut it = Self::from_json(&v, &ids, &man.channels)?;
        it.path = Some(path.to_path_buf());
        it.sha256 = sha256_file(path)?;
        Ok(it)
    }

    /// Parse against a manifest's piece ids and channel labels.
    pub fn from_json(v: &Value, piece_ids: &[String], channels: &[String]) -> Result<Self> {
        if v["schema"] != SCHEMA {
            return err(format!("intensity file schema is not {SCHEMA}"));
        }
        let model = v["model"]
            .as_str()
            .unwrap_or("affine_about_offset")
            .to_string();
        if model != "affine_about_offset" {
            return err(format!(
                "intensity model {model} not supported (affine_about_offset only)"
            ));
        }
        let pieces = v["pieces"]
            .as_object()
            .ok_or(Error("intensity: 'pieces' must be an object".into()))?;
        for k in pieces.keys() {
            if !piece_ids.contains(k) {
                return err(format!("intensity: piece {k} is not in the manifest"));
            }
        }
        let mut per_piece = vec![];
        let mut identity_pieces = vec![];
        for id in piece_ids {
            let mut row = vec![Affine::IDENTITY; channels.len()];
            match pieces.get(id) {
                None => identity_pieces.push(id.clone()),
                Some(e) => {
                    let e = e
                        .as_object()
                        .ok_or(Error(format!("intensity: piece {id} must be an object")))?;
                    for (ch, a) in e {
                        let Some(ci) = channels.iter().position(|c| c == ch) else {
                            return err(format!("intensity: piece {id}: channel {ch} is not a manifest channel {channels:?}"));
                        };
                        let gain = a["gain"]
                            .as_f64()
                            .ok_or(Error(format!("intensity: {id}/{ch}: no gain")))?;
                        let offset = a["offset"].as_f64().unwrap_or(0.0);
                        if !(gain.is_finite() && gain > 0.0 && offset.is_finite()) {
                            return err(format!(
                                "intensity: {id}/{ch}: gain must be finite and > 0, offset finite"
                            ));
                        }
                        row[ci] = Affine {
                            gain: gain as f32,
                            offset: offset as f32,
                        };
                    }
                }
            }
            per_piece.push(row);
        }
        // the attrs keep the provenance without bulky per-link diagnostics (they stay in the file, see sha256)
        let mut provenance = v["provenance"].clone();
        if let Some(o) = provenance.as_object_mut() {
            o.remove("links");
        }
        Ok(Intensity {
            path: None,
            sha256: String::new(),
            per_piece,
            identity_pieces,
            model,
            provenance,
        })
    }

    /// Correct one sample's image channels of piece `pi` in place.
    #[inline]
    pub fn apply(&self, pi: usize, vals: &mut [f32]) {
        for (v, a) in vals.iter_mut().zip(&self.per_piece[pi]) {
            *v = a.apply(*v);
        }
    }

    pub fn is_identity(&self, pi: usize) -> bool {
        self.per_piece[pi].iter().all(|a| a.is_identity())
    }

    /// What goes into the output attrs.
    pub fn attrs(&self, piece_ids: &[String], channels: &[String]) -> Value {
        let table: serde_json::Map<String, Value> = piece_ids
            .iter()
            .zip(&self.per_piece)
            .map(|(id, row)| {
                let m: serde_json::Map<String, Value> = channels
                    .iter()
                    .zip(row)
                    .map(|(c, a)| (c.clone(), json!({"gain": a.gain, "offset": a.offset})))
                    .collect();
                (id.clone(), Value::Object(m))
            })
            .collect();
        json!({"schema": SCHEMA, "model": self.model, "formula": "out = offset + gain * (raw - offset), clamped to [0, 65535]; raw 0 (not acquired) stays 0; per piece and channel, before fusion; source_piece/labels untouched",
               "file": self.path, "sha256": self.sha256, "identity_pieces": self.identity_pieces, "applied": table, "provenance": self.provenance})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn affine_about_offset() {
        let a = Affine {
            gain: 2.0,
            offset: 100.0,
        };
        assert_eq!(a.apply(100.0), 100.0);
        assert_eq!(a.apply(150.0), 200.0);
        assert_eq!(a.apply(40.0), 0.0); // 100 + 2 * -60 = -20 -> clamped
        assert_eq!(a.apply(40000.0), 65535.0);
        assert_eq!(Affine::IDENTITY.apply(1234.5), 1234.5);
        // unacquired (0) stays 0 even where the gain would lift it
        assert_eq!(
            Affine {
                gain: 0.5,
                offset: 100.0
            }
            .apply(0.0),
            0.0
        );
        assert_eq!(
            Affine {
                gain: 0.5,
                offset: 100.0
            }
            .apply(20.0),
            60.0
        );
    }

    #[test]
    fn parse_and_apply() {
        let v = json!({"schema": SCHEMA, "model": "affine_about_offset", "channels": ["C0", "C1"],
            "pieces": {"b": {"C1": {"gain": 0.5, "offset": 100.0}}}});
        let it = Intensity::from_json(&v, &ids(&["a", "b"]), &ids(&["C0", "C1"])).unwrap();
        assert_eq!(it.identity_pieces, ids(&["a"]));
        assert!(it.is_identity(0) && !it.is_identity(1));
        let mut s = [300.0f32, 300.0];
        it.apply(1, &mut s);
        assert_eq!(s, [300.0, 200.0]);
        let mut s = [300.0f32, 300.0];
        it.apply(0, &mut s);
        assert_eq!(s, [300.0, 300.0]);
    }

    #[test]
    fn rejects_mismatch() {
        let ch = ids(&["C0"]);
        let bad_piece = json!({"schema": SCHEMA, "pieces": {"zz": {"C0": {"gain": 1.0}}}});
        assert!(Intensity::from_json(&bad_piece, &ids(&["a"]), &ch).is_err());
        let bad_ch = json!({"schema": SCHEMA, "pieces": {"a": {"C9": {"gain": 1.0}}}});
        assert!(Intensity::from_json(&bad_ch, &ids(&["a"]), &ch).is_err());
        let bad_gain = json!({"schema": SCHEMA, "pieces": {"a": {"C0": {"gain": 0.0}}}});
        assert!(Intensity::from_json(&bad_gain, &ids(&["a"]), &ch).is_err());
        let bad_schema = json!({"schema": "x", "pieces": {}});
        assert!(Intensity::from_json(&bad_schema, &ids(&["a"]), &ch).is_err());
    }
}
