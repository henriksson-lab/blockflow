//! The rendering subset of assembly_render_manifest_v1. Writers may add provenance
//! and checks. Readers retain the original document alongside this validated view.
use serde::{Deserialize, Serialize};
pub const SCHEMA: &str = "assembly_render_manifest_v1";
pub type Affine = [[f64; 4]; 3];

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub canvas: Canvas,
    pub channels: Vec<Channel>,
    pub pieces: Vec<Piece>,
}
#[derive(Debug, Deserialize)]
pub struct Canvas {
    pub origin_um_xyz: [f64; 3],
    pub extent_um_xyz: [f64; 3],
}
#[derive(Debug, Deserialize)]
pub struct Channel {
    pub label: String,
}
#[derive(Debug, Deserialize)]
pub struct Piece {
    pub id: String,
    pub label: u16,
    #[serde(default)]
    pub disk: i64,
    pub source: Source,
    pub flatten: Flatten,
    pub out_um_to_q_mm: Affine,
    pub clip_um: Clip,
    pub gate: Gate,
    pub source_box_mm_xyz: Bounds,
    pub field: Option<Field>,
}
#[derive(Debug, Deserialize)]
pub struct Source {
    pub path: String,
    pub levels: Vec<Level>,
    pub anchor_um_xyz: [f64; 3],
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Level {
    pub path: String,
    pub shape_tczyx: [usize; 5],
    pub scale_zyx_um: [f64; 3],
    pub translation_zyx_um: [f64; 3],
}
#[derive(Debug, Deserialize)]
pub struct Flatten {
    pub off: Offset,
}
#[derive(Debug, Deserialize)]
pub struct Offset {
    pub file: String,
    pub origin_mm_xyz: [f64; 3],
    pub spacing_mm_xyz: [f64; 3],
    pub shape_zyx: Option<[usize; 3]>,
}
#[derive(Debug, Deserialize)]
pub struct Clip {
    pub x: [f64; 2],
    pub y: [f64; 2],
    pub z: [f64; 2],
}
#[derive(Debug, Deserialize)]
pub struct Gate {
    pub z_base_um: f64,
    pub thickness_um: f64,
}
#[derive(Debug, Deserialize)]
pub struct Bounds {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}
#[derive(Debug, Deserialize)]
pub struct Field {
    pub file: String,
    pub frame: Option<String>,
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub out_um_to_layer_um: Affine,
    pub layer_um_to_q_mm: Affine,
    #[serde(default)]
    pub mirrored: bool,
}
impl Field {
    pub fn validate(&self) -> Result<(), String> {
        if self.file.is_empty()
            || self
                .frame
                .as_deref()
                .is_some_and(|s| s != "layer_physical_um")
            || self
                .kind
                .as_deref()
                .is_some_and(|s| s != "bspline_displacement_v1")
        {
            return Err("unsupported assembly field file, frame or type".into());
        }
        Ok(())
    }
}
impl Manifest {
    /// Parse the entire document before any image or field file is opened.
    pub fn parse(json: &serde_json::Value) -> Result<Self, String> {
        let doc = Self::deserialize(json).map_err(|e| format!("assembly manifest: {e}"))?;
        if doc.schema != SCHEMA {
            return Err(format!("unsupported assembly schema {}", doc.schema));
        }
        if doc.canvas.extent_um_xyz.iter().any(|&v| v <= 0.)
            || doc.channels.is_empty()
            || doc.pieces.is_empty()
        {
            return Err("expected positive canvas extent, channels and pieces".into());
        }
        for p in &doc.pieces {
            if p.id.is_empty()
                || p.source.path.is_empty()
                || p.source.levels.is_empty()
                || p.flatten.off.file.is_empty()
                || p.flatten.off.spacing_mm_xyz.iter().any(|&v| v <= 0.)
                || p.gate.thickness_um <= 0.
            {
                return Err(format!(
                    "piece {:?}: missing source or invalid geometry",
                    p.id
                ));
            }
            for level in &p.source.levels {
                if level.shape_tczyx.contains(&0) || level.scale_zyx_um.iter().any(|&v| v <= 0.) {
                    return Err(format!(
                        "piece {}: invalid dimensions or scale in level {}",
                        p.id, level.path
                    ));
                }
            }
            if let Some(f) = &p.field {
                f.validate().map_err(|e| format!("piece {}: {e}", p.id))?;
            }
        }
        Ok(doc)
    }
}
