use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const FORMAT_NAME: &str = "spatial-mesh-object";
pub const FORMAT_VERSION: u32 = 1;
pub const DEFAULT_MAX_ASSET_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_MAX_VERTICES: usize = 2_000_000;
pub const DEFAULT_MAX_TRIANGLES: usize = 2_000_000;
pub const DEFAULT_MAX_OBJECT_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MeshPlacement {
    #[serde(default = "identity_quaternion")]
    pub rotation_xyzw: [f64; 4],
    #[serde(default)]
    pub translation_xyz: [f64; 3],
}

impl<'de> Deserialize<'de> for MeshPlacement {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct Wire {
            #[serde(default = "identity_quaternion")]
            rotation_xyzw: [f64; 4],
            #[serde(default)]
            translation_xyz: [f64; 3],
        }
        let wire = Wire::deserialize(deserializer)?;
        Self::new(wire.rotation_xyzw, wire.translation_xyz).map_err(serde::de::Error::custom)
    }
}

const fn identity_quaternion() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

impl Default for MeshPlacement {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl MeshPlacement {
    pub const IDENTITY: Self = Self {
        rotation_xyzw: identity_quaternion(),
        translation_xyz: [0.0; 3],
    };

    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    pub fn new(rotation_xyzw: [f64; 4], translation_xyz: [f64; 3]) -> Result<Self, String> {
        if rotation_xyzw
            .iter()
            .chain(translation_xyz.iter())
            .any(|value| !value.is_finite())
        {
            return Err("mesh placement requires finite coordinates".into());
        }
        let norm = rotation_xyzw.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= f64::EPSILON {
            return Err("mesh placement quaternion must be nonzero".into());
        }
        let mut rotation_xyzw = rotation_xyzw.map(|v| v / norm);
        let sign = if rotation_xyzw[3] != 0.0 {
            rotation_xyzw[3]
        } else {
            *rotation_xyzw.iter().find(|&&v| v != 0.0).unwrap()
        };
        if sign < 0.0 {
            rotation_xyzw = rotation_xyzw.map(|v| -v);
        }
        rotation_xyzw = rotation_xyzw.map(|v| if v == 0.0 { 0.0 } else { v });
        Ok(Self {
            rotation_xyzw,
            translation_xyz,
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        Self::new(self.rotation_xyzw, self.translation_xyz).map(|_| ())
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MeshAssetRef {
    pub path: String,
    pub content_sha256: String,
    pub physical_units_per_asset_unit: f64,
    #[serde(default, skip_serializing_if = "MeshPlacement::is_identity")]
    pub placement: MeshPlacement,
}

impl MeshAssetRef {
    pub fn validate(&self) -> Result<(), String> {
        if !normal_relative_glb_path(&self.path) {
            return Err("mesh asset path must be a normal dataset-relative .glb path".into());
        }
        if self.content_sha256.len() != 64
            || !self
                .content_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err("mesh asset revision must be a lowercase SHA-256 hex digest".into());
        }
        if !self.physical_units_per_asset_unit.is_finite()
            || self.physical_units_per_asset_unit <= 0.0
        {
            return Err("mesh asset physical scale must be finite and positive".into());
        }
        self.placement.validate()
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MeshObject {
    pub format: String,
    pub version: u32,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub coordinate_space: String,
    pub asset: MeshAssetRef,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub properties: BTreeMap<String, serde_json::Value>,
}

impl MeshObject {
    pub fn new(
        id: impl Into<String>,
        coordinate_space: impl Into<String>,
        asset: MeshAssetRef,
    ) -> Self {
        Self {
            format: FORMAT_NAME.into(),
            version: FORMAT_VERSION,
            id: id.into(),
            name: None,
            coordinate_space: coordinate_space.into(),
            asset,
            properties: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT_NAME || self.version != FORMAT_VERSION {
            return Err("unsupported spatial mesh object format".into());
        }
        if self.id.is_empty()
            || self.id.len() > 128
            || !self
                .id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
        {
            return Err("mesh object id must be a safe nonempty path component".into());
        }
        if self.coordinate_space.trim().is_empty() || self.coordinate_space.len() > 256 {
            return Err("mesh object coordinate space must not be empty".into());
        }
        if self.name.as_ref().is_some_and(|name| name.len() > 1024) {
            return Err("mesh object name is too long".into());
        }
        self.asset.validate()
    }
}

pub fn normal_relative_glb_path(path: &str) -> bool {
    !path.is_empty()
        && path.ends_with(".glb")
        && !path.starts_with('/')
        && !path.contains('\\')
        && path.split('/').all(safe_component)
}

fn safe_component(component: &str) -> bool {
    !component.is_empty() && component != "." && component != ".." && !component.contains('/')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_contract_rejects_unsafe_paths_and_canonicalizes_rotation() {
        let placement = MeshPlacement::new([0.0, 0.0, -2.0, -2.0], [1.0, 2.0, 3.0]).unwrap();
        assert!(placement.rotation_xyzw[3] > 0.0);
        let mut object = MeshObject::new(
            "cell-7",
            "image-physical",
            MeshAssetRef {
                path: "annotations/meshes/assets/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.glb".into(),
                content_sha256: "a".repeat(64),
                physical_units_per_asset_unit: 1.0,
                placement,
            },
        );
        assert!(object.validate().is_ok());
        object.asset.path = "../escape.glb".into();
        assert!(object.validate().is_err());
    }
}
