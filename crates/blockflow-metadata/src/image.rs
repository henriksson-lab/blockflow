use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub const ATTRIBUTE_KEY: &str = "rozt:imageMetadata";
pub const SCHEMA_VERSION: u32 = 1;

#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(
    tag = "type",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum ImageMetadataProperty {
    Categorical {
        value: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    String {
        value: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    Boolean {
        value: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    Integer {
        value: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    Float {
        value: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        display_name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
}

#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImageMetadataProvenance {
    pub writer: String,
    pub updated_at_ms: u64,
}

#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ImageMetadataDocument {
    pub schema_version: u32,
    #[serde(default)]
    pub properties: BTreeMap<String, ImageMetadataProperty>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<ImageMetadataProvenance>,
}

impl Default for ImageMetadataDocument {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            properties: BTreeMap::new(),
            provenance: None,
        }
    }
}

pub fn validate(document: &ImageMetadataDocument) -> Result<(), String> {
    if document.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported image metadata schema {}",
            document.schema_version
        ));
    }
    let mut folded = HashSet::new();
    for (key, property) in &document.properties {
        let valid = !key.is_empty()
            && key.as_bytes()[0].is_ascii_lowercase()
            && key.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
            });
        if !valid || !folded.insert(key.to_ascii_lowercase()) {
            return Err(format!("invalid or duplicate image metadata key {key:?}"));
        }
        if let ImageMetadataProperty::Float { value, .. } = property {
            if !value.is_finite() {
                return Err(format!("image metadata {key:?} is not finite"));
            }
        }
    }
    Ok(())
}
