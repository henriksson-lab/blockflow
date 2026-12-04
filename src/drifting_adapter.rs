//! Explicit 2D OME-Zarr patch selection for image dataset distillation.
//!
//! Uses Blockflow's existing selected-volume/serial region reader. It neither
//! makes global distillation a block op nor changes the positive-bank objective.
use crate::{ome_zarr::OmeVolumePyramid, region::Region, Error, Result};
use blockflow_image_dataset::{sha256_file, write_npy, Class, Image, Manifest, FILE_NAME};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ChannelMap {
    pub index: usize,
    pub low: f64,
    pub high: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    pub source: PathBuf,
    /// Caller-supplied immutable acquisition/snapshot identity.
    pub source_revision: String,
    pub time: usize,
    pub level: usize,
    pub z: usize,
    pub start_yx: [usize; 2],
    pub shape_yx: [usize; 2],
    /// RGB order; repeating a channel explicitly replicates grayscale.
    pub channels: [ChannelMap; 3],
    /// Optional same-acquisition support channel: every patch value must be >0.
    pub mask_channel: Option<usize>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatchClass {
    pub name: String,
    pub patches: Vec<Patch>,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadLimits {
    /// Output RGB, one source ROI, its f64 conversion, and one decoded chunk.
    /// Excludes codec-internal scratch, allocator overhead and unrelated memory.
    pub max_working_bytes: usize,
    pub max_source_chunk_bytes: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSpec {
    pub schema_version: u32,
    pub limits: ReadLimits,
    pub classes: Vec<PatchClass>,
}
impl DatasetSpec {
    pub fn open(path: &Path) -> Result<Self> {
        let mut spec: Self = serde_json::from_slice(&fs::read(path).map_err(Error::backend)?)
            .map_err(Error::backend)?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        for class in &mut spec.classes {
            for patch in &mut class.patches {
                if patch.source.is_relative() {
                    patch.source = base.join(&patch.source);
                }
            }
        }
        spec.validate()?;
        Ok(spec)
    }
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1
            || self.classes.is_empty()
            || self.limits.max_working_bytes == 0
            || self.limits.max_source_chunk_bytes == 0
        {
            return Err(Error::invalid(
                "invalid/empty Blockflow patch dataset or read limits",
            ));
        }
        let mut names = std::collections::HashSet::new();
        for class in &self.classes {
            if class.name.trim().is_empty()
                || !names.insert(&class.name)
                || class.patches.is_empty()
            {
                return Err(Error::invalid(
                    "patch classes must have unique nonempty names and explicit patch selections",
                ));
            }
            for patch in &class.patches {
                validate_patch(patch)?;
            }
        }
        Ok(())
    }
}
fn validate_patch(patch: &Patch) -> Result<()> {
    if patch.source_revision.trim().is_empty()
        || patch.shape_yx.contains(&0)
        || patch.channels.iter().any(|c| {
            !c.low.is_finite()
                || !c.high.is_finite()
                || c.high <= c.low
                || !(c.high - c.low).is_finite()
        })
    {
        return Err(Error::invalid("patch needs source revision, positive dimensions and finite increasing normalization ranges"));
    }
    Ok(())
}
#[derive(Debug)]
pub struct RgbPatch {
    pub shape_chw: [usize; 3],
    pub values: Vec<f32>,
    pub sha256: String,
    pub provenance: serde_json::Value,
}
/// One explicitly located native-resolution z-plane patch. No resize,
/// projection, percentile fitting, channel inference, or padding occurs here.
pub fn read_patch(patch: &Patch, limits: ReadLimits) -> Result<RgbPatch> {
    validate_patch(patch)?;
    let n = patch.shape_yx[0]
        .checked_mul(patch.shape_yx[1])
        .ok_or_else(|| Error::invalid("patch size overflow"))?;
    let count = n
        .checked_mul(3)
        .ok_or_else(|| Error::invalid("RGB patch size overflow"))?;
    let output_bytes = count
        .checked_mul(4)
        .ok_or_else(|| Error::invalid("patch byte count overflow"))?;
    if output_bytes > limits.max_working_bytes {
        return Err(Error::invalid(
            "RGB patch exceeds max_working_bytes before reading pixels",
        ));
    }
    let region = Region::new(
        &[patch.z, patch.start_yx[0], patch.start_yx[1]],
        &[1, patch.shape_yx[0], patch.shape_yx[1]],
    );
    let mut values = Vec::with_capacity(count);
    let mut clipped = Vec::new();
    let mut source_metadata = Vec::new();
    // Metadata and memory checks happen before each serial read. A physical
    // chunk may include many C/T samples even though only one is selected.
    let read = |channel: usize| -> Result<(crate::Voxels, serde_json::Value)> {
        let pyramid = OmeVolumePyramid::open(&patch.source, channel, patch.time)?;
        let level = pyramid
            .levels()
            .get(patch.level)
            .ok_or_else(|| Error::invalid("patch selects a missing pyramid level"))?;
        let reader = pyramid.attached_level(patch.level)?.region_reader()?;
        for d in 0..3 {
            if region.start[d]
                .checked_add(region.shape[d])
                .is_none_or(|end| end > reader.shape()[d])
            {
                return Err(Error::invalid(
                    "patch extends beyond selected level; no padding is implicit",
                ));
            }
        }
        let chunk = reader.decoded_chunk_bytes();
        let peak = (output_bytes as u64)
            .checked_add((n as u64).saturating_mul((reader.dtype().size_of() + 8) as u64))
            .and_then(|b| b.checked_add(chunk))
            .ok_or_else(|| Error::invalid("patch workspace overflow"))?;
        if chunk > limits.max_source_chunk_bytes as u64 || peak > limits.max_working_bytes as u64 {
            return Err(Error::invalid(format!("patch/decoded chunk exceeds read limits: planned {peak} bytes, physical chunk {chunk} bytes")));
        }
        let metadata = json!({"channel":channel,"shape_zyx":reader.shape(),"dtype":format!("{:?}",reader.dtype()),"level_path":level.path,"coordinate_transformations":level.coordinate_transformations,"image_metadata_sha256":sha256_file(&pyramid.image_root().join("zarr.json")).map_err(Error::backend)?,"array_metadata_sha256":sha256_file(&pyramid.image_root().join(&level.path).join("zarr.json")).map_err(Error::backend)?,"planned_working_bytes":peak,"decoded_chunk_bytes":chunk});
        Ok((reader.read(&region)?, metadata))
    };
    if let Some(channel) = patch.mask_channel {
        let (mask, metadata) = read(channel)?;
        if mask.widened().iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(Error::invalid(
                "patch contains unknown/masked samples; select a fully supported patch",
            ));
        }
        source_metadata.push(json!({"mask":metadata}));
    }
    for (i, channel) in patch.channels.iter().enumerate() {
        if let Some(previous) = patch.channels[..i].iter().position(|c| c == channel) {
            values.extend_from_within(previous * n..(previous + 1) * n);
            clipped.push(clipped[previous]);
            continue;
        }
        let (data, metadata) = read(channel.index)?;
        let mut low = 0usize;
        let mut high = 0usize;
        for value in data.widened().iter() {
            if !value.is_finite() {
                return Err(Error::invalid(
                    "patch contains nonfinite intensity; invalid data is not converted to black",
                ));
            }
            let normalized = (*value - channel.low) / (channel.high - channel.low);
            low += usize::from(normalized < 0.);
            high += usize::from(normalized > 1.);
            values.push(normalized.clamp(0., 1.) as f32);
        }
        clipped.push([low, high]);
        source_metadata.push(metadata);
    }
    let mut digest = Sha256::new();
    for value in &values {
        digest.update(value.to_le_bytes());
    }
    Ok(RgbPatch {
        shape_chw: [3, patch.shape_yx[0], patch.shape_yx[1]],
        values,
        sha256: format!("{:x}", digest.finalize()),
        provenance: json!({"selection":patch,"selected_sources":source_metadata,"clipped_low_high_rgb":clipped,"coverage_policy":"reject_nonfinite_and_optional_mask; stored_fill_is_a_numeric_value"}),
    })
}
/// Export lossless float patches for a remote/offline trainer. Output class order
/// is the declared order, independent of directory names. Only complete output
/// is published; errors remove staging and leave the destination absent.
pub fn export_dataset(spec: &DatasetSpec, out: &Path) -> Result<Manifest> {
    spec.validate()?;
    if out.exists() {
        return Err(Error::invalid(
            "dataset output already exists; choose a new directory",
        ));
    }
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(Error::backend)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(Error::backend)?
        .as_nanos();
    let staging = parent.join(format!(".blockflow-patches-{}-{stamp}", std::process::id()));
    fs::create_dir(&staging).map_err(Error::backend)?;
    let result = (|| {
        let mut classes = Vec::new();
        for (c, class) in spec.classes.iter().enumerate() {
            fs::create_dir(staging.join(format!("{c:04}"))).map_err(Error::backend)?;
            let mut images = Vec::new();
            for (i, patch) in class.patches.iter().enumerate() {
                let rgb = read_patch(patch, spec.limits)?;
                let path = format!("{c:04}/{i:06}.npy");
                let target = staging.join(&path);
                write_npy(&target, rgb.shape_chw, &rgb.values).map_err(Error::backend)?;
                images.push(Image {
                    path,
                    shape_chw: rgb.shape_chw,
                    sha256: sha256_file(&target).map_err(Error::backend)?,
                    provenance: rgb.provenance,
                });
            }
            classes.push(Class {
                name: class.name.clone(),
                images,
            });
        }
        let manifest = Manifest {
            schema_version: 1,
            layout: "rgb_chw_f32_le_npy".into(),
            value_range: [0., 1.],
            classes,
            provenance: json!({"producer":"blockflow::drifting_adapter","selection":spec,"scope":"explicit native-resolution 2D patches; no global image load"}),
        };
        manifest.validate().map_err(Error::backend)?;
        fs::write(
            staging.join(FILE_NAME),
            serde_json::to_vec_pretty(&manifest).map_err(Error::backend)?,
        )
        .map_err(Error::backend)?;
        if out.exists() {
            return Err(Error::invalid("dataset destination appeared during export"));
        }
        fs::rename(&staging, out).map_err(Error::backend)?;
        Ok(manifest)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}
