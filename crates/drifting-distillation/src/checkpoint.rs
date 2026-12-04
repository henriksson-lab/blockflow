//! Atomic, validated image/Adam checkpoints. Random generator state is not saved.
use crate::{
    pyramid::{PyramidConfig, SyntheticImages},
    UPSTREAM_COMMIT,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use tch::{Device, Kind, Tensor};

static SERIAL: AtomicU64 = AtomicU64::new(0);
#[derive(Serialize, Deserialize)]
struct Pointer {
    generation: String,
    metadata_sha256: String,
}
#[derive(Serialize, Deserialize)]
struct Manifest {
    format_version: u32,
    upstream_commit: String,
    kind: String,
    config: PyramidConfig,
    completed_steps: u64,
    adam_steps: u64,
    adam_lr: f64,
    shapes: Vec<Vec<i64>>,
    tensor_kind: String,
    tensors_sha256: String,
    identity: Value,
    rng_state_saved: bool,
    #[serde(default)]
    scaler: Option<crate::amp::ScaleState>,
}
fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn hash_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}
fn configuration(images: &SyntheticImages) -> (&str, &PyramidConfig, Device) {
    match images {
        SyntheticImages::Pyramid(p) => ("pyramid", &p.config, p.device),
        SyntheticImages::Pixels(p) => ("pixels", &p.config, p.device),
    }
}
fn valid_shapes(kind: &str, config: &PyramidConfig, shapes: &[Vec<i64>]) -> bool {
    if shapes.is_empty() {
        return false;
    }
    if kind == "pixels" {
        return shapes == [vec![config.num_images, 3, config.syn_res, config.syn_res]];
    }
    let mut resolutions = vec![1];
    while *resolutions.last().unwrap() < config.syn_res {
        resolutions.push((resolutions.last().unwrap() * 2).min(config.syn_res));
    }
    shapes
        .iter()
        .all(|s| s.len() == 4 && s[0] == config.num_images && s[1] == 3 && s[2] == s[3])
        && shapes
            .iter()
            .rev()
            .map(|s| s[2])
            .eq(resolutions.into_iter().take(shapes.len()))
        && shapes[0][2] >= config.start_res
}

/// Publish a complete generation, then atomically replace CURRENT. A failed
/// write never replaces the pointer to an existing valid checkpoint.
pub fn save_checkpoint(
    dir: &Path,
    images: &mut SyntheticImages,
    completed_steps: u64,
    metadata: &Value,
) -> Result<()> {
    save_checkpoint_with_scaler(dir, images, completed_steps, metadata, None)
}

/// Atomically publish image, optimizer and optional AMP scaler state together.
pub fn save_checkpoint_with_scaler(
    dir: &Path,
    images: &mut SyntheticImages,
    completed_steps: u64,
    metadata: &Value,
    scaler: Option<&crate::amp::ScaleState>,
) -> Result<()> {
    if let Some(state) = scaler {
        state.validate()?;
    }
    let (kind, config, _) = configuration(images);
    let kind = kind.to_owned();
    let config = config.clone();
    config.validate()?;
    let parameters = images.parameter_tensors();
    let shapes: Vec<_> = parameters.iter().map(Tensor::size).collect();
    ensure!(
        valid_shapes(&kind, &config, &shapes),
        "invalid image parameter shapes"
    );
    ensure!(
        parameters.iter().all(|p| p.kind() == Kind::Float),
        "checkpoint parameters must be float32"
    );
    let adam = images.optimizer_mut();
    ensure!(
        adam.parameters.len() == parameters.len()
            && adam.first.len() == parameters.len()
            && adam.second.len() == parameters.len(),
        "inconsistent optimizer parameter count"
    );
    let mut tensors = Vec::new();
    for (i, p) in parameters.iter().enumerate() {
        for (name, tensor) in [
            ("parameter", p),
            ("first", &adam.first[i]),
            ("second", &adam.second[i]),
        ] {
            ensure!(
                tensor.size() == p.size() && tensor.kind() == Kind::Float,
                "invalid optimizer tensor"
            );
            tensors.push((
                format!("{name}.{i}"),
                tensor.detach().to_device(Device::Cpu).contiguous(),
            ));
        }
    }
    ensure!(
        adam.lr.is_finite() && adam.lr > 0. && adam.lr == config.lr,
        "invalid optimizer learning rate"
    );
    fs::create_dir_all(dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let generation = format!(
        "generation-{stamp}-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    );
    let temporary = dir.join(format!(".{generation}.tmp"));
    fs::create_dir(&temporary)?;
    let pointer_temp = dir.join(format!(".{generation}.current.tmp"));
    let result = (|| -> Result<()> {
        let tensors_path = temporary.join("tensors.safetensors");
        Tensor::write_safetensors(&tensors, &tensors_path)?;
        fs::File::open(&tensors_path)?.sync_all()?;
        let manifest = Manifest {
            format_version: 1,
            upstream_commit: UPSTREAM_COMMIT.to_owned(),
            kind,
            config,
            completed_steps,
            adam_steps: adam.step_count,
            adam_lr: adam.lr,
            shapes,
            tensor_kind: "float32".to_owned(),
            tensors_sha256: hash_file(&tensors_path)?,
            identity: metadata.clone(),
            rng_state_saved: false,
            scaler: scaler.cloned(),
        };
        let bytes = serde_json::to_vec_pretty(&manifest)?;
        let manifest_path = temporary.join("metadata.json");
        fs::write(&manifest_path, &bytes)?;
        fs::File::open(&manifest_path)?.sync_all()?;
        fs::File::open(&temporary)?.sync_all()?;
        fs::rename(&temporary, dir.join(&generation))?;
        let pointer = Pointer {
            generation,
            metadata_sha256: hash(&bytes),
        };
        fs::write(&pointer_temp, serde_json::to_vec(&pointer)?)?;
        fs::File::open(&pointer_temp)?.sync_all()?;
        fs::rename(&pointer_temp, dir.join("CURRENT"))?;
        fs::File::open(dir)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&temporary);
        let _ = fs::remove_file(&pointer_temp);
    }
    result
}

/// Validate every file, identity field, shape and dtype before changing images.
/// Callers must include sampler/upstream/weights/dataset identities in metadata.
/// Resume restores image/Adam state; sampling RNG continuity is not guaranteed.
pub fn load_checkpoint(
    dir: &Path,
    images: &mut SyntheticImages,
    expected_metadata: &Value,
) -> Result<u64> {
    Ok(load_checkpoint_with_scaler(dir, images, expected_metadata)?.0)
}

/// Return optional AMP state from the same validated checkpoint generation.
pub fn load_checkpoint_with_scaler(
    dir: &Path,
    images: &mut SyntheticImages,
    expected_metadata: &Value,
) -> Result<(u64, Option<crate::amp::ScaleState>)> {
    let pointer: Pointer =
        serde_json::from_slice(&fs::read(dir.join("CURRENT")).context("read checkpoint CURRENT")?)?;
    ensure!(
        pointer.generation.starts_with("generation-")
            && pointer
                .generation
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-'),
        "invalid checkpoint generation"
    );
    let generation = dir.join(pointer.generation);
    let bytes = fs::read(generation.join("metadata.json"))?;
    ensure!(
        hash(&bytes) == pointer.metadata_sha256,
        "checkpoint metadata hash differs"
    );
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    ensure!(
        manifest.format_version == 1 && manifest.upstream_commit == UPSTREAM_COMMIT,
        "checkpoint format/upstream differs"
    );
    ensure!(
        manifest.identity == *expected_metadata,
        "checkpoint metadata identity differs (dataset, weights, sampler or configuration)"
    );
    let (kind, config, device) = configuration(images);
    ensure!(
        manifest.kind == kind
            && serde_json::to_value(&manifest.config)? == serde_json::to_value(config)?,
        "checkpoint parameterization/configuration differs"
    );
    ensure!(
        !manifest.rng_state_saved && manifest.tensor_kind == "float32",
        "unsupported checkpoint RNG state or dtype"
    );
    ensure!(
        valid_shapes(kind, config, &manifest.shapes),
        "invalid checkpoint parameter shapes"
    );
    ensure!(
        manifest.adam_lr.is_finite() && manifest.adam_lr > 0. && manifest.adam_lr == config.lr,
        "checkpoint optimizer learning rate differs"
    );
    let tensor_path = generation.join("tensors.safetensors");
    ensure!(
        hash_file(&tensor_path)? == manifest.tensors_sha256,
        "checkpoint tensor hash differs"
    );
    let mut tensors: BTreeMap<_, _> = Tensor::read_safetensors(&tensor_path)?
        .into_iter()
        .collect();
    ensure!(
        tensors.len() == 3 * manifest.shapes.len(),
        "checkpoint tensor count differs"
    );
    let mut parameters = Vec::new();
    let mut first = Vec::new();
    let mut second = Vec::new();
    for (i, shape) in manifest.shapes.iter().enumerate() {
        for (name, destination) in [
            ("parameter", &mut parameters),
            ("first", &mut first),
            ("second", &mut second),
        ] {
            let tensor = tensors
                .remove(&format!("{name}.{i}"))
                .context("missing checkpoint tensor")?;
            ensure!(
                tensor.size() == *shape && tensor.kind() == Kind::Float,
                "checkpoint tensor shape/dtype differs"
            );
            destination.push(tensor.to_device(device));
        }
    }
    if let Some(scale) = &manifest.scaler {
        scale.validate()?;
    }
    images.restore_parameters(parameters)?;
    let adam = images.optimizer_mut();
    adam.first = first;
    adam.second = second;
    adam.step_count = manifest.adam_steps;
    adam.lr = manifest.adam_lr;
    Ok((manifest.completed_steps, manifest.scaler))
}
