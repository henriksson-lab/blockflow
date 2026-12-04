use drifting_distillation::{
    checkpoint::{load_checkpoint, save_checkpoint},
    native,
    pixels::PixelParameterization,
    pyramid::{ImagePyramid, PyramidConfig, SyntheticImages},
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tch::{Device, Kind, Tensor};

fn bank(pixels: bool) -> SyntheticImages {
    let config = PyramidConfig {
        num_images: 2,
        syn_res: 8,
        start_res: 2,
        ..Default::default()
    };
    if pixels {
        SyntheticImages::Pixels(PixelParameterization::new(config, Device::Cpu).unwrap())
    } else {
        SyntheticImages::Pyramid(ImagePyramid::new(config, Device::Cpu).unwrap())
    }
}
fn step(images: &mut SyntheticImages) {
    images.optimizer_mut().zero_grad();
    let decoded = images.get_data().unwrap();
    let weights = Tensor::linspace(0.1, 1., decoded.numel() as i64, (Kind::Float, Device::Cpu))
        .reshape(decoded.size());
    (&decoded * weights).square().mean(Kind::Float).backward();
    images.optimizer_mut().step().unwrap();
}
fn snapshot(images: &mut SyntheticImages) -> Vec<Tensor> {
    let mut tensors = images.parameter_tensors();
    let optimizer = images.optimizer_mut();
    tensors.extend(optimizer.first.iter().map(Tensor::shallow_clone));
    tensors.extend(optimizer.second.iter().map(Tensor::shallow_clone));
    tensors.into_iter().map(|t| t.detach().copy()).collect()
}
fn equal(a: &[Tensor], b: &[Tensor]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.size(), b.size());
        assert!(a.equal(b), "checkpoint tensors differ");
    }
}
fn generation(dir: &Path) -> PathBuf {
    let pointer: Value = serde_json::from_slice(&fs::read(dir.join("CURRENT")).unwrap()).unwrap();
    dir.join(pointer["generation"].as_str().unwrap())
}
fn replace_manifest(dir: &Path, manifest: &Value) {
    let bytes = serde_json::to_vec(manifest).unwrap();
    fs::write(generation(dir).join("metadata.json"), &bytes).unwrap();
    let mut pointer: Value =
        serde_json::from_slice(&fs::read(dir.join("CURRENT")).unwrap()).unwrap();
    pointer["metadata_sha256"] = json!(format!("{:x}", Sha256::digest(&bytes)));
    fs::write(dir.join("CURRENT"), serde_json::to_vec(&pointer).unwrap()).unwrap();
}
#[test]
fn checkpoint_restores_progressive_and_pixel_adam_for_identical_next_update() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    tch::set_num_threads(1);
    for pixels in [false, true] {
        tch::manual_seed(112);
        let mut original = bank(pixels);
        step(&mut original);
        step(&mut original);
        original.extend_pyramid().unwrap();
        step(&mut original);
        step(&mut original);
        let dir = tempfile::tempdir().unwrap();
        let metadata = json!({"dataset_sha256":"a", "weights_sha256":"b", "sampler":"seeded-class", "upstream":"pinned"});
        save_checkpoint(dir.path(), &mut original, 4, &metadata).unwrap();
        let mut restored = bank(pixels);
        assert_eq!(
            load_checkpoint(dir.path(), &mut restored, &metadata).unwrap(),
            4
        );
        equal(&snapshot(&mut original), &snapshot(&mut restored));
        assert_eq!(
            original.optimizer_mut().step_count,
            restored.optimizer_mut().step_count
        );
        step(&mut original);
        step(&mut restored);
        equal(&snapshot(&mut original), &snapshot(&mut restored));
        assert_eq!(
            original.optimizer_mut().step_count,
            restored.optimizer_mut().step_count
        );
    }
}
#[test]
fn corrupt_or_incompatible_checkpoint_never_mutates_images_and_failed_save_preserves_pointer() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let identity =
        json!({"dataset_sha256":"a", "weights_sha256":"b", "sampler":"one", "upstream":"pinned"});
    let mut images = bank(false);
    step(&mut images);
    save_checkpoint(dir.path(), &mut images, 1, &identity).unwrap();
    let before = snapshot(&mut images);
    let before_step = images.optimizer_mut().step_count;
    for field in ["dataset_sha256", "weights_sha256", "sampler", "upstream"] {
        let mut different = identity.clone();
        different[field] = json!("changed");
        assert!(load_checkpoint(dir.path(), &mut images, &different).is_err());
        equal(&before, &snapshot(&mut images));
    }
    let path = generation(dir.path()).join("metadata.json");
    let original_metadata = fs::read(&path).unwrap();
    fs::write(&path, b"{}").unwrap();
    assert!(load_checkpoint(dir.path(), &mut images, &identity).is_err());
    equal(&before, &snapshot(&mut images));
    fs::write(&path, original_metadata).unwrap();
    // Even a self-consistent pointer hash cannot admit incompatible state.
    let manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for field in ["upstream_commit", "tensor_kind", "kind"] {
        let mut invalid = manifest.clone();
        invalid[field] = json!("unsupported");
        replace_manifest(dir.path(), &invalid);
        assert!(load_checkpoint(dir.path(), &mut images, &identity).is_err());
        equal(&before, &snapshot(&mut images));
    }
    let mut invalid = manifest.clone();
    invalid["shapes"][0][2] = json!(7);
    replace_manifest(dir.path(), &invalid);
    assert!(load_checkpoint(dir.path(), &mut images, &identity).is_err());
    equal(&before, &snapshot(&mut images));
    replace_manifest(dir.path(), &manifest);
    let tensor_path = generation(dir.path()).join("tensors.safetensors");
    let original_tensors = fs::read(&tensor_path).unwrap();
    let mut corrupt = original_tensors.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 1;
    fs::write(&tensor_path, corrupt).unwrap();
    assert!(load_checkpoint(dir.path(), &mut images, &identity).is_err());
    equal(&before, &snapshot(&mut images));
    fs::write(&tensor_path, original_tensors).unwrap();
    let pointer = fs::read(dir.path().join("CURRENT")).unwrap();
    for (scale, tracker) in [
        (f64::NAN, 0),
        (f64::INFINITY, 0),
        (1e100, 0),
        (1e-100, 0),
        (65536., 2000),
    ] {
        let state = drifting_distillation::amp::ScaleState {
            scale,
            growth_tracker: tracker,
        };
        assert!(
            drifting_distillation::checkpoint::save_checkpoint_with_scaler(
                dir.path(),
                &mut images,
                99,
                &identity,
                Some(&state)
            )
            .is_err()
        );
        assert_eq!(fs::read(dir.path().join("CURRENT")).unwrap(), pointer);
    }
    let original_moment = images.optimizer_mut().first[0].shallow_clone();
    images.optimizer_mut().first[0] = Tensor::zeros([1], (Kind::Float, Device::Cpu));
    assert!(save_checkpoint(dir.path(), &mut images, 99, &identity).is_err());
    images.optimizer_mut().first[0] = original_moment;
    assert_eq!(fs::read(dir.path().join("CURRENT")).unwrap(), pointer);
    assert_eq!(
        load_checkpoint(dir.path(), &mut images, &identity).unwrap(),
        1
    );
    equal(&before, &snapshot(&mut images));
    assert_eq!(images.optimizer_mut().step_count, before_step);
    let mut incompatible = bank(true);
    let previous = snapshot(&mut incompatible);
    assert!(load_checkpoint(dir.path(), &mut incompatible, &identity).is_err());
    equal(&previous, &snapshot(&mut incompatible));
}
