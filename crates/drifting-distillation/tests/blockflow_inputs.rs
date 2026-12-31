#![cfg(feature = "blockflow")]
use blockflow::{
    drifting_adapter::{export_dataset, ChannelMap, DatasetSpec, Patch, PatchClass, ReadLimits},
    zarr_env::ZarrEnvironment,
    Dtype, Voxels,
};
use drifting_distillation::inputs::{BlockflowImages, PatchFolder, TrainingImages};
use std::{fs, path::Path, process::Command};
fn fixture(root: &Path) -> (std::path::PathBuf, DatasetSpec) {
    let source = root.join("acquisition");
    let image = ndarray::Array3::from_shape_fn((2, 12, 14), |(z, y, x)| {
        (z * 300 + y * 7 + x) as f64 + 0.125
    });
    ZarrEnvironment::create(&source, &Voxels::from(image), [1, 4, 5]).unwrap();
    let metadata = serde_json::json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"ome": {"multiscales": [{
            "axes": [{"name": "z"}, {"name": "y"}, {"name": "x"}],
            "datasets": [{
                "path": "level0",
                "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]
            }]
        }]}}
    });
    fs::write(
        source.join("zarr.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    let patch = |z| Patch {
        source: source.clone(),
        source_revision: "demo-v1".into(),
        time: 0,
        level: 0,
        z,
        start_yx: [1, 2],
        shape_yx: [10, 11],
        channels: std::array::from_fn(|_| ChannelMap {
            index: 0,
            low: 0.,
            high: 500.,
        }),
        mask_channel: None,
    };
    let spec = DatasetSpec {
        schema_version: 1,
        limits: ReadLimits {
            max_working_bytes: 1024 * 1024,
            max_source_chunk_bytes: 65536,
        },
        classes: vec![PatchClass {
            name: "beads".into(),
            patches: vec![patch(0), patch(1)],
        }],
    };
    let path = root.join("patches.json");
    fs::write(&path, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();
    (path, spec)
}
fn train(
    input: &Path,
    out: &Path,
    format: &str,
    steps: &str,
    resume: bool,
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_drifting-distillation"));
    cmd.args(["train", "--input-format", format, "--data-dir"])
        .arg(input)
        .arg("--out-dir")
        .arg(out)
        .args(["--encoder", "torchscript", "--encoder-artifact"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/encoder.pt"))
        .args([
            "--device",
            "cpu",
            "--threads",
            "1",
            "--num-images",
            "2",
            "--augs-per-batch",
            "2",
            "--steps",
            steps,
            "--res",
            "10",
            "--crop-res",
            "8",
            "--syn-res",
            "8",
            "--start-res",
            "2",
            "--extend-every",
            "1",
            "--seed",
            "713",
        ]);
    if resume {
        cmd.arg("--resume");
    }
    cmd.output().unwrap()
}
#[test]
fn live_and_exported_float_inputs_produce_identical_training_and_resume() {
    let root = tempfile::tempdir().unwrap();
    let (path, spec) = fixture(root.path());
    let exported = root.path().join("exported");
    export_dataset(&spec, &exported).unwrap();
    let live = BlockflowImages::open(&path).unwrap();
    let disk = PatchFolder::open(&exported).unwrap();
    for index in 0..2 {
        assert_eq!(
            (live.raw_image(0, index).unwrap() - disk.raw_image(0, index).unwrap())
                .abs()
                .max()
                .double_value(&[]),
            0.
        );
    }
    assert_eq!(live.image_count(0).unwrap(), 2);
    for (format, input) in [
        ("blockflow", path.as_path()),
        ("patches", exported.as_path()),
    ] {
        let out = root.path().join(format);
        let result = train(input, &out, format, "2", false);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let resumed = train(input, &out, format, "3", true);
        assert!(
            resumed.status.success(),
            "{}",
            String::from_utf8_lossy(&resumed.stderr)
        );
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
        assert_eq!(report["classes"][0]["resumed_from_step"], 2);
    }
    let read = |name: &str| {
        tch::Tensor::read_safetensors(root.path().join(name).join("0000/images.safetensors"))
            .unwrap()
            .remove(0)
            .1
    };
    assert_eq!(
        (read("blockflow") - read("patches"))
            .abs()
            .max()
            .double_value(&[]),
        0.
    );
    // One changed selected voxel invalidates the previously frozen snapshot.
    let changed = Voxels::filled(Dtype::F64, [2, 12, 14], 42.).unwrap();
    ZarrEnvironment::create(root.path().join("changed"), &changed, [1, 4, 5]).unwrap();
    let level = spec.classes[0].patches[0].source.join("level0");
    fs::remove_dir_all(&level).unwrap();
    fs::rename(root.path().join("changed/level0"), &level).unwrap();
    assert!(live.raw_image(0, 0).is_err());
    let reject_live = train(
        &path,
        &root.path().join("blockflow"),
        "blockflow",
        "3",
        true,
    );
    assert!(!reject_live.status.success());
    let patch_file = exported.join("0000/000000.npy");
    let mut bytes = fs::read(&patch_file).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    fs::write(&patch_file, bytes).unwrap();
    assert!(disk.raw_image(0, 0).is_err());
    let reject = train(
        &exported,
        &root.path().join("patches"),
        "patches",
        "3",
        true,
    );
    assert!(!reject.status.success());
}
