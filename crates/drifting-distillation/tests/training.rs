//! Small offline workflow test; the fixture encoder is not a quality benchmark.
use std::{fs, path::Path, process::Command};
fn train(data: &Path, out: &Path, steps: &str, resume: bool) -> std::process::Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_drifting-distillation"));
    command
        .args(["train", "--data-dir"])
        .arg(data)
        .arg("--out-dir")
        .arg(out)
        .args(["--encoder", "torchscript", "--encoder-artifact"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/encoder.pt"))
        .args([
            "--device",
            "cpu",
            "--threads",
            "1",
            "--classes",
            "0",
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
            "--checkpoint-every",
            "1",
        ]);
    if resume {
        command.arg("--resume");
    }
    command.output().unwrap()
}
#[test]
fn class_folder_training_publishes_resumes_and_checks_identity() {
    let temp = tempfile::tempdir().unwrap();
    let data = temp.path().join("data");
    let out = temp.path().join("out");
    fs::create_dir_all(data.join("beads")).unwrap();
    for i in 0..3 {
        image::RgbImage::from_fn(13, 11, |x, y| {
            image::Rgb([(x * 13 + i * 17) as u8, (y * 11) as u8, (x + y) as u8])
        })
        .save(data.join("beads").join(format!("{i}.png")))
        .unwrap();
    }
    let first = train(&data, &out, "2", false);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    for file in [
        "0000.png",
        "0001.png",
        "images.safetensors",
        "done.json",
        "checkpoint/CURRENT",
        "timing.json",
    ] {
        assert!(out.join("0000").join(file).is_file(), "{file}");
    }
    let resumed = train(&data, &out, "3", true);
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(report["classes"][0]["resumed_from_step"], 2);
    assert_eq!(report["classes"][0]["completed_steps"], 3);
    assert_eq!(report["classes"][0]["rng_continuity_restored"], false);
    let skipped = train(&data, &out, "3", false);
    assert!(skipped.status.success());
    image::RgbImage::new(13, 11)
        .save(data.join("beads/0.png"))
        .unwrap();
    let changed = train(&data, &out, "3", true);
    assert!(!changed.status.success());
    assert!(String::from_utf8_lossy(&changed.stderr).contains("identity differs"));
}

#[test]
fn cpu_entry_point_matches_upstream_loader_rng_and_four_updates() {
    let temp = tempfile::tempdir().unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let result = Command::new(env!("CARGO_BIN_EXE_drifting-distillation"))
        .args(["train", "--data-dir"])
        .arg(root.join("initialization_images"))
        .arg("--out-dir")
        .arg(temp.path())
        .args(["--encoder", "torchscript", "--encoder-artifact"])
        .arg(root.join("encoder.pt"))
        .args([
            "--device",
            "cpu",
            "--threads",
            "1",
            "--classes",
            "0",
            "--num-images",
            "2",
            "--augs-per-batch",
            "2",
            "--steps",
            "4",
            "--res",
            "10",
            "--crop-res",
            "8",
            "--syn-res",
            "8",
            "--start-res",
            "2",
            "--extend-every",
            "2",
            "--seed",
            "713",
            "--pos-batch",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/cli-trajectory.json")).unwrap();
    let values: Vec<f32> = reference["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let images = tch::Tensor::read_safetensors(temp.path().join("0000/images.safetensors"))
        .unwrap()
        .remove(0)
        .1;
    let error = (&images - tch::Tensor::from_slice(&values).reshape(images.size()))
        .abs()
        .max()
        .double_value(&[]);
    assert!(
        error < 3e-5,
        "CPU CLI vs upstream four-step image error {error}"
    );
}
