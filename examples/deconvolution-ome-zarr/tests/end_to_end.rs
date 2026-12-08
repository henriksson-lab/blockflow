// SPDX-License-Identifier: MIT
use blockflow::{ome_zarr::OmeVolumePyramid, zarr_env::AttachedImage};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "blockflow-deconvolution-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_blockflow-deconvolution-ome-zarr"))
        .args(args)
        .output()
        .unwrap()
}
fn success(output: Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn cli_round_trip_preserves_spatial_metadata_and_refuses_existing_output() {
    const {
        assert!(
            !cfg!(debug_assertions),
            "run CLI tests with cargo test --release"
        )
    };
    let directory = Directory::new();
    let prepared = directory.0.join("prepared");
    success(run(&["prepare", "--out", text(&prepared)]));
    let input = prepared.join("input-store");
    let psf = prepared.join("psf-store/level0");
    // Exercise uppercase input axes (accepted by the OME reader), axis units,
    // level transforms, and an additional global transform.
    let metadata_path = input.join("zarr.json");
    let mut original: Value =
        serde_json::from_slice(&std::fs::read(&metadata_path).unwrap()).unwrap();
    for (i, name) in ["Z", "Y", "X"].into_iter().enumerate() {
        original["attributes"]["ome"]["multiscales"][0]["axes"][i]["name"] = json!(name);
    }
    original["attributes"]["ome"]["multiscales"][0]["coordinateTransformations"] =
        json!([{"type":"translation","translation":[2.,4.,6.]}]);
    std::fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&original).unwrap(),
    )
    .unwrap();
    for method in ["rl", "shb"] {
        let out = directory.0.join(method);
        let args = [
            "run",
            "--input",
            text(&input),
            "--psf",
            text(&psf),
            "--out",
            text(&out),
            "--method",
            method,
            "--iterations",
            "3",
            "--block",
            "8,16,20",
            "--workers",
            "2",
            "--memory-mb",
            "512",
        ];
        success(run(&args));
        let pyramid = OmeVolumePyramid::open(&out, 0, 0).unwrap();
        assert_eq!(pyramid.levels()[0].shape, [16, 32, 40]);
        assert_eq!(pyramid.voxel_size(), [0.5, 0.2, 0.2]);
        let pixels = AttachedImage::at(out.join("0")).read().unwrap();
        assert!(pixels
            .view::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite() && *v >= 0.));
        let metadata_bytes = std::fs::read(out.join("zarr.json")).unwrap();
        let metadata: Value = serde_json::from_slice(&metadata_bytes).unwrap();
        let multiscale = &metadata["attributes"]["ome"]["multiscales"][0];
        assert_eq!(multiscale["axes"][0]["name"], "z");
        assert_eq!(multiscale["axes"][0]["unit"], "micrometer");
        // The level's frame is composed (dataset then multiscale transforms)
        // into the output's only dataset transform.
        assert_eq!(
            multiscale["datasets"][0]["coordinateTransformations"],
            json!([
                {"type":"scale","scale":[0.5,0.2,0.2]},
                {"type":"translation","translation":[5.,9.,13.]}
            ])
        );
        assert!(multiscale.get("coordinateTransformations").is_none());
        // Scratch lived beside the output and is gone after success.
        assert!(!out.join("scratch").exists());
        assert!(!directory.0.join(format!(".{method}.scratch")).exists());
        let summary: Value =
            serde_json::from_slice(&std::fs::read(out.join("deconvolution.json")).unwrap())
                .unwrap();
        assert_eq!(summary["report"]["iterations"], 3);
        assert_eq!(summary["source"]["channel"], 0);
        assert!(!run(&args).status.success());
        assert_eq!(
            std::fs::read(out.join("zarr.json")).unwrap(),
            metadata_bytes
        );
    }
}

#[test]
fn a_psf_sampled_differently_from_the_level_is_refused() {
    let directory = Directory::new();
    let prepared = directory.0.join("prepared");
    success(run(&["prepare", "--out", text(&prepared)]));
    let input = prepared.join("input-store");
    let psf = prepared.join("psf-store/level0");
    let psf_metadata = prepared.join("psf-store/zarr.json");
    let mut metadata: Value =
        serde_json::from_slice(&std::fs::read(&psf_metadata).unwrap()).unwrap();
    // The same sampling in nanometres is accepted ...
    for axis in 0..3 {
        metadata["attributes"]["ome"]["multiscales"][0]["axes"][axis]["unit"] = json!("nanometer");
    }
    metadata["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"] =
        json!([{"type":"scale","scale":[500.,200.,200.]}]);
    std::fs::write(&psf_metadata, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let args = |out: &Path| {
        vec![
            "run".to_string(),
            "--input".into(),
            text(&input).into(),
            "--psf".into(),
            text(&psf).into(),
            "--out".into(),
            text(out).into(),
            "--iterations".into(),
            "1".into(),
            "--block".into(),
            "8,16,20".into(),
        ]
    };
    let out = directory.0.join("same");
    let same: Vec<String> = args(&out);
    success(run(&same.iter().map(String::as_str).collect::<Vec<_>>()));
    // ... a coarser one is not, and nothing is written.
    metadata["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"] =
        json!([{"type":"scale","scale":[1000.,200.,200.]}]);
    std::fs::write(&psf_metadata, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let out = directory.0.join("coarse");
    let coarse = args(&out);
    let output = run(&coarse.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("does not match"));
    assert!(!out.exists());
    // A bare array of unknown sampling is refused unless its size is given.
    std::fs::remove_file(&psf_metadata).unwrap();
    let output = run(&coarse.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--psf-voxel-size"));
    let mut given = coarse.clone();
    given.extend(["--psf-voxel-size".to_string(), "0.5,0.2,0.2".to_string()]);
    success(run(&given.iter().map(String::as_str).collect::<Vec<_>>()));
}
