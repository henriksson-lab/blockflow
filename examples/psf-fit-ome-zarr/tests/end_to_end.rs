// SPDX-License-Identifier: MIT
use blockflow::{
    budget::MemoryBudget,
    ops::deconvolution::{deconvolve, Options, Psf, Stopping},
    zarr_env::AttachedImage,
};
use ndarray::Array3;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "blockflow-psf-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_blockflow-psf-fit-ome-zarr"))
        .args(args)
        .output()
        .unwrap()
}
fn success(out: Output) {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}
fn read(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}
fn rows(p: &Path) -> BTreeMap<[usize; 3], BTreeMap<String, f64>> {
    let csv = std::fs::read_to_string(p).unwrap();
    let mut lines = csv.lines();
    let names: Vec<_> = lines.next().unwrap().split(',').collect();
    let mut out = BTreeMap::new();
    for l in lines {
        let v: Vec<f64> = l.split(',').map(|s| s.parse().unwrap()).collect();
        let key = [v[0] as usize, v[1] as usize, v[2] as usize];
        assert!(out
            .insert(
                key,
                names
                    .iter()
                    .zip(v)
                    .map(|(k, v)| (k.to_string(), v))
                    .collect()
            )
            .is_none());
    }
    out
}
#[test]
fn bead_calibration_is_grid_invariant_has_diagnostics_and_feeds_deconvolution() {
    const {
        assert!(!cfg!(debug_assertions), "use cargo test --release");
    }
    let d = Directory::new();
    let fixture = d.0.join("fixture");
    success(run(&["prepare", "--out", text(&fixture)]));
    let input = fixture.join("beads");
    let metadata_path = input.join("zarr.json");
    let mut metadata = read(&metadata_path);
    let multi = &mut metadata["attributes"]["ome"]["multiscales"][0];
    multi["datasets"].as_array_mut().unwrap().push(json!({"path":"level0","coordinateTransformations":[{"type":"scale","scale":[0.8,0.2,0.2]},{"type":"translation","translation":[4.,5.,6.]}]}));
    multi["coordinateTransformations"] = json!([{"type":"scale","scale":[1.5,2.,3.]},{"type":"translation","translation":[1.,2.,3.]}]);
    std::fs::write(&metadata_path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    let mut previous: Option<BTreeMap<[usize; 3], BTreeMap<String, f64>>> = None;
    let mut psf_previous: Option<Vec<f64>> = None;
    for (label, block, workers) in [("first", "16,32,32", "1"), ("second", "10,22,26", "2")] {
        let out = d.0.join(label);
        success(run(&[
            "run",
            "--input",
            text(&input),
            "--out",
            text(&out),
            "--level",
            "1",
            "--block",
            block,
            "--workers",
            workers,
            "--saturation",
            "4095",
            "--memory-mb",
            "512",
        ]));
        let summary = read(&out.join("summary.json"));
        assert_eq!(summary["accepted"], 4, "{summary}");
        assert!(summary["maximum_read_voxels"].as_u64().unwrap() < 40 * 88 * 104);
        assert_eq!(summary["candidates"], 8, "{summary}");
        assert_eq!(summary["rejection_counts"]["edge"], 1);
        assert_eq!(summary["rejection_counts"]["crowded"], 2);
        assert_eq!(summary["rejection_counts"]["saturated"], 1);
        let current = rows(&out.join("beads.csv"));
        assert_eq!(current.len(), 8);
        for row in current.values().filter(|r| r["accepted"] == 1.) {
            let truth = [
                [12.3, 20.2, 20.3],
                [12.2, 20.3, 52.1],
                [24.15, 52.3, 20.2],
                [24.3, 52.1, 52.3],
            ];
            let error = truth
                .iter()
                .map(|p| {
                    ["z", "y", "x"]
                        .iter()
                        .enumerate()
                        .map(|(a, k)| (row[*k] - p[a]).abs())
                        .fold(0., f64::max)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(error < 0.1, "{row:?}");
            assert!((row["flux"] / 20000. - 1.).abs() < 0.05);
            assert!((row["background"] - 4.).abs() < 0.2);
            for (a, name) in ["z", "y", "x"].iter().enumerate() {
                let spacing = [1.2, 0.4, 0.6][a];
                let origin = [7., 12., 21.][a];
                assert!(
                    (row[&format!("physical_{name}")] - (origin + row[*name] * spacing)).abs()
                        < 1e-10
                );
                assert!(
                    (row[&format!("sigma_{name}")] / [1.8, 1.15, 1.4][a] - 1.).abs() < 0.08,
                    "{row:?}"
                );
            }
            assert_eq!(row["has_uncertainty"], 1.);
        }
        if let Some(before) = previous.as_ref() {
            assert_eq!(
                before.keys().collect::<Vec<_>>(),
                current.keys().collect::<Vec<_>>()
            );
            for (key, row) in &current {
                for (name, &value) in row {
                    assert!(
                        (value - before[key][name]).abs() < 1e-7 * (1. + value.abs()),
                        "{key:?} {name}: {value} vs {}",
                        before[key][name]
                    );
                }
            }
        }
        previous = Some(current);
        for kind in ["psf", "gaussian-psf"] {
            let psf_path = out.join(kind).join("level0");
            let image = AttachedImage::at(&psf_path).read().unwrap().widened();
            assert_eq!(image.shape(), [9; 3]);
            assert!(image.iter().all(|v| v.is_finite() && *v >= 0.));
            assert!((image.sum() - 1.).abs() < 1e-6);
            let meta = read(&out.join(kind).join("zarr.json"));
            let transforms = &meta["attributes"]["ome"]["multiscales"][0]["datasets"][0]
                ["coordinateTransformations"];
            for a in 0..3 {
                assert!(
                    (transforms[0]["scale"][a].as_f64().unwrap() - [1.2, 0.4, 0.6][a]).abs()
                        < 1e-10
                );
                assert!(
                    (transforms[1]["translation"][a].as_f64().unwrap() + 4. * [1.2, 0.4, 0.6][a])
                        .abs()
                        < 1e-10
                );
            }
            if kind == "psf" {
                let values: Vec<_> = image.iter().copied().collect();
                if let Some(old) = &psf_previous {
                    assert!(values.iter().zip(old).all(|(a, b)| (a - b).abs() < 1e-7));
                }
                psf_previous = Some(values);
            }
            let psf = Psf::new(image.mapv(|v| v as f32)).unwrap();
            let source = Array3::from_elem([6, 7, 8], 8.);
            let (result, _) = deconvolve(
                &source,
                &psf,
                &Options {
                    stopping: Stopping::Fixed(2),
                    ..Default::default()
                },
                &MemoryBudget::new(32 << 20),
            )
            .unwrap();
            assert!(result.iter().all(|v| (*v - 8.).abs() < 1e-4));
        }
        assert!(!run(&["run", "--input", text(&input), "--out", text(&out)])
            .status
            .success());
    }
    let too_small = d.0.join("too-small");
    assert!(!run(&[
        "run",
        "--input",
        text(&input),
        "--out",
        text(&too_small),
        "--memory-mb",
        "1"
    ])
    .status
    .success());
    assert!(!too_small.exists());
    let fail = d.0.join("empty");
    let output = run(&[
        "run",
        "--input",
        text(&input),
        "--out",
        text(&fail),
        "--minimum-response",
        "1000000000",
    ]);
    assert!(!output.status.success());
    assert_eq!(
        read(&fail.join("summary.json"))["status"],
        "insufficient_beads"
    );
    assert!(fail.join("beads.csv").exists());
    assert!(!fail.join("psf").exists());
}
