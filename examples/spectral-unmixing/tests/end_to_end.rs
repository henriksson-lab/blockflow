use blockflow::zarr_env::AttachedImage;
use blockflow_example_support as s;
use blockflow_spectral_unmixing::Config;
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("blockflow-unmix-{}", std::process::id()));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_blockflow-spectral-unmixing"))
        .args(args)
        .output()
        .unwrap()
}
fn ok(o: Output) {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}
fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}
#[test]
fn pure_controls_recover_spectra_and_nonnegative_abundances() {
    const {
        assert!(!cfg!(debug_assertions));
    }
    let d = Dir::new();
    let prepared = d.0.join("input");
    ok(run(&["prepare", "--out", text(&prepared)]));
    let mut cfg: Config = s::read_json(&prepared.join("config.json")).unwrap();
    // Pure controls can be a different field of view. Only detector images
    // within each acquisition need matching coordinate frames.
    for selection in &cfg.controls[1] {
        let path = selection.input.join("zarr.json");
        let mut meta: serde_json::Value = s::read_json(&path).unwrap();
        meta["attributes"]["ome"]["multiscales"][0]["coordinateTransformations"] =
            serde_json::json!([{"type":"translation","translation":[10.,20.,30.]}]);
        s::write_json(&path, &meta).unwrap();
    }

    let mut previous = None;
    for (label, block, workers) in [("a", [2, 5, 7], 1), ("b", [1, 4, 6], 2)] {
        cfg.runtime.block = block;
        cfg.runtime.workers = workers;
        let config = d.0.join(format!("{label}.json"));
        s::write_json(&config, &serde_json::json!(cfg)).unwrap();
        let out = d.0.join(label);
        ok(run(&[
            "run",
            "--config",
            text(&config),
            "--out",
            text(&out),
        ]));
        let report: serde_json::Value = s::read_json(&out.join("calibration.json")).unwrap();
        let expected = [0.8, 0.1, 0.15, 0.3, 0.05, 0.6];
        for (v, e) in report["matrix_detector_by_component"]
            .as_array()
            .unwrap()
            .iter()
            .zip(expected)
        {
            assert!((v.as_f64().unwrap() - e).abs() < 1e-12);
        }
        let a = AttachedImage::at(out.join("component-0/0"))
            .read()
            .unwrap()
            .widened();
        let b = AttachedImage::at(out.join("component-1/0"))
            .read()
            .unwrap()
            .widened();
        let valid = AttachedImage::at(out.join("valid/0"))
            .read()
            .unwrap()
            .widened();
        let residual = AttachedImage::at(out.join("residual/0"))
            .read()
            .unwrap()
            .widened();
        assert_eq!(valid[[0, 0, 0]], 0.);
        assert!(a[[0, 0, 0]].is_nan());
        for z in 0..3 {
            for y in 0..12 {
                for x in 0..16 {
                    if (z, y, x) == (0, 0, 0) {
                        continue;
                    }
                    assert_eq!(valid[[z, y, x]], 1.);
                    assert!((a[[z, y, x]] - ((x + y + z) % 5) as f64 * 10.).abs() < 1e-8);
                    assert!((b[[z, y, x]] - ((2 * x + y + z) % 7) as f64 * 7.).abs() < 1e-8);
                    assert!(residual[[z, y, x]] < 1e-8);
                }
            }
        }
        if let Some(old) = previous {
            let old: Vec<f64> = old;
            assert!(a
                .iter()
                .zip(old)
                .all(|(a, b)| a.is_nan() && b.is_nan() || (a - b).abs() < 1e-9));
        }
        previous = Some(a.iter().copied().collect::<Vec<_>>());
        let (_, frame) = s::open(&s::Selection {
            input: out.join("component-0"),
            channel: 0,
            time: 0,
            level: 0,
        })
        .unwrap();
        assert_eq!(frame, s::fixture_frame());
        assert!(
            !run(&["run", "--config", text(&config), "--out", text(&out)])
                .status
                .success()
        );
    }
    let mut one = cfg.clone();
    one.sample.truncate(1);
    one.blank.truncate(1);
    one.controls.truncate(1);
    one.controls[0].truncate(1);
    one.weights = vec![1.];
    // A signed blank in a different field/shape must include both signs.
    one.blank = vec![s::fixture(
        &d.0.join("signed-blank"),
        ndarray::Array3::from_shape_vec([1, 1, 2], vec![-2., 2.]).unwrap(),
        &s::fixture_frame(),
    )
    .unwrap()];
    let c = d.0.join("single.json");
    s::write_json(&c, &serde_json::json!(one)).unwrap();
    ok(run(&[
        "run",
        "--config",
        text(&c),
        "--out",
        text(&d.0.join("single")),
    ]));
    let single: serde_json::Value = s::read_json(&d.0.join("single/calibration.json")).unwrap();
    assert_eq!(single["background"], serde_json::json!([0.]));
    assert_eq!(single["blank_summary"]["count"], 2);
    cfg.controls[1] = cfg.controls[0].clone();
    let config = d.0.join("singular.json");
    s::write_json(&config, &serde_json::json!(cfg)).unwrap();
    let output = run(&[
        "run",
        "--config",
        text(&config),
        "--out",
        text(&d.0.join("singular")),
    ]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("rank deficient"));
}
