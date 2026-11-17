use blockflow::zarr_env::AttachedImage;
use blockflow_camera_calibration::Config;
use blockflow_example_support as s;
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("blockflow-camera-{}", std::process::id()));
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
    Command::new(env!("CARGO_BIN_EXE_blockflow-camera-calibration"))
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
fn calibrated_maps_are_repeat_batch_and_grid_invariant() {
    const {
        assert!(!cfg!(debug_assertions));
    }
    let d = Dir::new();
    let prepared = d.0.join("input");
    ok(run(&["prepare", "--out", text(&prepared)]));
    let mut cfg: Config = s::read_json(&prepared.join("config.json")).unwrap();
    let mut previous = None;
    for (batch, block, workers) in [(1, [1, 5, 7], 1), (3, [1, 4, 6], 2)] {
        cfg.batch_frames = batch;
        cfg.runtime.block = block;
        cfg.runtime.workers = workers;
        let path = d.0.join(format!("config-{batch}.json"));
        s::write_json(&path, &serde_json::json!(cfg)).unwrap();
        let out = d.0.join(format!("out-{batch}"));
        ok(run(&["run", "--config", text(&path), "--out", text(&out)]));
        let gain = AttachedImage::at(out.join("gain-e-per-adu/0"))
            .read()
            .unwrap()
            .widened();
        let offset = AttachedImage::at(out.join("offset/0"))
            .read()
            .unwrap()
            .widened();
        let noise = AttachedImage::at(out.join("read-noise-e/0"))
            .read()
            .unwrap()
            .widened();
        let valid = AttachedImage::at(out.join("valid/0"))
            .read()
            .unwrap()
            .widened();
        let corrected = AttachedImage::at(out.join("corrected-electrons/0"))
            .read()
            .unwrap()
            .widened();
        let count = AttachedImage::at(out.join("dark/count/0"))
            .read()
            .unwrap()
            .widened();
        assert_eq!(valid[[0, 0, 0]], 0.);
        assert!(gain[[0, 0, 0]].is_nan());
        assert!(corrected[[0, 0, 0]].is_nan());
        assert_eq!(count[[0, 0, 0]], 0.);
        for y in 0..12 {
            for x in 0..16 {
                if (y, x) == (0, 0) {
                    continue;
                }
                assert_eq!(valid[[0, y, x]], 1.);
                assert_eq!(count[[0, y, x]], 8.);
                assert!((gain[[0, y, x]] - 1. / (2. + 0.02 * x as f64)).abs() < 1e-9);
                assert!(
                    (offset[[0, y, x]] - (100. + 0.2 * y as f64 + 0.1 * x as f64)).abs() < 1e-10
                );
                assert!(
                    (noise[[0, y, x]] - (1. + 0.02 * y as f64) / (2. + 0.02 * x as f64)).abs()
                        < 1e-9
                );
                let expected = if (y, x) == (0, 1) {
                    -2.
                } else {
                    50. + (x + y) as f64
                };
                assert!((corrected[[0, y, x]] - expected).abs() < 1e-8);
            }
        }
        if let Some(old) = previous {
            let old: Vec<f64> = old;
            assert!(gain
                .iter()
                .zip(old)
                .all(|(a, b)| a.is_nan() && b.is_nan() || (a - b).abs() < 1e-10));
        }
        previous = Some(gain.iter().copied().collect::<Vec<_>>());
        let selection = s::Selection {
            input: out.join("corrected-electrons"),
            channel: 0,
            time: 0,
            level: 0,
        };
        let (_, frame) = s::open(&selection).unwrap();
        assert_eq!(frame, s::fixture_frame());
        assert!(!run(&["run", "--config", text(&path), "--out", text(&out)])
            .status
            .success());
    }
    cfg.runtime.memory_mb = 1;
    let c = d.0.join("small.json");
    s::write_json(&c, &serde_json::json!(cfg)).unwrap();
    let out = d.0.join("too-small");
    assert!(!run(&["run", "--config", text(&c), "--out", text(&out)])
        .status
        .success());
    assert!(!out.exists());
}
