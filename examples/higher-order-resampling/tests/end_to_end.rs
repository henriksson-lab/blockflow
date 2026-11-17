use blockflow::zarr_env::AttachedImage;
use blockflow_example_support as s;
use blockflow_higher_order_resampling::Config;
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p =
            std::env::temp_dir().join(format!("blockflow-resample-high-{}", std::process::id()));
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
    Command::new(env!("CARGO_BIN_EXE_blockflow-higher-order-resampling"))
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
fn placed_high_order_warps_match_across_grids_and_preserve_center_geometry() {
    const {
        assert!(!cfg!(debug_assertions));
    }
    let d = Dir::new();
    let prepared = d.0.join("input");
    ok(run(&["prepare", "--out", text(&prepared)]));
    let mut cfg: Config = s::read_json(&prepared.join("config.json")).unwrap();
    let mut previous = std::collections::BTreeMap::new();
    for (label, block, workers) in [("a", [4, 11, 13], 1), ("b", [3, 7, 8], 2)] {
        cfg.runtime.block = block;
        cfg.runtime.workers = workers;
        let c = d.0.join(format!("{label}.json"));
        s::write_json(&c, &serde_json::json!(cfg)).unwrap();
        let out = d.0.join(label);
        ok(run(&["run", "--config", text(&c), "--out", text(&out)]));
        let mut errors = std::collections::BTreeMap::new();
        for method in ["linear", "cubic", "lanczos3", "bspline3"] {
            let image = AttachedImage::at(out.join(method).join("0"))
                .read()
                .unwrap()
                .widened();
            assert_eq!(image.shape(), cfg.output_shape);
            let values: Vec<f64> = image.iter().copied().collect();
            assert!(values.iter().all(|v| v.is_finite()));
            if let Some(old) = previous.get(method) {
                let old: &Vec<f64> = old;
                assert!(values.iter().zip(old).all(|(a, b)| (a - b).abs() < 1e-12));
            }
            previous.insert(method, values);
            let mut sum = 0.;
            let mut count = 0;
            for z in 4..8 {
                for y in 6..24 {
                    for x in 6..30 {
                        let q = [z, y, x].map(|v| (v as f64 + 0.5) * 2. / 3. - 0.5);
                        sum += (image[[z, y, x]] - blockflow_higher_order_resampling::analytic(q))
                            .powi(2);
                        count += 1;
                    }
                }
            }
            errors.insert(method, sum / count as f64);
            let (_, frame) = s::open(&s::Selection {
                input: out.join(method),
                channel: 0,
                time: 0,
                level: 0,
            })
            .unwrap();
            for a in 0..3 {
                assert!((frame.spacing[a] - s::fixture_frame().spacing[a] * 2. / 3.).abs() < 1e-12);
                assert!(
                    (frame.origin[a]
                        - (s::fixture_frame().origin[a] - s::fixture_frame().spacing[a] / 6.))
                        .abs()
                        < 1e-12
                );
            }
        }
        assert!(errors["cubic"] < errors["linear"], "{errors:?}");
        assert!(!run(&["run", "--config", text(&c), "--out", text(&out)])
            .status
            .success());
    }
    // End-to-end integer reconstruction proves that the example actually uses
    // prepared coefficients rather than feeding raw samples to the spline.
    cfg.output_shape = [8, 20, 24];
    let c = d.0.join("identity.json");
    s::write_json(&c, &serde_json::json!(cfg)).unwrap();
    let out = d.0.join("identity");
    ok(run(&["run", "--config", text(&c), "--out", text(&out)]));
    let expected = s::open(&cfg.input).unwrap().0.read().unwrap().widened();
    let actual = AttachedImage::at(out.join("bspline3/0"))
        .read()
        .unwrap()
        .widened();
    assert!(expected
        .iter()
        .zip(&actual)
        .all(|(a, b)| (a - b).abs() < 1e-10));
    cfg.runtime.memory_mb = 1;
    let c = d.0.join("small.json");
    s::write_json(&c, &serde_json::json!(cfg)).unwrap();
    let out = d.0.join("small");
    assert!(!run(&["run", "--config", text(&c), "--out", text(&out)])
        .status
        .success());
    assert!(!out.exists());
}
