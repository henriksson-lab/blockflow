use drifting_distillation::{
    dataset::ImageFolder,
    initialization::{rded_select, RdedOptions},
    native, UPSTREAM_COMMIT,
};
use serde::Deserialize;
use tch::{Device, Kind, Tensor};
#[derive(Deserialize)]
struct Array {
    shape: Vec<i64>,
    values: Vec<f32>,
}
#[derive(Deserialize)]
struct Case {
    class_idx: usize,
    seed: u64,
    ipc: i64,
    mipc: i64,
    num_crop: i64,
    size: i64,
    batch_size: i64,
    output: Array,
}
#[derive(Deserialize)]
struct Fixture {
    upstream_commit: String,
    cases: Vec<Case>,
}
fn teacher(images: &Tensor) -> anyhow::Result<Tensor> {
    let mean = Tensor::from_slice(&[0.485f32, 0.456, 0.406]).reshape([1, 3, 1, 1]);
    let std = Tensor::from_slice(&[0.229f32, 0.224, 0.225]).reshape([1, 3, 1, 1]);
    let c = ((images - mean) / std).mean_dim([2i64, 3].as_slice(), false, Kind::Float);
    Ok(Tensor::stack(
        &[
            c.select(1, 0) - c.select(1, 2),
            c.select(1, 1) * 0.7 + c.select(1, 2) * 0.1,
            c.select(1, 0) * -0.3,
        ],
        1,
    ))
}
#[test]
fn upstream_rded_order_crops_teacher_ranking_and_fallback_match_without_changing_cpu_rng() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    tch::set_num_threads(1);
    let fixture: Fixture =
        serde_json::from_str(include_str!("fixtures/initialization.json")).unwrap();
    assert_eq!(fixture.upstream_commit, UPSTREAM_COMMIT);
    let dataset = ImageFolder::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/initialization_images"
    ))
    .unwrap();
    for case in fixture.cases {
        let state = native::cpu_rng_state().unwrap();
        let options = RdedOptions {
            ipc: case.ipc,
            mipc: case.mipc,
            num_crop: case.num_crop,
            size: case.size,
            batch_size: case.batch_size,
            seed: case.seed,
        };
        let output = rded_select(&dataset, case.class_idx, &options, Device::Cpu, teacher).unwrap();
        assert!(state.equal(&native::cpu_rng_state().unwrap()));
        assert_eq!(output.size(), case.output.shape);
        let expected = Tensor::from_slice(&case.output.values).reshape(&case.output.shape);
        let error = (output - &expected).abs().max().double_value(&[]);
        assert!(
            error <= 2e-7,
            "RDED oracle max absolute difference {error:e}"
        );
    }
}
#[test]
fn invalid_selection_and_decode_failure_restore_rng() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("a")).unwrap();
    std::fs::write(dir.path().join("a/0.png"), b"broken").unwrap();
    let dataset = ImageFolder::open(dir.path()).unwrap();
    let state = native::cpu_rng_state().unwrap();
    assert!(rded_select(&dataset, 0, &RdedOptions::default(), Device::Cpu, teacher).is_err());
    assert!(state.equal(&native::cpu_rng_state().unwrap()));
    let options = RdedOptions {
        num_crop: 0,
        ..Default::default()
    };
    assert!(rded_select(&dataset, 0, &options, Device::Cpu, teacher).is_err());
}
