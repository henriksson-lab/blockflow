use drifting_distillation::{
    augmentation::{standard, AugmentationOptions},
    drifting::{drifting_loss, Feature, Features},
    extractors::{FeatureExtractor, TorchScriptExtractor},
    pyramid::{ImagePyramid, InitMode, PyramidConfig},
    UPSTREAM_COMMIT,
};
use serde::Deserialize;
use tch::{no_grad, Device, Kind, Tensor};
#[derive(Deserialize)]
struct Record {
    loss: f64,
    images: Vec<f32>,
}
#[derive(Deserialize)]
struct Reference {
    upstream_commit: String,
    records: Vec<Record>,
}
#[test]
fn full_loop_matches_upstream_through_augmentation_and_progressive_growth() {
    tch::set_num_threads(1);
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/trajectory.json")).unwrap();
    assert_eq!(reference.upstream_commit, UPSTREAM_COMMIT);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let encoder = TorchScriptExtractor::load(
        root.join("encoder.pt"),
        root.join("encoder.pt.json"),
        Device::Cpu,
    )
    .unwrap();
    let real = Tensor::linspace(0.01, 0.99, 3 * 3 * 8 * 8, (Kind::Float, Device::Cpu))
        .reshape([3, 3, 8, 8]);
    let positive: Features = no_grad(|| encoder.extract(&real))
        .unwrap()
        .into_iter()
        .map(|f| Feature {
            name: f.name,
            values: f.values.detach(),
        })
        .collect();
    tch::manual_seed(713);
    let mut images = ImagePyramid::new(
        PyramidConfig {
            num_images: 2,
            syn_res: 8,
            start_res: 2,
            lr: 0.001,
            init_mode: InitMode::Noise,
            tileable: false,
            decorrelate_color: true,
        },
        Device::Cpu,
    )
    .unwrap();
    let options = AugmentationOptions {
        crop_res: 8,
        ..Default::default()
    };
    for (step, record) in reference.records.into_iter().enumerate() {
        let batch = standard(&images.get_data().unwrap().repeat([2, 1, 1, 1]), &options).unwrap();
        let stats = drifting_loss(&batch, &positive, &[0.5], |x| encoder.extract(x)).unwrap();
        assert!(
            (stats.loss.double_value(&[]) - record.loss).abs() < 3e-5,
            "step {step} loss"
        );
        images.optimizer.zero_grad();
        stats.loss.backward();
        images.optimizer.step().unwrap();
        if (step + 1) % 2 == 0 {
            images.extend_pyramid().unwrap();
        }
        let actual = images.get_data().unwrap();
        let expected = Tensor::from_slice(&record.images).reshape(actual.size());
        let error = (&actual - expected).abs().max().double_value(&[]);
        assert!(error < 3e-5, "step {step} image error {error}");
    }
}
