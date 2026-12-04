use drifting_distillation::{
    drifting::Features,
    extractors::{EncoderManifest, FeatureExtractor, ResNet18Extractor, TorchScriptExtractor},
    UPSTREAM_COMMIT,
};
use serde::Deserialize;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};
use tch::{Device, Kind, Tensor};

#[derive(Deserialize)]
struct Array {
    shape: Vec<i64>,
    values: Vec<f64>,
}
impl Array {
    fn tensor(&self) -> Tensor {
        Tensor::from_slice(&self.values)
            .to_kind(Kind::Float)
            .reshape(&self.shape)
    }
}
#[derive(Deserialize)]
struct FeatureRef {
    name: String,
    values: Array,
}
#[derive(Deserialize)]
struct Fixture {
    manifest: EncoderManifest,
    input: Array,
    features: Vec<FeatureRef>,
    input_gradient: Array,
}
fn close(actual: &Tensor, expected: &Tensor, atol: f64, rtol: f64) {
    assert_eq!(actual.size(), expected.size());
    let error = (actual - expected).abs().max().double_value(&[]);
    let scale = expected.abs().max().double_value(&[]);
    assert!(
        error <= atol + rtol * scale,
        "max error {error:e}, reference scale {scale:e}"
    );
}
fn backward(features: &Features) {
    let mut loss = Tensor::zeros([], (Kind::Float, Device::Cpu));
    for (i, feature) in features.iter().enumerate() {
        loss += feature.values.square().mean(Kind::Float) * (i + 1) as f64;
    }
    loss.backward();
}
#[test]
fn frozen_script_features_and_input_gradients_match_python() {
    tch::set_num_threads(1);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/encoder.json")).unwrap();
    assert_eq!(fixture.manifest.upstream_commit, UPSTREAM_COMMIT);
    let encoder = TorchScriptExtractor::load(
        root.join("encoder.pt"),
        root.join("encoder.pt.json"),
        Device::Cpu,
    )
    .unwrap();
    let input = fixture.input.tensor().set_requires_grad(true);
    let features = encoder.extract(&input).unwrap();
    assert_eq!(features.len(), fixture.features.len());
    for (actual, expected) in features.iter().zip(&fixture.features) {
        assert_eq!(actual.name, expected.name);
        close(&actual.values, &expected.values.tensor(), 2e-7, 2e-6);
    }
    backward(&features);
    close(&input.grad(), &fixture.input_gradient.tensor(), 2e-8, 2e-6);
    assert!(input.grad().abs().max().double_value(&[]) > 1e-5);
    // The traced artifact keeps a dynamic batch dimension and sample-major rows.
    let one = input.detach().narrow(0, 0, 1);
    let repeated = encoder.extract(&one.repeat([3, 1, 1, 1])).unwrap();
    assert_eq!(repeated[0].values.size(), [3, 4]);
    assert_eq!(repeated[1].values.size(), [48, 4]);
    close(
        &repeated[0].values.narrow(0, 0, 1),
        &features[0].values.narrow(0, 0, 1),
        2e-7,
        2e-6,
    );
}
#[test]
fn artifact_identity_and_input_contract_are_checked() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut manifest: EncoderManifest =
        serde_json::from_str(include_str!("fixtures/encoder.pt.json")).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    manifest.artifact_sha256 = "0".repeat(64);
    let path = tmp.path().join("wrong.json");
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let err = TorchScriptExtractor::load(root.join("encoder.pt"), &path, Device::Cpu)
        .err()
        .unwrap();
    assert!(err.to_string().contains("SHA256"));
    let encoder = TorchScriptExtractor::load(
        root.join("encoder.pt"),
        root.join("encoder.pt.json"),
        Device::Cpu,
    )
    .unwrap();
    assert!(encoder
        .extract(&Tensor::zeros([1, 1, 8, 8], (Kind::Float, Device::Cpu)))
        .is_err());
    assert!(encoder
        .extract(&Tensor::zeros([1, 3, 8, 8], (Kind::Double, Device::Cpu)))
        .is_err());
}

/// Real ImageNet weights are intentionally not checked into the repository.
/// Generate native/script fixture directories with tools/export_encoder.py, then
/// run with DRIFTING_ENCODER_VALIDATION_ROOT and --ignored.
#[test]
#[ignore = "requires explicitly generated pretrained ResNet-18 artifacts outside the repository"]
fn pretrained_resnet18_native_and_script_features_and_input_vjp_match_upstream() {
    tch::set_num_threads(1);
    let root = PathBuf::from(
        std::env::var_os("DRIFTING_ENCODER_VALIDATION_ROOT")
            .expect("set validation artifact directory"),
    );
    for kind in ["native", "script"] {
        let directory = root.join(kind);
        let value: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.join("fixture.json")).unwrap()).unwrap();
        let artifact = PathBuf::from(value["artifact"].as_str().unwrap());
        assert!(value["weights_source"]
            .as_str()
            .unwrap()
            .contains("IMAGENET1K_V1"));
        let refs: HashMap<_, _> = Tensor::read_safetensors(directory.join("reference.safetensors"))
            .unwrap()
            .into_iter()
            .collect();
        let encoder: Box<dyn FeatureExtractor> = if kind == "native" {
            let native = ResNet18Extractor::load_verified(
                &artifact,
                PathBuf::from(format!("{}.json", artifact.display())),
                Device::Cpu,
            )
            .unwrap();
            let cls = ResNet18Extractor::load(
                &artifact,
                "cls",
                value["standardize"].as_bool().unwrap(),
                Device::Cpu,
            )
            .unwrap();
            let cls_features = cls.extract(&refs["input"]).unwrap();
            assert_eq!(cls_features[0].name, "cls");
            close(
                &cls_features[0].values,
                &refs["feature.cls_grid"].narrow(0, 0, 1),
                2e-5,
                2e-5,
            );
            close(
                &native.classify(&refs["input"]).unwrap(),
                &refs["logits"],
                2e-5,
                2e-5,
            );
            Box::new(native)
        } else {
            Box::new(
                TorchScriptExtractor::load(
                    &artifact,
                    PathBuf::from(format!("{}.json", artifact.display())),
                    Device::Cpu,
                )
                .unwrap(),
            )
        };
        let input = refs["input"].shallow_clone().set_requires_grad(true);
        let features = encoder.extract(&input).unwrap();
        for feature in &features {
            close(
                &feature.values,
                &refs[&format!("feature.{}", feature.name)],
                2e-5,
                2e-5,
            );
        }
        let mut loss = Tensor::zeros([], (Kind::Float, Device::Cpu));
        for (i, feature) in features.iter().enumerate() {
            let probe = (Tensor::arange(feature.values.numel() as i64, (Kind::Float, Device::Cpu))
                * 0.017)
                .reshape(feature.values.size())
                .sin();
            loss += (&feature.values * probe).mean(Kind::Float) * (i + 1) as f64;
        }
        loss.backward();
        let reference = &refs["input_gradient"];
        let relative = (&input.grad() - reference)
            .square()
            .sum(Kind::Float)
            .sqrt()
            .double_value(&[])
            / reference
                .square()
                .sum(Kind::Float)
                .sqrt()
                .double_value(&[])
                .max(1e-20);
        assert!(
            relative < 2e-5,
            "{kind} input VJP relative L2 error {relative:e}"
        );
        println!("{kind} pretrained features and input VJP validated; relative gradient error {relative:e}");
    }
}
