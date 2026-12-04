use drifting_distillation::{drifting::single_feature_loss, native, UPSTREAM_COMMIT};
use serde::Deserialize;
use tch::{Kind, Tensor};

#[derive(Deserialize)]
struct Array {
    shape: Vec<i64>,
    values: Vec<f64>,
}
impl Array {
    fn tensor(&self, kind: Kind) -> Tensor {
        Tensor::from_slice(&self.values)
            .to_kind(kind)
            .reshape(&self.shape)
    }
}
#[derive(Deserialize)]
struct Case {
    kind: String,
    g: i64,
    p: i64,
    temps: Vec<f64>,
    generated: Array,
    positive: Array,
    loss: f64,
    positive_magnitude: f64,
    negative_magnitude: f64,
    raw_field_rms: f64,
    gradient: Array,
}
#[derive(Deserialize)]
struct Upsample {
    input: Array,
    matrix: Array,
    output: Array,
    gradient: Array,
}
#[derive(Deserialize)]
struct Fixture {
    upstream_commit: String,
    loss_cases: Vec<Case>,
    upsample: Upsample,
}
fn fixture() -> Fixture {
    serde_json::from_str(include_str!("fixtures/core.json")).unwrap()
}
fn close(actual: &Tensor, expected: &Tensor, tolerance: f64) {
    assert_eq!(actual.size(), expected.size());
    let error = (actual - expected).abs().max().double_value(&[]);
    let scale = expected.abs().max().double_value(&[]).max(1.);
    assert!(
        error <= tolerance * scale,
        "error={error:e}, scale={scale:e}, tolerance={tolerance:e}"
    );
}
#[test]
fn upstream_losses_diagnostics_and_gradients_match_including_spatial_locations_and_degeneracy() {
    tch::set_num_threads(1);
    let fixture = fixture();
    assert_eq!(fixture.upstream_commit, UPSTREAM_COMMIT);
    for case in fixture.loss_cases {
        let (kind, tol) = if case.kind == "float64" {
            (Kind::Double, 1e-10)
        } else {
            (Kind::Float, 2e-6)
        };
        let generated = case.generated.tensor(kind).set_requires_grad(true);
        let result = single_feature_loss(
            &generated,
            &case.positive.tensor(kind),
            case.g,
            case.p,
            &case.temps,
        )
        .unwrap();
        for (actual, expected) in [
            (&result.loss, case.loss),
            (&result.positive_magnitude, case.positive_magnitude),
            (&result.negative_magnitude, case.negative_magnitude),
            (&result.raw_field_rms, case.raw_field_rms),
        ] {
            let value = actual.double_value(&[]);
            assert!(
                (value - expected).abs() <= tol * expected.abs().max(1.),
                "{} G={} P={}: {value} != {expected}",
                case.kind,
                case.g,
                case.p
            );
        }
        result.loss.backward();
        close(&generated.grad(), &case.gradient.tensor(kind), tol);
    }
}
#[test]
fn custom_pyramid_matmul_preserves_input_gradient_and_precision_policy() {
    let _lock = native::PRECISION_LOCK.lock().unwrap();
    let data = fixture().upsample;
    let before = native::tf32_enabled();
    native::set_tf32(true);
    let x = data.input.tensor(Kind::Double).set_requires_grad(true);
    let y = native::upsample2d(&x, &data.matrix.tensor(Kind::Double)).unwrap();
    close(&y, &data.output.tensor(Kind::Double), 1e-12);
    y.square().sum(Kind::Double).backward();
    close(&x.grad(), &data.gradient.tensor(Kind::Double), 1e-12);
    assert!(native::tf32_enabled());
    native::set_tf32(before);
}
