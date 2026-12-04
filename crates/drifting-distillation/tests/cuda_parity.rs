use drifting_distillation::{drifting::single_feature_loss, UPSTREAM_COMMIT};
use serde::Deserialize;
use tch::{Device, Kind, Tensor};
#[derive(Deserialize)]
struct Case {
    kind: String,
    locs: i64,
    metrics: Vec<f64>,
    gradient: Vec<f64>,
}
#[derive(Deserialize)]
struct Fixture {
    upstream_commit: String,
    cases: Vec<Case>,
}
#[test]
#[ignore = "requires CUDA; release --test cuda_parity -- --ignored"]
fn upstream_autocast_loss_diagnostics_and_input_gradients_match() {
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/cuda.json")).unwrap();
    assert_eq!(fixture.upstream_commit, UPSTREAM_COMMIT);
    for case in fixture.cases {
        let kind = if case.kind == "float16" {
            Kind::Half
        } else {
            Kind::Float
        };
        let (g, p, c) = (4, 7, 16);
        let x = Tensor::linspace(-0.8, 1.2, g * case.locs * c, (kind, Device::Cuda(0)))
            .reshape([g * case.locs, c])
            .set_requires_grad(true);
        let y = Tensor::linspace(0.7, -0.6, p * case.locs * c, (kind, Device::Cuda(0)))
            .reshape([p * case.locs, c]);
        let stat = tch::autocast(true, || single_feature_loss(&x, &y, g, p, &[0.25, 1.])).unwrap();
        for (actual, expected) in [
            &stat.loss,
            &stat.positive_magnitude,
            &stat.negative_magnitude,
            &stat.raw_field_rms,
        ]
        .into_iter()
        .zip(case.metrics)
        {
            let value = actual.double_value(&[]);
            assert!(
                (value - expected).abs() < 0.003 * expected.abs().max(1.),
                "{} locs{}: {value} vs {expected}",
                case.kind,
                case.locs
            );
        }
        stat.loss.backward();
        let expected = Tensor::from_slice(&case.gradient)
            .to_device(Device::Cuda(0))
            .to_kind(kind)
            .reshape(x.size());
        let error = (&x.grad() - &expected).abs().max().double_value(&[]);
        assert!(
            error < 0.003 * expected.abs().max().double_value(&[]).max(1e-3),
            "{} locs{} grad maxabs {error}",
            case.kind,
            case.locs
        );
    }
}
