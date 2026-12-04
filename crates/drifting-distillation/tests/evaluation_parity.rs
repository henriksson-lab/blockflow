use drifting_distillation::{
    evaluation::{coverage, knn_accuracy, per_class_coverage},
    UPSTREAM_COMMIT,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use tch::{Device, Kind, Tensor};

#[derive(Deserialize)]
struct Coverage {
    name: String,
    real: Vec<[f32; 2]>,
    synth: Vec<[f32; 2]>,
    k: i64,
    expected: Option<f64>,
}
#[derive(Deserialize)]
struct Knn {
    name: String,
    query: Vec<[f32; 2]>,
    support: Vec<[f32; 2]>,
    query_labels: Vec<i64>,
    support_labels: Vec<i64>,
    k: i64,
    chunk_size: i64,
    expected: f64,
}
#[derive(Deserialize)]
struct PerClass {
    feats: Vec<[f32; 2]>,
    labels: Vec<i64>,
    qfeats: Vec<[f32; 2]>,
    qlabels: Vec<i64>,
    k: i64,
    expected: BTreeMap<i64, Option<f64>>,
}
#[derive(Deserialize)]
struct Reference {
    upstream_commit: String,
    coverage: Vec<Coverage>,
    knn: Vec<Knn>,
    per_class: PerClass,
}
fn features(rows: &[[f32; 2]]) -> Tensor {
    Tensor::from_slice(&rows.iter().flatten().copied().collect::<Vec<_>>())
        .reshape([rows.len() as i64, 2])
}
fn expected(actual: f64, reference: Option<f64>, name: &str) {
    if let Some(value) = reference {
        assert!((actual - value).abs() < 1e-6, "{name}: {actual} != {value}");
    } else {
        assert!(actual.is_nan(), "{name}: expected NaN, got {actual}");
    }
}
#[test]
fn feature_metrics_match_unmodified_upstream_including_boundaries_and_ties() {
    tch::set_num_threads(1);
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/evaluation.json")).unwrap();
    assert_eq!(reference.upstream_commit, UPSTREAM_COMMIT);
    for case in reference.coverage {
        let real = features(&case.real).set_requires_grad(true);
        let synth = features(&case.synth).set_requires_grad(true);
        expected(
            coverage(&real, &synth, case.k).unwrap(),
            case.expected,
            &case.name,
        );
        // Coverage explicitly casts feature inputs to fp32, unlike cosine kNN.
        expected(
            coverage(
                &real.to_kind(Kind::Double),
                &synth.to_kind(Kind::Double),
                case.k,
            )
            .unwrap(),
            case.expected,
            &case.name,
        );
    }
    for case in reference.knn {
        let query = features(&case.query).set_requires_grad(true);
        let support = features(&case.support).set_requires_grad(true);
        let actual = knn_accuracy(
            &query,
            &Tensor::from_slice(&case.query_labels),
            &support,
            &Tensor::from_slice(&case.support_labels),
            case.k,
            case.chunk_size,
        )
        .unwrap();
        expected(actual, Some(case.expected), &case.name);
    }
    let p = reference.per_class;
    let result = per_class_coverage(
        &features(&p.feats),
        &Tensor::from_slice(&p.labels),
        &features(&p.qfeats),
        &Tensor::from_slice(&p.qlabels),
        p.k,
    )
    .unwrap();
    assert_eq!(
        result.keys().collect::<Vec<_>>(),
        p.expected.keys().collect::<Vec<_>>()
    );
    for (class, value) in p.expected {
        expected(result[&class], value, &format!("class {class}"));
    }
}
#[test]
fn feature_metrics_reject_invalid_inputs_without_panics() {
    let features = features(&[[1., 0.], [0., 1.]]);
    let labels = Tensor::from_slice(&[0i64, 1]);
    assert!(coverage(&features, &features, 0).is_err());
    assert!(coverage(
        &features,
        &Tensor::zeros([2, 3], (Kind::Float, Device::Cpu)),
        1
    )
    .is_err());
    assert!(coverage(&features, &labels, 1).is_err());
    let empty = Tensor::zeros([0, 2], (Kind::Float, Device::Cpu));
    let empty_labels = Tensor::zeros([0], (Kind::Int64, Device::Cpu));
    assert!(knn_accuracy(&empty, &empty_labels, &features, &labels, 1, 1).is_err());
    assert!(knn_accuracy(&features, &labels, &empty, &empty_labels, 1, 1).is_err());
    assert!(knn_accuracy(&features, &labels, &features, &labels, 1, 0).is_err());
    assert!(knn_accuracy(&features, &labels, &features, &labels, 0, 1).is_err());
    assert!(knn_accuracy(
        &features,
        &labels,
        &features,
        &Tensor::from_slice(&[-1i64, 0]),
        1,
        1
    )
    .is_err());
    assert!(knn_accuracy(
        &features,
        &labels.to_kind(Kind::Float),
        &features,
        &labels,
        1,
        1
    )
    .is_err());
    assert!(per_class_coverage(&features, &labels.narrow(0, 0, 1), &features, &labels, 1).is_err());
}
