// SPDX-License-Identifier: MIT
use blockflow::ops::unmixing::NnlsModel;

#[test]
fn weighted_single_component_matches_closed_form_and_residual_units() {
    let a = [0.2, 0.5, 0.3];
    let weights = [1., 4., 2.];
    let observed = [-1., 2., 3.];
    let model = NnlsModel::new(3, 1, a.to_vec(), weights.to_vec(), 10.).unwrap();
    let solution = model.solve(&observed).unwrap();
    let expected = (0..3).map(|i| weights[i] * a[i] * observed[i]).sum::<f64>()
        / (0..3).map(|i| weights[i] * a[i] * a[i]).sum::<f64>();
    let residual = (0..3)
        .map(|i| weights[i] * (a[i] * expected - observed[i]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(solution.converged);
    assert!((solution.coefficients[0] - expected).abs() < 1e-11);
    assert!((solution.residual_norm - residual).abs() < 1e-11);
    assert!(solution.kkt_violation < 1e-10);
}
