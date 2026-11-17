use super::*;
#[test]
fn integrated_gaussian_fit_recovers_subpixel_anisotropic_bead() {
    let shape = [15, 15, 15];
    let center = [7.31, 6.72, 7.18];
    let sigma = [1.8, 1.1, 1.35];
    let image = gaussian_patch(shape, center, sigma, 18000., 7.).unwrap();
    let fit = fit_gaussian(&image, shape, &FitOptions::default()).unwrap();
    assert_eq!(fit.status, FitStatus::Converged, "{fit:?}");
    for a in 0..3 {
        assert!((fit.center[a] - center[a]).abs() < 1e-4, "{fit:?}");
        assert!((fit.sigma[a] - sigma[a]).abs() < 1e-4, "{fit:?}");
    }
    assert!((fit.flux / 18000. - 1.).abs() < 1e-4);
    assert!((fit.background - 7.).abs() < 1e-4);
    assert!(fit
        .position_se
        .unwrap()
        .iter()
        .all(|v| v.is_finite() && *v > 0.));
}

// Independent composite Simpson integration; does not reuse production nodes,
// Gaussian generation, derivatives, or likelihood evaluation.
fn integral(pixel: f64, center: f64, sigma: f64) -> f64 {
    let n = 400;
    let h = 1. / n as f64;
    let mut sum = 0.;
    for k in 0..=n {
        let t = (pixel - 0.5 + k as f64 * h - center) / sigma;
        let value = (-0.5 * t * t).exp() / (std::f64::consts::TAU.sqrt() * sigma);
        sum += value
            * if k == 0 || k == n {
                1.
            } else if k % 2 == 0 {
                2.
            } else {
                4.
            };
    }
    sum * h / 3.
}
#[test]
fn integration_and_derivatives_match_independent_quadrature_and_differences() {
    for sigma in [0.4, 0.8, 1.7, 3.] {
        for center in [-0.49, 0.13, 0.5] {
            for q in -3..=3 {
                let at = q as f64;
                let v = super::model::axis(at, center, sigma);
                assert!(
                    (v[0] - integral(at, center, sigma)).abs() < 2e-8,
                    "{sigma} {center} {at}"
                );
                let h = 1e-5;
                let dc =
                    (integral(at, center + h, sigma) - integral(at, center - h, sigma)) / (2. * h);
                let ds = (integral(at, center, sigma * h.exp())
                    - integral(at, center, sigma * (-h).exp()))
                    / (2. * h);
                assert!((v[1] - dc).abs() < 2e-7);
                assert!((v[2] - ds).abs() < 2e-7);
            }
        }
    }
}
#[test]
fn fitter_recovers_independently_integrated_signal_and_flags_limits() {
    let shape = [13, 11, 11];
    let center = [6.32, 4.78, 5.16];
    let sigma = [1.9, 0.75, 1.25];
    let axes: [Vec<f64>; 3] = std::array::from_fn(|a| {
        (0..shape[a])
            .map(|q| integral(q as f64, center[a], sigma[a]))
            .collect()
    });
    let mut data = vec![];
    for &z in &axes[0] {
        for &y in &axes[1] {
            for &x in &axes[2] {
                data.push(3. + 9000. * z * y * x);
            }
        }
    }
    let fit = fit_gaussian(&data, shape, &FitOptions::default()).unwrap();
    assert_eq!(fit.status, FitStatus::Converged, "{fit:?}");
    for a in 0..3 {
        assert!((fit.center[a] - center[a]).abs() < 2e-4);
        assert!((fit.sigma[a] - sigma[a]).abs() < 2e-4);
    }
    let limited = fit_gaussian(
        &data,
        shape,
        &FitOptions {
            maximum_iterations: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(limited.status, FitStatus::IterationLimit);
    let constrained = fit_gaussian(
        &data,
        shape,
        &FitOptions {
            maximum_sigma: [1.2; 3],
            initial_sigma: [1.; 3],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(constrained.at_constraint);
}
#[test]
fn invalid_flat_and_corrupt_calibration_states_are_rejected() {
    assert_eq!(
        fit_gaussian(&vec![4.; 125], [5; 3], &FitOptions::default())
            .unwrap()
            .status,
        FitStatus::NoSignal
    );
    for invalid in [f64::NAN, -1., f64::INFINITY] {
        let mut data = vec![1.; 125];
        data[50] = invalid;
        assert_eq!(
            fit_gaussian(&data, [5; 3], &FitOptions::default())
                .unwrap()
                .status,
            FitStatus::InvalidData
        );
    }
    assert!(fit_gaussian(
        &[1.; 125],
        [5; 3],
        &FitOptions {
            minimum_sigma: 0.01,
            ..Default::default()
        }
    )
    .is_err());
    assert!(BeadOptions {
        psf_radius: [7; 3],
        ..Default::default()
    }
    .validate()
    .is_err());
    let mut a = PsfAccumulator::new([5; 3]).unwrap();
    assert!(a.psfs().is_err());
    assert!(a.merge(&PsfAccumulator::new([7; 3]).unwrap()).is_err());
    let mut b = PsfAccumulator::new([5; 3]).unwrap();
    b.version = 99;
    assert!(a.merge(&b).is_err());
}
