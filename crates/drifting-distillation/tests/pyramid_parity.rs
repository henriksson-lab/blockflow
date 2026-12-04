use drifting_distillation::{
    native,
    optimizer::Adam,
    pixels::PixelParameterization,
    pyramid::{ImagePyramid, InitMode, PyramidConfig},
    UPSTREAM_COMMIT,
};
use serde::Deserialize;
use tch::{no_grad, Device, Kind, Tensor};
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
struct Moment {
    first: Array,
    second: Array,
    step: f64,
}
#[derive(Deserialize)]
struct PyramidCase {
    tileable: bool,
    init_mode: String,
    initialized: Vec<Array>,
    next_random: Array,
    before: Vec<Array>,
    output: Array,
    weights: Array,
    gradients: Vec<Array>,
    after_adam: Vec<Array>,
    moments: Vec<Moment>,
    grown: Vec<Array>,
    grown_output: Array,
    growth_state_empty: bool,
}
#[derive(Deserialize)]
struct PixelCase {
    decorrelate_color: bool,
    initial: Array,
    output: Array,
    gradient: Array,
    after_adam: Array,
}
#[derive(Deserialize)]
struct AdamStep {
    gradient: Array,
    parameter: Array,
    first: Array,
    second: Array,
}
#[derive(Deserialize)]
struct Fixture {
    upstream_commit: String,
    pyramid_cases: Vec<PyramidCase>,
    pixel_cases: Vec<PixelCase>,
    adam_steps: Vec<AdamStep>,
}
fn fixture() -> Fixture {
    serde_json::from_str(include_str!("fixtures/pyramid.json")).unwrap()
}
fn close(actual: &Tensor, expected: &Array, tol: f64) {
    assert_eq!(actual.size(), expected.shape);
    let expected = expected.tensor(actual.kind());
    let error = (actual - &expected).abs().max().double_value(&[]);
    let scale = expected.abs().max().double_value(&[]).max(1.);
    assert!(
        error <= tol * scale,
        "max error {error:e} exceeds tolerance {tol:e} × {scale:e}"
    );
}
#[test]
fn upstream_pyramid_decode_gradients_adam_and_growth_match() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    tch::set_num_threads(1);
    let fixture = fixture();
    assert_eq!(fixture.upstream_commit, UPSTREAM_COMMIT);
    for case in fixture.pyramid_cases {
        let config = PyramidConfig {
            num_images: 2,
            syn_res: 8,
            start_res: 2,
            lr: 0.003,
            init_mode: if case.init_mode == "noise" {
                InitMode::Noise
            } else {
                InitMode::Zero
            },
            tileable: case.tileable,
            decorrelate_color: true,
        };
        tch::manual_seed(194);
        let mut pyramid = ImagePyramid::new(config, Device::Cpu).unwrap();
        for (actual, expected) in pyramid.pyramid.iter().zip(&case.initialized) {
            close(actual, expected, 0.);
        }
        close(
            &Tensor::randn([5], (Kind::Float, Device::Cpu)),
            &case.next_random,
            0.,
        );
        no_grad(|| {
            for (actual, expected) in pyramid.pyramid.iter_mut().zip(&case.before) {
                actual.copy_(&expected.tensor(Kind::Float));
            }
        });
        let output = pyramid.get_data().unwrap();
        close(&output, &case.output, 2e-6);
        (&output * case.weights.tensor(Kind::Float))
            .mean(Kind::Float)
            .backward();
        for (actual, expected) in pyramid.pyramid.iter().zip(&case.gradients) {
            close(&actual.grad(), expected, 3e-6);
        }
        pyramid.optimizer.step().unwrap();
        for (actual, expected) in pyramid.pyramid.iter().zip(&case.after_adam) {
            close(actual, expected, 3e-6);
        }
        for (i, expected) in case.moments.iter().enumerate() {
            close(&pyramid.optimizer.first[i], &expected.first, 3e-6);
            close(&pyramid.optimizer.second[i], &expected.second, 3e-6);
            assert_eq!(pyramid.optimizer.step_count, expected.step as u64);
        }
        tch::manual_seed(53);
        assert!(pyramid.extend_pyramid().unwrap());
        assert!(case.growth_state_empty);
        assert_eq!(pyramid.optimizer.step_count, 0);
        for (actual, expected) in pyramid.pyramid.iter().zip(&case.grown) {
            close(actual, expected, 3e-6);
            assert!(actual.requires_grad());
        }
        for moment in &pyramid.optimizer.first {
            assert_eq!(moment.abs().max().double_value(&[]), 0.);
        }
        close(&pyramid.get_data().unwrap(), &case.grown_output, 3e-6);
        assert_eq!(pyramid.num_levels(), 3);
    }
}
#[test]
fn upstream_pixel_decode_and_gradient_match() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    for case in fixture().pixel_cases {
        let config = PyramidConfig {
            num_images: 2,
            syn_res: 4,
            start_res: 2,
            lr: 0.002,
            init_mode: InitMode::Noise,
            tileable: false,
            decorrelate_color: case.decorrelate_color,
        };
        tch::manual_seed(91);
        let mut pixels = PixelParameterization::with_init_std(config, Device::Cpu, 0.5).unwrap();
        close(&pixels.pixels, &case.initial, 0.);
        let output = pixels.get_data().unwrap();
        close(&output, &case.output, 2e-6);
        output.square().mean(Kind::Float).backward();
        close(&pixels.pixels.grad(), &case.gradient, 2e-6);
        pixels.optimizer.step().unwrap();
        close(&pixels.pixels, &case.after_adam, 2e-6);
        assert!(!pixels.extend_pyramid());
    }
}
#[test]
fn upstream_adam_bias_correction_and_moment_continuity_match_in_double() {
    let parameter = Tensor::from_slice(&[-0.3f64, 0.2, 0.7]).set_requires_grad(true);
    let mut adam = Adam::new(&[parameter.shallow_clone()], 0.004).unwrap();
    for (i, expected) in fixture().adam_steps.into_iter().enumerate() {
        adam.zero_grad();
        (&parameter * expected.gradient.tensor(Kind::Double))
            .sum(Kind::Double)
            .backward();
        adam.step().unwrap();
        assert_eq!(adam.step_count, (i + 1) as u64);
        close(&parameter, &expected.parameter, 1e-12);
        close(&adam.first[0], &expected.first, 1e-12);
        close(&adam.second[0], &expected.second, 1e-12);
    }
}
#[test]
fn image_fitting_reaches_full_resolution_and_resets_distillation_optimizer() {
    let _guard = native::PRECISION_LOCK.lock().unwrap();
    let config = PyramidConfig {
        num_images: 1,
        syn_res: 4,
        start_res: 1,
        init_mode: InitMode::Zero,
        ..Default::default()
    };
    let mut pyramid = ImagePyramid::new(config, Device::Cpu).unwrap();
    let target = Tensor::full([1, 3, 4, 4], 0.65, (Kind::Float, Device::Cpu));
    let loss = pyramid.init_from_images(&target, 8, 0.05).unwrap();
    assert!(loss.is_finite() && loss < (0.65f64 - 0.5).powi(2));
    assert_eq!(pyramid.pyramid[0].size()[3], 4);
    assert_eq!(pyramid.optimizer.step_count, 0);
    assert!(!pyramid.extend_pyramid().unwrap());
    let invalid = PyramidConfig {
        start_res: 8,
        syn_res: 2,
        ..Default::default()
    };
    assert!(ImagePyramid::new(invalid, Device::Cpu).is_err());
}
