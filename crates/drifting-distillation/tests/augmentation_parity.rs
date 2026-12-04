use drifting_distillation::{
    augmentation::{build_aug, replay_standard, AugmentationDraws, AugmentationOptions},
    UPSTREAM_COMMIT,
};
use serde::Deserialize;
use tch::{Kind, Tensor};
#[derive(Deserialize)]
struct Array {
    shape: Vec<i64>,
    values: Vec<f32>,
}
impl Array {
    fn tensor(&self) -> Tensor {
        Tensor::from_slice(&self.values).reshape(&self.shape)
    }
}
#[derive(Deserialize)]
struct Draws {
    flip: Array,
    crop_random: Array,
    apply_noise: Array,
    noise: Option<Array>,
}
impl Draws {
    fn tensors(&self) -> AugmentationDraws {
        AugmentationDraws {
            flip: self.flip.tensor().to_kind(Kind::Bool),
            crop_random: self.crop_random.tensor(),
            apply_noise: self.apply_noise.tensor().to_kind(Kind::Bool),
            noise: self.noise.as_ref().map(Array::tensor),
        }
    }
}
#[derive(Deserialize)]
struct Case {
    name: String,
    seed: i64,
    input: Array,
    output: Array,
    weights: Array,
    gradient: Array,
    options: AugmentationOptions,
    draws: Option<Draws>,
}
#[derive(Deserialize)]
struct Reference {
    upstream_commit: String,
    cases: Vec<Case>,
}
fn close(actual: &Tensor, expected: &Array, context: &str) {
    assert_eq!(actual.size(), expected.shape, "{context}");
    let error = (actual - expected.tensor()).abs().max().double_value(&[]);
    assert!(error < 2e-6, "{context}: max error {error}");
}
#[test]
fn unchanged_upstream_augmentations_match_values_input_gradients_and_draw_replay() {
    tch::set_num_threads(1);
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/augmentation.json")).unwrap();
    assert_eq!(reference.upstream_commit, UPSTREAM_COMMIT);
    for case in reference.cases {
        tch::manual_seed(case.seed);
        let input = case.input.tensor().set_requires_grad(true);
        let output = build_aug(&case.name, &input, &case.options).unwrap();
        let name = format!("{} seed {}", case.name, case.seed);
        close(&output, &case.output, &name);
        (&output * case.weights.tensor())
            .sum(Kind::Float)
            .backward();
        close(&input.grad(), &case.gradient, &format!("{name} gradient"));
        if let Some(draws) = case.draws {
            let input = case.input.tensor().set_requires_grad(true);
            let output = replay_standard(&input, &case.options, &draws.tensors()).unwrap();
            close(&output, &case.output, &format!("{name} replay"));
            (&output * case.weights.tensor())
                .sum(Kind::Float)
                .backward();
            close(
                &input.grad(),
                &case.gradient,
                &format!("{name} replay gradient"),
            );
        }
    }
}
