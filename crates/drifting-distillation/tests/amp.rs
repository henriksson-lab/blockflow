use drifting_distillation::{amp::GradScaler, optimizer::Adam};
use tch::{Device, Kind, Tensor};

#[test]
#[ignore = "requires a CUDA device; run release with --ignored"]
fn cuda_scaler_unscales_updates_and_skips_nonfinite_gradients() {
    let device = Device::Cuda(0);
    let p = Tensor::from_slice(&[1f32, -2., 3.])
        .to_device(device)
        .set_requires_grad(true);
    let q = p.detach().copy().set_requires_grad(true);
    let mut scaled = Adam::new(&[p.shallow_clone()], 0.01).unwrap();
    let mut plain = Adam::new(&[q.shallow_clone()], 0.01).unwrap();
    let mut scaler = GradScaler::new(device).unwrap();
    for _ in 0..3 {
        scaled.zero_grad();
        plain.zero_grad();
        scaler.backward(&p.square().mean(Kind::Float));
        q.square().mean(Kind::Float).backward();
        assert!(scaler.step(&mut scaled).unwrap());
        plain.step().unwrap();
        assert!((&p - &q).abs().max().double_value(&[]) < 1e-6);
    }
    let before = p.detach().copy();
    scaled.zero_grad();
    scaler.backward(&(&p * f64::INFINITY).sum(Kind::Float));
    assert!(!scaler.step(&mut scaled).unwrap());
    assert_eq!(scaled.step_count, 3);
    assert_eq!((&p - before).abs().max().double_value(&[]), 0.);
    assert_eq!(scaler.state().scale, 32768.);
    assert_eq!(scaler.state().growth_tracker, 0);
    let state = scaler.state();
    let mut restored = GradScaler::new(device).unwrap();
    restored.restore(&state).unwrap();
    assert_eq!(restored.state().scale, state.scale);
    assert_eq!(restored.state().growth_tracker, state.growth_tracker);
}
