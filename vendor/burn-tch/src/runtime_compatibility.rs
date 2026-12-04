//! Blockflow's cross-wrapper checks for the shared tch 0.23 / LibTorch 2.10 ABI.
use crate::{LibTorch, TchTensor};
use burn_backend::ops::FloatTensorOps;
use tch::{Device, Tensor};
fn wrapper_roundtrip(device: Device) {
    let a = Tensor::from_slice(&[1f32, 2., 3., 4.]).to_device(device);
    let b = Tensor::from_slice(&[3f32, 4., 5., 6.]).to_device(device);
    let result =
        <LibTorch as FloatTensorOps<LibTorch>>::float_add(TchTensor::new(a), TchTensor::new(b));
    assert_eq!(result.tensor.device(), device);
    let values = Vec::<f32>::try_from(result.tensor.to_device(Device::Cpu)).unwrap();
    assert_eq!(values, [4., 6., 8., 10.]);
}
#[test]
fn direct_tch_tensors_roundtrip_through_burn_on_cpu() {
    wrapper_roundtrip(Device::Cpu);
}
#[test]
#[ignore = "requires CUDA; run release --lib direct_tch_tensors_roundtrip_through_burn_on_cuda -- --ignored"]
fn direct_tch_tensors_roundtrip_through_burn_on_cuda() {
    wrapper_roundtrip(Device::Cuda(0));
}
