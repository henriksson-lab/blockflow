use std::ptr;

use torch_sys::C_tensor;

use crate::TchTensor;

unsafe extern "C" {
    fn burn_tch_batch_norm_training(
        output: *mut *mut C_tensor,
        mean: *mut *mut C_tensor,
        inv_std: *mut *mut C_tensor,
        input: *const C_tensor,
        gamma: *const C_tensor,
        beta: *const C_tensor,
        epsilon: f64,
    );
    fn burn_tch_batch_norm_backward(
        input_grad: *mut *mut C_tensor,
        gamma_grad: *mut *mut C_tensor,
        beta_grad: *mut *mut C_tensor,
        grad_output: *const C_tensor,
        input: *const C_tensor,
        gamma: *const C_tensor,
        mean: *const C_tensor,
        inv_std: *const C_tensor,
    );
    fn burn_tch_convolution_backward(
        input_grad: *mut *mut C_tensor,
        weight_grad: *mut *mut C_tensor,
        bias_grad: *mut *mut C_tensor,
        grad_output: *const C_tensor,
        input: *const C_tensor,
        weight: *const C_tensor,
        stride: *const i64,
        padding: *const i64,
        dilation: *const i64,
        groups: i64,
        with_bias: bool,
    );
}

pub(crate) fn batch_norm_training(
    input: TchTensor,
    gamma: TchTensor,
    beta: TchTensor,
    epsilon: f64,
) -> (TchTensor, TchTensor, TchTensor) {
    let mut output = ptr::null_mut();
    let mut mean = ptr::null_mut();
    let mut inv_std = ptr::null_mut();
    unsafe {
        burn_tch_batch_norm_training(
            &mut output,
            &mut mean,
            &mut inv_std,
            input.tensor.as_ptr(),
            gamma.tensor.as_ptr(),
            beta.tensor.as_ptr(),
            epsilon,
        );
        assert!(
            !output.is_null() && !mean.is_null() && !inv_std.is_null(),
            "LibTorch batch_norm_training failed"
        );
        (
            TchTensor::new(tch::Tensor::from_ptr(output)),
            TchTensor::new(tch::Tensor::from_ptr(mean)),
            TchTensor::new(tch::Tensor::from_ptr(inv_std)),
        )
    }
}

pub(crate) fn batch_norm_backward(
    input: TchTensor,
    gamma: TchTensor,
    output_grad: TchTensor,
    mean: TchTensor,
    inv_std: TchTensor,
) -> (TchTensor, TchTensor, TchTensor) {
    let mut input_grad = ptr::null_mut();
    let mut gamma_grad = ptr::null_mut();
    let mut beta_grad = ptr::null_mut();
    unsafe {
        burn_tch_batch_norm_backward(
            &mut input_grad,
            &mut gamma_grad,
            &mut beta_grad,
            output_grad.tensor.as_ptr(),
            input.tensor.as_ptr(),
            gamma.tensor.as_ptr(),
            mean.tensor.as_ptr(),
            inv_std.tensor.as_ptr(),
        );
        assert!(
            !input_grad.is_null() && !gamma_grad.is_null() && !beta_grad.is_null(),
            "LibTorch batch_norm_backward failed"
        );
        (
            TchTensor::new(tch::Tensor::from_ptr(input_grad)),
            TchTensor::new(tch::Tensor::from_ptr(gamma_grad)),
            TchTensor::new(tch::Tensor::from_ptr(beta_grad)),
        )
    }
}

pub(crate) fn convolution_backward(
    input: TchTensor,
    weight: TchTensor,
    output_grad: TchTensor,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    with_bias: bool,
) -> (TchTensor, TchTensor, Option<TchTensor>) {
    let stride = stride.map(|value| value as i64);
    let padding = padding.map(|value| value as i64);
    let dilation = dilation.map(|value| value as i64);
    let mut input_grad = ptr::null_mut();
    let mut weight_grad = ptr::null_mut();
    let mut bias_grad = ptr::null_mut();
    unsafe {
        burn_tch_convolution_backward(
            &mut input_grad,
            &mut weight_grad,
            &mut bias_grad,
            output_grad.tensor.as_ptr(),
            input.tensor.as_ptr(),
            weight.tensor.as_ptr(),
            stride.as_ptr(),
            padding.as_ptr(),
            dilation.as_ptr(),
            groups as i64,
            with_bias,
        );
        assert!(
            !input_grad.is_null() && !weight_grad.is_null(),
            "LibTorch convolution_backward failed"
        );
        let input_grad = TchTensor::new(tch::Tensor::from_ptr(input_grad));
        let weight_grad = TchTensor::new(tch::Tensor::from_ptr(weight_grad));
        let bias_grad =
            (!bias_grad.is_null()).then(|| TchTensor::new(tch::Tensor::from_ptr(bias_grad)));
        (input_grad, weight_grad, bias_grad)
    }
}
