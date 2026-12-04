#include <ATen/Functions.h>
#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <vector>

extern thread_local char *torch_last_err;

extern "C" void burn_tch_batch_norm_training(
    torch::Tensor **output,
    torch::Tensor **mean,
    torch::Tensor **inv_std,
    const torch::Tensor *input,
    const torch::Tensor *gamma,
    const torch::Tensor *beta,
    double epsilon) {
  try {
    auto result = at::native_batch_norm(
        *input, *gamma, *beta, std::nullopt, std::nullopt, true, 0.0, epsilon);
    *output = new torch::Tensor(std::move(std::get<0>(result)));
    *mean = new torch::Tensor(std::move(std::get<1>(result)));
    *inv_std = new torch::Tensor(std::move(std::get<2>(result)));
  } catch (const std::exception &error) {
    torch_last_err = strdup(error.what());
    *output = nullptr;
    *mean = nullptr;
    *inv_std = nullptr;
  }
}

extern "C" void burn_tch_batch_norm_backward(
    torch::Tensor **input_grad,
    torch::Tensor **gamma_grad,
    torch::Tensor **beta_grad,
    const torch::Tensor *grad_output,
    const torch::Tensor *input,
    const torch::Tensor *gamma,
    const torch::Tensor *mean,
    const torch::Tensor *inv_std) {
  try {
    auto result = at::native_batch_norm_backward(
        *grad_output, *input, *gamma, std::nullopt, std::nullopt, *mean,
        *inv_std, true, 0.0, std::array<bool, 3>{true, true, true});
    *input_grad = new torch::Tensor(std::move(std::get<0>(result)));
    *gamma_grad = new torch::Tensor(std::move(std::get<1>(result)));
    *beta_grad = new torch::Tensor(std::move(std::get<2>(result)));
  } catch (const std::exception &error) {
    torch_last_err = strdup(error.what());
    *input_grad = nullptr;
    *gamma_grad = nullptr;
    *beta_grad = nullptr;
  }
}

extern "C" void burn_tch_convolution_backward(
    torch::Tensor **input_grad,
    torch::Tensor **weight_grad,
    torch::Tensor **bias_grad,
    const torch::Tensor *grad_output,
    const torch::Tensor *input,
    const torch::Tensor *weight,
    const int64_t *stride,
    const int64_t *padding,
    const int64_t *dilation,
    int64_t groups,
    bool with_bias) {
  try {
    std::vector<int64_t> bias_sizes{weight->size(0)};
    auto result = at::convolution_backward(
        *grad_output,
        *input,
        *weight,
        with_bias ? std::optional<at::IntArrayRef>(bias_sizes) : std::nullopt,
        at::IntArrayRef(stride, 2),
        at::IntArrayRef(padding, 2),
        at::IntArrayRef(dilation, 2),
        false,
        at::IntArrayRef(std::array<int64_t, 2>{0, 0}),
        groups,
        std::array<bool, 3>{true, true, with_bias});
    *input_grad = new torch::Tensor(std::move(std::get<0>(result)));
    *weight_grad = new torch::Tensor(std::move(std::get<1>(result)));
    *bias_grad = with_bias
        ? new torch::Tensor(std::move(std::get<2>(result)))
        : nullptr;
  } catch (const std::exception &error) {
    torch_last_err = strdup(error.what());
    *input_grad = nullptr;
    *weight_grad = nullptr;
    *bias_grad = nullptr;
  }
}
