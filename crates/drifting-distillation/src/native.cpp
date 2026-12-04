// Precision bridge for the direct translation of pyramid/matmul_upsample.py
// at upstream 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT).
#include <torch/torch.h>
#include <torch/csrc/autograd/custom_function.h>
#include <ATen/Context.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <cmath>
#include <ATen/CPUGeneratorImpl.h>
#ifdef DD_WITH_CUDA
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#include <string>

namespace {
thread_local std::string last_error;
class Upsample2D : public torch::autograd::Function<Upsample2D> {
public:
 static torch::Tensor forward(torch::autograd::AutogradContext *ctx, torch::Tensor x, torch::Tensor a) {
  ctx->save_for_backward({a});
  at::NoTF32Guard guard;
  return torch::matmul(a, torch::matmul(x, a.t()));
 }
 static torch::autograd::tensor_list backward(torch::autograd::AutogradContext *ctx, torch::autograd::tensor_list g) {
  auto a=ctx->get_saved_variables()[0];
  at::NoTF32Guard guard;
  return {torch::matmul(a.t(), torch::matmul(g[0], a)), torch::Tensor()};
 }
};
}
extern "C" {
const char *dd_last_error() { return last_error.c_str(); }
torch::Tensor *dd_cpu_rng_state() {
 try { return new torch::Tensor(at::detail::getDefaultCPUGenerator().get_state()); }
 catch(const std::exception &e) { last_error=e.what(); return nullptr; }
}
int dd_seed_cpu(unsigned long long seed) {
 try { auto generator=at::detail::getDefaultCPUGenerator();std::lock_guard<std::mutex> lock(generator.mutex());generator.set_current_seed(seed);return 0; }
 catch(const std::exception &e) { last_error=e.what();return -1; }
}
int dd_set_cpu_rng_state(const torch::Tensor *state) {
 try { auto generator=at::detail::getDefaultCPUGenerator();generator.set_state(*state);return 0; }
 catch(const std::exception &e) { last_error=e.what();return -1; }
}
int dd_gpu_memory(int device, int reset, unsigned long long *allocated, unsigned long long *reserved) {
#ifdef DD_WITH_CUDA
 try {
  if (reset) c10::cuda::CUDACachingAllocator::resetPeakStats(device);
  auto stats=c10::cuda::CUDACachingAllocator::getDeviceStats(device);
  *allocated=stats.allocated_bytes[0].peak;*reserved=stats.reserved_bytes[0].peak;
  return 0;
 } catch(const std::exception &e) { last_error=e.what();return -1; }
#else
 last_error="LibTorch was built without CUDA";return -1;
#endif
}

torch::Tensor *dd_upsample2d(const torch::Tensor *x, const torch::Tensor *a) {
 try { return new torch::Tensor(Upsample2D::apply(*x,*a)); }
 catch (const std::exception &e) { last_error=e.what(); return nullptr; }
}
void dd_set_tf32(int enabled) {
 at::globalContext().setAllowTF32CuBLAS(enabled != 0);
 at::globalContext().setAllowTF32CuDNN(enabled != 0);
}
int dd_get_tf32() { return at::globalContext().allowTF32CuBLAS() ? 1 : 0; }
int dd_adam_step(const torch::Tensor *parameter, const torch::Tensor *first, const torch::Tensor *second, unsigned long long step, double lr) {
 try {
  torch::NoGradGuard guard;
  auto p=*parameter; auto m=*first; auto v=*second; auto g=p.grad();
  if (!g.defined()) return 0;
  m.lerp_(g, 1.0-0.9);
  v.mul_(0.999).addcmul_(g,g,1.0-0.999);
  auto denominator=v.sqrt().div_(std::sqrt(1.0-std::pow(0.999,static_cast<double>(step)))).add_(1e-8);
  p.addcdiv_(m,denominator,-lr/(1.0-std::pow(0.9,static_cast<double>(step))));
  return 0;
 } catch (const std::exception &e) { last_error=e.what(); return -1; }
}
int dd_amp_unscale(const void *const *gradients, long long count, const torch::Tensor *found_inf, const torch::Tensor *inverse_scale) {
 try {
  torch::NoGradGuard guard;
  std::vector<at::Tensor> gs;
  for (long long i=0;i<count;++i) gs.push_back(*static_cast<const torch::Tensor *>(gradients[i]));
  auto found=*found_inf;
  at::_amp_foreach_non_finite_check_and_unscale_(gs,found,*inverse_scale);
  return 0;
 } catch(const std::exception &e) { last_error=e.what(); return -1; }
}

}
