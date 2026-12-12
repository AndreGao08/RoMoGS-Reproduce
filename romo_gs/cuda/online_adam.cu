// Dense Adam for the streaming mapper. Each element is read and written once.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <limits>
#include <vector>

namespace {
__global__ void update(int n, float* x, const float* grad, float* m, float* v,
                       float lr, float one_minus_beta1, float one_minus_beta2, float eps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float g = grad[i];
    const float first = fmaf(one_minus_beta1, g - m[i], m[i]);
    const float second = fmaf(one_minus_beta2, g*g, (1.f - one_minus_beta2)*v[i]);
    m[i] = first;
    v[i] = second;
    x[i] -= lr * first / (sqrtf(second) + eps);
}
} // namespace

using Tensors = std::vector<at::Tensor>;

void online_adam(const Tensors& params, const Tensors& grads, const Tensors& first, const Tensors& second,
                 const std::vector<double>& rates, int64_t step, double beta1, double beta2, double eps) {
    const auto n = params.size();
    TORCH_CHECK(n && grads.size() == n && first.size() == n && second.size() == n && rates.size() == n,
                "Expected one gradient, moment pair and rate per parameter");
    TORCH_CHECK(step > 0 && beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1 && eps > 0);
    const auto device = params.front().device();
    TORCH_CHECK(device.is_cuda());
    for (size_t i = 0; i < n; ++i) {
        TORCH_CHECK(params[i].numel() <= std::numeric_limits<int>::max() && rates[i] >= 0);
        for (const auto* t : {&params[i], &grads[i], &first[i], &second[i]}) {
            TORCH_CHECK(t->device() == device && t->scalar_type() == at::kFloat && t->is_contiguous()
                        && t->sizes() == params[i].sizes(), "Expected matching contiguous CUDA float32 tensors");
        }
    }
    const c10::cuda::CUDAGuard guard(device);
    const auto stream = c10::cuda::getCurrentCUDAStream();
    // Fold bias correction into the learning rate and epsilon outside the kernel.
    const double scale = std::sqrt(1. - std::pow(beta2, step));
    const double correction = scale / (1. - std::pow(beta1, step));
    for (size_t i = 0; i < n; ++i) {
        const auto count = params[i].numel();
        if (!count)
            continue;
        update<<<(count + 255) / 256, 256, 0, stream>>>(
            count, params[i].data_ptr<float>(), grads[i].data_ptr<float>(),
            first[i].data_ptr<float>(), second[i].data_ptr<float>(),
            rates[i] * correction, 1. - beta1, 1. - beta2, eps * scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
