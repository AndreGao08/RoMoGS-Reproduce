#include <ATen/ATen.h>
#include <ATen/cuda/cub.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <math_constants.h>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr int block_size = 128;

struct Span {
    int first;
    int last;
};

__device__ int clamped_tile(float pixel, int size, int last) {
    return __float2int_rd(fminf(fmaxf(pixel / size, 0.f), static_cast<float>(last)));
}

__device__ __noinline__ Span row_columns(float row_y, int width, int size, int columns,
                            const float* cx, const float* cy, int samples,
                            float pad_x, float pad_y, float radius_squared,
                            float ry, float slope, float conditional, float y_at_xmax, float yy) {
    float minimum = CUDART_INF_F;
    float maximum = -CUDART_INF_F;
    for (int sample = 0; sample < samples; ++sample) {
        const float start = row_y - pad_y - cy[sample];
        const float low = fmaxf(start, -ry);
        const float high = fminf(__fadd_rn(start + (size - 1), 2.f * pad_y), ry);
        if (low > high)
            continue;
        const float yl = fminf(fmaxf(-y_at_xmax, low), high);
        const float yh = fminf(fmaxf(y_at_xmax, low), high);
        const float rl = sqrtf(conditional * fmaxf(0.f, radius_squared - yl * yl / yy));
        const float rh = sqrtf(conditional * fmaxf(0.f, radius_squared - yh * yh / yy));
        const float left = cx[sample] + __fsub_rn(slope * yl, rl) - pad_x;
        const float right = cx[sample] + __fadd_rn(slope * yh, rh) + pad_x;
        minimum = fminf(minimum, left);
        maximum = fmaxf(maximum, right);
    }
    if (minimum > width - 1 || maximum < 0)
        return {0, -1};
    return {clamped_tile(minimum, size, columns - 1), clamped_tile(maximum, size, columns - 1)};
}

template <bool emit>
__global__ void intersections(const float* center, const float* speed, const float* depth,
                              const float* covariance, int points, int layer_size, float exposure, float radius,
                              int width, int height, int size, int rows, int columns,
                              int64_t* row_end_or_counts, int64_t* keys, int32_t* ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= points)
        return;
    if constexpr (!emit)
        row_end_or_counts[i] = 0;

    const float x = center[2LL * i], y = center[2LL * i + 1];
    const float sx = speed[2LL * i] * exposure, sy = speed[2LL * i + 1] * exposure;
    const float z = depth[i];
    const float xx = covariance[3LL * i], xy = covariance[3LL * i + 1], yy = covariance[3LL * i + 2];
    const float rx = radius * sqrtf(xx), ry = radius * sqrtf(yy);
    const float extent_x = __fadd_rn(rx, 0.75f * fabsf(sx)) + 1e-4f;
    const float extent_y = __fadd_rn(ry, 0.75f * fabsf(sy)) + 1e-4f;
    if (!(z > 0.02f && x + extent_x >= 0 && x - extent_x <= width - 1 &&
          y + extent_y >= 0 && y - extent_y <= height - 1))
        return;

    const float pad_x = fabsf(sx) / 4.f, pad_y = fabsf(sy) / 4.f;
    const int samples = exposure == 0 ? 1 : 3;
    const float cx[3] = {__fsub_rn(x, 0.5f * sx), x, __fadd_rn(x, 0.5f * sx)};
    const float cy[3] = {__fsub_rn(y, 0.5f * sy), y, __fadd_rn(y, 0.5f * sy)};
    const float half_y = fabsf(sy) / 2.f;
    // Expand by one row to make the range conservative at floating-point boundaries.
    const int first = max(0, clamped_tile(y - half_y - ry - pad_y - (size - 1), size, rows - 1) - 1);
    const int last = min(rows - 1, clamped_tile(y + half_y + ry + pad_y, size, rows - 1) + 1);
    const float slope = xy / yy;
    const float conditional = fmaxf(0.f, xx - xy * xy / yy);
    const float y_at_xmax = radius * xy / sqrtf(xx);
    int64_t offset = 0;
    if constexpr (emit)
        offset = i ? row_end_or_counts[i - 1] : 0;
    for (int row = first; row <= last; ++row) {
        const Span span = row_columns(static_cast<float>(row * size), width, size, columns,
                                      cx, cy, samples, pad_x, pad_y, radius * radius,
                                      ry, slope, conditional, y_at_xmax, yy);
        if constexpr (emit) {
            for (int column = span.first; column <= span.last; ++column) {
                // A high-order layer index gives each shutter interval its own
                // depth order in the same stable radix sort.
                const int layer = layer_size == points ? 0 : i / layer_size;
                const int64_t tile = (layer * rows + row) * columns + column;
                // The depth is positive, so its IEEE float bits sort in depth order.
                keys[offset] = (tile << 32) | __float_as_uint(z);
                ids[offset] = i;
                ++offset;
            }
        } else {
            offset += span.last - span.first + 1;
        }
    }
    if constexpr (!emit)
        row_end_or_counts[i] = offset;
}
}  // namespace

std::vector<at::Tensor> swept_tile_entries(const at::Tensor& center, const at::Tensor& speed,
                                          const at::Tensor& depth, const at::Tensor& covariance,
                                          double exposure, int height, int width, int size, double radius) {
    TORCH_CHECK(center.is_cuda() && center.scalar_type() == at::kFloat && center.is_contiguous());
    TORCH_CHECK(speed.device() == center.device() && depth.device() == center.device() &&
                covariance.device() == center.device());
    TORCH_CHECK(speed.is_contiguous() && depth.is_contiguous() && covariance.is_contiguous());
    TORCH_CHECK(center.dim() == 2 && center.size(1) == 2 && speed.sizes() == center.sizes());
    const int64_t points = center.size(0);
    TORCH_CHECK((depth.dim() == 1 || depth.dim() == 2) && depth.numel() == points);
    const int64_t layers = depth.dim() == 1 ? 1 : depth.size(0);
    TORCH_CHECK(layers >= 1 && layers <= 16 && depth.scalar_type() == at::kFloat &&
                speed.scalar_type() == at::kFloat && covariance.scalar_type() == at::kFloat);
    TORCH_CHECK(covariance.dim() == 2 && covariance.size(0) == points && covariance.size(1) == 3);
    TORCH_CHECK(points <= std::numeric_limits<int32_t>::max() && height > 0 && width > 0 && (size == 8 || size == 16));
    const int rows = 1 + (height - 1) / size, columns = 1 + (width - 1) / size;
    TORCH_CHECK(layers * rows * columns <= std::numeric_limits<int32_t>::max());
    const c10::cuda::CUDAGuard guard(center.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(center.get_device());
    auto counts = at::empty({points}, center.options().dtype(at::kLong));
    int64_t count = 0;
    if (points) {
        const int blocks = (points + block_size - 1) / block_size;
        intersections<false><<<blocks, block_size, 0, stream>>>(
            center.data_ptr<float>(), speed.data_ptr<float>(), depth.data_ptr<float>(), covariance.data_ptr<float>(),
            points, points / layers, exposure, radius, width, height, size, rows, columns, counts.data_ptr<int64_t>(), nullptr, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        counts = counts.cumsum(0);
        count = counts[-1].item<int64_t>();
    }
    TORCH_CHECK(count <= std::numeric_limits<int32_t>::max(), "CUDA tile entries exceed 32-bit index range");
    auto keys = at::empty({count}, center.options().dtype(at::kLong));
    auto ids = at::empty({count}, center.options().dtype(at::kInt));
    if (count) {
        const int blocks = (points + block_size - 1) / block_size;
        intersections<true><<<blocks, block_size, 0, stream>>>(
            center.data_ptr<float>(), speed.data_ptr<float>(), depth.data_ptr<float>(), covariance.data_ptr<float>(),
            points, points / layers, exposure, radius, width, height, size, rows, columns,
            counts.data_ptr<int64_t>(), keys.data_ptr<int64_t>(), ids.data_ptr<int32_t>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        // Stable sort carries the 32-bit Gaussian IDs directly. All depth bits
        // are significant, but only the low tile bits can ever be nonzero.
        auto sorted_keys = at::empty_like(keys);
        auto sorted_ids = at::empty_like(ids);
        const int end_bit = 32 + at::cuda::cub::get_num_bits(layers * rows * columns - 1);
        at::cuda::cub::radix_sort_pairs(
            keys.data_ptr<int64_t>(), sorted_keys.data_ptr<int64_t>(), ids.data_ptr<int32_t>(),
            sorted_ids.data_ptr<int32_t>(), count, false, 0, end_bit);
        return {sorted_keys, sorted_ids};
    }
    return {keys, ids};
}
