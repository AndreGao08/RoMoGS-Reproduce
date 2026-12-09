#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <math_constants.h>
#include <climits>

namespace {

struct Span {
    int first, last;
};

struct Ellipse {
    float radius2, ry, yy, slope, conditional, y_at_xmax;
};

// Clip the quadratic's Bezier control triangle against the tile row expanded
// by the ellipse y radius. Bound the ellipse offsets possible in that row.
// This bounds the Minkowski sum even for a tilted covariance or a reversal.
template <int tile> __device__ Span row_span(const float* s, int row, const Ellipse& ellipse, int width) {
    float2 v[3] = {{s[0], s[1]},
                   {s[0] + .5f * s[2] + 2 * s[4], s[1] + .5f * s[3] + 2 * s[5]},
                   {s[0] + s[2], s[1] + s[3]}};
    const float row_low = row * tile - 1e-4f, row_high = row * tile + tile - 1 + 1e-4f;
    float low = row_low - ellipse.ry, high = row_high + ellipse.ry;
    float xmin = CUDART_INF_F, xmax = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        float2 a = v[i], b = v[(i + 1) % 3];
        if (a.y > b.y) {
            float2 tmp = a;
            a = b;
            b = tmp;
        }
        if (a.y > high || b.y < low)
            continue;
        float x0 = a.x, x1 = b.x;
        if (a.y < low)
            x0 = a.x + (b.x - a.x) * ((low - a.y) / (b.y - a.y));
        if (b.y > high)
            x1 = a.x + (b.x - a.x) * ((high - a.y) / (b.y - a.y));
        xmin = fminf(xmin, fminf(x0, x1));
        xmax = fmaxf(xmax, fmaxf(x0, x1));
    }
    if (xmin > xmax)
        return {1, 0};
    // AccuTile ellipse cross-sections. A center in the convex hull has y
    // between the extrema of its three vertices, including interior points.
    float dy_min = fmaxf(-ellipse.ry, row_low - fmaxf(v[0].y, fmaxf(v[1].y, v[2].y)));
    float dy_max = fminf(ellipse.ry, row_high - fminf(v[0].y, fminf(v[1].y, v[2].y)));
    float yl = fminf(dy_max, fmaxf(dy_min, -ellipse.y_at_xmax));
    float yr = fminf(dy_max, fmaxf(dy_min, ellipse.y_at_xmax));
    float xl = sqrtf(ellipse.conditional * fmaxf(0, ellipse.radius2 - yl * yl / ellipse.yy));
    float xr = sqrtf(ellipse.conditional * fmaxf(0, ellipse.radius2 - yr * yr / ellipse.yy));
    xmin += ellipse.slope * yl - xl - 1e-4f;
    xmax += ellipse.slope * yr + xr + 1e-4f;
    if (xmin > xmax || xmax < 0 || xmin > width - 1)
        return {1, 0};
    return {int(fmaxf(0, xmin)) / tile, int(fminf(width - 1, xmax)) / tile};
}

template <bool emit, int tile>
__global__ void entries(const float* segments, const float* depth, const float* cov, int n, int slots,
                        int height, int width, float radius, int64_t* counts, int64_t* keys, int* ids,
                        uint32_t* masks) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n)
        return;
    if (!emit)
        counts[id] = 0;
    float z = depth[id];
    if (!(z > .02f))
        return;
    const float* first = segments + int64_t(id) * slots * 9;
    const float xx = cov[id * 3], xy = cov[id * 3 + 1], yy = cov[id * 3 + 2];
    const Ellipse ellipse = {
        radius * radius,        radius * sqrtf(yy), yy, xy / yy, fmaxf(0, xx - xy * (xy / yy)),
        radius * xy / sqrtf(xx)};
    float ymin = CUDART_INF_F, ymax = -CUDART_INF_F;
    int active = 0;
    while (active < slots && first[active * 9 + 6] > 0) {
        const float* s = first + (active++) * 9;
        float ym = s[1] + .5f * s[3] + 2 * s[5], y1 = s[1] + s[3];
        ymin = fminf(ymin, fminf(s[1], fminf(ym, y1)));
        ymax = fmaxf(ymax, fmaxf(s[1], fmaxf(ym, y1)));
    }
    ymin -= ellipse.ry + 1e-4f;
    ymax += ellipse.ry + 1e-4f;
    if (ymax < 0 || ymin > height - 1)
        return;
    const int columns = (width + tile - 1) / tile;
    int64_t pos = emit && id ? counts[id - 1] : 0;
    const int last_row = int(fminf(height - 1, ymax)) / tile;
    for (int row = int(fmaxf(0, ymin)) / tile; row <= last_row; ++row) {
        Span spans[16];
        int left = columns, right = -1;
        for (int k = 0; k < active; ++k) {
            Span span = row_span<tile>(first + k * 9, row, ellipse, width);
            spans[k] = span;
            if (span.first <= span.last) {
                left = min(left, span.first);
                right = max(right, span.last);
            }
        }
        for (int col = left; col <= right; ++col) {
            uint32_t mask = 0;
            for (int k = 0; k < active; ++k)
                if (col >= spans[k].first && col <= spans[k].last)
                    mask |= 1u << k;
            if (!mask)
                continue;
            if constexpr (emit) {
                keys[pos] = (int64_t(row * columns + col) << 32) | __float_as_uint(z);
                ids[pos] = id;
                masks[pos] = mask;
            }
            ++pos;
        }
    }
    if (!emit)
        counts[id] = pos;
}
} // namespace

std::vector<at::Tensor> ode_tiles(at::Tensor segments, at::Tensor depth, at::Tensor covariance, int height,
                                  int width, float radius, int tile) {
    TORCH_CHECK(tile == 8 || tile == 16);
    const int64_t n = depth.numel();
    TORCH_CHECK(segments.is_cuda() && segments.dim() == 3 && segments.size(0) == n && segments.size(1) >= 2 &&
                segments.size(1) <= 16 && segments.size(2) == 9);
    for (const auto& t : {segments, depth, covariance})
        TORCH_CHECK(t.device() == segments.device() && t.scalar_type() == at::kFloat && t.is_contiguous());
    TORCH_CHECK(depth.dim() == 1 && covariance.dim() == 2 && covariance.size(0) == n &&
                covariance.size(1) == 3);
    TORCH_CHECK(height > 0 && width > 0 && int64_t(height) * width < INT_MAX && n < INT_MAX / 9 &&
                radius > 0);
    c10::cuda::CUDAGuard guard(segments.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto counts = at::empty({n}, segments.options().dtype(at::kLong));
    int64_t count = 0;
    int blocks = (n + 127) / 128;
    if (n) {
        auto kernel = tile == 8 ? entries<false, 8> : entries<false, 16>;
        kernel<<<blocks, 128, 0, stream>>>(segments.data_ptr<float>(), depth.data_ptr<float>(),
                                           covariance.data_ptr<float>(), n, segments.size(1), height, width,
                                           radius, counts.data_ptr<int64_t>(), nullptr, nullptr, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        counts = counts.cumsum(0);
        count = counts[-1].item<int64_t>();
    }
    TORCH_CHECK(count < INT_MAX, "ODE tile records exceed the 32-bit offset range");
    auto keys = at::empty({count}, counts.options());
    auto ids = at::empty({count}, segments.options().dtype(at::kInt));
    auto masks = at::empty_like(ids);
    if (count) {
        auto kernel = tile == 8 ? entries<true, 8> : entries<true, 16>;
        kernel<<<blocks, 128, 0, stream>>>(
            segments.data_ptr<float>(), depth.data_ptr<float>(), covariance.data_ptr<float>(), n,
            segments.size(1), height, width, radius, counts.data_ptr<int64_t>(), keys.data_ptr<int64_t>(),
            ids.data_ptr<int>(), reinterpret_cast<uint32_t*>(masks.data_ptr<int>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {keys, ids, masks};
}
