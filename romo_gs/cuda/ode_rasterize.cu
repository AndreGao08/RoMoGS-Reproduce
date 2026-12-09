#include <ATen/ATen.h>
#include <climits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

namespace {
constexpr float cutoff = 1.f / 255.f, max_alpha = .99f, min_transmission = 1e-5f;

template <int M> struct Rule;
template <> struct Rule<5> {
    static __device__ float x(int i) {
        constexpr float v[] = {-.906179846f, -.538469310f, 0, .538469310f, .906179846f};
        return v[i];
    }
    static __device__ float w(int i) {
        constexpr float v[] = {.236926885f, .478628670f, .568888889f, .478628670f, .236926885f};
        return v[i];
    }
};
template <> struct Rule<7> {
    static __device__ float x(int i) {
        constexpr float v[] = {-.949107912f, -.741531186f, -.405845151f, 0,
                               .405845151f,  .741531186f,  .949107912f};
        return v[i];
    }
    static __device__ float w(int i) {
        constexpr float v[] = {.129484966f, .279705391f, .381830051f, .417959184f,
                               .381830051f, .279705391f, .129484966f};
        return v[i];
    }
};

// Gaussian fields: Axx, Axy, Ayy, compensated opacity, radiance RGB, midpoint depth.
// Segment fields: origin.xy, chord.xy, midpoint deviation.xy, duration, B, chord squared norm.
// The last three segment fields fix the subdivision and quadrature window in backward.
struct Gradient {
    float conic[3], path[6];
};

template <int M, bool derivative>
__device__ float integral(const float* s, const float* g, int x, int y, float radius, Gradient* grad) {
    float dx = s[0] - x, dy = s[1] - y;
    float qx = g[0] * dx + g[1] * dy, qy = g[1] * dx + g[2] * dy;
    float radius2 = (radius + s[7]) * (radius + s[7]);
    float lo = 0, hi = 1;
    if (s[8] > 1e-6f) {
        // det(A) * cross(chord,delta)^2 / a equals c-b^2/a without
        // subtracting two large, nearly equal distances for a long sweep.
        float cross = s[2] * dy - s[3] * dx;
        float perp = fmaxf(0, (g[0] * g[2] - g[1] * g[1]) * (cross / s[8]) * cross);
        if (perp >= radius2)
            return 0;
        float center = -(s[2] * qx + s[3] * qy) / s[8];
        float span = sqrtf((radius2 - perp) / s[8]);
        lo = fmaxf(0, center - span);
        hi = fminf(1, center + span);
        if (lo >= hi)
            return 0;
    } else if (dx * qx + dy * qy >= radius2)
        return 0;

    float half = .5f * (hi - lo), mid = .5f * (hi + lo), sum = 0;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float u = mid + half * Rule<M>::x(m), bend = 4 * u * (1 - u);
        float vx = dx + u * s[2] + bend * s[4], vy = dy + u * s[3] + bend * s[5];
        float ax = g[0] * vx + g[1] * vy, ay = g[1] * vx + g[2] * vy;
        float value = half * s[6] * Rule<M>::w(m) * __expf(-.5f * (vx * ax + vy * ay));
        sum += value;
        if constexpr (derivative) {
            grad->conic[0] -= .5f * value * vx * vx;
            grad->conic[1] -= value * vx * vy;
            grad->conic[2] -= .5f * value * vy * vy;
            float gx = -value * ax, gy = -value * ay;
            grad->path[0] += gx;
            grad->path[1] += gy;
            grad->path[2] += u * gx;
            grad->path[3] += u * gy;
            grad->path[4] += bend * gx;
            grad->path[5] += bend * gy;
        }
    }
    return sum;
}

template <int M>
__device__ float masked_integral(const float* paths, const float* g, uint32_t mask, int x, int y,
                                 float radius) {
    float sum = 0;
    while (mask) {
        int k = __ffs(mask) - 1;
        sum += integral<M, false>(paths + 9 * k, g, x, y, radius, nullptr);
        mask &= mask - 1;
    }
    return sum;
}

struct Scene {
    const float *splats, *segments;
    const int *ids, *offsets;
    const uint32_t* masks;
    int slots, width, height;
    float radius;
};

template <int M, bool ed, int tile>
__global__ void forward(Scene scene, float* out, float* transmission, int* last) {
    const int columns = (scene.width + tile - 1) / tile;
    int x = (blockIdx.x % columns) * tile + threadIdx.x % tile;
    int y = (blockIdx.x / columns) * tile + threadIdx.x / tile;
    if (x >= scene.width || y >= scene.height)
        return;
    int pixel = y * scene.width + x, end = -1;
    float t = 1, channels[5] = {};
    for (int j = scene.offsets[blockIdx.x]; j < scene.offsets[blockIdx.x + 1] && t >= min_transmission; ++j) {
        int id = scene.ids[j];
        const float* g = scene.splats + 8 * id;
        float sum = masked_integral<M>(scene.segments + int64_t(id) * scene.slots * 9, g, scene.masks[j], x,
                                       y, scene.radius);
        float raw = g[3] * sum;
        if (raw < cutoff)
            continue;
        float alpha = fminf(raw, max_alpha), w = t * alpha;
#pragma unroll
        for (int i = 0; i < 3; ++i)
            channels[i] += w * g[4 + i];
        channels[3] += w;
        if constexpr (ed)
            channels[4] += w * g[7];
        t *= 1 - alpha;
        end = j;
    }
    constexpr int n = ed ? 5 : 4;
#pragma unroll
    for (int i = 0; i < n; ++i)
        out[n * pixel + i] = channels[i];
    transmission[pixel] = t;
    last[pixel] = end;
}

__device__ void warp_add(float* dst, float v) {
#pragma unroll
    for (int k = 16; k; k /= 2)
        v += __shfl_down_sync(0xffffffff, v, k);
    if ((threadIdx.x % 32) == 0 && v != 0)
        atomicAdd(dst, v);
}

template <int M, bool ed, int tile>
__global__ void backward(Scene scene, const float* transmission, const int* last, const float* grad,
                         float* d_splats, float* d_paths, float* score, int* observed) {
    const int columns = (scene.width + tile - 1) / tile;
    int x = (blockIdx.x % columns) * tile + threadIdx.x % tile;
    int y = (blockIdx.x / columns) * tile + threadIdx.x / tile;
    bool inside = x < scene.width && y < scene.height;
    int pixel = inside ? y * scene.width + x : 0;
    int end = inside ? last[pixel] : -1;
    // tail is the composited suffix dotted with this pixel's upstream gradient.
    // Reconstruct each prefix transmission by undoing its alpha update.
    float t = transmission[pixel], tail = 0;
    const float* v = grad + (ed ? 5 : 4) * pixel;
    int warp_end = end;
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        warp_end = max(warp_end, __shfl_xor_sync(0xffffffff, warp_end, offset));
    for (int j = warp_end; j >= scene.offsets[blockIdx.x]; --j) {
        int id = scene.ids[j];
        const float* g = scene.splats + 8 * id;
        float* dg = d_splats + 8 * id;
        const int64_t base = int64_t(id) * scene.slots * 9;
        const float* paths = scene.segments + base;
        uint32_t mask = scene.masks[j];
        const bool single = (mask & (mask - 1)) == 0;
        Gradient cached = {};
        float sum = 0;
        if (j <= end) {
            if (single)
                sum = integral<M, true>(paths + 9 * (__ffs(mask) - 1), g, x, y, scene.radius, &cached);
            else
                sum = masked_integral<M>(paths, g, mask, x, y, scene.radius);
        }
        float raw = g[3] * sum, scale = 0, w = 0, dopacity = 0;
        bool hit = raw >= cutoff;
        if (!__any_sync(0xffffffff, hit))
            continue;
        if (hit) {
            float alpha = fminf(raw, max_alpha), stay = 1 - alpha;
            t /= stay;
            w = t * alpha;
            float src = v[0] * g[4] + v[1] * g[5] + v[2] * g[6] + v[3];
            if constexpr (ed)
                src += v[4] * g[7];
            float da = t * (src - tail);
            tail = stay * tail + alpha * src;
            if (raw <= max_alpha) {
                scale = da * g[3];
                dopacity = da * sum;
            }
        }
#pragma unroll
        for (int i = 0; i < 3; ++i)
            warp_add(dg + 4 + i, w * v[i]);
        if constexpr (ed)
            warp_add(dg + 7, w * v[4]);
        warp_add(dg + 3, dopacity);
        if (score)
            warp_add(score + id, dopacity * dopacity);
        if (observed && threadIdx.x % 32 == 0)
            atomicExch(observed + id, 1);
        if (!__any_sync(0xffffffff, scale != 0))
            continue;
        float dc[3] = {};
        while (mask) {
            int k = __ffs(mask) - 1;
            Gradient d = {};
            if (single)
                d = cached;
            else if (scale != 0)
                integral<M, true>(paths + k * 9, g, x, y, scene.radius, &d);
#pragma unroll
            for (int i = 0; i < 6; ++i)
                warp_add(d_paths + base + 9 * k + i, scale * d.path[i]);
#pragma unroll
            for (int i = 0; i < 3; ++i)
                dc[i] += scale * d.conic[i];
            mask &= mask - 1;
        }
#pragma unroll
        for (int i = 0; i < 3; ++i)
            warp_add(dg + i, dc[i]);
    }
}

Scene scene_args(at::Tensor g, at::Tensor s, at::Tensor ids, at::Tensor masks, at::Tensor offsets, int h,
                 int w, float radius, int order, int tile) {
    TORCH_CHECK(g.is_cuda() && g.dim() == 2 && g.size(1) == 8 && s.dim() == 3 && s.size(0) == g.size(0) &&
                s.size(2) == 9 && s.size(1) >= 2 && s.size(1) <= 16);
    TORCH_CHECK(g.scalar_type() == at::kFloat && s.scalar_type() == at::kFloat);
    TORCH_CHECK(ids.scalar_type() == at::kInt && masks.scalar_type() == at::kInt &&
                offsets.scalar_type() == at::kInt);
    for (const auto& t : {g, s, ids, masks, offsets})
        TORCH_CHECK(t.device() == g.device() && t.is_contiguous());
    TORCH_CHECK(tile == 8 || tile == 16);
    TORCH_CHECK(w > 0 && h > 0 && int64_t(w) * h < INT_MAX / 5 &&
                offsets.numel() == ((w + tile - 1) / tile) * ((h + tile - 1) / tile) + 1 &&
                ids.numel() == masks.numel() && radius > 0 && (order == 5 || order == 7));
    return {g.data_ptr<float>(),
            s.data_ptr<float>(),
            ids.data_ptr<int>(),
            offsets.data_ptr<int>(),
            reinterpret_cast<const uint32_t*>(masks.data_ptr<int>()),
            int(s.size(1)),
            w,
            h,
            radius};
}
} // namespace

std::vector<at::Tensor> ode_forward(at::Tensor g, at::Tensor s, at::Tensor ids, at::Tensor masks,
                                    at::Tensor offsets, int h, int w, float radius, int order, bool ed,
                                    int tile) {
    c10::cuda::CUDAGuard guard(g.device());
    auto scene = scene_args(g, s, ids, masks, offsets, h, w, radius, order, tile);
    auto out = at::empty({h, w, ed ? 5 : 4}, g.options());
    auto t = at::empty({h, w}, g.options()), last = at::empty({h, w}, ids.options());
    auto kernel5 = tile == 8 ? (ed ? forward<5, true, 8> : forward<5, false, 8>)
                             : (ed ? forward<5, true, 16> : forward<5, false, 16>);
    auto kernel7 = tile == 8 ? (ed ? forward<7, true, 8> : forward<7, false, 8>)
                             : (ed ? forward<7, true, 16> : forward<7, false, 16>);
    auto kernel = order == 5 ? kernel5 : kernel7;
    kernel<<<offsets.numel() - 1, tile * tile, 0, c10::cuda::getCurrentCUDAStream()>>>(
        scene, out.data_ptr<float>(), t.data_ptr<float>(), last.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, t, last};
}

std::vector<at::Tensor> ode_backward(at::Tensor g, at::Tensor s, at::Tensor ids, at::Tensor masks,
                                     at::Tensor offsets, at::Tensor t, at::Tensor last, at::Tensor grad,
                                     at::Tensor score, at::Tensor observed, int h, int w, float radius,
                                     int order, bool ed, int tile) {
    c10::cuda::CUDAGuard guard(g.device());
    auto scene = scene_args(g, s, ids, masks, offsets, h, w, radius, order, tile);
    for (const auto& a : {t, last, grad, score, observed})
        TORCH_CHECK(a.device() == g.device() && a.is_contiguous());
    TORCH_CHECK(t.numel() == int64_t(h) * w && last.numel() == t.numel() &&
                grad.numel() == t.numel() * (ed ? 5 : 4));
    TORCH_CHECK((score.numel() == 0 || score.numel() == g.size(0)) &&
                (observed.numel() == 0 || observed.numel() == g.size(0)));
    auto dg = at::zeros_like(g), ds = at::zeros_like(s);
    auto kernel5 = tile == 8 ? (ed ? backward<5, true, 8> : backward<5, false, 8>)
                             : (ed ? backward<5, true, 16> : backward<5, false, 16>);
    auto kernel7 = tile == 8 ? (ed ? backward<7, true, 8> : backward<7, false, 8>)
                             : (ed ? backward<7, true, 16> : backward<7, false, 16>);
    auto kernel = order == 5 ? kernel5 : kernel7;
    kernel<<<offsets.numel() - 1, tile * tile, 0, c10::cuda::getCurrentCUDAStream()>>>(
        scene, t.data_ptr<float>(), last.data_ptr<int>(), grad.data_ptr<float>(), dg.data_ptr<float>(),
        ds.data_ptr<float>(), score.numel() ? score.data_ptr<float>() : nullptr,
        observed.numel() ? observed.data_ptr<int>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, ds};
}
