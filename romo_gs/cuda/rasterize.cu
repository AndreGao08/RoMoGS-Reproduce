#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <cmath>
#include <optional>
#include <vector>

namespace {
constexpr int channels = 11;
constexpr float cutoff = 1.f / 255.f;
constexpr float max_alpha = 0.999f;
constexpr float min_transmission = 1e-5f;
// Keep a reversible product even if only one of the two paths is opaque.
constexpr float reversible_floor = 1e-28f;

struct Footprint {
    float value;
    float first;
    float second;
};

template <bool analytic, bool backward>
__device__ Footprint footprint(float dx, float dy, float xx, float xy, float yy,
                               float sx, float sy, float minimum_a) {
    const float qx = fmaf(xx, dx, xy * dy);
    const float qy = fmaf(xy, dx, yy * dy);
    const float c = fmaf(dx, qx, dy * qy);
    if (c < 0)
        return {0, 0, 0};
    if constexpr (!analytic)
        return {expf(-0.5f * c), 0, 0};
    const float a = fmaf(sx, fmaf(xx, sx, xy * sy), sy * fmaf(xy, sx, yy * sy));
    if (a <= minimum_a)
        return {expf(-0.5f * c), 0, 0};

    const float b = fmaf(sx, qx, sy * qy);
    if (a <= 1e-4f) {
        const float static_value = expf(-0.5f * c);
        const float bb = b * b;
        const float integral = static_value * (1 + (bb - a) / 24 + (3 * a * a - 6 * a * bb + bb * bb) / 1920);
        if constexpr (!backward)
            return {integral, 0, 0};
        // Differentiate the same series to obtain the first two moments.
        const float first = static_value * b * (-1.f / 12 + a / 160 - bb / 480);
        const float second = static_value * (1.f / 12 + (bb - a) / 160);
        return {integral, first, second};
    }
    const float half_width = sqrtf(a * 0.125f);
    const float midpoint = b / sqrtf(2 * a);
    const float hi = midpoint + half_width;
    const float lo = midpoint - half_width;
    float difference;
    if (lo > 0)
        difference = erfcf(lo) - erfcf(hi);
    else if (hi < 0)
        difference = erfcf(-hi) - erfcf(-lo);
    else
        difference = erff(hi) - erff(lo);
    const float perp = fmaxf(0.f, fmaf(-b, b / a, c));
    const float integral = sqrtf(1.5707963267948966f / a) * expf(-0.5f * perp) * difference;
    if constexpr (!backward)
        return {integral, 0, 0};

    float first, second;
    if (a < 0.5f) {
        // Four-point Gauss-Legendre avoids cancellation in the short-sweep
        // moment recurrence. The moment integrands are bounded here.
        constexpr float nodes[4] = {-0.43056816f, -0.16999052f, 0.16999052f, 0.43056816f};
        constexpr float weights[4] = {0.17392742f, 0.32607258f, 0.32607258f, 0.17392742f};
        first = second = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float t = nodes[i];
            const float sample = weights[i] * expf(-0.5f * fmaf(t, fmaf(a, t, 2.f * b), c));
            first = fmaf(t, sample, first);
            second = fmaf(t * t, sample, second);
        }
    } else {
        const double A = a, B = b, C = c;
        const double low = exp(-0.5 * (C + 0.25 * A - B));
        const double high = exp(-0.5 * (C + 0.25 * A + B));
        const double first_double = (low - high - B * integral) / A;
        first = static_cast<float>(first_double);
        second = static_cast<float>((integral - 0.5 * (high + low) - B * first_double) / A);
    }
    return {integral, first, second};
}

constexpr int shutter_tile = 8;

// Each shutter layer has its own unpadded image and tile grid. Pixel
// coordinates are local to the layer, but the state index spans all layers.
template <bool layered>
__device__ int pixel_index(int width, int height, int columns, int tile, int& x, int& y) {
    const int index = blockIdx.x;
    int row = index / columns, layer = 0;
    if constexpr (layered) {
        tile = shutter_tile;
        const int rows = (height + tile - 1) / tile;
        layer = row / rows;
        row -= layer * rows;
    }
    x = tile * (index % columns) + threadIdx.x % tile;
    y = tile * row + threadIdx.x / tile;
    return x < width && y < height ? (layer * height + y) * width + x : -1;
}

// dx,dy are center minus pixel. Both signs share one EWA evaluation and
// their alphas average to the unsplit opacity, even near saturation.
struct Split {
    float dot, q, radius, plus, minus;
};
__device__ Split split_alpha(const float* s, float dx, float dy, float a) {
    const float dot = -fmaf(s[5], dx, s[6] * dy);
    const float q = fminf(1.f, fmaxf(-1.f, dot));
    const float radius = fminf(a, max_alpha - a);
    return {dot, q, radius, fmaf(radius, q, a), fmaf(-radius, q, a)};
}

// A sharp shutter sample stores camera-space z in the unused sweep slot 5.
// Keep its weighted depth numerator in the state until exposure averaging.
template <bool analytic, bool with_depth, bool layered = false, bool dual = false>
__global__ void forward_kernel(const float* splats, const int* ids, const int* offsets,
                               float* output, int* last, const float* depths, float* depth_sum,
                               int width, int height, int columns,
                               int tile, float minimum_a) {
    static_assert(!layered || !analytic);
    constexpr bool packed_depth = layered && with_depth;
    static_assert(!dual || (!analytic && !with_depth && !layered));
    constexpr int stride = packed_depth || dual ? 5 : 4;
    const int index = blockIdx.x;
    int x, y;
    const int pixel = pixel_index<layered>(width, height, columns, tile, x, y);
    if (pixel < 0)
        return;
    float r = 0, g = 0, b = 0, z = 0, t = 1, other = 1;
    int final_step = -1, other_step = -1;
    const int start = offsets[index];
    const int count = offsets[index + 1] - start;
    for (int j = 0; j < count && (t >= min_transmission || (dual && other >= min_transmission)); ++j) {
        const int id = ids[start + j];
        const float* s = splats + channels * id;
        const auto f = footprint<analytic, false>(s[0] - x, s[1] - y, s[2], s[3], s[4],
                                                  s[5], s[6], minimum_a);
        const float raw = s[7] * f.value;
        if (raw < cutoff)
            continue;
        const float alpha = fminf(raw, max_alpha);
        float w = t * alpha;
        if constexpr (dual) {
            const auto a = split_alpha(s, s[0] - x, s[1] - y, alpha);
            const bool live = t >= reversible_floor, live_other = other >= reversible_floor;
            const float plus = live ? a.plus : 0.f, minus = live_other ? a.minus : 0.f;
            w = .5f * (t * plus + other * minus);
            t *= 1 - plus;
            other *= 1 - minus;
            if (live) final_step = j;
            if (live_other) other_step = j;
        } else {
            t *= 1 - alpha;
            final_step = j;
        }
        r = fmaf(w, s[8], r);
        g = fmaf(w, s[9], g);
        b = fmaf(w, s[10], b);
        if constexpr (packed_depth)
            z = fmaf(w, s[5], z);
        else if constexpr (with_depth)
            z = fmaf(w, depths[id], z);
    }
    output[pixel * stride] = r;
    output[pixel * stride + 1] = g;
    output[pixel * stride + 2] = b;
    output[pixel * stride + 3] = t;
    if constexpr (dual)
        reinterpret_cast<int2*>(last)[pixel] = make_int2(final_step, other_step);
    else
        last[pixel] = final_step;
    if constexpr (dual)
        output[pixel * stride + 4] = other;
    else if constexpr (packed_depth)
        output[pixel * stride + 4] = z;
    else if constexpr (with_depth)
        depth_sum[pixel] = z;
}

__device__ void add_warp(float* cell, float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    if ((threadIdx.x & 31) == 0 && value != 0)
        atomicAdd(cell, value);
}

// One reduced channel per lane. N must be a power of two.
template <int N>
__device__ float warp_channels(float (&values)[N], int lane) {
    #pragma unroll
    for (int bit = N / 2; bit; bit >>= 1) {
        #pragma unroll
        for (int k = 0; k < bit; ++k) {
            const float keep = lane & bit ? values[k + bit] : values[k];
            const float send = lane & bit ? values[k] : values[k + bit];
            values[k] = keep + __shfl_xor_sync(0xffffffff, send, bit);
        }
    }
    float sum = values[0];
    #pragma unroll
    for (int d = N; d < 32; d *= 2)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    return sum;
}

template <bool analytic, bool packed_depth = false, bool layered = false, bool dual = false>
__global__ void backward_kernel(const float* splats, const int* ids, const int* offsets,
                                const float* state, const int* last, const float* output_grad,
                                float* output, float* score, int* observed, int width, int height, int columns,
                                int tile, float minimum_a) {
    static_assert(!packed_depth || (layered && !analytic));
    static_assert(!dual || (!analytic && !packed_depth && !layered));
    constexpr int stride = packed_depth || dual ? 5 : 4;
    const int index = blockIdx.x;
    int x, y;
    const int local = pixel_index<layered>(width, height, columns, tile, x, y);
    // Padded lanes must still participate in each warp reduction.
    const int pixel = local >= 0 ? local : 0;
    const int2 ends = dual ? reinterpret_cast<const int2*>(last)[pixel] : make_int2(last[pixel], -1);
    const int end = local >= 0 ? max(ends.x, ends.y) : -1;
    const float* v = output_grad + pixel * stride;
    // Rows of five floats need not be aligned for a float4 load.
    const float4 grad = packed_depth || dual ? make_float4(v[0], v[1], v[2], v[3])
                                     : reinterpret_cast<const float4*>(output_grad)[pixel];
    float t = state[pixel * stride + 3];
    float suffix = grad.w;
    float other = dual ? state[pixel * stride + 4] : 0;
    float other_suffix = dual ? v[4] : 0;
    const int start = offsets[index];
    int warp_end = end;
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        warp_end = max(warp_end, __shfl_xor_sync(0xffffffff, warp_end, offset));
    for (int j = warp_end; j >= 0; --j) {
        const bool active = j <= end;
        const int id = ids[start + j];
        const float* s = splats + channels * id;
        float derivatives[channels] = {};
        bool contributes = false;
        if (active) {
            const float dx = s[0] - x, dy = s[1] - y;
            const float xx = s[2], xy = s[3], yy = s[4];
            const float sx = analytic ? s[5] : 0.f, sy = analytic ? s[6] : 0.f;
            auto f = footprint<analytic, false>(dx, dy, xx, xy, yy, sx, sy, minimum_a);
            const float raw = s[7] * f.value;
            if (raw >= cutoff) {
                contributes = true;
                const float alpha = fminf(raw, max_alpha);
                float value = fmaf(grad.x, s[8], fmaf(grad.y, s[9], grad.z * s[10]));
                float d_alpha, w;
                if constexpr (dual) {
                    const auto a = split_alpha(s, dx, dy, alpha);
                    const bool live = j <= ends.x, live_other = j <= ends.y;
                    const float plus = live ? a.plus : 0.f, minus = live_other ? a.minus : 0.f;
                    t /= 1 - plus;
                    other /= 1 - minus;
                    w = .5f * (t * plus + other * minus);
                    const float dp = live ? .5f * value - suffix : 0.f;
                    const float dm = live_other ? .5f * value - other_suffix : 0.f;
                    const float gp = t * dp, gm = other * dm;
                    suffix = fmaf(plus, dp, suffix);
                    other_suffix = fmaf(minus, dm, other_suffix);
                    const float slope = float(alpha < max_alpha*.5f) - float(alpha > max_alpha*.5f);
                    d_alpha = (gp + gm) + slope * a.q * (gp - gm);
                    const float dq = fabsf(a.dot) <= 1 ? a.radius * (gp - gm) : 0;
                    derivatives[5] = -dx * dq;
                    derivatives[6] = -dy * dq;
                    derivatives[0] = -s[5] * dq;
                    derivatives[1] = -s[6] * dq;
                } else {
                    t /= 1 - alpha;
                    w = t * alpha;
                    if constexpr (packed_depth) {
                        // z contributes to every preceding opacity through the suffix.
                        value = fmaf(v[4], s[5], value);
                        derivatives[5] = v[4] * t * alpha;
                    }
                    const float delta = value - suffix;
                    d_alpha = t * delta;
                    suffix = fmaf(alpha, delta, suffix);
                }

                derivatives[8] = dual ? grad.x * w : grad.x * t * alpha;
                derivatives[9] = dual ? grad.y * w : grad.y * t * alpha;
                derivatives[10] = dual ? grad.z * w : grad.z * t * alpha;
                if (raw <= max_alpha) {
                    if constexpr (analytic)
                        f = footprint<true, true>(dx, dy, xx, xy, yy, sx, sy, minimum_a);
                    derivatives[7] = d_alpha * f.value;
                    const float d_kernel = d_alpha * s[7];
                    const float mx = dx * f.value + sx * f.first;
                    const float my = dy * f.value + sy * f.first;
                    derivatives[0] -= d_kernel * (xx * mx + xy * my);
                    derivatives[1] -= d_kernel * (xy * mx + yy * my);
                    derivatives[2] = -0.5f * d_kernel * (dx * (mx + sx * f.first) + sx * sx * f.second);
                    derivatives[3] = -d_kernel * (dx * my + dy * sx * f.first + sx * sy * f.second);
                    derivatives[4] = -0.5f * d_kernel * (dy * (my + sy * f.first) + sy * sy * f.second);
                    if constexpr (analytic) {
                        const float vx = dx * f.first + sx * f.second;
                        const float vy = dy * f.first + sy * f.second;
                        derivatives[5] = -d_kernel * (xx * vx + xy * vy);
                        derivatives[6] = -d_kernel * (xy * vx + yy * vy);
                    }
                }
            }
        }
        if (!__any_sync(0xffffffff, contributes))
            continue;
        // Reduce eight partials across a warp. Each butterfly exchanges
        // the half of the channels that belongs to the opposite lane.
        const int lane = threadIdx.x & 31;
        float sums[8] = {derivatives[0], derivatives[1], derivatives[2], derivatives[3],
                         derivatives[4], derivatives[7], derivatives[8], derivatives[9]};
        const float sum = warp_channels(sums, lane);
        float* out = output + channels * id;
        if (lane < 8 && sum != 0)
            atomicAdd(out + (lane < 5 ? lane : lane + 2), sum);
        if constexpr (dual) {
            float tail[4] = {derivatives[5], derivatives[6], derivatives[10], 0.f};
            const float remainder = warp_channels(tail, lane);
            if (lane < 3 && remainder != 0)
                atomicAdd(out + (lane < 2 ? lane + 5 : 10), remainder);
        } else {
            add_warp(out + 10, derivatives[10]);
            if constexpr (analytic || packed_depth)
                add_warp(out + 5, derivatives[5]);
            if constexpr (analytic)
                add_warp(out + 6, derivatives[6]);
        }
        if (score != nullptr)
            add_warp(score + id, derivatives[7] * derivatives[7]);
        if (observed != nullptr && (threadIdx.x & 31) == 0)
            atomicExch(observed + id, 1);
    }
}
template <bool analytic>
__device__ void alpha_gradient(const float* s, float dx, float dy, float minimum_a,
                               float raw, float* derivative) {
    if (raw > max_alpha)
        return;
    const float xx = s[2], xy = s[3], yy = s[4], sx = s[5], sy = s[6];
    const Footprint f = footprint<analytic, true>(dx, dy, xx, xy, yy, sx, sy, minimum_a);
    const float mx = dx * f.value + sx * f.first;
    const float my = dy * f.value + sy * f.first;
    derivative[0] = -s[7] * (xx * mx + xy * my);
    derivative[1] = -s[7] * (xy * mx + yy * my);
    derivative[2] = -0.5f * s[7] * (dx * (mx + sx * f.first) + sx * sx * f.second);
    derivative[3] = -s[7] * (dx * my + dy * sx * f.first + sx * sy * f.second);
    derivative[4] = -0.5f * s[7] * (dy * (my + sy * f.first) + sy * sy * f.second);
    const float vx = dx * f.first + sx * f.second;
    const float vy = dy * f.first + sy * f.second;
    derivative[5] = -s[7] * (xx * vx + xy * vy);
    derivative[6] = -s[7] * (xy * vx + yy * vy);
    derivative[7] = f.value;
}

template <bool analytic>
__global__ void jvp_kernel(const float* splats, const float* direction, const int* ids,
                           const int* offsets, float* output, int width, int height,
                           int columns, int tile, float minimum_a) {
    const int index = blockIdx.x;
    const int x = tile * (index % columns) + threadIdx.x % tile;
    const int y = tile * (index / columns) + threadIdx.x / tile;
    if (x >= width || y >= height)
        return;
    float t = 1.f, dt = 0.f;
    float3 value = {0, 0, 0};
    const int start = offsets[index];
    const int count = offsets[index + 1] - start;
    for (int j = 0; j < count && t >= min_transmission; ++j) {
        const int id = ids[start + j];
        const float* s = splats + channels * id;
        const float* v = direction + channels * id;
        const float dx = s[0] - x, dy = s[1] - y;
        const auto f = footprint<analytic, false>(dx, dy, s[2], s[3], s[4], s[5], s[6], minimum_a);
        const float raw = s[7] * f.value;
        if (raw < cutoff)
            continue;
        const float alpha = fminf(raw, max_alpha);
        float partials[8] = {};
        alpha_gradient<analytic>(s, dx, dy, minimum_a, raw, partials);
        float da = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            da = fmaf(partials[k], v[k], da);
        const float w = t * alpha;
        const float dw = fmaf(t, da, dt * alpha);
        value.x += dw * s[8] + w * v[8];
        value.y += dw * s[9] + w * v[9];
        value.z += dw * s[10] + w * v[10];
        dt = fmaf(-t, da, dt * (1 - alpha));
        t *= 1 - alpha;
    }
    reinterpret_cast<float3*>(output)[y * width + x] = value;
}

constexpr int map_channels = 13;

// Accumulate each Gaussian's exact world-parameter diagonal. HOLD J per
// splat in projected coordinates and apply the compositing chain per pixel.
template <bool analytic>
__global__ void diagonal_kernel(const float* splats, const float* projection_jacobian,
                                 const int* ids, const int* offsets, const float* state,
                                 const int* last, const float* weights, float* out,
                                 int width, int height, int columns, int tile,
                                 float minimum_a) {
    const int index = blockIdx.x;
    const int x = tile * (index % columns) + threadIdx.x % tile;
    const int y = tile * (index / columns) + threadIdx.x / tile;
    const bool inside = x < width && y < height;
    const int pixel = inside ? y * width + x : 0;
    const int end = inside ? last[pixel] : -1;
    const float3 w = reinterpret_cast<const float3*>(weights)[pixel];
    float t = state[pixel * 4 + 3];
    float sr = 0, sg = 0, sb = 0;
    const int start = offsets[index];
    const int count = offsets[index + 1] - start;
    for (int j = count - 1; j >= 0; --j) {
        const bool active = j <= end;
        if (!__any_sync(0xffffffff, active))
            continue;
        const int id = ids[start + j];
        const float* s = splats + channels * id;
        const float* jac = projection_jacobian + channels * map_channels * id;
        float partials[8] = {};
        float r = 0, g = 0, b = 0, color_scale = 0;
        if (active) {
            const float dx = s[0] - x, dy = s[1] - y;
            const auto f = footprint<analytic, false>(dx, dy, s[2], s[3], s[4], s[5], s[6], minimum_a);
            const float raw = s[7] * f.value;
            if (raw >= cutoff) {
                const float alpha = fminf(raw, max_alpha);
                const float stay = 1 - alpha;
                t /= stay;
                alpha_gradient<analytic>(s, dx, dy, minimum_a, raw, partials);
                r = t * (s[8] - sr);
                g = t * (s[9] - sg);
                b = t * (s[10] - sb);
                color_scale = t * alpha;
                sr = fmaf(stay, sr, alpha * s[8]);
                sg = fmaf(stay, sg, alpha * s[9]);
                sb = fmaf(stay, sb, alpha * s[10]);
            }
        }
        if (!__any_sync(0xffffffff, color_scale > 0))
            continue;
        #pragma unroll
        for (int p = 0; p < map_channels; ++p) {
            float a = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                a = fmaf(partials[k], jac[k * map_channels + p], a);
            const float dr = fmaf(r, a, color_scale * jac[8 * map_channels + p]);
            const float dg = fmaf(g, a, color_scale * jac[9 * map_channels + p]);
            const float db = fmaf(b, a, color_scale * jac[10 * map_channels + p]);
            add_warp(out + id * map_channels + p, w.x * dr * dr + w.y * dg * dg + w.z * db * db);
        }
    }
}
// Reuse the common depth-sorted tile list. Sum per-sample RGB derivatives
// for a splat and pixel before squaring them for the normal equation.
template <bool shared_state>
__global__ void sampled_diagonal_kernel(const float* splats, const float* projection_jacobian,
                                        const int* ids, const int* offsets, const float4* state,
                                        const int* last, const float3* weights, const float* times,
                                        float* out, float4* scratch, int samples, int width,
                                        int height, int columns, int tile) {
    extern __shared__ float4 local[];
    const int index = blockIdx.x;
    const int x = tile * (index % columns) + threadIdx.x % tile;
    const int y = tile * (index / columns) + threadIdx.x / tile;
    const bool inside = x < width && y < height;
    const int pixel = inside ? y * width + x : 0;
    const int pixels = width * height;
    const int stride = shared_state ? blockDim.x : pixels;
    float4* tails = shared_state ? local + threadIdx.x : scratch + pixel;
    const float3 w = weights[pixel];
    const float inverse_samples = 1.f / samples;
    int end = -1;
    if (inside) {
        for (int s = 0; s < samples; ++s) {
            const int64_t i = static_cast<int64_t>(s) * pixels + pixel;
            tails[static_cast<int64_t>(s) * stride] = make_float4(0, 0, 0, state[i].w);
            end = max(end, last[i]);
        }
    }
    const int start = offsets[index];
    for (int j = offsets[index + 1] - start - 1; j >= 0; --j) {
        const bool active = j <= end;
        if (!__any_sync(0xffffffff, active))
            continue;
        const int id = ids[start + j];
        const float* p = splats + channels * id;
        float3 color_gradient[8] = {};
        float color_scale = 0;
        if (active) {
            for (int s = 0; s < samples; ++s) {
                if (j > last[static_cast<int64_t>(s) * pixels + pixel])
                    continue;
                const float time = times[s];
                const float dx = __fadd_rn(p[0], time * p[5]) - x;
                const float dy = __fadd_rn(p[1], time * p[6]) - y;
                const auto f = footprint<false, false>(dx, dy, p[2], p[3], p[4], 0, 0, 0);
                const float raw = p[7] * f.value;
                if (raw < cutoff)
                    continue;
                const float alpha = fminf(raw, max_alpha), stay = 1 - alpha;
                float4& tail = tails[static_cast<int64_t>(s) * stride];
                tail.w /= stay;
                const float r = tail.w * (p[8] - tail.x), g = tail.w * (p[9] - tail.y);
                const float b = tail.w * (p[10] - tail.z);
                float partials[8] = {};
                alpha_gradient<false>(p, dx, dy, 0, raw, partials);
                partials[5] = time * partials[0];
                partials[6] = time * partials[1];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    color_gradient[k].x = fmaf(r, partials[k], color_gradient[k].x);
                    color_gradient[k].y = fmaf(g, partials[k], color_gradient[k].y);
                    color_gradient[k].z = fmaf(b, partials[k], color_gradient[k].z);
                }
                color_scale += tail.w * alpha;
                tail.x = fmaf(stay, tail.x, alpha * p[8]);
                tail.y = fmaf(stay, tail.y, alpha * p[9]);
                tail.z = fmaf(stay, tail.z, alpha * p[10]);
            }
        }
        if (!__any_sync(0xffffffff, color_scale > 0))
            continue;
        const float* jac = projection_jacobian + channels * map_channels * id;
        #pragma unroll
        for (int n = 0; n < map_channels; ++n) {
            float r = color_scale * jac[8 * map_channels + n];
            float g = color_scale * jac[9 * map_channels + n];
            float b = color_scale * jac[10 * map_channels + n];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float a = jac[k * map_channels + n];
                r = fmaf(color_gradient[k].x, a, r);
                g = fmaf(color_gradient[k].y, a, g);
                b = fmaf(color_gradient[k].z, a, b);
            }
            add_warp(out + id * map_channels + n, (w.x * r * r + w.y * g * g + w.z * b * b)
                     * inverse_samples * inverse_samples);
        }
    }
}

// The four online taps share a conic and peak. Slots 5:7 hold the regressed
// displacement over one shutter, relative to the exposure centroid in 0:2.
struct Tap {
    float time, u, v, kernel, raw;
};

__device__ __forceinline__ Tap sample_tap(const float* s, float dx, float dy, int k) {
    const float time = (k + .5f)*.25f - .5f;
    const float u = fmaf(time, s[5], dx), v = fmaf(time, s[6], dy);
    const float q = fmaf(u, fmaf(s[2], u, 2.f*s[3]*v), s[4]*v*v);
    const float kernel = __expf(-.5f*q);
    return {time, u, v, kernel, q >= 0 ? s[7]*kernel : 0.f};
}

__global__ void taps_forward_kernel(const float* packed, const int* ids, const int* offsets,
                                    float* state, int* last, int h, int w) {
    int x, y;
    const int p = pixel_index<false>(w, h, (w + 7) / 8, shutter_tile, x, y);
    if (p < 0) return;
    float t[4] = {1, 1, 1, 1}, rgb[3] = {};
    int end[4] = {-1, -1, -1, -1};
    const int start = offsets[blockIdx.x], count = offsets[blockIdx.x + 1] - start;
    for (int j = 0; j < count; ++j) {
        const float* s = packed + channels * ids[start+j];
        const float dx = s[0]-x, dy = s[1]-y;
        float weight = 0;
        bool live = false;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float raw = sample_tap(s, dx, dy, k).raw;
            const float a = raw >= cutoff && t[k] >= min_transmission ? fminf(raw, max_alpha) : 0.f;
            weight = fmaf(t[k], a, weight);
            t[k] *= 1.f-a;
            if (a > 0) end[k] = j;
            live |= t[k] >= min_transmission;
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            rgb[c] = fmaf(weight, s[8+c], rgb[c]);
        if (!live) break;
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        state[7*p+c] = .25f*rgb[c];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        state[7*p+3+k] = t[k];
        last[4*p+k] = end[k];
    }
}

__global__ void taps_backward_kernel(const float* packed, const int* ids, const int* offsets,
                                     const float* state, const int* last, const float* grad,
                                     float* out, int h, int w) {
    int x, y;
    const int local = pixel_index<false>(w, h, (w + 7) / 8, shutter_tile, x, y);
    const int p = max(0, local), lane = threadIdx.x & 31;
    const float* g = grad + 7*p;
    float t[4], suffix[4];
    int end[4], top = -1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        t[k] = state[7*p+3+k];
        suffix[k] = g[3+k];
        end[k] = local < 0 ? -1 : last[4*p+k];
        top = max(top, end[k]);
    }
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        top = max(top, __shfl_xor_sync(0xffffffff, top, bit));
    const int start = offsets[blockIdx.x];
    for (int j = top; j >= 0; --j) {
        const int index = channels * ids[start+j];
        const float* s = packed + index;
        const float value = .25f*(g[0]*s[8] + g[1]*s[9] + g[2]*s[10]);
        const float dx = s[0]-x, dy = s[1]-y;
        float weight = 0, d[8] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const Tap f = sample_tap(s, dx, dy, k);
            if (j > end[k] || f.raw < cutoff) continue;
            const float a = fminf(f.raw, max_alpha);
            t[k] = __fdividef(t[k], 1.f-a);
            weight = fmaf(t[k], a, weight);
            const float delta = value-suffix[k];
            suffix[k] = fmaf(a, delta, suffix[k]);
            const float dpeak = f.raw <= max_alpha ? t[k]*delta*f.kernel : 0.f;
            const float dm = -dpeak*s[7];
            const float du = dm*fmaf(s[2], f.u, s[3]*f.v), dv = dm*fmaf(s[4], f.v, s[3]*f.u);
            d[0] += du;
            d[1] += dv;
            d[2] += .5f*dm*f.u*f.u;
            d[3] += dm*f.u*f.v;
            d[4] += .5f*dm*f.v*f.v;
            d[5] += f.time*du;
            d[6] += f.time*dv;
            d[7] += dpeak;
        }
        if (!__any_sync(0xffffffff, weight > 0)) continue;
        // Sum the four contributions locally before the two warp reductions.
        const float sum = warp_channels(d, lane);
        if (lane < 8 && sum != 0) atomicAdd(out + index + lane, sum);
        float color[4] = {weight*g[0]*.25f, weight*g[1]*.25f, weight*g[2]*.25f, 0};
        const float dc = warp_channels(color, lane);
        if (lane < 3 && dc != 0) atomicAdd(out + index + 8 + lane, dc);
    }
}

// Four independent footprints and one shared color per depth-sorted entry.
constexpr int interval_channels = 4 * 6 + 3;

__global__ void interval_forward_kernel(const float* packed, const int* ids, const int* offsets,
                                        float* state, int* last, int h, int w) {
    int x, y;
    const int p = pixel_index<false>(w, h, (w + 7) / 8, shutter_tile, x, y);
    if (p < 0) return;
    float t[4] = {1, 1, 1, 1}, rgb[3] = {};
    int end[4] = {-1, -1, -1, -1};
    const int start = offsets[blockIdx.x], count = offsets[blockIdx.x + 1] - start;
    for (int j = 0; j < count; ++j) {
        const float* row = packed + interval_channels * ids[start + j];
        float weight = 0;
        bool live = false;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (t[k] < min_transmission) continue;
            const float* s = row + 6*k;
            const auto f = footprint<false, false>(s[0]-x, s[1]-y, s[2], s[3], s[4], 0, 0, 0);
            const float raw = s[5] * f.value;
            if (raw >= cutoff) {
                const float a = fminf(raw, max_alpha);
                weight += t[k] * a;
                t[k] *= 1 - a;
                end[k] = j;
            }
            live |= t[k] >= min_transmission;
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c)
            rgb[c] = fmaf(.25f * weight, row[24+c], rgb[c]);
        if (!live) break;
    }
    #pragma unroll
    for (int c = 0; c < 3; ++c)
        state[7*p+c] = rgb[c];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        state[7*p+3+k] = t[k];
        last[4*p+k] = end[k];
    }
}

__global__ void interval_backward_kernel(const float* packed, const int* ids, const int* offsets,
                                         const float* state, const int* last, const float* grad,
                                         float* out, int h, int w) {
    int x, y;
    const int local = pixel_index<false>(w, h, (w + 7) / 8, shutter_tile, x, y);
    const int p = max(0, local), lane = threadIdx.x & 31;
    const float* g = grad + 7*p;
    float t[4], suffix[4];
    int end[4], top = -1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        t[k] = state[7*p+3+k];
        suffix[k] = g[3+k];
        end[k] = local < 0 ? -1 : last[4*p+k];
        top = max(top, end[k]);
    }
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        top = max(top, __shfl_xor_sync(0xffffffff, top, bit));
    const int start = offsets[blockIdx.x];
    for (int j = top; j >= 0; --j) {
        const int index = interval_channels * ids[start+j];
        const float* row = packed + index;
        const float value = .25f * (g[0]*row[24] + g[1]*row[25] + g[2]*row[26]);
        float weight = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float d[8] = {};
            if (j <= end[k]) {
                const float* s = row + 6*k;
                const float dx = s[0]-x, dy = s[1]-y;
                const auto f = footprint<false, false>(dx, dy, s[2], s[3], s[4], 0, 0, 0);
                const float raw = s[5] * f.value;
                if (raw >= cutoff) {
                    const float a = fminf(raw, max_alpha);
                    t[k] /= 1 - a;
                    weight += t[k] * a;
                    const float delta = value - suffix[k];
                    suffix[k] = fmaf(a, delta, suffix[k]);
                    if (raw <= max_alpha) {
                        const float da = t[k] * delta, q = -da * raw;
                        d[0] = q * (s[2]*dx + s[3]*dy);
                        d[1] = q * (s[3]*dx + s[4]*dy);
                        d[2] = .5f*q*dx*dx;
                        d[3] = q*dx*dy;
                        d[4] = .5f*q*dy*dy;
                        d[5] = da * f.value;
                    }
                }
            }
            if (__any_sync(0xffffffff, d[5] != 0)) {
                const float sum = warp_channels(d, lane);
                if (lane < 6 && sum != 0) atomicAdd(out + index + 6*k + lane, sum);
            }
        }
        if (__any_sync(0xffffffff, weight > 0)) {
            float color[4] = {.25f*weight*g[0], .25f*weight*g[1], .25f*weight*g[2], 0};
            const float sum = warp_channels(color, lane);
            if (lane < 3 && sum != 0) atomicAdd(out + index + 24 + lane, sum);
        }
    }
}

int shutter_layers(const at::Tensor& packed, const at::Tensor& ids, const at::Tensor& offsets,
                   int height, int width, int stride = channels) {
    TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && packed.scalar_type() == at::kFloat &&
                packed.dim() == 2 && packed.size(1) == stride && packed.numel() <= INT_MAX);
    for (const auto& t : {ids, offsets})
        TORCH_CHECK(t.device() == packed.device() && t.is_contiguous() && t.scalar_type() == at::kInt &&
                    t.dim() == 1 && t.numel() <= INT_MAX);
    const auto pixels = int64_t(height) * width;
    TORCH_CHECK(height > 0 && width > 0 && pixels <= INT_MAX / 5);
    const int tiles = ((height + shutter_tile - 1) / shutter_tile) * ((width + shutter_tile - 1) / shutter_tile);
    const int blocks = offsets.numel() - 1;
    TORCH_CHECK(blocks > 0 && blocks % tiles == 0 && blocks / tiles <= INT_MAX / 5 / pixels,
                "Expected one or more complete 8x8 tile grids");
    return blocks / tiles;
}

// Both four-interval renderers return RGB, four transmissions and four stopping indices.
template <int stride>
std::vector<at::Tensor> four_forward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, int h, int w) {
    TORCH_CHECK(shutter_layers(packed, ids, offsets, h, w, stride) == 1 && h*w <= INT_MAX/7);
    const c10::cuda::CUDAGuard guard(packed.device());
    auto state = at::empty({h, w, 7}, packed.options()), last = at::empty({h, w, 4}, offsets.options());
    const auto kernel = stride == channels ? taps_forward_kernel : interval_forward_kernel;
    kernel<<<offsets.numel()-1, shutter_tile*shutter_tile, 0, c10::cuda::getCurrentCUDAStream()>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        state.data_ptr<float>(), last.data_ptr<int>(), h, w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {state, last};
}

template <int stride>
at::Tensor four_backward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, at::Tensor state,
                         at::Tensor last, at::Tensor grad, int h, int w) {
    TORCH_CHECK(shutter_layers(packed, ids, offsets, h, w, stride) == 1 && h*w <= INT_MAX/7);
    for (const auto& t : {state, last, grad})
        TORCH_CHECK(t.device() == packed.device() && t.is_contiguous());
    TORCH_CHECK(state.sizes() == at::IntArrayRef({h, w, 7}) && grad.sizes() == state.sizes() &&
                last.sizes() == at::IntArrayRef({h, w, 4}));
    const c10::cuda::CUDAGuard guard(packed.device());
    auto out = at::zeros_like(packed);
    const auto kernel = stride == channels ? taps_backward_kernel : interval_backward_kernel;
    kernel<<<offsets.numel()-1, shutter_tile*shutter_tile, 0, c10::cuda::getCurrentCUDAStream()>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(), state.data_ptr<float>(),
        last.data_ptr<int>(), grad.data_ptr<float>(), out.data_ptr<float>(), h, w);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

} // namespace

std::vector<at::Tensor> taps_forward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, int h, int w) {
    return four_forward<channels>(packed, ids, offsets, h, w);
}

at::Tensor taps_backward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, at::Tensor state,
                         at::Tensor last, at::Tensor grad, int h, int w) {
    return four_backward<channels>(packed, ids, offsets, state, last, grad, h, w);
}

std::vector<at::Tensor> intervals_forward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, int h, int w) {
    return four_forward<interval_channels>(packed, ids, offsets, h, w);
}

at::Tensor intervals_backward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, at::Tensor state,
                              at::Tensor last, at::Tensor grad, int h, int w) {
    return four_backward<interval_channels>(packed, ids, offsets, state, last, grad, h, w);
}

std::vector<at::Tensor> visibility_forward(at::Tensor packed, at::Tensor ids, at::Tensor offsets,
                                          int height, int width) {
    TORCH_CHECK(shutter_layers(packed, ids, offsets, height, width) == 1);
    const c10::cuda::CUDAGuard guard(packed.device());
    auto state = at::empty({height, width, 5}, packed.options());
    auto last = at::empty({height, width}, offsets.options().dtype(at::kLong));
    constexpr int tile = shutter_tile;
    forward_kernel<false, false, false, true><<<offsets.numel() - 1, tile * tile, 0,
                                             c10::cuda::getCurrentCUDAStream()>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        state.data_ptr<float>(), reinterpret_cast<int*>(last.data_ptr<int64_t>()), nullptr, nullptr,
        width, height, (width + tile - 1) / tile, tile, 0.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {state, last};
}

at::Tensor visibility_backward(at::Tensor packed, at::Tensor ids, at::Tensor offsets, at::Tensor state,
                               at::Tensor last, at::Tensor grad, int height, int width) {
    TORCH_CHECK(shutter_layers(packed, ids, offsets, height, width) == 1);
    for (const auto& t : {state, last, grad})
        TORCH_CHECK(t.device() == packed.device() && t.is_contiguous());
    TORCH_CHECK(state.sizes() == at::IntArrayRef({height, width, 5}) &&
                grad.sizes() == state.sizes() && last.sizes() == at::IntArrayRef({height, width}));
    const c10::cuda::CUDAGuard guard(packed.device());
    auto out = at::zeros_like(packed);
    constexpr int tile = shutter_tile;
    backward_kernel<false, false, false, true><<<offsets.numel() - 1, tile * tile, 0,
                                              c10::cuda::getCurrentCUDAStream()>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(), state.data_ptr<float>(),
        reinterpret_cast<const int*>(last.data_ptr<int64_t>()), grad.data_ptr<float>(),
        out.data_ptr<float>(), nullptr, nullptr,
        width, height, (width + tile - 1) / tile, tile, 0.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<at::Tensor> shutter_forward(at::Tensor packed, at::Tensor ids, at::Tensor offsets,
                                        int height, int width, bool with_depth) {
    const int layers = shutter_layers(packed, ids, offsets, height, width);
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    auto state = at::empty({layers, height, width, with_depth ? 5 : 4}, packed.options());
    auto last = at::empty({layers, height, width}, offsets.options());
    constexpr int tile = shutter_tile;
    const auto kernel = with_depth ? forward_kernel<false, true, true> : forward_kernel<false, false, true>;
    kernel<<<offsets.numel() - 1, tile * tile, 0, stream>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        state.data_ptr<float>(), last.data_ptr<int>(), nullptr, nullptr,
        width, height, (width + tile - 1) / tile, tile, 0.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {state, last};
}

at::Tensor shutter_backward(at::Tensor packed, at::Tensor ids, at::Tensor offsets,
                            at::Tensor state, at::Tensor last, at::Tensor grad, at::Tensor score,
                            at::Tensor observed, int height, int width) {
    const int layers = shutter_layers(packed, ids, offsets, height, width);
    for (const auto& t : {state, last, grad, score, observed})
        TORCH_CHECK(t.device() == packed.device() && t.is_contiguous());
    const bool with_depth = state.size(-1) == 5;
    TORCH_CHECK(state.sizes() == at::IntArrayRef({layers, height, width, with_depth ? 5 : 4}) &&
                grad.sizes() == state.sizes() &&
                last.sizes() == at::IntArrayRef({layers, height, width}));
    TORCH_CHECK((!score.numel() || score.numel() == packed.size(0)) &&
                (!observed.numel() || observed.numel() == packed.size(0)));
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    auto out = at::zeros_like(packed);
    constexpr int tile = shutter_tile;
    const auto kernel = with_depth ? backward_kernel<false, true, true> : backward_kernel<false, false, true>;
    kernel<<<offsets.numel() - 1, tile * tile, 0, stream>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(), state.data_ptr<float>(),
        last.data_ptr<int>(), grad.data_ptr<float>(), out.data_ptr<float>(),
        score.numel() ? score.data_ptr<float>() : nullptr, observed.numel() ? observed.data_ptr<int>() : nullptr,
        width, height, (width + tile - 1) / tile, tile, 0.f);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<at::Tensor> raster_forward(at::Tensor packed, at::Tensor ids, at::Tensor offsets,
        int height, int width, int tile, float minimum_a, bool analytic, std::optional<at::Tensor> depths) {
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    auto out = at::empty({height, width, 4}, packed.options());
    auto last = at::empty({height, width}, offsets.options());
    const int columns = (width + tile - 1) / tile;
    const bool with_depth = depths.has_value();
    at::Tensor depth_sum;
    if (with_depth)
        depth_sum = at::empty({height, width}, packed.options());
    const auto kernel = with_depth
        ? (analytic ? forward_kernel<true, true> : forward_kernel<false, true>)
        : (analytic ? forward_kernel<true, false> : forward_kernel<false, false>);
    kernel<<<offsets.numel() - 1, tile * tile, 0, stream>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        out.data_ptr<float>(), last.data_ptr<int>(),
        with_depth ? depths->data_ptr<float>() : nullptr, with_depth ? depth_sum.data_ptr<float>() : nullptr,
        width, height, columns, tile, minimum_a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (with_depth)
        return {out, last, depth_sum};
    return {out, last};
}

at::Tensor raster_backward(at::Tensor packed, at::Tensor ids, at::Tensor offsets,
        at::Tensor state, at::Tensor last, at::Tensor output_grad, at::Tensor score,
        int height, int width, int tile, float minimum_a, bool analytic, std::optional<at::Tensor> observed) {
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    auto out = at::zeros_like(packed);
    const int columns = (width + tile - 1) / tile;
    const auto kernel = analytic ? backward_kernel<true> : backward_kernel<false>;
    kernel<<<offsets.numel() - 1, tile * tile, 0, stream>>>(
        packed.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(), state.data_ptr<float>(),
        last.data_ptr<int>(), output_grad.data_ptr<float>(), out.data_ptr<float>(),
        score.numel() ? score.data_ptr<float>() : nullptr,
        observed ? observed->data_ptr<int>() : nullptr,
        width, height, columns, tile, minimum_a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor raster_jvp(at::Tensor packed, at::Tensor tangent, at::Tensor ids, at::Tensor offsets,
                      int height, int width, int tile, float minimum_a, bool analytic) {
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    auto output = at::empty({height, width, 3}, packed.options());
    const auto kernel = analytic ? jvp_kernel<true> : jvp_kernel<false>;
    kernel<<<offsets.numel() - 1, tile * tile, 0, stream>>>(
        packed.data_ptr<float>(), tangent.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        output.data_ptr<float>(), width, height, (width + tile - 1) / tile, tile, minimum_a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

at::Tensor raster_diagonal(at::Tensor packed, at::Tensor jacobian, at::Tensor ids, at::Tensor offsets,
        at::Tensor state, at::Tensor last, at::Tensor weights,
        int height, int width, int tile, float minimum_a, bool analytic) {
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    auto output = at::zeros({packed.size(0), map_channels}, packed.options());
    const auto kernel = analytic ? diagonal_kernel<true> : diagonal_kernel<false>;
    kernel<<<offsets.numel() - 1, tile * tile, 0, stream>>>(
        packed.data_ptr<float>(), jacobian.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        state.data_ptr<float>(), last.data_ptr<int>(), weights.data_ptr<float>(), output.data_ptr<float>(),
        width, height, (width + tile - 1) / tile, tile, minimum_a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

at::Tensor raster_sampled_diagonal(at::Tensor packed, at::Tensor jacobian, at::Tensor ids, at::Tensor offsets,
        at::Tensor state, at::Tensor last, at::Tensor weights, at::Tensor times, int height, int width, int tile) {
    const c10::cuda::CUDAGuard guard(packed.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(packed.get_device());
    const int samples = times.numel();
    TORCH_CHECK(samples >= 2 && state.size(0) == samples && last.size(0) == samples);
    const size_t bytes = static_cast<size_t>(tile) * tile * samples * sizeof(float4);
    const bool use_shared = bytes <= 32 * 1024;
    auto output = at::zeros({packed.size(0), map_channels}, packed.options());
    auto scratch = use_shared ? at::Tensor() : at::empty_like(state);
    const auto kernel = use_shared ? sampled_diagonal_kernel<true> : sampled_diagonal_kernel<false>;
    kernel<<<offsets.numel() - 1, tile * tile, use_shared ? bytes : 0, stream>>>(
        packed.data_ptr<float>(), jacobian.data_ptr<float>(), ids.data_ptr<int>(), offsets.data_ptr<int>(),
        reinterpret_cast<const float4*>(state.data_ptr<float>()), last.data_ptr<int>(),
        reinterpret_cast<const float3*>(weights.data_ptr<float>()), times.data_ptr<float>(),
        output.data_ptr<float>(), use_shared ? nullptr : reinterpret_cast<float4*>(scratch.data_ptr<float>()),
        samples, width, height, (width + tile - 1) / tile, tile);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
