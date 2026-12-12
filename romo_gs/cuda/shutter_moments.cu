// Match the four adjacent shutter segments with one ellipse per Gaussian.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>
#include <type_traits>

namespace {
constexpr int threads = 128;
constexpr float near_z = .02f, det_floor = 1e-8f, aa_floor = 2.5e-5f;

// Packed symmetric matrices store the off-diagonal entry only once.
struct Vec { float x, y; };
struct Sym { float x, b, y; };
__device__ Vec operator+(Vec u, Vec v) { return {u.x + v.x, u.y + v.y}; }
__device__ Vec operator-(Vec u, Vec v) { return {u.x - v.x, u.y - v.y}; }
__device__ Vec operator*(float s, Vec v) { return {s * v.x, s * v.y}; }
__device__ Sym operator+(Sym a, Sym b) { return {a.x + b.x, a.b + b.b, a.y + b.y}; }
__device__ Sym operator-(Sym a, Sym b) { return {a.x - b.x, a.b - b.b, a.y - b.y}; }
__device__ Sym operator*(float s, Sym a) { return {s * a.x, s * a.b, s * a.y}; }
__device__ float dot(Sym a, Sym b) { return a.x*b.x + a.b*b.b + a.y*b.y; }
__device__ Sym outer(Vec v) { return {v.x*v.x, v.x*v.y, v.y*v.y}; }
__device__ Vec outer_vjp(Sym g, Vec v) { return {2*g.x*v.x + g.b*v.y, 2*g.y*v.y + g.b*v.x}; }
__device__ float det(Sym s) { return __fmul_rn(s.x, s.y) - __fmul_rn(s.b, s.b); }
__device__ Sym det_grad(Sym s) { return {s.y, -2*s.b, s.x}; }
__device__ Sym adj(Sym s) { return {s.y, -s.b, s.x}; }
__device__ Sym unblur(Sym s) { return {s.x - .3f, s.b, s.y - .3f}; }

struct Nodes { Vec* p; float* z; Sym* cov; };
struct Ellipse { Vec* xy; float* depth; Sym* spread; Sym* conic; float* gain; };

// A moving ellipse shares a conic and peak across four shutter midpoints.
// The center variance of {-3/8, -1/8, 1/8, 3/8} is 5/64.
constexpr float tap_variance = 5.f / 64;
struct Packed {
    Vec* xy;
    float* depth;
    Sym* spread;
    Vec* speed;
    Sym* bound;
    float* rows;
    const float* logits;
    const float* color;
};
struct PackedGrad {
    const float* rows;
    const float* grad;
    const float* logits;
    const float* color;
    float* dlogits;
    float* dcolor;
};

__device__ int intervals(const bool* valid) {
    int mask = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        mask |= (valid[k] & valid[k+1]) << k;
    return mask;
}

template <typename Output>
__global__ void forward(int n, Nodes a, const bool* valid, Output out, Sym* base) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int mask = intervals(valid + 5*i), count = __popc(mask);
    float w = 1.f / max(count, 1);
    Vec xy = {};
    float depth = 0;
    Sym s = {}, motion = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (!(mask & (1 << k))) continue;
        int j = 5*i + k;
        float l = fmaxf(a.z[j], near_z), r = fmaxf(a.z[j+1], near_z);
        float t = r / (l + r);
        Sym u = a.cov[j], v = a.cov[j+1];
        Sym lerp = t < .5f ? u + t*(v-u) : v - (1-t)*(v-u);
        s = s + w*lerp;
        xy = xy + (.5f*w)*(a.p[j] + a.p[j+1]);
        depth += (.5f*w)*(l + r);
    }
    Vec speed = {};
    if constexpr (std::is_same_v<Output, Packed>) {
        // Least-squares slope of the piecewise linear path over unit time.
        // For a clipped path retain the pooled ellipse without a time split.
        if (count == 4) {
            const Vec* p = a.p + 5*i;
            speed = .625f*(p[4]-p[0]) + .75f*(p[3]-p[1]);
            // Var(p) - 5/64 vv^T = Var(p - vt) + vv^T/192.
            // Accumulate PSD terms directly for long diagonal trajectories.
            motion = (1.f/192)*outer(speed);
        }
    }
    // Center first to avoid cancellation for small motions far from the origin.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (!(mask & (1 << k))) continue;
        int j = 5*i + k;
        Vec u = a.p[j], v = a.p[j+1];
        Vec mid = .5f*(u+v) - xy, delta = v-u;
        if constexpr (std::is_same_v<Output, Packed>) {
            mid = mid - (.25f*k - .375f)*speed;
            delta = delta - .25f*speed;
        }
        motion = motion + w*(outer(mid) + (1.f/12)*outer(delta));
    }
    Sym spread = s + motion;
    float d = fmaxf(det(spread), det_floor), b = fmaxf(det(s), det_floor);
    float aa = sqrtf(fmaxf(det(unblur(s)) / b, aa_floor));
    const Sym c = (1.f/d)*adj(spread);
    const float gain = (.25f*count)*aa*sqrtf(b/d);
    out.xy[i] = xy;
    out.spread[i] = spread;
    base[i] = s;
    if constexpr (std::is_same_v<Output, Packed>) {
        const float peak = gain / (1.f + __expf(-out.logits[i]));
        const float r2 = fmaxf(.01f, 2.f*__logf(fmaxf(1.f, 255.f*peak)));
        out.depth[i] = peak >= 1.f/255.f ? depth : 0.f;
        out.speed[i] = speed;
        out.bound[i] = fminf(1.f, r2*(1.f/12.25f))*spread;
        float* row = out.rows + 11*i;
        row[0] = xy.x; row[1] = xy.y;
        row[2] = c.x; row[3] = c.b; row[4] = c.y;
        row[5] = speed.x; row[6] = speed.y;
        row[7] = peak;
#pragma unroll
        for (int k = 0; k < 3; ++k)
            row[8+k] = fmaxf(0.f, out.color[3*i+k]);
    } else {
        out.depth[i] = depth;
        out.conic[i] = c;
        out.gain[i] = gain;
    }
}

template <typename Gradient>
__global__ void backward(int n, Nodes a, const bool* valid, const Vec* xy, const Sym* spread,
                         const Sym* base, Gradient g, Nodes grad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int mask = intervals(valid + 5*i), count = __popc(mask);
    float w = 1.f / max(count, 1);
    Sym s = base[i], h = spread[i], original = unblur(s);
    float d = fmaxf(det(h), det_floor), b = fmaxf(det(s), det_floor), o = det(original);
    float ratio = o / b;
    Vec dxy = {}, dspeed = {};
    Sym gc, dh;
    float half_gain, dd = 0;
    if constexpr (std::is_same_v<Gradient, PackedGrad>) {
        const float* row = g.rows + 11*i;
        const float* dr = g.grad + 11*i;
        dxy = {dr[0], dr[1]};
        gc = {dr[2], dr[3], dr[4]};
        dh = (1.f/d)*adj(gc);
        half_gain = .5f * dr[7] * row[7];
        const float opacity = 1.f / (1.f + __expf(-g.logits[i]));
        g.dlogits[i] = 2.f*half_gain*(1.f-opacity);
#pragma unroll
        for (int k = 0; k < 3; ++k)
            g.dcolor[3*i+k] = g.color[3*i+k] >= 0 ? dr[8+k] : 0.f;
    } else {
        dxy = g.xy ? g.xy[i] : Vec{};
        dd = g.depth ? .5f*g.depth[i] : 0;
        half_gain = g.gain ? (.125f*count)*g.gain[i]*sqrtf(fmaxf(ratio, aa_floor))*sqrtf(b/d) : 0;
        gc = g.conic ? g.conic[i] : Sym{};
        dh = (g.spread ? g.spread[i] : Sym{}) + (1.f/d)*adj(gc);
    }
    if (det(h) >= det_floor)
        dh = dh - ((dot(gc, (1.f/d)*adj(h)) + half_gain)/d)*det_grad(h);
    // The base determinant cancels between AA and mass compensation unless AA is clamped.
    Sym ds = dh;
    if (ratio >= aa_floor)
        ds = ds + (half_gain/o)*det_grad(original);
    else if (det(s) >= det_floor)
        ds = ds + (half_gain/b)*det_grad(s);

    // Include the adjoint of the mean in the centered second moment even
    // when the centered offsets do not sum to exactly zero in float32.
    Vec offsets[4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (!(mask & (1 << k))) continue;
        int j = 5*i + k;
        offsets[k] = outer_vjp(dh, .5f*(a.p[j]+a.p[j+1]) - xy[i]);
        dxy = dxy - w*offsets[k];
    }
    Vec dp[5] = {};
    Sym dc[5] = {};
    float dz[5] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (!(mask & (1 << k))) continue;
        int j = 5*i + k;
        Vec mid = (.5f*w)*(dxy + offsets[k]);
        Vec chord = (w/12)*outer_vjp(dh, a.p[j+1]-a.p[j]);
        dp[k] = dp[k] + (mid - chord);
        dp[k+1] = mid + chord;
        float l = fmaxf(a.z[j], near_z), r = fmaxf(a.z[j+1], near_z);
        float t = r / (l+r);
        float dt = dot(ds, a.cov[j+1]-a.cov[j]) / (l+r);
        dz[k] += w*(dd - t*dt);
        dz[k+1] = w*(dd + (1-t)*dt);
        dc[k] = dc[k] + (w*(1-t))*ds;
        dc[k+1] = (w*t)*ds;
    }
    if constexpr (std::is_same_v<Gradient, PackedGrad>) {
        // Differentiate the equivalent Var(p) - 5/64 vv^T form. The fitted
        // velocity affects both the tap centers and their shared covariance.
        if (count == 4) {
            const float* row = g.rows + 11*i;
            const float* dr = g.grad + 11*i;
            dspeed = Vec{dr[5], dr[6]} - tap_variance*outer_vjp(dh, Vec{row[5], row[6]});
        }
    }
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        if constexpr (std::is_same_v<Gradient, PackedGrad>) {
            constexpr float slope[5] = {-.625f, -.75f, 0.f, .75f, .625f};
            dp[k] = dp[k] + slope[k]*dspeed;
        }
        int j = 5*i + k;
        grad.p[j] = dp[k];
        grad.z[j] = a.z[j] >= near_z ? dz[k] : 0;
        grad.cov[j] = dc[k];
    }
}

using Tensor = at::Tensor;
using Optional = std::optional<Tensor>;
template<typename T> T* data(const Tensor& a) { return reinterpret_cast<T*>(a.data_ptr<float>()); }
Nodes nodes(Tensor p, Tensor z, Tensor cov) { return {data<Vec>(p), data<float>(z), data<Sym>(cov)}; }

void check(const Tensor& t, const Tensor& ref, at::IntArrayRef shape, at::ScalarType dtype = at::kFloat) {
    TORCH_CHECK(t.device() == ref.device() && t.scalar_type() == dtype && t.is_contiguous() && t.sizes() == shape,
                "Expected contiguous ", dtype, " tensor of shape ", shape, " on ", ref.device());
}

int check_inputs(Tensor p, Tensor valid, Tensor z, Tensor cov) {
    TORCH_CHECK(p.is_cuda() && p.dim() == 3 && p.size(0) < INT_MAX / 15);
    int n = p.size(0);
    check(p, p, {n, 5, 2});
    check(valid, p, {n, 5}, at::kBool);
    check(z, p, {n, 5});
    check(cov, p, {n, 5, 3});
    return n;
}

template<typename T> T* gradient(const Optional& g, const Tensor& ref, at::IntArrayRef shape) {
    if (!g) return nullptr;
    check(*g, ref, shape);
    return data<T>(*g);
}
} // namespace

std::vector<Tensor> moments_forward(Tensor p, Tensor valid, Tensor z, Tensor cov) {
    int n = check_inputs(p, valid, z, cov);
    c10::cuda::CUDAGuard guard(p.device());
    auto opts = p.options();
    auto xy = at::empty({n, 2}, opts), depth = at::empty({n}, opts), spread = at::empty({n, 3}, opts),
         conic = at::empty_like(spread), gain = at::empty_like(depth), base = at::empty_like(spread);
    if (n) {
        Ellipse out{data<Vec>(xy), data<float>(depth), data<Sym>(spread), data<Sym>(conic), data<float>(gain)};
        forward<<<(n + threads - 1)/threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, nodes(p, z, cov), valid.data_ptr<bool>(), out, data<Sym>(base));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {xy, depth, spread, conic, gain, base};
}

std::vector<Tensor> moments_backward(Tensor p, Tensor valid, Tensor z, Tensor cov, Tensor xy, Tensor spread,
                                      Tensor base, Optional gp, Optional gz, Optional gs, Optional gc, Optional gg) {
    int n = check_inputs(p, valid, z, cov);
    c10::cuda::CUDAGuard guard(p.device());
    check(xy, p, {n, 2});
    check(spread, p, {n, 3});
    check(base, p, {n, 3});
    Ellipse g{gradient<Vec>(gp, p, {n, 2}), gradient<float>(gz, p, {n}), gradient<Sym>(gs, p, {n, 3}),
              gradient<Sym>(gc, p, {n, 3}), gradient<float>(gg, p, {n})};
    auto dp = at::empty_like(p), dz = at::empty_like(z), dc = at::empty_like(cov);
    if (n) {
        backward<<<(n + threads - 1)/threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, nodes(p, z, cov), valid.data_ptr<bool>(), data<Vec>(xy), data<Sym>(spread), data<Sym>(base),
            g, nodes(dp, dz, dc));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dp, dz, dc};
}

std::vector<Tensor> pack_forward(Tensor p, Tensor valid, Tensor z, Tensor cov, Tensor logits, Tensor color) {
    int n = check_inputs(p, valid, z, cov);
    check(logits, p, {n});
    check(color, p, {n, 3});
    c10::cuda::CUDAGuard guard(p.device());
    auto opts = p.options();
    auto rows = at::empty({n, 11}, opts), xy = at::empty({n, 2}, opts), speed = at::empty_like(xy);
    auto depth = at::empty({n}, opts), spread = at::empty({n, 3}, opts);
    auto base = at::empty_like(spread), bound = at::empty_like(spread);
    if (n) {
        Packed out{data<Vec>(xy), data<float>(depth), data<Sym>(spread), data<Vec>(speed),
                   data<Sym>(bound), data<float>(rows), data<float>(logits), data<float>(color)};
        forward<<<(n + threads - 1)/threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, nodes(p, z, cov), valid.data_ptr<bool>(), out, data<Sym>(base));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {rows, xy, speed, depth, bound, spread, base};
}

std::vector<Tensor> pack_backward(Tensor p, Tensor valid, Tensor z, Tensor cov, Tensor logits, Tensor color,
                                  Tensor rows, Tensor xy, Tensor spread, Tensor base, Tensor grad) {
    int n = check_inputs(p, valid, z, cov);
    check(logits, p, {n});
    check(color, p, {n, 3});
    check(rows, p, {n, 11});
    check(xy, p, {n, 2});
    check(spread, p, {n, 3});
    check(base, p, {n, 3});
    check(grad, p, {n, 11});
    c10::cuda::CUDAGuard guard(p.device());
    auto dp = at::empty_like(p), dz = at::empty_like(z), dc = at::empty_like(cov);
    auto dl = at::empty_like(logits), dr = at::empty_like(color);
    if (n) {
        PackedGrad g{data<float>(rows), data<float>(grad), data<float>(logits), data<float>(color),
                     data<float>(dl), data<float>(dr)};
        backward<<<(n + threads - 1)/threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, nodes(p, z, cov), valid.data_ptr<bool>(), data<Vec>(xy), data<Sym>(spread), data<Sym>(base),
            g, nodes(dp, dz, dc));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dp, dz, dc, dl, dr};
}
