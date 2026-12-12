// Match the four adjacent shutter segments with one ellipse per Gaussian.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>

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

__device__ int intervals(const bool* valid) {
    int mask = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        mask |= (valid[k] & valid[k+1]) << k;
    return mask;
}

__global__ void forward(int n, Nodes a, const bool* valid, Ellipse out, Sym* base) {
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
    // Center first to avoid cancellation for small motions far from the origin.
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (!(mask & (1 << k))) continue;
        int j = 5*i + k;
        Vec u = a.p[j], v = a.p[j+1];
        motion = motion + w*(outer(.5f*(u+v) - xy) + (1.f/12)*outer(v-u));
    }
    Sym spread = s + motion;
    float d = fmaxf(det(spread), det_floor), b = fmaxf(det(s), det_floor);
    float aa = sqrtf(fmaxf(det(unblur(s)) / b, aa_floor));
    out.xy[i] = xy;
    out.depth[i] = depth;
    out.spread[i] = spread;
    out.conic[i] = (1.f/d)*adj(spread);
    out.gain[i] = (.25f*count)*aa*sqrtf(b/d);
    base[i] = s;
}

__global__ void backward(int n, Nodes a, const bool* valid, const Vec* xy, const Sym* spread,
                         const Sym* base, Ellipse g, Nodes grad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int mask = intervals(valid + 5*i), count = __popc(mask);
    float w = 1.f / max(count, 1);
    Sym s = base[i], h = spread[i], original = unblur(s);
    float d = fmaxf(det(h), det_floor), b = fmaxf(det(s), det_floor), o = det(original);
    float ratio = o / b;
    float half_gain = g.gain ? (.125f*count)*g.gain[i]*sqrtf(fmaxf(ratio, aa_floor))*sqrtf(b/d) : 0;
    Sym gc = g.conic ? g.conic[i] : Sym{};
    Sym dh = (g.spread ? g.spread[i] : Sym{}) + (1.f/d)*adj(gc);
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
    Vec dxy = g.xy ? g.xy[i] : Vec{};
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
    float dd = g.depth ? .5f*g.depth[i] : 0;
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
#pragma unroll
    for (int k = 0; k < 5; ++k) {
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
