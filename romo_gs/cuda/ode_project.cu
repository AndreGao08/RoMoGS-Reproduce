// Five shutter centers with either one or five EWA footprints, one thread per Gaussian.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>

namespace {
constexpr int threads = 128;
constexpr float near_z = .02f, blur = .3f, det_floor = 1e-8f, gain_floor = 2.5e-5f;

struct Point {
    float v[3];
};
struct Basis {
    float q[4], norm, rotation[3][3], basis[3][3];
};
struct Projection {
    float inv_z, pixel[2], clamped[2], lower[2], upper[2];
    float world_jac[2][3], transform[2][3];
};

__device__ Point camera_point(const float* mean, const float* rot, const float* center) {
    Point p = {};
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int i = 0; i < 3; ++i)
            p.v[a] = fmaf(mean[i] - center[i], rot[3 * i + a], p.v[a]);
    return p;
}

// The 3D Gaussian basis is shared across the exposure.
__device__ Basis gaussian_basis(const float* raw, const float* scale) {
    Basis s;
    float norm2 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        norm2 += __fmul_rn(raw[i], raw[i]);
    s.norm = sqrtf(norm2);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        s.q[i] = raw[i] / fmaxf(s.norm, 1e-12f);
    const float w = s.q[0], x = s.q[1], y = s.q[2], z = s.q[3];
    const float diagonal = __fmul_rn(w, w) - (__fmul_rn(x, x) + __fmul_rn(y, y) + __fmul_rn(z, z));
    const float skew[3][3] = {{0, -z, y}, {z, 0, -x}, {-y, x, 0}};
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            s.rotation[i][j] = ((i == j ? diagonal : 0.f) + __fmul_rn(2 * s.q[i + 1], s.q[j + 1])) +
                               __fmul_rn(2 * w, skew[i][j]);
            s.basis[i][j] = s.rotation[i][j] * scale[j];
        }

    return s;
}

__device__ Projection project_basis(Point p, const Basis& b, const float* rot, const float* K,
                                    int height, int width) {
    Projection s;
    s.inv_z = 1.f / fmaxf(p.v[2], near_z);
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int size = a ? height : width;
        s.pixel[a] = (p.v[a] * s.inv_z) * K[a];
        s.lower[a] = -K[a + 2] - .5f - .15f * size;
        s.upper[a] = 1.15f * size - K[a + 2] - .5f;
        s.clamped[a] = fminf(s.upper[a], fmaxf(s.lower[a], s.pixel[a]));
#pragma unroll
        for (int i = 0; i < 3; ++i)
            s.world_jac[a][i] =
                fmaf(-s.clamped[a] * s.inv_z, rot[3 * i + 2], K[a] * s.inv_z * rot[3 * i + a]);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float value = 0;
#pragma unroll
            for (int i = 0; i < 3; ++i)
                value = fmaf(s.world_jac[a][i], b.basis[i][j], value);
            s.transform[a][j] = value;
        }
    }
    return s;
}

__device__ void covariance(const Projection& s, float* out) {
    float xx = 0, xy = 0, yy = 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        xx = fmaf(s.transform[0][j], s.transform[0][j], xx);
        xy = fmaf(s.transform[0][j], s.transform[1][j], xy);
        yy = fmaf(s.transform[1][j], s.transform[1][j], yy);
    }
    out[0] = xx + blur;
    out[1] = xy;
    out[2] = yy + blur;
}

__device__ void project_center(Point p, bool visible, const float* K, float* out) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
        out[a] = visible ? __fadd_rn(__fmul_rn(p.v[a] / p.v[2], K[a]), K[a + 2]) : 0.f;
}

// PyTorch forms both products before subtracting (important for thin ellipses).
__device__ float det2(float xx, float xy, float yy) {
    return __fsub_rn(__fmul_rn(xx, yy), __fmul_rn(xy, xy));
}

__global__ void project(int n, const float* means, const float* quats, const float* scales,
                        const float* opacity, const float* rot, const float* centers, const float* K,
                        int height, int width, bool aa, float* pixels, bool* valid, float* conic,
                        float* depth, float* compensated, float* cov) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n)
        return;
    Point points[5];
    bool visible = true;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        points[k] = camera_point(means + 3 * id, rot + 9 * k, centers + 3 * k);
        visible &= points[k].v[2] > near_z;
    }
    valid[id] = visible;
#pragma unroll
    for (int k = 0; k < 5; ++k)
        project_center(points[k], visible, K, pixels + 10 * id + 2 * k);
    depth[id] = points[2].v[2];
    const Basis b = gaussian_basis(quats + 4 * id, scales + 3 * id);
    covariance(project_basis(points[2], b, rot + 18, K, height, width), cov + 3 * id);
    const float xx = cov[3 * id], xy = cov[3 * id + 1], yy = cov[3 * id + 2];
    const float det = fmaxf(det2(xx, xy, yy), det_floor);
    conic[3 * id] = yy / det;
    conic[3 * id + 1] = -xy / det;
    conic[3 * id + 2] = xx / det;
    compensated[id] =
        aa ? opacity[id] * sqrtf(fmaxf(det2(xx - blur, xy, yy - blur) / det, gain_floor)) : opacity[id];
}

__global__ void project_nodes(int n, const float* means, const float* quats, const float* scales,
                              const float* rot, const float* centers, const float* K,
                              int height, int width, float* pixels, bool* valid, float* depth, float* cov) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n)
        return;
    const Basis b = gaussian_basis(quats + 4 * id, scales + 3 * id);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int j = 5 * id + k;
        const Point p = camera_point(means + 3 * id, rot + 9 * k, centers + 3 * k);
        const bool visible = p.v[2] > near_z;
        valid[j] = visible;
        depth[j] = p.v[2];
        project_center(p, visible, K, pixels + 2 * j);
        if (visible)
            covariance(project_basis(p, b, rot + 9 * k, K, height, width), cov + 3 * j);
        else
            cov[3 * j] = cov[3 * j + 1] = cov[3 * j + 2] = 0;
    }
}

struct Gradients {
    const float *pixels, *conic, *depth, *opacity, *cov;
    float *means, *quats, *scales, *opacities, *rotations, *centers;
};

__device__ float upstream(const float* g, int i) { return g ? g[i] : 0.f; }

// VJP of (conic, compensated opacity, packed covariance) w.r.t. (xx,xy,yy).
__device__ Point covariance_grad(int id, const float* cov, float opacity, bool aa, Gradients g) {
    const float xx = cov[0], xy = cov[1], yy = cov[2], raw_det = det2(xx, xy, yy);
    const float det = fmaxf(raw_det, det_floor);
    const float ax = upstream(g.conic, 3 * id) / det, ay = upstream(g.conic, 3 * id + 1) / det,
                az = upstream(g.conic, 3 * id + 2) / det;
    float ddet = -(ax * (yy / det) - ay * (xy / det) + az * (xx / det));
    float dorig = 0.f, gain = 1.f;
    const float go = upstream(g.opacity, id);
    if (aa) {
        const float ratio = det2(xx - blur, xy, yy - blur) / det;
        gain = sqrtf(fmaxf(ratio, gain_floor));
        if (ratio >= gain_floor) {
            dorig = go * opacity / (2 * gain * det);
            ddet -= dorig * ratio;
        }
    }
    g.opacities[id] = go * gain;
    if (raw_det < det_floor)
        ddet = 0;
    return {{upstream(g.cov, 3 * id) + az + ddet * yy + dorig * (yy - blur),
             upstream(g.cov, 3 * id + 1) - ay - 2 * xy * (ddet + dorig),
             upstream(g.cov, 3 * id + 2) + ax + ddet * xx + dorig * (xx - blur)}};
}

// Accumulate dB over shutter times before differentiating the shared quaternion and scales.
__device__ void projection_grad(Point p, const Basis& b, const Projection& s, Point dcov,
                                const float* rot, const float* K, Point& dp,
                                float dr[3][3], float dbasis[3][3]) {
    float dt[2][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        dt[0][j] = 2 * dcov.v[0] * s.transform[0][j] + dcov.v[1] * s.transform[1][j];
        dt[1][j] = 2 * dcov.v[2] * s.transform[1][j] + dcov.v[1] * s.transform[0][j];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float db = s.world_jac[0][i] * dt[0][j] + s.world_jac[1][i] * dt[1][j];
            dbasis[i][j] += db;
        }
    }
    float dinv = 0;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        float dja = 0, djz = 0;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            float dw = 0;
#pragma unroll
            for (int j = 0; j < 3; ++j)
                dw += dt[a][j] * b.basis[i][j];
            dja += dw * rot[3 * i + a];
            djz += dw * rot[3 * i + 2];
            dr[i][a] += dw * (K[a] * s.inv_z);
            dr[i][2] -= dw * (s.clamped[a] * s.inv_z);
        }
        const float dpx = s.pixel[a] >= s.lower[a] && s.pixel[a] <= s.upper[a] ? -djz * s.inv_z : 0.f;
        dp.v[a] = dpx * K[a] * s.inv_z;
        dinv += dja * K[a] - djz * s.clamped[a] + dpx * K[a] * p.v[a];
    }
    if (p.v[2] >= near_z)
        dp.v[2] -= dinv * s.inv_z * s.inv_z;
}

__device__ void basis_grad(int id, const Basis& s, const float* scale, const float dbasis[3][3],
                           Gradients g) {
    float dmatrix[3][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float ds = 0;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            ds += dbasis[i][j] * s.rotation[i][j];
            dmatrix[i][j] = dbasis[i][j] * scale[j];
        }
        g.scales[3 * id + j] = ds;
    }
    const float trace = dmatrix[0][0] + dmatrix[1][1] + dmatrix[2][2];
    const float skew[3] = {dmatrix[2][1] - dmatrix[1][2], dmatrix[0][2] - dmatrix[2][0],
                           dmatrix[1][0] - dmatrix[0][1]};
    float dq[4];
    dq[0] = 2 * s.q[0] * trace;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        dq[0] += 2 * skew[i] * s.q[i + 1];
        dq[i + 1] = 2 * (s.q[0] * skew[i] - s.q[i + 1] * trace);
#pragma unroll
        for (int j = 0; j < 3; ++j)
            dq[i + 1] += 2 * (dmatrix[i][j] + dmatrix[j][i]) * s.q[j + 1];
    }
    float radial = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        radial += dq[i] * s.q[i];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        g.quats[4 * id + i] = (dq[i] - (s.norm >= 1e-12f ? radial * s.q[i] : 0.f)) / fmaxf(s.norm, 1e-12f);
}

// Each warp deposits one partial per pose element. After a single barrier,
// 60 lanes finish their element's sum, issuing one atomic per block/element.
__device__ void warp_partial(float value, float* partial) {
#pragma unroll
    for (int d = 16; d; d /= 2)
        value += __shfl_down_sync(0xffffffff, value, d);
    if ((threadIdx.x & 31) == 0)
        partial[threadIdx.x / 32] = value;
}

template <bool per_node>
__global__ void project_grad(int n, const float* means, const float* quats, const float* scales,
                             const float* opacity, const float* rot, const float* centers, const float* K,
                             const bool* valid, const float* cov, int height, int width, bool aa,
                             Gradients g) {
    __shared__ float partial[60][threads / 32];
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = id < n;
    Point dm = {};
    Basis b = {};
    float dbasis[3][3] = {};
    if (live && (!per_node || g.cov))
        b = gaussian_basis(quats + 4 * id, scales + 3 * id);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int j = 5 * id + k;
        Point dp = {}, delta = {};
        float dr[3][3] = {};
        if (live && (!per_node || valid[j])) {
#pragma unroll
            for (int i = 0; i < 3; ++i)
                delta.v[i] = means[3 * id + i] - centers[3 * k + i];
            const Point p = camera_point(means + 3 * id, rot + 9 * k, centers + 3 * k);
            if (per_node || k == 2) {
                dp.v[2] = upstream(g.depth, per_node ? j : id);
                if (!per_node || g.cov) {
                    Point dcov;
                    if constexpr (per_node)
                        dcov = {{g.cov[3 * j], g.cov[3 * j + 1], g.cov[3 * j + 2]}};
                    else
                        dcov = covariance_grad(id, cov + 3 * id, opacity[id], aa, g);
                    const Projection s = project_basis(p, b, rot + 9 * k, K, height, width);
                    projection_grad(p, b, s, dcov, rot + 9 * k, K, dp, dr, dbasis);
                }
            }
            if (g.pixels && (per_node || valid[id])) {
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const float v = g.pixels[2 * j + a] * K[a] / p.v[2];
                    dp.v[a] += v;
                    dp.v[2] -= v * (p.v[a] / p.v[2]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            float world = 0;
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                world += rot[9 * k + 3 * i + a] * dp.v[a];
                warp_partial(delta.v[i] * dp.v[a] + dr[i][a], partial[9 * k + 3 * i + a]);
            }
            dm.v[i] += world;
            warp_partial(-world, partial[45 + 3 * k + i]);
        }
    }
    if (live) {
        basis_grad(id, b, scales + 3 * id, dbasis, g);
#pragma unroll
        for (int i = 0; i < 3; ++i)
            g.means[3 * id + i] = dm.v[i];
    }
    __syncthreads();
    const int e = threadIdx.x;
    if (e < 60) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < threads / 32; ++w)
            sum += partial[e][w];
        if (e < 45)
            atomicAdd(g.rotations + e, sum);
        else
            atomicAdd(g.centers + e - 45, sum);
    }
}

void check(const at::Tensor& t, const at::Tensor& ref, at::IntArrayRef shape,
           at::ScalarType dtype = at::kFloat) {
    TORCH_CHECK(t.device() == ref.device() && t.scalar_type() == dtype && t.is_contiguous() &&
                    t.sizes() == shape,
                "Expected contiguous ", dtype, " tensor of shape ", shape, " on ", ref.device());
}

int check_inputs(at::Tensor m, at::Tensor q, at::Tensor s, at::Tensor r, at::Tensor c,
                 at::Tensor K) {
    TORCH_CHECK(m.is_cuda() && m.dim() == 2 && m.size(0) < INT_MAX / 10);
    const int n = m.size(0);
    check(m, m, {n, 3});
    check(q, m, {n, 4});
    check(s, m, {n, 3});
    check(r, m, {5, 3, 3});
    check(c, m, {5, 3});
    check(K, m, {4});
    return n;
}

using Optional = std::optional<at::Tensor>;
const float* gradient(const Optional& t, const at::Tensor& ref, at::IntArrayRef sizes) {
    if (!t || t->numel() == 0)
        return nullptr;
    check(*t, ref, sizes);
    return t->data_ptr<float>();
}
} // namespace

std::vector<at::Tensor> ode_project_forward(at::Tensor m, at::Tensor q, at::Tensor s, at::Tensor o,
                                            at::Tensor r, at::Tensor c, at::Tensor K, int h, int w, bool aa) {
    const int n = check_inputs(m, q, s, r, c, K);
    check(o, m, {n});
    c10::cuda::CUDAGuard guard(m.device());
    auto opts = m.options();
    auto pixels = at::empty({n, 5, 2}, opts), valid = at::empty({n}, opts.dtype(at::kBool)),
         conic = at::empty({n, 3}, opts), depth = at::empty({n}, opts), opacity = at::empty({n}, opts),
         cov = at::empty_like(conic);
    if (n) {
        project<<<(n + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, m.data_ptr<float>(), q.data_ptr<float>(), s.data_ptr<float>(), o.data_ptr<float>(),
            r.data_ptr<float>(), c.data_ptr<float>(), K.data_ptr<float>(), h, w, aa, pixels.data_ptr<float>(),
            valid.data_ptr<bool>(), conic.data_ptr<float>(), depth.data_ptr<float>(),
            opacity.data_ptr<float>(), cov.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {pixels, valid, conic, depth, opacity, cov};
}

std::vector<at::Tensor> ode_project_backward(at::Tensor m, at::Tensor q, at::Tensor s, at::Tensor o,
                                             at::Tensor r, at::Tensor c, at::Tensor K, at::Tensor valid,
                                             at::Tensor cov, Optional gp, Optional ga, Optional gz,
                                             Optional go, int h, int w, bool aa, Optional gc) {
    const int n = check_inputs(m, q, s, r, c, K);
    check(o, m, {n});
    c10::cuda::CUDAGuard guard(m.device());
    check(valid, m, {n}, at::kBool);
    check(cov, m, {n, 3});
    auto dm = at::empty_like(m), dq = at::empty_like(q), ds = at::empty_like(s), dop = at::empty_like(o),
         dr = at::zeros_like(r), dc = at::zeros_like(c);
    Gradients g = {gradient(gp, m, {n, 5, 2}), gradient(ga, m, {n, 3}), gradient(gz, m, {n}),
                   gradient(go, m, {n}),       gradient(gc, m, {n, 3}), dm.data_ptr<float>(),
                   dq.data_ptr<float>(),       ds.data_ptr<float>(),    dop.data_ptr<float>(),
                   dr.data_ptr<float>(),       dc.data_ptr<float>()};
    if (n) {
        project_grad<false><<<(n + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, m.data_ptr<float>(), q.data_ptr<float>(), s.data_ptr<float>(), o.data_ptr<float>(),
            r.data_ptr<float>(), c.data_ptr<float>(), K.data_ptr<float>(), valid.data_ptr<bool>(),
            cov.data_ptr<float>(), h, w, aa, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dm, dq, ds, dop, dr, dc};
}

std::vector<at::Tensor> shutter_nodes_forward(at::Tensor m, at::Tensor q, at::Tensor s, at::Tensor r,
                                              at::Tensor c, at::Tensor K, int h, int w) {
    const int n = check_inputs(m, q, s, r, c, K);
    TORCH_CHECK(n < INT_MAX / 15 && h > 0 && w > 0);
    c10::cuda::CUDAGuard guard(m.device());
    auto opts = m.options();
    auto pixels = at::empty({n, 5, 2}, opts), valid = at::empty({n, 5}, opts.dtype(at::kBool)),
         depth = at::empty({n, 5}, opts), cov = at::empty({n, 5, 3}, opts);
    if (n) {
        project_nodes<<<(n + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, m.data_ptr<float>(), q.data_ptr<float>(), s.data_ptr<float>(), r.data_ptr<float>(),
            c.data_ptr<float>(), K.data_ptr<float>(), h, w, pixels.data_ptr<float>(),
            valid.data_ptr<bool>(), depth.data_ptr<float>(), cov.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {pixels, valid, depth, cov};
}

std::vector<at::Tensor> shutter_nodes_backward(at::Tensor m, at::Tensor q, at::Tensor s, at::Tensor r,
                                               at::Tensor c, at::Tensor K, at::Tensor valid, Optional gp,
                                               Optional gz, Optional gc, int h, int w) {
    const int n = check_inputs(m, q, s, r, c, K);
    TORCH_CHECK(n < INT_MAX / 15 && h > 0 && w > 0);
    c10::cuda::CUDAGuard guard(m.device());
    check(valid, m, {n, 5}, at::kBool);
    auto dm = at::empty_like(m), dq = at::empty_like(q), ds = at::empty_like(s),
         dr = at::zeros_like(r), dc = at::zeros_like(c);
    Gradients g = {gradient(gp, m, {n, 5, 2}), nullptr, gradient(gz, m, {n, 5}), nullptr,
                   gradient(gc, m, {n, 5, 3}), dm.data_ptr<float>(), dq.data_ptr<float>(), ds.data_ptr<float>(),
                   nullptr, dr.data_ptr<float>(), dc.data_ptr<float>()};
    if (n) {
        project_grad<true><<<(n + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
            n, m.data_ptr<float>(), q.data_ptr<float>(), s.data_ptr<float>(), nullptr, r.data_ptr<float>(),
            c.data_ptr<float>(), K.data_ptr<float>(), valid.data_ptr<bool>(), nullptr, h, w, false, g);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dm, dq, ds, dr, dc};
}
