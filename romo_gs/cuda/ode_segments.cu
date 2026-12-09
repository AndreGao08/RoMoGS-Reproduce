// Quadratic restriction and its transpose. One thread owns all leaves of a Gaussian.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {
__device__ float norm2(const float* a, float x, float y) {
    return fmaxf(0.f, x * (a[0] * x + a[1] * y) + y * (a[1] * x + a[2] * y));
}

struct Half {
    float2 origin, chord, bend;
    float curvature, travel;
    int leaves;
};

__device__ float priority(const Half& root) {
    const int breadth = 1 << (31 - __clz(root.leaves));
    const float curve = root.curvature / (breadth * breadth);
    const float travel = root.travel / breadth;
    if (curve > 1)
        return 1 + curve;
    return travel > 1 ? travel / (1 + travel) : 0;
}

__global__ void restrict_segments(const float* points, const float* conics, float* segments, int n,
                                  int capacity, float threshold, int order) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n)
        return;
    const float* a = conics + 3 * id;
    Half roots[2];
    for (int h = 0; h < 2; ++h) {
        const float* p = points + 10 * id + 4 * h;
        auto& root = roots[h];
        root.origin = {p[0], p[1]};
        root.chord = {p[4] - p[0], p[5] - p[1]};
        root.bend = {p[2] - .5f * (p[0] + p[4]), p[3] - .5f * (p[1] + p[5])};
        const float b = sqrtf(norm2(a, root.bend.x, root.bend.y));
        root.curvature = b / threshold;
        root.travel = (sqrtf(norm2(a, root.chord.x, root.chord.y)) + 4 * b) / order;
        root.leaves = 1;
    }
    // Merge the two decreasing sequences of breadth-first split priorities.
    for (int used = 2; used < capacity; ++used) {
        float left = priority(roots[0]), right = priority(roots[1]);
        if (fmaxf(left, right) == 0)
            break;
        ++roots[right > left].leaves;
    }
    float* s = segments + int64_t(id) * capacity * 9;
    int slot = 0;
    for (const auto& root : roots) {
        const int coarse = 1 << (31 - __clz(root.leaves));
        const int fine = 2 * (root.leaves - coarse);
        float t = 0;
        for (int k = 0; k < root.leaves; ++k, ++slot, s += 9) {
            float width = (k < fine ? .5f : 1.f) / coarse;
            for (int axis = 0; axis < 2; ++axis) {
                const float origin = axis ? root.origin.y : root.origin.x;
                const float chord = axis ? root.chord.y : root.chord.x;
                const float bend = axis ? root.bend.y : root.bend.x;
                s[axis] = origin + t * chord + 4 * t * (1 - t) * bend;
                s[2 + axis] = width * (chord + 4 * (1 - 2 * t - width) * bend);
                s[4 + axis] = width * width * bend;
            }
            s[6] = .5f * width;
            s[7] = sqrtf(norm2(a, s[4], s[5]));
            s[8] = norm2(a, s[2], s[3]);
            t += width;
        }
    }
    for (; slot < capacity; ++slot, s += 9) {
#pragma unroll
        for (int i = 0; i < 9; ++i)
            s[i] = 0;
    }
}

__global__ void transpose_restriction(const float* segments, const float* grad, float* nodes, int n,
                                      int capacity) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n)
        return;
    float node_grad[10] = {};
    float time = 0;
    const int64_t base = int64_t(id) * capacity * 9;
    for (int k = 0; k < capacity; ++k) {
        const int64_t offset = base + k * 9;
        const float dt = segments[offset + 6];
        if (dt == 0)
            break;
        // Dyadic durations give an exact reconstruction of the saved intervals.
        int h = time >= .5f;
        float t = 2 * time - h, width = 2 * dt;
        const float* v = grad + offset;
        for (int axis = 0; axis < 2; ++axis) {
            float dc = t * v[axis] + width * v[2 + axis];
            float dr = 4 * t * (1 - t) * v[axis] + 4 * width * (1 - 2 * t - width) * v[2 + axis] +
                       width * width * v[4 + axis];
            node_grad[4 * h + axis] += v[axis] - dc - .5f * dr;
            node_grad[4 * h + 2 + axis] += dr;
            node_grad[4 * h + 4 + axis] += dc - .5f * dr;
        }
        time += dt;
    }
#pragma unroll
    for (int i = 0; i < 10; ++i)
        nodes[10 * id + i] = node_grad[i];
}
} // namespace

at::Tensor ode_segments(at::Tensor nodes, at::Tensor conics, int capacity, float threshold, int order) {
    TORCH_CHECK(nodes.is_cuda() && nodes.is_contiguous() && nodes.scalar_type() == at::kFloat &&
                nodes.dim() == 3 && nodes.size(1) == 5 && nodes.size(2) == 2 && nodes.size(0) < INT_MAX / 10);
    TORCH_CHECK(conics.device() == nodes.device() && conics.is_contiguous() &&
                conics.scalar_type() == at::kFloat && conics.dim() == 2 && conics.size(0) == nodes.size(0) &&
                conics.size(1) == 3);
    TORCH_CHECK(capacity >= 2 && capacity <= 16 && threshold > 0 && (order == 5 || order == 7));
    c10::cuda::CUDAGuard guard(nodes.device());
    const int n = nodes.size(0);
    auto output = at::empty({n, capacity, 9}, nodes.options());
    if (n) {
        restrict_segments<<<(n + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
            nodes.data_ptr<float>(), conics.data_ptr<float>(), output.data_ptr<float>(), n, capacity,
            threshold, order);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}

at::Tensor ode_segments_backward(at::Tensor segments, at::Tensor grad) {
    TORCH_CHECK(segments.is_cuda() && segments.is_contiguous() && segments.dim() == 3 &&
                segments.size(2) == 9 && segments.size(1) >= 2 && segments.size(1) <= 16 &&
                segments.size(0) < INT_MAX / 10);
    TORCH_CHECK(grad.device() == segments.device() && grad.sizes() == segments.sizes() &&
                grad.is_contiguous());
    c10::cuda::CUDAGuard guard(segments.device());
    const int n = segments.size(0);
    auto output = at::empty({n, 5, 2}, segments.options());
    if (n) {
        transpose_restriction<<<(n + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
            segments.data_ptr<float>(), grad.data_ptr<float>(), output.data_ptr<float>(), n,
            segments.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
