#include <torch/extension.h>
#include <pybind11/stl.h>
#include <optional>
#include <vector>

std::vector<torch::Tensor> raster_forward(torch::Tensor packed, torch::Tensor ids,
    torch::Tensor offsets, int height, int width, int tile, float minimum_a, bool analytic,
    std::optional<torch::Tensor> depths);
torch::Tensor raster_backward(torch::Tensor packed, torch::Tensor ids, torch::Tensor offsets,
    torch::Tensor state, torch::Tensor last, torch::Tensor output_grad, torch::Tensor score,
    int height, int width, int tile, float minimum_a, bool analytic,
    std::optional<torch::Tensor> observed);

torch::Tensor raster_jvp(torch::Tensor packed, torch::Tensor tangent, torch::Tensor ids,
    torch::Tensor offsets, int height, int width, int tile, float minimum_a, bool analytic);
torch::Tensor raster_diagonal(torch::Tensor packed, torch::Tensor jacobian, torch::Tensor ids,
    torch::Tensor offsets, torch::Tensor state, torch::Tensor last, torch::Tensor weights,
    int height, int width, int tile, float minimum_a, bool analytic);
torch::Tensor raster_sampled_diagonal(torch::Tensor packed, torch::Tensor jacobian, torch::Tensor ids,
    torch::Tensor offsets, torch::Tensor state, torch::Tensor last, torch::Tensor weights,
    torch::Tensor times, int height, int width, int tile);
std::vector<at::Tensor> swept_tile_entries(const at::Tensor& center, const at::Tensor& speed,
    const at::Tensor& depth, const at::Tensor& covariance,
    double exposure, int height, int width, int size, double radius);

std::vector<at::Tensor> ode_tiles(at::Tensor segments, at::Tensor depth, at::Tensor covariance,
    int height, int width, float radius, int tile);
std::vector<at::Tensor> ode_forward(at::Tensor splats, at::Tensor segments, at::Tensor ids,
    at::Tensor masks, at::Tensor offsets, int height, int width, float radius, int order, bool ed, int tile);
std::vector<at::Tensor> ode_backward(at::Tensor splats, at::Tensor segments, at::Tensor ids,
    at::Tensor masks, at::Tensor offsets, at::Tensor transmission, at::Tensor last, at::Tensor grad,
    at::Tensor score, at::Tensor observed, int height, int width, float radius, int order, bool ed, int tile);

at::Tensor ode_segments(at::Tensor nodes, at::Tensor conics, int capacity, float threshold, int order);
at::Tensor ode_segments_backward(at::Tensor segments, at::Tensor grad);

using Tensor = at::Tensor;
using Optional = std::optional<Tensor>;
std::vector<Tensor> ode_project_forward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, bool);
std::vector<Tensor> ode_project_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                                         Optional, Optional, Optional, Optional, int, int, bool, Optional);
std::vector<Tensor> shutter_nodes_forward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int);
std::vector<Tensor> shutter_nodes_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                                           Optional, Optional, Optional, int, int);

using Tensors = std::vector<Tensor>;
Tensors moments_forward(Tensor, Tensor, Tensor, Tensor);
Tensors moments_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
                         Optional, Optional, Optional, Optional, Optional);
Tensors pack_forward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor);
Tensors pack_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor);
Tensors taps_forward(Tensor, Tensor, Tensor, int, int);
Tensor taps_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int);
Tensors shutter_forward(Tensor, Tensor, Tensor, int, int, bool);
Tensor shutter_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int);
Tensors visibility_forward(Tensor, Tensor, Tensor, int, int);
Tensor visibility_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int);
Tensors intervals_forward(Tensor, Tensor, Tensor, int, int);
Tensor intervals_backward(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int);
void online_adam(const Tensors&, const Tensors&, const Tensors&, const Tensors&,
                 const std::vector<double>&, int64_t, double, double, double);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("online_adam", &online_adam);
    module.def("moments_forward", &moments_forward);
    module.def("moments_backward", &moments_backward);
    module.def("pack_forward", &pack_forward);
    module.def("pack_backward", &pack_backward);
    module.def("taps_forward", &taps_forward);
    module.def("taps_backward", &taps_backward);
    module.def("shutter_forward", &shutter_forward);
    module.def("shutter_backward", &shutter_backward);
    module.def("visibility_forward", &visibility_forward);
    module.def("visibility_backward", &visibility_backward);
    module.def("intervals_forward", &intervals_forward);
    module.def("intervals_backward", &intervals_backward);
    using pybind11::arg;
    module.def("ode_project_forward", &ode_project_forward);
    module.def("shutter_nodes_forward", &shutter_nodes_forward);
    module.def("shutter_nodes_backward", &shutter_nodes_backward);
    module.def("ode_project_backward", &ode_project_backward, arg("means"), arg("quats"), arg("scales"),
               arg("opacities"), arg("rotations"), arg("centers"), arg("intrinsics"), arg("valid"), arg("cov"),
               arg("d_pixels"), arg("d_conic"), arg("d_depth"), arg("d_comp_opacity"), arg("height"), arg("width"),
               arg("antialias"), arg("d_cov") = pybind11::none());
    module.def("ode_segments", &ode_segments);
    module.def("ode_segments_backward", &ode_segments_backward);
    module.def("ode_tiles", &ode_tiles);
    module.def("ode_forward", &ode_forward);
    module.def("ode_backward", &ode_backward);
    module.def("forward", &raster_forward, arg("packed"), arg("ids"), arg("offsets"),
               arg("height"), arg("width"), arg("tile"), arg("minimum_a"), arg("analytic"),
               arg("depths") = pybind11::none());
    module.def("backward", &raster_backward, arg("packed"), arg("ids"), arg("offsets"),
               arg("state"), arg("last"), arg("output_grad"), arg("score"), arg("height"),
               arg("width"), arg("tile"), arg("minimum_a"), arg("analytic"),
               arg("observed") = pybind11::none());
    module.def("jvp", &raster_jvp);
    module.def("diagonal", &raster_diagonal);
    module.def("sampled_diagonal", &raster_sampled_diagonal);
    module.def("swept_tiles", &swept_tile_entries);
}
