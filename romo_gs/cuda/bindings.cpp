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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    using pybind11::arg;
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
