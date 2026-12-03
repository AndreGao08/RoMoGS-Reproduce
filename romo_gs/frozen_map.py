"""Load a frozen MODP point cloud and render a sharp RoMo-GS view."""

import numpy as np
from plyfile import PlyData
import torch

from .cuda_renderer import rasterize
from .geometry import project_parameters, sh0_rgb
from .exposure_mapping import basis_from_quaternion
from .render import tile_lists


def load_model(run, device):
    vertices = PlyData.read(run / "point_cloud.ply")["vertex"]

    def fields(*names):
        return torch.as_tensor(np.column_stack([vertices[key] for key in names]),
                               dtype=torch.float32, device=device)

    center = fields("x", "y", "z")
    scales = fields("scale_0", "scale_1", "scale_2").exp()
    basis = basis_from_quaternion(fields("rot_0", "rot_1", "rot_2", "rot_3"), scales)
    opacity = fields("opacity").flatten().sigmoid()
    color = sh0_rgb(fields("f_dc_0", "f_dc_1", "f_dc_2"))
    return center, basis, opacity, color


def render_model(model, camera, transfer):
    if camera.exposure != 0:
        raise ValueError("Frozen sharp scoring requires zero exposure")
    projection = project_parameters(*model, camera)
    tiles = tile_lists(projection[0], projection[2], projection[3], projection[6], 0.,
                       camera.height, camera.width, 8, compact=True)
    return rasterize(projection, tiles, camera.height, camera.width, 0., "sharp", 5, None, transfer).rgb.clamp(0, 1)
