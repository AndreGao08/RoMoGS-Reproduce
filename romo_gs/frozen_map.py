"""Read and write 3DGS point clouds and render sharp views of either trainer’s map."""

import numpy as np
from math import isqrt
from plyfile import PlyData, PlyElement
import torch
import torch.nn.functional as F

from .cuda_renderer import rasterize
from .geometry import basis_from_quaternion, eval_sh, project_parameters, sh0_rgb
from .render import tile_lists


def load_splats(run, device):
    """Read trainable parameters without activating scales, opacities or colors."""
    vertices = PlyData.read(run / "point_cloud.ply")["vertex"]

    def fields(*names):
        return torch.as_tensor(np.column_stack([vertices[key] for key in names]),
                               dtype=torch.float32, device=device)

    center = fields("x", "y", "z")
    scales = fields("scale_0", "scale_1", "scale_2")
    quats = fields("rot_0", "rot_1", "rot_2", "rot_3")
    opacity = fields("opacity").flatten()
    dc = fields("f_dc_0", "f_dc_1", "f_dc_2")
    rest = [p.name for p in vertices.properties if p.name.startswith("f_rest_")]
    if rest:
        names = [f"f_rest_{i}" for i in range(len(rest))]
        if len(rest) not in (9, 24, 45) or set(rest) != set(names):
            raise ValueError("Incomplete or unsupported PLY SH coefficient set")
        higher = fields(*names).reshape(len(dc), 3, -1).transpose(1, 2)
    else:
        higher = dc.new_empty(len(dc), 0, 3)
    return dict(means=center, scales=scales, quats=quats, opacities=opacity, sh0=dc[:, None], sh_rest=higher)


def load_model(run, device):
    p = load_splats(run, device)
    basis = basis_from_quaternion(p["quats"], p["scales"].exp())
    color = (torch.cat((p["sh0"], p["sh_rest"]), dim=1) if p["sh_rest"].shape[1]
             else sh0_rgb(p["sh0"][:, 0]))
    return p["means"], basis, p["opacities"].sigmoid(), color


def render_model(model, camera, transfer):
    if camera.exposure != 0:
        raise ValueError("Frozen sharp scoring requires zero exposure")
    means, basis, opacity, colors = model
    if colors.ndim == 3:
        dirs = F.normalize(means - camera.center, dim=-1)
        colors = eval_sh(isqrt(colors.shape[1]) - 1, colors, dirs)
    projection = project_parameters(means, basis, opacity, colors, camera)
    tiles = tile_lists(projection[0], projection[2], projection[3], projection[6], 0.,
                       camera.height, camera.width, 8, compact=True)
    return rasterize(projection, tiles, camera.height, camera.width, 0., "sharp", 5, None, transfer).rgb.clamp(0, 1)


@torch.no_grad()
def save_model(run, splats):
    """Write raw 3DGS parameters; PLY stores each channel's higher coefficients together."""
    means = splats["means"]
    rest = splats["sh_rest"].transpose(1, 2).flatten(1)
    blocks = (means, torch.zeros_like(means), splats["sh0"].squeeze(1), rest,
              splats["opacities"][:, None], splats["scales"], splats["quats"])
    names = ["x", "y", "z", "nx", "ny", "nz", *(f"f_dc_{i}" for i in range(3)),
             *(f"f_rest_{i}" for i in range(rest.shape[1])), "opacity",
             *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]
    data = torch.cat(blocks, dim=1).float().cpu().numpy()
    vertices = np.ascontiguousarray(data).view([(name, "f4") for name in names]).ravel()
    PlyData([PlyElement.describe(vertices, "vertex")]).write(run / "point_cloud.ply")
