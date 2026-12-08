from dataclasses import replace

import pytest
import torch

from romo_gs.frozen_map import render_model
from romo_gs.geometry import Camera, so3_exp
from romo_gs.losses import image_metrics, photometric
from romo_gs.test_pose_eval import optimize_pose, pose_delta


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Sharp splat renderer requires CUDA")
@pytest.mark.parametrize("degrees, shift", [
    (9., (.26, -.12, .14)), (10., (-.29, .13, -.16)), (.15, (.003, -.001, .002)),
])
def test_sharp_pose_recovery(degrees, shift):
    generator = torch.Generator().manual_seed(17)

    def uniform(*shape):
        return torch.rand(shape, generator=generator).cuda()

    z = 1.1 + uniform(480, 1) * 2.9
    means = torch.cat(((uniform(len(z), 2) - .5) * z * 1.65, z), 1)
    basis = torch.diag_embed(.025 + .085 * uniform(len(z), 3))
    model = (means, basis, .7 + .28 * uniform(len(z)), uniform(len(z), 3))
    zero = means.new_zeros(3)
    truth = Camera(means.new_tensor([88, 88, 47.5, 39.5]), torch.eye(3, device="cuda"), zero,
                   zero, zero, 0., 80, 96, True)
    target = render_model(model, truth, "encoded")
    axis = means.new_tensor([.3, -.9, .2])
    native = replace(truth, center=means.new_tensor(shift),
                     rotation=so3_exp((axis / axis.norm() * degrees).deg2rad()))
    # A caller can pass trainable tensors; fitting must isolate the camera graph.
    for parameter in model:
        parameter.requires_grad_(True)
    camera = optimize_pose(model, native, target)
    assert all(parameter.grad is None for parameter in model)
    error = pose_delta(truth, camera)
    assert error["rotation_deg"] < .03
    assert error["shift"] < .0015
    with torch.no_grad():
        fitted = render_model(model, camera, "encoded")
        assert photometric(fitted, target) <= photometric(render_model(model, native, "encoded"), target)
        assert image_metrics(fitted, target)["psnr"] > 50
