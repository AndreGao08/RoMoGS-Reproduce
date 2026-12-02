"""Exercise MODP sparse raster and actual DepthCov/renderer boundary calls on CPU."""

import argparse
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from romo_gs.depthcov import modp_depthcov_boundary, query_preserving_aspect, use_modp_depth_history
from romo_gs.geometry import project_parameters
from romo_gs.modp_render_control import attach_exposure_integrated_renderer
from scripts.fit_modp_reprojection_gauge import save
from scripts.modp.observed_sparse_depth import measured_coordinates, modp_valid, native_coordinates, rasterize_sparse


def pyramid_smoke(Camera):
    h, w = 128, 192
    image = torch.ones((h, w, 3), dtype=torch.float32)
    points = np.array([[.1, -.15, 2.], [.1, -.15, 3.], [-.4, .33, 2.5], [0, 0, -1]], np.float32)
    camera = Camera.init_from_dataset(0, image, image.numpy(), torch.eye(4), points,
                                      60., 65., 32.5, 47.5, .9, .8, h, w, .01, 100, 1., 0.)
    projected, depth = native_coordinates(points, camera)
    cases = modp_valid(projected, depth, w, h)
    relocated = measured_coordinates(projected - .5, w, h, w, h)
    identity = torch.from_numpy(rasterize_sparse(relocated, depth, cases, w, h))
    levels = []
    for layer in range(camera.MAX_LEVEL):
        torch.testing.assert_close(identity, camera.get_sparse_depth(layer), rtol=0, atol=0)
        levels.append(list(identity.shape))
        if layer + 1 < camera.MAX_LEVEL:
            identity = camera.downsample(identity, mode="depth")

    xy = np.array([[-.01, .2], [0., 0.], [1.2, 0.9], [1.9, .1],
                   [w-1., h-1.], [w-.9, h-1.], [0., 1.], [2., 0.]])
    depth = np.array([5., 1., 3., 7., 9., 22., 0., 18.])
    found = rasterize_sparse(xy, depth, modp_valid(xy, depth, w, h), w, h)
    assert found[0, 0] == 1 and found[0, 1] == 7 and found[h-1, w-1] == 9
    assert np.count_nonzero(found) == 4
    assert camera.downsample(torch.as_tensor(found), mode="depth")[0, 0] == 4
    np.testing.assert_allclose(measured_coordinates(np.array([[4., 2.]]), w, h, w//2, h//2), [[2.25, 1.25]])
    return dict(zero_residual_native_raster_exact=True, pyramid_shapes=levels, last_duplicate_depth=7,
                nonpositive_and_out_of_bounds_excluded=True, coarse_positive_depth_average=4,
                resized_noncentral_measurement=[2.25, 1.25])


class SpyGP:
    def __call__(self, rgb):
        self.encoder_size = list(rgb.shape[-2:])
        return {-1: rgb[:, :1]}

    def est_sparse_depth(self, covariances, anchors, depths, mean, queries, *, level):
        self.coordinates = anchors.clone(), queries.clone()
        result = torch.zeros((1, 1, queries.shape[1]), dtype=queries.dtype)
        return result, result.clone()


def fake_estimator(Estimator):
    estimator = Estimator.__new__(Estimator)
    estimator.device = "cpu"
    estimator.level = -1
    estimator.model = SpyGP()
    estimator.std_valid_threshold = .1
    return estimator


def ramp_value(coords_yx, h, w):
    x = torch.arange(w) + 20 * torch.arange(h)[:, None]
    pixels = coords_yx.flip(-1).unsqueeze(1)
    return float(F.grid_sample(x[None, None].float(), pixels, align_corners=False).flatten()[0])


def estimator_smoke(Estimator):
    rows = []
    for label in ("native", "preserve-aspect"):
        for h, w in ((128, 192), (64, 96), (32, 48)):
            estimator = fake_estimator(Estimator)
            image = torch.zeros((h, w, 3))
            query = estimator.query_tensor if label == "native" else partial(query_preserving_aspect, estimator)
            for mode, expected in (("legacy", 54.5), ("pixel-index", 44.)):
                coordinate_audit = {}
                wrapped = modp_depthcov_boundary(query, mode, audit=coordinate_audit)
                points = torch.tensor([[4.5, 2.5]])
                anchors = torch.tensor([[13.25, 9.375]])
                wrapped(image, torch.tensor([2.]), anchors, points)
                a, q = estimator.model.coordinates
                bias = .5 if mode == "pixel-index" else 0.
                sent = estimator.norm_coords((anchors-bias).flip(-1), (h,w))[None]
                torch.testing.assert_close(sent, a, rtol=0, atol=0)
                sample = ramp_value(q, h, w)
                assert abs(sample - expected) < .0001
                assert torch.equal(points, torch.tensor([[4.5, 2.5]]))
                rows.append(dict(path=label, hw=[h,w], mode=mode, ramp=sample,
                                 audit=coordinate_audit[h,w], encoder_hw=estimator.model.encoder_size))
    independent = fake_estimator(Estimator)
    px = torch.tensor([[4., 2.]])
    query_preserving_aspect(independent, torch.zeros((64,96,3)), torch.tensor([2.]), px, px)
    assert abs(ramp_value(independent.model.coordinates[1], 64, 96) - 44.) < .0001
    return rows


def history_smoke(Estimator):
    dimensions = 64, 96
    image = torch.zeros((*dimensions, 3))
    K = torch.tensor([[30., 0., 15.5], [0., 40., 22.5], [0., 0., 1.]])
    raw = torch.eye(4)
    refined = raw.clone()
    refined[0, 3] = .1
    estimator = fake_estimator(Estimator)
    audits = {}

    class Model:
        depth_cov_estimator = estimator

        def add_new_gaussians(self, camera, create_new_group=False, render_pkg=None, level=0):
            uv = torch.tensor([[4.5, 2.5]])
            return estimator.query_tensor(image, torch.tensor([2.]), uv, uv)

    def camera(index):
        return SimpleNamespace(cam_idx=index, get_raw_pose=lambda:raw, get_pose=lambda:refined,
             get_int_mat=lambda level:K, get_width_ratio=lambda level:.5, get_height_ratio=lambda level:.5,
             get_pts=lambda:np.array([[3., .2, 3.]], dtype=np.float32))

    model = Model()
    estimator.query_tensor = modp_depthcov_boundary(partial(query_preserving_aspect, estimator), "pixel-index",
                                                   audit=audits)
    rows = use_modp_depth_history(model, 2, refined=True)
    model.add_new_gaussians(camera(10), level=1)
    audits.clear()
    model.add_new_gaussians(camera(11), level=1)
    record = audits[dimensions]
    assert rows[-1]["current_anchors"] == rows[-1]["history_anchors"] == 1
    raw_anchors = torch.tensor(record["modp_anchors_xy"])
    sent = torch.tensor(record["estimator_anchors_xy"])
    torch.testing.assert_close(raw_anchors[0], torch.tensor([6., 2.5]), atol=3e-6, rtol=0)
    torch.testing.assert_close(raw_anchors[1], torch.tensor([46.5, 22.5 + 40.*.2/3.]), atol=5e-6, rtol=0)
    torch.testing.assert_close(sent, raw_anchors-.5, atol=0, rtol=0)
    assert record["estimator_query_xy"] == [[4., 2.]]
    return dict(history_refined_raster_anchors_verified=True, audit=record)


def renderer_smoke():
    from romo_gs import modp_render_control

    K = torch.tensor([[30., 0., 15.5], [0., 40., 22.5], [0., 0., 1.]])
    xyz = torch.tensor([[-11/15., -1., 2.]])
    captured = []

    def native_render(model, cam, level=0):
        vendor.rasterization(means=xyz, quats=torch.tensor([[1., 0., 0., 0.]]), scales=torch.ones((1,3)),
                             opacities=torch.ones(1), colors=torch.zeros((1,1,3)),
                             viewmats=torch.eye(4)[None], Ks=K[None], width=96, height=64,
                             rasterize_mode="classic", render_mode="RGB", sh_degree=0)

    class Hit(Exception):
        pass

    def intercept(*args):
        camera = args[-1]
        proj = project_parameters(*args)
        captured.append((camera.intrinsics.tolist(), proj[0].tolist()))
        raise Hit

    model = type("ScopeFixture", (), {"render_3dgs": native_render, "render_batch_3dgs": native_render})
    vendor = SimpleNamespace(GaussianModel=model, rasterization=lambda *a, **k: None)
    seq = SimpleNamespace(records=[{"split":"train"}], velocity=[[0,0,0]], angular=[[0,0,0]], exposure=0.)
    attach_exposure_integrated_renderer(vendor, seq, 0., "gamma22")
    with patch.object(modp_render_control, "project_parameters", intercept):
        try:
            model().render_3dgs(SimpleNamespace(cam_idx=0))
        except Hit:
            pass
    intrinsics, xy = captured[0]
    assert intrinsics == [30.,40.,15.,22.]
    np.testing.assert_allclose(xy, [[4., 2.]], rtol=0, atol=1e-6)
    return dict(active_renderer_camera_intrinsics=intrinsics, projected_integer_center=xy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.modp), str(args.modp / "DepthCov-Modified")]
    from depth_cov.depth_cov_estimator import DepthCovEstimator
    from utils_new.camera_utils import Camera

    torch.set_num_threads(2)
    save(args.output, dict(sparse_depth=pyramid_smoke(Camera), estimator=estimator_smoke(DepthCovEstimator),
                           history=history_smoke(DepthCovEstimator), renderer=renderer_smoke()))


if __name__ == "__main__":
    main()
