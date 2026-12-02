"""Check the public MODP LoG sampling directions on matched high-frequency image patches."""

import argparse
from pathlib import Path

import torch

from romo_gs.losses import log_response, ssim_map
from romo_gs.modp_render_control import depth_based_init_weights, use_depth_based_initialization
from scripts.fit_modp_reprojection_gauge import save


def audit():
    height, width = 48, 96
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    target = ((x // 4 + y // 4) % 2).float().unsqueeze(-1).repeat(1, 1, 3)
    rendered = torch.where((x < width // 2).unsqueeze(-1), target, 1 - target)
    sparse = torch.zeros(height, width)
    sparse[16, 16] = sparse[16, 64] = 1
    intact = slice(8, height - 8), slice(8, 40)
    inverted = slice(8, height - 8), slice(56, 88)
    response = log_response(target).clamp(0, 1)
    torch.testing.assert_close(response[intact], response[inverted], rtol=0, atol=0)
    structure = ssim_map(rendered, target)
    assert structure[intact].mean() > .99
    assert structure[inverted].max() < 0

    class Camera:
        cam_idx = 1

        def get_gt_image(self, level):
            assert level == 0
            return target

        def get_sparse_depth(self, level):
            assert level == 0
            return sparse

        def get_width(self, level):
            return width

        def get_height(self, level):
            return height

    class Model:
        device = "cpu"
        extra_pts_num = 1200
        densification_mode = "adaptive_semi-dense_extra-pts"

        def add_new_gaussians(self, cam, create_new_group=False, render_pkg=None, level=0, dense_pixels=None):
            return dense_pixels

    checked = {}
    for weighting in ("dssim", "ssim"):
        weights = depth_based_init_weights(target, rendered, sparse, weighting)
        fitted, mismatched = float(weights[intact].sum()), float(weights[inverted].sum())
        assert weights[16, 16] == weights[16, 64] == 0
        if weighting == "dssim":
            original = (response * ((1 - structure) / 2).clamp(0, 1)).masked_fill(sparse > 0, 0)
            torch.testing.assert_close(weights, original, rtol=0, atol=0)
            assert mismatched > 100 * fitted
        else:
            assert fitted > 1 and mismatched == 0
        model, startup = Model(), []
        calls = use_depth_based_initialization(model, weighting, startup=startup)
        rng = torch.random.get_rng_state()
        assert model.add_new_gaussians(Camera()) is None
        assert torch.equal(rng, torch.random.get_rng_state())
        assert startup == [dict(index=1, level=0, dense_pixel_budget=1200,
                                strategy="native_uniform_without_replacement")]
        chosen = model.add_new_gaussians(Camera(), render_pkg={"render": rendered})
        assert len(chosen.unique()) == len(chosen) == calls[0]["candidates"]
        assert (weights.flatten()[chosen] > 0).all() and (sparse.flatten()[chosen] == 0).all()
        sampled = torch.zeros_like(weights, dtype=torch.bool)
        sampled.flatten()[chosen] = True
        n_fitted, n_mismatched = int(sampled[intact].sum()), int(sampled[inverted].sum())
        if weighting == "dssim":
            assert n_mismatched > n_fitted
        else:
            assert n_fitted > 0 and n_mismatched == 0
        checked[weighting] = dict(fitted_weight_sum=fitted, mismatched_weight_sum=mismatched,
                                  fitted_draws=n_fitted, mismatched_draws=n_mismatched,
                                  total_draws=len(chosen), startup=startup)
    return dict(block_log_sum=float(response[intact].sum()), fitted_ssim=float(structure[intact].mean()),
                mismatched_ssim=float(structure[inverted].mean()), cases=checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    torch.set_num_threads(2)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, audit())
