"""Measure actual depth accuracy inside the opaque Factory mask."""

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import torch

from audit_public_coverage_bound import BASELINE, ROOT, linear_model, sharp_linear
from audit_synthetic_public_backend import config, load, load_model
from romo_gs.color import encode_display
from romo_gs.cuda_renderer import rasterize
from romo_gs.geometry import Camera, project_parameters
from romo_gs.render import tile_lists
from romo_gs.sequence import Sequence
from verify_factory_reference_depth import depth_image, stable


def depth_moments(model, camera):
    projection = project_parameters(*model, camera)
    depth = projection[3]
    h, w = camera.height, camera.width
    tiles = tile_lists(projection[0], projection[2], depth, projection[6], 0., h, w, 8, compact=True)
    moments = []
    options = {"expected_depth": True}
    for values in (depth, depth.square()):
        current = (*projection[:3], values, *projection[4:])
        output = rasterize(current, tiles, h, w, 0., "sharp", 5, None, "encoded", **options)
        moments.append(output)
    first, second = moments
    torch.testing.assert_close(first.coverage, second.coverage, rtol=0., atol=0.)
    assert first.expected_depth is not None and second.expected_depth is not None
    return first, second.expected_depth


def check(device):
    def tensor(v):
        return torch.tensor(v, device=device, dtype=torch.float32)

    c = Camera(tensor([10, 10, 8, 8]), torch.eye(3, device=device),
               tensor([0, 0, 0]), tensor([0, 0, 0]), tensor([0, 0, 0]), 0., 16, 16)
    basis = torch.eye(3, device=device).expand(2, -1, -1) * .05
    model = tensor([[0, 0, 1], [0, 0, 3]]), basis, tensor([.6, .5]), tensor([[0, 0, 0], [0, 0, 0]])
    first, second = depth_moments(model, c)
    expected = tensor([.8, (.6 + .2 * 3) / .8, (.6 + .2 * 9) / .8])
    found = torch.stack((first.coverage[8, 8], first.expected_depth[8, 8], second[8, 8]))
    torch.testing.assert_close(found, expected, atol=1e-6, rtol=0.)
    return float((found - expected).abs().max())


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda")
    scene = "blurfactory"
    run = BASELINE / scene
    control = load(run / "control.json")
    manifest = Path(control["manifest"])
    seq = Sequence.manifest(manifest)
    scale = load(manifest)["held_out_pose_alignment"]["scale"]
    transfer = control["color_transfer"]
    model = linear_model(load_model(run, device), transfer)
    observed = []
    with torch.inference_mode():
        check_error = check(device)
        for i, record in enumerate(seq.records):
            if record["split"] != "test":
                continue
            number = record["dataset_index"]
            sample = seq.load(i, 0, device)
            truth = depth_image(number)
            camera = replace(sample.camera, antialias=config(run)["Model"]["use_anti_aliasing"])
            first, second = depth_moments(model, camera)
            reference = sample.rgb.new_tensor(truth)
            screen = (first.coverage >= .9) & torch.tensor(stable(truth), device=device)
            assert screen.any()
            var = (second - first.expected_depth.square()).clamp_min(0).sqrt() * scale
            ratio = (first.expected_depth * scale - reference).abs() / reference.clamp_min(.05)
            spreads = var / reference.clamp_min(.05)
            rgb = encode_display(first.rgb, transfer).clamp(0, 1)
            error = (rgb - sample.reference).square().mean(-1)
            equality = sharp_linear(model, camera)
            torch.testing.assert_close(equality.rgb, first.rgb, rtol=0, atol=1e-7)
            groups = {}
            for name, mask in (
                ("all", screen),
                ("depth_within_five_percent", screen & (ratio < .05)),
                ("depth_error_over_five_percent", screen & (ratio >= .05)),
                ("spread_over_five_percent", screen & (spreads >= .05)),
            ):
                groups[name] = dict(pixels=int(mask.sum()), rgb_squared_error=float(error[mask].sum()))
            observed.append(dict(dataset_index=number, groups=groups,
                                 median_depth_error=float(ratio[screen].median()),
                                 median_depth_spread=float(spreads[screen].median()),
                                 eligible_pixel_fraction=float(screen.float().mean())))
    totals = {}
    for name in observed[0]["groups"]:
        totals[name] = {k: sum(r["groups"][name][k] for r in observed) for k in ("pixels", "rgb_squared_error")}
    (ROOT / "factory-opaque-depth-audit.json").write_text(json.dumps(dict(
        totals=totals, per_frame=observed, depth_two_layer_check=check_error,
        mean_median_relative_depth_error=mean(r["median_depth_error"] for r in observed),
        mean_median_relative_depth_spread=mean(r["median_depth_spread"] for r in observed),
    ), indent=2, allow_nan=False) + "\n")
    print(totals)


if __name__ == "__main__":
    main()
