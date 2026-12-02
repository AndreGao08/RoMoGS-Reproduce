"""Bound the part of the held-out residual attributable to transmitted background."""

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import torch

from audit_synthetic_public_backend import config, load, load_model
from romo_gs.color import decode_display, encode_display
from romo_gs.cuda_renderer import rasterize
from romo_gs.geometry import project_parameters
from romo_gs.render import tile_lists
from romo_gs.sequence import Sequence
from run_synthetic_active_shutter import ROOT as BASELINE, SCENES
from run_synthetic_public_backend import ROOT as PUBLIC


ROOT = PUBLIC / "coverage-and-appearance"


def linear_model(model, transfer):
    return (*model[:3], decode_display(model[3], transfer))


def sharp_linear(model, camera):
    projection = project_parameters(*model, camera)
    tiles = tile_lists(projection[0], projection[2], projection[3], projection[6], 0.,
                       camera.height, camera.width, 8, compact=True)
    return rasterize(projection, tiles, camera.height, camera.width, 0.,
                     "sharp", 5, None, "encoded")


def psnr(x, y):
    return -10 * float((x-y).square().mean().clamp_min(1e-12).log10())


def inspect(scene, device):
    archive = BASELINE / scene
    control = load(archive / "control.json")
    saved = load(archive / "summary.json")
    seq = Sequence.manifest(Path(control["manifest"]))
    transfer = control["color_transfer"]
    antialias = config(archive)["Model"]["use_anti_aliasing"]
    model = linear_model(load_model(archive, device), transfer)
    assert len(model[0]) == saved["gaussians"]
    rows = []
    for index, record in enumerate(seq.records):
        if record["split"] != "test":
            continue
        obs = seq.load(index, 0, device)
        cam = replace(obs.camera, antialias=antialias)
        out = sharp_linear(model, cam)
        prediction = encode_display(out.rgb, transfer).clamp(0, 1)
        target = obs.reference
        assert torch.equal(target, obs.rgb) and cam.exposure == 0
        error = (prediction-target).square().mean(-1)
        support = out.coverage
        a = (support < .5)
        b = (support >= .5) & (support < .9)
        c = (support >= .9)
        sum_error = float(error.sum())
        bins = {}
        for name, mask in (("low", a), ("medium", b), ("high", c)):
            bins[name] = dict(pixels=int(mask.sum()), error_sum=float(error[mask].sum()))
        assert sum(row["pixels"] for row in bins.values()) == target.shape[0]*target.shape[1]
        assert abs(sum(row["error_sum"] for row in bins.values()) - sum_error) < 1e-5 * sum_error
        # A hypothetical independent RGB background in [0,1] linear radiance
        # chooses the closest color available with the foreground fixed.
        goal = decode_display(target, transfer)
        upper = out.rgb + (1 - support[..., None])
        corrected = torch.maximum(torch.minimum(goal, upper), out.rgb)
        best_bg = encode_display(corrected, transfer).clamp(0, 1)
        best_bg_psnr = psnr(best_bg, target)
        unit_alpha = (out.rgb / support[..., None].clamp_min(1e-8)).where(
            support[..., None] > 0, out.rgb)
        unit_psnr = psnr(encode_display(unit_alpha, transfer).clamp(0, 1), target)
        actual = psnr(prediction, target)
        holdout = record["dataset_index"]
        assert best_bg_psnr >= actual - 1e-5
        assert abs(actual - next(r["psnr"] for r in saved["per_view"] if r["dataset_index"] == holdout)) < .002
        best_low = -10 * float((error[c].sum() / error.numel()).clamp_min(1e-12).log10())
        rows.append(dict(dataset_index=holdout, actual_psnr=actual, oracle_background_psnr=best_bg_psnr,
                         unit_alpha_psnr=unit_psnr, oracle_low_and_medium_psnr=best_low,
                         coverage_bins=bins, total_pixels=error.numel(), sum_squared_error=sum_error))
    assert [row["dataset_index"] for row in rows] == [0, 8, 16, 24, 32]
    stats = {}
    for key in ("low", "medium", "high"):
        stats[key] = dict(
            pixel_fraction=sum(row["coverage_bins"][key]["pixels"] for row in rows) /
            sum(row["total_pixels"] for row in rows),
            error_fraction=sum(row["coverage_bins"][key]["error_sum"] for row in rows) /
            sum(row["sum_squared_error"] for row in rows),
        )
    scores = {key: mean(row[key] for row in rows) for key in
              ("actual_psnr", "oracle_background_psnr", "unit_alpha_psnr", "oracle_low_and_medium_psnr")}
    return dict(bins=stats, **scores, per_frame=rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        cases = {scene: inspect(scene, "cuda") for scene in SCENES}
    output = {key: mean(row[key] for row in cases.values()) for key in
              ("actual_psnr", "oracle_background_psnr", "unit_alpha_psnr", "oracle_low_and_medium_psnr")}
    output["high_coverage_error_fraction"] = mean(row["bins"]["high"]["error_fraction"] for row in cases.values())
    output["high_coverage_pixel_fraction"] = mean(row["bins"]["high"]["pixel_fraction"] for row in cases.values())
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "heldout-coverage-bound.json").write_text(json.dumps(dict(scene_means=output, per_scene=cases),
                                                                 indent=2, allow_nan=False) + "\n")
    print(output)
