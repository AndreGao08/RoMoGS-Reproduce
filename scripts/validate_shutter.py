"""Re-render the blurred training views with the saved cameras and three shutters.

This diagnostic compares the observation models on a frozen map. It does not
optimize the test cameras or estimate sharp-view generalization.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from romo_gs.cuda_renderer import rasterize
from romo_gs.frozen_map import load_splats
from romo_gs.geometry import eval_sh
from romo_gs.mapping_io import COLOR_TRANSFER, ONLINE_DIR, load_native_sequence, write_json
from romo_gs.protocol import SCENES
from romo_gs.render import tile_lists
from romo_gs.stream_mapping import project_shutter


@torch.no_grad()
def score(folder, manifest, sequence):
    control = json.loads((folder / "control.json").read_text())
    if control["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Mismatched camera sequence")
    splats = load_splats(folder, "cuda")
    means = splats["means"]
    degree = control.get("active_sh_degree", 0)
    coeffs = torch.cat((splats["sh0"], splats["sh_rest"][:, :(degree+1)**2-1]), dim=1)
    poses = json.loads((folder / "tracked_info.json").read_text())["cameras"]
    motions = json.loads((folder / "camera_motion.json").read_text())
    ticks = torch.arange(-2, 3, device=means.device)[:, None] * .25
    frames = []
    for i, record, movement in zip(sequence.train_ids, poses, motions, strict=True):
        if i != record["uid"] or i != movement["dataset_index"]:
            raise ValueError("Expected training views in capture order")
        obs = sequence.load(i, 0, "cuda")
        view = obs.camera
        height, width = view.height, view.width
        mat = means.new_tensor(record["pose"])
        rotation = mat[:3, :3].T
        center = -(rotation @ mat[:3, 3])
        colors = eval_sh(degree, coeffs, F.normalize(means - center, dim=-1))
        motion = means.new_tensor(movement["velocity"] + movement["angular"]) * movement["exposure_seconds"]
        psnr = {}
        for name in ("sharp", "ellipse", "integral"):
            displacement = torch.zeros_like(motion) if name == "sharp" else motion
            projection, _ = project_shutter(
                rotation, center, view.intrinsics, height, width, ticks, displacement,
                means, splats["quats"], splats["scales"], splats["opacities"], colors,
                moments=name == "ellipse")
            xy, _, sweep, z, _, _, bound = projection
            exposure = float(name == "integral")
            tiles = tile_lists(xy, sweep, z, bound, exposure, height, width, 8, compact=True)
            mode = "analytic" if exposure else "sharp"
            prediction = rasterize(projection, tiles, height, width, exposure, mode, 5, None, COLOR_TRANSFER)
            psnr[name] = float(-10 * torch.log10((prediction.rgb - obs.rgb).square().mean().clamp_min(1e-12)))
        frames.append(dict(frame=sequence.records[i]["physical_dataset_index"], psnr=psnr))
    return dict(frames=frames, mean={key: np.mean([v["psnr"][key] for v in frames]) for key in frames[0]["psnr"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    scenes = {}
    for name in SCENES:
        root = args.experiment / name
        if not root.exists():
            continue
        manifest = root / "input/sequence.json"
        sequence = load_native_sequence(manifest)
        scenes[name] = {}
        for stage, folder in (("online", root / "map" / ONLINE_DIR), ("offline", root / "map")):
            if (folder / "summary.json").exists():
                scenes[name][stage] = score(folder, manifest, sequence)
                print(name, stage, scenes[name][stage]["mean"], flush=True)
    if not scenes or not all("online" in row for row in scenes.values()):
        parser.error("Expected at least one complete online snapshot")
    means = {stage: {k: np.mean([scene[stage]["mean"][k] for scene in scenes.values()])
                     for k in ("sharp", "ellipse", "integral")}
             for stage in ("online", "offline") if all(stage in scene for scene in scenes.values())}
    write_json(args.experiment / "shutter.json", dict(
        metric="PSNR vs. blurred training RGB (dB), frozen map and camera parameters",
        equal_weight_scene_means=means, scenes=scenes))


if __name__ == "__main__":
    main()
