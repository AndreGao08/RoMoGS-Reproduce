"""Re-render the blurred training views with the saved cameras and shutters.

For time shutters, compare a sharp view, a single ellipse, the saved
approximation and four independently sorted intervals. The temporal model
moves a shared ellipse to four sample times. The shared model uses four
interval-specific ellipses with one depth order. The linear_only control
drops the MLP residual in the saved renderer. Historical snapshots keep
their original comparisons. All scores use frozen maps and training RGB.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from romo_gs.cuda_renderer import project_shutter_nodes, rasterize
from romo_gs.frozen_map import load_splats
from romo_gs.geometry import eval_sh, se3_exp
from romo_gs.mapping_io import COLOR_TRANSFER, ONLINE_DIR, load_native_sequence, write_json
from romo_gs.ode import ODEConfig
from romo_gs.protocol import SCENES
from romo_gs.render import tile_lists
from romo_gs.shutter import render_ode
from romo_gs.stream_mapping import project_shutter, render_visibility
from romo_gs.time_shutter import TimeShutter, exposure_moments


def time_renderer(control):
    """Recover the saved footprint model. Both four-time renderers share one depth order."""
    trainer = control["trainer"]
    model = {"stream": "ellipse", "refine": "layered"}[trainer]
    if trainer == "stream" and control.get("online_approximation") == "regressed_motion_shared_ellipse":
        if control.get("transmissions") != 4 or not control.get("shared_depth_order"):
            raise ValueError("Expected four transmissions with shared depth order")
        model = "temporal"
    elif control.get("shared_depth_order"):
        model = "shared"
    elif control.get("transmissions") == 2:
        model = "dual"
    if control["shutter_intervals"] != (1 if model in ("ellipse", "dual") else 4):
        raise ValueError("Unexpected shutter interval count")
    return model


def compose_poses(view, twists):
    rb, tb = se3_exp(twists)
    return view.rotation @ rb, view.center + tb @ view.rotation.T


def time_poses(shutter, movement, view):
    """Verify both saved motion components, then apply the full twist once to the saved midpoint."""
    if movement["node_times"] != [0., .25, .5, .75, 1.] or movement["exposure_seconds"] != view.exposure:
        raise ValueError("Inconsistent shutter timing")
    code = view.center.new_tensor(movement["condition_code"])
    velocity = code.new_tensor(movement["velocity"] + movement["angular"])
    if (code.shape != (ODEConfig().ode_cond_dim,) or velocity.shape != (6,) or not torch.isfinite(code).all()
            or not torch.allclose(code[:6], velocity * view.exposure)):
        raise ValueError("Inconsistent shutter code and velocity")
    twists = shutter(code)
    saved = code.new_tensor(movement["residual_body_twists"])
    residuals = twists - (shutter.times[::2] - .5) * code[:6]
    if saved.shape != twists.shape or not torch.allclose(residuals, saved, atol=1e-6):
        raise ValueError("Saved residual twists disagree with the time field")
    return compose_poses(view, twists)


def time_ellipse(splats, colors, poses, view):
    nodes = project_shutter_nodes(splats["means"], splats["quats"], splats["scales"].exp(),
                                  *poses, view.intrinsics, view.height, view.width)
    xy, z, cov, conic, gain = exposure_moments(*nodes)
    alpha = splats["opacities"].sigmoid() * gain
    z = torch.where(alpha >= 1/255, z, 0.)
    r2 = (2*(255*alpha).clamp_min(1.).log()).clamp(min=.01, max=3.5**2)
    return xy, conic, torch.zeros_like(xy), z, alpha, colors, cov * (r2[:, None] / 3.5**2)


def predictions(splats, colors, view, ticks, movement, shutter, replay):
    """Compare exposure models at a common camera midpoint."""
    means = splats["means"]
    quats, scales, opacities = (splats[k] for k in ("quats", "scales", "opacities"))

    def chord(displacement, moments=False):
        projection, _ = project_shutter(
            view.rotation, view.center, view.intrinsics, view.height, view.width, ticks, displacement,
            means, quats, scales, opacities, colors, moments=moments)
        return projection

    def composite(projection, exposure=0.):
        xy, _, sweep, z, _, _, bound = projection
        tiles = tile_lists(xy, sweep, z, bound, exposure, view.height, view.width, 8, compact=True)
        mode = "analytic" if exposure else "sharp"
        return rasterize(projection, tiles, view.height, view.width, exposure, mode, 5, None, COLOR_TRANSFER).rgb

    def render_time(poses, model):
        if model in ("dual", "shared", "temporal"):
            return render_visibility(splats, colors, poses, view, intervals=model == "shared",
                                     temporal=model == "temporal")[0].rgb
        if model == "ellipse":
            return composite(time_ellipse(splats, colors, poses, view))
        if model != "layered":
            raise ValueError("Unknown time shutter renderer")
        layered, _ = render_ode(means, quats, scales.exp(), opacities.sigmoid(), colors, poses,
                                view, ODEConfig(), COLOR_TRANSFER)
        return layered.rgb

    yield "sharp", composite(chord(means.new_zeros(6)))
    if shutter is None:
        motion = means.new_tensor(movement["velocity"] + movement["angular"]) * movement["exposure_seconds"]
        yield "ellipse", composite(chord(motion, moments=True))
        yield "integral", composite(chord(motion), 1.)
    else:
        poses = time_poses(shutter, movement, view)
        yield "ellipse", render_time(poses, "ellipse")
        if replay in ("dual", "shared", "temporal"):
            yield replay, render_time(poses, replay)
        yield "layered", render_time(poses, "layered")
        # Keep the optimized linear sweep and midpoint. Only remove the MLP term.
        sweep = means.new_tensor(movement["condition_code"][:6])
        yield "linear_only", render_time(compose_poses(view, ticks * sweep), replay)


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
    shutter = replay = None
    if control.get("exposure_model") == "time_shutter":
        shutter = TimeShutter.load(folder, means.device).eval()
        replay = time_renderer(control)
    ticks = torch.arange(-2, 3, device=means.device)[:, None] * .25
    frames = []
    for i, record, movement in zip(sequence.train_ids, poses, motions, strict=True):
        if i != record["uid"] or i != movement["dataset_index"]:
            raise ValueError("Expected training views in capture order")
        obs = sequence.load(i, 0, "cuda")
        mat = means.new_tensor(record["pose"])
        rotation = mat[:3, :3].T
        center = -(rotation @ mat[:3, 3])
        view = replace(obs.camera, rotation=rotation, center=center, antialias=True)
        colors = eval_sh(degree, coeffs, F.normalize(means - center, dim=-1))
        psnr = {}
        for name, rgb in predictions(splats, colors, view, ticks, movement, shutter, replay):
            psnr[name] = float(-10 * torch.log10((rgb - obs.rgb).square().mean().clamp_min(1e-12)))
        frames.append(dict(frame=sequence.records[i]["physical_dataset_index"], psnr=psnr))
    result = dict(frames=frames, mean={key: np.mean([v["psnr"][key] for v in frames]) for key in frames[0]["psnr"]})
    if shutter is not None:
        result["replay_model"] = replay
    return result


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
    means = {}
    for stage in ("online", "offline"):
        if all(stage in scene for scene in scenes.values()):
            rows = [scene[stage]["mean"] for scene in scenes.values()]
            if any(row.keys() != rows[0].keys() for row in rows):
                parser.error("Cannot average mixed shutter models at the same stage")
            means[stage] = {k: np.mean([row[k] for row in rows]) for k in rows[0]}
    write_json(args.experiment / "shutter.json", dict(
        metric="PSNR vs. blurred training RGB (dB), frozen map and camera parameters",
        equal_weight_scene_means=means, scenes=scenes))


if __name__ == "__main__":
    main()
