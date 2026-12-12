"""Compare midpoint and layered ODE shutters on frozen maps and saved trajectory nodes.

The reference composites an independent sharp view at every sample. Times
cover the differentiable RGB render, training-image MSE and its backward
pass, excluding the ODE network, optimizer and reference calculation.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import torch
import torch.nn.functional as F

from romo_gs.cuda_renderer import rasterize
from romo_gs.frozen_map import load_splats
from romo_gs.geometry import basis_from_quaternion, eval_sh, project_parameters, se3_exp
from romo_gs.mapping_io import COLOR_TRANSFER, load_native_sequence, write_json
from romo_gs.ode import ODEConfig, curve, pose_nodes
from romo_gs.render import tile_lists
from romo_gs.shutter import render_ode


def psnr(x, y):
    return float(-10 * (x - y).square().mean().clamp_min(1e-14).log10())


@torch.no_grad()
def reference(splats, colors, view, nodes, samples):
    """Interpolate each half in twist space and compose the saved body velocity first."""
    means = splats["means"]
    basis = basis_from_quaternion(splats["quats"], splats["scales"].exp())
    opacity = splats["opacities"].sigmoid()
    speed = torch.cat((view.velocity, view.angular))
    rgb = coverage = numerator = 0.
    for j in range(samples):
        t = (j + .5) / samples
        half = int(t >= .5)
        rb, tb = se3_exp(((t - .5) * view.exposure) * speed)
        r, p = se3_exp(curve(*nodes[2*half:2*half+3], 2*t - half))
        base = view.rotation @ rb
        cam = replace(view, rotation=base @ r, center=view.center + view.rotation @ tb + base @ p, exposure=0.)
        proj = project_parameters(means, basis, opacity, colors, cam)
        tiles = tile_lists(proj[0], proj[2], proj[3], proj[6], 0., cam.height, cam.width, 8, compact=True)
        image = rasterize(proj, tiles, cam.height, cam.width, 0., "sharp", 5, None, COLOR_TRANSFER,
                          expected_depth=True)
        rgb += image.rgb
        coverage += image.coverage
        numerator += image.expected_depth * image.coverage
    return rgb / samples, coverage / samples, numerator / coverage.clamp_min(1e-8)


def measure(render, splats, nodes, target, ref, valid, repeat):
    rgb, coverage, depth = ref
    with torch.no_grad():
        image = render(True)
        error = (image.expected_depth[valid] - depth[valid]) / depth[valid]
        stats = dict(training_psnr=psnr(image.rgb, target), rgb_psnr_to_reference=psnr(image.rgb, rgb),
                     coverage_mae=float((image.coverage - coverage).abs().mean()),
                     depth_absrel=float(error.abs().mean()), depth_rmsrel=float(error.square().mean().sqrt()))
    events = []
    for _ in range(repeat + 3):
        splats.zero_grad(set_to_none=True)
        nodes.grad = None
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        loss = (render(False).rgb - target).square().mean()
        middle.record()
        loss.backward()
        end.record()
        events.append((start, middle, end))
    torch.cuda.synchronize()
    if any(x.grad is None or not torch.isfinite(x.grad).all() for x in (*splats.values(), nodes)):
        raise RuntimeError("Missing or nonfinite Gaussian or trajectory gradient")
    stats["twist_grad_norm"] = float(nodes.grad.norm())
    for key, i, j in (("forward_ms", 0, 1), ("backward_ms", 1, 2), ("total_ms", 0, 2)):
        stats[key] = median(row[i].elapsed_time(row[j]) for row in events[3:])
    return stats


def compare(path, args):
    manifest, folder = path / "input/sequence.json", path / "map"
    seq = load_native_sequence(manifest)
    control = json.loads((folder / "control.json").read_text())
    if (control["manifest_sha256"] != sha256(manifest.read_bytes()).hexdigest() or
            control["trainer"] != "offline" or control["exposure_model"] != "ode" or
            control["color_transfer"] != COLOR_TRANSFER):
        raise ValueError(f"Expected a matching offline ODE snapshot in {folder}")
    poses = json.loads((folder / "tracked_info.json").read_text())["cameras"]
    motions = json.loads((folder / "camera_motion.json").read_text())
    for i, pose, motion in zip(seq.train_ids, poses, motions, strict=True):
        if i != pose["uid"] or i != motion["dataset_index"] or motion["node_times"] != [0., .25, .5, .75, 1.]:
            raise ValueError(f"Inconsistent training camera or shutter times in {folder}")
    pairs = sorted(zip(poses, motions), key=lambda p: abs(p[1]["residual_body_twists"][-1][2]
                                                        - p[1]["residual_body_twists"][0][2]))
    digest = sha256((folder / "point_cloud.ply").read_bytes()).hexdigest()
    splats = torch.nn.ParameterDict(load_splats(folder, "cuda"))
    means, degree = splats["means"], control["active_sh_degree"]
    for pose, motion in pairs if args.all else (pairs[len(pairs)//2], pairs[-1]):
        i = pose["uid"]
        obs = seq.load(i, 0, "cuda")
        view = replace(obs.camera, velocity=means.new_tensor(motion["velocity"]),
                       angular=means.new_tensor(motion["angular"]), antialias=True)
        if motion["exposure_seconds"] != view.exposure:
            raise ValueError("Saved exposure differs from the training observation")
        nodes = means.new_tensor(motion["residual_body_twists"], requires_grad=True)

        def colors(center):
            coeffs = torch.cat((splats["sh0"], splats["sh_rest"][:, :(degree+1)**2-1]), 1)
            return eval_sh(degree, coeffs, F.normalize(means - center, dim=-1))

        with torch.no_grad():
            rotation, center = pose_nodes(view, nodes)
            for key, r, c in (("raw_pose", view.rotation, view.center), ("pose", rotation[2], center[2])):
                saved = means.new_tensor(pose[key])
                torch.testing.assert_close(r.T, saved[:3, :3], atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(-(r.T @ c), saved[:3, 3], atol=2e-6, rtol=1e-5)
            ref = reference(splats, colors(center[2]), view, nodes, args.samples)
            valid = (ref[1] > .1) & (ref[2] > .02)
            if not valid.any():
                raise ValueError("No covered reference depths")
            row = dict(scene=path.name.removeprefix("blur"), slot=i, frame=seq.records[i]["physical_dataset_index"],
                       map_sha256=digest, gaussians=len(means), axial_shift=float((center[-1]-center[0]) @ rotation[2, :, 2]),
                       reference_training_psnr=psnr(ref[0], obs.rgb), depth_valid_fraction=float(valid.float().mean()))
        for name, cfg in (("midpoint", ODEConfig(ode_midpoint=True)), ("layered", ODEConfig())):
            def render(expected_depth):
                poses = pose_nodes(view, nodes)
                return render_ode(means, splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(),
                                  colors(poses[1][2]), poses, view, cfg, COLOR_TRANSFER,
                                  expected_depth=expected_depth)[0]

            row[name] = measure(render, splats, nodes, obs.rgb, ref, valid, args.repeat)
        print(path.name, row["frame"], row["midpoint"]["total_ms"], row["layered"]["total_ms"], flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+", help="Scene directories with input/sequence.json and map/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=41)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--all", action="store_true", help="Use all training views instead of median and maximum")
    args = parser.parse_args()
    if min(args.samples, args.repeat) < 1:
        parser.error("Sample and timing counts must be positive")
    frames = [row for scene in args.scenes for row in compare(scene, args)]
    averages = {name: {k: mean(row[name][k] for row in frames) for k in frames[0][name]}
                for name in ("midpoint", "layered")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(samples=args.samples, repeat=args.repeat, device=torch.cuda.get_device_name(),
                                 selection="all" if args.all else "median and maximum absolute residual twist z change",
                                 frames=frames, mean=averages))
    print(averages)


if __name__ == "__main__":
    main()
