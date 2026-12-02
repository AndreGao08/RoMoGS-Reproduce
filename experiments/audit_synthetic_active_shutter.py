"""Check active shutter Adam on held-out views and on independent blur observations."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from audit_synthetic_five_exposure import (ARCHIVE, FIT_COUNT, NOMINAL, ROOT as PAIRED_ROOT, VALIDATION,
    camera_points, corrected_linear, mean_squared, rgb_image, scene_depth, stable_pixels, tensor, warp)
from audit_synthetic_public_motion import audit, load
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from run_synthetic_active_shutter import POSE_ROOT, ROOT, SCENES
from scripts.audit_training_views import archive_image


def assigned_camera_states(run, sequence):
    cameras = load(run / "tracked_info.json")["cameras"]
    motion = {row["dataset_index"]: row for row in load(run / "camera_motion.json")}
    states = {}
    for camera in cameras:
        uid = camera["uid"]
        idx = sequence.records[uid]["dataset_index"]
        assert sequence.records[uid]["split"] == "train" and motion[idx]["exposure_seconds"] == .020
        states[idx] = (np.asarray(camera.get("pose", camera["raw_pose"])), motion[idx])
    assert set(states) == set(motion)
    return states


def use_fixed_midpoint(camera, fitted_rotation, world_rotation, velocity, angular, exposure):
    body_to_nominal = camera.rotation.T.cpu().numpy() @ world_rotation
    linear = body_to_nominal @ velocity
    angular = fitted_rotation.T @ body_to_nominal @ angular
    return np.r_[linear, angular] * exposure


def verify_axes():
    nominal, midpoint, body = Rotation.from_rotvec([[.2, -.3, .1], [.3, .1, -.2], [-.4, .1, .3]]).as_matrix()
    source_motion = np.array([.2, -.4, .1, .8, .3, -.7])
    exposure = .020
    camera = SimpleNamespace(rotation=torch.from_numpy(nominal))
    expressed = use_fixed_midpoint(camera, midpoint, body, source_motion[:3], source_motion[3:], exposure)
    maximum = 0.
    for time in (-.5, -.2, .3, .5):
        local = nominal @ midpoint @ Rotation.from_rotvec(time * expressed[3:]).as_matrix()
        world = Rotation.from_rotvec(time * exposure * (body @ source_motion[3:])).as_matrix() @ nominal @ midpoint
        maximum = max(maximum, np.max(np.abs(local - world)))
    translation = nominal @ expressed[:3] - exposure * (body @ source_motion[:3])
    assert maximum < 1e-12 and np.abs(translation).max() < 1e-12
    return dict(max_rotation_difference=float(maximum), max_translation_difference=float(np.abs(translation).max()))


def projected_motion(points, K, rotation, center_shift, sweep):
    R = tensor(rotation)
    local = points @ R.T + tensor(center_shift)
    z = local[:, 2:]
    linear = tensor(sweep[:3])
    angular = tensor(rotation @ sweep[3:])
    motion = torch.linalg.cross(angular.expand_as(local), local - tensor(center_shift)) + linear
    return (motion[:, :2] - local[:, :2] * motion[:, 2:] / z) * K[:2] / z


def compare_reblur(scene, archive, run):
    nominal = NOMINAL / scene / "nominal"
    cfg = load(nominal / "config.json")
    manifest = Path(cfg["manifest"])
    raw_path = Path(load(run / "control.json")["manifest"])
    sequence = Sequence.manifest(manifest, .020)
    raw = Sequence.manifest(raw_path, .020)
    document = load(manifest)
    assert document["held_out_pose_alignment"] == load(raw_path)["held_out_pose_alignment"]
    assert [v["dataset_index"] for v in sequence.records] == [v["dataset_index"] for v in raw.records]
    earlier = assigned_camera_states(POSE_ROOT / scene, raw)
    current = assigned_camera_states(run, raw)
    paired = load(PAIRED_ROOT / scene / "pixel-audit.json")
    fitted = {r["dataset_index"]: r["cases"]["sweep_midpoint"] for r in paired["frames"]}
    assert set(fitted) == set(earlier) == set(current)
    exact_depth = scene in ("blurfactory", "blurtanabata")
    theta = None if exact_depth else torch.load(nominal / "map.pt", map_location="cuda", weights_only=True)["theta"]
    rows = []
    for i, record in enumerate(sequence.records):
        idx = record["dataset_index"]
        if record["split"] == "test":
            assert idx not in fitted
            continue
        obs = sequence.load(i, 0, "cuda")
        cam = replace(obs.camera, antialias=cfg["antialias"])
        scale = document["held_out_pose_alignment"]["scale"]
        depth, valid = scene_depth(scene, idx, theta, cam, cfg, scale)
        pixels, z, _ = stable_pixels(depth, valid, 1700 + idx)
        x, y = pixels[FIT_COUNT:].T
        points = camera_points(tensor(pixels[FIT_COUNT:]), tensor(z[y, x]), cam.intrinsics)
        if exact_depth:
            clear = rgb_image(VALIDATION / "deblurnerf-official-clear" / scene / f"{idx:03d}.png")
        else:
            clear = archive_image(archive, f"bad-nerf-gtK-colmap-nvs/{scene}/images_test/{idx:03d}.png")
        if scene == "blurfactory":
            reference = corrected_linear(torch.as_tensor(clear[None], device="cuda").long(), tensor(paired["factory_response"]))
        else:
            reference = tensor(clear).permute(2, 0, 1)[None].div(255).pow(2.2)
        model = fitted[idx]
        offset = np.asarray(model["offset"])
        R = Rotation.from_rotvec(offset[3:]).as_matrix()
        init = raw.records[i]
        assert init["rgb"] == record["rgb"]
        sweeps = {
            "zero": np.zeros(6),
            "initial": use_fixed_midpoint(cam, R, raw.rotations[i], init["velocity"], init["angular"], .020),
        }
        for label, states in (("shared", earlier), ("independent", current)):
            w2c, vel = states[idx]
            sweeps[label] = use_fixed_midpoint(cam, R, w2c[:3, :3].T, vel["velocity"], vel["angular"], .020)
        sweeps["paired"] = np.asarray(model["sweep"])
        predicted = warp(reference, points, tensor(np.stack(list(sweeps.values()))),
                         tensor(np.repeat(offset[None], len(sweeps), axis=0)), cam.intrinsics, "gamma22")
        error = mean_squared(predicted, obs.rgb[y, x])
        psnr = dict(zip(sweeps, (-10 * error.clamp_min(1e-12).log10()).tolist(), strict=True))
        assert abs(psnr["paired"] - model["check_psnr"]) < .003, (scene, idx, psnr["paired"], model["check_psnr"])
        paired_flow = projected_motion(points, cam.intrinsics, R, offset[:3], sweeps["paired"])
        displacement = {}
        for name in ("initial", "shared", "independent"):
            flow = projected_motion(points, cam.intrinsics, R, offset[:3], sweeps[name])
            if (flow * paired_flow).sum() < 0:
                flow = -flow
            displacement[name] = float((flow - paired_flow).norm(dim=-1).median())
        rows.append(dict(dataset_index=idx, pixels=len(points), psnr=psnr, displacement_vs_paired=displacement))
    return dict(frames=rows, mean_psnr=average([r["psnr"] for r in rows]),
                mean_displacement_vs_paired=average([r["displacement_vs_paired"] for r in rows]))


if __name__ == "__main__":
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    device = torch.device("cuda")
    metrics = Metrics(True, device)
    previous = load(POSE_ROOT / "matched-pose-adam-audit.json")
    cases = {}
    with torch.inference_mode(), ZipFile(ARCHIVE) as archive:
        for scene in SCENES:
            path = ROOT / scene
            paired_run = POSE_ROOT / scene
            provenance = load(path / "active-shutter-control.json")
            assert provenance["paired_run"] == str(paired_run) and provenance["motion_adam"] == "per-camera"
            assert provenance["pose_implementation_sha256"] == load(paired_run / "pose-adam-ablation.json")["candidate_sha256"]
            assert provenance["pose_implementation_sha256"] == sha256(Path("romo_gs/modp_render_control.py").read_bytes()).hexdigest()
            verified = audit(scene, "joint", metrics, device, run_directory=path, motion_adam="per-camera")
            earlier = previous["per_scene"][scene]["active"]
            reblur = compare_reblur(scene, archive, path)
            assert verified["train_frames"] == earlier["train_frames"] == len(reblur["frames"])
            cases[scene] = dict(shared=earlier, independent=verified, reblur=reblur)
            print(scene, verified["sharp"], reblur["mean_psnr"], flush=True)
    means = {}
    for mode in ("shared", "independent"):
        rows = [data[mode] for data in cases.values()]
        means[mode] = dict(sharp=average([r["sharp"] for r in rows]), gaussians=mean(r["gaussians"] for r in rows),
                           mapping_seconds=mean(r["mapping_seconds"] for r in rows),
                           training_psnr=average([r["fit"]["training_psnr"] for r in rows]))
    for key in ("mean_psnr", "mean_displacement_vs_paired"):
        means[key] = average([r["reblur"][key] for r in cases.values()])
    experiment = dict(per_scene=cases, scene_means=means, axes_check=verify_axes(),
                      optimizer_check=load(ROOT / "optimizer-check-cuda.json"))
    (ROOT / "matched-shutter-audit.json").write_text(json.dumps(experiment, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2), flush=True)
