"""Check the original synthetic split and replay sharp views from exported MODP maps."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from plyfile import PlyData
import torch
import yaml

from romo_gs.cuda_renderer import rasterize
from romo_gs.geometry import project_parameters, sh0_rgb
from romo_gs.modp_render_control import basis_from_quaternion
from romo_gs.render import tile_lists
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from run_synthetic_public_backend import BASE, HELD_OUT, ROOT, SCENES, VARIANTS


PAPER = dict(psnr=25.148, ssim=.799, lpips=.179, gaussians=75813, mapping_seconds=41.68)


def load(path):
    return json.loads(path.read_text())


def config(path):
    params = yaml.safe_load((path / "config.yaml").read_text())
    params["Results"].pop("save_dir")
    return params


def load_model(run, device, *, ply_path=None):
    points = PlyData.read(run / "point_cloud.ply" if ply_path is None else ply_path)["vertex"]

    def fields(*names):
        return torch.as_tensor(np.column_stack([points[name] for name in names]), dtype=torch.float32, device=device)

    center = fields("x", "y", "z")
    scales = fields("scale_0", "scale_1", "scale_2").exp()
    basis = basis_from_quaternion(fields("rot_0", "rot_1", "rot_2", "rot_3"), scales)
    opacity = fields("opacity").flatten().sigmoid()
    rgb = sh0_rgb(fields("f_dc_0", "f_dc_1", "f_dc_2"))
    return center, basis, opacity, rgb


def render_model(model, camera, transfer):
    exposure = camera.exposure
    mode = "analytic" if exposure > 0 else "sharp"
    proj = project_parameters(*model, camera)
    tiles = tile_lists(proj[0], proj[2], proj[3], proj[6], exposure, camera.height, camera.width, 8, compact=True)
    return rasterize(proj, tiles, camera.height, camera.width, exposure, mode, 5, None, transfer).rgb.clamp(0, 1)


def sharp_views(run, sequence, tests, control, antialias, metrics, device, *, model=None):
    if model is None:
        model = load_model(run, device)
    records = []
    for index in tests:
        obs = sequence.load(index, 0, device)
        assert obs.camera.exposure == 0 and obs.reference is not None
        assert torch.equal(obs.reference, obs.rgb)
        assert (obs.camera.width, obs.camera.height) == (600, 400)
        camera = replace(obs.camera, antialias=antialias)
        image = render_model(model, camera, control["color_transfer"])
        records.append(dict(dataset_index=sequence.records[index]["dataset_index"], **metrics.measure(image, obs.reference)))
    return len(model[0]), records


def audit(scene, variant, metrics, device):
    stock = ROOT / scene
    run = stock if variant == "default" else ROOT / variant / scene
    control = load(run / "control.json")
    expected = config(stock)
    mapper = expected["Mapper"]
    assert mapper["KFGraph"]["kf_interval"] == 5 and mapper["initialization_frames"] == 8
    if variant == "every-frame":
        mapper["KFGraph"]["kf_interval"] = 0
    if variant == "short-startup":
        mapper["initialization_frames"] = 1
    assert expected == config(run) and control == load(stock / "control.json"), run
    assert mapper["CameraOptimizer"]["pose_opt_steps"] == 8 and mapper["optimization_iters"] == 25
    assert mapper["post_refinement"]["max_steps"] == 0 and not mapper["use_multi_reso"]
    assert control["analytic"] and control["full_lm"] and control["lm_residual"] == "huber_ssim"
    assert control["refine_motion"] and control["log_densification"] and control["pose_update"] == "paper"
    assert control["hessian_prune_ratio"] == 0 and control["exposure_ms"] == 20 and control["color_transfer"] == "gamma22"

    reference = BASE / scene
    manifest = Path(control["manifest"])
    meta = load(run / "backend-control.json")
    assert manifest == Path(load(reference / "config.json")["manifest"])
    assert meta["manifest_sha256"] == sha256(manifest.read_bytes()).hexdigest()
    assert meta["held_out_ids"] == HELD_OUT
    assert meta.get("variant", "every-frame" if meta.get("dense_keyframes") else "default") == variant
    sequence = Sequence.manifest(manifest)
    tests = [i for i, row in enumerate(sequence.records) if row.get("split") == "test"]
    train = sorted(set(range(len(sequence.records))) - set(tests))
    assert [sequence.records[i]["dataset_index"] for i in tests] == HELD_OUT
    source = Path("data/deblurnerf") / scene / "images_1"
    for index, row in enumerate(sequence.records):
        frame = row["dataset_index"]
        assert (manifest.parent / row["rgb"]).resolve() == (source / f"{frame:03d}.png").resolve()
        assert (index in tests) or ("velocity" in row and "angular" in row and not row.get("reference"))
    cameras = load(run / "tracked_info.json")["cameras"]
    assert [row["uid"] for row in cameras] == train
    assert [(row["width"], row["height"]) for row in cameras] == [(600, 400)] * len(train)
    for row in cameras:
        i = row["uid"]
        R = sequence.rotations[i].T
        expected_pose = np.c_[R, -R @ sequence.centers[i]]
        np.testing.assert_allclose(np.asarray(row["raw_pose"])[:3], expected_pose, atol=1e-6)
    keys = [row["uid"] for row in cameras if row["is_key_frame"]]
    if variant == "short-startup":
        stock_cameras = load(stock / "tracked_info.json")["cameras"]
        assert keys == [row["uid"] for row in stock_cameras if row["is_key_frame"]]
    result = load(run / "summary.json")
    assert result["train_frames"] == len(train) and result["keyframes"] == len(keys)
    if variant == "default":
        assert result["keyframes"] < mapper["initialization_frames"] and result["dense_pixel_candidates"] == 0
    else:
        events = load(run / "dense_pixel_candidates.json")
        assert [row["index"] for row in events] == keys[mapper["initialization_frames"] - 1:]
        assert result["dense_pixel_candidates"] == sum(row["candidates"] for row in events) > 0

    pts, scores = sharp_views(run, sequence, tests, control, expected["Model"]["use_anti_aliasing"], metrics, device)
    assert pts == result["gaussians"] and len(scores) == len(result["per_view"]) == 5
    errors = {}
    for replay, stored in zip(scores, result["per_view"], strict=True):
        assert replay["dataset_index"] == stored["dataset_index"]
        for name in ("psnr", "ssim", "lpips"):
            errors[name] = max(errors.get(name, 0), abs(replay[name] - stored[name]))
    assert max(errors.values()) < .002, (run, errors)
    return dict(per_view=scores, held_out_sharp=average([{k: v for k, v in r.items() if k != "dataset_index"} for r in scores]),
                errors=errors, **{k: result[k] for k in ("gaussians", "mapping_seconds", "train_frames", "keyframes",
                                                       "lm_accepted", "dense_pixel_candidates")})


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = torch.device("cuda")
    metrics = Metrics(True, device)
    rows = {}
    with torch.inference_mode():
        for scene in SCENES:
            rows[scene] = {variant: audit(scene, variant, metrics, device) for variant in VARIANTS}
            rows[scene]["independent_archive"] = load(BASE / scene / "summary.json")
            print(scene, {k: v["held_out_sharp"] for k, v in rows[scene].items()}, flush=True)
    means = {}
    for variant in (*VARIANTS, "independent_archive"):
        selected = [r[variant] for r in rows.values()]
        means[variant] = dict(average([r["held_out_sharp"] for r in selected]),
                              gaussians=mean(r["gaussians"] for r in selected),
                              mapping_seconds=mean(r["mapping_seconds"] for r in selected))
    report = dict(scenes=rows, scene_means=means, paper_table_1=PAPER)
    (ROOT / "matched-backend-audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2), flush=True)
