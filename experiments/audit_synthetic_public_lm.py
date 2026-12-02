"""Rescore the LM ablation maps and verify the recorded online LM steps."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import torch

from audit_synthetic_public_backend import config, load, load_model, render_model, sharp_views
from audit_synthetic_public_motion import training_fit
from audit_synthetic_rerender_input import ALIGNED, set_camera_pose
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from run_synthetic_public_lm import BASELINE, MODES, ROOT, SCENES, TRACED_SUM
from run_synthetic_rerender_input import ARCHIVE
from scripts.audit_training_views import archive_image


CASE_MODES = ("sum", *MODES)
TRACKING_KEYS = ("uid", "name", "raw_pose", "is_key_frame", "width", "height", "fx", "fy", "cx", "cy")
VALUES = ("gaussians", "train_frames", "keyframes", "mapping_seconds")


def runtime(path, mode, summary, cameras):
    rows = load(path / "lm-runtime.json")
    assert [row["uid"] for row in rows] == [row["uid"] for row in cameras if row["is_key_frame"]]
    assert sum(row["accepted"] for row in rows) == summary["lm_accepted"]
    for row, camera in zip(rows, cameras, strict=True):
        divisor = camera["width"] * camera["height"] * 3 if mode == "mean" else 1
        exact = max(1e-6, 1e-3 * row["sum_diagonal_max"] / divisor)
        assert abs(row["initial_lambda"] - exact) <= 2e-7 * max(1., exact), row
        assert row["camera_change_max"] == 0.
        assert 1 <= row["attempts"] <= 3
        assert int(row["accepted"]) <= row["rendered_trials"] <= row["attempts"]
        if row["accepted"]:
            assert row["objective_after"] < row["objective_before"] and row["mean_abs_update"] > 0
        else:
            assert row["objective_after"] == row["objective_before"] and row["mean_abs_update"] == 0
    return rows


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def control(scene, mode):
    base = BASELINE / scene
    actual = base if mode == "sum" else ROOT / mode / scene
    controls = load(actual / "control.json")
    expected = load(base / "control.json")
    if mode == "mean":
        expected["lm_average_residuals"] = True
    elif mode == "off":
        expected.update(full_lm=False, lm_residual="rgb")
    assert controls == expected and config(actual) == config(base)
    manifest = Path(controls["manifest"])
    sha = digest(manifest)
    assert load(actual / "backend-control.json")["manifest_sha256"] == sha
    if actual != base:
        recorded = load(actual / "lm-control.json")
        assert recorded["baseline"] == str(base) and recorded["mode"] == mode and recorded["digest"] == sha
        for name, checksum in recorded["code"].items():
            path = Path("scripts" if name == "run_modp_control.py" else "romo_gs") / name
            assert digest(path) == checksum
    old = load(base / "tracked_info.json")["cameras"]
    cameras = load(actual / "tracked_info.json")["cameras"]
    for a, b in zip(old, cameras, strict=True):
        assert all(a[k] == b[k] for k in TRACKING_KEYS)
    return actual, controls, Sequence.manifest(manifest), cameras


def clear_training_views(scene, model, sequence, cameras, antialias, controls, metric, archive, device):
    output = []
    for row in cameras:
        index = row["uid"]
        number = sequence.records[index]["dataset_index"]
        obs = sequence.load(index, 0, device)
        clear = archive_image(archive, f"bad-nerf-gtK-colmap-nvs/{scene}/images_test/{number:03d}.png")
        camera = replace(obs.camera, antialias=antialias, exposure=0.)
        camera = set_camera_pose(camera, row["pose"])
        pred = render_model(model, camera, controls["color_transfer"])
        output.append(dict(dataset_index=number, **metric.measure(pred, pred.new_tensor(clear) / 255)))
    return output


def case(scene, mode, metric, archive, device):
    path, controls, sequence, cameras = control(scene, mode)
    truth = load(path / "summary.json")
    assert len(cameras) == truth["keyframes"] == truth["train_frames"]
    model = load_model(path, device)
    tests = [i for i, row in enumerate(sequence.records) if row["split"] == "test"]
    assert [row["uid"] for row in cameras] == [i for i in range(len(sequence.records)) if i not in tests]
    antialias = config(path)["Model"]["use_anti_aliasing"]
    count, sharp = sharp_views(path, sequence, tests, controls, antialias, metric, device, model=model)
    assert count == truth["gaussians"] and len(sharp) == 5
    max_error = 0.
    for actual, saved in zip(sharp, truth["per_view"], strict=True):
        assert actual["dataset_index"] == saved["dataset_index"]
        max_error = max(max_error, *(abs(actual[k] - saved[k]) for k in ("psnr", "ssim", "lpips")))
    assert max_error < .002
    fit, fit_mean = training_fit(path, sequence, controls, cameras, model, antialias, device)
    primary = average([{k: v for k, v in row.items() if k != "dataset_index"} for row in sharp])
    result = dict(sharp=primary, sharp_per_view=sharp, fit=fit_mean, fit_per_view=fit,
                  max_rerender_error=max_error, **{key: truth[key] for key in VALUES})
    if scene in ALIGNED and mode != "sum-trace":
        for index in tests:
            obs = sequence.load(index, 0, device)
            number = sequence.records[index]["dataset_index"]
            clear = archive_image(archive, f"bad-nerf-gtK-colmap-nvs/{scene}/images/{number:03d}.png")
            assert torch.equal(obs.reference, obs.rgb.new_tensor(clear) / 255)
        rows = clear_training_views(scene, model, sequence, cameras, antialias, controls, metric, archive, device)
        result["same_view_per_frame"] = rows
        result["same_view_sharp"] = average([{k: v for k, v in row.items() if k != "dataset_index"} for row in rows])
    if controls["full_lm"]:
        result["lm_accepted"] = truth["lm_accepted"]
    else:
        assert "lm_accepted" not in truth and not (path / "lm-runtime.json").exists()
        result["lm_accepted"] = 0
    if mode in ("mean", "sum-trace"):
        result["runtime"] = runtime(path, mode, truth, cameras)
    return result


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda")
    metric = Metrics(True, device)
    results = {}
    with torch.inference_mode(), ZipFile(ARCHIVE) as archive:
        for scene in SCENES:
            modes = (*CASE_MODES, "sum-trace") if scene in TRACED_SUM else CASE_MODES
            results[scene] = {}
            for mode in modes:
                value = case(scene, mode, metric, archive, device)
                results[scene][mode] = value
                print(scene, mode, value["sharp"], value["fit"]["training_psnr"], flush=True)
    means = {}
    for mode in CASE_MODES:
        rows = [scene[mode] for scene in results.values()]
        means[mode] = dict(sharp=average([r["sharp"] for r in rows]),
                           training_psnr=average([r["fit"]["training_psnr"] for r in rows]),
                           lm_accepted=sum(r["lm_accepted"] for r in rows),
                           max_rerender_error=max(r["max_rerender_error"] for r in rows),
                           gaussians=mean(r["gaussians"] for r in rows),
                           mapping_seconds=mean(r["mapping_seconds"] for r in rows),
                           same_view_sharp=average([r["same_view_sharp"] for r in rows if "same_view_sharp" in r]))
    trace_means = {}
    for mode in ("sum-trace", "mean"):
        rows = [row for scene in TRACED_SUM for row in results[scene][mode]["runtime"]]
        accepted = [row for row in rows if row["accepted"]]
        trace_means[mode] = dict(
            count=len(rows), accepted=len(accepted),
            median_lambda=median(row["initial_lambda"] for row in rows),
            median_abs_update=median(row["mean_abs_update"] for row in accepted),
            median_relative_descent=median(
                (row["objective_before"] - row["objective_after"]) / row["objective_before"] for row in accepted
            ),
        )
    output = dict(scene_means=means, per_scene=results, traced_scenes=list(TRACED_SUM), trace_means=trace_means)
    (ROOT / "matched-lm-normalization-audit.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2))
    print(json.dumps(trace_means, indent=2))


if __name__ == "__main__":
    main()
