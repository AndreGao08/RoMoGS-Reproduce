"""Audit frozen Tanabata event-front-end maps on physical RGB and shutter trajectories."""
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from audit_synthetic_public_backend import render_model as blurred
from audit_synthetic_rerender_input import set_camera_pose
from romo_gs.evblender import ev_capture, ev_trajectory
from romo_gs.run import Metrics
from romo_gs.sequence import Sequence
from run_tanabata_event_triplet_maps import DATA, FRONTEND, OUT, SCENE, TEMPLATE, TYPES, locations
from run_tanabata_shape_loss_pair import HOLD, configure_threads, read, save, sha
from scripts.fit_modp_reprojection_gauge import sim_values
from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras
from scripts.score_modp_reprojection_gauge import load_model, render_model as clear

FIELDS = ("psnr", "ssim", "lpips")


def compare_vector(estimated, actual):
    e = np.asarray(estimated)
    t = np.asarray(actual)
    return dict(estimated=e.tolist(), true=t.tolist(), magnitudes=[float(np.linalg.norm(v)) for v in (e, t)],
                signed_error=float(np.linalg.norm(e - t)),
                unsigned_error=float(min(np.linalg.norm(e-t), np.linalg.norm(e+t))))


def shutter(trajectory, opening, closing, scale, inputs, output):
    dt = closing - opening
    r, c = trajectory(np.array([opening, (opening + closing) / 2, closing]))
    v = r[1].T @ (c[2] - c[0])
    w = Rotation.from_matrix(r[1].T @ r[2] @ r[0].T @ r[1]).as_rotvec()
    return {name: dict(
        translation_native=compare_vector(np.asarray(row["velocity"]) * dt * scale, v),
        angular_deg=compare_vector(np.rad2deg(np.asarray(row["angular"]) * dt), np.rad2deg(w)),
    ) for name, row in (("initial", inputs), ("final", output))}


@torch.inference_mode()
def evaluate(repeat, design, plan, metrics):
    family, path, folder = locations(repeat, design)
    run = folder / "map"
    ids = plan["selected_training_ids"]
    seq = Sequence.manifest(path)
    assert len(seq.records) == len(ids) and [r["dataset_index"] for r in seq.records] == ids
    assert set(ids).isdisjoint(HOLD)
    options = read(run / "control.json")
    baseline_control = read(TEMPLATE / "map/control.json")
    assert options == baseline_control | {"manifest": str(path)}
    opts = yaml.safe_load((run / "config.yaml").read_text())
    norm = yaml.safe_load((TEMPLATE / "map/config.yaml").read_text())
    for config in (opts, norm):
        config["Results"].pop("save_dir")
    norm["Mapper"]["optimization_iters"] = 25
    assert opts == norm
    aa = opts["Model"]["use_anti_aliasing"]
    configuration = read(folder / "execution.json")
    assert configuration["exit_code"] == 0 and configuration["template_sha256"] == sha(TEMPLATE / "execution.json")

    ref_path = family / "reference-input/sequence.json"
    ref_doc = read(ref_path)
    ref_seq = Sequence.manifest(ref_path)
    gauge = read(family / "training-pixel-gauge.json")
    assert gauge["recovery"]["manifest_sha256"] == sha(ref_path)
    assert [r["dataset_index"] for r in gauge["all_fitted"]["per_frame"]] == ids
    assert gauge["recovery"]["held_out_ids"] == HOLD
    nominal, sources = read_reference_cameras(DATA / SCENE, ref_doc)
    assert sources == gauge["reference_cameras"]
    fit = sim_values(gauge["fitted"])
    scale = sources["world_units_per_reference_unit"] * fit[0]
    stamps, trajectory = ev_trajectory(DATA / SCENE, np.zeros(3), 1.)
    images, opens, closes, _ = ev_capture(DATA / SCENE)
    state = {r["uid"]: r for r in read(run / "tracked_info.json")["cameras"]}
    motions = {r["dataset_index"]: r for r in read(run / "camera_motion.json")}
    assert set(motions) == set(ids) and set(state) == set(range(len(ids)))
    trace_doc = read(run / "adam-budget-trace.json")
    trace = trace_doc["optimization_windows"]
    assert [r["index"] for r in trace] == list(range(len(ids)))
    assert [r["gaussian_update_calls"] for r in trace] == [20 if i == 8 else 25 for i in range(len(ids))]
    assert all(r["camera_step_calls"] == 8 for r in trace)
    assert trace_doc["frame_updates"][-1] == dict(is_last_frame=True, is_key_frame=False, index=None)

    ref_train = {r["dataset_index"]: r for r in ref_doc["frames"] if r["split"] == "train"}
    model = load_model(run, "cuda")
    train_pixels, heldout, sweeps = [], [], []
    for uid, row in enumerate(seq.records):
        j = row["dataset_index"]
        assert row["split"] == "train" and not ({"depth", "reference"} & set(row))
        assert Path(row["rgb"]).resolve() == images[j].resolve()
        assert sha(Path(row["rgb"])) == plan["original_training_rgb_sha256"][str(j)]
        np.testing.assert_array_equal(row["c2w"], ref_train[j]["c2w"])
        np.testing.assert_allclose(np.linalg.inv(state[uid]["raw_pose"]), row["c2w"], atol=2e-6, rtol=0)
        ex = float(closes[j] - opens[j])
        assert stamps[0] <= opens[j] < closes[j] <= stamps[-1]
        assert abs(ex - motions[j]["exposure_seconds"]) < 1e-12 and abs(row["exposure"] - ex) < 1e-12
        obs = seq.load(uid, 0, "cuda")
        cam = replace(set_camera_pose(obs.camera, state[uid]["pose"]), antialias=aa, exposure=ex,
                      velocity=obs.rgb.new_tensor(motions[j]["velocity"]), angular=obs.rgb.new_tensor(motions[j]["angular"]))
        rgb = blurred(model, cam, options["color_transfer"])
        train_pixels.append(dict(id=j, **metrics.measure(rgb, obs.rgb)))
        sweeps.append(dict(id=j, **shutter(trajectory, opens[j], closes[j], scale, row, motions[j])))
    for uid, row in enumerate(ref_seq.records):
        if row["split"] != "test":
            continue
        j = row["dataset_index"]
        assert j in HOLD and j not in ids and opens[j] == closes[j]
        path_ref = (ref_path.parent / row["reference"]).resolve()
        assert path_ref == images[j].resolve()
        obs = ref_seq.load(uid, 0, "cuda")
        assert obs.camera.exposure == 0 and obs.reference.shape == (400, 600, 3)
        pose = mapped_camera(nominal[j], fit)
        c = replace(obs.camera, antialias=aa, rotation=obs.rgb.new_tensor(pose[:3, :3]),
                    center=obs.rgb.new_tensor(pose[:3, 3]))
        rgb = clear(model, c, options["color_transfer"])
        heldout.append(dict(id=j, physical_rgb=str(path_ref), rgb_sha256=sha(path_ref),
                            pose_c2w_in_map=pose.tolist(), **metrics.measure(rgb, obs.reference)))
    assert [r["id"] for r in heldout] == HOLD

    motion_stats = {name: {field: {k: median(row[name][field][k] for row in sweeps)
                                    for k in ("unsigned_error", "signed_error")}
                            for field in ("translation_native", "angular_deg")} for name in ("initial", "final")}
    return dict(
        repeat=repeat, design=design, heldout=heldout, training=train_pixels, motion_rows=sweeps,
        mean_heldout={k: mean(r[k] for r in heldout) for k in FIELDS},
        mean_training={k: mean(r[k] for r in train_pixels) for k in FIELDS},
        median_motion_errors=motion_stats, physical_units_per_map_unit=scale, gaussians=len(model[0]),
        mapping_seconds=read(run / "summary.json")["mapping_seconds"], reference_metadata=sources,
        hashes={"ply": sha(run / "point_cloud.ply"), "training_manifest": sha(path), "reference_manifest": sha(ref_path),
                "gauge": sha(family / "training-pixel-gauge.json"), "optimizer_trace": sha(run / "adam-budget-trace.json"),
                "raw_poses": sha(run / "tracked_info.json"), "motion": sha(run / "camera_motion.json")},
        optimizer={k: sum(r[k] for r in trace) for k in ("gaussian_update_calls", "camera_step_calls")},
    )


def report(results, plan, contrasts):
    lines = ["# Tanabata 事件三时刻建图对照",
             f"两次重复和三种条件全部使用同一批 {len(plan['selected_training_ids'])} 张原始模糊 RGB。"
             "前端使用冻结的首见中点位姿和地标。对照比较重复中点和真实三时刻，两组起初均由相邻中点求速度。"
             "每次真实三时刻捕获另跑一组，仅将初始化速度换为曝光 25% 到 75% 的姿态差分。"
             "相同捕获的两组共用同一个训练像素标定。各组建图只接收训练清单。数据集真值只用于独立评分标定和训练结束后的核验，五张物理清晰图只用于最终评分。",
             "| 重复 | 前端 / 速度初值 | 留出 PSNR | SSIM | LPIPS | 模糊训练 PSNR | 高斯数 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        h = r["mean_heldout"]
        lines.append(f"| {r['repeat']} | {r['design']} | {h['psnr']:.3f} | {h['ssim']:.3f} | {h['lpips']:.3f} | "
                     f"{r['mean_training']['psnr']:.3f} | {r['gaussians']:,} |")
    lines.extend(["", "下表用数据集高频轨迹的全曝光端点作核对。平移以数据集长度单位计，"
                  "角位移以度计。对称曝光的运动可整体反向，表中在两个方向中取较小误差，再按帧取中位数。",
                  "", "| 重复 | 前端 / 速度初值 | 角误差 初值→最终 | 平移误差 初值→最终 |",
                  "| --- | --- | ---: | ---: |"])
    for r in results:
        m = r["median_motion_errors"]
        a = " → ".join(f"{m[n]['angular_deg']['unsigned_error']:.3f}°" for n in ("initial", "final"))
        b = " → ".join(f"{m[n]['translation_native']['unsigned_error']:.4f}" for n in ("initial", "final"))
        lines.append(f"| {r['repeat']} | {r['design']} | {a} | {b} |")
    labels = {"frontend_geometry": "相邻初值下，重复中点切换为真实三时刻",
              "exposure_initialization": "同一真实三时刻轨迹切换为曝光内差分"}
    lines.extend(["", "| 配对 | 重复 1 ΔPSNR | 重复 2 ΔPSNR | 等权 ΔPSNR / ΔSSIM / ΔLPIPS |",
                  "| --- | ---: | ---: | ---: |"])
    for key, label in labels.items():
        compare = contrasts[key]
        a, b = (row["mean_heldout_delta"]["psnr"] for row in compare["by_repeat"])
        d = compare["equal_repeat_mean_delta"]
        lines.append(f"| {label} | {a:+.3f} | {b:+.3f} | {d['psnr']:+.3f} / {d['ssim']:+.3f} / {d['lpips']:+.3f} |")
    lines.extend(["", "[逐图评分、真实快门误差与输入核验](results.json)"])
    (OUT / "Tanabata三时刻建图对照.md").write_text("\n".join(lines) + "\n")


def score():
    configure_threads()
    plan = read(OUT / "input-evidence.json")
    assert sha(FRONTEND / "results.json") == plan["source_frozen_results_sha256"]
    metrics = Metrics(True, "cuda")
    results = []
    for repeat in (1, 2):
        current = [evaluate(repeat, design, plan, metrics) for design in TYPES]
        a, b, c = current
        trip = [b, c]
        assert b["hashes"]["gauge"] == c["hashes"]["gauge"]
        assert [r["pose_c2w_in_map"] for r in b["heldout"]] == [r["pose_c2w_in_map"] for r in c["heldout"]]
        assert all(x["optimizer"] == a["optimizer"] for x in trip)
        assert all([r["rgb_sha256"] for r in x["heldout"]] == [r["rgb_sha256"] for r in a["heldout"]] for x in trip)
        results.extend(current)
        for row in current:
            print(repeat, row["design"], row["mean_heldout"], row["median_motion_errors"], flush=True)
    contrasts = {}
    for i, base, alternate in (("frontend_geometry", "repeat_adjacent", "triplet_adjacent"),
                               ("exposure_initialization", "triplet_adjacent", "triplet_shutter")):
        comparisons = []
        for repeat in (1, 2):
            before = next(r for r in results if r["repeat"] == repeat and r["design"] == base)
            after = next(r for r in results if r["repeat"] == repeat and r["design"] == alternate)
            views = [dict(id=a["id"], **{k: b[k] - a[k] for k in FIELDS}) for a,b in zip(
                before["heldout"], after["heldout"], strict=True)]
            comparisons.append(dict(repeat=repeat, heldout_delta=views,
                                    mean_heldout_delta={k: mean(v[k] for v in views) for k in FIELDS}))
        contrasts[i] = dict(base=base, alternate=alternate, by_repeat=comparisons,
                            equal_repeat_mean_delta={k: mean(r["mean_heldout_delta"][k] for r in comparisons) for k in FIELDS})
    save(OUT / "results.json", dict(input_evidence=plan, arms=results, contrasts=contrasts))
    report(results, plan, contrasts)
