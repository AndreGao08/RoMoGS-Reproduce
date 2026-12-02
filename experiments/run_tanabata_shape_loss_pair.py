"""Queue a matched Tanabata shape-loss experiment behind the Factory pair."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import resource
from statistics import mean
import subprocess
import sys
from time import sleep, perf_counter

WORK = Path(__file__).resolve().parent
RUNS = Path("runs/validation")
OUT = RUNS / "synthetic-modp-tanabata-shape-loss-100"
SCENE = "blurtanabata"
TEMPLATE = RUNS / "synthetic-modp-tanabata-birth-audit" / SCENE / "100-pose8"
FACTORY = RUNS / "evblender-fixed-oracle-poses/blurfactory/1000-steps"
PIDFILE = WORK / "queue_evblender_oracle_fixed_1000.pid"
GAUGE = RUNS / "synthetic-rgb-orb-triplets/maps" / SCENE / "take-0/training-pixel-gauge.json"
ARMS = ("modp", "log-ratio")
HOLD = [0, 8, 16, 24, 32]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def process_start(pid):
    stat = Path(f"/proc/{pid}/stat")
    try:
        fields = stat.read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[19] if fields[0] not in ("Z", "X") else None


def factory_complete():
    score_path = FACTORY / "score.json"
    for label in ("orb-fixed", "oracle-fixed"):
        folder = FACTORY / label / "map"
        required = ["summary.json", "point_cloud.ply", "adam-budget-trace.json", "tracked_info.json", "camera_motion.json"]
        if any(not (folder / name).is_file() for name in required) or not score_path.is_file():
            return False
    score = read(score_path)
    for label in ("orb-fixed", "oracle-fixed"):
        if label not in score:
            return False
        run = FACTORY / label / "map"
        assert score[label]["ply_sha256"] == sha(run / "point_cloud.ply")
    return True


def wait_for_factory():
    pid = int(PIDFILE.read_text())
    start = process_start(pid)
    save(OUT / "queue-status.json", dict(state="waiting_for_factory", factory_pid=pid, process_start=start))
    print(f"Waiting for Factory supervisor {pid} and both complete maps and scores", flush=True)
    while start is not None and process_start(pid) == start:
        sleep(8)
    if not factory_complete():
        raise RuntimeError(f"Factory supervisor {pid} stopped before its score and both complete maps were present")
    print("Factory pair finished and both PLY hashes match its score", flush=True)


def configure_threads():
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch


def train_entry():
    torch = configure_threads()
    from scripts.run_modp_control import main

    # The normal mapper hardcodes four intra-op threads; override only that setting.
    setter = torch.set_num_threads
    torch.set_num_threads = lambda requested: setter(1)
    sys.argv = ["scripts.run_modp_control", *sys.argv[2:]]
    try:
        main()
    finally:
        torch.set_num_threads = setter


def run_training():
    execution = read(TEMPLATE / "execution.json")
    assert execution["exit_code"] == 0
    original_argv = execution["argv"]
    assert "--audit-adam-budget" in original_argv and "--audit-gaussian-births" in original_argv
    assert "--gaussian-shape-loss" not in original_argv
    for label in ARMS:
        folder = OUT / label
        folder.mkdir(exist_ok=True)
        output = folder / "map"
        argv = original_argv.copy()
        argv[argv.index("--output") + 1] = str(output)
        if label == "log-ratio":
            argv.extend(("--gaussian-shape-loss", "log-ratio"))
        log_path = folder / "map.log"
        save(OUT / "queue-status.json", dict(state="training", arm=label))
        started = perf_counter()
        with log_path.open("x") as stream:
            child = subprocess.run([sys.executable, "-u", __file__, "--train-entry", *argv],
                                   stdout=stream, stderr=subprocess.STDOUT)
        save(folder / "execution.json", dict(argv=argv, exit_code=child.returncode,
                                            baseline_execution_sha256=sha(TEMPLATE / "execution.json"),
                                            wall_seconds=perf_counter() - started))
        if child.returncode != 0:
            raise RuntimeError(f"{label} exited {child.returncode}; inspect {log_path}")
        for filename in ("summary.json", "point_cloud.ply", "adam-budget-trace.json",
                         "gaussian-birth-events.json", "gaussian-birth-rows.npz"):
            if not (output / filename).is_file():
                raise RuntimeError(f"Incomplete {label} output: {filename}")
        print(f"Training complete for {label}", flush=True)


def evaluate_pair():
    torch = configure_threads()
    import numpy as np
    from plyfile import PlyData
    import yaml
    from audit_factory_coverage_depth import check
    from audit_synthetic_public_backend import render_model
    from audit_synthetic_rerender_input import set_camera_pose
    from swap_birth_geometry_1000 import cv2, depth_render, model_states, stable
    from romo_gs.run import Metrics
    from romo_gs.sequence import Sequence
    from scripts.fit_modp_reprojection_gauge import sim_values
    from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras, verify_held_out_cameras
    from scripts.score_modp_reprojection_gauge import load_model

    run = {label: OUT / label / "map" for label in ARMS}
    controls = {label: read(path / "control.json") for label, path in run.items()}
    baseline = read(TEMPLATE / "map/control.json")
    assert controls["modp"] == baseline
    assert controls["log-ratio"] == baseline | {"gaussian_shape_loss": "log-ratio"}
    configs = {label: yaml.safe_load((path / "config.yaml").read_text()) for label, path in run.items()}
    expected_config = yaml.safe_load((TEMPLATE / "map/config.yaml").read_text())
    expected_config["Results"].pop("save_dir")
    assert expected_config["Loss"]["min_scale_ratio"] == 10
    for label, config in configs.items():
        config["Results"].pop("save_dir")
        expected_loss = {"g_loss_type": "log_ratio"} if label == "log-ratio" else {}
        assert config == expected_config | {"Loss": expected_config["Loss"] | expected_loss}
    traces = {label: read(path / "adam-budget-trace.json") for label, path in run.items()}
    assert traces["modp"] == traces["log-ratio"] == read(TEMPLATE / "map/adam-budget-trace.json")
    calls = traces["modp"]["optimization_windows"]
    assert sum(x["gaussian_update_calls"] == 20 for x in calls) == 1
    assert all(x["gaussian_update_calls"] in (20, 100) and x["camera_step_calls"] == 8 for x in calls)
    manifest_path = Path(baseline["manifest"])
    manifest = read(manifest_path)
    sequence = Sequence.manifest(manifest_path)
    gauge = read(GAUGE)
    assert sha(manifest_path) == gauge["recovery"]["manifest_sha256"]
    poses, reference = read_reference_cameras(Path(gauge["official_pose_file"]).parent, manifest)
    assert reference == gauge["reference_cameras"]
    verify_held_out_cameras(poses, sim_values(gauge["initial"]), manifest)
    train = {row["dataset_index"] for row in sequence.records if row["split"] == "train"}
    assert train.isdisjoint(HOLD) and len(calls) == len(train)
    models, linear_models, camera_states, results = {}, {}, {}, {}
    measures = Metrics(True, "cuda")
    depths = {}
    for label, path in run.items():
        ply = path / "point_cloud.ply"
        fields = PlyData.read(ply)["vertex"]
        axes = np.column_stack([fields[f"scale_{k}"] for k in range(3)])
        ratios = np.exp(np.ptp(axes, axis=1))
        with np.load(path / "gaussian-birth-rows.npz") as birth:
            birth_axes = birth["birth_axis_scales"]
            birth_ratio = birth_axes.max(1) / birth_axes.min(1)
            assert np.isfinite(birth_ratio).all()
        models[label] = load_model(path, "cuda")
        _, linear_models[label] = model_states(path)
        camera_states[label] = ({r["uid"]: r for r in read(path / "tracked_info.json")["cameras"]},
                                {r["dataset_index"]: r for r in read(path / "camera_motion.json")})
        assert set(camera_states[label][1]) == train
        results[label] = dict(
            training=[], heldout=[], ply_sha256=sha(ply), gaussian_count=len(fields),
            shape=dict(median_ratio=float(np.median(ratios)), p90_ratio=float(np.quantile(ratios, .9)),
                       fraction_over_10=float(np.mean(ratios > 10.)), birth_median_ratio=float(np.median(birth_ratio)),
                       birth_p90_ratio=float(np.quantile(birth_ratio, .9))),
            evidence_sha256={name: sha(path / name) for name in (
                "gaussian-birth-events.json", "gaussian-birth-rows.npz", "tracked_info.json", "camera_motion.json")},
        )
    assert set(camera_states["modp"][0]) == set(camera_states["log-ratio"][0])
    for uid in camera_states["modp"][0]:
        np.testing.assert_array_equal(camera_states["modp"][0][uid]["raw_pose"],
                                      camera_states["log-ratio"][0][uid]["raw_pose"])
    aa = configs["modp"]["Model"]["use_anti_aliasing"]
    with torch.inference_mode():
        assert check("cuda") < 1e-5
        for uid, row in enumerate(sequence.records):
            frame = row["dataset_index"]
            obs = sequence.load(uid, 0, "cuda")
            cam = replace(obs.camera, antialias=aa)
            assert obs.rgb.shape == (400, 600, 3)
            if row["split"] == "train":
                for label in ARMS:
                    cameras, motions = camera_states[label]
                    camera = set_camera_pose(cam, cameras[uid]["pose"])
                    motion = motions[frame]
                    assert abs(motion["exposure_seconds"] - .02) < 1e-12
                    camera = replace(camera, exposure=motion["exposure_seconds"],
                                     velocity=obs.rgb.new_tensor(motion["velocity"]),
                                     angular=obs.rgb.new_tensor(motion["angular"]))
                    rgb = render_model(models[label], camera, baseline["color_transfer"])
                    results[label]["training"].append(dict(frame=frame, **measures.measure(rgb, obs.rgb),
                                                           l1=float((rgb - obs.rgb).abs().mean())))
                continue
            assert frame in HOLD and cam.exposure == 0
            pose = mapped_camera(poses[frame], sim_values(gauge["fitted"]))
            cam = replace(cam, rotation=obs.rgb.new_tensor(pose[:3, :3]), center=obs.rgb.new_tensor(pose[:3, 3]))
            clear = (manifest_path.parent / row["reference"]).resolve()
            assert clear == (Path(gauge["official_pose_file"]).parent / "images_1" / f"{frame:03}.png").resolve()
            depth_path = RUNS / "tanabata-blender-depth-heldout" / f"depth_{frame:04}.exr"
            truth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            assert truth is not None
            if truth.ndim == 3:
                truth = truth[:, :, 0]
            truth = np.where(np.isfinite(truth) & (truth > .05) & (truth < 25), truth, 0.)
            valid = stable(truth)
            predictions = {}
            for label in ARMS:
                alpha, depth, rgb = depth_render(linear_models[label], cam)
                depth *= gauge["fitted"]["scale"]
                assert np.isfinite(alpha).all() and np.isfinite(depth).all()
                predictions[label] = (alpha, depth)
                results[label]["heldout"].append(dict(frame=frame, **measures.measure(rgb, obs.reference)))
            levels = {}
            for threshold in (.5, .9):
                covered = {label: valid & (a >= threshold) & (z > 0) for label, (a, z) in predictions.items()}
                common = covered["modp"] & covered["log-ratio"]
                levels[str(threshold)] = dict(
                    common_pixels=int(common.sum()), common_fraction=float(common.sum() / valid.sum()),
                    arms={label: dict(coverage=float(value.sum() / valid.sum()),
                                      median_abs_relative_error=float(np.median(
                                          abs(predictions[label][1][common] / truth[common] - 1.))) if common.any() else None)
                          for label, value in covered.items()})
            depths[frame] = dict(stable_pixels=int(valid.sum()), thresholds=levels,
                                 rgb_sha256=sha(clear), depth_sha256=sha(depth_path))
    for label, result in results.items():
        assert [r["frame"] for r in result["heldout"]] == HOLD
        assert {r["frame"] for r in result["training"]} == train
        result["means"] = {kind: {key: mean(r[key] for r in result[kind])
                                  for key in result[kind][0] if key != "frame"} for kind in ("training", "heldout")}
    report = dict(arms=results, heldout_depth=depths, fixed_train_gauge_sha256=sha(GAUGE),
                  manifest_sha256=sha(manifest_path), factory_score_sha256=sha(FACTORY / "score.json"),
                  trace_sha256={label: sha(path / "adam-budget-trace.json") for label, path in run.items()},
                  optimizer=dict(gaussian_calls=sum(x["gaussian_update_calls"] for x in calls),
                                 camera_calls=sum(x["camera_step_calls"] for x in calls),
                                 training_views=len(train)),
                  reference=reference)
    save(OUT / "results.json", report)
    write_report(report)


def write_report(data):
    lines = ["# Tanabata 100 步训练形状损失对照",
             "两组沿用原生 100 步出生记录实验的参数和种子。仅切换高斯形状损失，阈值保持 10。"
             "原分辨率完整序列，20 ms 曝光，两组记录的每窗优化调用完全相同。",
             f"每组 {data['optimizer']['training_views']} 张训练图，"
             f"共 {data['optimizer']['gaussian_calls']} 次高斯更新、{data['optimizer']['camera_calls']} 次相机更新。",
             "| 形状损失 | 高斯数 | 轴比中位数 | 轴比大于 10 | 模糊训练 PSNR / SSIM / LPIPS | 清晰留出 PSNR / SSIM / LPIPS |\n"
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    def scores(values):
        return f"{values['psnr']:.3f} / {values['ssim']:.3f} / {values['lpips']:.3f}"
    for key, arm in data["arms"].items():
        shape = arm["shape"]
        lines[-1] += (f"\n| {key} | {arm['gaussian_count']:,} | {shape['median_ratio']:.2f} | "
                      f"{shape['fraction_over_10']:.1%} | {scores(arm['means']['training'])} | "
                      f"{scores(arm['means']['heldout'])} |")
    rows = ["| 累积不透明度阈值 | 共同像素合计 | 原生 / 对数轴比的平坦面覆盖率 | 原生 / 对数轴比的相对深度误差 |",
            "| ---: | ---: | ---: | ---: |"]
    for threshold in ("0.5", "0.9"):
        frames = [v["thresholds"][threshold] for v in data["heldout_depth"].values()]
        coverage = " / ".join(f"{mean(f['arms'][a]['coverage'] for f in frames):.1%}" for a in ARMS)
        accuracy = []
        for arm in ARMS:
            values = [f["arms"][arm]["median_abs_relative_error"] for f in frames if f["common_pixels"]]
            accuracy.append(f"{mean(values):.1%}" if values else "无共同像素")
        rows.append(f"| {threshold} | {sum(f['common_pixels'] for f in frames):,} | {coverage} | {' / '.join(accuracy)} |")
    lines.extend(["五张真实清晰留出图保持全训练标定。深度以 Blender 平坦表面为参考，"
                  "误差先在每张图两组共同覆盖的像素上取中位数，再在有效视角间等权平均。",
                  "\n".join(rows), "[逐图结果及输入哈希](results.json)"])
    (OUT / "训练形状损失对照.md").write_text("\n\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=False)
    assert set(range(24, 28)) == __import__("os").sched_getaffinity(0)
    assert resource.getrlimit(resource.RLIMIT_STACK)[0] == 64 * 1024 * 1024
    try:
        wait_for_factory()
        run_training()
        save(OUT / "queue-status.json", dict(state="scoring"))
        evaluate_pair()
        save(OUT / "queue-status.json", dict(state="complete", results=str(OUT / "results.json")))
    except Exception as error:
        save(OUT / "queue-status.json", dict(state="stopped", reason=str(error)))
        raise


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "--train-entry":
        train_entry()
    else:
        main()
