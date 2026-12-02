"""Replay fixed RGB-only ORB captures on common training frames in public MODP."""

import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import fit_scene, hash_file, load, save


TEST_IDS = [0, 8, 16, 24, 32]


def move_partial(path):
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path.rename(path.with_name(f"{path.name}-incomplete-{stamp}"))


def command(module, arguments, logfile):
    with logfile.open("w") as stream:
        result = subprocess.run([sys.executable, "-u", "-m", module, *map(str, arguments)],
                                stdout=stream, stderr=subprocess.STDOUT)
    return result.returncode


def cache_matches(score, fingerprints, expected_ids):
    return all(score.get(key) == value for key, value in fingerprints.items()) and (
        score.get("training_frame_ids") == expected_ids)


class Replay:
    def __init__(self, args, scene, record, index):
        self.data, self.modp = args.dataset_root, args.modp
        self.scene = scene
        self.track = Path(record["folders"][index])
        assert self.track.name == f"take-{index}" and self.track.parent.name == "raw"
        self.ids = record["common_ids"]
        assert self.ids == sorted(set(self.ids)) and not set(self.ids).intersection(TEST_IDS)
        self.original_output = args.output / scene / self.track.name
        self.output = (args.repeat_root / scene / self.track.name if args.repeat_root is not None
                       else self.original_output)
        self.capture = load(self.track / "tracker_config.json")
        assert self.capture["tracking_image_preprocessing"] == "raw"
        self.fps = float(self.capture["fps_assumed"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.manifest = self.original_output / "input/sequence.json"
        self.gauge = self.original_output / "training-pixel-gauge.json"
        self.map = self.output / "map"
        self.status = self.output / "status.json"
        self.plan = dict(scene=scene, track=str(self.track), common_training_ids=self.ids,
                         held_out_ids=TEST_IDS, rank_sha256=hash_file(args.rank),
                         track_source_sha256={name: hash_file(self.track / name)
                           for name in ("frames.tsv", "orb_poses.tsv", "orb_landmarks.tsv", "tracker_config.json")})
        if args.repeat_root is not None:
            frozen = self.original_output / "map/point_cloud.ply"
            assert frozen.is_file() and (self.original_output / "scores.json").is_file()
            self.plan.update(repeats_manifest_sha256=hash_file(self.manifest),
                             repeats_original_ply_sha256=hash_file(frozen),
                             repeats_source_output=str(self.original_output))
        if self.status.exists():
            previous = load(self.status)
            assert previous["plan"] == self.plan
            self.stages = previous["stages"]
        else:
            self.stages = {}

    def mark(self, stage, status, **kwargs):
        with self.status.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.status.exists():
                current = load(self.status)
                assert current["plan"] == self.plan
                self.stages = current["stages"]
            self.stages[stage] = dict(status=status, **kwargs)
            temporary = self.status.with_suffix(f".{os.getpid()}.tmp")
            save(temporary, dict(plan=self.plan, stages=self.stages))
            temporary.replace(self.status)
        print(self.scene, self.track.name, stage, status, kwargs.get("reason", ""), flush=True)

    def verify_source(self):
        inputs = {}
        for line in (self.track / "frames.tsv").read_text().splitlines():
            frame, stamp, source = line.split("\t", 2)
            idx = int(frame)
            expected = self.data / self.scene / "images_1" / f"{idx:03}.png"
            assert expected.resolve() == Path(source).resolve()
            assert abs(float(stamp) - idx / self.fps) < 1e-8
            inputs[idx] = source
        assert set(self.ids).issubset(inputs)

    def verify_manifest(self):
        document = load(self.manifest)
        left = [r["dataset_index"] for r in document["frames"] if r["split"] == "train"]
        right = [r["dataset_index"] for r in document["frames"] if r["split"] == "test"]
        assert left == self.ids and right == TEST_IDS
        for r in document["frames"]:
            image = self.data / self.scene / "images_1" / f"{r['dataset_index']:03}.png"
            assert (self.manifest.parent / r["rgb"]).resolve() == image.resolve()
        return document

    def failure(self, stage, logfile, code=None):
        rows = [line.strip() for line in logfile.read_text().splitlines() if line.strip()]
        self.mark(stage, "failed", reason=rows[-1] if rows else "No diagnostic output",
                  log=str(logfile), exit_code=code)

    def prepare(self):
        self.verify_source()
        if self.manifest.exists():
            try:
                self.verify_manifest()
            except (ValueError, AssertionError, OSError):
                pass
            else:
                self.mark("prepare", "reused", manifest_sha256=hash_file(self.manifest))
                return
        move_partial(self.manifest.parent)
        logfile = self.output / "prepare.log"
        move_partial(logfile)
        code = command("romo_gs.deblurnerf", [
            "prepare", "--scene", self.data / self.scene, "--tracks", self.track,
            "--output", self.manifest.parent, "--train-frame-ids", *self.ids,
            "--fps", self.fps, "--exposure-fraction", .020 * self.fps, "--alignment", "orientation",
            "--motion-init", "adjacent", "--no-depth-cache", "--device", "cpu",
            "--depth-model", self.modp / "DepthCov-Modified/models/scannet.ckpt",
        ], logfile)
        if code:
            self.failure("prepare", logfile, code)
        else:
            self.verify_manifest()
            self.mark("prepare", "complete", manifest_sha256=hash_file(self.manifest))

    def fit(self):
        if not self.manifest.exists():
            return
        if self.gauge.exists():
            assert load(self.gauge)["recovery"]["manifest_sha256"] == hash_file(self.manifest)
            self.mark("fit", "reused")
            return
        try:
            result = fit_scene(self.scene, self.track, None, self.data, manifest_path=self.manifest)
        except (ValueError, RuntimeError, AssertionError, np.linalg.LinAlgError) as error:
            self.mark("fit", "failed", reason=str(error) or error.__class__.__name__)
            return
        save(self.gauge, result)
        self.mark("fit", "complete")

    def verify_map(self):
        summary = load(self.map / "summary.json")
        spec = load(self.map / "control.json")
        config = yaml.safe_load((self.map / "config.yaml").read_text())
        assert spec["manifest"] == str(self.manifest) and spec["exposure_ms"] == 20
        assert spec["exposure_source"] == "explicit"
        assert spec["analytic"] and spec["motion_adam"] == "per-camera" and spec["pose_update"] == "paper"
        assert spec["width"] == spec["evaluation_width"] == 0 and spec["full_resolution_optimization"]
        assert spec["full_lm"] and spec["lm_residual"] == "huber_ssim" and spec["log_densification"]
        assert config["Mapper"]["optimization_iters"] == 25
        assert config["Mapper"]["CameraOptimizer"]["pose_opt_steps"] == 8
        assert config["Mapper"]["KFGraph"]["kf_interval"] == 0
        assert config["Model"]["extra_pts_num"] == 2600
        assert summary["train_frames"] == summary["keyframes"] == len(self.ids)
        if self.output != self.original_output:
            original = self.original_output / "map"
            base_control = load(original / "control.json")
            assert spec.pop("depthcov_coordinates", "legacy") == base_control.pop("depthcov_coordinates", "legacy") == "legacy"
            for control in (spec, base_control):
                control.setdefault("log_densification_weight", "dssim")
            assert spec == base_control
            original_config = yaml.safe_load((original / "config.yaml").read_text())
            original_config["Results"]["save_dir"] = config["Results"]["save_dir"]
            assert original_config == config
        return summary

    def mapping(self):
        if not self.manifest.exists():
            return
        if (self.map / "summary.json").exists() and (self.map / "point_cloud.ply").exists():
            try:
                expected_hash = self.stages.get("map", {}).get("manifest_sha256", hash_file(self.manifest))
                assert expected_hash == hash_file(self.manifest)
                summary = self.verify_map()
            except (ValueError, AssertionError, OSError, KeyError):
                pass
            else:
                self.mark("map", "reused", gaussians=summary["gaussians"], manifest_sha256=expected_hash)
                return
        move_partial(self.map)
        logfile = self.output / "map.log"
        move_partial(logfile)
        code = command("scripts.run_modp_control", [
            "--modp", self.modp, "--manifest", self.manifest, "--output", self.map,
            "--width", 0, "--evaluation-width", 0, "--steps", 25, "--pose-opt-steps", 8,
            "--startup-keyframes", 8, "--pose-update", "paper", "--analytic",
            "--color-transfer", "gamma22", "--refine-motion", "--motion-adam", "per-camera",
            "--full-lm", "--lm-residual", "huber_ssim", "--log-densification", "--extra-points", 2600,
            "--depthcov-preserve-aspect", "--full-resolution-optimization", "--keyframe-interval", 0,
            "--exposure-ms", 20, "--depthcov-coordinates", "legacy", "--skip-held-out-evaluation",
        ], logfile)
        if code:
            self.failure("map", logfile, code)
        else:
            self.mark("map", "complete", gaussians=self.verify_map()["gaussians"],
                      manifest_sha256=hash_file(self.manifest))

    def score(self, metrics, device, score_arm):
        if not ((self.map / "summary.json").exists() and self.gauge.exists()):
            return
        if "fit" not in self.stages:
            assert load(self.gauge)["recovery"]["manifest_sha256"] == hash_file(self.manifest)
            self.mark("fit", "reused")
        reported = self.output / "scores.json"
        try:
            fingerprints = dict(point_cloud_sha256=hash_file(self.map / "point_cloud.ply"),
                                gauge_sha256=hash_file(self.gauge), manifest_sha256=hash_file(self.manifest))
            if reported.exists():
                try:
                    result = load(reported)
                except (ValueError, OSError):
                    result = {}
                if cache_matches(result, fingerprints, self.ids):
                    self.mark("score", "reused")
                    return result
                move_partial(reported)
            summary = self.verify_map()
            result = score_arm(self.map, self.gauge, self.output / "renders", metrics, device)
            assert result["training_frame_ids"] == self.ids
            result.update(backend_summary=summary, **fingerprints)
            if self.output != self.original_output:
                original = load(self.original_output / "scores.json")
                assert original["manifest_sha256"] == result["manifest_sha256"] == self.plan["repeats_manifest_sha256"]
                assert original["gauge_sha256"] == result["gauge_sha256"]
                assert original["point_cloud_sha256"] == self.plan["repeats_original_ply_sha256"]
                result["source_scores_dir"] = str(self.original_output)
                result["repeat_minus_original"] = {
                    gauge: {key: value - original["held_out"][gauge]["mean"][key]
                            for key, value in row["mean"].items()}
                    for gauge, row in result["held_out"].items()
                }
            save(reported, result)
        except (ValueError, RuntimeError, AssertionError, OSError, np.linalg.LinAlgError) as error:
            self.mark("score", "failed", reason=str(error) or error.__class__.__name__)
            return
        self.mark("score", "complete")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "map", "score"))
    parser.add_argument("--rank", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--take", type=int, action="append", choices=(0, 1, 2))
    parser.add_argument("--repeat-root", type=Path, help="Separate map/score root using the exact original manifest and gauge")
    args = parser.parse_args()
    if args.repeat_root is not None and args.stage not in ("map", "score"):
        parser.error("--repeat-root reuses the existing input and gauge for map and score")
    rank = load(args.rank)["scenes"]
    selected = args.scene or list(rank)
    takes = args.take or range(3)
    replays = {scene: [Replay(args, scene, rank[scene], i) for i in takes] for scene in selected}
    if args.stage == "score":
        import torch

        from romo_gs.run import Metrics
        from scripts.score_evblender_event_frontend import score_arm

        device = torch.device("cuda")
        torch.set_num_threads(4)
        metrics = Metrics(True, device)
        aggregate = (args.repeat_root or args.output) / "scores.json"
        combined = {}
        if (args.scene or args.take) and aggregate.exists():
            prior = load(aggregate)
            assert prior["rank_sha256"] == hash_file(args.rank)
            combined = prior["scenes"]
        with torch.inference_mode():
            for scene, arms in replays.items():
                group = dict(combined.get(scene, {}).get("captures", {})) if args.take else {}
                for arm in arms:
                    result = arm.score(metrics, device, score_arm)
                    group[arm.track.name] = dict(status=arm.stages, scores=result)
                archives = [entry["scores"] for entry in group.values() if entry["scores"] is not None]
                for entry in archives[1:]:
                    assert entry["physical_reference_paths"] == archives[0]["physical_reference_paths"]
                    assert entry["reference_metadata_sha256"] == archives[0]["reference_metadata_sha256"]
                combined[scene] = dict(training_rgb_rank_full=rank[scene]["full"],
                                       training_rgb_rank_early=rank[scene]["early"],
                                       matched_training_ids=rank[scene]["common_ids"], captures=group)
        save(aggregate, dict(rank_source=str(args.rank), rank_sha256=hash_file(args.rank),
                                              scenes=combined))
    else:
        for arms in replays.values():
            for arm in arms:
                operation = arm.mapping if args.stage == "map" else getattr(arm, args.stage)
                try:
                    operation()
                except (ValueError, RuntimeError, AssertionError, OSError, np.linalg.LinAlgError) as error:
                    arm.mark(args.stage, "failed", reason=str(error) or error.__class__.__name__)


if __name__ == "__main__":
    main()
