"""Exchange sharp and blurred ORB landmark geometry under frozen recipient cameras."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from scripts.fit_modp_reprojection_gauge import hash_file, load, save
from scripts.run_modp_sparse_depth_factorial import SCENES, matched_map_arguments
from scripts.run_synthetic_rgb_orb_triplets import command, move_partial
from scripts.score_evblender_event_frontend import pair_views, score_arm

ORDER = ("blurfactory", "blurpool", "blurcozy2room", "blurtanabata", "blurwine")
CROSSES = (("blurred", "sharp"), ("sharp", "blurred"))


def camera_local(xyz, row):
    pose = np.asarray(row["c2w"])
    return (xyz - pose[:3, 3]) @ pose[:3, :3]


def mix(geometry, donor, recipient, ratio):
    local = camera_local(geometry[:, :3], donor)
    pose = np.asarray(recipient["c2w"])
    projected = geometry.copy()
    projected[:, :3] = (local * ratio) @ pose[:3, :3].T + pose[:3, 3]
    projected[:, 6] = (geometry[:, 6].astype(np.float64) * ratio).astype(np.float32)
    actual = camera_local(projected[:, :3], recipient)
    np.testing.assert_allclose(actual, local * ratio, rtol=3e-6, atol=3e-6)
    np.testing.assert_array_equal(projected[:, 3:6], geometry[:, 3:6])
    assert (local[:, 2] > 0).all() and (actual[:, 2] > 0).all()
    ray_error = np.abs(actual[:, :2] / actual[:, 2:] - local[:, :2] / local[:, 2:]).max(initial=0)
    assert ray_error < 5e-5
    error = np.abs(actual - local * ratio).max(initial=0)
    return projected, dict(count=len(geometry), max_unit_focal_ray_error=float(ray_error),
                           max_recipient_local_xyz_error=float(error),
                           outside_preparation_depth_range=int(((actual[:, 2] <= .03) | (actual[:, 2] >= 60)).sum()))


def materialize(recipient, donor, root, ids):
    original, origin = [Path(arm["manifest"]) for arm in (recipient, donor)]
    assert [hash_file(path) for path in (original, origin)] == [
        arm["manifest_sha256"] for arm in (recipient, donor)]
    base, donor_metadata = map(load, (original, origin))
    assert base["intrinsics"] == donor_metadata["intrinsics"]
    gauges = [Path(arm["gauge"]) for arm in (recipient, donor)]
    gauge_hashes = [hash_file(path) for path in gauges]
    assert gauge_hashes == [arm["score"]["gauge_sha256"] for arm in (recipient, donor)]
    scale_recipient, scale_donor = [float(load(gauge)["fitted"]["scale"]) for gauge in gauges]
    assert np.isfinite([scale_recipient, scale_donor]).all() and min(scale_recipient, scale_donor) > 0
    ratio = scale_donor / scale_recipient
    donor_rows = {row["dataset_index"]: row for row in donor_metadata["frames"] if row["split"] == "train"}
    assert list(donor_rows) == ids
    root.mkdir(parents=True, exist_ok=True)
    path = root / "sequence.json"
    new = deepcopy(base)
    rows = []
    for row in new["frames"]:
        assert Path(row["rgb"]).is_absolute()
        if row["split"] == "test":
            assert Path(row["reference"]).is_absolute()
            continue
        index = row["dataset_index"]
        point_path = origin.parent / donor_rows[index]["landmarks"]
        assert row["rgb"] == donor_rows[index]["rgb"] and "depth" not in row
        old_data = np.load(point_path, allow_pickle=False)
        assert old_data.shape[1] == 7 and old_data.dtype == np.float32
        points, proof = mix(old_data, donor_rows[index], row, ratio)
        donor_local = camera_local(old_data[:, :3], donor_rows[index])
        recipient_local = camera_local(points[:, :3], row)
        np.testing.assert_allclose(scale_recipient * recipient_local[:, 2],
                                   scale_donor * donor_local[:, 2], rtol=3e-6, atol=3e-6 * scale_recipient)
        np.testing.assert_allclose(scale_recipient * points[:, 6].astype(np.float64),
                                   scale_donor * old_data[:, 6].astype(np.float64), rtol=1e-7, atol=0)
        row["landmarks"] = f"landmarks_{index:02d}.npy"
        dest = path.parent / row["landmarks"]
        if dest.is_file():
            np.testing.assert_array_equal(np.load(dest, allow_pickle=False), points)
        else:
            np.save(dest, points, allow_pickle=False)
        rows.append(dict(dataset_index=index, **proof, donor_landmarks_sha256=hash_file(point_path),
                         landmarks_sha256=hash_file(dest)))
    if path.is_file():
        assert load(path) == new
    else:
        save(path, new)
    assert [row["dataset_index"] for row in rows] == ids
    reverse = deepcopy(load(path))
    for row, original_row in zip(reverse["frames"], base["frames"], strict=True):
        if row["split"] == "train":
            row["landmarks"] = original_row["landmarks"]
    assert reverse == base
    audit = dict(landmarks_only=True, same_recipient_camera_motion_rgb_and_split=True,
                 manifest_sha256=hash_file(path), recipient_manifest=str(original),
                 recipient_manifest_sha256=hash_file(original), donor_manifest_sha256=hash_file(origin),
                 recipient_gauge_sha256=gauge_hashes[0], donor_gauge_sha256=gauge_hashes[1],
                 recipient_scale=scale_recipient, donor_scale=scale_donor, donor_to_recipient_scale=ratio,
                 color_rows_equal=True, scale_columns_rescaled=True, scene_unit_axial_depth_equal=True,
                 public_input_geometry_columns="XYZ", frames=rows)
    save(root / "landmark-exchange-audit.json", audit)
    return path, audit


def check_mapping(original, new, derived_manifest):
    old, current = [load(folder / "control.json") for folder in (original, new)]
    for control in (old, current):
        control.setdefault("log_densification_weight", "dssim")
    assert current.pop("manifest") == str(derived_manifest)
    old.pop("manifest")
    assert old == current
    configs = [yaml.safe_load((run / "config.yaml").read_text()) for run in (original, new)]
    for cfg in configs:
        cfg["Results"].pop("save_dir")
    assert configs[0] == configs[1]
    cameras = [load(run / "tracked_info.json")["cameras"] for run in (original, new)]
    for left, right in zip(*cameras, strict=True):
        assert left["uid"] == right["uid"]
        np.testing.assert_array_equal(left["raw_pose"], right["raw_pose"])


def run_scene(args, scene, metrics=None, device=None):
    directory = args.output / scene
    diagonal = load(directory / "score.json")
    ids = diagonal["common_training_ids"]
    result = dict(common_training_ids=ids, held_out_ids=diagonal["held_out_ids"],
                  diagonal=dict(blurred=diagonal["blurred"], sharp=diagonal["sharp"]), mixed={})
    for recipient_name, donor_name in CROSSES:
        recipient, donor = diagonal[recipient_name], diagonal[donor_name]
        label = f"{recipient_name}-pose_{donor_name}-landmarks"
        work = directory / "mixed" / label
        manifest, proof = materialize(recipient, donor, work / "input", ids)
        original = Path(recipient["map"])
        assert hash_file(original / "point_cloud.ply") == recipient["ply_sha256"]
        model = work / "map"
        if args.stage == "map" and not ((model / "summary.json").is_file() and (model / "point_cloud.ply").is_file()):
            log = work / "map.log"
            move_partial(model)
            move_partial(log)
            if command("scripts.run_modp_control", matched_map_arguments(args.modp, manifest, model, "pixel-index"), log):
                raise RuntimeError(f"{scene} {label}: mapping failed; see {log}")
        check_mapping(original, model, manifest)
        result["mixed"][label] = dict(map=str(model), geometry=proof, ply_sha256=hash_file(model / "point_cloud.ply"),
                                      summary=load(model / "summary.json"))
        if args.stage == "score":
            frozen = recipient["score"]
            score = score_arm(model, Path(recipient["gauge"]), work / "renders", metrics, device,
                              scoring_manifest=Path(proof["recipient_manifest"]))
            assert score["model_manifest_sha256"] == proof["manifest_sha256"]
            for key in ("held_out_cameras_in_map_coordinates", "physical_reference_paths"):
                score[key] = {str(index): value for index, value in score[key].items()}
            for key in ("gauge_sha256", "manifest_sha256", "held_out_cameras_in_map_coordinates", "physical_reference_paths"):
                assert score[key] == frozen[key]
            delta, per_view = pair_views(frozen, score)
            result["mixed"][label].update(score=score, delta_against_recipient=delta, per_view_delta=per_view)
            save(work / "scores.json", result["mixed"][label])
            print(scene, label, {k: v["psnr"] for k, v in delta.items()}, flush=True)
        else:
            print(scene, label, len(ids), result["mixed"][label]["summary"]["gaussians"], flush=True)
    if args.stage == "score":
        save(directory / "factorial-scores.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("map", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, action="append")
    args = parser.parse_args()
    if args.stage == "map":
        for scene in args.scene or ORDER:
            run_scene(args, scene)
    else:
        import torch
        from romo_gs.run import Metrics

        torch.set_num_threads(4)
        device = torch.device("cuda")
        metrics = Metrics(True, device)
        with torch.inference_mode():
            results = {scene: run_scene(args, scene, metrics, device) for scene in args.scene or ORDER}
        if not args.scene:
            save(args.output / "factorial-scores.json", dict(scenes=results))


if __name__ == "__main__":
    main()
