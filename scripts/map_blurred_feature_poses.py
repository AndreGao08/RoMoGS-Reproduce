"""Feed a blur-only alternative pose stream to the unchanged online mapper."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from romo_gs.deblurnerf import estimate_similarity
from romo_gs.evblender import llff
from romo_gs.sequence import rgb_image


def prepare(scene, source, alternatives, folder, label):
    manifest = json.loads(source.read_text())
    capture = json.loads((alternatives / "poses.json").read_text())
    alternative = {row["dataset_index"]: row for row in capture["frames"]}
    original = {row["dataset_index"]: row for row in manifest["frames"] if row["split"] == "train"}
    train_ids = sorted(original)
    assert sorted(alternative) == train_ids
    original_poses = np.asarray([original[i]["c2w"] for i in train_ids])
    fitted_poses = np.asarray([alternative[i]["c2w"] for i in train_ids])
    if capture.get("already_in_orb_gauge"):
        scale, rotation, origin = 1., np.eye(3), np.zeros(3)
    else:
        scale, rotation, origin, _ = estimate_similarity(fitted_poses, original_poses, "robust_orientation")
    mapped = fitted_poses.copy()
    mapped[:, :3, :3] = rotation @ fitted_poses[:, :3, :3]
    mapped[:, :3, 3] = scale * fitted_poses[:, :3, 3] @ rotation.T + origin
    mapped_poses = dict(zip(train_ids, mapped))
    nominal, _, _ = llff(Path("data/deblurnerf") / scene / "poses_bounds.npy")
    match = manifest["held_out_pose_alignment"]["method"]
    map_scale, map_rotation, map_origin, map_eval = estimate_similarity(mapped, nominal[train_ids], match)
    _, _, _, original_audit = estimate_similarity(original_poses, nominal[train_ids], "robust_orientation")
    _, _, _, alternative_audit = estimate_similarity(mapped, nominal[train_ids], "robust_orientation")

    folder.mkdir(parents=True, exist_ok=False)
    for frame in manifest["frames"]:
        i = frame["dataset_index"]
        for field in ("rgb", "reference", "depth", "landmarks"):
            if field in frame:
                frame[field] = str((source.parent / frame[field]).resolve())
        if frame["split"] == "test":
            held = nominal[i].copy()
            held[:3, :3] = map_rotation.T @ held[:3, :3]
            held[:3, 3] = map_rotation.T @ (held[:3, 3] - map_origin) / map_scale
            frame["c2w"] = held.tolist()
            continue
        provided = alternative[i]
        pose = mapped_poses[i]
        frame["c2w"] = pose.tolist()
        points = np.load(alternatives / provided["geometry_file"])
        xyz = scale * points[:, :3] @ rotation.T + origin
        xy = np.rint(points[:, 3:5]).astype(int)
        depth = ((xyz - pose[:3, 3]) @ pose[:3, :3])[:, 2]
        rgb = rgb_image(frame["rgb"])
        height, width = rgb.shape[:2]
        good = ((depth > .03) & (depth < 60) & (xy >= 0).all(1)
                & (xy[:, 0] < width) & (xy[:, 1] < height))
        x, y = xy[good].T
        pixel_color = rgb[y, x] / 255
        sizes = 2.5 * depth[good] / manifest["intrinsics"][0]
        rows = np.column_stack((xyz[good], pixel_color, sizes))
        filename = f"landmarks_{i:03d}.npy"
        np.save(folder / filename, rows.astype(np.float32))
        frame["landmarks"] = filename
    manifest["source"] = f"Deblur-NeRF/{scene}, {label} blur-only feature geometry"
    manifest["held_out_pose_alignment"] = {**map_eval, "uses_only_tracked_training_poses": True,
        "scale": map_scale, "rotation": map_rotation.tolist(), "translation": map_origin.tolist()}
    manifest["front_end_diagnostic"] = {"source": label, "original_orientation_audit": original_audit,
                                        "replacement_orientation_audit": alternative_audit,
                                        "matches_original_blur_training_ids": True}
    path = folder / "sequence.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    cfg = json.loads((args.runs / args.scene / "config.json").read_text())
    output = args.output / args.scene
    manifest = prepare(args.scene, Path(cfg["manifest"]), args.input / args.scene,
                       output.with_suffix(".data"), args.label)
    cfg.update(manifest=str(manifest), output=str(output))
    argv = [sys.executable, "-m", "romo_gs.run"]
    for key, value in cfg.items():
        if value is False or value is None:
            continue
        argv.append("--" + key.replace("_", "-"))
        if value is not True:
            argv.extend(map(str, value if isinstance(value, list) else [value]))
    subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
