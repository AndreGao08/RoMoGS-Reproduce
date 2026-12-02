"""Compare frozen Deblur-NeRF maps with clean counterparts of training views."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from romo_gs.deblurnerf import official_split
from romo_gs.render import render
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence, rgb_image


def archive_image(archive, path):
    image = cv2.imdecode(np.frombuffer(archive.read(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode archive image {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def compare_reference_holdouts(reference, images, test):
    # Compare against the original sharp holdouts to detect dataset variants.
    matched, different, missing = [], [], []
    similarity = []
    for index in sorted(test):
        try:
            candidate = reference(index)
        except (KeyError, FileNotFoundError):
            missing.append(index)
            continue
        source = rgb_image(images[index])
        if candidate.shape != source.shape:
            raise ValueError(f"Unexpected dimensions for clean reference {index}")
        error = candidate.astype(np.float64) - source
        mse = float(np.square(error).mean())
        similarity.append({"dataset_index": index,
                           "psnr": float(10 * np.log10(255**2 / mse)) if mse else None,
                           "equal_pixels": float((error == 0).all(axis=-1).mean())})
        if mse == 0:
            matched.append(index)
        else:
            different.append(index)
    return {"all_holdout_images_match": len(matched) == len(test), "matching_holdout_indices": matched,
            "different_holdout_indices": different, "missing_holdout_indices": missing,
            "holdout_reference_similarity": similarity}


def reference_provenance(archive, scene, images, test):
    def reference(index):
        return archive_image(archive, f"bad-nerf-gtK-colmap-nvs/{scene.name}/images/{index:03d}.png")

    return compare_reference_holdouts(reference, images, test)


def compare(run, scene, archive, device):
    prefix = f"bad-nerf-gtK-colmap-nvs/{scene.name}"

    def training_reference(index):
        return archive_image(archive, f"{prefix}/images_test/{index:03d}.png")

    def holdout_reference(index):
        return archive_image(archive, f"{prefix}/images/{index:03d}.png")

    return compare_references(run, scene, training_reference, holdout_reference, device)


def compare_folder(run, scene, directory, device):
    def reference(index):
        path = directory / f"{index:03d}.png"
        if not path.is_file():
            raise FileNotFoundError(path)
        return rgb_image(path)

    return compare_references(run, scene, reference, reference, device)


def compare_references(run, scene, training_reference, holdout_reference, device):
    config = json.loads((run / "config.json").read_text())
    manifest_path = Path(config["manifest"])
    manifest = json.loads(manifest_path.read_text())
    sequence = Sequence.manifest(manifest_path)
    history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    images, official_poses, _, _, _, test = official_split(scene)
    provenance = compare_reference_holdouts(holdout_reference, images, test)
    scale = manifest["held_out_pose_alignment"]["scale"]
    rotation = np.asarray(manifest["held_out_pose_alignment"]["rotation"])
    origin = np.asarray(manifest["held_out_pose_alignment"]["translation"])
    nominal_centers = (official_poses[:, :3, 3] - origin) @ rotation / scale
    nominal_rotations = rotation.T @ official_poses[:, :3, :3]
    refined = np.loadtxt(run / "refined.tum", ndmin=2)
    if refined.shape != (len(history), 8) or not np.allclose(refined[:, 0], [r["timestamp"] for r in history]):
        raise ValueError("Refined trajectory does not match the training history")
    new_rotations = Rotation.from_quat(refined[:, 4:]).as_matrix()
    checkpoint = torch.load(run / "map.pt", map_location=device, weights_only=True)
    metrics = Metrics(config["lpips"], device)
    results = {name: [] for name in ("orb_input", "refined", "original_nominal")}
    for i, row in enumerate(history):
        j = row["dataset_index"]
        if j in test or sequence.records[row["index"]]["dataset_index"] != j:
            raise ValueError(f"Invalid training view {j}")
        obs = sequence.load(row["index"], config["width"], device)
        rgb = cv2.resize(training_reference(j), (obs.camera.width, obs.camera.height),
                         interpolation=cv2.INTER_AREA)
        camera = replace(obs.camera, antialias=config.get("antialias", False))
        clear = camera.center.new_tensor(rgb) / 255
        cases = {
            "orb_input": camera,
            "refined": replace(camera, rotation=camera.rotation.new_tensor(new_rotations[i]),
                               center=camera.center.new_tensor(refined[i, 1:4])),
            "original_nominal": replace(camera, rotation=camera.rotation.new_tensor(nominal_rotations[j]),
                                        center=camera.center.new_tensor(nominal_centers[j])),
        }
        for name, view in cases.items():
            prediction = render(checkpoint["theta"], view, "sharp", backend=config["backend"],
                                color_transfer=config["color_transfer"], native_sh0=config.get("native_sh0", False)).rgb
            results[name].append({"dataset_index": j, **metrics.measure(prediction, clear)})
    return {"run": str(run), "scene": scene.name, "measured_training_views": len(history),
            "reference_provenance": provenance, "cases": {
        name: {"mean": average([{k: v for k, v in row.items() if k != "dataset_index"} for row in rows]),
               "per_view": rows} for name, rows in results.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--reference-dir", type=Path, help="Directory of indexed clear PNGs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        if args.archive:
            with ZipFile(args.archive) as archive:
                reports = [compare(run, args.scene, archive, args.device) for run in args.run]
        else:
            reports = [compare_folder(run, args.scene, args.reference_dir, args.device) for run in args.run]
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    for report in reports:
        print(report["run"], report["measured_training_views"])
        for name, case in report["cases"].items():
            print(name, case["mean"])


if __name__ == "__main__":
    main()
