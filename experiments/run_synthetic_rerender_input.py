"""Isolate synthetic RGB archive choice in the public online RoMo-GS backend."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from run_synthetic_active_shutter import ROOT as BASELINE
from run_synthetic_public_backend import ROOT as PUBLIC_ROOT, SCENES, run


ROOT = PUBLIC_ROOT / "rerender-input"
ARCHIVE = Path("/media/gao/GY/Dataset/BAD_GS_Training_Dataset/bad-nerf-gtK-colmap-nvs.zip")
BAD_NERF = ARCHIVE.with_name("nerf_llff_data.zip")
ORIGINAL = Path("data/deblurnerf")
RERENDER = Path("data/deblurnerf-badnerf-51-control")


def fingerprint(file):
    return sha256(file.read_bytes()).hexdigest()


def new_manifest(scene, source):
    source_doc = json.loads(source.read_text())
    records = []
    correspondence = []
    np.testing.assert_array_equal(np.load(ORIGINAL / scene / "poses_bounds.npy")[:, :15],
                                  np.load(RERENDER / scene / "poses_bounds.npy")[:, :15])
    with ZipFile(ARCHIVE) as archive:
        for record in source_doc["frames"]:
            new = dict(record)
            for key in ("landmarks", "rgb", "reference"):
                if record.get(key):
                    new[key] = str((source.parent / record[key]).resolve(strict=True))
            idx = record["dataset_index"]
            path = RERENDER / scene / "images_1" / f"{idx:03d}.png"
            name = f"bad-nerf-gtK-colmap-nvs/{scene}/images/{idx:03d}.png"
            packed = archive.read(name)
            current = path.read_bytes()
            if current != packed:
                inputs = [cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
                          for blob in (packed, current)]
                assert all(a is not None for a in inputs), name
                np.testing.assert_array_equal(*inputs, err_msg=name)
            if record.get("split") != "test":
                new["rgb"] = str(path.resolve(strict=True))
                assert not new.get("reference")
            records.append(new)
            correspondence.append(dict(dataset_index=idx, split=record["split"],
                                       archive_sha256=sha256(packed).hexdigest(),
                                       training_rgb_replaced=record.get("split") != "test"))
    return dict(source_doc, frames=records), correspondence


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=SCENES)
    cli.add_argument("--color-transfer", choices=("gamma22", "encoded"), default="gamma22")
    args = cli.parse_args()
    scene = args.scene
    output = (ROOT if args.color_transfer == "gamma22" else ROOT / "encoded") / scene
    base = BASELINE / scene
    control = json.loads((base / "control.json").read_text())
    source = Path(control["manifest"])
    assert fingerprint(source) == json.loads((base / "backend-control.json").read_text())["manifest_sha256"]
    document, correspondence = new_manifest(scene, source)
    manifest = ROOT / "manifests" / f"{scene}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        assert json.loads(manifest.read_text()) == document
    else:
        manifest.write_text(json.dumps(document, indent=2) + "\n")
    run(scene, "every-frame", manifest=manifest, output=output, motion_adam="per-camera",
        color_transfer=args.color_transfer)
    assert json.loads((output / "control.json").read_text()) == dict(
        control, manifest=str(manifest), color_transfer=args.color_transfer,
    )
    (output / "rgb-archive-control.json").write_text(json.dumps(dict(
        paired_run=str(base), original_manifest_sha256=fingerprint(source), training_archive=str(ARCHIVE),
        archive_frames=correspondence,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
