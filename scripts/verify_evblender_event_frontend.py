"""Verify feature images, sensor timings, and original mapper RGB routing."""

import argparse
from pathlib import Path

import numpy as np

from romo_gs.deblurnerf import read_orb, robust_orientation_similarity
from romo_gs.evblender import ev_capture, ev_records
from scripts.fit_modp_reprojection_gauge import hash_file, load, save


def verify(run):
    image_audit = load(run / "event-image-audit.json")
    dataset = Path(image_audit["dataset"])
    image_paths, start, stop, midpoint = ev_capture(dataset)
    expected = np.flatnonzero(stop > start)
    ordered = {row["dataset_index"]: row for row in image_audit["per_frame"]}
    assert list(ordered) == list(expected)
    track = run / "track"
    schedule = [row.split("\t", 2) for row in (track / "frames.tsv").read_text().splitlines()]
    assert [int(i) for i, _, _ in schedule] == list(expected)
    for idx, stamp, front in schedule:
        index = int(idx)
        row = ordered[index]
        assert abs(float(stamp) - (midpoint[index] - midpoint[0])) < 1e-9
        assert Path(front).resolve() == Path(row["feature_image"])
        assert Path(row["raw_blur"]) == image_paths[index].resolve()
        assert Path(row["raw_blur"]) != Path(front).resolve()
    poses, landmarks, _, _, selection = read_orb(track, expected, return_selection=True)
    frames = sorted(poses)
    raw, _, _, _ = ev_records(dataset)
    original = np.asarray([poses[i] for i in frames])
    official = np.asarray([raw[i]["c2w"] for i in frames])
    first = original[0].copy()
    seed = landmarks[landmarks[:, 0] == frames[0], 2:5]
    depth = ((seed - first[:3, 3]) @ first[:3, :3])[:, 2]
    original[:, :3, 3] = (original[:, :3, 3] - first[:3, 3]) / (np.median(depth[depth > 0]) / 2)
    scale, _, _ = robust_orientation_similarity(original, official)
    result = dict(orb_feature_schedule_verified=True, available_blurred_training_frames=len(expected),
                  time_schedule_matches_recorded_sensor_midpoints=True, tracking_coordinate_family=selection,
                  selected_frame_ids=frames, selected_frame_count=len(frames),
                  robust_signed_scale=scale)
    manifest = run / "input/sequence.json"
    if manifest.is_file():
        rows = [row for row in load(manifest)["frames"] if row["split"] == "train"]
        assert [row["dataset_index"] for row in rows] == frames
        diagnostics = []
        for line in rows:
            index = line["dataset_index"]
            image = (manifest.parent / line["rgb"]).resolve()
            assert image == image_paths[index].resolve() != Path(ordered[index]["feature_image"])
            assert abs(line["exposure"] - (stop[index] - start[index])) < 1e-12
            diagnostics.append(dict(dataset_index=index, feature_image=ordered[index]["feature_image"], mapper_rgb=str(image)))
        result.update(mapper_uses_original_blurs=True, manifest_sha256=hash_file(manifest), per_frame=diagnostics)
    else:
        result.update(mapper_uses_original_blurs=None, preparation_log=str(run / "prepare.log"))
    save(run / "feature-rgb-routing.json", result)
    print(run.name, len(frames), "selected; signed scale", scale, "mapper RGB verified", manifest.is_file(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    for directory in args.directories:
        verify(directory)


if __name__ == "__main__":
    main()
