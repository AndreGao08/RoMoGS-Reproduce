"""Causal SIFT front-end control with cached image-pair computations."""
import argparse
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as colmap


SCENES = ("blurtanabata", "blurfactory", "blurcozy2room", "blurpool", "blurwine")
PAIR_BASE = 2147483647


def database_prefix(source, target, keep_names):
    with sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True) as source_connection:
        with sqlite3.connect(target) as connection:
            source_connection.backup(connection)
            all_images = dict(connection.execute("SELECT name,image_id FROM images"))
            dropped = [value for name, value in all_images.items() if name not in keep_names]
            for image_id in dropped:
                for table in ("images", "descriptors", "keypoints"):
                    connection.execute(f"DELETE FROM {table} WHERE image_id = ?", (image_id,))
                for table in ("matches", "two_view_geometries"):
                    connection.execute(f"DELETE FROM {table} WHERE pair_id / ? = ? OR pair_id % ? = ?",
                                       (PAIR_BASE, image_id, PAIR_BASE, image_id))
            actual_names = {name for name, in connection.execute("SELECT name FROM images")}
            assert actual_names == keep_names


def update_features(database, images, names, intrinsics, *, threads=4):
    reader = colmap.ImageReaderOptions()
    fx, fy, cx, cy = intrinsics
    reader.camera_params = f"{fx},{fy},{cx + .5},{cy + .5}"
    sift = colmap.SiftExtractionOptions()
    sift.max_num_features = 7000
    sift.num_threads = threads

    def extract(destination):
        colmap.extract_features(str(destination), str(images), image_list=sorted(names),
                                camera_mode=colmap.CameraMode.SINGLE, camera_model="PINHOLE",
                                reader_options=reader, sift_options=sift, device=colmap.Device.cpu)

    if database.exists():
        # The Python 0.6 extractor requires a fresh database. Import only
        # the incoming features and preserve every previously emitted ID.
        with TemporaryDirectory(prefix="incoming-", dir=database.parent) as directory:
            incoming = Path(directory) / "current.db"
            extract(incoming)
            with sqlite3.connect(database) as connection:
                connection.execute("ATTACH DATABASE ? AS arrivals", (str(incoming),))
                [camera_id], = connection.execute("SELECT camera_id FROM cameras").fetchall()
                incoming_images = connection.execute("SELECT image_id,name FROM arrivals.images ORDER BY name").fetchall()
                assert {name for _, name in incoming_images} == names
                for old_id, name in incoming_images:
                    img = connection.execute("INSERT INTO images(name,camera_id) VALUES (?,?)", (name, camera_id))
                    for table in ("keypoints", "descriptors"):
                        connection.execute(f"INSERT INTO {table} "
                                           f"SELECT ?, rows, cols, data FROM arrivals.{table} WHERE image_id=?",
                                           (img.lastrowid, old_id))
    else:
        extract(database)
    matching = colmap.SiftMatchingOptions()
    matching.num_threads = threads
    colmap.match_exhaustive(str(database), sift_options=matching, device=colmap.Device.cpu)


def pose(record):
    camera = np.eye(4)
    camera[:3] = record.cam_from_world.inverse().matrix()
    return camera


def gauge(current, tracked):
    rotation_mean = (tracked[:, :3, :3] @ current[:, :3, :3].transpose(0, 2, 1)).mean(axis=0)
    u, _, vh = np.linalg.svd(rotation_mean)
    u[:, -1] *= np.linalg.det(u @ vh)
    rotation = u @ vh
    x = current[:, :3, 3] @ rotation.T
    y = tracked[:, :3, 3]
    xc, yc = x - x.mean(0), y - y.mean(0)
    scale = float((xc * yc).sum() / max(1e-9, (xc**2).sum()))
    if not .0001 < scale < 1000:
        raise ValueError(f"Could not align causal reconstruction, scale={scale}")
    return scale, rotation, y.mean(0) - scale * x.mean(0)


def capture(source, archived, output, startup):
    config = json.loads((source / "config.json").read_text())
    manifest = Path(config["manifest"])
    data = json.loads(manifest.read_text())
    raw = {row["dataset_index"]: row for row in data["frames"] if row["split"] == "train"}
    indices = sorted(raw)
    assert not set(indices) & {0, 8, 16, 24, 32}
    startup = min(startup, len(indices))
    if startup < 3:
        raise ValueError("Calibrated reconstruction requires at least three startup views")
    output.mkdir(parents=True, exist_ok=False)
    params = colmap.IncrementalPipelineOptions()
    params.num_threads = 4
    params.ba_refine_focal_length = False
    params.ba_refine_extra_params = False
    params.ba_refine_principal_point = False
    params.min_model_size = 4
    params.max_num_models = 1
    params.multiple_models = False
    export = []
    diagnostics = []
    old_poses = {}
    transform = None
    with TemporaryDirectory(prefix="romo-sfm-", dir=output) as scratch:
        scratch = Path(scratch)
        prefix_images = scratch / "rgb"
        prefix_images.mkdir()
        persistent = scratch / "map"
        persistent.mkdir()
        live_database = scratch / "features.db"
        for count in range(startup, len(indices) + 1):
            prefix = indices[:count]
            pending = prefix if count == startup else prefix[-1:]
            names = {f"{index:03d}.png" for index in prefix}
            incoming = names - {path.name for path in prefix_images.iterdir()}
            for name in incoming:
                path = prefix_images / name
                item = raw[int(Path(name).stem)]
                path.symlink_to((manifest.parent / item["rgb"]).resolve())
            if archived is None:
                update_features(live_database, prefix_images, incoming, data["intrinsics"])
            with TemporaryDirectory(prefix="stage-", dir=scratch) as step:
                step = Path(step)
                db = live_database
                if archived is not None:
                    db = step / "db.sqlite"
                    database_prefix(archived / "database.db", db, names)
                produced = step / "maps"
                produced.mkdir()
                params.fix_existing_images = bool(old_poses)
                models = colmap.incremental_mapping(str(db), str(prefix_images), str(produced), options=params,
                                                    input_path=str(persistent) if old_poses else "")
                reconstruction = max(models.values(), key=lambda model: model.num_reg_images(), default=None)
                frames = {}
                if reconstruction is not None:
                    frames = {int(Path(img.name).stem): img for key in reconstruction.reg_image_ids()
                              for img in [reconstruction.images[key]]}
                    assert set(frames).issubset(prefix)
                    assert set(old_poses).issubset(frames)
                    if old_poses:
                        anchors = sorted(old_poses)
                        scale, basis, shift = gauge(np.asarray([pose(frames[i]) for i in anchors]),
                                                    np.asarray([old_poses[i] for i in anchors]))
                        # COLMAP normalizes the reconstruction even when the
                        # older camera parameters were fixed during adjustment.
                        reconstruction.transform(colmap.Sim3d(scale, colmap.Rotation3d(basis), shift))
                        frames = {int(Path(img.name).stem): img for key in reconstruction.reg_image_ids()
                                  for img in [reconstruction.images[key]]}
                    if len(frames) >= 3 and transform is None:
                        selected = sorted(frames)
                        transform = gauge(np.asarray([pose(frames[i]) for i in selected]),
                                          np.asarray([raw[i]["c2w"] for i in selected]))
                    if transform is not None:
                        old_drift = max((np.abs(pose(frames[i]) - matrix).max() for i, matrix in old_poses.items()),
                                        default=0)
                        assert old_drift < 1e-5, (count, old_drift)
                        reconstruction.write(str(persistent))
                        old_poses = {i: pose(img) for i, img in frames.items()}
                for i in pending:
                    img = frames.get(i)
                    using_colmap = img is not None and transform is not None
                    if using_colmap:
                        points3d = reconstruction.points3D
                        samples = [pt for pt in img.points2D if pt.point3D_id in points3d]
                        using_colmap = len(samples) >= 12
                    if using_colmap:
                        scale, rotation, origin = transform
                        camera = pose(img)
                        camera[:3, :3] = rotation @ camera[:3, :3]
                        camera[:3, 3] = scale * (rotation @ camera[:3, 3]) + origin
                        xyz = np.stack([points3d[pt.point3D_id].xyz for pt in samples])
                        xyz = scale * xyz @ rotation.T + origin
                        xy = np.stack([pt.xy - .5 for pt in samples])
                    else:
                        camera = np.asarray(raw[i]["c2w"])
                        xyz = np.load(manifest.parent / raw[i]["landmarks"])[:, :3]
                        local = (xyz - camera[:3, 3]) @ camera[:3, :3]
                        intrinsics = np.asarray(data["intrinsics"])
                        xy = local[:, :2] / np.maximum(local[:, 2:], .03) * intrinsics[:2] + intrinsics[2:]
                    filename = f"points_{i:03d}.npy"
                    np.save(output / filename, np.column_stack((xyz, xy)))
                    export.append({"dataset_index": i, "c2w": camera.tolist(), "geometry_file": filename,
                                   "last_available_dataset_index": prefix[-1],
                                   "pose_source": "causal_colmap" if using_colmap else "orb_fallback"})
                print(output.name, count, "available", len(frames),
                      "emitted", [(row["dataset_index"], row["pose_source"]) for row in export[-len(pending):]], flush=True)
                diagnostics.append({"prefix_size": count, "registered": sorted(frames)})
    assert [row["dataset_index"] for row in export] == indices
    (output / "poses.json").write_text(json.dumps({
        "colmap_version": colmap.__version__, "startup_frames": startup, "already_in_orb_gauge": True,
        "feature_mode": "on_arrival" if archived is None else "cache_with_prefix_filter",
        "physically_isolated_prefix_databases": True, "frames": export, "prefix_status": diagnostics,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--archive", type=Path, help="Optional cached pairwise inputs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--startup", type=int, default=8)
    parser.add_argument("--scenes", choices=SCENES, nargs="+", default=SCENES)
    args = parser.parse_args()
    for scene in args.scenes:
        capture(args.runs / scene, args.archive / scene if args.archive else None, args.output / scene, args.startup)
