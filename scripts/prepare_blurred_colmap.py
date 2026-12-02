"""Prepare batch PyCOLMAP tracks from the 29 blurry Deblur-NeRF training images."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pycolmap as colmap
from scipy.spatial.transform import Rotation

from scripts.reconstruct_causal_blurred_colmap import pose, update_features


def prepare(manifest, output, low_parallax=False):
    metadata = json.loads(manifest.read_text())
    train = {row["dataset_index"]: manifest.parent / row["rgb"]
             for row in metadata["frames"] if row["split"] == "train"}
    if train.keys() != set(range(34)) - {0, 8, 16, 24, 32}:
        raise ValueError("Expected the complete original Deblur-NeRF training split")
    opts = colmap.IncrementalPipelineOptions()
    opts.num_threads = 3
    opts.ba_refine_focal_length = opts.ba_refine_principal_point = opts.ba_refine_extra_params = False
    if low_parallax:
        opts.mapper.init_min_tri_angle = 2.0
        opts.mapper.init_min_num_inliers = 40
        opts.mapper.abs_pose_min_num_inliers = 15
        opts.mapper.filter_min_tri_angle = opts.triangulation.min_angle = .5
        opts.triangulation.ignore_two_view_tracks = False

    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        images, maps = scratch / "images", scratch / "maps"
        images.mkdir()
        maps.mkdir()
        names = {path.name: index for index, path in train.items()}
        for path in train.values():
            (images / path.name).symlink_to(path.resolve(strict=True))
        db = scratch / "images.db"
        update_features(db, images, names, metadata["intrinsics"], threads=opts.num_threads)
        models = colmap.incremental_mapping(str(db), str(images), str(maps), options=opts)
        if not models:
            raise ValueError("COLMAP could not initialize from the training images")
        model = max(models.values(), key=lambda m: m.num_reg_images())
        poses, landmarks = [], []
        for key in model.reg_image_ids():
            image = model.images[key]
            i = names[image.name]
            matrix = pose(image)
            quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
            poses.append((i, i / 30, 2, 0, *matrix[:3, 3], *quat))
            for pt in image.points2D:
                if pt.has_point3D():
                    landmarks.append((i, 0, *model.points3D[pt.point3D_id].xyz, *(pt.xy - .5)))

    # The sequence preparer consumes the same pose and landmark TSV layout for both frontends.
    output.mkdir(parents=True, exist_ok=False)
    np.savetxt(output / "orb_poses.tsv", sorted(poses), delimiter="\t",
               fmt=["%d", "%.12f", "%d", "%d"] + ["%.12g"] * 7)
    np.savetxt(output / "orb_landmarks.tsv", landmarks)
    config = dict(frontend="colmap", version=colmap.__version__, registered=len(poses),
                  low_parallax=low_parallax, training_ids=sorted(train))
    (output / "tracker_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Nominal manifest for image paths and intrinsics")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--low-parallax", action="store_true", help="Use the Stage 4 Pool triangulation settings")
    args = parser.parse_args()
    prepare(args.manifest, args.output, args.low_parallax)
