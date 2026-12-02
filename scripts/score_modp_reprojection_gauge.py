"""Score paired MODP PLYs with original and frozen ORB reprojection cameras."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from plyfile import PlyData
import torch
import yaml

from romo_gs.cuda_renderer import rasterize
from romo_gs.geometry import project_parameters, sh0_rgb
from romo_gs.modp_render_control import basis_from_quaternion
from romo_gs.render import tile_lists
from scripts.fit_modp_reprojection_gauge import hash_file, load, save, sim_values
from scripts.modp.reference_cameras import mapped_camera, read_reference_cameras, verify_held_out_cameras


def load_model(run, device):
    vertices = PlyData.read(run / "point_cloud.ply")["vertex"]

    def fields(*names):
        return torch.as_tensor(np.column_stack([vertices[key] for key in names]),
                               dtype=torch.float32, device=device)

    center = fields("x", "y", "z")
    scales = fields("scale_0", "scale_1", "scale_2").exp()
    basis = basis_from_quaternion(fields("rot_0", "rot_1", "rot_2", "rot_3"), scales)
    opacity = fields("opacity").flatten().sigmoid()
    color = sh0_rgb(fields("f_dc_0", "f_dc_1", "f_dc_2"))
    return center, basis, opacity, color


def render_model(model, camera, transfer):
    assert camera.exposure == 0
    projection = project_parameters(*model, camera)
    tiles = tile_lists(projection[0], projection[2], projection[3], projection[6], 0.,
                       camera.height, camera.width, 8, compact=True)
    return rasterize(projection, tiles, camera.height, camera.width, 0., "sharp", 5, None, transfer).rgb.clamp(0, 1)


def score_saved_gauge(gauge_path, baseline_root, candidate_root, output):
    from romo_gs.run import Metrics, average
    from romo_gs.sequence import Sequence

    gauge = load(gauge_path)
    device = torch.device("cuda")
    torch.set_num_threads(4)
    metrics = Metrics(True, device)
    scores = {}
    with torch.inference_mode():
        for scene, frozen in gauge["scenes"].items():
            manifest_path = Path(frozen["recovery"]["manifest"])
            assert hash_file(manifest_path) == frozen["recovery"]["manifest_sha256"]
            poses = Path(frozen["official_pose_file"])
            assert hash_file(poses) == frozen["official_pose_file_sha256"]
            manifest = load(manifest_path)
            official, reference = read_reference_cameras(poses.parent, manifest)
            if "reference_cameras" in frozen:
                assert reference == frozen["reference_cameras"], "Frozen reference camera provenance changed"
            elif reference["protocol"] != "deblurnerf_llff_nominal":
                raise ValueError("Refit the EvBlender gauge to record exposure-midpoint reference cameras")
            initial = sim_values(frozen["initial"])
            verify_held_out_cameras(official, initial, manifest)
            fitted = sim_values(frozen["fitted"])
            sequence = Sequence.manifest(manifest_path)
            views = {}
            for idx, row in enumerate(sequence.records):
                if row["split"] != "test":
                    continue
                i = row["dataset_index"]
                observation = sequence.load(idx, 0, device)
                corrected = mapped_camera(official[i], fitted)
                camera = replace(observation.camera,
                                 rotation=observation.camera.rotation.new_tensor(corrected[:3, :3]),
                                 center=observation.camera.center.new_tensor(corrected[:3, 3]))
                views[i] = observation.reference, observation.camera, camera, corrected.tolist()
            assert sorted(views) == frozen["recovery"]["held_out_ids"]

            scores[scene] = dict(cameras={i: dict(
                original_c2w=np.block([[old.rotation.cpu().numpy(), old.center.cpu().numpy()[:, None]],
                                       [np.array([[0, 0, 0, 1]])]]).tolist(),
                fitted_c2w=pose) for i, (_, old, _, pose) in views.items()})
            for label, run in (("baseline", baseline_root / scene), ("candidate", candidate_root / scene)):
                control = load(run / "control.json")
                manifest_hash = hash_file(Path(control["manifest"]))
                assert manifest_hash == frozen["recovery"]["manifest_sha256"]
                runner_metadata = run / "backend-control.json"
                if runner_metadata.exists():
                    assert load(runner_metadata)["manifest_sha256"] == manifest_hash
                model = load_model(run, device)
                settings = yaml.safe_load((run / "config.yaml").read_text())
                antialias = settings["Model"]["use_anti_aliasing"]
                pose_lr = settings["Mapper"]["CameraOptimizer"]["lr"]
                archived = load(run / "summary.json")
                assert archived["gaussians"] == len(model[0])
                rows = {"original": [], "reprojection": []}
                for i, (reference, original, refined, _) in views.items():
                    for mode, camera in (("original", original), ("reprojection", refined)):
                        rgb = render_model(model, replace(camera, antialias=antialias), control["color_transfer"])
                        rows[mode].append(dict(dataset_index=i, **metrics.measure(rgb, reference)))
                archived_by_id = {row["dataset_index"]: row for row in archived["per_view"]}
                assert len(archived_by_id) == len(archived["per_view"]) and set(archived_by_id) == set(views)
                differences = {
                    key: max(abs(row[key] - archived_by_id[row["dataset_index"]][key])
                             for row in rows["original"])
                    for key in ("psnr", "ssim", "lpips")
                }
                assert max(differences.values()) < .002, (scene, label, differences)
                scores[scene][label] = dict(
                    run=str(run), pose_lr=pose_lr, ply_sha256=hash_file(run / "point_cloud.ply"), old_replay_error=differences,
                    **{mode: dict(per_view=records, means=average([
                        {k: v for k, v in record.items() if k != "dataset_index"} for record in records
                    ])) for mode, records in rows.items()})
            print(scene, {label: scores[scene][label]["reprojection"]["means"]
                          for label in ("baseline", "candidate")}, flush=True)
    save(output, dict(gauge_file=str(gauge_path), gauge_sha256=hash_file(gauge_path), scenes=scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauge", type=Path, required=True, help="Frozen training-only gauge JSON")
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score_saved_gauge(args.gauge, args.baseline_root, args.candidate_root, args.output)


if __name__ == "__main__":
    main()
