"""Independently triangulate frozen clear evaluation views, then score archived map depths."""
import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from verify_ev_dataset_gt import GAUGES, HOLD, ROOT, SCENES, cv_poses, raw_reference, read, save, sha
from verify_ev_three_view_midpoint import camera_projections

RATIO = .75
MIN_ANGLE = 1.
MAX_ERROR = 1.5
ALPHA = .90
SUPPORT = ROOT / "heldout-clear-sparse-depth-support.json"
OUT = ROOT / "heldout-clear-sparse-depth-scores.json"


def stats(values):
    values = np.asarray(values)
    if not len(values):
        return {"n": 0}
    a, b, c = np.quantile(values, [.1, .5, .9])
    return dict(n=len(values), p10=float(a), median=float(b), p90=float(c), mean=float(values.mean()),
                min=float(np.min(values)), max=float(np.max(values)))


def match(matcher, a, b):
    def direction(x, y):
        return {r[0].queryIdx: r[0].trainIdx for r in matcher.knnMatch(x, y, k=2)
                if len(r) == 2 and r[0].distance < RATIO * r[1].distance}
    ab, ba = direction(a, b), direction(b, a)
    return {i: j for i, j in ab.items() if ba.get(j) == i}


def projected(world, pose, K):
    camera = (world - pose[:3, 3]) @ pose[:3, :3]
    x = camera @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return x[:, :2] / x[:, 2:], x[:, 2]


def triangulation(keys, idx_a, idx_b, target_idx, cameras, ids, K):
    a, target, b = ids
    sa, sb = keys[a][idx_a], keys[b][idx_b]
    qa = camera_projections(cameras, ids, K)
    baseline = np.linalg.norm(cameras[a][:3, 3] - cameras[b][:3, 3])
    if qa is None or baseline < 1e-9:
        return [], {"zero_baseline": len(sa)}
    h = cv2.triangulatePoints(qa[0], qa[2], sa.T.copy(), sb.T.copy()).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = baseline * (h[:, :3] / h[:, 3:]) @ cameras[a][:3, :3].T + cameras[a][:3, 3]
    uv_a, z_a = projected(xyz, cameras[a], K)
    uv_b, z_b = projected(xyz, cameras[b], K)
    uv_t, z_t = projected(xyz, cameras[target], K)
    va, vb = xyz - cameras[a][:3, 3], xyz - cameras[b][:3, 3]
    angles = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(va, vb), axis=1), (va * vb).sum(1)))
    ea, eb, et = [np.linalg.norm(pred - seen, axis=1)
                  for pred, seen in ((uv_a, sa), (uv_b, sb), (uv_t, keys[target][target_idx]))]
    pos = np.isfinite(xyz).all(1) & (z_a > 0) & (z_b > 0)
    separated = pos & (angles >= MIN_ANGLE)
    good_pair = separated & (ea <= MAX_ERROR) & (eb <= MAX_ERROR)
    independent = good_pair & (z_t > 0) & (et <= MAX_ERROR)
    # Keep the projected ray inside the image with a complete 2x2 neighborhood for sampling.
    interior = independent & ((uv_t >= 0.) & (uv_t < [599., 399.])).all(1)
    counts = dict(endpoint_positive=int(pos.sum()), angle_gate=int(separated.sum()),
                  endpoint_reprojection_gate=int(good_pair.sum()), target_independent_gate=int(independent.sum()),
                  interior_gate=int(interior.sum()))
    results = []
    for i in np.flatnonzero(interior):
        results.append(dict(target_keypoint=int(target_idx[i]), source_frames=[a, b],
                            source_keypoints=[int(idx_a[i]), int(idx_b[i])],
                            source_xy=[sa[i].tolist(), sb[i].tolist()], xyz_native=xyz[i].tolist(),
                            target_measured_xy=keys[target][target_idx[i]].tolist(),
                            target_projected_xy=uv_t[i].tolist(), target_z_native=float(z_t[i]),
                            target_validation_error_px=float(et[i]), endpoint_errors_px=[float(ea[i]), float(eb[i])],
                            parallax_deg=float(angles[i])))
    return results, counts


def support_scene(scene):
    gauge = read(GAUGES[scene])
    folder = Path(gauge["official_pose_file"]).parent
    pose_path = folder / "poses_bounds.npy"
    assert sha(pose_path) == gauge["official_pose_file_sha256"]
    poses, _ = cv_poses(pose_path)
    cameras = {i: poses[i] for i in HOLD}
    intrinsics = gauge["intrinsics"]
    fx, fy, cx, cy = intrinsics
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    track_file = Path(gauge["recovery"]["manifest"])
    train = read(track_file)
    assert sha(track_file) == gauge["recovery"]["manifest_sha256"]
    test_rgb = {r["dataset_index"]: (track_file.parent / r["reference"]).resolve()
                for r in train["frames"] if r["split"] == "test"}
    assert sorted(test_rgb) == HOLD and HOLD == gauge["recovery"]["held_out_ids"]
    assert not (set(HOLD) & {r["dataset_index"] for r in train["frames"] if r["split"] == "train"})
    stamps = folder / "images_1/timestamps.npz"
    with np.load(stamps) as z:
        assert np.flatnonzero(z["timestamps_start"] == z["timestamps_end"]).tolist() == HOLD
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher(cv2.NORM_L2)
    features, descriptors = {}, {}
    metadata = {}
    for i, path in test_rgb.items():
        assert path == (folder / "images_1" / f"{i:02d}.png").resolve()
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        assert img.shape == (400, 600)
        k, descriptors[i] = sift.detectAndCompute(img, None)
        features[i] = np.array([p.pt for p in k], dtype=float)
        assert len(k) > 1
        metadata[i] = dict(path=str(path), sha256=sha(path), keypoints=len(k), c2w_native=cameras[i].tolist())
    matches = {}
    for a, b in combinations(HOLD, 2):
        m = match(bf, descriptors[a], descriptors[b])
        matches[a, b], matches[b, a] = m, {j: i for i, j in m.items()}
    frames = {}
    for i in HOLD:
        winning = {}
        pairs = []
        for a, b in combinations([j for j in HOLD if j != i], 2):
            loop_keys = [(ka, ki, kb) for ki, ka in matches[i, a].items()
                         if (kb := matches[i, b].get(ki)) is not None and matches[a, b].get(ka) == kb]
            if not loop_keys:
                continue
            idx_a, tgt, idx_b = np.asarray(loop_keys, dtype=int).T
            supported, counts = triangulation(features, idx_a, idx_b, tgt, cameras, (a, i, b), K)
            pairs.append(dict(endpoints=[a, b], matching_loops=len(loop_keys), stages=counts))
            for row in supported:
                k = row["target_keypoint"]
                if row["parallax_deg"] > winning.get(k, {"parallax_deg": -1.})["parallax_deg"]:
                    winning[k] = row
        # Exact duplicate keypoint locations may be separate SIFT orientations.
        location = set()
        final = []
        for row in sorted(winning.values(), key=lambda r: (-r["parallax_deg"], r["target_keypoint"])):
            coord = tuple(row["target_measured_xy"])
            if coord not in location:
                final.append(row)
                location.add(coord)
        frames[i] = dict(samples=len(final), pre_dedup_keypoint_count=len(winning), pairs=pairs, points=final,
                         independent_target_px=stats([r["target_validation_error_px"] for r in final]),
                         endpoint_px=stats([v for r in final for v in r["endpoint_errors_px"]]),
                         parallax_deg=stats([r["parallax_deg"] for r in final]))
        print(scene, "support", i, len(final), flush=True)
    return dict(pose_path=str(pose_path), pose_sha256=sha(pose_path), timing_sha256=sha(stamps),
                intrinsics=intrinsics, references=metadata, frames=frames)


def make_support():
    if SUPPORT.is_file():
        raise FileExistsError(f"Support is already frozen at {SUPPORT}")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    save(SUPPORT, dict(method=dict(ratio=RATIO, minimum_angle=MIN_ANGLE, endpoint_and_target_px=MAX_ERROR,
                                   target_excluded_from_triangulation=True, views=HOLD,
                                   feature="OpenCV SIFT, mutual ratio and a closed matching triangle",
                                   dedup="strongest qualifying parallax per target keypoint, then exact xy dedup"),
                       scenes={scene: support_scene(scene) for scene in SCENES}))


def depth_samples(alpha, depth, xy):
    ij = np.floor(xy).astype(int)
    u, v = (xy - ij).T
    x, y = ij.T
    keys = (y[:, None] + [0, 0, 1, 1], x[:, None] + [0, 1, 0, 1])
    weights = np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), axis=1)
    a = alpha[keys]
    z = depth[keys]
    used = weights > 1e-12
    ok = ((a >= ALPHA) | ~used).all(1) & (((z > 0) & np.isfinite(z)) | ~used).all(1)
    interp = np.sum(np.where(used, z, 0.) * weights, axis=1)
    maximum = np.max(np.where(used, z, -np.inf), axis=1)
    minimum = np.min(np.where(used, z, np.inf), axis=1)
    spread = np.divide(maximum - minimum, interp, out=np.zeros_like(interp), where=interp > 0.)
    return ok, interp, (a * weights).sum(1), spread


def run_info(scene, arms):
    case = ROOT.parent / "evblender-fixed-oracle-poses" / scene
    entries = {}
    for steps, mode in arms:
        root = case / f"{steps}-steps"
        label = "oracle-fixed" if mode == "gt" else "orb-fixed"
        arm = f"{steps}-{mode}"
        directory = root / label / "map"
        independently_scored = ROOT / scene / arm / "verified.json"
        reference_hash = None
        if independently_scored.exists():
            reference_hash = read(independently_scored)["ply_sha256"]
        elif (root / "score.json").exists():
            reference_hash = read(root / "score.json")[label]["ply_sha256"]
        assert reference_hash is not None, arm
        ply = directory / "point_cloud.ply"
        assert sha(ply) == reference_hash
        entries[arm] = (directory, reference_hash)
    return entries


def score_scene(scene, support, arms):
    import torch
    import yaml
    from audit_factory_coverage_depth import check
    from audit_public_coverage_bound import linear_model
    from audit_synthetic_public_backend import load_model
    from romo_gs.geometry import project_parameters
    from romo_gs.cuda_renderer import rasterize
    from romo_gs.render import tile_lists
    from romo_gs.sequence import Sequence

    assert check("cuda") < 1e-5
    gt, _, calibration = raw_reference(scene)
    gauge = read(GAUGES[scene])
    assert sha(GAUGES[scene]) == calibration["training_pixel_gauge_sha256"]
    origin = np.asarray(gauge["reference_cameras"]["reference_origin"])
    scale = gauge["reference_cameras"]["world_units_per_reference_unit"] * gauge["fitted"]["scale"]
    rotation = np.asarray(gauge["fitted"]["rotation"])
    translation = np.asarray(gauge["fitted"]["translation"])
    normalizer = gauge["reference_cameras"]["world_units_per_reference_unit"]
    assert support["pose_sha256"] == calibration["file_sha256"]["poses_bounds.npy"]
    frames = {}
    cameras = {}
    for j in HOLD:
        frame = support["frames"][str(j)]
        ref = support["references"][str(j)]
        assert sha(Path(ref["path"])) == ref["sha256"]
        pose = np.asarray(ref["c2w_native"])
        np.testing.assert_allclose(rotation @ gt[j, :3, :3], pose[:3, :3], atol=1e-11, rtol=0)
        np.testing.assert_allclose((scale * rotation @ gt[j, :3, 3]) + origin + normalizer * translation,
                                   pose[:3, 3], atol=1e-11, rtol=0)
        points = np.asarray([p["xyz_native"] for p in frame["points"]], dtype=float).reshape(-1, 3)
        world_map = (points - origin - normalizer * translation) @ rotation / scale
        local = (world_map - gt[j, :3, 3]) @ gt[j, :3, :3]
        truth = np.array([p["target_z_native"] for p in frame["points"]])
        np.testing.assert_allclose(local[:, 2] * scale, truth, atol=1e-10, rtol=1e-10)
        xy = np.array([p["target_projected_xy"] for p in frame["points"]], dtype=float).reshape(-1, 2)
        K = np.array(support["intrinsics"])
        np.testing.assert_allclose(local[:, :2] / local[:, 2:] * K[:2] + K[2:], xy, rtol=0, atol=1e-9)
        frames[j] = dict(xy=xy, truth=truth, models={})
        cameras[j] = gt[j]
    entries = run_info(scene, arms)
    with torch.inference_mode():
        for label, (run, _) in entries.items():
            cfg = read(run / "control.json")
            seq = Sequence.manifest(Path(cfg["manifest"]))
            aa = yaml.safe_load((run / "config.yaml").read_text())["Model"]["use_anti_aliasing"]
            model = linear_model(load_model(run, "cuda"), cfg["color_transfer"])
            for uid, row in enumerate(seq.records):
                if row["split"] != "test":
                    continue
                j = row["dataset_index"]
                assert j in HOLD
                base = seq.load(uid, 0, "cuda").camera
                assert base.exposure == 0
                cam = replace(base, rotation=base.rotation.new_tensor(cameras[j][:3, :3]),
                              center=base.center.new_tensor(cameras[j][:3, 3]), antialias=aa)
                proj = project_parameters(*model, cam)
                tile = tile_lists(proj[0], proj[2], proj[3], proj[6], 0., cam.height, cam.width, 8, compact=True)
                rendered = rasterize(proj, tile, cam.height, cam.width, 0., "sharp", 5, None,
                                     "encoded", expected_depth=True)
                sample = depth_samples(rendered.coverage.cpu().numpy(), rendered.expected_depth.cpu().numpy() * scale,
                                       frames[j]["xy"])
                frames[j]["models"][label] = sample
            del model
            print(scene, "scored", label, flush=True)

    reports = {}
    for label in entries:
        assert all(label in row["models"] for row in frames.values())
    for scope, labels in (("matched_100", ["100-orb", "100-gt"]), ("all_available", list(entries))):
        views = []
        for frame, row in sorted(frames.items()):
            n = len(row["truth"])
            common = np.logical_and.reduce([row["models"][label][0] for label in labels])
            scores = {}
            for label in labels:
                ok, depth, alpha, spread = row["models"][label]
                error = abs(depth[common] / row["truth"][common] - 1.)
                scores[label] = dict(coverage_points=int(ok.sum()), coverage_fraction=float(ok.mean()) if n else None,
                                     abs_relative_depth=stats(error), neighborhood_relative_depth_spread=stats(spread[common]),
                                     alpha=stats(alpha[common]))
            views.append(dict(frame=frame, support=n, common=int(common.sum()), coverage=float(common.mean()) if n else None,
                              arms=scores, common_support_indices=np.flatnonzero(common).tolist()))
        reports[scope] = dict(views=views, common=sum(v["common"] for v in views),
                              support=sum(v["support"] for v in views), views_with_support=sum(bool(v["common"]) for v in views),
                              frame_equal_median_relative_depth={
                                  label: mean(v["arms"][label]["abs_relative_depth"]["median"] for v in views if v["common"])
                                  if any(v["common"] for v in views) else None for label in labels})
    return dict(scene=scene, physical_units_per_map_unit=scale, gauge_sha256=sha(GAUGES[scene]),
                arms={k: dict(run=str(d), ply_sha256=h) for k, (d, h) in entries.items()}, comparisons=reports)


def write_report(result):
    lines = ["# EvBlender 留出图的独立稀疏深度核验",
             "仅用已留出的五张清晰图和数据集真实相机。SIFT 双向比率阈值为 0.75，匹配须在三个视图中闭环。目标视图只验证三角点，另两视图须为正深度、夹角至少 1°，两端与独立目标重投影误差均不超过 1.5 像素。每个目标点保留视差最大的合格三角点，去掉相同像素的重复特征。支撑点在读取地图前冻结。"]
    table = ["| 场景 | 共同覆盖 / 支撑点 | 有共同覆盖的视角 | 固定 ORB 100 步 | 固定 GT 100 步 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for scene, data in result["scenes"].items():
        d = data["comparisons"]["matched_100"]
        error = d["frame_equal_median_relative_depth"]
        cells = [f"{error[key]:.2%}" if error[key] is not None else "无" for key in ("100-orb", "100-gt")]
        table.append(f"| {scene} | {d['common']} / {d['support']} | {d['views_with_support']} / 5 | {' | '.join(cells)} |")
    lines.append("\n".join(table))
    matched = [d["comparisons"]["matched_100"]["frame_equal_median_relative_depth"]
               for d in result["scenes"].values()]
    if matched and all(a["100-gt"] is not None and a["100-orb"] is not None
                       and a["100-gt"] < a["100-orb"] for a in matched):
        lines.append("固定 GT 在四场共同覆盖的清晰留出特征上都降低了轴向深度误差。")
    lines.append("误差为轴向相对深度误差，先对共同支撑点取逐图中位数，再在有共同覆盖的图上等权平均。"
                 "按三角点投影到目标图的亚像素位置采样。四邻域中参与双线性插值的像素均须满足不透明度至少 0.90。"
                 "高斯深度为逐像素按透射率和不透明度加权的期望深度，薄结构、遮挡边缘和沿射线的混合仍可能影响数值。"
                 "支撑集中于清晰、纹理丰富且能跨视图匹配的区域，只描述这些共同可见点。")
    fac = result["scenes"].get("blurfactory", {}).get("comparisons", {}).get("all_available")
    if fac and "1000-gt" in fac["frame_equal_median_relative_depth"]:
        errors = fac["frame_equal_median_relative_depth"]
        vals = "、".join(f"{k} 为 {v:.2%}" if v is not None else f"{k} 无共同样本" for k, v in errors.items())
        lines.append(f"Factory 在全部已评分组共同覆盖的 {fac['common']} / {fac['support']} 个支撑点上，{vals}。")
        paired = [v["arms"] for v in fac["views"] if v["common"]]
        worse = sum(a["1000-gt"]["abs_relative_depth"]["median"] > a["100-gt"]["abs_relative_depth"]["median"]
                    for a in paired)
        if paired:
            lines.append(f"Factory 固定 GT 的 1,000 步地图在 {worse} / {len(paired)} 个共同覆盖"
                         "视角的轴向误差高于 100 步。")
        if "1000-orb" not in errors:
            lines.append("Factory 固定 ORB 的 1,000 步地图尚无可核对的评分归档。")
    lines.append("[冻结支撑点及源图哈希](heldout-clear-sparse-depth-support.json) · [逐视角评分](heldout-clear-sparse-depth-scores.json)")
    (ROOT / "清晰留出稀疏深度核验.md").write_text("\n\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("support", "100", "factory"))
    args = parser.parse_args()
    if args.stage == "support":
        make_support()
        return
    import torch

    torch.set_num_threads(1)
    document = read(SUPPORT)
    support_hash = sha(SUPPORT)
    result = read(OUT) if OUT.exists() else dict(scenes={})
    if result["scenes"]:
        assert result["support_sha256"] == support_hash
    scenes = SCENES if args.stage == "100" else ("blurfactory",)
    for scene in scenes:
        arms = [(100, "orb"), (100, "gt")]
        if args.stage == "factory":
            arms.append((1000, "gt"))
            if (ROOT / scene / "1000-orb/verified.json").exists():
                arms.append((1000, "orb"))
        result["scenes"][scene] = score_scene(scene, document["scenes"][scene], arms)
    result.update(support_sha256=support_hash, alpha_threshold_every_sampled_neighbor=ALPHA,
                  test_only_after_frozen_maps=True, depth_space="axial depth in dataset-native length units")
    save(OUT, result)
    write_report(result)


if __name__ == "__main__":
    main()
