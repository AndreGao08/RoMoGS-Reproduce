"""Diagnose a negative signed center fit after independent ORB orientation alignment."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from romo_gs.deblurnerf import estimate_similarity, robust_orientation_similarity
from romo_gs.evblender import ev_records
from scripts.fit_modp_reprojection_gauge import hash_file, load, save


def orientation_error(estimate, truth, rotation):
    delta = Rotation.from_matrix((rotation @ estimate[:, :3, :3]).transpose(0, 2, 1) @ truth[:, :3, :3])
    return float(np.degrees(np.sqrt(np.mean(delta.magnitude() ** 2))))


def signed_centers(subset, truth, rotation):
    x, y = subset[:, :3, 3] @ rotation.T, truth[:, :3, 3]
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    norm = float(np.sum(xc**2))
    return float(np.sum(xc * yc) / norm) if norm > 0 else None


def directional_summary(frames, raw, truth, rotation):
    a, b = np.diff(raw[:, :3, 3] @ rotation.T, axis=0), np.diff(truth[:, :3, 3], axis=0)
    source_length, target_length = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    dot = np.sum(a * b, axis=1)
    values = []
    for i in range(len(dot)):
        product = source_length[i] * target_length[i]
        values.append(dict(before=frames[i], after=frames[i + 1], dot=float(dot[i]),
                           cos=float(dot[i] / product) if product > 0 else None,
                           rotated_orb_displacement=a[i].tolist(), reference_displacement=b[i].tolist()))
    net_source, net_target = a.sum(0), b.sum(0)
    length = np.linalg.norm(net_source) * np.linalg.norm(net_target)
    return dict(edges=len(values), reversed_edges=int((dot < 0).sum()), transitions=values,
                net_displacement_cos=float(net_source @ net_target / length) if length else None)


def read_poses(track):
    output = {}
    for line in (track / "orb_poses.tsv").read_text().splitlines():
        frame, _, state, _, *values = line.split("\t")
        if int(state) != 2 or len(values) != 7:
            continue
        record = np.array(values, dtype=float)
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(record[3:]).as_matrix()
        matrix[:3, 3] = record[:3]
        output[int(frame)] = matrix
    return output


def audit(run):
    routing = load(run / "feature-rgb-routing.json")
    capture = load(run / "event-image-audit.json")
    path = Path(capture["dataset"])
    target, _, _, _ = ev_records(path)
    track = run / "track"
    matrices = read_poses(track)
    points = np.loadtxt(track / "orb_landmarks.tsv", ndmin=2)
    groups = []
    for segment in routing["tracking_coordinate_family"]["segments"]:
        ids = segment["valid_frames"]
        if len(ids) < 3:
            continue
        a = np.asarray([matrices[i] for i in ids])
        b = np.asarray([target[i]["c2w"] for i in ids])
        first = a[0,:3,3].copy()
        seeds = (points[points[:,0] == ids[0],2:5] - first) @ a[0,:3,:3]
        normalization = float(np.median(seeds[seeds[:,2] > 0,2]) / 2.)
        a[:,:3,3] = (a[:,:3,3] - first) / normalization
        signed, R, _ = robust_orientation_similarity(a, b)
        positive, _, _, center_fit = estimate_similarity(a, b, "positions")
        blocks = []
        segments = np.array_split(np.arange(len(ids)), 3)
        centers = a[:, :3, 3] @ R.T
        reference_centers = b[:, :3, 3]

        def covariance(indices):
            x, y = centers[indices], reference_centers[indices]
            return float(np.sum((x - x.mean(axis=0)) * (y - y.mean(axis=0))))

        within = sum(covariance(indices) for indices in segments)
        total = covariance(np.arange(len(ids)))
        for j in segments:
            if len(j) < 2:
                continue
            block = [ids[i] for i in j]
            row = dict(frame_ids=block, common_rotation_signed_scale=signed_centers(a[j], b[j], R),
                       direction=directional_summary(block, a[j], b[j], R))
            if len(j) >= 3:
                s_local, R_local, _ = robust_orientation_similarity(a[j], b[j])
                row.update(local_rotation_signed_scale=s_local,
                           local_orientation_rmse_deg=orientation_error(a[j], b[j], R_local))
            blocks.append(row)
        groups.append(dict(map_id=segment["map_id"], generation=segment["map_generation"],
                           frame_ids=ids, first_seen_units=normalization,
                           robust_orientation_signed_scale=signed,
                           orientation_only_rotation_rmse_deg=orientation_error(a,b,R),
                           orientation_only_l2_signed_scale=signed_centers(a,b,R),
                           positive_center_only_scale=positive,
                           center_fit_rotation_rmse_deg=center_fit["rotation_rmse_deg"],
                           direction=directional_summary(ids, a, b, R), chronological_thirds=blocks,
                           center_cross_covariance=dict(total=total, within_chronological_thirds=within,
                                                        between_chronological_thirds=total-within)))
    result = dict(train_only=True, raw_capture_sha256={name:hash_file(track/name) for name in (
        "orb_poses.tsv", "orb_landmarks.tsv", "orb_poses.tsv.generations.tsv")},
                  selected_generation=routing["tracking_coordinate_family"]["selected_map_generation"], segments=groups)
    save(run / "negative-scale-training-audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
