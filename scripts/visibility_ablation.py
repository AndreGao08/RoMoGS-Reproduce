"""Separate changes in depth order, footprint and transmission on frozen maps.

A CPU diagnostic on a regular pixel grid. Use the same four sub-exposure
ellipses in the compositing controls. Also compare the single-ellipse
approximations to the four-interval output. No training, RGB target or GT camera.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from romo_gs.frozen_map import load_splats
from romo_gs.geometry import basis_from_quaternion, project_parameters, sh0_rgb
from romo_gs.mapping_io import ONLINE_DIR, load_native_sequence, write_json
from romo_gs.metrics import average
from romo_gs.protocol import SCENES
from romo_gs.shutter import shutter_moments
from romo_gs.time_shutter import TimeShutter, exposure_moments, temporal_moments, temporal_slope
from scripts.validate_shutter import time_poses


def sparse_alpha(moments, opacity, size, stride):
    """Gather all potentially nonzero Gaussian/pixel pairs on the grid."""
    center, depth, spread, conic, gain = (x.numpy() for x in moments)
    peak = opacity[:, None] * gain
    radius = np.sqrt(np.maximum(spread[..., ::2], 0) *
                     (2 * np.log(np.maximum(255 * peak, 1)))[..., None])
    offset = stride // 2
    lo = np.ceil(((center - radius).min(1) - offset) / stride).astype(int)
    hi = np.floor(((center + radius).max(1) - offset) / stride).astype(int) + 1
    span = (hi.clip(0, size) - lo.clip(0, size)).clip(min=0)
    counts = span.prod(1) * (peak.max(1) >= 1/255)
    ids = np.repeat(np.arange(len(peak)), counts)
    local = np.arange(len(ids)) - (np.cumsum(counts)-counts)[ids]
    y, x = np.divmod(local, span[ids, 0])
    x, y = x + lo[ids, 0].clip(min=0), y + lo[ids, 1].clip(min=0)
    px = y * size[0] + x
    du, dv = ((np.stack((x, y), 1)[:, None] * stride + offset - center[ids]).transpose(2, 0, 1))
    xx, xy, yy = conic[ids].transpose(2, 0, 1)
    q = xx*du**2 + 2*xy*du*dv + yy*dv**2
    a = peak[ids] * np.exp(-.5 * q.clip(min=0))
    a = np.where((a >= 1/255) & (depth[ids] > 0), a.clip(max=.999), 0.)
    keep = a.max(1) > 0
    return px[keep], ids[keep], a[keep]


def composite(px, ids, alpha, z, colors, count):
    """Average separately composited layers. An alpha of shape [pairs,1] composites once."""
    image = np.zeros((count, 3))
    if not len(px):
        return image
    for a, depth in zip(alpha.T, np.broadcast_to(z, alpha.shape).T, strict=True):
        order = np.lexsort((ids, depth, px))
        p = px[order]
        begin = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
        # Prefix sum of log transmittance, reset at every new pixel.
        prefix = np.r_[0., np.cumsum(np.log1p(-a[order]))[:-1]]
        prefix -= np.repeat(prefix[begin], np.diff(np.r_[begin, len(px)]))
        weight = np.exp(prefix) * a[order]
        image[p[begin]] += np.add.reduceat(weight[:, None] * colors[ids[order]], begin, axis=0)
    return image / alpha.shape[1]


def compare(nodes, opacity, colors, width, height, stride):
    size = np.array([len(range(stride//2, d, stride)) for d in (width, height)])
    count = size.prod()
    xy, valid, z, cov = nodes
    mid_z = z[:, 2:3].numpy()
    moments = shutter_moments(*nodes, True)
    px, ids, a = sparse_alpha(moments, opacity, size, stride)
    depth = moments[1].numpy()[ids]
    dynamic = composite(px, ids, a, depth, colors, count)
    mean_z = depth.sum(1, keepdims=True) / (depth > 0).sum(1, keepdims=True).clip(min=1)
    shared = composite(px, ids, a, mean_z, colors, count)
    fixed = composite(px, ids, a, mid_z[ids], colors, count)
    merged = composite(px, ids, a.mean(1, keepdims=True), mid_z[ids], colors, count)
    halves = composite(px, ids, a.reshape(len(px), 2, 2).mean(2), mid_z[ids], colors, count)
    frozen = shutter_moments(xy, valid, z, cov[:, 2:3].expand_as(cov), True)
    px, ids, a = sparse_alpha(frozen, opacity, size, stride)
    fixed_cov = composite(px, ids, a, mid_z[ids], colors, count)
    # One common ellipse, support and depth. Vary only the temporal split.
    ellipse = exposure_moments(*nodes)
    center, depth, _, conic, _ = ellipse
    px, ids, a = sparse_alpha([v[:, None] for v in ellipse], opacity, size, stride)
    common_z = depth.numpy()[ids, None]
    single = composite(px, ids, a, common_z, colors, count)
    y, x = np.divmod(px, size[0])
    offset = np.stack((x, y), 1)*stride + stride//2 - center.numpy()[ids]
    slope = temporal_slope(xy, valid, conic).numpy()[ids]
    q = (offset * slope).sum(1, keepdims=True).clip(-1., 1.)
    d = np.minimum(a, .999-a) * q
    dual = composite(px, ids, np.concatenate((a-d, a+d), 1), common_z, colors, count)
    precise = tuple(v.double() if v.is_floating_point() else v for v in nodes)
    moving = temporal_moments(*precise)
    px, ids, a = sparse_alpha(moving, opacity, size, stride)
    temporal = composite(px, ids, a, depth.numpy()[ids, None], colors, count)
    return dict(temporal_vs_four=float(np.abs(temporal - dynamic).mean()),
                order=float(np.abs(dynamic - fixed).mean()),
                footprint=float(np.abs(fixed - fixed_cov).mean()),
                two_halves=float(np.abs(fixed - halves).mean()),
                single_vs_four=float(np.abs(single - dynamic).mean()),
                dual_vs_four=float(np.abs(dual - dynamic).mean()),
                shared_vs_four=float(np.abs(shared - dynamic).mean()),
                temporal_alpha=float(np.abs(fixed - merged).mean()))


def depth_terms(nodes, opacity, view, rotations, centers):
    """Exact signed depth change from camera displacement and a rotated optical axis."""
    xy, valid, z, _ = nodes
    u, v = xy[:, 2].T
    keep = (valid.all(1) & (opacity >= 1/255) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height))
    delta = z[keep] - z[keep, 2:3]
    shift = -((centers - view.center) * rotations[:, :, 2]).sum(-1)
    out = {}
    for key, term in (("translation", shift), ("rotation", delta - shift), ("total", delta)):
        relative = (100 * term.abs() / z[keep, 2:3])[:, [0, 1, 3, 4]].numpy()
        out[key+"_pct"] = float(relative.mean())
    return out


@torch.no_grad()
def score(root, stride):
    path = root / 'input/sequence.json'
    seq = load_native_sequence(path)
    source = root / 'map' / ONLINE_DIR
    control = json.loads((source/'control.json').read_text())
    if control['manifest_sha256'] != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Input and online map differ")
    splats = load_splats(source, 'cpu')
    means = splats['means']
    basis = basis_from_quaternion(splats['quats'], splats['scales'].exp())
    opacity = splats['opacities'].sigmoid()
    colors = sh0_rgb(splats['sh0'][:, 0]).numpy()
    poses = json.loads((source/'tracked_info.json').read_text())['cameras']
    motions = json.loads((source/'camera_motion.json').read_text())
    field = TimeShutter.load(source, 'cpu')
    rows = {}
    for i, frame, motion in zip(seq.train_ids, poses, motions, strict=True):
        if frame['uid'] != i or motion['dataset_index'] != i:
            raise ValueError("Unexpected camera index")
        mat = means.new_tensor(frame['pose'])
        rot = mat[:3, :3].T
        view = replace(seq.load(i, 0, 'cpu').camera, rotation=rot, center=-rot @ mat[:3, 3], antialias=False)
        rotations, centers = time_poses(field, motion, view)
        parts = []
        for rotation, center in zip(rotations, centers, strict=True):
            camera = replace(view, rotation=rotation, center=center)
            xy, _, _, z, _, _, cov = project_parameters(means, basis, None, None, camera)
            parts.append((xy, z > .02, z, cov))
        nodes = tuple(torch.stack(v, 1) for v in zip(*parts, strict=True))
        rgb = compare(nodes, opacity.numpy(), colors, view.width, view.height, stride)
        rows[seq.records[i]['physical_dataset_index']] = rgb | depth_terms(nodes, opacity, view, rotations, centers)
    return dict(mean=average(list(rows.values())), frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--stride', type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not 1 <= args.stride <= 400:
        parser.error('Expected a grid stride in [1,400]')
    scenes = {}
    for name in SCENES:
        if (args.experiment/name).exists():
            scenes[name] = score(args.experiment/name, args.stride)
            print(name, scenes[name]['mean'], flush=True)
    if not scenes:
        parser.error('Expected at least one online snapshot')
    result = dict(stride=args.stride, units="Mean absolute change in encoded RGB, four intervals, online maps. "
                  "Fields ending in _pct are mean absolute changes in camera z relative to midpoint, in percent.",
                  equal_weight_scene_means=average([s['mean'] for s in scenes.values()]), scenes=scenes)
    write_json(args.experiment/'visibility.json', result)
    print(result['equal_weight_scene_means'])


if __name__ == '__main__':
    main()
