"""Validate Factory's depth convention and compare the input sparse geometry."""
import json
import os
from pathlib import Path
from statistics import mean

os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2
import numpy as np

from romo_gs.deblurnerf import official_split
from cross_synthetic_pose_landmarks import read_run


ROOT = Path('runs/validation')
DEPTH = ROOT / 'factory-blender-depth-verified-cameras'
SCENE = Path('data/deblurnerf/blurfactory')
CLEAR = ROOT / 'deblurnerf-official-clear/blurfactory'


def depth_image(index):
    image = cv2.imread(str(DEPTH / f'depth_{index:04d}.exr'), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(index)
    if image.ndim == 3:
        image = image[..., 0]
    return np.where(np.isfinite(image) & (image > .05) & (image < 25), image, 0.)


def stable(image):
    kernel = np.ones((7, 7), np.uint8)
    return ((image > .05)
            & (cv2.dilate(image, kernel) - cv2.erode(image, kernel) < .05 * image))


def project(points, pose, K):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    xy = local[..., :2] / np.maximum(local[..., 2:], .03) * K[:2] + K[2:]
    return local[..., 2], xy


def sample(xy, z, depth):
    h, w = depth.shape
    px = np.rint(xy).astype(int)
    valid = (px[:, 0] >= 5) & (px[:, 0] < w-5) & (px[:, 1] >= 5) & (px[:, 1] < h-5) & (z > .05)
    target = np.zeros(z.shape, dtype=depth.dtype)
    target[valid] = depth[px[valid, 1], px[valid, 0]]
    ok = stable(depth)
    valid[valid] = ok[px[valid, 1], px[valid, 0]]
    return valid, target


def cross_frame(poses, K, ids, depths):
    reports = {}
    for convention in ('camera_z','ray_length'):
        comparisons = []
        for i, j in zip(ids[:-1], ids[1:]):
            src, dst = depths[i], depths[j]
            y, x = np.nonzero(stable(src))
            x, y = x[::16], y[::16]
            rays = np.c_[(np.column_stack((x,y))-K[2:])/K[:2],np.ones(len(x))]
            local = src[y,x,None] * rays
            if convention == 'ray_length':
                local /= np.linalg.norm(rays, axis=1, keepdims=True)
            world = local @ poses[i,:3,:3].T + poses[i,:3,3]
            z, xy = project(world, poses[j], K)
            valid, expected = sample(xy, z, dst)
            if convention == 'ray_length':
                z = z * np.sqrt(1+np.sum(((xy-K[2:])/K[:2])**2, axis=1))
            err = np.abs(z[valid] / expected[valid] - 1)
            comparisons.append({'train_frame_from': i, 'train_frame_to': j, 'points_compared': len(err),
                                'median_relative_error': float(np.median(err))})
        reports[convention] = {'mean_pair_median_relative_error': mean(row['median_relative_error'] for row in comparisons),
                               'pairs': comparisons}
    return reports


def anchors(poses, K, depths, label):
    _, manifest, doc, inputs = read_run('blurfactory', label)
    alignment = doc['held_out_pose_alignment']
    scale = alignment['scale']
    R, t = np.asarray(alignment['rotation']), np.asarray(alignment['translation'])
    rows = []
    for i, record in inputs.items():
        if record['split'] != 'train':
            continue
        points = np.load(manifest.parent / record['landmarks'])[:, :3]
        transformed = scale * points @ R.T + t
        z, xy = project(transformed, poses[i], K)
        valid, expected = sample(xy, z, depths[i])
        error = np.abs(z[valid]/expected[valid] - 1)
        rows.append({'training_frame': i, 'samples': len(error),
                     'median_absolute_relative_error': float(np.median(error))})
    return {'mean_frame_median_absolute_relative_error': mean(row['median_absolute_relative_error'] for row in rows),
            'per_frame': rows}


def preview_check():
    rows = []
    for i in (3,21):
        rgb = cv2.imread(str(DEPTH/f'{i:03d}.png'),cv2.IMREAD_COLOR)/255
        ref = cv2.imread(str(CLEAR/f'{i:03d}.png'),cv2.IMREAD_COLOR)/255
        # Report color and edge-location similarity separately.
        reference_gray = cv2.cvtColor(ref.astype(np.float32),cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(rgb.astype(np.float32),cv2.COLOR_BGR2GRAY)
        edges = np.hypot(cv2.Sobel(current_gray,-1,1,0),cv2.Sobel(current_gray,-1,0,1))
        ref_edges = np.hypot(cv2.Sobel(reference_gray,-1,1,0),cv2.Sobel(reference_gray,-1,0,1))
        rows.append({'training_frame':i, 'rgb_psnr':float(-10*np.log10(np.mean((rgb-ref)**2))),
                     'rgb_correlation':float(np.corrcoef(rgb.ravel(),ref.ravel())[0,1]),
                     'edge_strength_correlation':float(np.corrcoef(edges.ravel(),ref_edges.ravel())[0,1])})
    return rows


if __name__ == '__main__':
    _, poses, K, _, _, heldout = official_split(SCENE)
    ids = sorted(set(range(len(poses))) - heldout)
    depths = {i: depth_image(i) for i in ids}
    K = np.asarray(K)
    conventions = cross_frame(poses,K,ids,depths)
    print({k: x['mean_pair_median_relative_error'] for k,x in conventions.items()}, flush=True)
    assert conventions['camera_z']['mean_pair_median_relative_error'] < .002
    assert conventions['camera_z']['mean_pair_median_relative_error'] < conventions['ray_length']['mean_pair_median_relative_error']
    sparse = {label: anchors(poses,K,depths,label) for label in ('orb','sift')}
    report = {'provenance': str(DEPTH/'provenance.json'), 'preview_rgb_checks':preview_check(),
              'depth_conventions': conventions, 'sparse_geometry': sparse}
    (ROOT/'factory-blender-reference-depth-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['preview_rgb_checks'],flush=True)
    print({k: x['mean_frame_median_absolute_relative_error'] for k,x in sparse.items()},flush=True)
