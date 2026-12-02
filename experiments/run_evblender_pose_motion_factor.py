"""Replay local Factory with matched ORB and recorded-camera controls."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from romo_gs.evblender import ev_records
from run_synthetic_nominal_pose_factor import nominal_in_map


ROOT = Path('runs/validation/evblender-factory-pose-motion')
BASE = ROOT.parent / 'evblender-factory-shutter-matched'
SCENE = Path('/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender/blurfactory')
MODELS = {'orb-adjacent': BASE / 'adjacent-metadata', 'orb-recorded': BASE / 'recorded-metadata',
          'midpoint-adjacent': ROOT / 'midpoint-adjacent', 'midpoint-recorded': ROOT / 'midpoint-recorded',
          'fixed-midpoint-recorded': ROOT / 'fixed-midpoint-recorded'}


def load(path):
    return json.loads(path.read_text())


def prepare():
    provided, intrinsics, _, _ = ev_records(SCENE)
    config = load(MODELS['orb-recorded'] / 'config.json')
    recorded = Path(config['manifest'])
    adjacent = Path(load(MODELS['orb-adjacent'] / 'config.json')['manifest'])
    rec_data, adj_data = load(recorded), load(adjacent)
    transform = rec_data['held_out_pose_alignment']
    assert transform == adj_data['held_out_pose_alignment']
    np.testing.assert_allclose(intrinsics, rec_data['intrinsics'], atol=1e-11, rtol=0)
    output = {}
    rows = []
    for protocol in ('adjacent', 'recorded'):
        doc = load(recorded if protocol == 'recorded' else adjacent)
        out_dir = ROOT / f'midpoint-input-{protocol}'
        out_dir.mkdir(parents=True, exist_ok=False)
        doc['source'] += ', local recorded midpoint, camera-local ORB landmarks'
        for row, rec, adj in zip(doc['frames'], rec_data['frames'], adj_data['frames'], strict=True):
            i = row['dataset_index']
            meta = provided[i]
            for field in ('dataset_index', 'timestamp', 'split', 'rgb', 'exposure', 'c2w'):
                assert rec[field] == adj[field]
            np.testing.assert_allclose(row['timestamp'], meta['timestamp'] - provided[0]['timestamp'], atol=1e-12)
            np.testing.assert_allclose(row['exposure'], meta['exposure'], atol=1e-12)
            assert Path(row['rgb']).resolve(strict=True) == Path(meta['rgb']).resolve(strict=True)
            assert meta['split'] == row['split']
            old = np.asarray(row['c2w'])
            new = nominal_in_map(np.asarray(meta['c2w']), transform)
            if row['split'] == 'test':
                np.testing.assert_allclose(new, old, atol=1e-12, rtol=0)
                assert row['reference'] == row['rgb']
                continue
            assert 'depth' not in row and 'reference' not in row
            original = np.load(recorded.parent / rec['landmarks'], allow_pickle=False)
            np.testing.assert_array_equal(original, np.load(adjacent.parent / adj['landmarks'], allow_pickle=False))
            local = (original[:, :3] - old[:3, 3]) @ old[:3, :3]
            changed = original.copy()
            changed[:, :3] = local @ new[:3, :3].T + new[:3, 3]
            restored = (changed[:, :3] - new[:3, 3]) @ new[:3, :3]
            np.testing.assert_allclose(local, restored, atol=2e-6, rtol=0)
            np.testing.assert_array_equal(original[:, 3:], changed[:, 3:])
            output_landmarks = (out_dir / f'landmarks_{i:03d}.npy').resolve()
            np.save(output_landmarks, changed, allow_pickle=False)
            row['landmarks'] = str(output_landmarks)
            row['c2w'] = new.tolist()
            for field in ('velocity', 'angular'):
                world = old[:3, :3] @ row[field]
                row[field] = (new[:3, :3].T @ world).tolist()
                if protocol == 'recorded':
                    expected = np.asarray(meta[field]) / (transform['scale'] if field == 'velocity' else 1.0)
                    np.testing.assert_allclose(row[field], expected, atol=1e-10, rtol=0)
            rows.append({'protocol': protocol, 'frame': i, 'anchors': len(changed),
                         'max_local_anchor_error': float(np.max(np.abs(local-restored)))})
        output[protocol] = out_dir / 'sequence.json'
        output[protocol].write_text(json.dumps(doc, indent=2, allow_nan=False)+'\n')
    (ROOT/'input-audit.json').write_text(json.dumps(rows, indent=2)+'\n')
    return config, output


def train(config, manifest, variant, refinement):
    output = MODELS[variant]
    args = dict(config, manifest=str(manifest), output=str(output), camera_refinement=refinement)
    command = [sys.executable, '-m', 'romo_gs.run']
    for key, value in args.items():
        if value is None or value is False:
            continue
        command.append('--'+key.replace('_','-'))
        if value is not True:
            command.extend(map(str, value if isinstance(value, list) else [value]))
    print(f'Starting {variant}', flush=True)
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = load(output/'summary.json')
    print(variant, summary['gaussians'], summary['held_out_sharp'], flush=True)


def main():
    config, manifests = prepare()
    train(config, manifests['adjacent'], 'midpoint-adjacent', 'joint')
    train(config, manifests['recorded'], 'midpoint-recorded', 'joint')
    train(config, manifests['recorded'], 'fixed-midpoint-recorded', 'velocity')


if __name__ == '__main__':
    main()
