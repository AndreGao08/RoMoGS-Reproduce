"""Exchange per-camera sparse point samples between matched ORB and SIFT streams."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path('runs/validation')
DESTINATION = ROOT / 'synthetic-crossed-poses-and-landmarks'
SOURCES = {'orb': 'huber-ssim-lm', 'sift': 'synthetic-offline-colmap-mapper'}
HOLDOUT = {0, 8, 16, 24, 32}
INPUT_FIELDS = ('dataset_index', 'split', 'timestamp', 'rgb', 'reference', 'exposure')


def read_run(scene, label):
    config = json.loads((ROOT / SOURCES[label] / scene / 'config.json').read_text())
    source = Path(config['manifest'])
    sequence = json.loads(source.read_text())
    index = {frame['dataset_index']: frame for frame in sequence['frames']}
    return config, source, sequence, index


def prepare(scene, pose_label):
    landmark_label = 'orb' if pose_label == 'sift' else 'sift'
    config, pose_manifest, sequence, poses = read_run(scene, pose_label)
    _, landmark_manifest, landmark_sequence, points = read_run(scene, landmark_label)
    assert set(poses) == set(points)
    assert sequence['intrinsics'] == landmark_sequence['intrinsics']
    controls = {'pose_source': str(pose_manifest), 'landmark_source': str(landmark_manifest),
                'pose_label': pose_label, 'landmark_label': landmark_label, 'per_frame': []}
    case = f'{pose_label}-pose-{landmark_label}-points'
    output = DESTINATION / scene / case
    stage = output.with_suffix('.data')
    stage.mkdir(parents=True, exist_ok=False)
    for index, frame in poses.items():
        donor = points[index]
        for name in ('rgb', 'reference', 'depth', 'landmarks'):
            if name in frame:
                frame[name] = str((pose_manifest.parent / frame[name]).resolve(strict=True))
        for name in INPUT_FIELDS:
            donor_value = donor.get(name)
            if name in ('rgb', 'reference') and donor_value is not None:
                donor_value = str((landmark_manifest.parent / donor_value).resolve(strict=True))
            assert frame.get(name) == donor_value, (scene, index, name)
        if frame['split'] == 'test':
            assert index in HOLDOUT
            continue
        assert index not in HOLDOUT and 'depth' not in frame
        donor_pose = np.array(donor['c2w'])
        target_pose = np.array(frame['c2w'])
        # Preserve each sample's pixel, camera-axis depth, color and scale.
        sampled = np.load(landmark_manifest.parent / donor['landmarks'])
        local = (sampled[:, :3] - donor_pose[:3, 3]) @ donor_pose[:3, :3]
        assert (local[:, 2] >= .029).all(), (scene, index)
        transported = sampled.copy()
        transported[:, :3] = local @ target_pose[:3, :3].T + target_pose[:3, 3]
        recovered = (transported[:, :3] - target_pose[:3, 3]) @ target_pose[:3, :3]
        error = float(np.max(np.abs(local - recovered)))
        assert error < 1e-5, (scene, index, error)
        filename = f'landmarks_{index:03d}.npy'
        np.save(stage / filename, transported)
        frame['landmarks'] = filename
        controls['per_frame'].append({'dataset_index': index, 'samples': len(sampled),
                                     'max_coordinate_roundtrip_error': error})
    sequence['source'] = f'Deblur-NeRF/{scene}, {pose_label} poses, {landmark_label} camera-local landmarks'
    sequence['crossed_geometry_control'] = controls
    manifest = stage / 'sequence.json'
    manifest.write_text(json.dumps(sequence, indent=2, allow_nan=False) + '\n')
    return config, manifest, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene', choices=('blurfactory','blurtanabata'))
    parser.add_argument('pose_label', choices=tuple(SOURCES))
    args = parser.parse_args()
    config, manifest, output = prepare(args.scene, args.pose_label)
    config.update(manifest=str(manifest), output=str(output))
    argv = [sys.executable, '-m', 'romo_gs.run']
    for key, value in config.items():
        if value is None or value is False:
            continue
        argv.append('--' + key.replace('_', '-'))
        if value is not True:
            argv.extend(map(str, value if isinstance(value, list) else [value]))
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(args.scene, output.name, json.loads((output/'summary.json').read_text())['held_out_sharp'], flush=True)


if __name__ == '__main__':
    main()
