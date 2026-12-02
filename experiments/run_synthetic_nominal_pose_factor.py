"""Isolate initial training poses over all five original synthetic scenes."""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from romo_gs.deblurnerf import official_split
from romo_gs.sequence import Sequence


ROOT = Path('runs/validation/synthetic-five-nominal-training-poses')
BASELINE = ROOT.parent/'cuda-swept-tiles'/'cuda'
SCENES = ('blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room')


def load(path):
    return json.loads(path.read_text())


def nominal_in_map(official, alignment):
    rotation = np.asarray(alignment['rotation'])
    scale = alignment['scale']
    origin = np.asarray(alignment['translation'])
    pose = np.eye(4)
    pose[:3,:3] = rotation.T @ official[:3,:3]
    pose[:3,3] = rotation.T @ (official[:3,3]-origin)/scale
    return pose


def prepare(scene):
    source = BASELINE/scene
    config = load(source/'config.json')
    manifest = Path(config['manifest'])
    sequence = Sequence.manifest(manifest)
    document = load(manifest)
    images, truth, K, height, width, holdout = official_split(Path('data/deblurnerf')/scene)
    assert (height,width)==(400,600)
    np.testing.assert_allclose(document['intrinsics'],K,atol=1e-8,rtol=0)
    transform = document['held_out_pose_alignment']
    assert transform['uses_only_tracked_training_poses']
    stage = ROOT/scene/'nominal-input'
    stage.mkdir(parents=True,exist_ok=False)
    rows = []
    split = set()
    for k,row in enumerate(document['frames']):
        i=row['dataset_index']
        assert (row['split']=='test')==(i in holdout)
        assert (manifest.parent/row['rgb']).resolve()==images[i].resolve()
        mapped = nominal_in_map(truth[i],transform)
        for key in ('rgb','reference','landmarks','depth'):
            if row.get(key):
                row[key]=str((manifest.parent/row[key]).resolve(strict=True))
        if i in holdout:
            split.add(i)
            np.testing.assert_allclose(mapped,sequence.records[k]['c2w'],atol=2e-6,rtol=0)
            row['c2w'] = sequence.records[k]['c2w']
            continue
        assert not row.get('reference') and not row.get('depth')
        previous = np.asarray(sequence.records[k]['c2w'])
        R0,R1=previous[:3,:3],mapped[:3,:3]
        landmarks=np.load(row['landmarks'],allow_pickle=False)
        camera_local=(landmarks[:,:3]-previous[:3,3])@R0
        moved=landmarks.copy()
        moved[:,:3]=camera_local@R1.T+mapped[:3,3]
        check=(moved[:,:3]-mapped[:3,3])@R1
        np.testing.assert_allclose(check,camera_local,atol=3e-6,rtol=0)
        file=stage/f'landmarks_{i:03d}.npy'
        np.save(file,moved,allow_pickle=False)
        row['landmarks']=str(file.resolve())
        row['c2w']=mapped.tolist()
        for name,fallback in [('velocity',sequence.velocity[k]),('angular',sequence.angular[k])]:
            reoriented=R1.T@R0@row.get(name,fallback)
            np.testing.assert_allclose(R1@reoriented,R0@row.get(name,fallback),atol=2e-10,rtol=0)
            row[name]=reoriented.tolist()
        rows.append(dict(dataset_index=i,landmarks=len(landmarks),
            max_local_coordinate_error=float(np.max(np.abs(check-camera_local)))))
    assert split==holdout
    document['source']+=', nominal training-pose control'
    output=stage/'sequence.json'
    output.write_text(json.dumps(document,indent=2,allow_nan=False)+'\n')
    (stage/'audit.json').write_text(json.dumps(dict(baseline_manifest=str(manifest),training_frames=rows,
        evaluation_frames=sorted(split)),indent=2)+'\n')
    return config,output


def train(scene,config,manifest,variant):
    output=ROOT/scene/variant
    config=dict(config,output=str(output),manifest=str(manifest))
    command=[sys.executable,'-m','romo_gs.run']
    for key,val in config.items():
        if val is None or val is False:
            continue
        command.append('--'+key.replace('_','-'))
        if val is not True:
            command.extend(map(str,val if isinstance(val,list) else [val]))
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    summary=load(output/'summary.json')
    print(scene,variant,summary['gaussians'],summary['held_out_sharp'],flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('scenes',nargs='+',choices=SCENES)
    parser.add_argument('--factory-repeat',action='store_true')
    args=parser.parse_args()
    for scene in args.scenes:
        config,manifest=prepare(scene)
        train(scene,config,manifest,'nominal')
        if args.factory_repeat and scene=='blurfactory':
            train(scene,config,config['manifest'],'orb-repeat')


if __name__ == '__main__':
    main()
