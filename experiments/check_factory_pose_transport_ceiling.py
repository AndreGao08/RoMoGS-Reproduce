"""Independent paired frozen-geometry transport under externally known training poses."""
from dataclasses import replace
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import torch
from audit_synthetic_public_backend import config, load, load_model
from audit_public_coverage_bound import linear_model, sharp_linear
from verify_synthetic_pose_trials import ROOT
from verify_factory_reference_depth import SCENE
from romo_gs.color import encode_display
from romo_gs.run import Metrics, average
from romo_gs.deblurnerf import official_split
from romo_gs.sequence import Sequence


def to_map(official_pose, gauge):
    scale = gauge["scale"]
    source = np.eye(4)
    source[:3,:3] = scale*np.asarray(gauge["rotation"])
    source[:3,3] = gauge["translation"]
    pose = np.linalg.solve(source, official_pose)
    pose[..., :3,:3] *= scale
    return pose


def transplant(model, src, dst, birth_ids, transform_size=1.):
    xyz, basis, opacity, color = model
    visible = birth_ids>=0
    rows = birth_ids[visible]
    a = xyz.new_tensor(src[rows])
    b = xyz.new_tensor(dst[rows])
    rotations = b[:,:3,:3] @ a[:,:3,:3].transpose(1,2)
    xyz2, basis2 = xyz.clone(), basis.clone()
    relative = xyz[visible]-a[:,:3,3]
    xyz2[visible] = b[:,:3,3] + transform_size * (rotations @ relative[:,:,None]).squeeze(-1)
    basis2[visible] = transform_size * rotations @ basis[visible]
    assert torch.isfinite(xyz2).all()
    return xyz2,basis2,opacity,color


def frame_poses(camera_rows, n=34):
    poses = np.tile(np.eye(4),(n,1,1))
    for row in camera_rows:
        poses[int(row['frame'])]=np.linalg.inv(row['raw_pose'])
    return poses


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    base = ROOT/'baseline'
    sequence = Sequence.manifest(Path(load(base/'control.json')['manifest']))
    _, truth,_,_,_,holdouts = official_split(SCENE)
    batch = load(base/'birth-batches.json')['cameras']
    present = {row['frame'] for row in batch}
    assert present.isdisjoint(holdouts)
    raw = frame_poses(batch)
    prov = np.load(base/'birth-provenance.npz')
    ids = prov['final_ids']
    frames = np.full(ids.shape, -1)
    frames[ids>=0] = prov['birth_frame'][ids[ids>=0]]
    assert set(np.unique(frames))==present|{-1}
    src = load_model(base,'cuda')
    np.testing.assert_array_equal(src[0].cpu().numpy(),prov['final_xyz'])
    model = linear_model(src,'gamma22')
    metrics = Metrics(True,'cuda')
    gauge_file = ROOT/'orb-reprojection-gauge.json'
    gauges=load(gauge_file)['scenes']['blurfactory']
    result = {}
    for label in ('initial','fitted'):
        g=gauges[label]
        cameras=to_map(truth,g)
        destinations = raw.copy()
        tr=sorted(present)
        destinations[tr]=cameras[tr]
        changed=transplant(model,raw,destinations,frames)
        data={}
        for mode,current in [('frozen',model),('known_training_pose',changed)]:
            scored=[]
            for uid,r in enumerate(sequence.records):
                if r['split']!='test': continue
                j=r['dataset_index']
                s=sequence.load(uid,0,'cuda')
                camera=replace(s.camera,rotation=s.rgb.new_tensor(cameras[j,:3,:3]),center=s.rgb.new_tensor(cameras[j,:3,3]),
                               antialias=config(base)['Model']['use_anti_aliasing'])
                rgb=encode_display(sharp_linear(current,camera).rgb,'gamma22').clamp(0,1)
                scored.append(dict(frame=j, **metrics.measure(rgb,s.reference)))
            data[mode]=dict(views=scored,mean=average([{k:v for k,v in row.items() if k!='frame'} for row in scored]))
        result[label]=data
        print(label, [v['mean'] for v in data.values()])
    (ROOT/'frozen-nominal-training-pose-transport.json').write_text(json.dumps(dict(cases=result,
        frozen_gauge_sha256=sha256(gauge_file.read_bytes()).hexdigest(), frames=sorted(present)),indent=2)+'\n')


if __name__=='__main__':
    evaluate()
