"""Cross-validate evaluation camera calibration on tracked training views only."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from audit_synthetic_training_pose_drift import load_pose
from romo_gs.deblurnerf import official_split, estimate_similarity
from romo_gs.run import Metrics, average
from romo_gs.render import render
from romo_gs.sequence import Sequence
from scripts.audit_pose_alignment import interpolate_corrections, map_camera_poses

SETTINGS=('global','time_half','time_full','near2_half','near2_full','near4_half','near4_full','near8_half','near8_full')

def near(nominal,fit,train,query,k,strength):
    p=nominal[train,:3,3]
    R=nominal[train,:3,:3]
    center=np.linalg.norm(p-nominal[query,:3,3],axis=1)
    rot=Rotation.from_matrix(R.transpose(0,2,1)@nominal[query,:3,:3]).magnitude()
    normal=lambda x:max(1e-5,np.median(x))
    pscale=normal(np.linalg.norm(np.diff(p,axis=0),axis=1))
    ascale=normal(Rotation.from_matrix(R[:-1].transpose(0,2,1)@R[1:]).magnitude())
    d=(center/pscale)**2+(rot/ascale)**2
    i=np.argsort(d)[:k]
    w=1/np.maximum(0.1,d[i])
    w=w/w.sum()
    delta=fit[i,:3,3]-p[i]
    transformations=Rotation.from_matrix(fit[i,:3,:3]@R[i].transpose(0,2,1)).as_rotvec()
    C=nominal[query].copy()
    C[:3,:3]=Rotation.from_rotvec(strength*(w@transformations)).as_matrix()@C[:3,:3]
    C[:3,3]+=strength*(w@delta)
    return C

def cases(nominal,fit,train,query):
    full=interpolate_corrections(nominal,fit,train,1.0)
    half=interpolate_corrections(nominal,fit,train,.5)
    out={'global':nominal[query],'time_half':half[query],'time_full':full[query]}
    for n in (2,4,8):
        out[f'near{n}_half']=near(nominal,fit,train,query,n,.5)
        out[f'near{n}_full']=near(nominal,fit,train,query,n,1.0)
    return out

def center_score(candidate, reference, points, fx,fy):
    coordinates=(points-reference[:3,3])@reference[:3,:3]
    moved=(points-candidate[:3,3])@candidate[:3,:3]
    good=(coordinates[:,2]>0.12)&np.isfinite(coordinates).all(axis=1)&np.isfinite(moved).all(axis=1)
    original=coordinates[good,:2]/coordinates[good,2:]
    predicted=moved[good,:2]/moved[good,2:].clip(.03)
    error=np.linalg.norm((original-predicted)*np.array([fx,fy]),axis=1)
    return float(np.median(error)) if len(error) else None

@torch.inference_mode()
def audit(run,scene,metrics,nominal_data=None):
    cfg=json.loads((run/'config.json').read_text())
    source=Path(cfg['manifest'])
    doc=json.loads(source.read_text())
    if nominal_data is None:
        _,truth,K,_,_,test=official_split(Path('data/deblurnerf')/scene)
    else:
        truth,K,test=nominal_data
    saved=[json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
    train=np.array([f['dataset_index'] for f in saved])
    seen={f['dataset_index']:f for f in doc['frames'] if f['split']=='train'}
    assert not set(train)&test and set(train)<=set(seen)
    timestamps,raw=load_pose(run/'input.tum')
    tref,refined=load_pose(run/'refined.tum')
    assert np.allclose(timestamps,tref) and np.allclose(tref,[f['timestamp'] for f in saved])
    recording={name:[] for name in SETTINGS}
    for i,idx in enumerate(train):
        keep=np.arange(len(train))!=i
        scale,R,origin,_=estimate_similarity(raw[keep],truth[train[keep]],'robust_orientation')
        nominal=map_camera_poses(truth,scale,R,origin)
        pts=np.load(source.parent/seen[idx]['landmarks'])[:,:3]
        if len(pts)<12:
            continue
        for tag,c in cases(nominal,refined[keep],train[keep],idx).items():
            score=center_score(c,refined[i],pts,K[0],K[1])
            if score is not None:
                recording[tag].append(score)
    calibration={tag:float(np.mean(x)) for tag,x in recording.items()}
    chosen=min(calibration,key=calibration.get)
    scale,R,origin,_=estimate_similarity(raw,truth[train],'robust_orientation')
    nominal=map_camera_poses(truth,scale,R,origin)
    seq=Sequence.manifest(source)
    theta=torch.load(run/'map.pt',map_location='cuda',weights_only=True)['theta']
    scores={key:[] for key in ('global','time_full','chosen_on_training_poses')}
    for i,row in enumerate(seq.records):
        if row['split']!='test':
            continue
        idx=row['dataset_index']
        assert idx in test
        img=seq.load(i,cfg['width'],'cuda')
        estimates=cases(nominal,refined,train,idx)
        for tag,setting in [('global','global'),('time_full','time_full'),('chosen_on_training_poses',chosen)]:
            c=estimates[setting]
            camera=replace(img.camera,center=theta.new_tensor(c[:3,3]),rotation=theta.new_tensor(c[:3,:3]),
                           antialias=cfg['antialias'])
            rendered=render(theta,camera,'sharp',backend='cuda',color_transfer=cfg['color_transfer'],
                            native_sh0=cfg.get('native_sh0', False)).rgb
            scores[tag].append({'dataset_index':idx,**metrics.measure(rendered,img.reference)})
    summary={tag:average([{k:v for k,v in d.items() if k!='dataset_index'} for d in values])
             for tag,values in scores.items()}
    print(scene,chosen,calibration[chosen],calibration['global'],summary,flush=True)
    return {'chosen_using_training_poses':chosen,'leave_one_out_training_median_px':calibration,
            'held_out_mean':summary,'held_out_per_frame':scores}

if __name__=='__main__':
    torch.set_num_threads(4)
    root=Path('runs/validation')
    batch=json.loads((root/'deblurnerf-five-huber-ssim-lm.json').read_text())['per_scene']
    metrics=Metrics(True,'cuda')
    result={s:audit(Path(row['run']),s,metrics) for s,row in batch.items()}
    summary={tag:average([d['held_out_mean'][tag] for d in result.values()])
             for tag in ('global','time_full','chosen_on_training_poses')}
    print(json.dumps(summary,indent=2),flush=True)
    (root/'synthetic-leave-one-out-camera-calibration.json').write_text(
         json.dumps({'per_scene':result,'scene_mean':summary},indent=2,allow_nan=False)+'\n')
