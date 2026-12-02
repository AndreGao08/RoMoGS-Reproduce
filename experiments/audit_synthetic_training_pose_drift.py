"""Measure ORB and map-refined poses against the same training cameras and gauge."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation
from romo_gs.deblurnerf import official_split, estimate_similarity
from scripts.audit_pose_alignment import map_camera_poses

def load_pose(path):
    rows=np.loadtxt(path)
    poses=np.tile(np.eye(4),(len(rows),1,1))
    poses[:,:3,:3]=Rotation.from_quat(rows[:,4:]).as_matrix()
    poses[:,:3,3]=rows[:,1:4]
    return rows[:,0],poses

def measure(estimate, reference):
    err=estimate[:,:3,3]-reference[:,:3,3]
    rotation=Rotation.from_matrix(estimate[:,:3,:3].transpose(0,2,1)@reference[:,:3,:3]).magnitude()
    estimate_relative=estimate[:-1,:3,:3].transpose(0,2,1)@estimate[1:,:3,:3]
    reference_relative=reference[:-1,:3,:3].transpose(0,2,1)@reference[1:,:3,:3]
    rpe=Rotation.from_matrix(estimate_relative.transpose(0,2,1)@reference_relative).magnitude()
    norm=np.linalg.norm(err,axis=1)
    dimensionless=np.linalg.norm(np.diff(err,axis=0),axis=1)/np.linalg.norm(np.diff(reference[:,:3,3],axis=0),axis=1).clip(1e-7)
    rms=lambda x:float(np.sqrt(np.mean(x**2)))
    result={'translation_rmse':rms(norm),'rotation_rmse_deg':rms(np.rad2deg(rotation)),
            'relative_rotation_rmse_deg':rms(np.rad2deg(rpe)),'median_relative_step_error':float(np.median(dimensionless)),
            'position_error':norm.tolist(),'rotation_error_deg':np.rad2deg(rotation).tolist()}
    return result

def audit(path,scene):
    _,gt,_,_,_,test=official_split(Path('data/deblurnerf')/scene)
    history=[json.loads(line) for line in (path/'history.jsonl').read_text().splitlines()]
    ids=[r['dataset_index'] for r in history]
    assert not set(ids)&test
    ts,x=load_pose(path/'input.tum')
    ts2,y=load_pose(path/'refined.tum')
    assert np.allclose(ts,[r['timestamp'] for r in history]) and np.allclose(ts,ts2)
    scale,rotation,origin,gauge=estimate_similarity(x,gt[ids],'robust_orientation')
    # Use the fixed input gauge for both trajectories to preserve systematic drift.
    nominal=map_camera_poses(gt[ids],scale,rotation,origin)
    nominal[:,:3,3]*=scale
    x[:,:3,3]*=scale
    y[:,:3,3]*=scale
    result={'training_indices':ids,'reference_span':gauge['reference_trajectory_span'],
            'raw':measure(x,nominal),'refined':measure(y,nominal),
            'translation_update_rmse':float(np.sqrt(np.mean(np.sum((x[:,:3,3]-y[:,:3,3])**2,axis=1)))),
            'rotation_update_rmse_deg':float(np.rad2deg(np.sqrt(np.mean(Rotation.from_matrix(x[:,:3,:3].transpose(0,2,1)@y[:,:3,:3]).magnitude()**2))))}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    names=('blurpool','blurwine','blurcozy2room','blurtanabata','blurfactory')
    evidence={name:audit(args.root/name,name) for name in names}
    stats=('rotation_rmse_deg','translation_rmse','relative_rotation_rmse_deg','median_relative_step_error')
    for name,t in evidence.items():
        print(name,{key:[round(t[m][key],4) for m in ('raw','refined')] for key in stats})
    args.output.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
