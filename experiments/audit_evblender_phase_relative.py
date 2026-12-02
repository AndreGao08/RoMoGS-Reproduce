"""Test a common exposure phase against the relative motions of ORB training cameras."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from romo_gs.evblender import llff

D=Path('/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender')
R=Path('runs/validation')
B=R/'evblender-public-four'
CASES={'blurfactory':R/'evblender-factory-shutter-matched/adjacent-data','bluroutdoorpool':B/'bluroutdoorpool/equalized-8500/input','blurtanabata':B/'blurtanabata/single-map/input','blurwine':B/'blurwine/input'}
OUT=R/'evblender-orb-shutter-phase'


def raw_camera(path,times,at):
    left=np.clip(np.searchsorted(times,at,side='right')-1,0,len(times)-2)
    a,b=path[left],path[left+1]
    w=(at-times[left])/(times[left+1]-times[left])
    assert np.min(w)>=-1e-10 and np.max(w)<=1.+1e-10
    dR=a[:,:3,:3].transpose(0,2,1)@b[:,:3,:3]
    rot=a[:,:3,:3]@Rotation.from_rotvec(w[:,None]*Rotation.from_matrix(dR).as_rotvec()).as_matrix()
    result=np.tile(np.eye(4),(len(at),1,1))
    result[:,:3,:3]=rot;result[:,:3,3]=(1-w[:,None])*a[:,:3,3]+w[:,None]*b[:,:3,3]
    return result


def edge_motion(c,j,k):
    a,b=c[j],c[k];R=a[:,:3,:3].transpose(0,2,1)
    d=(R@(b[:,:3,3]-a[:,:3,3])[:,:,None])[:,:,0]
    norms=np.linalg.norm(d,axis=1)
    return R@b[:,:3,:3], d / np.maximum(norms[:,None],1e-12),norms


def errors(actual,obs):
    rot,d,n=actual; rot0,d0,n0=obs
    geodesic=Rotation.from_matrix(rot.transpose(0,2,1)@rot0).magnitude()*180/np.pi
    direction=np.rad2deg(np.arccos(np.clip(np.sum(d*d0,axis=1),-1,1)))
    return np.stack([geodesic,direction])


def check(scene):
    data=json.loads((CASES[scene]/'sequence.json').read_text())
    train=[r for r in data['frames'] if r['split']=='train'];ids=np.array([r['dataset_index'] for r in train])
    raw=np.array([r['c2w'] for r in train]); src=D/scene
    path=llff(src/'all_poses_bounds.npy')[0]; times=np.load(src/'all_timestamps.npy')
    meta=np.load(src/'images_1/timestamps.npz')
    a,b=(meta[k][ids] for k in ('timestamps_start','timestamps_end'))
    endpoints=[(j,k) for j in range(len(ids)) for k in range(j+1,len(ids)) if ids[k]-ids[j]<=3]
    j,k=np.array(endpoints).T
    orm=edge_motion(raw,j,k); assert np.min(orm[2])>1e-7
    phases=np.linspace(0,1,101)
    es=[]; mins=[]
    for phase in phases:
        exp=edge_motion(raw_camera(path,times,a+phase*(b-a)),j,k)
        mins.append(exp[2]);es.append(errors(exp,orm))
    keep=np.min(mins,axis=0)>1e-6
    es=np.asarray(es)[:,:,keep];j,k=j[keep],k[keep]
    cuts=[2.,15.]
    cv={}
    for dim,which in enumerate(['rotation_deg','translation_direction_deg']):
        v=es[:,dim,:];cap=cuts[dim]
        loss=np.where(v<=cap,0.5*v*v/cap,v-.5*cap)
        def best(mask):return np.argmin(np.mean(loss[:,mask],axis=1))
        folds=[]
        for block in np.array_split(np.arange(len(ids)),3):
            tr=(~np.isin(j,block))&(~np.isin(k,block));va=np.isin(j,block)&np.isin(k,block)
            assert tr.any() and va.any()
            phase=best(tr);row=dict(block_ids=ids[block].tolist(),n_train=int(tr.sum()),n_validation=int(va.sum()),phase=float(phases[phase]),
                validation_midpoint_huber=float(loss[50,va].mean()),validation_selected_huber=float(loss[phase,va].mean()),
                validation_midpoint_median=float(np.median(v[50,va])),validation_selected_median=float(np.median(v[phase,va])))
            folds.append(row)
        q=best(np.ones(len(j),dtype=bool));cv[which]=dict(phase=float(phases[q]),midpoint_median=float(np.median(v[50])),best_median=float(np.median(v[q])),folds=folds,curve=np.mean(loss,axis=1).tolist())
    return dict(tracked_ids=ids.tolist(),pair_ids=np.column_stack((ids[j],ids[k])).tolist(),phase_grid=phases.tolist(),diagnostics=cv)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True);d={s:check(s) for s in CASES}
    (OUT/'independent-relative-pose.json').write_text(json.dumps(d,indent=2)+'\n')
    for s,g in d.items():
        for name,r in g['diagnostics'].items():
            print(s,len(g['pair_ids']),name,r['phase'],round(r['midpoint_median'],3),[(f['phase'],round(f['validation_selected_huber']-f['validation_midpoint_huber'],2)) for f in r['folds']])
