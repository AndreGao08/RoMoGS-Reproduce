"""Track geometry as training budgets change, using references only after training."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

from audit_evblender_phase_relative import raw_camera
from audit_sharp_frontend_geometry import nominal, transform, relative, pose_errors, A
from review_evblender_public_metadata import DATA, independent_reference, llff, ev_capture
from review_modp_iteration_budget import ROOT, R, SCENES, model_path, read, CODES
from review_ev_iteration_budget import E, B

def midpoint_original(scene):
    d=read(R/'synthetic-five-paired-exposure'/scene/'sweep_midpoint.json')
    a=d['held_out_pose_alignment']
    return {r['dataset_index']:transform(np.array(r['c2w']),(a['scale'],np.asarray(a['rotation']),np.asarray(a['translation'])))
            for r in d['frames'] if r['split']=='train'}

def compare(poses,ref,ids):
    rows=[]
    for a,b in combinations(ids,2):
        if b-a > 3 or a not in ref or b not in ref:continue
        angle,direction=pose_errors(relative(poses[a],poses[b]),relative(ref[a],ref[b]))
        rows.append(dict(pair=[a,b],rotation_deg=angle,translation_direction_deg=direction))
    assert rows
    return dict(rows=rows, median_rotation_deg=float(np.median([r['rotation_deg'] for r in rows])),
                median_translation_direction_deg=float(np.median([r['translation_direction_deg'] for r in rows if r['translation_direction_deg'] is not None])))

def ev_references(scene,ids):
    path=DATA/scene
    byid=dict(enumerate(independent_reference(path)))
    allcam,_,_=llff(path/'all_poses_bounds.npy')
    t=np.load(path/'all_timestamps.npy')*1e-6
    _,lo,hi,mid=ev_capture(path)
    start,end,center=[raw_camera(allcam,t,x[ids]) for x in (lo,hi,mid)]
    for k,i in enumerate(ids):np.testing.assert_allclose(center[k,:3,:3],byid[i][:3,:3],atol=1e-7)
    # The endpoint chord as rotation vector in midpoint-camera axes.
    world=Rotation.from_matrix(end[:,:3,:3]@start[:,:3,:3].transpose(0,2,1)).as_rotvec()
    rv=np.einsum('nij,nj->ni',center[:,:3,:3].transpose(0,2,1),world)
    return {'mid':byid},rv, (hi-lo)[ids]

def check(scene,models,ev):
    rows={}
    for arm,path in models.items():
        cameras=read(path/'tracked_info.json')['cameras']
        manifest=read(Path(read(path/'control.json')['manifest']))['frames']
        ids=[manifest[c['uid']]['dataset_index'] for c in cameras]
        raw={i:np.linalg.inv(c['raw_pose']) for i,c in zip(ids,cameras,strict=True)}
        opt={i:np.linalg.inv(c['pose']) for i,c in zip(ids,cameras,strict=True)}
        for i,c in zip(ids,cameras,strict=True):np.testing.assert_allclose(raw[i],manifest[c['uid']]['c2w'],rtol=0,atol=1e-5)
        if ev:refs,rv,duration=ev_references(scene,ids)
        else:refs={'nominal':nominal(scene),'fitted_mid':midpoint_original(scene)}
        if not rows:
            rows['input']={name:compare(raw,ref,ids) for name,ref in refs.items()}
        else:
            assert rows['input']=={name:compare(raw,ref,ids) for name,ref in refs.items()}
        result={name:compare(opt,ref,ids) for name,ref in refs.items()}
        changes=np.rad2deg(Rotation.from_matrix(np.stack([opt[i][:3,:3]@raw[i][:3,:3].T for i in ids])).magnitude())
        result['median_rotation_update_deg']=float(np.median(changes))
        if ev:
            shutter=read(path/'camera_motion.json');by={v['dataset_index']:v for v in shutter}
            assert set(by)==set(ids)
            np.testing.assert_allclose([by[i]['exposure_seconds'] for i in ids],duration,rtol=0,atol=1e-10)
            vectors=np.stack([by[i]['angular'] for i in ids])*duration[:,None]
            err=np.rad2deg(np.minimum(np.linalg.norm(vectors-rv,axis=1),np.linalg.norm(vectors+rv,axis=1)))
            result['angular_sweep']=dict(source='endpoint angular displacement in physical midpoint camera axes, sign invariant',
                 reference_median_deg=float(np.median(np.rad2deg(np.linalg.norm(rv,axis=1)))),
                 predicted_median_deg=float(np.median(np.rad2deg(np.linalg.norm(vectors,axis=1)))),
                 error_median_deg=float(np.median(err)),rows=[dict(frame=i,error_deg=e,physical_vector=ref.tolist(),predicted_vector=v.tolist())
                     for i,e,ref,v in zip(ids,err,rv,vectors,strict=True)])
        rows[arm]=result
    return rows

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--final',action='store_true');args=p.parse_args()
    for ev,base in [(False,ROOT),(True,E)]:
        report={}
        for scene in (('blurfactory','bluroutdoorpool','blurtanabata','blurwine') if ev else SCENES):
            models=({arm:(B/scene/'map' if arm=='25-pose8' else E/scene/arm/'map') for arm in ('25-pose8','100-pose8')}
                    if ev else {arm:model_path(scene,arm) for arm in CODES})
            if not args.final:models={k:p for k,p in models.items() if (p/'summary.json').is_file()}
            report[scene]=check(scene,models,ev)
            print(scene,[(k,round(v['mid' if ev else 'nominal']['median_rotation_deg'],4)) for k,v in report[scene].items()],flush=True)
        if args.final:(base/'independent-training-pose-geometry.json').write_text(json.dumps(report,indent=2)+'\n')
