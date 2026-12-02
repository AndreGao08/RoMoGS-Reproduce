"""Check if extra Adam steps moved the entire estimated scene relative to the frozen test cameras."""
from pathlib import Path
import argparse,json
from dataclasses import replace
import numpy as np,torch
from scipy.spatial.transform import Rotation
from review_modp_iteration_budget import ROOT,SCENES,model_path,CODES,read
from audit_sharp_frontend_geometry import nominal,relative,pose_errors
from audit_synthetic_rerender_input import set_camera_pose
from audit_synthetic_public_backend import load_model,render_model,config
from review_original_triplet_maps import Metrics,Sequence,to_map
from romo_gs.run import average
def similarity(before,after):
    A=before[:,:3,3];B=after[:,:3,3]
    rot=Rotation.from_matrix(after[:,:3,:3]@before[:,:3,:3].transpose(0,2,1)).mean().as_matrix()
    X=(A-A.mean(0))@rot.T;Y=B-B.mean(0);scale=(X*Y).sum()/(X*X).sum()
    assert scale>0
    t=B.mean(0)-scale*(A.mean(0)@rot.T)
    return float(scale),rot,t
def convert(poses,s):
    k,r,t=s;out=np.array(poses,copy=True)
    out[...,:3,:3]=r@poses[...,:3,:3];out[...,:3,3]=(poses[...,:3,3]@r.T)*k+t
    return out
def sanity():
    rng=np.random.default_rng(63);a=np.tile(np.eye(4),(15,1,1));a[:,:3,:3]=Rotation.random(15,random_state=rng).as_matrix();a[:,:3,3]=rng.normal(size=(15,3))
    g=(1.52,Rotation.from_rotvec([.1,.2,-.4]).as_matrix(),np.array([3,-2,.2]));b=convert(a,g)
    np.testing.assert_allclose(convert(a,similarity(a,b)),b,atol=1.e-12,rtol=0)
@torch.inference_mode()
def check(s,name,m,primary,run_override=None):
    base=model_path(s,'25-pose8');run=run_override or model_path(s,name);wanted=primary['held_out']['training_pixel_aligned']['rows']
    ctrl=read(run/'control.json');seq=Sequence.manifest(Path(ctrl['manifest']))
    spec=read(Path('runs/validation/synthetic-rgb-orb-triplets/maps')/s/'take-0/training-pixel-gauge.json')
    mats=np.stack([v for _,v in sorted(nominal(s).items())]);fixed=to_map(mats,spec['fitted'])
    tracks=[]
    for d in [base,run]:
        cr=read(d/'tracked_info.json')['cameras'];rows={seq.records[r['uid']]['dataset_index']:np.linalg.inv(np.asarray(r['pose'])) for r in cr}
        tracks.append(np.stack([rows[k] for k in sorted(rows)]))
    sim=similarity(*tracks);align=convert(fixed,sim);diam=np.linalg.norm(np.ptp(tracks[0][:,:3,3],axis=0))
    baseline=tracks[0][:,:3,3];after=tracks[1][:,:3,3];pred=convert(tracks[0],sim)[:,:3,3]
    model=load_model(run,'cuda');aa=config(run)['Model']['use_anti_aliasing']
    results=[]
    for idx,row in enumerate(seq.records):
        if row['split']!='test':continue
        frame=row['dataset_index'];sample=seq.load(idx,0,'cuda');pose=align[frame]
        cam=replace(sample.camera,antialias=aa,rotation=sample.rgb.new_tensor(pose[:3,:3]),center=sample.rgb.new_tensor(pose[:3,3]))
        output=render_model(model,cam,ctrl['color_transfer'])
        results.append(dict(index=frame,**m.measure(output,sample.reference)))
    return dict(fit_source='25-step versus longer optimized training cameras only',scale=sim[0],drift_deg=float(np.rad2deg(Rotation.from_matrix(sim[1]).magnitude())),
                relative_center_change=float(np.linalg.norm(baseline-after,axis=1).mean()/diam),relative_center_residual=float(np.linalg.norm(pred-after,axis=1).mean()/diam),
                fixed_psnr=float(np.mean([v['psnr'] for v in wanted])),corrected=average([{k:v for k,v in r.items() if k!='index'} for r in results]),views=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();sanity()
    torch.set_num_threads(3);m=Metrics(True,'cuda');out={}
    for s in SCENES:
        out[s]={}
        for name in CODES:
            folder=ROOT/'independent'/s/name;f=folder/'results.json';dest=folder/'training-camera-drift.json'
            if not f.exists():
                if a.final:raise FileNotFoundError(f)
                continue
            if dest.exists():d=read(dest)
            else:
                d=check(s,name,m,read(f));dest.write_text(json.dumps(d,indent=2)+'\n')
            if name=='25-pose8':assert abs(d['fixed_psnr']-d['corrected']['psnr'])<2.e-4
            out[s][name]=d
            print(s,name,d['drift_deg'],d['fixed_psnr'],d['corrected']['psnr'],flush=True)
    if a.final:(ROOT/'training-camera-drift.json').write_text(json.dumps(out,indent=2)+'\n')
