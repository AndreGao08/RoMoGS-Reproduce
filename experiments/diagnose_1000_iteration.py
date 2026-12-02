"""Inspect sharp references, camera motion, physical depths and Gaussian distributions by fixed budget."""
from pathlib import Path
from argparse import ArgumentParser
from statistics import mean
from zipfile import ZipFile
import json
import numpy as np,torch
from scipy.special import expit
from plyfile import PlyData
from review_iteration_sharp_training import score as same_view,ALIGNED,ARCHIVE
from review_iteration_pose_geometry import check as score_cameras
from review_iteration_rigid_drift import check as compensated
from review_iteration_perceptual import img
from report_1000_iteration import rgb_path
import lpips
from review_budget_reference_depth import measure as score_depth,check as depth_sanity
from review_modp_iteration_budget import R,model_path,read,digest,Metrics
from review_ev_iteration_budget import B as EV25,E as EV100
from check_1000_iteration import orig,evroot,SCENES,EV,arm

def geometry(path):
    points=PlyData.read(path/'point_cloud.ply')['vertex'].data
    # Four origin placeholders are kept by the archived single-resolution MODP model.
    old=np.stack([points[k] for k in ('x','y','z')],axis=1)
    take=np.ones(len(points),dtype=bool);take[[0,-3,-2,-1]]=False
    at_origin=int(np.all(old[~take]==0,axis=1).sum())
    log_scale=np.stack([points['scale_'+str(i)] for i in range(3)],axis=1)[take].astype(float)
    opacity=expit(points['opacity'][take].astype(float))
    log_ratio=log_scale.max(1)-log_scale.min(1)
    return dict(gaussians=int(len(points)),placeholders=4,placeholders_at_origin=at_origin,opacity_median=float(np.median(opacity)),
        opacity_at_least_99=float(np.mean(opacity>=.99)),opacity_below_01=float(np.mean(opacity<=.01)),
        axis_ratio_median=float(np.exp(np.median(log_ratio))),axis_ratio_p99=float(np.exp(np.quantile(log_ratio,.99))),
        axis_ratio_over_100=int(np.sum(log_ratio>np.log(100))),max_log_axis_ratio=float(np.max(log_ratio)))
def inspect(scene,ev):
    root=evroot if ev else orig
    arms=['25-pose8','100-pose8',arm]
    maps=({arms[0]:EV25/scene/'map',arms[1]:EV100/scene/arms[1]/'map',arms[2]:root/scene/arm/'map'} if ev else
          {a:(root/scene/arm/'map' if a==arm else model_path(scene,a)) for a in arms})
    assert all((p/'summary.json').exists() for p in maps.values())
    stats={a:geometry(p) for a,p in maps.items()}
    cams=score_cameras(scene,maps,ev)
    d=dict(geometry=stats,cameras=cams,map_sha256={a:digest(p/'point_cloud.ply') for a,p in maps.items()})
    reference=read(root/scene/arm/'scores.json')['score']['physical_reference_paths']
    tag='evblender' if ev else 'synthetic';d['lpips_vgg']={}
    assert (Path(torch.hub.get_dir())/'checkpoints/vgg16-397923af.pth').exists()
    vgg=lpips.LPIPS(net='vgg',verbose=False).eval().to('cuda')
    with torch.inference_mode():
        for a in arms:
            per={k:float(vgg(img(rgb_path(tag,scene,a,int(k))),img(ref))) for k,ref in reference.items()}
            d['lpips_vgg'][a]=dict(views=per,mean=mean(per.values()))
    del vgg
    if not ev:
        primary=read(root/'independent'/scene/arm/'results.json')
        d['training_camera_drift']=compensated(scene,arm,Metrics(True,'cuda'),primary,run_override=maps[arm])
    if not ev and scene in SCENES[:2]:
        assert depth_sanity('cuda')<1e-5
        d['reference_depth']=score_depth(scene,False,model_paths=maps)
    if not ev and scene in ALIGNED:
        d['sharp_training']={}
        for a in arms[:2]:
            f=R/'synthetic-modp-iteration-budget'/'independent'/scene/a/'same-view-sharp.json'
            v=read(f);assert v['ply_sha256']==d['map_sha256'][a];d['sharp_training'][a]=v
        with ZipFile(ARCHIVE) as src:
            d['sharp_training'][arm]=same_view(scene,arm,src,Metrics(True,'cuda'),run_override=maps[arm])
    return d
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--dataset',choices=['original','ev']);p.add_argument('--scene');p.add_argument('--final',action='store_true');a=p.parse_args()
    torch.set_num_threads(2)
    for ev,root,scenes in [(False,orig,SCENES),(True,evroot,EV)]:
        if a.dataset and ev!=(a.dataset=='ev'):continue
        out={}
        for s in scenes:
            if a.scene and a.scene!=s:continue
            f=root/'independent'/s/arm/'verified.json'
            if not f.exists():
                if a.final:raise FileNotFoundError(f)
                continue
            dest=f.parent/'geometry-and-appearance.json'
            if dest.exists():v=read(dest);assert v['map_sha256'][arm]==read(f)['evaluation']['ply_sha256']
            else:v=inspect(s,ev);dest.write_text(json.dumps(v,indent=2)+'\n')
            out[s]=v
            print(s,v['geometry'][arm],flush=True)
        if a.final and not a.scene:(root/'independent-geometry-and-appearance.json').write_text(json.dumps(out,indent=2)+'\n')
