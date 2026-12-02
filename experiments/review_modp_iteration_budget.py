"""Validate real optimization budgets and score frozen maps on original blurred and clear views."""
from dataclasses import replace
from pathlib import Path
from statistics import mean
import json,argparse
import torch
import numpy as np
import yaml
from review_original_triplet_maps import review,digest,Metrics,Sequence
from audit_synthetic_rerender_input import set_camera_pose
from audit_synthetic_public_backend import render_model,load_model
from audit_synthetic_active_shutter import assigned_camera_states
from audit_sharp_frontend_geometry import R,A,SCENES
from romo_gs.losses import ssim_map
from romo_gs.run import average
read=lambda f:json.loads(Path(f).read_text())
ROOT=R/'synthetic-modp-iteration-budget'
ORIG=R/'synthetic-orb-measured-sparse-depth'
TEMPLATE=R/'synthetic-rgb-orb-triplets/maps'
CODES={'25-pose8':(25,8),'50-pose8':(50,8),'100-pose8':(100,8),'100-pose32':(100,32)}
def model_path(scene,name):return ORIG/scene/'projected-correct' if name=='25-pose8' else ROOT/scene/name/'map'
def same_inputs(scene,name,run,steps_override=None):
    archive=model_path(scene,'25-pose8')
    c=dict(read(run/'control.json'));original=dict(read(archive/'control.json'))
    assert c.pop('log_densification_weight','dssim')==original.pop('log_densification_weight','dssim')=='dssim'
    assert c==original and c['skip_held_out_evaluation'] and c['depthcov_coordinates']=='pixel-index'
    aa,ab=[yaml.safe_load((p/'config.yaml').read_text()) for p in (archive,run)]
    for opts,steps in [(aa,(25,8)), (ab,steps_override or CODES[name])]:
        opts['Results'].pop('save_dir');m=opts['Mapper']
        assert m['optimization_iters']==steps[0] and m['CameraOptimizer']['pose_opt_steps']==steps[1]
        m['optimization_iters']=0;m['CameraOptimizer']['pose_opt_steps']=0
        assert m['initialization_iters']==20 and m['initialization_frames']==8 and m['post_refinement']['max_steps']==0
    assert aa==ab
    return c,aa['Model']['use_anti_aliasing']

@torch.inference_mode()
def check(scene,name,metrics,*,run_override=None,out_override=None,steps_override=None):
    directory=TEMPLATE/scene/'take-0'; run=run_override or model_path(scene,name); c,aa=same_inputs(scene,name,run,steps_override)
    manifest=Path(c['manifest']);doc=read(manifest);seq=Sequence.manifest(manifest)
    ids=[r['dataset_index'] for r in doc['frames'] if r['split']=='train']
    dst=(out_override or ROOT)/'independent'/scene/name;dst.mkdir(parents=True,exist_ok=True)
    scores=review(scene,0,dst,metrics,{scene:dict(folders=[A/scene/'after-fix/raw/take-0'],common_ids=ids)},gauge_dir=directory,run_path=run,write_path=dst/'holdout.json',expected_steps=steps_override or CODES[name])
    if name=='25-pose8':
        comparison=read(R/'synthetic-observed-sparse-depth-audit'/f'{scene}-projected-correct.json')
        assert scores['held_out']==comparison['held_out'] and scores['ply_sha256']==comparison['ply_sha256']
    states=assigned_camera_states(run,seq);native=read(run/'tracked_info.json')['cameras']
    assert [cam['uid'] for cam in native]==[i for i,r in enumerate(doc['frames']) if r['split']=='train']
    model=load_model(run,'cuda');rows=[];fixed=[]
    baseline_states=assigned_camera_states(model_path(scene,'25-pose8'),seq)
    for uid,r in enumerate(seq.records):
        if r['split']!='train':continue
        idx=r['dataset_index'];o=seq.load(uid,0,'cuda');mat,shutter=states[idx];cam=set_camera_pose(o.camera,mat)
        cam=replace(cam,velocity=o.rgb.new_tensor(shutter['velocity']),angular=o.rgb.new_tensor(shutter['angular']),
                    exposure=shutter['exposure_seconds'],antialias=aa)
        assert abs(cam.exposure-.02)<1e-10
        rendered=render_model(model,cam,c['color_transfer']).clamp(0,1)
        rows.append(dict(dataset_index=idx,**metrics.measure(rendered,o.rgb),l1=float((rendered-o.rgb).abs().mean())))
        if name=='25-pose8':fixed.append(rows[-1])
        else:
            base_pose,base_shutter=baseline_states[idx]
            common=set_camera_pose(o.camera,base_pose)
            common=replace(common,velocity=o.rgb.new_tensor(base_shutter['velocity']),angular=o.rgb.new_tensor(base_shutter['angular']),
                exposure=base_shutter['exposure_seconds'],antialias=aa)
            common_render=render_model(model,common,c['color_transfer']).clamp(0,1)
            fixed.append(dict(dataset_index=idx,psnr=float(-10*torch.log10((common_render-o.rgb).square().mean())),
                l1=float((common_render-o.rgb).abs().mean())))
    summary=read(run/'summary.json');gaussian_exposures=[x['gaussian_opt_iterations'] for x in native];pose_exposures=[x['cam_opt_iterations'] for x in native]
    assert min(gaussian_exposures)>0 and min(pose_exposures)>0
    result=dict(held_out=scores['held_out'],ply_sha256=scores['ply_sha256'],manifest_sha256=digest(manifest),
        native_capture_sha256=scores['capture_sha256'],camera_gauge_sha256=scores['gauge_sha256'],
        blurred_training=dict(per_view=rows,mean=average([{k:v for k,v in r.items() if k!='dataset_index'} for r in rows])),
        gaussian_count=summary['gaussians'],training_frames=len(rows),mapping_seconds=summary['mapping_seconds'],accepted_lm=summary['lm_accepted'],
        fixed_25step_training_cameras=dict(per_view=fixed,mean_psnr=mean(x['psnr'] for x in fixed),mean_l1=mean(x['l1'] for x in fixed)),
        training_view_participation=dict(map=sum(gaussian_exposures),camera=sum(pose_exposures)))
    (dst/'results.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--final',action='store_true');cli.add_argument('--scene',action='append');a=cli.parse_args();ROOT.mkdir(exist_ok=True)
    torch.set_num_threads(3);metrics=Metrics(True,'cuda');out={}
    for s in a.scene or SCENES:
        out[s]={}
        for name in CODES:
            run=model_path(s,name);dest=ROOT/'independent'/s/name/'results.json'
            if not (run/'point_cloud.ply').exists() or not (run/'summary.json').exists():
                if a.final:raise FileNotFoundError(run)
                continue
            if dest.exists() and 'fixed_25step_training_cameras' in read(dest):
                v=read(dest);assert v['ply_sha256']==digest(run/'point_cloud.ply')
            else:v=check(s,name,metrics)
            out[s][name]=v;print(s,name,v['blurred_training']['mean']['psnr'],v['held_out']['training_pixel_aligned']['mean']['psnr'],flush=True)
    if a.final:(ROOT/'independent-20-maps.json').write_text(json.dumps(out,indent=2)+'\n')
