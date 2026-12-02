"""Independently check the user's recorded exposures, source frames and paired 25/100-step renders."""
from pathlib import Path
from dataclasses import replace
import json
import numpy as np,torch,yaml
from review_evblender_causal_phase_results import GAUGES
from review_evblender_public_metadata import score,ROOT,Metrics,SCENES
from audit_synthetic_public_backend import render_model,load_model
from audit_synthetic_rerender_input import set_camera_pose
from review_original_triplet_maps import digest,Sequence
from romo_gs.run import average
read=lambda p:json.loads(Path(p).read_text())
E=ROOT/'evblender-modp-iteration-budget'
B=ROOT/'evblender-depthcov-pixel-index'
@torch.inference_mode()
def run(s,kind,m,*,output=None):
    root=output or E
    run_dir=B/s/'map' if kind=='25-pose8' else root/s/kind/'map'
    archived=read(B/s/'paired-scores.json')['pixel_index'] if kind=='25-pose8' else read(root/s/kind/'scores.json')['score']
    cfg=read(run_dir/'control.json');seq=Sequence.manifest(Path(cfg['manifest']))
    original=read(B/s/'map/control.json')
    for d in (cfg,original):assert d.pop('log_densification_weight','dssim')=='dssim'
    assert original==cfg and cfg['exposure_ms'] is None and cfg['exposure_source']=='evblender_metadata'
    configs=[yaml.safe_load((p/'config.yaml').read_text()) for p in (B/s/'map',run_dir)]
    for config,n in zip(configs,(25,int(kind.split('-')[0]))):
        assert config['Mapper']['optimization_iters']==n and config['Mapper']['CameraOptimizer']['pose_opt_steps']==8
        config['Mapper']['optimization_iters']=0;config['Results'].pop('save_dir')
    assert configs[0]==configs[1];opts=configs[1]
    folder=root/'independent'/s/kind;folder.mkdir(parents=True,exist_ok=True);report=folder/'heldout.json'
    expected=archived['held_out']
    score(s,'map',m,run_path=run_dir,gauge_path=GAUGES[s],archived_rows=expected['nominal_pose_aligned']['per_view'],write_path=report)
    v=read(report);diff=[]
    for left,right in [('nominal','nominal_pose_aligned'),('training_reprojection','training_pixel_aligned')]:
        for a,b in zip(v['scores'][left]['views'],expected[right]['per_view'],strict=True):
            assert a['frame']==b['dataset_index'];diff.extend(abs(a[k]-b[k]) for k in ('psnr','ssim','lpips'))
    assert max(diff)<.002
    cams=read(run_dir/'tracked_info.json')['cameras'];motion={i['dataset_index']:i for i in read(run_dir/'camera_motion.json')}
    summary=read(run_dir/'summary.json');model=load_model(run_dir,'cuda');rows=[]
    for c in cams:
        uid=c['uid'];r=seq.records[uid];idx=r['dataset_index'];assert r['split']=='train'
        img=seq.load(uid,0,'cuda');mtn=motion[idx];assert abs(mtn['exposure_seconds']-.0397727272727)<1.e-10
        cam=set_camera_pose(img.camera,np.asarray(c['pose']))
        cam=replace(cam,velocity=img.rgb.new_tensor(mtn['velocity']),angular=img.rgb.new_tensor(mtn['angular']),
                    exposure=mtn['exposure_seconds'],antialias=opts['Model']['use_anti_aliasing'])
        pred=render_model(model,cam,cfg['color_transfer']).clamp(0,1)
        rows.append(dict(idx=idx,**m.measure(pred,img.rgb)))
    return dict(held_out=v['scores'],blurred_training=dict(mean=average([{k:x[k] for k in ('psnr','ssim','lpips')} for x in rows]),rows=rows),
            frames=v['tracked'],score_difference=max(diff),gaussians=summary['gaussians'],mapping_seconds=summary['mapping_seconds'],
            ply_sha256=digest(run_dir/'point_cloud.ply'))
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');a=ap.parse_args()
    torch.set_num_threads(3);m=Metrics(True,'cuda');out={}
    for s in SCENES:
        out[s]={}
        for kind in ('25-pose8','100-pose8'):
            if kind!='25-pose8' and not (E/s/kind/'scores.json').exists():
                if a.final:raise FileNotFoundError(s)
                continue
            dest=E/'independent'/s/kind/'results.json'
            if dest.exists():x=read(dest)
            else:x=run(s,kind,m);dest.write_text(json.dumps(x,indent=2)+'\n')
            out[s][kind]=x;print(s,kind,x['blurred_training']['mean']['psnr'],x['held_out']['training_reprojection']['mean']['psnr'],flush=True)
    if a.final:(E/'independent-8-maps.json').write_text(json.dumps(out,indent=2)+'\n')
