"""Independently decode LLFF, first-seen ORB cameras and exported PLYs before comparing both gauges."""
import argparse,json,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.linalg import polar
from scipy.spatial.transform import Rotation
import torch,yaml
from audit_synthetic_public_backend import load,load_model
from audit_public_coverage_bound import linear_model,sharp_linear
from check_factory_pose_transport_ceiling import to_map
from romo_gs.color import encode_display
from romo_gs.run import Metrics,average
from romo_gs.sequence import Sequence
from validate_orb_takes_by_triplets import OUT
HOLD=[0,8,16,24,32]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def independent_poses(track,ids,manifest):
    # Native track stores camera center and camera-to-world quaternion.
    rows=[r.split() for r in (track/'orb_poses.tsv').read_text().splitlines()]
    selected={int(r[0]):r for r in rows if len(r)==11 and int(r[0]) in ids}
    assert set(ids)==set(selected)
    pivot=np.array(selected[ids[0]][4:7],float)
    point=np.loadtxt(track/'orb_landmarks.tsv');xyz=point[(point[:,0]==ids[0])&(point[:,1]==int(selected[ids[0]][3])),2:5]
    r0=Rotation.from_quat(selected[ids[0]][7:11]).as_matrix();z=((xyz-pivot)@r0)[:,2];scale=np.median(z[z>0])/2
    train={r['dataset_index']:r for r in manifest['frames'] if r['split']=='train'}
    for idx in ids:
        line=selected[idx]; pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(line[7:11]).as_matrix();pose[:3,3]=(np.array(line[4:7],float)-pivot)/scale
        np.testing.assert_allclose(pose,train[idx]['c2w'],rtol=0,atol=3.e-7)
    return float(scale)

@torch.inference_mode()
def review(s,index,d,metrics,rank,*,gauge_dir=None,run_path=None,write_path=None,gauge_manifest=None,expected_steps=(25,8),expected_extra=2600):
    track=Path(rank[s]['folders'][index]);ids=rank[s]['common_ids'];src=Path('data/deblurnerf')/s
    run=run_path or d/'map';cfg=load(run/'control.json');manifest=Path(cfg['manifest']);doc=load(manifest);seq=Sequence.manifest(manifest)
    assert [r['dataset_index'] for r in doc['frames'] if r['split']=='train']==ids
    assert [r['dataset_index'] for r in doc['frames'] if r['split']=='test']==HOLD
    budget=yaml.safe_load((run/'config.yaml').read_text());mp=budget['Mapper']
    assert (mp['optimization_iters'],mp['CameraOptimizer']['pose_opt_steps'])==expected_steps and mp['post_refinement']['max_steps']==0
    assert mp['KFGraph']['kf_interval']==0 and budget['Model']['extra_pts_num']==expected_extra and not mp['use_multi_reso']
    assert cfg['exposure_ms']==20 and cfg['color_transfer']=='gamma22' and cfg['analytic'] and cfg['refine_motion'] and cfg['motion_adam']=='per-camera' and cfg['full_lm'] and cfg['pose_update']=='paper' and cfg['hessian_prune_ratio']==0
    for r in doc['frames']:
        assert (manifest.parent/r['rgb']).resolve()==(src/'images_1'/f"{r['dataset_index']:03d}.png").resolve()
    norm=independent_poses(track,ids,doc)
    mats=np.load(src/'poses_bounds.npy')[:,:15].reshape(-1,3,5)
    poses=np.tile(np.eye(4),(len(mats),1,1))
    for i,row in enumerate(mats):
        tr,stretch=polar(np.c_[row[:,1],row[:,0],-row[:,2]]);assert np.linalg.det(tr)>.999
        poses[i,:3,:3]=tr;poses[i,:3,3]=row[:,3]
    gauge_path=(gauge_dir or d)/'training-pixel-gauge.json'
    gauge=load(gauge_path)
    assert gauge['recovery']['manifest_sha256']==digest(gauge_manifest or manifest)
    assert {v['dataset_index'] for v in gauge['all_fitted']['per_frame']}==set(ids)
    for fold in gauge['folds']:
        train,val=set(fold['training_ids']),set(fold['validation_ids'])
        assert train|val==set(ids) and not train&val
    allcams={k:to_map(poses,gauge[v]) for k,v in [('nominal_pose_aligned','initial'),('training_pixel_aligned','fitted')]}
    scores={k:[] for k in allcams};state=load(run/'summary.json');model=linear_model(load_model(run,'cuda'),'gamma22')
    assert len(model[0])==state['gaussians'] and state['train_frames']==state['keyframes']==len(ids)
    for i,row in enumerate(seq.records):
        if row['split']!='test':continue
        j=row['dataset_index'];obs=seq.load(i,0,'cuda')
        assert tuple(obs.rgb.shape)==(400,600,3) and obs.camera.exposure==0 and torch.equal(obs.rgb,obs.reference)
        np.testing.assert_allclose(allcams['nominal_pose_aligned'][j],row['c2w'],atol=2.e-8,rtol=0)
        for mode,cams in allcams.items():
            pose=cams[j];c=replace(obs.camera,center=obs.rgb.new_tensor(pose[:3,3]),rotation=obs.rgb.new_tensor(pose[:3,:3]),antialias=budget['Model']['use_anti_aliasing'])
            prediction=encode_display(sharp_linear(model,c).rgb,'gamma22').clamp(0,1)
            scores[mode].append(dict(dataset_index=j,**metrics.measure(prediction,obs.reference)))
    result=dict(camera_unit=norm,capture_sha256=digest(track/'orb_poses.tsv'),manifest_sha256=digest(manifest),gauge_sha256=digest(gauge_path),ply_sha256=digest(run/'point_cloud.ply'),accepted=len(ids),gaussians=len(model[0]),held_out={k:dict(rows=arr,mean=average([{m:v for m,v in r.items() if m!='dataset_index'} for r in arr])) for k,arr in scores.items()})
    path=write_path or d/'astra-independent-map-scores.json';path.write_text(json.dumps(result,indent=2)+'\n')
    return result
def compare(d,our):
    sol=load(d/'scores.json');assert sol['point_cloud_sha256']==our['ply_sha256']
    delta=0
    for mode,v in our['held_out'].items():
        for a,b in zip(v['rows'],sol['held_out'][mode]['per_view'],strict=True):
            assert a['dataset_index']==b['dataset_index']
            delta=max(delta,*[abs(a[k]-b[k]) for k in ['psnr','ssim','lpips']])
    assert delta<.002
    return delta
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');ap.add_argument('--repeats',action='store_true');args=ap.parse_args()
    rank=load(OUT/'training-rgb-only-rank.json')['scenes'];torch.set_num_threads(3);m=Metrics(True,'cuda');audit={}
    for s in (['blurfactory','blurtanabata'] if args.repeats else rank):
        for index in ([0] if args.repeats else range(3)):
            source=OUT/'maps'/s/f'take-{index}'
            d=OUT/'repeats'/s/f'take-{index}' if args.repeats else source
            dest=d/'astra-independent-map-scores.json'
            if not (d/'map/summary.json').exists() and not args.final:continue
            if dest.exists():data=load(dest);assert data['ply_sha256']==digest(d/'map/point_cloud.ply')
            else:data=review(s,index,d,m,rank,gauge_dir=source)
            if args.final:data['max_metric_difference']=compare(d,data)
            audit.setdefault(s,[]).append(data)
            print(s,index,data['held_out']['training_pixel_aligned']['mean'],flush=True)
    if args.final:
        assert sum(map(len,audit.values()))==(2 if args.repeats else 15)
        file='independent-repeat-scores.json' if args.repeats else 'independent-15-map-scores.json'
        (OUT/file).write_text(json.dumps(audit,indent=2)+'\n')
