"""Verify the normal public mapper's measured exposures and rerender the user's EvBlender maps."""
from dataclasses import replace
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from audit_synthetic_public_backend import load,load_model,config
from audit_public_coverage_bound import linear_model,sharp_linear
from check_factory_pose_transport_ceiling import to_map
from scripts.fit_modp_reprojection_gauge import fit_scene
from romo_gs.evblender import ev_capture, llff
from scipy.spatial.transform import Rotation, Slerp
from romo_gs.color import encode_display
from romo_gs.run import average,Metrics
from romo_gs.sequence import Sequence

ROOT=Path('runs/validation')
F=ROOT/'evblender-factory-public-shutter'
B=ROOT/'evblender-public-four'
DATA=Path('/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender')
SCENES=['blurfactory','bluroutdoorpool','blurtanabata','blurwine']


def inputs(s):
    if s=='blurfactory':
        return ROOT/'evblender-factory-shutter-matched/tracks',ROOT/'evblender-factory-shutter-matched/adjacent-data/sequence.json'
    return B/s/'track',B/s/'input/sequence.json'


def independent_reference(scene):
    # Decode the continuous camera trajectory and image-pose archive in native units,
    # then normalize exactly once using the first blurred image and the training depth bounds.
    images,opening,closing,center=ev_capture(scene)
    native,_,bounds=llff(scene/'poses_bounds.npy')
    track,_,_=llff(scene/'all_poses_bounds.npy')
    time=np.load(scene/'all_timestamps.npy')*1e-6
    blur=opening<closing
    targets=native.copy()
    targets[blur,:3,3]=np.column_stack([np.interp(center[blur],time,track[:,a,3]) for a in range(3)])
    targets[blur,:3,:3]=Slerp(time,Rotation.from_matrix(track[:,:3,:3]))(center[blur]).as_matrix()
    targets[:,:3,3]=(targets[:,:3,3]-native[np.where(blur)[0][0],:3,3])/np.median(bounds[blur,0])
    return targets


def fit(s):
    cap,m=inputs(s)
    out=fit_scene(s,cap,None,DATA,manifest_path=m)
    (B/s).mkdir(parents=True,exist_ok=True)
    (B/s/'training-pixel-gauge.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


@torch.inference_mode()
def score(s,arm,metrics,*, run_path=None,gauge_path=None,archived_rows=None,write_path=None):
    run=run_path or (F/arm if s=='blurfactory' else B/s/'map')
    gauge_path=gauge_path or B/s/'training-pixel-gauge.json'
    ctrl=load(run/'control.json')
    seq=Sequence.manifest(Path(ctrl['manifest']))
    actual=load(run/'camera_motion.json')
    imgs,starts,ends,_=ev_capture(DATA/s)
    used={r['dataset_index'] for r in seq.records if r['split']=='train'}
    skipped=sorted(set(np.flatnonzero(ends>starts).tolist())-used)
    assert used =={x['dataset_index'] for x in actual}
    nominal=independent_reference(DATA/s)
    fitted=to_map(nominal,load(gauge_path)['fitted'])
    # Known midpoint maps were trained in old trajectory gauge; only the original nominal cameras apply.
    calibrated=arm!='recorded-motion-known-midpoint'
    if calibrated:
        initial=to_map(nominal,load(gauge_path)['initial'])
        for r in seq.records:
            if r['split']=='test':np.testing.assert_allclose(r['c2w'],initial[r['dataset_index']],rtol=0,atol=2e-8)
    score_rows={k:[] for k in (['nominal','training_reprojection'] if calibrated else ['nominal'])}
    for rec in actual:
        j=rec['dataset_index']
        expect=(.020 if arm=='explicit-20ms' else ends[j]-starts[j])
        assert abs(rec['exposure_seconds']-expect)<2e-12, (s,arm,j,expect,rec['exposure_seconds'])
    if arm in ('metadata-default','map'):
        assert ctrl['exposure_source']=='evblender_metadata' and ctrl['exposure_ms'] is None
    summary=load(run/'summary.json')
    saved={r['dataset_index']:r for r in (summary['per_view'] if archived_rows is None else archived_rows)}
    assert set(saved)==set(np.flatnonzero(ends==starts)) and not set(saved)&used
    transfer=ctrl['color_transfer']
    model=linear_model(load_model(run,'cuda'),transfer)
    aa=config(run)['Model']['use_anti_aliasing']
    for uid,r in enumerate(seq.records):
        if r['split']!='test':continue
        j=r['dataset_index']
        obs=seq.load(uid,0,'cuda')
        assert Path(r['rgb']).resolve()==imgs[j].resolve() and obs.camera.exposure==0
        for key in score_rows:
            pose=np.array(r['c2w']) if key=='nominal' else fitted[j]
            cam=replace(obs.camera,rotation=obs.rgb.new_tensor(pose[:3,:3]),center=obs.rgb.new_tensor(pose[:3,3]),antialias=aa)
            rgb=encode_display(sharp_linear(model,cam).rgb,transfer).clamp(0,1)
            value=metrics.measure(rgb,obs.reference)
            if key=='nominal':
                for k,v in value.items():
                    assert abs(v-saved[j][k])<.002, (s,arm,j,value,saved[j])
            score_rows[key].append(dict(frame=j,**value))
    result=dict(run=str(run),tracked=len(used),untracked=skipped,all_blurred=int(np.count_nonzero(ends>starts)),
                recorded_ms=[float(1000*(ends[i]-starts[i])) for i in sorted(used)],
                used_ms=[1000*rec['exposure_seconds'] for rec in actual],control=ctrl,
                gaussians=summary['gaussians'],scores={k:dict(views=rows,mean=average([{m:v for m,v in r.items() if m!='frame'} for r in rows])) for k,rows in score_rows.items()})
    (write_path or run/'independent-evblender-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(s,arm,'trained',len(used),[v['mean'] for v in result['scores'].values()],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=('fit','score')); args=cli.parse_args()
    torch.set_num_threads(3)
    if args.mode=='fit':
        for s in SCENES:fit(s)
    else:
        metrics=Metrics(True,'cuda')
        for arm in ['explicit-20ms','metadata-explicit','metadata-default','recorded-motion-orb','recorded-motion-known-midpoint']:
            score('blurfactory',arm,metrics)
        for s in SCENES[1:]:
            score(s,'map',metrics)
