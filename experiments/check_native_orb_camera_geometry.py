"""Score native camera trajectories on fixed three-image cycles from raw training photographs."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median, mean
import numpy as np
import cv2
import json
from scipy.spatial.transform import Rotation
from verify_wall_pacing_on_fixed_features import freeze
from verify_ev_dataset_gt import cv_poses, read, save, sha, HOLD
from verify_ev_three_view_midpoint import camera_projections, predict_middle

ROOT = Path('runs/validation')
OUT = ROOT / 'synthetic-native-orb-subpixel'
FEATURES = OUT / 'independent'
SCENES = ('blurfactory', 'blurtanabata', 'blurpool', 'blurwine', 'blurcozy2room')


def training_observations():
    cv2.setNumThreads(1)
    FEATURES.mkdir(exist_ok=True, parents=True)
    meta = {s:freeze(s, FEATURES) for s in SCENES}
    prev = ROOT / 'synthetic-native-orb-wall-pacing/independent'
    evidence = read(prev/'input-evidence.json')
    for s in evidence:
        assert evidence[s] == json.loads(json.dumps(meta[s]))
        with np.load(prev/f'{s}-three-view-observations.npz') as a, np.load(FEATURES/f'{s}-three-view-observations.npz') as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    save(FEATURES/'observations.json',meta)


def train_manifest(scene):
    return ROOT / 'synthetic-rgb-orb-triplets/maps' / scene / 'take-0/input/sequence.json'


def camera_updates(scene):
    base = ROOT/'synthetic-modp-pre-insertion-ssim'/scene/'map'
    paths={'pre_25_8':base, 'post_25_8':ROOT/'synthetic-orb-measured-sparse-depth'/scene/'projected-correct'}
    for budget in ('50-pose8','100-pose8','100-pose32'):
        paths[budget]=ROOT/'synthetic-modp-iteration-budget'/scene/budget/'map'
    paths['1000-pose8']=ROOT/'synthetic-modp-1000-iteration'/scene/'1000-pose8/map'
    manifest=train_manifest(scene); frames=read(manifest)['frames']
    raw={r['dataset_index']:np.array(r['c2w']) for r in frames if r['split']=='train'}
    poses={'first_seen':raw}; updates={}
    for name, path in paths.items():
        cams=read(path/'tracked_info.json')['cameras']
        inp=Path(read(path/'control.json')['manifest'])
        assert sha(inp)==sha(manifest)
        assert [c['uid'] for c in cams]==[i for i,f in enumerate(frames) if f['split']=='train']
        refined={}
        for c in cams:
            i=frames[c['uid']]['dataset_index']
            np.testing.assert_allclose(np.linalg.inv(c['raw_pose']),raw[i],rtol=0,atol=1e-5)
            refined[i]=np.linalg.inv(c['pose'])
        ids=sorted(raw)
        lengths=[np.linalg.norm(raw[j][:3,3]-raw[i][:3,3]) for i,j in zip(ids,ids[1:])]
        updates[name]=dict(median_abs_rotation_update_deg=median(
            angle(raw[i][:3,:3].T@refined[i][:3,:3]) for i in ids),
            median_camera_shift_in_median_frame_baselines=median(
            np.linalg.norm(raw[i][:3,3]-refined[i][:3,3]) for i in ids)/median(lengths),
            trained_sha256=sha(path/'tracked_info.json'))
        poses[name]=refined
    return poses,updates


def angle(r):
    return float(np.rad2deg(Rotation.from_matrix(r).magnitude()))


def evaluate(scene, variants):
    data=Path('data/deblurnerf')/scene
    nominal,_=cv_poses(data/'poses_bounds.npy')
    fx,fy,cx,cy=read(train_manifest(scene))['intrinsics']
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    all_ids=sorted(i for i in range(len(nominal)) if i not in HOLD)
    ids=set.intersection(*(set(p) for p in variants.values()))
    assert ids <= set(all_ids)
    rows=[];pairs=[]
    for i,j in zip(all_ids,all_ids[1:]):
        if not {i,j}<=ids:continue
        real=nominal[i,:3,:3].T@nominal[j,:3,:3]
        step=nominal[i,:3,:3].T@(nominal[j,:3,3]-nominal[i,:3,3])
        row={}
        for name,p in variants.items():
            rotation=p[i][:3,:3].T@p[j][:3,:3]
            delta=p[i][:3,:3].T@(p[j][:3,3]-p[i][:3,3])
            assert np.linalg.norm(delta)>1e-9
            row[name]=[angle(real.T@rotation),float(np.degrees(np.arctan2(np.linalg.norm(np.cross(delta,step)),delta@step)))]
        pairs.append(dict(ids=[i,j],angles=row))
    feature_file=FEATURES/f'{scene}-three-view-observations.npz'
    with np.load(feature_file) as features:
        for name in features:
            triple=list(map(int,name.split('_')))
            if not set(triple)<=ids:continue
            obs=features[name]
            scores={k:predict_middle(camera_projections(p,triple,K),obs) for k,p in {**variants,'nominal':nominal}.items()}
            mask=np.logical_and.reduce([v[0] for v in scores.values()])
            if mask.sum()>=8:
                rows.append(dict(triple=triple,points=int(mask.sum()),errors_px={k:float(np.median(v[1][mask])) for k,v in scores.items()}))
    assert rows and pairs
    return dict(physical_frames=sorted(ids), input_observations_sha256=sha(feature_file),pairs=pairs,three_view=rows,
                medians={k:dict(rotation_deg=median(r['angles'][k][0] for r in pairs),
                    direction_deg=median(r['angles'][k][1] for r in pairs),
                    independent_three_view_px=median(r['errors_px'][k] for r in rows)) for k in variants},
                nominal_three_view_px=median(r['errors_px']['nominal'] for r in rows))


def mapped():
    results={}
    for s in SCENES:
        poses,updates=camera_updates(s); result=evaluate(s,poses)
        result['camera_updates']=updates
        save(FEATURES/f'{s}-mapper.json',result);results[s]=result
        print(s,'cycles',len(result['three_view']),{n:[round(v['rotation_deg'],3),round(v['independent_three_view_px'],3)] for n,v in result['medians'].items()},flush=True)
    keys=results[SCENES[0]]['medians']
    save(FEATURES/'map-camera-summary.json',{k:{m:mean(r['medians'][k][m] for r in results.values()) for m in results[SCENES[0]]['medians'][k]} for k in keys})


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['features','mapped']);args=p.parse_args()
    if args.stage=='features':training_observations()
    else:mapped()
