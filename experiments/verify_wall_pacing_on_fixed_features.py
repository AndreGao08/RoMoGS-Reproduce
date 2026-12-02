"""Evaluate four raw captures on independently matched, identical RGB feature tracks."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from statistics import median
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from audit_evblender_heldout_sparse_depth import match
from verify_ev_dataset_gt import HOLD,cv_poses,read,save,sha
from verify_ev_three_view_midpoint import camera_projections,predict_middle

OUT=Path('runs/validation/synthetic-native-orb-wall-pacing');SCENES=('blurpool','blurwine','blurcozy2room')


def freeze(scene, output_dir=None):
    source=Path('runs/validation/synthetic-deconvolved-orb')/scene/'after-fix/raw/take-0'
    frames={int(i):Path(p) for i,t,p in [line.split('\t') for line in (source/'frames.tsv').read_text().splitlines()]}
    ids=list(frames);assert len(ids)==29 and set(ids).isdisjoint(HOLD)
    feature=cv2.SIFT_create(nfeatures=2400, contrastThreshold=.018);key={};desc={}; bf=cv2.BFMatcher(cv2.NORM_L2)
    for j,p in frames.items():
        k,v=feature.detectAndCompute(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),None);key[j]=np.array([a.pt for a in k]);desc[j]=v
    cache={};bag={}
    for frameset in zip(ids,ids[1:],ids[2:]):
        for a,b in combinations(frameset,2):
            if (a,b) not in cache:cache[a,b]=match(bf,desc[a],desc[b])
        a,b,c=frameset; links=[(i,j,cache[a,c][i]) for i,j in cache[a,b].items() if i in cache[a,c] and cache[b,c].get(j)==cache[a,c][i]]
        if links:
            bag['_'.join(map(str,frameset))]=np.stack([key[f][np.array(links)[:,k]] for k,f in enumerate(frameset)],axis=1)
    out=output_dir if output_dir is not None else OUT/'independent';out.mkdir(exist_ok=True, parents=True);np.savez_compressed(out/f'{scene}-three-view-observations.npz',**bag)
    return dict(source_schedule=sha(source/'frames.tsv'),images={i:sha(f) for i,f in frames.items()},triples=len(bag),cycle_tracks=sum(len(v) for v in bag.values()))


def native(scene, mode, rep):
    f=OUT/scene/mode/f'repeat-{rep}';pose={};generation={}
    raw=(f/'orb_poses.tsv').read_text().splitlines(); gen=(f/'orb_poses.tsv.generations.tsv').read_text().splitlines();assert len(raw)==len(gen)==29
    for row, extra in zip(raw,gen,strict=True):
        r=row.split();e=extra.split();assert r[:3]==e[:3]
        if int(r[2])==2 and int(r[3])>=0 and len(r)==11:
            i=int(r[0]);T=np.eye(4);T[:3,:3]=Rotation.from_quat(np.array(r[7:],float)).as_matrix();T[:3,3]=np.array(r[4:7],float)
            pose[i]=T;generation[i]=tuple(e[3:5]);assert r[3]==e[3]
    return pose,generation


def check(scene):
    out=OUT/'independent'; features=out/f'{scene}-three-view-observations.npz'; data=Path('data/deblurnerf')/scene
    intrinsic=np.load(data/'poses_bounds.npy')[0,:15].reshape(3,5)[:,4];K=np.array([[intrinsic[2],0,299.5],[0,intrinsic[2],199.5],[0,0,1.]])
    nominal,_=cv_poses(data/'poses_bounds.npy');streams={f'{m}_{rep}':native(scene,m,rep) for m in ('native','wall_800ms') for rep in (1,2)}
    views=[]; angles=[]
    ids=sorted(set.intersection(*(set(v[0]) for v in streams.values())))
    train=[i for i in range(len(nominal)) if i not in HOLD];
    for a,b in zip(train,train[1:]):
        if a not in ids or b not in ids or any(g[a]!=g[b] for _,g in streams.values()):continue
        rows={}
        for mode,(p,g) in streams.items():
            rel=p[a][:3,:3].T@p[b][:3,:3];real=nominal[a,:3,:3].T@nominal[b,:3,:3]
            angle=float(np.degrees(Rotation.from_matrix(real.T@rel).magnitude())); x=p[a][:3,:3].T@(p[b][:3,3]-p[a][:3,3]);y=nominal[a,:3,:3].T@(nominal[b,:3,3]-nominal[a,:3,3]); assert np.linalg.norm(x)>1e-12 and np.linalg.norm(y)>1e-12
            rows[mode]=[angle,float(np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y)),x@y)))]
        angles.append(dict(pair=[a,b],values=rows))
    with np.load(features) as f:
        for key in f:
            triple=list(map(int,key.split('_')));obs=f[key]
            if not set(triple).issubset(ids) or any(len({g[i] for i in triple})!=1 for _,g in streams.values()):continue
            scores={mode:predict_middle(camera_projections(p,triple,K),obs) for mode,(p,_) in streams.items()}
            scores['nominal_reference']=predict_middle(camera_projections(nominal,triple,K),obs)
            good=np.logical_and.reduce([v[0] for v in scores.values()]);n=int(good.sum())
            if n>=8:views.append(dict(triple=triple,common=n,median_errors_px={mode:float(np.median(v[1][good])) for mode,v in scores.items()}))
    assert angles and views
    names=list(streams)
    result=dict(common_frames=ids,raw_observations_sha256=sha(features),relative_angles=angles,triples=views,
                median_angle_deg={k:np.median([v['values'][k] for v in angles],axis=0).tolist() for k in names},
                median_three_view_error_px={k:median(r['median_errors_px'][k] for r in views) for k in [*names,'nominal_reference']})
    save(out/f'{scene}-checked.json',result);print(scene,result['median_angle_deg'],result['median_three_view_error_px'],flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1);p=ArgumentParser();p.add_argument('stage',choices=('features','score'));args=p.parse_args();out=OUT/'independent'
    if args.stage=='features':save(out/'input-evidence.json',{s:freeze(s) for s in SCENES})
    else:
        assert all((OUT/s/m/f'repeat-{n}'/'first-seen.json').is_file() for s in SCENES for m in ('native','wall_800ms') for n in (1,2))
        for s in SCENES:check(s)
