"""Predict the middle ORB observation from its two neighbours, without using a map point's XYZ."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from verify_ev_dataset_gt import GAUGES, HOLD, ROOT, SCENES, original_manifest, raw_reference, read, save, sha


def camera_projections(poses, ids, intrinsics):
    # Express points in the first camera frame in units of the endpoint baseline. This keeps DLT,
    # including its behaviour on noisy image observations, invariant to an arbitrary world Sim(3).
    first=poses[ids[0]]
    baseline=np.linalg.norm(poses[ids[-1]][:3,3]-first[:3,3])
    if baseline<1e-10:
        return None
    matrices=[]
    for i in ids:
        other=poses[i]
        rotation=other[:3,:3].T@first[:3,:3]
        shift=other[:3,:3].T@(first[:3,3]-other[:3,3])/baseline
        matrices.append(intrinsics@np.column_stack((rotation,shift)))
    return matrices


def predict_middle(p, observations):
    if p is None:
        return np.zeros(len(observations),bool),np.zeros(len(observations))
    xyz_h = cv2.triangulatePoints(p[0], p[2], observations[:, 0].T.copy(), observations[:, 2].T.copy()).T
    good = np.abs(xyz_h[:, 3]) > 1e-10
    xyz_h = xyz_h / np.where(good, xyz_h[:, 3], 1.0)[:, None]
    projection = [xyz_h @ camera.T for camera in p]
    for pixels in projection:
        good &= (pixels[:, 2] > 0) & np.isfinite(pixels).all(axis=1)
    pred = projection[1][:, :2] / np.where(good,projection[1][:, 2],1.)[:, None]
    error = np.linalg.norm(pred - observations[:, 1],axis=1)
    return good, error


def triplets(scene, used):
    capture = Path(read(GAUGES[scene])['recovery']['tracks'])
    tracks = np.loadtxt(capture / 'orb_final.tracks.tsv')
    # Each (physical frame, numeric map) comes from the ORB capture that yielded the audited training input.
    known = {int(row[0]):int(row[3]) for row in (l.split() for l in (capture/'orb_poses.tsv').read_text().splitlines())
             if len(row)==11 and int(row[0]) in used}
    assert set(known)==set(used) and not set(known)&set(HOLD)
    by_id=defaultdict(lambda: defaultdict(list))
    for f, map_number, landmark, _, _, _, x, y, _ in tracks:
        if int(f) in known and known[int(f)]==int(map_number):
            by_id[int(map_number),int(landmark)][int(f)].append([x,y])
    groups=defaultdict(list)
    duplicates=0
    for landmark, obs in by_id.items():
        unique={f:xy[0] for f,xy in obs.items() if len(xy)==1}
        duplicates+=len(obs)-len(unique)
        ids=sorted(unique)
        for i,j,k in zip(ids,ids[1:],ids[2:]):
            if k-i<=6:
                groups[i,j,k].append((landmark,[unique[i],unique[j],unique[k]]))
    return groups, duplicates, capture


def describe(errors, valid, frames, tracks):
    if not np.any(valid):return {'admitted':0}
    medians=[np.median(errors[valid & (frames==f)]) for f in sorted(set(frames)) if (valid & (frames==f)).sum()>=5]
    by_track=defaultdict(list)
    for idx in np.flatnonzero(valid):by_track[tuple(tracks[idx])].append(float(errors[idx]))
    return dict(admitted=int(valid.sum()), tracks=len(by_track), middle_frames_with_at_least_five=len(medians),
                median_pixels=float(np.median(errors[valid])), p90_pixels=float(np.quantile(errors[valid],.9)),
                mean_frame_median_pixels=float(np.mean(medians)), median_track_median_pixels=float(np.median([np.median(v) for v in by_track.values()])))


def inspect(scene):
    manifest=read(original_manifest(scene))
    cam={r['dataset_index']:np.array(r['c2w']) for r in manifest['frames'] if r['split']=='train'}
    fx,fy,cx,cy=manifest['intrinsics']
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    target,_,_=raw_reference(scene)
    truth={i:target[i] for i in cam}
    groups,dups,folder=triplets(scene,cam)
    frames=[];tracks=[];errors=defaultdict(list);valid=defaultdict(list);max_invariance=0.
    variants={'orb':cam,'dataset_gt':truth}
    # Re-express each map in a different arbitrary similarity frame, then repeat triangulation and projection.
    rotated={i:np.eye(4) for i in cam};basis=np.array([[0,-1.,0],[1.,0,0],[0,0,1.]])
    for i,pose in truth.items():
        rotated[i][:3,:3]=basis@pose[:3,:3]
        rotated[i][:3,3]=3.5*basis@pose[:3,3]+[4.,2.,-1.]
    for ids,rows in sorted(groups.items()):
        obs=np.array([o for _,o in rows])
        tracks.extend([point_id for point_id,_ in rows]);frames.extend([ids[1]]*len(rows))
        for name,poses in variants.items():
            keep,err=predict_middle(camera_projections(poses,ids,K),obs)
            errors[name].extend(err);valid[name].extend(keep)
        equiv_good,equiv_error=predict_middle(camera_projections(rotated,ids,K),obs)
        np.testing.assert_array_equal(equiv_good,keep)
        mask=equiv_good & keep
        if mask.any():max_invariance=max(max_invariance,float(np.max(np.abs(equiv_error[mask]-err[mask]))))
    frames,tracks=np.array(frames),np.array(tracks)
    valid={k:np.array(v,bool) for k,v in valid.items()}
    errors={k:np.array(v) for k,v in errors.items()}
    common=valid['orb']&valid['dataset_gt']
    assert max_invariance<1e-6 and common.sum()>0
    return dict(triples=len(frames),unique_frame_triples=len(groups),duplicates_excluded=dups,
                capture_sha256=sha(folder/'orb_final.tracks.tsv'), common_admitted=int(common.sum()),
                world_similarity_check_max_difference_px=max_invariance,
                positive_depth_counts={k:int(v.sum()) for k,v in valid.items()},
                common_physical_cohort={k:describe(err,common,frames,tracks) for k,err in errors.items()})


def sanity():
    K=np.array([[540.,0,300],[0,540,200],[0,0,1.]])
    cameras={i:np.eye(4) for i in range(3)}
    for i in cameras:cameras[i][0,3]=.08*i
    pts=np.array([[.2,.3,3.],[-.4,-.2,2.],[0.,0.,1.]])
    views=[]
    for p in cameras.values():
        v=(pts - p[:3,3])@p[:3,:3]@K.T
        views.append(v[:,:2]/v[:,2:])
    measured=np.stack(views,axis=1)
    matrices=camera_projections(cameras,(0,1,2),K)
    good,err=predict_middle(matrices,measured)
    assert good.all() and max(err)<1e-9
    measured[:,1,1]+=4.
    _,err=predict_middle(matrices,measured)
    np.testing.assert_allclose(err,4.,rtol=0,atol=1e-9)


if __name__=='__main__':
    sanity()
    result={s:inspect(s) for s in SCENES}
    for s,v in result.items():print(s,v['common_admitted'],[(k,round(d['median_pixels'],3)) for k,d in v['common_physical_cohort'].items()])
    save(ROOT/'three-view-held-training-observation.json',result)
