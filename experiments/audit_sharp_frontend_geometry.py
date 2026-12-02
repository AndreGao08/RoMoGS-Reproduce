"""Compare native ORB image tracks with independently decoded reference cameras and scene geometry."""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse,json
import cv2,numpy as np
from scipy.linalg import polar
from scipy.spatial.transform import Rotation
from verify_factory_reference_depth import stable
from audit_frozen_map_pose_support import transform
from audit_evblender_phase_relative import raw_camera
from review_evblender_public_metadata import DATA
from romo_gs.deblurnerf import read_orb
from romo_gs.evblender import llff
R=Path('runs/validation')
D=R/'synthetic-orb-sharp-feature-control'
EV=R/'evblender-public-four'
SCENES=['blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room']
TRAIN=set(range(34))-{0,8,16,24,32}
A=R/'synthetic-deconvolved-orb'
read=lambda f:json.loads(f.read_text())
def native(folder):
    ids={int(row.split()[0]) for row in (folder/'frames.tsv').read_text().splitlines()}
    assert ids <= TRAIN
    poses=read_orb(folder,ids)[0]
    track=np.loadtxt(folder/'orb_final.tracks.tsv',ndmin=2)
    source=np.loadtxt(folder/'orb_landmarks.tsv',ndmin=2)
    np.testing.assert_array_equal(track[:,[0,1,3,4,5,6,7]],source)
    raw={}
    for line in (folder/'orb_poses.tsv').read_text().splitlines():
        row=line.split();idx=int(row[0])
        if idx not in poses:continue
        pose=np.eye(4);pose[:3,:3]=Rotation.from_quat(row[7:11]).as_matrix();pose[:3,3]=row[4:7]
        np.testing.assert_allclose(pose,poses[idx],atol=1.e-11,rtol=0)
        features=track[(track[:,0]==idx)&(track[:,1]==int(row[3]))]
        counts=Counter(features[:,2].astype(int))
        raw[idx]={int(entry[2]):entry[6:8] for entry in features if counts[int(entry[2])]==1}
    return poses,raw

def nominal(scene):
    rows=np.load(Path('data/deblurnerf')/scene/'poses_bounds.npy')[:,:15].reshape(-1,3,5)
    result={}
    for i,r in enumerate(rows):
        c=np.eye(4);c[:3,:3]=polar(np.c_[r[:,1],r[:,0],-r[:,2]])[0];c[:3,3]=r[:,3];result[i]=c
    return result

def relative(a,b):
    rot=a[:3,:3].T@b[:3,:3]; tr=a[:3,:3].T@(b[:3,3]-a[:3,3])
    return rot,tr
def pose_errors(a,b):
    rot,trans=a; ref,d=b
    angle=np.rad2deg(Rotation.from_matrix(rot.T@ref).magnitude())
    if min(np.linalg.norm(trans),np.linalg.norm(d))<1.e-10:return [float(angle),None]
    cosine=np.dot(trans,d)/np.linalg.norm(trans)/np.linalg.norm(d)
    return [float(angle),float(np.rad2deg(np.arccos(np.clip(cosine,-1,1))))]
def sampson(first,second,xy,uv,K):
    # x1^T E x2=0, with E using the relative pose of camera 2 expressed in camera 1.
    rot,t=relative(first,second);t=t/max(np.linalg.norm(t),1.e-12)
    cross=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
    ki=np.linalg.inv(np.array([[K[0],0,K[2]],[0,K[1],K[3]],[0,0,1.]]))
    F=ki.T@cross@rot@ki
    x=np.c_[xy,np.ones(len(xy))]; y=np.c_[uv,np.ones(len(uv))]
    u=y@F.T;v=x@F; norm=np.sum(u[:,:2]**2+v[:,:2]**2,axis=1)
    assert np.min(norm)>1.e-13
    return abs((x*u).sum(1))/np.sqrt(norm)

def nominal_z(scene,idx):
    folder=R/('factory-blender-depth-verified-cameras' if scene=='blurfactory' else 'tanabata-blender-depth')
    z=cv2.imread(str(folder/f'depth_{idx:04d}.exr'),cv2.IMREAD_UNCHANGED)
    if z.ndim>2:z=z[:,:,0]
    return np.where(np.isfinite(z)&(z>.05)&(z<25),z,0)
def numeric_pixel(xy,K):
    return np.c_[(xy-K[2:])/K[:2],np.ones(len(xy))]
def put(points,a,b):
    return ((points@a[:3,:3].T)+(a[:3,3]-b[:3,3]))@b[:3,:3]
def pixels(points,K):
    return points[:,:2]/np.maximum(points[:,2:],.001)*K[:2]+K[2:]
def get_depth_at_other_camera(z,src,dst,K):
    y,x=np.where(z>0);xyz=numeric_pixel(np.c_[x,y],K)*z[y,x,None];y2=put(xyz,src,dst)
    p=np.rint(pixels(y2,K)).astype(int); valid=(y2[:,2]>.05)&np.all((p>=0)&(p<[600,400]),axis=1)
    grid=np.full(z.shape,np.inf,np.float32);np.minimum.at(grid,(p[valid,1],p[valid,0]),y2[valid,2])
    grid[~np.isfinite(grid)]=0;return grid
def trace_surface(a,b,depth1,depth2,xy,uv,K):
    f1,m1=depth1;f2,m2=depth2
    v=np.rint(xy).astype(int);p=np.clip(v,[0,0],[599,399]);x,y=p.T
    valid=(p==v).all(1)&m1[y,x]
    new=put(numeric_pixel(xy,K)*f1[y,x,None],a,b);pred=pixels(new,K);v=np.rint(pred).astype(int);p=np.clip(v,[0,0],[599,399]);u,w=p.T
    valid &= (v==p).all(1) & (new[:,2]>.05) & m2[w,u] & (abs(f2[w,u]-new[:,2])<.02*np.maximum(new[:,2],.05))
    return np.linalg.norm(pred-uv,axis=1),valid
def aggregate(rows,refs):
    result={}
    for ref in refs:
        evidence=[x for x in rows if ref in x['pose']]
        ep=[x['epi'][ref] for x in evidence if ref in x['epi']]
        valid=[x['surface'][ref] for x in rows if ref in x['surface']]
        med=lambda a:float(np.median(a)) if len(a) else None
        result[ref]=dict(pairs=len(evidence),median_relative_rotation_deg=med([x['pose'][ref][0] for x in evidence]),
             median_translation_direction_deg=med([x['pose'][ref][1] for x in evidence if x['pose'][ref][1] is not None]),
             correspondence_count=sum(x[0] for x in ep),median_pair_sampson_px=med([x[1] for x in ep]),
             stable_surface_count=sum(x[0] for x in valid),median_pair_surface_px=med([x[1] for x in valid]))
    return result
def audit(capture,ids,refs,K,depth=None):
    poses,features=capture; rows=[]
    for i,j in combinations(ids,2):
        if j-i>3:continue
        row=dict(pair=[i,j],pose={},epi={},surface={})
        joint=sorted(features[i].keys()&features[j].keys())
        row['matched_ids']=len(joint)
        views={label:(cam[i],cam[j]) for label,cam in refs.items()}
        for label,(a,b) in views.items():row['pose'][label]=pose_errors(relative(poses[i],poses[j]),relative(a,b))
        if len(joint)>=12:
            xy,uv=[np.stack([features[idx][pt] for pt in joint]) for idx in (i,j)]
            for label,(a,b) in {**views,'native':(poses[i],poses[j])}.items():
                distances=sampson(a,b,xy,uv,K);row['epi'][label]=[len(joint),float(np.median(distances))]
            if depth:
                surf={l:trace_surface(*v,depth[l][i],depth[l][j],xy,uv,K) for l,v in views.items()}
                common=np.logical_and.reduce([m for _,m in surf.values()])
                if common.sum()>=12:
                    for l,(values,_) in surf.items():row['surface'][l]=[int(common.sum()),float(np.median(values[common]))]
        rows.append(row)
    return dict(common_frames=ids,summary=aggregate(rows,refs),pair_rows=rows)
def sanity():
    k=np.array([532.,510.,299.5,199.5]);a=np.eye(4);b=np.eye(4)
    b[:3,:3]=Rotation.from_rotvec([.04,.1,.02]).as_matrix();b[:3,3]=[.1,.07,.025]
    pts=np.array([[0,0,2.],[.6,.23,4.],[-.44,.3,2.7]])
    x,y=pixels(pts,k),pixels(put(pts,a,b),k)
    assert np.max(sampson(a,b,x,y,k))<1.e-10 and np.max(sampson(b,a,y,x,k))<1.e-10
    return dict(exact_points_max_px=float(max(sampson(a,b,x,y,k))))
def original(s):
    captures={'raw0':native(A/s/'after-fix/raw/take-0')}
    for i in (0,1):captures[f'sharp{i}']=native(D/s/'sharp'/f'take-{i}')
    doc=read(R/'synthetic-five-paired-exposure'/s/'sweep_midpoint.json')
    g=doc['held_out_pose_alignment']; sim=(g['scale'],np.asarray(g['rotation']),np.asarray(g['translation']))
    mid={x['dataset_index']:transform(np.array(x['c2w']),sim) for x in doc['frames'] if x['split']=='train'}
    ref=nominal(s);ids=sorted(set.intersection(set(mid), *[set(c[0]) for c in captures.values()]))
    K=np.asarray(doc['intrinsics']);refs={'nominal':ref,'inferred_mid':mid};depths=None
    if s in SCENES[:2]:
        depths={l:{} for l in refs}
        for i in ids:
            z=nominal_z(s,i);w=get_depth_at_other_camera(z,ref[i],mid[i],K)
            depths['nominal'][i]=(z,stable(z));depths['inferred_mid'][i]=(w,stable(w))
    report={name:audit(c,ids,refs,K,depths) for name,c in captures.items()}
    # Explicit reference-camera difference independent of tracking, on exactly the same pairs.
    report['reference_only']=[dict(pair=[i,j],difference=pose_errors(relative(ref[i],ref[j]),relative(mid[i],mid[j])))
                              for i,j in combinations(ids,2) if j-i<=3]
    return report

def ev(s):
    folders={'blurfactory':R/'evblender-factory-shutter-matched/tracks','bluroutdoorpool':EV/'bluroutdoorpool/equalized-8500/track',
             'blurtanabata':EV/'blurtanabata/track','blurwine':EV/'blurwine/track'}
    folder=folders[s]; c=native(folder);src=DATA/s
    manifests={'blurfactory':R/'evblender-factory-shutter-matched/adjacent-data',
               'bluroutdoorpool':EV/'bluroutdoorpool/equalized-8500/input',
               'blurtanabata':EV/'blurtanabata/single-map/input','blurwine':EV/'blurwine/input'}
    doc=read(manifests[s]/'sequence.json')
    ids=[row['dataset_index'] for row in doc['frames'] if row['split']=='train']
    assert set(ids)<=set(c[0])
    for row in doc['frames']:
        if row['split']=='train':
            np.testing.assert_allclose(c[0][row['dataset_index']][:3,:3],np.asarray(row['c2w'])[:3,:3],rtol=0,atol=1.e-8)
    tracks,_,_=llff(src/'all_poses_bounds.npy');times=np.load(src/'all_timestamps.npy')
    meta=np.load(src/'images_1/timestamps.npz');lo,hi=[meta[n][ids] for n in ('timestamps_start','timestamps_end')]
    assert np.all(hi>lo)
    cams={str(q):dict(zip(ids,raw_camera(tracks,times,lo+q*(hi-lo)))) for q in [0.,.25,.5,.75,1.]}
    raw=cv2.FileStorage(str(folder/'camera.yaml'),cv2.FILE_STORAGE_READ)
    K=np.array([raw.getNode('Camera1.'+k).real() for k in ['fx','fy','cx','cy']]);raw.release();assert K[0]>0
    return audit(c,ids,cams,K)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--ev',action='store_true');args=ap.parse_args()
    cv2.setNumThreads(2);report=dict(sanity=sanity(),scenes={})
    for s in (['blurfactory','bluroutdoorpool','blurtanabata','blurwine'] if args.ev else SCENES):
        result=(ev(s) if args.ev else original(s))
        report['scenes'][s]=result
        print(s,[(k,x['median_relative_rotation_deg'],x['median_pair_sampson_px']) for k,x in result['summary'].items()] if args.ev else [(k,x['summary']['nominal']) for k,x in result.items() if 'summary' in x],flush=True)
    (D/('independent-evblender-pixel-geometry.json' if args.ev else 'independent-native-pixel-geometry.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
