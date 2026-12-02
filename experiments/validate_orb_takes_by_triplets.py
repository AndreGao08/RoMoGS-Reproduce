"""Rank first-seen raw RGB ORB trajectories using image-only three-view reprojections."""
import hashlib,itertools,json
from pathlib import Path
import cv2,numpy as np
from romo_gs.deblurnerf import read_orb
from scipy.spatial.transform import Rotation

OUT=Path('runs/validation/synthetic-rgb-orb-triplets')
ARCH=Path('runs/validation/synthetic-deconvolved-orb')
SCENES=['blurfactory','blurtanabata','blurpool','blurwine','blurcozy2room']
CAP=25.
def qr(T):
    R=T[:3,:3].T
    return np.c_[R, -R@T[:3,3]]
def reference_camera(scene):
    llff=np.load(Path('data/deblurnerf')/scene/'poses_bounds.npy')
    return llff[:, :15].reshape(-1,3,5)
def ratio_mutual(matcher,da,db):
    def nearest(a,b):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2) if m.distance<.75*n.distance}
    f=nearest(da,db);b=nearest(db,da)
    return {i:j for i,j in f.items() if b.get(j)==i}
def threeview(cam,xy,K):
    inv=np.linalg.inv(K)
    P=[qr(c) for c in cam]
    pixels=[np.c_[v,np.ones(len(v))] for v in xy]
    v=[(z@inv.T)[:,:2] for z in pixels]
    qs=[]
    for k in range(3):
        i,j=[idx for idx in range(3) if idx!=k]
        W=cv2.triangulatePoints(P[i],P[j],v[i].T,v[j].T).T
        sign=np.sign(W[:,3]); world=W*sign[:,None]; y=world@P[k].T
        h=y@K.T; estimate=h[:,:2]/np.maximum(h[:,2:3],1.e-15)
        valid=np.isfinite(estimate).all(1)&(y[:,2]>0)&((world@P[i][2])>0)&((world@P[j][2])>0)
        error=np.where(valid,np.linalg.norm(estimate-xy[k],axis=1),CAP)
        qs.append(np.minimum(CAP,error))
    return np.stack(qs)
def setup(s):
    path=ARCH/s/'after-fix/raw'
    folders=sorted(path.glob('take-*'))
    assert len(folders)==3
    train=set(range(34))-{0,8,16,24,32}
    schedules=[(f/'frames.tsv').read_bytes() for f in folders]
    assert len(set(schedules))==1 and len({(f/'camera.yaml').read_bytes() for f in folders})==1
    shots={int(i):Path(p) for i,_,p in [r.split('\t') for r in schedules[0].decode().splitlines()]}
    assert set(shots)==train and all('images' in x.parent.name for x in shots.values())
    cams=[read_orb(f,train)[0] for f in folders]
    ids=sorted(set.intersection(*[set(q) for q in cams]))
    feat=cv2.SIFT_create(nfeatures=2200);data={};matcher=cv2.BFMatcher(cv2.NORM_L2);pairs={}
    for i in ids:
        kp,ds=feat.detectAndCompute(cv2.imread(str(shots[i]),0),None)
        data[i]=(np.array([q.pt for q in kp]),ds)
    for i,j in itertools.combinations(ids,2):
        if j-i<=8:pairs[i,j]=ratio_mutual(matcher,data[i][1],data[j][1])
    # Only use scalar calibration from the raw ORB tracker, no reference poses or held-out frames.
    fs=cv2.FileStorage(str(folders[0]/'camera.yaml'),cv2.FILE_STORAGE_READ)
    read=lambda k:fs.getNode('Camera1.'+k).real()
    K=np.array([[read('fx'),0,read('cx')],[0,read('fy'),read('cy')],[0,0,1]])
    assert K[0,0]>0 and K[1,1]>0;fs.release()
    measurements=[]
    for a,b,c in itertools.combinations(ids,3):
        if c-a>8:continue
        ab,bc,ac=pairs[a,b],pairs[b,c],pairs[a,c]
        cycle=sorted((i,j,bc[j]) for i,j in ab.items() if j in bc and ac.get(i)==bc[j])
        if len(cycle)<15: continue
        tr=np.array(cycle).T
        xy=[data[i][0][ix] for i,ix in zip((a,b,c),tr)]
        vals=np.stack([threeview([q[i] for i in [a,b,c]],xy,K) for q in cams])
        # Pixel cap limits mismatches. Weight each triple equally independent of feature count.
        measurements.append(dict(frames=[a,b,c],matches=len(cycle),loss=vals.mean(axis=(1,2)).tolist()))
    def rank(rows):
        values=np.mean([r['loss'] for r in rows],axis=0)
        return dict(n=len(rows),px=values.tolist(),selected=int(np.argmin(values)))
    prefix=[r for r in measurements if r['frames'][2]<=ids[7]]
    late=[r for r in measurements if r['frames'][0]>ids[7]]
    return dict(folders=[str(x) for x in folders],common_ids=ids,full=rank(measurements),early=rank(prefix),later=rank(late),
                all_triplets=measurements,early_last=ids[7])
def sanity():
    rng=np.random.default_rng(3);poses=[np.eye(4) for _ in range(3)];poses[1][0,3]=.3;poses[2][0,3]=.6
    xyz=rng.uniform(-1,1,(200,3));xyz[:,2]+=4;K=np.array([[540.,0,300],[0,540.,200],[0,0,1]])
    proj=lambda T:np.c_[xyz,np.ones(len(xyz))]@qr(T).T@K.T
    xy=[proj(t)[:,:2]/proj(t)[:,2:3] for t in poses]
    near=threeview(poses,xy,K).mean();wrong=[t.copy() for t in poses]
    for t in wrong:t[0,3]*=-1
    flipped=threeview(wrong,xy,K).mean()
    assert near<1.e-8 and abs(flipped-CAP)<1.e-8
    return dict(true=near,reversed=flipped)
if __name__=='__main__':
    cv2.setNumThreads(2);OUT.mkdir(exist_ok=True);result={'sanity':sanity(),'scenes':{}}
    for s in SCENES:
        r=setup(s);result['scenes'][s]=r
        print(s,[(k,list(np.round(r[k]['px'],2)),r[k]['selected']) for k in ['early','later','full']],flush=True)
        (OUT/'training-rgb-only-rank.json').write_text(json.dumps(result,indent=2)+'\n')
