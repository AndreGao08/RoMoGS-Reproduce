"""Distinguish depth at insertion from change in depth of the same retained points."""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
from plyfile import PlyData

from audit_sharp_frontend_geometry import nominal_z,nominal,stable,get_depth_at_other_camera
from review_iteration_pose_geometry import midpoint_original
from review_modp_iteration_budget import R,TEMPLATE,read,digest

FACT=R/'synthetic-public-paper-backend/factory-depth-provenance'
def xyz(ply):
    data=PlyData.read(ply)['vertex'];return np.column_stack([data[k] for k in ('x','y','z')])
def local(x,view):return x@view[:3,:3].T+view[:3,3]
def pixel(z,k):
    with np.errstate(divide='ignore',invalid='ignore'):
        return z[:,:2]/z[:,2:3]*k[:2]+k[2:]
def input_native_anchors(features,w2c,k):
    # Native projection is float32 including the camera matrix and uses the pixel-center convention +0.5.
    pts=np.column_stack((features[:,:3].astype('float32'),np.ones(len(features),np.float32)))@w2c.astype('float32').T
    km=np.array([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]],np.float32)
    p=pts[:,:3]@km.T
    with np.errstate(divide='ignore',invalid='ignore'):uv=p[:,:2]/p[:,2:]
    valid=np.isfinite(uv).all(1)&(pts[:,2]>0)&np.all((uv>=0)&(uv<=[599,399]),axis=1)
    x,y=uv[valid].astype(int).T;grid=np.zeros((400,600),np.float32);grid[y,x]=pts[valid,2];return grid
def fetch(grid,uv,valid_grid):
    # Non-finite or off-image points never enter the stable surface masks.
    finite=np.isfinite(uv).all(1);px=np.rint(np.where(finite[:,None],uv,0)).astype(int)
    inside=finite & ((px>=[2,2])&(px<=[597,397])).all(1);x,y=np.clip(px,[0,0],[599,399]).T
    return grid[y,x],inside&valid_grid[y,x]
def summary(v):
    return {'n':len(v),'median':float(np.median(v)) if len(v) else None,
            'mean':float(np.mean(v)) if len(v) else None,'p90':float(np.quantile(v,.9)) if len(v) else None}
def old_source():
    s='blurfactory';run=FACT/'baseline';arc=np.load(run/'birth-provenance.npz')
    labels=arc['birth_source'];idx=arc['final_ids'];keep=idx>=0
    assert keep.sum()==len(labels);arr=np.argsort(idx[keep])
    bx=arc['birth_xyz']; fx=xyz(run/'point_cloud.ply')[keep][arr]
    np.testing.assert_array_equal(fx,arc['final_xyz'][keep][arr])
    batches=read(run/'birth-batches.json')['cameras'];events={b['frame']:b for b in batches}
    doc=read(FACT/'orb-reprojection-gauge.json')['scenes'][s]
    scale=doc['fitted']['scale']
    return s,run,bx,fx,arc['birth_frame'],events,scale,labels
def new_source(run):
    s='blurtanabata';arr=np.load(run/'gaussian-birth-rows.npz');obs=read(run/'gaussian-birth-events.json')
    bx=arr['birth_xyz'];ordered=arr['birth_id_to_ply_row'];ids=arr['ply_row_to_birth_id']
    assert (ordered>=0).all() and len(bx)==len(ordered) and sum(ids<0)==4
    np.testing.assert_array_equal(ids[ordered],np.arange(len(ordered)))
    fx=xyz(run/'point_cloud.ply')[ordered];frames=np.full(len(bx),-1);events={}
    for event in obs['events']:
        frame=event['dataset_index']; start=event['first_birth_id'];n=event['count']
        frames[start:start+n]=frame;events[frame]={'raw_pose':event['raw_world_to_camera']}
    assert min(frames)>=0;scale=read(TEMPLATE/s/'take-0/training-pixel-gauge.json')['fitted']['scale']
    return s,run,bx,fx,frames,events,scale,None
def measure(source):
    s,run,bx,fx,frames,events,scale,known=source
    base=Path(read(run/'control.json')['manifest']);doc=read(base);by={r['dataset_index']:r for r in doc['frames'] if r['split']=='train'}
    k=np.asarray(doc['intrinsics']);official=nominal(s);mid=midpoint_original(s)
    out={};store={};total=0;agreements=0
    for j in sorted(set(frames)):
        j=int(j);sel=frames==j;w=np.asarray(events[j]['raw_pose']);np.testing.assert_allclose(np.linalg.inv(w),by[j]['c2w'],atol=1.e-5)
        b,f=[local(x[sel],w) for x in (bx,fx)];uv=pixel(b,k);uvf=pixel(f,k)
        depth=input_native_anchors(np.load(base.parent/by[j]['landmarks']),w,k)
        has,inside=fetch(depth,uv,np.ones_like(depth,bool))
        # Only births on unoccupied sparse-depth grid cells can be provably attributed to DepthCov.
        dense=inside & (has==0);count=int(dense.sum());total+=count
        if known is not None:agreements+=int(np.sum(np.isin(known[sel][dense],[1,2])))
        truth=nominal_z(s,j);ref={'nominal':truth}
        if j in mid:ref['fitted_midpoint']=get_depth_at_other_camera(truth,official[j],mid[j],k)
        row=dict(born=int(sel.sum()),unambiguous_dense=count,source_pixel_lattice_p99=float(np.quantile(np.abs(uv-np.rint(uv)),.99)),references={})
        for label,grid in ref.items():
            gt,valid=fetch(grid,uv,stable(grid));mask=dense & valid & (gt>0) & (b[:,2]>0) & (f[:,2]>0)
            delta=np.linalg.norm(uv-uvf,axis=1)
            trace={}
            for desc,pick in [('all',mask),('within_one_pixel',mask & (delta<=1))]:
                gt2=gt[pick];zb=b[pick,2]*scale;zf=f[pick,2]*scale
                d0=np.abs(zb/gt2-1);d1=np.abs(zf/gt2-1)
                terms={'birth_error':d0,'final_error':d1,'paired_error_change':d1-d0,'ray_shift_px':delta[pick],'axial_change_relative':np.abs(zf-zb)/gt2}
                trace[desc]={k:summary(v) for k,v in terms.items()}
                for field,v in terms.items():store.setdefault((label,desc,field),[]).append(np.array(v))
            row['references'][label]=trace
        out[j]=row
    if known is not None: assert agreements==total,(agreements,total)
    return dict(source_scene=s,ply_sha256=digest(run/'point_cloud.ply'),map_to_reference_scale=scale,births=len(bx),
         confidently_dense=total,independent_label_check=(agreements if known is not None else None),frames=out,
         by_reference={kind:{mask:{field:summary(np.concatenate(arrays)) for (l,g,field),arrays in store.items() if l==kind and g==mask}
                        for mask in ('all','within_one_pixel')} for kind in ('nominal','fitted_midpoint')})
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--run',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=measure(new_source(a.run) if a.run else old_source())
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2)+'\n')
    print(r['source_scene'],r['births'],r['confidently_dense'],r['by_reference']['fitted_midpoint']['all'])
