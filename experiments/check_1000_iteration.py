"""Independent verification from the physical input images, frozen poses and final point cloud."""
from pathlib import Path
import argparse,json
from statistics import mean
import numpy as np
import torch,yaml
from review_modp_iteration_budget import check as original_check,read,SCENES,Metrics,R,digest
from review_ev_iteration_budget import run as ev_check
from review_evblender_public_metadata import SCENES as EV
from verify_iteration_archives import verify
from plyfile import PlyData

arm='1000-pose8'
orig=R/'synthetic-modp-1000-iteration'
evroot=R/'evblender-modp-1000-iteration'
def compare100(scene,root,new):
    ev=root==evroot;reference=R/('evblender-modp-iteration-budget' if ev else 'synthetic-modp-iteration-budget')
    folder=root/scene/arm;prior=reference/scene/'100-pose8';v=read(folder/'scores.json');prev=read(prior/'scores.json')
    for k in ('manifest_sha256','gauge_sha256','training_frame_ids','held_out_cameras_in_map_coordinates','physical_reference_paths'):
        assert prev['score'][k]==v['score'][k],k
    assert read(prior/'map/control.json')==read(folder/'map/control.json')
    configs=[yaml.safe_load((f/'map/config.yaml').read_text()) for f in (prior,folder)]
    for c,n in zip(configs,(100,1000),strict=True):
        c['Results'].pop('save_dir');m=c['Mapper'];assert m.pop('optimization_iters')==n and m['CameraOptimizer']['pose_opt_steps']==8
        assert m['initialization_frames']==8 and m['initialization_iters']==20
    assert configs[0]==configs[1]
    tr=[[r['raw_pose'] for r in read(f/'map/tracked_info.json')['cameras']] for f in (prior,folder)]
    np.testing.assert_array_equal(*tr)
    for expected,trfile in ((100,prior),(1000,folder)):
        trace=read(trfile/'map/adam-budget-trace.json')['optimization_windows']
        assert len(trace)==len(tr[0])
        assert sum(q['gaussian_update_calls'] for q in trace)==20+(len(trace)-1)*expected
        assert sum(q['camera_step_calls'] for q in trace)==8*len(trace)
    points=PlyData.read(folder/'map/point_cloud.ply')['vertex'].data
    assert len(points)==(new['gaussians'] if ev else new['gaussian_count'])
    for key in points.dtype.names:
        assert np.isfinite(points[key]).all()
    return verify(root.name,scene,arm)
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['original','ev']);p.add_argument('--scene');p.add_argument('--final',action='store_true');a=p.parse_args()
    torch.set_num_threads(3);m=None
    for ev,root,scenes in [(False,orig,SCENES),(True,evroot,EV)]:
        if a.dataset and (a.dataset=='ev')!=ev:continue
        results={}
        for s in scenes:
            if a.scene and a.scene!=s:continue
            folder=root/s/arm
            if not (folder/'scores.json').exists():
                if a.final:raise FileNotFoundError(folder/'scores.json')
                continue
            dst=root/'independent'/s/arm;dst.mkdir(parents=True,exist_ok=True);path=dst/'results.json'
            if path.exists():
                new=read(path);assert new['ply_sha256']==digest(folder/'map/point_cloud.ply')
            else:
                if m is None:m=Metrics(True,'cuda')
                new=(ev_check(s,arm,m,output=root) if ev else
                     original_check(s,arm,m,run_override=folder/'map',out_override=root,steps_override=(1000,8)))
                path.write_text(json.dumps(new,indent=2)+'\n')
            trace=compare100(s,root,new)
            print(root.name,s,new['blurred_training']['mean'],new['held_out']['training_reprojection' if ev else 'training_pixel_aligned']['mean'],trace['gaussian_calls'],flush=True)
            results[s]=dict(evaluation=new,trace=trace)
            (dst/'verified.json').write_text(json.dumps(results[s],indent=2)+'\n')
        if a.final and not a.scene:
            assert len(results)==len(scenes);(root/'independent-1000-maps.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
