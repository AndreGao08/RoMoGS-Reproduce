"""Compare five frozen scene pairs with identical test cameras and image references."""

from dataclasses import replace
from pathlib import Path
import json
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from audit_synthetic_camera_calibration_cv import audit
from audit_synthetic_figure4 import ARCHIVE, CONDITIONS, ROOT as CROP_ASSETS, score
from audit_eth3d_sampled_lm import write_comparison
from romo_gs.deblurnerf import official_split
from romo_gs.render import render
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence
from run_synthetic_nominal_pose_factor import BASELINE, ROOT, SCENES, load, nominal_in_map
from scripts.audit_training_views import archive_image, reference_provenance


def series(root):
    config = load(root/'config.json')
    source = Path(config['manifest'])
    sequence = Sequence.manifest(source)
    params = torch.load(root/'map.pt',map_location='cuda',weights_only=True)
    assert config['native_sh0'] and params['settings']['native_sh0']
    metric_log = load(root/'summary.json')
    assert len(params['theta']) == metric_log['gaussians']
    return config, sequence, params['theta'], metric_log


def draw(params, camera, config):
    view = replace(camera,antialias=config['antialias'])
    return render(params,view,'sharp',backend=config['backend'],native_sh0=config['native_sh0'],
                  color_transfer=config['color_transfer']).rgb.clamp(0,1)


def rgb(image):
    return (image*255).round().to(torch.uint8).cpu().numpy()


def report_trajectory(run, expected):
    result = {}
    for tag in ('input','refined'):
        poses = np.loadtxt(run/f'{tag}.tum')
        assert poses.shape == (len(expected),8)
        axes = Rotation.from_quat(poses[:,4:]).as_matrix()
        angular = Rotation.from_matrix(expected[:,:3,:3].transpose(0,2,1)@axes).magnitude()
        distance = np.linalg.norm(expected[:,:3,3]-poses[:,1:4],axis=1)
        result[tag] = dict(rotation_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(angular**2)))),
                           center_rmse_map_units=float(np.sqrt(np.mean(distance**2))))
    return result


def figure4(metrics, archive, name, variants):
    frame, _, panel, refpath, y0, (lx,ly,rx,ry) = CONDITIONS[name]
    official_images,truth,_,_,_,holdout = official_split(Path('data/deblurnerf')/name)
    assert frame not in holdout and reference_provenance(archive,Path(name),official_images,holdout)['all_holdout_images_match']
    clear = archive_image(archive,f'bad-nerf-gtK-colmap-nvs/{name}/images_test/{frame:03d}.png')
    paper = cv2.cvtColor(cv2.imread(str(CROP_ASSETS/panel)),cv2.COLOR_BGR2RGB)
    paper_ref = cv2.cvtColor(cv2.imread(str(CROP_ASSETS/refpath)),cv2.COLOR_BGR2RGB)
    assert clear.shape == paper_ref.shape == (400,600,3)
    bounds=np.array([[108+.08966*lx-437.9488,387.209-.08966*ry-y0],
                     [108+.08966*rx-437.9488,387.209-.08966*ly-y0]])/.109983
    h,w=paper.shape[:2]
    x,y=np.meshgrid((np.arange(w)+.5)*(bounds[1,0]-bounds[0,0])/w+bounds[0,0]-.5,
                     (np.arange(h)+.5)*(bounds[1,1]-bounds[0,1])/h+bounds[0,1]-.5)
    x,y=x.astype(np.float32),y.astype(np.float32)
    def sample(image):
        return cv2.remap(image,x,y,cv2.INTER_LINEAR)
    clean = sample(clear)
    stats = {'dataset_index':frame,'reference_agreement':score(metrics,clean,sample(paper_ref)),
             'paper':score(metrics,paper,clean)}
    panels = [clean,paper]
    for label,(config,sequence,params,_) in variants.items():
        index = next(i for i,r in enumerate(sequence.records) if r['dataset_index']==frame)
        assert sequence.records[index]['split']=='train'
        cam = sequence.load(index,config['width'],'cuda').camera
        manifest = load(Path(config['manifest']))
        pose = nominal_in_map(truth[frame],manifest['held_out_pose_alignment'])
        run = Path(config['output'])
        history = [json.loads(row) for row in (run/'history.jsonl').read_text().splitlines()]
        pos = next(i for i,row in enumerate(history) if row['dataset_index']==frame)
        estimate = np.loadtxt(run/'refined.tum')[pos]
        assert np.isclose(estimate[0],sequence.timestamps[index])
        stats[label] = {}
        for choice, center, axes in [
            ('nominal',pose[:3,3],pose[:3,:3]),
            ('refined',estimate[1:4],Rotation.from_quat(estimate[4:]).as_matrix()),
        ]:
            evaluation = replace(cam,center=params.new_tensor(center),rotation=params.new_tensor(axes))
            output = sample(rgb(draw(params,evaluation,config)))
            stats[label][choice] = score(metrics,output,clean)
            panels.append(output)
    return stats,[cv2.resize(x,(240,160),interpolation=cv2.INTER_LINEAR) for x in panels]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    metric = Metrics(True,'cuda')
    legacy = load(ROOT/'legacy-eval-pose-audit.json')
    by_scene = {}
    picture, titles = [], []
    paper_pictures, paper_titles = [], []
    for name in SCENES:
        variants = {'orb':series(BASELINE/name),'nominal':series(ROOT/name/'nominal')}
        (old_cfg,old_seq,old_theta,old_summary),(new_cfg,new_seq,new_theta,new_summary) = variants.values()
        assert {k:v for k,v in old_cfg.items() if k not in {'manifest','output'}} == {
            k:v for k,v in new_cfg.items() if k not in {'manifest','output'}}
        assert np.array_equal(old_seq.timestamps,new_seq.timestamps)
        assert [r['dataset_index'] for r in old_seq.records] == [r['dataset_index'] for r in new_seq.records]
        raw_manifest = load(Path(old_cfg['manifest']))
        for old,new in zip(old_seq.records,new_seq.records,strict=True):
            for key in ('rgb','reference'):
                if old.get(key):
                    assert (old_seq.root/old[key]).resolve() == (new_seq.root/new[key]).resolve()
            if old['split']=='test':
                np.testing.assert_array_equal(old['c2w'],new['c2w'])
        _,truth,_,_,_,holdout=official_split(Path('data/deblurnerf')/name)
        expected = np.stack([nominal_in_map(truth[r['dataset_index']],raw_manifest['held_out_pose_alignment'])
            for r in new_seq.records if r['split']=='train'])
        result = {'gaussians':{'orb':len(old_theta),'nominal':len(new_theta)},
            'rotation_and_translation':{'orb':report_trajectory(BASELINE/name,expected),
                                        'nominal':report_trajectory(ROOT/name/'nominal',expected)},
            'per_view':{'orb':[],'nominal':[]}}
        val = [i for i,row in enumerate(old_seq.records) if row['split']=='test']
        assert {old_seq.records[i]['dataset_index'] for i in val}==holdout
        for i in val:
            idx = old_seq.records[i]['dataset_index']
            obs = old_seq.load(i,0,'cuda')
            images = []
            for label,cfg,params in [('orb',old_cfg,old_theta),('nominal',new_cfg,new_theta)]:
                pred = draw(params,obs.camera,cfg)
                values = metric.measure(pred,obs.reference)
                result['per_view'][label].append(dict(dataset_index=idx,**values))
                if label=='orb':
                    archived = next(r['repaired'] for r in legacy['per_scene'][name]['per_frame'] if r['dataset_index']==idx)
                else:
                    archived = next(r for r in new_summary['per_view'] if r['dataset_index']==idx)
                assert all(abs(values[k]-archived[k])<2e-3 for k in values)
                images.append(pred)
            if idx==8:
                picture.append([cv2.resize(rgb(v),(300,200),interpolation=cv2.INTER_AREA)
                                for v in (obs.reference,*images)])
                titles.append([f'{name.removeprefix("blur")} / clean frame 8','ORB training poses','Nominal training poses'])
        result['direct'] = {label:average([{k:v for k,v in r.items() if k!='dataset_index'} for r in rows])
                            for label,rows in result['per_view'].items()}
        result['calibration_training_only'] = {
            label:audit(run,name,metric) for label,run in [('orb',BASELINE/name),('nominal',ROOT/name/'nominal')]}
        if name in CONDITIONS:
            with ZipFile(ARCHIVE) as archive:
                result['paper_figure4'], panels=figure4(metric,archive,name,variants)
            paper_pictures.append(panels)
            paper_titles.append([f'{name.removeprefix("blur")} / clear','Paper RoMo-GS',
                'ORB map / nominal camera','ORB map / refined camera',
                'Nominal map / nominal camera','Nominal map / refined camera'])
        by_scene[name]=result
        print(name,result['direct'],result['rotation_and_translation'],flush=True)
    repeat = load(ROOT/'blurfactory'/'orb-repeat'/'summary.json')
    raw = {k:average([s['direct'][k] for s in by_scene.values()]) for k in ('orb','nominal')}
    trained_calibration = {k:average([s['calibration_training_only'][k]['held_out_mean']['chosen_on_training_poses']
                                     for s in by_scene.values()]) for k in ('orb','nominal')}
    output = dict(scene_mean_direct=raw,scene_mean_training_calibrated=trained_calibration,
                  factory_orb_repeat=repeat['held_out_sharp'],by_scene=by_scene)
    (ROOT/'matched-synthetic-nominal-poses.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    write_comparison(picture,ROOT/'synthetic-nominal-pose-heldout.png',titles)
    if paper_pictures:
        write_comparison(paper_pictures,ROOT/'synthetic-nominal-pose-paper-figure4.png',paper_titles)
    print({k:v for k,v in output.items() if k!='by_scene'},flush=True)


if __name__ == '__main__':
    main()
