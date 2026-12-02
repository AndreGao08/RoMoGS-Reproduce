"""Render the two Figure 4 synthetic crops using the PDF's original vector boxes."""
from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from romo_gs.deblurnerf import official_split
from romo_gs.render import render
from romo_gs.run import Metrics, save_rgb
from romo_gs.sequence import Sequence
from scripts.audit_training_views import archive_image, reference_provenance

ROOT = Path(__file__).parent / 'paper-figure4'
ARCHIVE = Path('/media/gao/GY/Dataset/BAD_GS_Training_Dataset/bad-nerf-gtK-colmap-nvs.zip')
CONDITIONS = {
    'blurwine': (23, 'runs/original-essential-fallback/blurwine', 'layout-6_4.png',
                 'layout-6_3.jpg', 290.050734, (3685.014917, 762.712260, 3974.302225, 955.584988)),
    'blurpool': (27, 'runs/original-local-matched/blurpool', 'layout-6_10.jpg',
                 'layout-6_9.jpg', 334.043937, (4048.018208, 381.192840, 4337.305515, 574.109135)),
}

def score(metrics, first, second):
    device = 'cuda'
    a, b = (torch.as_tensor(t, dtype=torch.float32, device=device) / 255 for t in (first, second))
    return metrics.measure(a, b)

def eval_scene(scene, condition, archive, metrics):
    i, run, panel, refpath, y0, (lx, ly, rx, ry) = condition
    run = Path(run)
    official_images, truth, _, _, _, holdout = official_split(Path('data/deblurnerf') / scene)
    assert i not in holdout
    provenance = reference_provenance(archive, Path(scene), official_images, holdout)
    assert provenance['all_holdout_images_match']
    a = cv2.cvtColor(cv2.imread(str(ROOT / refpath)), cv2.COLOR_BGR2RGB)
    author = cv2.cvtColor(cv2.imread(str(ROOT / panel)), cv2.COLOR_BGR2RGB)
    clean = archive_image(archive, f'bad-nerf-gtK-colmap-nvs/{scene}/images_test/{i:03d}.png')
    assert a.shape == clean.shape == (400, 600, 3)
    crop = np.array([[108 + .08966*lx - 437.9488, 387.209 - .08966*ry - y0],
                     [108 + .08966*rx - 437.9488, 387.209 - .08966*ly - y0]])/.109983
    height, width = author.shape[:2]
    x, y = np.meshgrid((np.arange(width) + .5) * (crop[1, 0] - crop[0, 0]) / width + crop[0, 0] - .5,
                       (np.arange(height) + .5) * (crop[1, 1] - crop[0, 1]) / height + crop[0, 1] - .5)
    def sample(pic):
        return cv2.remap(pic, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
    crop_rgb = sample(clean)
    ref = sample(a)
    config = json.loads((run/'config.json').read_text())
    manifest_path = Path(config['manifest'])
    manifest = json.loads(manifest_path.read_text())
    seq = Sequence.manifest(manifest_path)
    hist = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
    pos = next(k for k, entry in enumerate(hist) if entry['dataset_index'] == i)
    camera = seq.load(hist[pos]['index'], 0, 'cuda').camera
    pose = np.loadtxt(run/'refined.tum')[pos]
    sim3 = manifest['held_out_pose_alignment']
    rot = np.array(sim3['rotation'])
    theta = torch.load(run/'map.pt', map_location='cuda', weights_only=True)['theta']
    camera = replace(camera, antialias=config['antialias'])
    info = {'dataset_index':i,'run':str(run), 'crop_xyxy':crop.ravel().tolist(),
            'pdf_refs_vs_archive':score(metrics,ref,crop_rgb),
            'paper_model_vs_archive':score(metrics,author,crop_rgb)}
    output = [crop_rgb, author]
    for update, cam in [
        ('orb_input', camera),
        ('refined', replace(camera,center=camera.center.new_tensor(pose[1:4]),
                            rotation=camera.rotation.new_tensor(Rotation.from_quat(pose[4:]).as_matrix()))),
        ('nominal', replace(camera,center=camera.center.new_tensor(rot.T @ (truth[i,:3,3]-sim3['translation'])/sim3['scale']),
                            rotation=camera.rotation.new_tensor(rot.T@truth[i,:3,:3]))),
    ]:
        pic = render(theta,cam,'sharp',backend=config['backend'],color_transfer=config['color_transfer']).rgb
        prediction = sample((pic.clamp(0,1)*255).round().byte().cpu().numpy())
        info[update]={'vs_archive':score(metrics,prediction,crop_rgb),'vs_paper_model':score(metrics,prediction,author)}
        output.append(prediction)
    cv2.imwrite(f'runs/validation/synthetic-paper-fig4-{scene}.png', cv2.cvtColor(np.hstack(output),cv2.COLOR_RGB2BGR))
    return info

if __name__=='__main__':
    torch.set_num_threads(4)
    with torch.inference_mode(), ZipFile(ARCHIVE) as archive:
        metrics=Metrics(True,'cuda')
        report={scene:eval_scene(scene,condition,archive,metrics) for scene,condition in CONDITIONS.items()}
    Path('runs/validation/synthetic-paper-fig4.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
