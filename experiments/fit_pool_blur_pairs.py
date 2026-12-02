"""Privileged control: fit synthetic shutter sweeps from clean/blurry training pairs."""
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from romo_gs.deblurnerf import official_split
from romo_gs.geometry import so3_exp
from romo_gs.sequence import rgb_image


ROOT = Path('runs/original-online-v4/blurpool-data')
DEPTH = Path('data/deblurnerf-prepared-v3/blurpool')
OUTPUT = Path('runs/validation/pool-paired-shutter-data')
ARCHIVE = Path('/media/gao/GY/Dataset/BAD_GS_Training_Dataset/bad-nerf-gtK-colmap-nvs.zip')


def estimate(clean, blur, depth, intrinsics, old, seed):
    rng = np.random.default_rng(seed)
    height, width = depth.shape
    valid = depth > 0.1
    valid[:20] = valid[-20:] = valid[:, :20] = valid[:, -20:] = False
    y, x = np.nonzero(valid)
    picks = rng.choice(len(x), 3000, replace=False)
    x, y = x[picks], y[picks]
    fx, fy, cx, cy = intrinsics
    device = 'cuda'
    tensor = lambda data: torch.as_tensor(data, dtype=torch.float32, device=device)
    normalized_ray = tensor(np.stack([(x - cx) / fx, (y - cy) / fy, np.ones_like(x)], -1))
    points = normalized_ray * tensor(depth[y, x])[:, None]
    clear_image = tensor(clean / 255).pow(2.2).permute(2, 0, 1)[None]
    target = tensor(blur[y, x] / 255)
    base = (tensor(clean[y, x] / 255) - target).square().mean()
    times = (torch.arange(10, device=device) / 10 - .5)[None, :, None]
    scale = tensor([0.018] * 3 + [0.018] * 3)
    initials = tensor(np.vstack([old, -old, [0, 0, 0, .005, .025, .025],
                                 [0, 0, 0, .02, -.023, .02], [0, 0, 0, -.02, -.023, .02]]))
    size = len(initials)
    clear_images = clear_image.expand(size, -1, -1, -1)
    param = torch.nn.Parameter(initials / scale)
    optimizer = torch.optim.Adam([param], lr=.065)

    def squared_error(sweep):
        rotation = so3_exp(times * sweep[:, None, 3:])
        xyz = torch.einsum('btij,nj->btni', rotation, points) + (times * sweep[:, None, :3])[:, :, None, :]
        projected = xyz[..., :2] / xyz[..., 2:]
        grid = (projected * tensor([fx, fy]) + tensor([cx, cy])) / tensor([width - 1, height - 1]) * 2 - 1
        samples = F.grid_sample(clear_images, grid, mode='bilinear', padding_mode='border', align_corners=True)
        estimate = samples.mean(2).permute(0, 2, 1).clamp_min(1e-8).pow(1 / 2.2)
        return (estimate - target[None]).square().mean(dim=(1, 2))

    for _ in range(135):
        optimizer.zero_grad(set_to_none=True)
        loss = squared_error(param * scale)
        (loss.sum() + 1e-6 * param.square().sum()).backward()
        optimizer.step()
    with torch.no_grad():
        losses = squared_error(param * scale)
        best = int(losses.argmin())
        return (param[best] * scale).cpu().numpy(), [-10 * np.log10(float(e)) for e in (base, losses[best])]


if __name__ == '__main__':
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / 'sequence.json').read_text())
    scale_alignment = manifest['held_out_pose_alignment']['scale']
    global_rotation = np.asarray(manifest['held_out_pose_alignment']['rotation'])
    _, truth, _, _, _, tests = official_split(Path('data/deblurnerf/blurpool'))
    evidence = []
    with ZipFile(ARCHIVE) as archive:
        for frame in manifest['frames']:
            j = frame['dataset_index']
            if frame['split'] == 'test':
                assert j in tests
                continue
            assert j not in tests
            name = f'bad-nerf-gtK-colmap-nvs/blurpool/images_test/{j:03d}.png'
            bgr = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
            clean = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            blur = rgb_image(Path(frame['rgb']))
            d = cv2.imread(str(DEPTH / f'depth_{j:02d}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32)
            depths = d / 1000 * (6.5464607354835085 / scale_alignment)
            raw_from_nominal = np.array(frame['c2w'])[:3, :3].T @ global_rotation.T @ truth[j, :3, :3]
            old = np.r_[frame['velocity'], frame['angular']] * .020
            sweep, scores = estimate(clean, blur, depths, manifest['intrinsics'], old, j)
            frame['velocity'] = (raw_from_nominal @ sweep[:3] / .020).tolist()
            frame['angular'] = (raw_from_nominal @ sweep[3:] / .020).tolist()
            frame['landmarks'] = str((ROOT / frame['landmarks']).resolve())
            evidence.append({'dataset_index': j, 'clear_predictor_psnr': scores[0],
                             'blur_model_psnr': scores[1], 'camera_sweep': sweep.tolist(),
                             'previous_camera_sweep': old.tolist()})
            print(j, np.round(scores, 2), np.round(sweep, 4), flush=True)
    manifest['source'] += ', privileged initialization using sharp training counterparts'
    manifest['exposure_protocol']['motion_initialization'] = 'paired_clean_training_control'
    (OUTPUT / 'sequence.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (OUTPUT / 'sweep_audit.json').write_text(json.dumps(evidence, indent=2) + '\n')
