"""Export the released BAD-Gaussians model's sharp mid-exposure images and poses."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np
import torch

from .prepare import DATASET, OUT
from .train import build_config


def load_cameras(camera_poses, data_path, dataset_indices):
    document = json.loads(camera_poses.read_text())
    if Path(document['data']).resolve() != data_path.resolve():
        raise ValueError('The external poses must be registered to the same ETH3D input')
    poses = {row['dataset_index']:np.asarray(row['c2w_opencv_in_archived_orb_world'])
             for row in document['renders']}
    if len(poses) != len(document['renders']):
        raise ValueError('The external pose file contains duplicate frame IDs')
    if not set(dataset_indices) <= poses.keys():
        raise ValueError('The external pose file must contain every frame being exported')
    for index, pose in poses.items():
        if pose.shape != (4,4) or not np.isfinite(pose).all() or not np.allclose(pose[3],[0,0,0,1]):
            raise ValueError(f'Invalid camera-to-world matrix for frame {index}')
    return poses


def original_pose(camera, source):
    matrix = torch.eye(4,dtype=torch.float32)
    matrix[:3] = source.transform_poses_to_original_space(camera.camera_to_worlds[:,:3].cpu(),'opencv')[0]
    return matrix.numpy()


@torch.no_grad()
def export(checkpoint, out, restrict, data_path, use_initial_poses, camera_poses):
    cfg = build_config(data_path,'export',30001,0,None)
    checkpoint = checkpoint.resolve(strict=True)
    if not checkpoint.is_relative_to((OUT/'training').resolve()):
        raise ValueError('Expected a checkpoint created by the local BAD-Gaussians trainer')
    # The released trainer writes the PyPose LieTensor type in its state.
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    step = int(state['step'])
    pipeline = cfg.pipeline.setup(device='cuda',test_mode='test',world_size=1,local_rank=0)
    pipeline.load_pipeline(state['pipeline'],step)
    pipeline.eval()
    dataset = pipeline.datamanager.train_dataset
    data_info = json.loads((data_path/'source.json').read_text())
    frames = json.loads(Path(data_info['source_manifest']).read_text())['frames']
    assert len(dataset) == len(frames) == len(data_info['training_dataset_indices'])
    if restrict is not None and not set(restrict) <= set(data_info['training_dataset_indices']):
        raise ValueError('The requested IDs must be in the local ETH3D input manifest')
    external = load_cameras(camera_poses,data_path,restrict or data_info['training_dataset_indices']) if camera_poses else None
    out.mkdir(parents=True,exist_ok=False)
    source = pipeline.datamanager.train_dataparser_outputs
    result = []
    for i,(dataset_index, image) in enumerate(zip(data_info['training_dataset_indices'],dataset.image_filenames,strict=True)):
        assert int(image.stem) == dataset_index == frames[i]['dataset_index']
        if restrict is not None and dataset_index not in restrict:
            continue
        camera = dataset.cameras[i:i+1].to('cuda')
        nominal = camera.camera_to_worlds.cpu()
        transferred = source.transform_poses_to_original_space(nominal,'opencv')[0]
        np.testing.assert_allclose(transferred.numpy(),np.asarray(frames[i]['c2w'])[:3],rtol=0,atol=3e-6)
        if external is not None:
            gl = torch.as_tensor(external[dataset_index],dtype=nominal.dtype).clone()
            gl[:3,1:3] *= -1
            registered = source.dataparser_transform @ gl
            registered[:,3] *= source.dataparser_scale
            camera.camera_to_worlds = registered[None].to('cuda')
        camera.metadata = None if use_initial_poses or external is not None else {'cam_idx':i}
        adjusted, = pipeline.model.camera_optimizer.apply_to_camera(camera,'mid')
        original = original_pose(adjusted,source)
        if external is not None:
            np.testing.assert_allclose(original,external[dataset_index],rtol=0,atol=3e-6)
        render = pipeline.model.get_outputs_for_camera(camera,mode='mid')['rgb']
        width,height = data_info['rgb_dimensions_wh']
        assert render.shape == (height,width,3) and bool(torch.isfinite(render).all())
        rgb = (render.detach().clamp(0,1)*255).round().byte().cpu().numpy()
        assert cv2.imwrite(str(out/f'{dataset_index:06d}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        record = {'dataset_index':dataset_index,'rgb':f'{dataset_index:06d}.png',
                  'c2w_opencv_in_archived_orb_world':original.tolist()}
        if camera.metadata is not None:
            endpoints = {}
            for name in ('start','end'):
                endpoint, = pipeline.model.camera_optimizer.apply_to_camera(camera,name)
                endpoints[name] = original_pose(endpoint,source).tolist()
            record['shutter_endpoints_c2w_opencv'] = endpoints
        result.append(record)
    assert result and (restrict is None or set(restrict)=={row['dataset_index'] for row in result})
    sampling = 'initial' if use_initial_poses else 'mid'
    if external is not None:
        sampling = 'external'
    (out/'references.json').write_text(json.dumps({'checkpoint':str(checkpoint.resolve(strict=True)),
          'iteration':step,'gaussians':int(pipeline.model.num_points),'renders':result,
          'data':str(data_path.resolve()),'pose_sampling':sampling,
          'camera_pose_file':str(camera_poses.resolve()) if camera_poses else None},
          indent=2,allow_nan=False)+'\n')
    print(f'Exported {len(result)} {sampling} renders at BAD-Gaussians step {step}.',flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--data',type=Path,default=DATASET)
    cli.add_argument('--frame',type=int,action='append')
    pose_options = cli.add_mutually_exclusive_group()
    pose_options.add_argument('--use-initial-poses',action='store_true')
    pose_options.add_argument('--camera-poses',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(4)
    export(args.checkpoint,args.output,args.frame,args.data,args.use_initial_poses,args.camera_poses)
