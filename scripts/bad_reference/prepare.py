"""Convert the archived ETH3D RGB, ORB cameras, and landmarks for BAD-Gaussians."""

from argparse import ArgumentParser
from pathlib import Path
import json

import cv2
import numpy as np
from plyfile import PlyData, PlyElement


ARCHIVE = Path('runs/eth3d/camera-shake-1-bright-track-data/sequence.json')
OUT = Path('runs/validation/eth3d-bad-gaussians-reference')
DATASET = OUT/'orb-seeded-data'
CV_TO_GL = np.diag([1.,-1.,-1.,1.])


def export_splats(samples, path):
    points = np.concatenate(samples)
    assert np.isfinite(points).all() and np.all((points[:,3:6]>=0)&(points[:,3:6]<=1))
    _, groups = np.unique(np.floor(points[:,:3]/.012).astype(np.int64), axis=0,return_inverse=True)
    counts = np.bincount(groups)
    means = np.column_stack([np.bincount(groups,weights=axis)/counts for axis in points[:,:6].T])
    dtype = [('x','f4'),('y','f4'),('z','f4'),('red','u1'),('green','u1'),('blue','u1')]
    vertices = np.empty(len(means),dtype=dtype)
    for name,column in zip(vertices.dtype.names[:3],means[:,:3].T):
        vertices[name] = column
    for name,column in zip(vertices.dtype.names[3:],means[:,3:].T):
        vertices[name] = np.round(column*255).astype(np.uint8)
    PlyData([PlyElement.describe(vertices,'vertex')],text=False).write(path)
    assert len(PlyData.read(path)['vertex']) == len(vertices)
    return len(points),len(vertices)


def prepare(dataset):
    document = json.loads(ARCHIVE.read_text())
    rows = document['frames']
    assert len(rows)==218 and all(row['split']=='train' for row in rows)
    data_root = dataset.resolve()
    image_dir = data_root/'images'
    image_dir.mkdir(parents=True,exist_ok=False)
    dimensions = None
    frames,samples = [],[]
    for record in rows:
        rgb = Path(record['rgb']).resolve(strict=True)
        image = cv2.imread(str(rgb))
        if image is None:
            raise OSError(f'Cannot decode {rgb}')
        shape = image.shape[:2]
        if dimensions is None:
            dimensions = shape
        assert shape==dimensions
        stem = f"{record['dataset_index']:06}"
        target = image_dir/f'{stem}.png'
        target.symlink_to(rgb)
        c2w = np.asarray(record['c2w'])
        gl = c2w @ CV_TO_GL
        np.testing.assert_array_equal(gl@CV_TO_GL,c2w)
        points = np.load(ARCHIVE.parent/record['landmarks'])
        samples.append(points)
        frames.append({'file_path':f'images/{target.name}','transform_matrix':gl.tolist()})
    fx,fy,cx,cy = document['intrinsics']
    height,width = dimensions
    total,initial = export_splats(samples,data_root/'sparse.ply')
    metadata = {'camera_model':'OPENCV','fl_x':fx,'fl_y':fy,'cx':cx,'cy':cy,'w':width,'h':height,
                'k1':0,'k2':0,'p1':0,'p2':0,'ply_file_path':'sparse.ply','frames':frames}
    (data_root/'transforms.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    archive_ids = [row['dataset_index'] for row in rows]
    details = {'source_manifest':str(ARCHIVE.resolve()),'rgb_dimensions_wh':[width,height],
               'training_dataset_indices':archive_ids,'video_capture_rate':1/np.median(np.diff([row['timestamp'] for row in rows])),
               'seed_landmark_observations':total,'seed_vertices_after_voxel_merge':initial,'landmark_voxel_size':.012,
               'uses_motion_capture':False,'uses_paper_images':False}
    (data_root/'source.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    print(f'{len(frames)} RGB views at {width}×{height}, {initial:,} sparse seed points from {total:,} observations')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=DATASET)
    prepare(cli.parse_args().output)
