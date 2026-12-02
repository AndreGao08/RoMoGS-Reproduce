"""Locate the two Table 5 figure references and recover their vector crop rectangles."""

import base64
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from run_eth3d_sampled_lm import OUT


FIG = Path(__file__).resolve().parent / 'paper-figure6'
RGB = sorted(Path('data/eth3d/camera_shake_1/rgb').glob('*.png'))
LINK = '{http://www.w3.org/1999/xlink}href'


def tag(name):
    return '{http://www.w3.org/2000/svg}' + name


def numbers(value):
    return np.asarray([float(s) for s in re.findall(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', value)])


def matrix(value):
    a, b, c, d, x, y = numbers(value)
    return np.array([[a,c,x],[b,d,y],[0,0,1]])


def extract():
    page = ET.parse(FIG / 'layout.svg').getroot()
    rasters = {item.attrib['id']: item for item in page.iter(tag('image'))}
    placed = {item.attrib[LINK][1:]: matrix(item.attrib['transform']) for item in page.iter(tag('use'))
              if item.attrib.get(LINK, '').startswith('#image')}
    red = [item for item in page.iter(tag('path'))
           if 'stroke:rgb(92.939758%,10.978699%,14.118958%)' in item.attrib.get('style', '')]
    assert len(red) == 2
    panels = [('image5', ('image20','image17','image14','image11')),
              ('image8', ('image32','image29','image26','image23'))]
    labels = ('sharp','samples5','samples10','analytic')
    rows = []
    for i, ((ref, outputs), path) in enumerate(zip(panels, red), start=1):
        flat = numbers(path.attrib['d']).reshape(-1, 2)
        transformed = np.column_stack([flat, np.ones(len(flat))]) @ matrix(path.attrib['transform']).T
        uv = transformed @ np.linalg.inv(placed[ref]).T
        bounds = [*uv[:, :2].min(axis=0), *uv[:, :2].max(axis=0)]
        assert 307 < bounds[2] - bounds[0] < 310 and 190 < bounds[3] - bounds[1] < 193
        images = {'reference': ref, **dict(zip(labels,outputs))}
        for label, image in images.items():
            svg = rasters[image]
            encoded = svg.attrib[LINK].split(',', 1)[1]
            arr = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
            assert arr.shape[:2] == ((456,736) if label == 'reference' else (192,310))
            assert cv2.imwrite(str(FIG / f'row{i}-{label}.png'), arr)
        rows.append({'row': i, 'reference_crop_xyxy': bounds})
    return rows


def gray(path):
    return cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (184,114), interpolation=cv2.INTER_AREA)


def geometry_checks(reference, candidates):
    """Independently check that a high-SSIM view matches the picture geometry."""
    sift = cv2.SIFT_create(nfeatures=1200)
    ref_points, ref_features = sift.detectAndCompute(reference, None)
    matcher = cv2.BFMatcher()
    results = []
    for index in candidates:
        source = cv2.imread(str(RGB[index]), cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(source, reference.shape[::-1], interpolation=cv2.INTER_LINEAR)
        pts, features = sift.detectAndCompute(image, None)
        if features is None or ref_features is None:
            results.append({'dataset_index': int(index), 'matches': 0, 'inliers': 0})
            continue
        pairs = matcher.knnMatch(features, ref_features, k=2)
        good = [a for a,b in pairs if a.distance < .75*b.distance]
        row = {'dataset_index': int(index), 'matches': len(good), 'inliers': 0}
        if len(good) >= 4:
            left = np.array([pts[m.queryIdx].pt for m in good])
            right = np.array([ref_points[m.trainIdx].pt for m in good])
            fit, mask = cv2.estimateAffinePartial2D(left, right, method=cv2.RANSAC, ransacReprojThreshold=3)
            if fit is not None:
                row['inliers'] = int(mask.sum())
                row['similarity'] = fit.tolist()
        results.append(row)
    return results


def main():
    cv2.setNumThreads(2)
    rows = extract()
    raws = [gray(path) for path in RGB]
    for row in rows:
        path = FIG / f"row{row['row']}-reference.png"
        ref = gray(path)
        scores = [structural_similarity(img, ref, data_range=255) for img in raws]
        best = np.argsort(scores)[-5:][::-1]
        row['nearest_raw_frames'] = [{'dataset_index': int(i), 'filename': RGB[i].name,
                                      'grayscale_ssim': float(scores[i])} for i in best]
        row['sift_similarity_diagnostic'] = geometry_checks(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), best)
    (OUT / 'figure6-reference-registration.json').write_text(json.dumps(rows, indent=2) + '\n')
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == '__main__':
    main()
