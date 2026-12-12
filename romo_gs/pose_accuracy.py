"""Deblur-NeRF pose diagnostics using a robust Sim(3) fit on training cameras."""
import numpy as np
from scipy.spatial.transform import Rotation

from .protocol import TRAIN_IDS
from .sequence import project_camera_rotations


def llff_truth(path, count=34):
    return llff_cameras(np.load(path, allow_pickle=False), count)


def llff_cameras(rows, count):
    """Convert LLFF down/right/back camera axes to OpenCV right/down/forward."""
    raw = rows[:, :15].reshape(count, 3, 5)
    truth = np.tile(np.eye(4), (len(raw), 1, 1))
    truth[:, :3, :3] = project_camera_rotations(raw[:, :, [1, 0, 2]] * [1, 1, -1])
    truth[:, :3, 3] = raw[:, :, 3]
    return truth


def fit_training(estimate, truth):
    """Robust mean of relative orientations, followed by robust scale and translation."""
    relative = Rotation.from_matrix(truth[:, :3, :3] @ estimate[:, :3, :3].transpose(0, 2, 1))
    orientation = relative.mean()
    cutoff = max(.0015, 1.75 * np.median((orientation.inv() * relative).magnitude()))

    def weights(errors, threshold):
        return np.minimum(1., threshold / np.maximum(errors, 1e-7))

    for _ in range(8):
        orientation = relative.mean(weights=weights((orientation.inv() * relative).magnitude(), cutoff))
    rotation = orientation.as_matrix()
    x = estimate[:, :3, 3] @ rotation.T
    y = truth[:, :3, 3]
    w = np.full(len(x), 1 / len(x))
    for step in range(9):
        a, b = w @ x, w @ y
        xc, yc = x - a, y - b
        denominator = np.sum(w[:, None] * xc**2)
        if denominator <= 1e-12 or len(x) < 3:
            raise ValueError("Insufficient training camera baseline for Sim(3) alignment")
        scale = np.sum(w[:, None] * xc * yc) / denominator
        translation = b - scale * a
        errors = np.linalg.norm(scale * x + translation - y, axis=1)
        if step == 0:
            cutoff = max(1e-5, 1.75 * np.median(errors))
        w = weights(errors, cutoff)
        w /= w.sum()
    if scale <= 0:
        raise ValueError("Nonpositive Sim(3) scale")
    return scale, rotation, translation


def aligned_rmse(estimate, truth, ids, fit):
    scale, rotation, translation = fit
    target = truth[ids]
    residual = scale * estimate[:, :3, 3] @ rotation.T + translation - target[:, :3, 3]
    relative = (rotation @ estimate[:, :3, :3]).transpose(0, 2, 1) @ target[:, :3, :3]
    span = np.linalg.norm(np.ptp(truth[list(TRAIN_IDS), :3, 3], axis=0))
    center = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    angular = Rotation.from_matrix(relative).magnitude()
    return dict(center_rmse=center, center_span_percent=100 * center / span,
                rotation_rmse_deg=float(np.degrees(np.sqrt(np.mean(angular**2)))))
