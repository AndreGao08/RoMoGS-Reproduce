"""Apply one rigid map-coordinate motion to a batch of MODP Gaussians."""

import numpy as np
from scipy.spatial.transform import Rotation


def transport_gaussians(means, quaternions, transform):
    """Move means and WXYZ orientations; preserve the stored quaternion norms."""
    if np.array_equal(transform, np.eye(4)):
        return means.copy(), quaternions.copy()
    rotation = transform[:3, :3]
    moved_means = means @ rotation.T + transform[:3, 3]
    original = Rotation.from_quat(quaternions[:, [1, 2, 3, 0]])
    moved = (Rotation.from_matrix(rotation) * original).as_quat()[:, [3, 0, 1, 2]]
    # Keep the original hemisphere when the two representations are equivalent.
    moved = np.where((moved * quaternions).sum(axis=1, keepdims=True) < 0, -moved, moved)
    moved *= np.linalg.norm(quaternions.astype(np.float64), axis=1, keepdims=True)
    return moved_means.astype(means.dtype), moved.astype(quaternions.dtype)
