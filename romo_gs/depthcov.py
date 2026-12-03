"""DepthCov interpolation for depth-based Gaussian initialization."""
from functools import wraps

import torch
from torch.nn import functional as F


def modp_depthcov_boundary(query):
    """Convert MODP raster centers to DepthCov pixel indices at the query boundary."""
    @wraps(query)
    def query_modp(image, depths, anchors, pixels):
        return query(image, depths, anchors - 0.5, pixels - 0.5)

    return query_modp


@torch.no_grad()
def query_preserving_aspect(estimator, image, depths, points, pixels):
    size = image.shape[:2]
    # DepthCov's encoder needs multiples of 32 in height-width order.
    encoder_size = tuple(max(32, dimension // 32 * 32) for dimension in size)
    rgb = image.to(estimator.device).permute(2, 0, 1).unsqueeze(0)
    rgb = F.interpolate(rgb, size=encoder_size, mode="bilinear", align_corners=True)
    covariances = estimator.model(rgb)
    level = estimator.level
    covariances[level] = F.interpolate(covariances[level], size=size, mode="bilinear", align_corners=True)
    train_coords = estimator.norm_coords(points.to(estimator.device).flip(-1), size).float().unsqueeze(0)
    test_coords = estimator.norm_coords(pixels.to(estimator.device).flip(-1), size).float().unsqueeze(0)
    log_depth = depths.to(estimator.device).log().view(1, -1, 1)
    prediction, variance = estimator.model.est_sparse_depth(
        covariances, train_coords, log_depth, log_depth.mean(), test_coords, level=level,
    )
    return prediction[0, 0].exp(), variance[0, 0].sqrt() < estimator.std_valid_threshold
