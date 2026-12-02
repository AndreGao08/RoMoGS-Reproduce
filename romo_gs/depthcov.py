"""Online DepthCov queries at requested image pixels, using tracker landmarks."""
from collections import deque
from functools import wraps

import torch
from torch.nn import functional as F


def project_depth_anchors(world_xyz, world_to_camera, intrinsics, height, width):
    local = world_xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    screen = local @ intrinsics.T
    depth = local[:, 2]
    pixels = screen[:, :2] / depth.clamp_min(.03)[:, None]
    visible = (torch.isfinite(pixels).all(1) & (depth > .03) & (depth < 60)
               & (pixels >= 0).all(1) & (pixels[:, 0] < width) & (pixels[:, 1] < height))
    return depth[visible], pixels[visible]


def fill_depth_anchor_cells(depth, points, old_depth, old_points, image_size, cell_size, limit=500):
    """Add recent anchors in unoccupied image cells within the original query budget."""
    spare = limit - len(points)
    if spare <= 0 or len(old_points) == 0:
        return depth, points
    height, width = image_size
    cell_width, cell_height = cell_size
    columns = (width + cell_width - 1) // cell_width
    rows = (height + cell_height - 1) // cell_height
    sizes = points.new_tensor((cell_width, cell_height))

    def cells(xy):
        x, y = torch.div(xy, sizes, rounding_mode="floor").to(torch.long).unbind(1)
        return y * columns + x

    count = len(old_points)
    first = torch.full((rows * columns,), count, dtype=torch.long, device=points.device)
    candidates = torch.arange(count, device=points.device)
    first.scatter_reduce_(0, cells(old_points), candidates, "amin", include_self=True)
    first[cells(points)] = count
    chosen = first[first < count]
    if len(chosen) > spare:
        sampled = torch.linspace(0, len(chosen) - 1, spare, device=points.device)
        chosen = chosen[sampled.round().long()]
    return torch.cat((depth, old_depth[chosen])), torch.cat((points, old_points[chosen]))


def reproject_depth_anchors(depths, pixels, raw_pose, pose, intrinsics, height, width):
    """Transfer the selected tracker depths to the camera used for dense insertion."""
    homogeneous = torch.cat((pixels, torch.ones_like(depths[:, None])), dim=1)
    rays = torch.linalg.solve_ex(intrinsics, homogeneous.T).result.T
    camera_points = rays * depths[:, None]
    world_points = (camera_points - raw_pose[:3, 3]) @ raw_pose[:3, :3]
    return project_depth_anchors(world_points, pose, intrinsics, height, width)



def modp_depthcov_boundary(query, coordinates, *, audit=None):
    """Adapt MODP's raster-center coordinates only at the estimator call.

    History reprojection, camera intrinsics and Gaussian backprojection use
    MODP coordinates. DepthCov normalizes integer-centered image indices.
    """
    if coordinates not in ("pixel-index", "legacy"):
        raise ValueError(f"Unknown MODP DepthCov coordinate mode {coordinates}")
    if coordinates == "legacy" and audit is None:
        return query

    @wraps(query)
    def query_modp(image, depths, anchors, pixels):
        sent_anchors, sent_pixels = (anchors - .5, pixels - .5) if coordinates == "pixel-index" else (anchors, pixels)
        size = tuple(image.shape[:2])
        if audit is not None and size not in audit:
            audit[size] = dict(
                height=size[0], width=size[1], anchors_count=len(anchors), query_count=len(pixels),
                modp_anchors_xy=anchors[:8].detach().cpu().tolist(),
                modp_query_xy=pixels[:8].detach().cpu().tolist(),
                estimator_anchors_xy=sent_anchors[:8].detach().cpu().tolist(),
                estimator_query_xy=sent_pixels[:8].detach().cpu().tolist(),
            )
        return query(image, depths, sent_anchors, sent_pixels)

    return query_modp

def use_modp_depth_history(model, frames, *, refined=False):
    """Condition DepthCov on current and optional past anchors in the selected camera."""
    past = deque(maxlen=frames - 1)
    current_view = None
    queries = []
    add = model.add_new_gaussians
    query = model.depth_cov_estimator.query_tensor

    @wraps(add)
    def add_with_history(camera, create_new_group=False, render_pkg=None, level=0, **kwargs):
        nonlocal current_view
        current_view = (camera, level)
        try:
            result = add(camera, create_new_group=create_new_group, render_pkg=render_pkg, level=level,
                         **kwargs)
        finally:
            current_view = None
        if past.maxlen:
            world_points = camera.get_pts()
            if world_points is not None and len(world_points):
                pose = camera.get_raw_pose()
                past.append((int(camera.cam_idx), torch.as_tensor(world_points, device=pose.device, dtype=pose.dtype)))
        return result

    @torch.no_grad()
    def query_with_history(image, depths, points, pixels):
        if current_view is not None:
            camera, level = current_view
            height, width = image.shape[:2]
            raw_pose = camera.get_raw_pose()
            pose = camera.get_pose() if refined else raw_pose
            intrinsics = camera.get_int_mat(level)
            input_anchors = len(points)
            if refined:
                depths, points = reproject_depth_anchors(depths, points, raw_pose, pose, intrinsics, height, width)
            current_anchors = len(points)
            if past:
                world = torch.cat([world for _, world in reversed(past)]).to(points.device)
                old_depth, old_pixels = project_depth_anchors(world, pose, intrinsics, height, width)
                cell_size = (max(1, round(8 * camera.get_width_ratio(level))),
                             max(1, round(8 * camera.get_height_ratio(level))))
                depths, points = fill_depth_anchor_cells(
                    depths, points, old_depth, old_pixels, (height, width), cell_size,
                )
            row = dict(index=int(camera.cam_idx), sources=[i for i, _ in past],
                       current_anchors=current_anchors, history_anchors=len(points) - current_anchors)
            if refined:
                row.update(input_anchors=input_anchors, anchor_pose="refined", level=level)
            queries.append(row)
            if refined and len(points) == 0:
                return pixels.new_zeros(len(pixels)), pixels.new_zeros(len(pixels), dtype=torch.bool)
        return query(image, depths, points, pixels)

    model.add_new_gaussians = add_with_history
    model.depth_cov_estimator.query_tensor = query_with_history
    return queries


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


class OnlineDepthCov:
    def __init__(self, model, device, confidence, history_frames=1, preserve_aspect=False):
        from depth_cov.depth_cov_estimator import DepthCovEstimator

        self.model = DepthCovEstimator(dict(level=-1, model_path=str(model), device=str(device),
                                             std_valid_threshold=confidence))
        self.random = torch.Generator(device=device).manual_seed(91)
        self.anchors = deque(maxlen=history_frames)
        self.preserve_aspect = preserve_aspect

    def query_preserving_aspect(self, image, depths, points, pixels):
        return query_preserving_aspect(self.model, image, depths, points, pixels)

    @torch.no_grad()
    def query(self, observation, camera, x, y):
        landmarks = observation.landmarks
        empty = x.new_zeros(x.shape, dtype=observation.rgb.dtype)
        if landmarks is not None:
            self.anchors.append(landmarks[:, :3])
        if not self.anchors:
            return empty
        all_points = torch.cat(tuple(reversed(self.anchors)))
        first_count = len(landmarks) if landmarks is not None else 0
        current = torch.arange(len(all_points), device=all_points.device) < first_count
        cam_points = (all_points - camera.center) @ camera.rotation
        z = cam_points[:, 2]
        fx, fy, cx, cy = camera.intrinsics
        xy = (cam_points[:, :2] / z.clamp_min(0.03)[:, None]) * torch.stack((fx, fy)) + torch.stack((cx, cy))
        eligible = ((z > 0.03) & (z < 60) & (xy[:, 0] >= 0) & (xy[:, 0] < camera.width)
                    & (xy[:, 1] >= 0) & (xy[:, 1] < camera.height))
        xy, z, current = xy[eligible], z[eligible], current[eligible]
        if self.anchors.maxlen > 1 and len(z):
            # Past landmarks can support poorly observed parts of the new view.
            # Nearby current measurements take priority over reprojected points.
            stride = (camera.width + 7) // 8
            bin_xy = xy.div(8).floor().long()
            cells = bin_xy[:, 1] * stride + bin_xy[:, 0]
            cell_count = stride * ((camera.height + 7) // 8)
            front = z.new_full((cell_count,), torch.inf)
            front.scatter_reduce_(0, cells[current], z[current], "amin", include_self=True)
            valid = current | (z - front[cells] < 0.15 * z)
            xy, z, cells = xy[valid], z[valid], cells[valid]
            order = torch.arange(len(z), device=z.device)
            first = torch.full((cell_count,), len(z), device=z.device, dtype=torch.long)
            first.scatter_reduce_(0, cells, order, "amin", include_self=True)
            chosen = (first < len(z)).nonzero().flatten()
            if len(chosen) >= 8:
                xy, z = xy[first[chosen]], z[first[chosen]]
        if len(z) < 8:
            return empty
        if len(z) > 500:
            selected = torch.randperm(len(z), device=z.device, generator=self.random)[:500]
            xy, z = xy[selected], z[selected]
        query_xy = torch.stack((x, y), dim=-1).float()
        query = self.query_preserving_aspect if self.preserve_aspect else self.model.query_tensor
        prediction, confidence = query(observation.rgb, z, xy, query_xy)
        valid = confidence & torch.isfinite(prediction) & (prediction > 0.03) & (prediction < 60)
        return torch.where(valid, prediction, 0)
