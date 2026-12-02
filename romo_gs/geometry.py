"""Camera-to-world OpenCV poses and the motion projection of Sec. 3.1."""
from dataclasses import dataclass

import torch


SH0 = 0.28209479177387814


@dataclass(frozen=True)
class Camera:
    intrinsics: torch.Tensor  # fx, fy, cx, cy in pixel-center coordinates
    rotation: torch.Tensor   # camera to world
    center: torch.Tensor
    velocity: torch.Tensor   # m/s in camera frame
    angular: torch.Tensor    # rad/s in camera frame
    exposure: float         # seconds
    height: int
    width: int
    antialias: bool = False


def so3_exp(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    skew = skew.reshape(*vector.shape[:-1], 3, 3)
    theta_sq = vector.square().sum(-1, keepdim=True)
    theta = theta_sq.clamp_min(1e-12).sqrt()
    a = torch.where(theta_sq < 1e-6, 1 - theta_sq / 6, torch.sin(theta) / theta)
    b = torch.where(theta_sq < 1e-6, 0.5 - theta_sq / 24, 2 * (theta / 2).sin().square() / theta.square())
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return identity + a[..., None] * skew + b[..., None] * (skew @ skew)


def sh0_rgb(coefficients):
    return (coefficients * SH0 + 0.5).clamp_min(0)


def decode(theta, *, native_sh0=False, clamp_scales=True):
    """World mean, covariance transform, opacity and display color."""
    means, scale, rotation, opacity, color = theta.split((3, 3, 3, 1, 3), dim=-1)
    if clamp_scales:
        scale = scale.clamp(-9, 1)
    color = sh0_rgb(color) if native_sh0 else color.sigmoid()
    basis = so3_exp(rotation) * scale.exp().unsqueeze(-2)
    return means, basis, opacity.squeeze(-1).sigmoid(), color


def opacity_compensation(cov):
    xx, xy, yy = cov.unbind(-1)
    regularized = (xx * yy - xy.square()).clamp_min(1e-8)
    original = (xx - 0.3) * (yy - 0.3) - xy.square()
    return (original / regularized).clamp_min(2.5e-5).sqrt()



def project(theta, camera, *, native_sh0=False, clamp_scales=True):
    return project_parameters(*decode(theta, native_sh0=native_sh0, clamp_scales=clamp_scales), camera)


def project_parameters(means, basis, opacity, color, camera):
    point = (means - camera.center) @ camera.rotation
    x, y, depth = point.unbind(-1)
    inv_z = depth.clamp_min(0.02).reciprocal()
    fx, fy, cx, cy = camera.intrinsics
    px, py = x * inv_z * fx, y * inv_z * fy
    center = torch.stack((px + cx, py + cy), -1)
    zero = torch.zeros_like(x)
    # Match gsplat's EWA covariance projection near the image boundary. The
    # coordinates use integer pixel centers here and half-integer centers in gsplat.
    cov_px = px.clamp(-cx - .5 - .15 * camera.width, 1.15 * camera.width - cx - .5)
    cov_py = py.clamp(-cy - .5 - .15 * camera.height, 1.15 * camera.height - cy - .5)
    cov_jacobian = torch.stack((fx * inv_z, zero, -cov_px * inv_z,
                                zero, fy * inv_z, -cov_py * inv_z), -1)
    projected_basis = cov_jacobian.reshape(*x.shape, 2, 3) @ camera.rotation.T @ basis
    cov = projected_basis @ projected_basis.transpose(-1, -2)
    cov = cov + 0.3 * torch.eye(2, device=means.device, dtype=means.dtype)
    xx, xy, yy = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    determinant = (xx * yy - xy.square()).clamp_min(1e-8)
    conic = torch.stack((yy, -xy, xx), -1) / determinant.unsqueeze(-1)
    angular = camera.angular.expand_as(point)
    body_motion = -(torch.linalg.cross(angular, point) + camera.velocity)
    # The velocity still differentiates the exact projected mean.
    dx, dy, dz = body_motion.unbind(-1)
    speed = torch.stack(((fx * dx - px * dz) * inv_z, (fy * dy - py * dz) * inv_z), -1)
    cov_packed = torch.stack((xx, xy, yy), -1)
    if camera.antialias:
        opacity = opacity * opacity_compensation(cov_packed)
    return center, conic, speed, depth, opacity, color, cov_packed
