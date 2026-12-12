"""Camera-to-world OpenCV poses and the motion projection of Sec. 3.1."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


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


def _rodrigues(vector, a, b):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    skew = skew.reshape(*vector.shape[:-1], 3, 3)
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return identity + a[..., None] * skew + b[..., None] * (skew @ skew)


def so3_exp(vector):
    theta_sq = vector.square().sum(-1, keepdim=True)
    theta = theta_sq.clamp_min(1e-12).sqrt()
    a = torch.where(theta_sq < 1e-6, 1 - theta_sq / 6, torch.sin(theta) / theta)
    b = torch.where(theta_sq < 1e-6, 0.5 - theta_sq / 24, 2 * (theta / 2).sin().square() / theta.square())
    return _rodrigues(vector, a, b)


def se3_exp(twist):
    """SE(3) exponential for body translation followed by rotation coordinates."""
    v, w = twist.split(3, dim=-1)
    t2 = w.square().sum(-1, keepdim=True)
    t = t2.clamp_min(1e-12).sqrt()
    a = torch.sinc(t / torch.pi)
    b = 0.5 * torch.sinc(t / (2 * torch.pi)).square()
    c = torch.where(t2 < 0.01, 1 / 6 - t2 / 120 + t2.square() / 5040, (t - t.sin()) / t.pow(3))
    cross = torch.linalg.cross(w, v)
    return _rodrigues(w, a, b), v + b * cross + c * torch.linalg.cross(w, cross)


def basis_from_quaternion(rotation, scale):
    q = F.normalize(rotation, dim=-1)
    w, x, y, z = q.unbind(-1)
    u = q[..., 1:]
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    identity = torch.eye(3, device=q.device, dtype=q.dtype)
    matrix = ((w.square() - u.square().sum(-1))[:, None, None] * identity
              + 2 * u[..., None] * u[:, None, :] + 2 * w[:, None, None] * skew)
    return matrix * scale[:, None, :]


def sh0_rgb(coefficients):
    return (coefficients * SH0 + 0.5).clamp_min(0)


def eval_sh(degree, sh_coeffs, dirs):
    """3DGS real SH, ordered by band then m, with RGB in the last axis."""
    if degree not in (0, 1, 2, 3) or sh_coeffs.shape[-2] < (degree + 1) ** 2:
        raise ValueError("Expected degree 0..3 and enough SH coefficients")
    if degree == 0:
        return sh0_rgb(sh_coeffs[..., 0, :])
    x, y, z = dirs.unbind(-1)
    c1 = 0.4886025119029199
    basis = [-c1 * y, c1 * z, -c1 * x]
    if degree >= 2:
        xx, yy, zz = x.square(), y.square(), z.square()
        basis.extend([1.0925484305920792 * x*y, -1.0925484305920792 * y*z,
                      0.31539156525252005 * (2*zz - xx - yy), -1.0925484305920792 * x*z,
                      0.5462742152960396 * (xx - yy)])
    if degree == 3:
        basis.extend([-0.5900435899266435 * y * (3*xx - yy), 2.890611442640554 * x*y*z,
                      -0.4570457994644658 * y * (4*zz - xx - yy),
                      0.3731763325901154 * z * (2*zz - 3*xx - 3*yy),
                      -0.4570457994644658 * x * (4*zz - xx - yy),
                      1.445305721320277 * z * (xx - yy), -0.5900435899266435 * x * (xx - 3*yy)])
    value = (sh_coeffs[..., 1:(degree + 1)**2, :] * torch.stack(basis, -1)[..., None]).sum(-2)
    return (SH0 * sh_coeffs[..., 0, :] + value + 0.5).clamp_min(0)


def decode(theta, *, native_sh0=False, clamp_scales=True):
    """World mean, covariance transform, opacity and display color."""
    means, scale, rotation, opacity, color = theta.split((3, 3, 3, 1, 3), dim=-1)
    if clamp_scales:
        scale = scale.clamp(-9, 1)
    color = sh0_rgb(color) if native_sh0 else color.sigmoid()
    basis = so3_exp(rotation) * scale.exp().unsqueeze(-2)
    return means, basis, opacity.squeeze(-1).sigmoid(), color


def shutter_ellipse(cov, opacity, sweep):
    """Match mass and covariance of an ellipse swept uniformly along a chord."""
    x, b, y = cov.unbind(-1)
    u, v = sweep.unbind(-1)
    xx, xy, yy = x + u*u/12, b + u*v/12, y + v*v/12
    det = (xx*yy - xy*xy).clamp_min(1e-8)
    opacity = opacity * ((x*y - b*b).clamp_min(1e-8) / det).sqrt()
    conic = torch.stack((yy, -xy, xx), -1) / det[..., None]
    return torch.stack((xx, xy, yy), -1), conic, opacity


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
