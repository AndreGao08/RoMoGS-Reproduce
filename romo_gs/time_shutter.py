"""Time-only rate field shared by live mapping and its offline refinement."""
import torch
from torch import nn

from .mapping_io import write_json
from .ode import ODEConfig, make_time_field


class TimeShutter(nn.Module):
    """The first six code entries supply a constant rate, initialized from image detail.

    The MLP learns the residual rate as a function of normalized time and the
    same code. The midpoint belongs to the camera, never to the network.
    """
    def __init__(self):
        super().__init__()
        self.field = make_time_field(ODEConfig())
        self.register_buffer("times", torch.linspace(0, 1, 9)[:, None], persistent=False)

        # Four Simpson integrals anchored at exposure midpoint, evaluated as
        # one fixed matrix product for all six components of the twist.
        weights = torch.zeros(4, 9)
        for i in range(4):
            weights[i, 2*i:2*i+3] = torch.tensor([1., 4., 1.]) / 24
        a, b, c, d = weights
        integral = torch.stack((-(a+b), -b, torch.zeros_like(b), c, c+d))
        self.register_buffer("integral", integral, persistent=False)

    def residual(self, code):
        time = self.times.expand(*code.shape[:-1], 9, 1)
        inputs = torch.cat((time, code.unsqueeze(-2).expand(*code.shape[:-1], 9, -1)), -1)
        return self.integral @ self.field(inputs)

    def forward(self, code):
        return (self.times[::2] - .5) * code[..., None, :6] + self.residual(code)

    def save(self, dest):
        torch.save(self.state_dict(), dest / "time_field.pt")

    @classmethod
    def load(cls, source, device):
        shutter = cls().to(device)
        shutter.load_state_dict(torch.load(source / "time_field.pt", map_location=device, weights_only=True))
        return shutter

    @torch.no_grad()
    def save_motion(self, dest, codes, exposures):
        """Export a linear prior and residual nodes separately, so replay applies each once."""
        self.save(dest)
        code = torch.stack(list(codes.values()))
        residual = self.residual(code)
        rows = []
        for i, c, nodes in zip(codes, code, residual, strict=True):
            exposure = exposures[i]
            linear, angular = (c[:6] / exposure).chunk(2)
            rows.append(dict(dataset_index=i, velocity=linear.tolist(), angular=angular.tolist(),
                             exposure_seconds=exposure, node_times=[0., .25, .5, .75, 1.],
                             residual_body_twists=nodes.tolist(), condition_code=c.tolist()))
        write_json(dest / "camera_motion.json", rows)


def exposure_moments(pixels, valid, z, cov):
    """Collapse four equal linear intervals to a single online ellipse.

    Total covariance = mean projected covariance + within-segment motion +
    variance of the segment centers. Clip at the near plane per interval.
    """
    from .geometry import opacity_compensation
    keep = valid[:, :-1] & valid[:, 1:]
    n = keep.sum(1, keepdim=True, dtype=z.dtype)
    weight = keep / n.clamp_min(1)
    left, right = pixels[:, :-1], pixels[:, 1:]
    mid = (left + right) * .5
    xy = (weight[..., None] * mid).sum(1)
    a, b = z[:, :-1].clamp_min(.02), z[:, 1:].clamp_min(.02)
    depth = ((a + b) * weight).sum(1) * .5
    base = torch.lerp(cov[:, :-1], cov[:, 1:], (b / (a+b))[..., None])
    base = (weight[..., None]*base).sum(1)

    def outer(v):
        x, y = v.unbind(-1)
        return torch.stack((x*x, x*y, y*y), -1)

    motion = outer(mid - xy[:, None]) + outer(right-left)/12
    spread = base + (weight[..., None]*motion).sum(1)
    x, b, y = spread.unbind(-1)
    det = (x*y-b*b).clamp_min(1e-8)
    conic = torch.stack((y, -b, x), -1) / det[:, None]
    xx, xy0, yy = base.unbind(-1)
    gain = opacity_compensation(base) * ((xx*yy-xy0*xy0).clamp_min(1e-8) / det).sqrt()
    return xy, depth, spread, conic, gain * (n[:, 0] / 4)


def temporal_moments(p, valid, z, cov):
    """Expand the online record at the four sample times for the CPU diagnostic."""
    center, depth, spread, _, gain = exposure_moments(p, valid, z, cov)
    velocity = .625*(p[:, 4]-p[:, 0]) + .75*(p[:, 3]-p[:, 1])
    velocity = torch.where(valid.all(1, keepdim=True), velocity, 0.)
    times = center.new_tensor([-3, -1, 1, 3]) / 8
    centers = center[:, None] + velocity[:, None]*times[:, None]
    u, v = velocity.T
    # The CUDA kernel accumulates residual moments directly. Evaluate
    # the equivalent subtraction in double precision in this diagnostic.
    shape = spread - (5/64) * torch.stack((u*u, u*v, v*v), 1)
    x, b, y = shape.T
    det = (x*y-b*b).clamp_min(1e-8)
    conic = torch.stack((y, -b, x), 1) / det[:, None]
    xx, xy, yy = spread.T
    gain = gain * ((xx*yy-xy*xy).clamp_min(1e-8) / det).sqrt()
    return centers, depth[:, None].expand(-1, 4), shape[:, None], conic[:, None], gain[:, None]


def temporal_slope(pixels, valid, conic):
    """Least-squares predictor of the signed shutter half from a pixel offset.

    With equal half weights, Cov(pixel, sign(time)) is half the difference
    of the two half centroids. Fall back to the pooled ellipse for clipped paths.
    """
    delta = ((pixels[:, 4] - pixels[:, 0]) + 2 * (pixels[:, 3] - pixels[:, 1])) * .125
    x, y = delta.unbind(1)
    xx, xy, yy = conic.unbind(1)
    h = torch.stack((xx*x + xy*y, xy*x + yy*y), -1)
    return torch.where(valid.all(1, keepdim=True), h, 0.)
