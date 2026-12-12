"""Gaussian map optimization shared by the two offline trainers."""
import math

import torch

from .geometry import basis_from_quaternion


def scene_optimizer(splats, extent):
    rates = dict(means=1.6e-4 * extent, sh0=.0025, sh_rest=.000125, opacities=.05, scales=.005, quats=.001)
    return torch.optim.Adam([dict(name=k, params=[splats[k]], lr=v) for k, v in rates.items()], eps=1e-15)


def ndc_position_gradient(pixel_grads, width, height):
    """Gradient norm for a common NDC displacement of all five shutter nodes."""
    factor = pixel_grads.new_tensor((0.5 * width, 0.5 * height))
    return (pixel_grads.sum(dim=1) * factor).norm(dim=-1)


@torch.no_grad()
def density_control(splats, optimizer, avg_grad, extent, threshold, cap, prune_large):
    scale = splats["scales"].amax(dim=1).exp()
    opacity = splats["opacities"].sigmoid()
    prune = opacity < .005
    if prune_large:
        prune |= scale > .1 * extent
    if prune.all():
        prune[opacity.argmax()] = False
    candidates = torch.where(~prune & (avg_grad >= threshold))[0]
    budget = cap - int((~prune).sum())
    if len(candidates) > budget:
        candidates = candidates[avg_grad[candidates].topk(budget).indices]
    large = scale[candidates] > .01 * extent
    split, clone = candidates[large], candidates[~large]
    stats = dict(cloned=len(clone), split=len(split), pruned=int(prune.sum()),
                 max_avg_grad=float(avg_grad.max()))
    if not (len(candidates) or stats["pruned"]):
        return stats
    keep = ~prune
    keep[split] = False
    parents = torch.cat([clone, split.repeat_interleave(2)])
    children = {k: p[parents] for k, p in splats.items()}
    if len(split):
        daughters = slice(len(clone), None)
        bases = basis_from_quaternion(children["quats"][daughters], children["scales"][daughters].exp())
        noise = torch.randn_like(children["means"][daughters])
        children["means"][daughters] += (bases @ noise[..., None]).squeeze(-1)
        children["scales"][daughters] -= math.log(1.6)
    for group in optimizer.param_groups:
        key = group["name"]
        old = splats[key]
        new = torch.nn.Parameter(torch.cat((old[keep], children[key])))
        state = optimizer.state.pop(old, {})
        for name in ("exp_avg", "exp_avg_sq"):
            if name in state:
                state[name] = torch.cat([state[name][keep], torch.zeros_like(children[key])])
        splats[key] = new
        group["params"] = [new]
        if state:
            optimizer.state[new] = state
    return stats
