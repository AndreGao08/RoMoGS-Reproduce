"""Joint refinement of the exposure-midpoint camera rotation and center."""
from functools import partial

import torch

from .geometry import so3_exp


class CameraPoseOptimizer:
    """Optimize each active camera's rotation and world-space center."""

    def __init__(self, num_frames, config, *, orb_observations=None, orb_weight=0.):
        self.device = config["device"]
        self.lr = config["lr"]
        self.rot_lr = config.get("rot_lr", self.lr)
        self.weight_decay = config["weight_decay"]
        self.anchor_first = config.get("anchor_first", False)
        self.anchor_index = None
        self.offsets = [None] * num_frames
        self.optimizers = {}
        self.active = set()
        self.frozen_poses = {}
        self.orb_observations = orb_observations
        self.orb_weight = orb_weight
        self.orb_active_raw = {}

    def add_cam(self, camera):
        index = int(camera.cam_idx)
        if self.offsets[index] is None:
            if self.anchor_first and self.anchor_index is None:
                self.anchor_index = index
            trainable = index != self.anchor_index
            shift, angle = (torch.nn.Parameter(torch.zeros(3, device=self.device), requires_grad=trainable)
                            for _ in range(2))
            self.offsets[index] = (shift, angle)
            if trainable:
                self.optimizers[index] = torch.optim.Adam([
                    {"params": [shift], "lr": self.lr}, {"params": [angle], "lr": self.rot_lr},
                ], weight_decay=self.weight_decay)
        camera.set_embeds_trainable(self, index)
        camera.get_pose = partial(self.get_pose, camera)

    def get_pose(self, camera):
        # MODP consumes world-to-camera transforms. Keep the newest value
        # available for the map and LM when pose gradients are disabled.
        raw = camera.get_raw_pose()
        index = camera.cam_opt_idx
        if index == self.anchor_index:
            return raw.detach().clone()
        offset = self.offsets[index]
        if torch.is_grad_enabled() and camera.opt_pose:
            self.active.add(index)
            if self.orb_observations is not None:
                self.orb_active_raw[index] = raw.detach()
            return self.transform(offset, raw)
        with torch.no_grad():
            # Inference and autocast can change tensor or precision semantics.
            if (torch.is_inference_mode_enabled() or raw.is_inference() or any(p.is_inference() for p in offset)
                    or torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled()):
                return self.transform(offset, raw)
            cached = self.frozen_poses.get(index)
            raw_version = raw._version
            offset_version = tuple(p._version for p in offset)
            if (cached is None or cached[0] is not raw or cached[1] != raw_version
                    or cached[2] is not offset or cached[3] != offset_version):
                pose = self.transform(offset, raw)
                self.frozen_poses[index] = (raw, raw_version, offset, offset_version, pose)
            else:
                pose = cached[4]
            return pose.clone()

    def transform(self, offset, raw):
        shift, angle = (p.to(raw) for p in offset)
        rotation = raw[:3, :3] @ so3_exp(angle).T
        center = -(raw[:3, :3].T @ raw[:3, 3]) + shift
        transform = torch.cat((rotation, -(rotation @ center[:, None])), dim=1)
        return torch.cat((transform, raw[3:]), dim=0)

    def _add_orb_gradients(self, indices):
        with torch.enable_grad():
            losses = []
            parameters = []
            for index in indices:
                offset = self.offsets[index]
                raw = self.orb_active_raw[index]
                losses.append(self.orb_observations.loss(index, self.transform(offset, raw)))
                parameters.extend(offset)
            gradients = torch.autograd.grad(self.orb_weight * torch.stack(losses).mean(), parameters)
        for parameter, gradient in zip(parameters, gradients):
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad.add_(gradient)

    def step(self):
        indices = sorted(self.active)
        if self.orb_observations is not None and indices:
            self._add_orb_gradients(indices)
            self.orb_active_raw.clear()
        for index in indices:
            optimizer = self.optimizers[index]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        self.active.clear()
