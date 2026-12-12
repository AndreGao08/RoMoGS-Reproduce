"""Recover a weak mapper pose from earlier blurred training images only."""
from dataclasses import replace

import cv2
import numpy as np
import torch


def _gray(rgb):
    image = cv2.convertScaleAbs(rgb.detach().cpu().numpy(), alpha=255)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _matches(source, target, uv):
    opts = dict(winSize=(19, 19), maxLevel=3, criteria=(3, 12, .03))
    end, ok, error = cv2.calcOpticalFlowPyrLK(source, target, uv, None, **opts)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(target, source, end, uv.copy(),
                                             flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    keep = (ok[:, 0] > 0) & (valid[:, 0] > 0) & (error[:, 0] < 25)
    keep &= np.linalg.norm(back - uv, axis=1) < 1.5
    return keep, end[keep]


def _solve(xyz, uv, k):
    """Fit one camera only. Failed consensus leaves the native estimate untouched."""
    if len(xyz) < 30:
        return None
    try:
        ok, r, t, ids = cv2.solvePnPRansac(xyz, uv, k, None, iterationsCount=100, reprojectionError=4.,
                                          confidence=.99, flags=cv2.SOLVEPNP_EPNP)
        if not ok or len(ids) < 30:
            return None
        points, pixels = xyz[ids[:, 0]], uv[ids[:, 0]]
        r, t = cv2.solvePnPRefineLM(points, pixels, k, None, r, t)
        rotation = cv2.Rodrigues(r)[0].T
    except cv2.error:
        return None
    projected = (points @ rotation + t.T) @ k.T
    error = np.linalg.norm(projected[:, :2] / projected[:, 2:].clip(.02) - pixels, axis=1)
    if ((projected[:, 2] > .02) & (error <= 4.)).sum() < 30:
        return None
    return rotation, -rotation @ t[:, 0]


def _rebase(obs, rotation, center):
    """Preserve each arriving seed's ray and depth in the replacement camera."""
    raw = obs.camera
    view = replace(raw, rotation=raw.rotation.new_tensor(rotation), center=raw.center.new_tensor(center))
    points = obs.landmarks.clone()
    local = (points[:, :3] - raw.center) @ raw.rotation
    points[:, :3] = local @ view.rotation.T + view.center
    return replace(obs, camera=view, landmarks=points)


class Recovery:
    """Use native support to trigger sparse LK and PnP before adding new splats.

    Keep the originals for future matching. A recovery affects only the returned
    training observation, never the capture, test cameras or existing geometry.
    """
    def __init__(self):
        self.frames = {}
        self.cache = {}
        self.recovered = []

    def __call__(self, obs, bases=None):
        if obs.reference is not None or obs.camera.exposure <= 0 or obs.landmarks is None or not len(obs.landmarks):
            raise ValueError("Recovery needs a tracked, blurred training frame")
        if self.frames and obs.index <= next(reversed(self.frames)):
            raise ValueError("Recovery requires training frames in capture order")
        counts = [len(row.landmarks) for row in self.frames.values()]
        result = obs
        cutoff = np.median(counts) if len(counts) >= 3 else 0
        # After a successful rescue, wait for normal feature support before
        # trusting the frontend again. Every correction still requires consensus.
        recovering = self.recovered and next(reversed(self.frames)) == self.recovered[-1]
        # Also catch a sudden drop from the previous support level.
        threshold = cutoff if recovering or not cutoff else .5 * max(cutoff, counts[-1])
        if len(obs.landmarks) < threshold:
            proposal = self.propose(obs, bases, cutoff)
            if proposal is not None:
                result = _rebase(obs, *proposal)
                self.recovered.append(obs.index)
        self.frames[obs.index] = obs
        # A later promotion would overwrite the recovered pose with the weak
        # native estimate. Keep it attached to its trusted training parent.
        if any(i in obs.keyframes for i in self.recovered):
            result = replace(result, keyframes={i: p for i, p in obs.keyframes.items() if i not in self.recovered})
        return result

    def propose(self, obs, bases, cutoff):
        raw = obs.camera
        fx, fy, cx, cy = raw.intrinsics.cpu().tolist()
        k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        target = _gray(obs.rgb)
        candidates = [i for i, row in self.frames.items() if len(row.landmarks) >= cutoff and i not in self.recovered]
        if not candidates:
            return None
        # Latest published ORB keyframes take precedence over earlier replay bases.
        poses = []
        for i in candidates:
            if i in obs.keyframes:
                poses.append(obs.keyframes[i])
            elif bases is not None:
                poses.append(bases[i])
            else:
                poses.append(_pose(self.frames[i].camera))
        stack = torch.stack([*poses, _pose(raw)]).cpu().numpy()
        base = stack[:-1]
        diff = base - stack[-1]
        distance = np.linalg.norm(diff[:, :, :3], axis=(1, 2)) + np.linalg.norm(diff[:, :, 3], axis=1)
        world, pixels = [], []
        for j in np.argsort(distance)[:3]:
            i = candidates[j]
            if i not in self.cache:
                source = self.frames[i]
                view = source.camera
                xyz = source.landmarks[:, :3].cpu().numpy()
                xyz = xyz[np.linspace(0, len(xyz)-1, min(256, len(xyz)), dtype=int)]
                local = (xyz - view.center.cpu().numpy()) @ view.rotation.cpu().numpy()
                uv = local @ k.T
                self.cache[i] = _gray(source.rgb), local, (uv[:, :2] / uv[:, 2:]).astype(np.float32)
            image, local, uv = self.cache[i]
            keep, matches = _matches(image, target, uv)
            world.append(local[keep] @ base[j, :, :3].T + base[j, :, 3])
            pixels.append(matches)
        return _solve(np.concatenate(world).astype(float), np.concatenate(pixels).astype(float), k)


def _pose(view):
    return torch.cat((view.rotation, view.center[:, None]), 1)
