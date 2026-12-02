"""Public MODP's sequence pose corrections and image scoring."""
import numpy as np
import torch


def corrected_poses(pose_pairs):
    from utils_new.tool_utils import interpolate_pose

    indices = sorted(pose_pairs)
    keyframes = [p for p, index in enumerate(indices) if pose_pairs[index][2]]
    if not keyframes:
        return {index: pose_pairs[index][0] for index in indices}

    result = {}
    for position, index in enumerate(indices):
        raw, refined, keyframe = pose_pairs[index]
        if keyframe:
            result[index] = refined
            continue
        split = np.searchsorted(keyframes, position)
        left = keyframes[max(0, split - 1)]
        right = keyframes[min(split, len(keyframes) - 1)]
        first_raw, first_refined, _ = pose_pairs[indices[left]]
        if left == right:
            aligned_raw, aligned_refined = first_raw, first_refined
        else:
            last_raw, last_refined, _ = pose_pairs[indices[right]]
            fraction = (position - left) / (right - left)
            aligned_raw = interpolate_pose(first_raw, last_raw, fraction)
            aligned_refined = interpolate_pose(first_refined, last_refined, fraction)
        result[index] = raw @ np.linalg.inv(aligned_raw) @ aligned_refined
    return result


class ModpMetrics:
    def __init__(self, device):
        from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.metrics = {
            "psnr": PeakSignalNoiseRatio(data_range=1.0).to(device),
            "ssim": StructuralSimilarityIndexMeasure(data_range=1.0).to(device),
            "lpips": LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval(),
        }

    @torch.no_grad()
    def measure(self, prediction, target):
        prediction = prediction.permute(2, 0, 1)[None]
        target = target.permute(2, 0, 1)[None]
        target = torch.where(target.sum(1, keepdim=True) <= 1e-7, prediction, target)
        return {key: float(metric(prediction, target)) for key, metric in self.metrics.items()}
