"""Sharp-view PSNR, SSIM and LPIPS."""
import numpy as np
import torch

from .losses import image_metrics


class Metrics:
    def __init__(self, device):
        import lpips

        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def measure(self, prediction, target):
        def scale(image):
            return image.permute(2, 0, 1)[None] * 2 - 1

        result = image_metrics(prediction, target)
        result["lpips"] = float(self.lpips(scale(prediction), scale(target)))
        return result


def average(rows):
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
