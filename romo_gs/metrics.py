"""Sharp-view image metrics and PNG export."""
import numpy as np
from PIL import Image
import torch

from .losses import image_metrics


def save_rgb(path, rgb):
    array = (255 * rgb.detach().clamp(0, 1)).round().byte().cpu().numpy()
    Image.fromarray(array).save(path)


class Metrics:
    def __init__(self, use_lpips, device):
        self.lpips = None
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def measure(self, prediction, target):
        result = image_metrics(prediction, target)
        if self.lpips is not None:
            def scale(image):
                return image.permute(2, 0, 1)[None] * 2 - 1

            result["lpips"] = float(self.lpips(scale(prediction), scale(target)))
        return result


def average(rows):
    if not rows:
        return {}
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
