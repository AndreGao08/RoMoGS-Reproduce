"""Check recorded shutter selection through the public MODP renderer adapter."""

import json
from types import SimpleNamespace

import torch

from romo_gs.modp_render_control import attach_exposure_integrated_renderer
from scripts.run_modp_control import resolve_exposure


def evaluate(document, cli_value):
    override, source, train = resolve_exposure(document, cli_value)
    records = document["frames"]
    motion = [[0., 0., 0.] for _ in records]
    sequence = SimpleNamespace(records=records, exposure=0., velocity=motion, angular=motion)
    def noop(*args, **kwargs):
        pass

    model = type("StubGaussians", (), {"render_3dgs": noop, "render_batch_3dgs": noop})
    vendor = SimpleNamespace(GaussianModel=model, rasterization=noop)
    _, shutter_camera, motion_at = attach_exposure_integrated_renderer(vendor, sequence, override, "gamma22")
    durations = [motion_at(i, torch.eye(4))[2] for i in range(len(records))]
    through_camera = [shutter_camera(SimpleNamespace(cam_idx=i), torch.eye(4), torch.ones(4),
                                    8, 8, False).exposure for i in range(len(records))]
    assert through_camera == durations
    assert [z for z, row in zip(durations, records, strict=True) if row["split"] != "test"] == train
    return {"source": source, "exposure_seconds": durations}


def main():
    frames = [{"dataset_index": 1, "split": "train", "exposure": .013},
              {"dataset_index": 4, "split": "test", "exposure": .278},
              {"dataset_index": 6, "split": "train", "exposure": .041}]
    recorded = {"source": "EvBlender/blurfactory", "frames": frames,
                "exposure_protocol": {"source": "evblender_exposure_metadata"}}
    archive = {"source": "Deblur-NeRF/blurfactory", "frames": frames}
    cases = {"recorded": evaluate(recorded, None), "explicit_20": evaluate(recorded, 20.),
             "explicit_zero": evaluate(recorded, 0.), "legacy": evaluate(archive, None)}
    assert cases == {
        "recorded": {"source": "evblender_metadata", "exposure_seconds": [.013, 0., .041]},
        "explicit_20": {"source": "explicit", "exposure_seconds": [.020, 0., .020]},
        "explicit_zero": {"source": "explicit", "exposure_seconds": [0., 0., 0.]},
        "legacy": {"source": "legacy_default", "exposure_seconds": [.020, 0., .020]},
    }
    direct = dict(archive, source="Ev-DeblurNeRF-Blender/blurfactory")
    assert evaluate(direct, None) == cases["recorded"]
    for value in (-1., float("nan"), float("inf"), None):
        broken = dict(recorded, frames=[dict(frames[0], exposure=value)])
        for doc, override in ((recorded, value), (broken, None)) if value is not None else ((broken, None),):
            try:
                evaluate(doc, override)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid exposure accepted: {value}")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
