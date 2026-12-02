"""Compare both frozen maps on identical test cameras and both clear references."""

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from audit_synthetic_figure4 import CONDITIONS, ROOT as PANELS
from audit_synthetic_public_backend import config, load, load_model, render_model
from romo_gs.run import Metrics, average
from romo_gs.sequence import Sequence, rgb_image
from run_synthetic_rerender_input import ARCHIVE, BAD_NERF, BASELINE, RERENDER, ROOT, SCENES, fingerprint
from scripts.audit_training_views import archive_image


CLEAR = Path("runs/validation/deblurnerf-official-clear")
REFERENCES = ("original", "rerender")
MODES = (*REFERENCES, "encoded")
ALIGNED = ("blurpool", "blurwine", "blurcozy2room")
BASE_CAMERA = ("uid", "name", "raw_pose", "is_key_frame", "width", "height", "fx", "fy", "cx", "cy")


def scene_inputs(scene):
    roots = dict(original=BASELINE / scene, rerender=ROOT / scene, encoded=ROOT / "encoded" / scene)
    controls = {name: load(path / "control.json") for name, path in roots.items()}
    manifests = {name: Path(control["manifest"]) for name, control in controls.items()}
    assert all(config(roots[name]) == config(roots["original"]) for name in MODES)
    assert controls["rerender"] == dict(controls["original"], manifest=str(manifests["rerender"]))
    assert controls["encoded"] == dict(controls["rerender"], color_transfer="encoded")
    for name, path in roots.items():
        assert fingerprint(manifests[name]) == load(path / "backend-control.json")["manifest_sha256"]
    provenance = load(roots["rerender"] / "rgb-archive-control.json")
    assert provenance == load(roots["encoded"] / "rgb-archive-control.json")
    assert provenance["paired_run"] == str(roots["original"])
    assert provenance["original_manifest_sha256"] == fingerprint(manifests["original"])
    seq = Sequence.manifest(manifests["original"])
    variant = Sequence.manifest(manifests["rerender"])
    assert seq.root != variant.root
    for original, alternate in zip(seq.records, variant.records, strict=True):
        expected = dict(original)
        for key in ("landmarks", "rgb", "reference"):
            if key in expected:
                expected[key] = str((seq.root / expected[key]).resolve(strict=True))
        if original["split"] != "test":
            idx = original["dataset_index"]
            expected["rgb"] = str((RERENDER / scene / "images_1" / f"{idx:03d}.png").resolve(strict=True))
        assert expected == alternate
    tracked = {name: load(path / "tracked_info.json")["cameras"] for name, path in roots.items()}
    for mode in MODES[1:]:
        for original, alternate in zip(tracked["original"], tracked[mode], strict=True):
            assert all(original[key] == alternate[key] for key in BASE_CAMERA)
    assert [r["uid"] for r in tracked["original"]] == [
        index for index, row in enumerate(seq.records) if row["split"] != "test"]
    return seq, roots, controls, tracked


def set_camera_pose(camera, w2c):
    matrix = camera.center.new_tensor(w2c)
    rotation = matrix[:3, :3].T
    return replace(camera, center=-(rotation @ matrix[:3, 3]), rotation=rotation)


def deblurnerf_scores(prediction, target):
    predicted, actual = [(2 * img - 1).clamp(-1, 1).cpu().numpy() for img in (prediction, target)]
    return dict(psnr=float(peak_signal_noise_ratio(actual, predicted, data_range=2.0)),
                ssim=float(structural_similarity(actual, predicted, data_range=2.0, channel_axis=-1)))


def score_figure(scene, idx, images, reference, metrics):
    if scene not in CONDITIONS or idx != CONDITIONS[scene][0]:
        return {}
    _, _, panel_name, _, y0, (lx, ly, rx, ry) = CONDITIONS[scene]
    author = rgb_image(PANELS / panel_name)
    crop = np.array([[108 + .08966 * lx - 437.9488, 387.209 - .08966 * ry - y0],
                     [108 + .08966 * rx - 437.9488, 387.209 - .08966 * ly - y0]]) / .109983
    height, width = author.shape[:2]
    x = (np.arange(width) + .5) * (crop[1, 0] - crop[0, 0]) / width + crop[0, 0] - .5
    y = (np.arange(height) + .5) * (crop[1, 1] - crop[0, 1]) / height + crop[0, 1] - .5
    grid_x, grid_y = np.meshgrid(x.astype(np.float32), y.astype(np.float32))

    def crop_image(rgb):
        image = (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()
        return rgb.new_tensor(cv2.remap(image, grid_x, grid_y, cv2.INTER_LINEAR)) / 255

    truth = crop_image(reference)
    output = {name: metrics.measure(crop_image(image), truth) for name, image in images.items()}
    output["paper"] = metrics.measure(reference.new_tensor(author) / 255, truth)
    return output


def audit(scene, archive, metrics, device):
    seq, roots, controls, tracked = scene_inputs(scene)
    summaries = {name: load(path / "summary.json") for name, path in roots.items()}
    models = {name: load_model(path, device) for name, path in roots.items()}
    antialias = config(roots["original"])["Model"]["use_anti_aliasing"]
    for name, model in models.items():
        assert len(model[0]) == summaries[name]["gaussians"]
        assert len(tracked[name]) == summaries[name]["keyframes"] == summaries[name]["train_frames"]
    cameras = {name: {r["uid"]: r for r in tracked[name]} for name in MODES}
    result = dict(heldout=[], same_view=[], figure4={}, mapping={name: {
        key: summary[key] for key in ("gaussians", "mapping_seconds", "lm_accepted")
    } for name, summary in summaries.items()})
    for uid, row in enumerate(seq.records):
        idx = row["dataset_index"]
        obs = seq.load(uid, 0, device)
        assert (obs.camera.height, obs.camera.width) == (400, 600)
        sharp = replace(obs.camera, antialias=antialias, exposure=0.)
        prefix = f"bad-nerf-gtK-colmap-nvs/{scene}"
        is_test = row["split"] == "test"
        archive_clear = archive_image(archive, f"{prefix}/{'images' if is_test else 'images_test'}/{idx:03d}.png")
        if is_test:
            assert torch.equal(obs.reference, obs.rgb) and obs.camera.exposure == 0
            original_clear = obs.reference
        elif scene in ALIGNED:
            original_clear = obs.rgb.new_tensor(archive_clear) / 255
        else:
            original_clear = obs.rgb.new_tensor(rgb_image(CLEAR / scene / f"{idx:03d}.png")) / 255
        targets = dict(original=original_clear, rerender=obs.rgb.new_tensor(archive_clear) / 255)
        if is_test and scene in ALIGNED:
            assert torch.equal(*targets.values())
        matched = bool(torch.equal(*targets.values()))
        view = dict(dataset_index=idx, references_equal=matched)
        if is_test:
            recorded = {name: next(r for r in summary["per_view"] if r["dataset_index"] == idx)
                        for name, summary in summaries.items()}
            for name, model in models.items():
                pred = render_model(model, sharp, controls[name]["color_transfer"])
                std = metrics.measure(pred, targets["original"])
                assert max(abs(value - recorded[name][key]) for key, value in std.items()) < .002
                legacy = deblurnerf_scores(pred, targets["original"])
                assert abs(legacy["psnr"] - std["psnr"]) < .0001
                view[name] = dict(original=std, rerender=std if matched else metrics.measure(pred, targets["rerender"]),
                                  deblurnerf=legacy)
            result["heldout"].append(view)
        else:
            predictions = {}
            for name, model in models.items():
                cam = cameras[name][uid]
                pose = set_camera_pose(sharp, cam.get("pose", cam["raw_pose"]))
                pred = render_model(model, pose, controls[name]["color_transfer"])
                predictions[name] = pred
                original = metrics.measure(pred, targets["original"])
                view[name] = dict(original=original,
                                  rerender=original if matched else metrics.measure(pred, targets["rerender"]))
            result["same_view"].append(view)
            figure = score_figure(scene, idx, predictions, targets["original"], metrics)
            if figure:
                result["figure4"] = dict(dataset_index=idx, scores=figure)
    for split in ("heldout", "same_view"):
        rows = result[split]
        result[split + "_means"] = {name: {reference: average([row[name][reference] for row in rows])
                                           for reference in REFERENCES} for name in MODES}
    return result


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda")
    metrics = Metrics(True, device)
    cases = {}
    raw_matches = {}
    paper_checks = load(Path("runs/validation/synthetic-paper-fig4.json"))
    with torch.inference_mode(), ZipFile(ARCHIVE) as archive, ZipFile(BAD_NERF) as bad_nerf:
        for scene in SCENES:
            training_names = [name for name in bad_nerf.namelist()
                              if name.startswith(f"{scene}/images/") and name.endswith(".png")]
            assert len(training_names) == 29
            assert all(bad_nerf.read(name) == archive.read("bad-nerf-gtK-colmap-nvs/" + name)
                       for name in training_names)
            raw_matches[scene] = len(training_names)
            cases[scene] = audit(scene, archive, metrics, device)
            if scene in paper_checks:
                figure = cases[scene]["figure4"]
                assert figure["dataset_index"] == paper_checks[scene]["dataset_index"]
                prior = paper_checks[scene]["paper_model_vs_archive"]
                assert max(abs(prior[key] - value) for key, value in figure["scores"]["paper"].items()) < .0001
            print(scene, cases[scene]["heldout_means"], cases[scene]["figure4"], flush=True)
    means = {}
    for split in ("heldout", "same_view"):
        for subset, scenes in (("all", SCENES), ("matching_references", ALIGNED)):
            means[split + "_" + subset] = {
                name: {ref: average([cases[scene][split + "_means"][name][ref] for scene in scenes]) for ref in REFERENCES}
                for name in MODES
            }
    means["deblurnerf_ssim_heldout"] = {
        name: mean(mean(row[name]["deblurnerf"]["ssim"] for row in case["heldout"]) for case in cases.values())
        for name in MODES
    }
    output = dict(per_scene=cases, scene_means=means, identical_training_images_in_bad_nerf_archive=raw_matches)
    (ROOT / "matched-rerender-input-audit.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2), flush=True)


if __name__ == "__main__":
    main()
