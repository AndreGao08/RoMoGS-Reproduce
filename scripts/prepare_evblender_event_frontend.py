"""Recover EvBlender midpoint grayscale feature images by exact event integration."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import h5py
from numba import njit
import numpy as np
from PIL import Image


CONTRAST = .2


@njit
def integrate(timestamps, linear_pixels, polarities, pixels, start, end, contrast, gamma):
    last = np.full(pixels, start, dtype=np.float64)
    multiplier = np.ones(pixels, dtype=np.float64)
    accumulated = np.zeros(pixels, dtype=np.float64)
    mid_events = np.zeros(pixels, dtype=np.int32)
    midpoint = (start + end) / 2
    step_up, step_down = np.exp(gamma * contrast), np.exp(-gamma * contrast)
    for i in range(len(timestamps)):
        position = linear_pixels[i]
        time = timestamps[i]
        accumulated[position] += (time - last[position]) * multiplier[position]
        last[position] = time
        if polarities[i] == 1:
            multiplier[position] *= step_up
            if time <= midpoint:
                mid_events[position] += 1
        else:
            multiplier[position] *= step_down
            if time <= midpoint:
                mid_events[position] -= 1
    accumulated += (end - last) * multiplier
    return accumulated / (end - start), np.exp(contrast * mid_events.astype(np.float64))


def timestamp_chunks(dataset):
    """Index the timestamp channel; no event payloads are read here."""
    width = dataset.chunks[0] if dataset.chunks else 65536
    blocks = []
    for start in range(0, len(dataset), width):
        stop = min(start + width, len(dataset))
        t = dataset[start:stop]
        blocks.append((start, stop, int(t.min()), int(t.max())))
    return blocks


def events_in_window(event, chunks, lower, upper):
    keys = ("t", "x", "y", "p")
    fields = {key: [] for key in keys}
    slices = []
    for start, stop, minimum, maximum in chunks:
        if maximum < lower or minimum >= upper:
            continue
        stamps = event["t"][start:stop]
        inside = (lower <= stamps) & (stamps < upper)
        # Read only payload runs whose timestamps are within the interval.
        edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        for left, right in edges.reshape(-1, 2):
            slices.append((start + int(left), start + int(right)))
            fields["t"].append(stamps[left:right])
            for key in keys[1:]:
                fields[key].append(event[key][start+left:start+right])
    if not slices:
        return [np.empty(0, dtype=event[key].dtype) for key in keys], [], 0
    values = [np.concatenate(fields[key]) for key in keys]
    inversions = int(np.count_nonzero(np.diff(values[0]) < 0))
    if inversions:
        order = np.argsort(values[0], kind="stable")
        values = [value[order] for value in values]
    return values, slices, inversions


def exact_view(gray, times, x, y, polarities, start, end, gamma=1.):
    h, w = gray.shape
    assert np.all((0 <= x) & (x < w)) and np.all((0 <= y) & (y < h))
    assert np.all((start <= times) & (times < end)) and np.all(np.diff(times) >= 0)
    assert np.isin(polarities, (0, 1)).all()
    mean, mid = integrate(times, y.astype(np.int64) * w + x, polarities, gray.size, start, end, CONTRAST, gamma)
    mean, mid = mean.reshape(gray.shape), mid.reshape(gray.shape)
    normalization = mean if gamma == 1. else mean ** (1 / gamma)
    estimate = gray * mid / normalization
    reb = (estimate ** gamma * mean / mid ** gamma) ** (1 / gamma)
    if gamma == 1.:
        reb = estimate * (mean / mid)
    np.testing.assert_allclose(reb, gray, rtol=1e-14, atol=1e-12)
    encoded = np.rint(np.clip(estimate, 0, 255)).astype(np.uint8)
    return encoded, dict(events=len(times), preclip_outside_u8=int(((estimate < 0) | (estimate > 255)).sum()),
                         exact_reblur_max_error=float(np.max(np.abs(reb - gray))),
                         png_reblur_mae=float(np.mean(np.abs(encoded * (normalization / mid) - gray))))


def sanity():
    gray = np.array([[85., 131.], [12., 247.]], dtype=np.float64)
    times = np.empty(0, dtype=np.int64)
    image, audit = exact_view(gray, times, times, times, times, 0., 10.)
    np.testing.assert_array_equal(image, gray)
    assert audit["exact_reblur_max_error"] == 0
    for gamma in (1., 2.2):
        timestamps = np.array([2, 6])
        polarities = np.array([1, 0])
        pixels = np.array([0, 0])
        mean, middle = integrate(timestamps, pixels, polarities, 1, 0., 10., CONTRAST, gamma)
        expected_mean = .6 + .4 * np.exp(gamma * CONTRAST)
        np.testing.assert_allclose(mean, [expected_mean], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(middle, [np.exp(CONTRAST)])
        restored, check = exact_view(np.array([[158.]]), timestamps, pixels, pixels,
                                     polarities, 0., 10., gamma)
        expected = np.rint(158. * np.exp(CONTRAST) / expected_mean ** (1 / gamma))
        assert restored.item() == expected and check["exact_reblur_max_error"] < 1e-12
        identity, identity_audit = exact_view(gray, times, times, times, times, 0., 10., gamma)
        np.testing.assert_array_equal(identity, gray)
        assert identity_audit["exact_reblur_max_error"] < 1e-12
    return {"zero_event_identity_exact": True, "single_pixel_native_time_integral_exact": True,
            "gamma_test_values": [1., 2.2]}


def prepare(scene, output, gamma=1.):
    source = scene / "images_1"
    names = sorted(source.glob("*.png"))
    times_path = source / "timestamps.npz"
    with np.load(times_path) as timeline:
        start, end = (timeline[f"timestamps_{key}"].astype(np.float64) * 1000 for key in ("start", "end"))
    assert len(start) == len(end) == len(names)
    frames = np.flatnonzero(end > start)
    assert len(frames) == 29
    output.mkdir(parents=True, exist_ok=False)
    event_path = scene / "events.h5"
    audit = []
    with h5py.File(event_path, "r") as event:
        stamps = event["t"]
        assert all(event[k].shape == stamps.shape for k in ("x", "y", "p"))
        chunks = timestamp_chunks(stamps)
        for i in frames:
            name = names[i]
            values, slices, inversions = events_in_window(event, chunks, start[i], end[i])
            with Image.open(name) as picture:
                rgb = np.asarray(picture.convert("RGB"), dtype=np.float64)
            gray = rgb @ np.array([.299, .587, .114])
            u8, checks = exact_view(gray, *values, start[i], end[i], gamma)
            path = output / name.name
            Image.fromarray(u8, mode="L").save(path)
            audit.append(dict(dataset_index=int(i), raw_blur=str(name.resolve()), feature_image=str(path.resolve()),
                              start_ns=float(start[i]), end_ns=float(end[i]),
                              event_row_bounds=[slices[0][0], slices[-1][1]] if slices else None,
                              payload_runs=len(slices), source_timestamp_inversions=inversions, **checks))
    (output.parent / "event-image-audit.json").write_text(json.dumps(dict(
        dataset=str(scene), events=str(event_path), contrast=CONTRAST,
        exposure_gamma=gamma, delay_ns=0, luminance="encoded BT.601",
        event_time_unit="nanoseconds", positive_polarity=1, exposure_metadata_sha256=sha256(
            times_path.read_bytes()).hexdigest(), event_file_size=event_path.stat().st_size,
        exact_piecewise_time_integration=True, camera_or_validation_images_opened=False,
        sanity=sanity(), per_frame=audit,
    ), indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New feature image directory")
    parser.add_argument("--exposure-gamma", type=float, default=1.,
                        help="Power law for integrating exposure from encoded grayscale (default: 1)")
    args = parser.parse_args()
    if not np.isfinite(args.exposure_gamma) or args.exposure_gamma <= 0:
        parser.error("--exposure-gamma requires a finite positive value")
    prepare(args.scene, args.output, args.exposure_gamma)


if __name__ == "__main__":
    main()
