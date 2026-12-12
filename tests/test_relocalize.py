"""CPU regression tests for the causal training pose fallback."""
from dataclasses import replace

import pytest
import torch

from romo_gs.geometry import Camera
from romo_gs.orb_stream import StreamObservation
from romo_gs.relocalize import Recovery


def observation(index, count=100, *, weak=False, flat=False):
    generator = torch.Generator().manual_seed(19)
    image = torch.rand(120, 160, 3, generator=generator)
    if flat:
        image.zero_()
    k = torch.tensor([130., 130., 79.5, 59.5])
    rotation = torch.eye(3)
    center = torch.zeros(3)
    if weak:
        rotation = rotation[:, [1, 0, 2]] * torch.tensor([1., -1., 1.])
        center = torch.tensor([.1, -.05, .15])
    cam = Camera(k, rotation, center, torch.zeros(3), torch.zeros(3), .02, 120, 160)
    uv = torch.rand(count, 2, generator=generator) * torch.tensor([120., 80.]) + 20
    z = 1 + torch.rand(count, 1, generator=generator)
    local = torch.cat(((uv - k[2:])/k[:2]*z, z), dim=1)
    points = torch.cat((local @ rotation.T + center, torch.ones(count, 4)), dim=1)
    return StreamObservation(index, index/30, cam, image, None, points, None, {})


def test_recovery_respects_keyframe_revisions_and_preserves_original_rays():
    tracker = Recovery()
    bases = torch.eye(4)[:3].repeat(5, 1, 1)
    for i in range(3):
        row = observation(i)
        assert tracker(row, bases) is row
    # A common map translation is published after the reference images arrived.
    revised = torch.eye(4)[:3]
    revised[0, 3] = .3
    raw = replace(observation(3, 10, weak=True), keyframes=dict.fromkeys(range(3), revised))
    original = raw.landmarks.clone()
    mapped = tracker(raw, bases)
    assert tracker.recovered == [3]
    torch.testing.assert_close(mapped.camera.center, revised[:, 3], rtol=0, atol=1e-4)
    torch.testing.assert_close(mapped.camera.rotation, torch.eye(3), rtol=0, atol=1e-4)
    torch.testing.assert_close(raw.landmarks, original)
    torch.testing.assert_close(raw.camera.center, torch.tensor([.1, -.05, .15]))
    torch.testing.assert_close(mapped.landmarks[:, 3:], original[:, 3:])
    torch.testing.assert_close((mapped.landmarks[:, :3]-mapped.camera.center) @ mapped.camera.rotation,
                               (original[:, :3]-raw.camera.center) @ raw.camera.rotation)
    # Promotion of this unreliable camera cannot undo PnP in the mapper.
    later = replace(observation(4), keyframes={0: revised, 3: bases[3]})
    assert list(tracker(later, bases).keyframes) == [0]
    assert list(later.keyframes) == [0, 3]


def test_no_correspondences_keeps_native_pose_and_future_revisions():
    tracker = Recovery()
    for i in range(3):
        tracker(observation(i, flat=True))
    weak = observation(3, 5, weak=True, flat=True)
    assert tracker(weak) is weak
    assert not tracker.recovered
    later = replace(observation(4), keyframes={3: torch.eye(4)[:3]})
    assert tracker(later) is later


def test_continue_recovery_until_normal_support_returns(monkeypatch):
    tracker = Recovery()
    attempted = []

    def consensus(obs, bases, cutoff):
        attempted.append(obs.index)
        return obs.camera.rotation.numpy(), obs.camera.center.numpy()

    monkeypatch.setattr(tracker, "propose", consensus)
    for i, count in enumerate([100, 100, 100, 65, 35, 60, 110, 60]):
        tracker(observation(i, count))
    assert attempted == tracker.recovered == [4, 5]


def test_rejects_held_out_and_out_of_order_frames_before_caching():
    tracker = Recovery()
    row = observation(2)
    with pytest.raises(ValueError, match="training"):
        tracker(replace(row, reference=row.rgb))
    with pytest.raises(ValueError, match="training"):
        tracker(replace(row, camera=replace(row.camera, exposure=0.)))
    assert not tracker.frames
    tracker(row)
    with pytest.raises(ValueError, match="order"):
        tracker(observation(1))


def test_support_drop_after_well_tracked_view(monkeypatch):
    tracker = Recovery()
    attempts = []
    monkeypatch.setattr(tracker, "propose", lambda obs, *args: attempts.append(obs.index))
    # The median alone would accept 75 points, despite the drop from 200.
    for i, count in enumerate([100, 100, 200, 75, 80]):
        tracker(observation(i, count))
    assert attempts == [3] and not tracker.recovered
