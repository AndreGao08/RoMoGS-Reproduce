"""Audit the revision event prefix, native occupancy, and transported Adam coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from scripts.modp.orb_revisions import RevisionTimeline
from scripts.modp.revision_map_state import OWNER, RevisionMapState, adam_in_birth_basis, hash_indices, quaternion_left_matrix


def prefix_audit(timeline):
    original = timeline.events
    cutoffs = sorted(timeline.ordinal[frame] for frame in timeline.initial)
    baseline = {}
    previous = -1
    for through in cutoffs:
        baseline[through] = timeline.due(previous, through)
        previous = through
    checked = 0
    for cutoff in cutoffs:
        timeline.events = {
            now: (rows if timeline.ordinal[now] <= cutoff else
                  {frame: np.full_like(value, 12345.) for frame, value in rows.items()})
            for now, rows in original.items()
        }
        after = -1
        for through in cutoffs:
            if through > cutoff:
                break
            changed = timeline.due(after, through)
            expected = baseline[through]
            assert changed.keys() == expected.keys()
            for target, (now, value) in changed.items():
                assert now == expected[target][0]
                np.testing.assert_array_equal(value, expected[target][1])
            after = through
            checked += 1
    timeline.events = original
    return checked


def adam_audit():
    device = "cpu"
    generator = torch.Generator().manual_seed(19)
    R = Rotation.from_rotvec([.14, -.33, .25]).as_matrix()
    maximum = {}
    for label, matrix in (("position", R), ("quaternion", quaternion_left_matrix(R))):
        basis = torch.tensor(matrix, dtype=torch.float64, device=device)
        width = basis.shape[0]
        x = torch.randn((8, width), generator=generator, dtype=basis.dtype)
        original = torch.nn.Parameter(x.clone())
        mapped = torch.nn.Parameter(x.clone())
        a = torch.optim.Adam([original], lr=.002)
        b = torch.optim.Adam([mapped], lr=.002)
        for _ in range(4):
            grad = torch.randn(x.shape, generator=generator, dtype=x.dtype)
            original.grad, mapped.grad = grad.clone(), grad.clone()
            a.step()
            b.step()
        rows = torch.tensor([0, 2, 3, 7])
        shift = torch.arange(width, dtype=basis.dtype) / 10 if width == 3 else torch.zeros(width, dtype=basis.dtype)
        with torch.no_grad():
            mapped[rows] = original[rows] @ basis.T + shift
        max_error = 0.
        for _ in range(8):
            canonical_gradient = torch.randn(x.shape, generator=generator, dtype=x.dtype)
            original.grad, mapped.grad = canonical_gradient.clone(), canonical_gradient.clone()
            mapped.grad[rows] = canonical_gradient[rows] @ basis.T
            a.step()
            adam_in_birth_basis(b, mapped, rows, basis.expand(len(rows), -1, -1))
            expected = original.detach().clone()
            expected[rows] = expected[rows] @ basis.T + shift
            max_error = max(max_error, float((mapped.detach() - expected).abs().max()))
            torch.testing.assert_close(mapped, expected, rtol=0, atol=1e-14)
            assert torch.equal(mapped.detach()[[1, 4, 5, 6]], expected[[1, 4, 5, 6]])
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(a.state[original][key], b.state[mapped][key], rtol=0, atol=1e-14)
        maximum[label] = max_error
    return maximum


def common_rigid_audit():
    from dataclasses import replace

    from romo_gs.geometry import Camera, project_parameters
    from romo_gs.modp_render_control import basis_from_quaternion
    from romo_gs.render import composite

    def tensor(values):
        return torch.tensor(values, dtype=torch.float64)

    points = tensor([[.02, .01, 1.5], [-.01, .02, 2.1], [.015, .017, 2.7]])
    quats = tensor([[1, .2, .1, -.3], [.9, -.12, .21, .08], [.8, -.06, .4, .1]])
    scales = tensor([[.15, .04, .09], [.05, .17, .04], [.22, .03, .09]])
    colors = tensor([[.9, .15, .7], [.5, .8, .4], [.5, .28, .9]])
    opacity = tensor([.76, .8, .9])
    camera = Camera(tensor([85, 80, 31.5, 31.5]), tensor(np.eye(3)), tensor([0, 0, 0]),
                    tensor([.02, .03, -.01]), tensor([.1, -.09, .3]), .020, 64, 64, True)
    Q = Rotation.from_rotvec([.37, .17, -.28]).as_matrix()
    shift = tensor([-.15, .35, -.2])
    q_delta = tensor(quaternion_left_matrix(Q))
    moved = replace(camera, rotation=tensor(Q), center=shift)
    initial = project_parameters(points, basis_from_quaternion(quats, scales), opacity, colors, camera)
    changed = project_parameters(points @ moved.rotation.T + shift,
                                 basis_from_quaternion(quats @ q_delta.T, scales), opacity, colors, moved)
    for before, after in zip(initial, changed, strict=True):
        torch.testing.assert_close(before, after, atol=5e-12, rtol=0)
    ids = initial[3].argsort()
    assert torch.equal(ids, changed[3].argsort())
    pixels = tensor([[31, 31], [32, 33], [40, 36], [30, 27]])
    before = composite(initial, ids[None], pixels[None], camera.exposure, "analytic")
    after = composite(changed, ids[None], pixels[None], camera.exposure, "analytic")
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=0)
    from types import SimpleNamespace

    fields = {"means": points.clone(), "quats": quats.clone(), "scales": scales.log(),
              "sh0": colors.clone(), "opacities": opacity.clone()}
    group = SimpleNamespace(splats={key: value.clone() for key, value in fields.items()},
                            non_trainable_params={OWNER: torch.tensor([-1, 2, 3])})
    state = RevisionMapState.__new__(RevisionMapState)
    state.groups = (group,)
    state.row_bases = {}
    state.cache = {}
    assert state.move({}) == (0, 0.)
    assert all(torch.equal(group.splats[key], value) for key, value in fields.items())
    transform = np.eye(4)
    transform[:3, :3] = Q
    transform[:3, 3] = shift.numpy()
    moved_rows, relative = state.move({2: transform})
    assert moved_rows == 1 and relative < 1e-12
    for key, value in fields.items():
        if key in ("means", "quats"):
            assert torch.equal(group.splats[key][[0, 2]], value[[0, 2]])
        else:
            assert torch.equal(group.splats[key], value)
    return dict(projected_covariance_max_abs=float((initial[-1] - changed[-1]).abs().max()),
                image_max_abs=float((before[0] - after[0]).abs().max()), unchanged_order=True,
                empty_revision_byte_exact=True, owner_mask_identity_and_sh0_exact=True)


def hash_audit(vendor):
    import sys

    sys.path.insert(0, str(vendor))
    from utils_new.hash_utils import HashBlock

    instance = RevisionMapState.__new__(RevisionMapState)
    instance.hash = HashBlock(dict(use_hash=True, use_color_hash=False, remove_conflict=True,
                                  color_hash_size=2, hash_size=32, start_scale=20, hash_level=5))
    points = np.array([[.134, -.23, .4], [1.41, 1.91, -.7], [.061, .4, .1]], np.float32)
    size = .014
    probes = np.concatenate((points, points + np.array([.31, .55, -.34], dtype=points.dtype)))
    expected = np.array([True, True, True, False, False, False])
    for turn, shift in enumerate((0, .26)):
        changed = points + shift
        instance.hash.hash_maps.fill(False)
        instance.hash.setOccupy(changed, None, size)
        instance.hash_reference = [
            np.unique(hash_indices(changed, scale, instance.hash.hash_size)) if scale <= 1 / size
            else np.empty(0, dtype=np.int64) for scale in instance.hash.hash_scales]
        actual = instance.hash.getOccupy(probes + shift, None, size)
        instance.verify_query(probes + shift, actual, size)
        np.testing.assert_array_equal(actual, expected)
        if turn:
            assert not instance.hash.getOccupy(points, None, size).any()
    return {"native_query_checked": 15, "old_bins_cleared": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modp", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = {}
    for name in args.scene:
        scene = args.archive_root / name
        manifest = Path(json.loads((scene / "immediate/map/control.json").read_text())["manifest"])
        timeline = RevisionTimeline(json.loads(manifest.read_text())["frames"], scene / "track")
        index[name] = dict(checked_batches=prefix_audit(timeline), input_hashes=timeline.hashes)
    result = dict(prefix=index, adam_birth_basis_max_error=adam_audit(), occupancy=hash_audit(args.modp), common_rigid=common_rigid_audit(),
                  previous_prefix_count_source="orb-causal-camera-revisions/<scene>/causal-orb-replay.json")
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
