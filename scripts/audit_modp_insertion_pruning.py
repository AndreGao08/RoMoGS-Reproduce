"""Numerically exercise current-frame birth auditing with actual Hessian mask selection."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from romo_gs.modp_render_control import HessianOnlinePruning
from scripts.fit_modp_reprojection_gauge import save
from scripts.modp.current_frame_insertion import CurrentFrameInsertion, defer_hessian_pruning


def run_case(lm, interval, enabled):
    class Group:
        def __init__(self):
            self.splats = {"means": torch.zeros((3, 3))}
            self.splats["means"][:, 0] = torch.arange(3, dtype=torch.float32)
            self.non_trainable_params = {
                HessianOnlinePruning.score_key: torch.tensor([0., 2., 3.]),
                HessianOnlinePruning.views_key: torch.tensor([11, 11, 11]),
            }

        @property
        def get_num(self):
            return len(self.splats["means"])

        def prune_by_mask(self, mask):
            self.splats["means"] = self.splats["means"][mask]
            self.non_trainable_params = {key: values[mask] for key, values in self.non_trainable_params.items()}

    group = Group()
    order = []
    class Model:
        MAX_LEVEL = 1
        active_gaussian_groups = {0: [0]}
        gaussian_groups = [group]
        prune_w_opacity = staticmethod(lambda: order.append("native-opacity"))

        @property
        def get_num_gaussians(self):
            return group.get_num

    model = Model()
    prune = HessianOnlinePruning(.34)

    def dispatch():
        order.append("arrival")
        mapper.processed_frames += 1
        if interval is None:
            model.prune_w_opacity()
        return False, True, 0, 0

    mapper = SimpleNamespace(gaussians=model, update_kf=dispatch, processed_frames=0, cur_view=SimpleNamespace(cam_idx=0))
    finish = defer_hessian_pruning(mapper, prune, interval) if enabled else lambda: None
    mapper.update_kf()
    assert group.get_num == 3
    # One appended row after the three existing rows. Its visit count makes
    # the actual HessianOnlinePruning skip it while removing earlier row zero.
    group.splats["means"] = torch.cat((group.splats["means"], torch.tensor([[3., 0., 0.]])))
    group.non_trainable_params[prune.score_key] = torch.tensor([0., 2., 3., 0.])
    group.non_trainable_params[prune.views_key] = torch.tensor([11, 11, 11, 0])
    tracer = CurrentFrameInsertion.__new__(CurrentFrameInsertion)
    tracer.mapper, tracer.birth, tracer.current = mapper, {group: 3}, {}
    order.append("adam")
    if lm:
        snapshots = tracer.begin_lm()
        group.splats["means"][3, 0] += .25
        tracer.finish_lm(snapshots, True)
        order.append("lm-and-birth-audit")
        assert tracer.current["lm"] == dict(included_birth_rows=1, accepted=True, updated_means_rows=1)
    else:
        assert "lm" not in tracer.current
    finish()
    retained = group.splats["means"][:, 0].tolist()
    assert retained == ([1., 2.] if enabled else [0., 1., 2.]) + [3.25 if lm else 3.]
    assert len(prune.pruned) == int(enabled)
    if enabled:
        order.append("hessian-removal")
    return dict(lm=lm, interval=interval, hessian=enabled, order=order, retained_centers_x=retained,
                hessian_events=prune.pruned, birth_audit=tracer.current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, [run_case(lm, interval, enabled)
                for lm, interval, enabled in ((True, 1, True), (True, None, True),
                                              (False, 1, True), (True, None, False))])
