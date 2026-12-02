"""Move only native keyframe insertion ahead of the same public MODP optimizer."""

import torch

from romo_gs.modp_render_control import active_groups


class CurrentFrameInsertion:
    def __init__(self, mapper):
        self.mapper = mapper
        self.events = []
        self.replay_index = None
        self.birth = {}
        self.current = None
        native_insert = mapper.densification
        native_optimize = mapper.optimize
        native_update = mapper.gaussians.update

        def insert(level=0):
            if self.replay_index == int(mapper.cur_view.cam_idx):
                self.events[-1]["suppressed_native_post_call"] = True
                self.replay_index = None
                return None
            return native_insert(level=level)

        def optimize(is_last_frame=False, is_key_frame=False, level=0, steps=-1):
            if is_last_frame or not is_key_frame:
                return native_optimize(is_last_frame=is_last_frame, is_key_frame=is_key_frame, level=level, steps=steps)
            assert self.replay_index is None
            index = int(mapper.cur_view.cam_idx)
            initial = mapper.initialization_frames
            # Native optimize decrements the counter after its early guards.
            # Give insertion the same phase it would see after that call.
            advanced = bool(mapper.active_window and mapper.gaussians.get_num_gaussians)
            projected = initial - advanced
            groups = mapper.gaussians.gaussian_groups
            lengths = {id(group): len(group.splats["means"]) for group in groups}
            previous_rows = sum(lengths.values())
            row = dict(index=index, level=int(level), initialization_before=int(initial),
                       insertion_phase_counter=int(projected), startup_uniform=bool(projected > 0),
                       archived_order_would_advance_counter=advanced, preexisting_rows=previous_rows,
                       first_frame=len(self.events) == 0, suppressed_native_post_call=False)
            if row["first_frame"]:
                row["preexisting_origin_placeholders"] = sum(
                    int(len(group.splats["means"]) == 1 and not group.splats["means"].detach().any().item())
                    for group in groups
                )
                row["preexisting_non_placeholder_rows"] = previous_rows - row["preexisting_origin_placeholders"]
            self.events.append(row)
            self.current = row
            mapper.initialization_frames = projected
            try:
                mapper.cur_view.to_device(mapper.device)
                native_insert(level=level)
            finally:
                mapper.initialization_frames = initial
            self.birth = {group: lengths.get(id(group), 0) for group in groups
                          if len(group.splats["means"]) > lengths.get(id(group), 0)}
            row["admitted_rows"] = sum(len(group.splats["means"]) - start
                                       for group, start in self.birth.items())
            self.replay_index = index
            try:
                return native_optimize(is_last_frame=is_last_frame, is_key_frame=is_key_frame, level=level, steps=steps)
            finally:
                row["initialization_after"] = int(mapper.initialization_frames)
                self.current = None
                self.birth = {}

        def update(*args, **kwargs):
            row = self.current
            if row is None or "first_adam" in row:
                return native_update(*args, **kwargs)
            snapshots = self.means()
            with torch.no_grad():
                row["first_adam"] = dict(nonzero_means_gradient_rows=sum(
                    int((group.splats["means"].grad[start:].abs().amax(dim=1) > 0).sum().item())
                    for group, start in self.birth.items() if group.splats["means"].grad is not None))
            result = native_update(*args, **kwargs)
            row["first_adam"]["updated_means_rows"] = self.changed_means(snapshots)
            return result

        mapper.densification = insert
        mapper.optimize = optimize
        mapper.gaussians.update = update

    @torch.no_grad()
    def means(self):
        return {group: group.splats["means"][start:].detach().clone() for group, start in self.birth.items()}

    @torch.no_grad()
    def changed_means(self, snapshots):
        return sum(int((group.splats["means"][self.birth[group]:] != xyz).any(dim=1).sum().item())
                   for group, xyz in snapshots.items())

    def begin_lm(self):
        included = {group for group in active_groups(self.mapper.gaussians) if group in self.birth}
        means = self.means()
        return {group: means[group] for group in included}

    def finish_lm(self, before, accepted):
        self.current["lm"] = dict(included_birth_rows=sum(len(xyz) for xyz in before.values()),
                                  accepted=bool(accepted), updated_means_rows=self.changed_means(before))


def defer_hessian_pruning(mapper, pruning, interval):
    """Keep native opacity timing and defer due Hessian removal past keyframe LM."""
    pending = False
    update = mapper.update_kf
    if interval is None:
        opacity = mapper.gaussians.prune_w_opacity

        def opacity_without_hessian():
            nonlocal pending
            result = opacity()
            pending = True
            return result

        mapper.gaussians.prune_w_opacity = opacity_without_hessian

    def finish():
        nonlocal pending
        if pending:
            kwargs = {"frame": mapper.processed_frames} if interval is not None else {}
            before = mapper.gaussians.get_num_gaussians
            previous_events = len(pruning.pruned)
            pruning.prune(mapper.gaussians, **kwargs)
            pending = False
            if len(pruning.pruned) > previous_events:
                event = pruning.pruned[-1]
                event.update(before_rows=before, after_rows=mapper.gaussians.get_num_gaussians,
                             index=int(mapper.cur_view.cam_idx))
                assert event["before_rows"] - event["after_rows"] == event["removed"]
                return event

    def update_frame():
        nonlocal pending
        assert not pending
        result = update()
        is_last_frame, is_key_frame = result[:2]
        if not is_last_frame:
            if interval is not None:
                pending = mapper.processed_frames % interval == 0
            if not is_key_frame:
                finish()
        return result

    mapper.update_kf = update_frame
    return finish
