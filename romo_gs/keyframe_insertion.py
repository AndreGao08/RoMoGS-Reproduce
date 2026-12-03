"""Insert new Gaussians before optimizing their current keyframe."""


def insert_current_keyframe(mapper):
    """Reschedule MODP insertion, retaining its startup phase and update schedule."""
    pending = None
    native_insert = mapper.densification
    native_optimize = mapper.optimize

    def insert(level=0):
        nonlocal pending
        if pending == int(mapper.cur_view.cam_idx):
            pending = None
            return None
        return native_insert(level=level)

    def optimize(is_last_frame=False, is_key_frame=False, level=0, steps=-1):
        nonlocal pending
        if is_key_frame and not is_last_frame:
            if pending is not None:
                raise RuntimeError("The previous keyframe did not finish insertion")
            index = int(mapper.cur_view.cam_idx)
            initial = mapper.initialization_frames
            # Use the startup phase that MODP would enter after its optimizer.
            mapper.initialization_frames = initial - bool(
                mapper.active_window and mapper.gaussians.get_num_gaussians)
            try:
                mapper.cur_view.to_device(mapper.device)
                native_insert(level=level)
            finally:
                mapper.initialization_frames = initial
            pending = index
        return native_optimize(is_last_frame=is_last_frame, is_key_frame=is_key_frame, level=level, steps=steps)

    def verify_complete():
        if pending is not None:
            raise RuntimeError("The last keyframe did not finish insertion")

    mapper.densification = insert
    mapper.optimize = optimize
    return verify_complete


def defer_hessian_pruning(mapper, pruning):
    """Queue Hessian pruning at native opacity-prune events, after keyframe LM."""
    pending = False
    update = mapper.update_kf
    opacity = mapper.gaussians.prune_w_opacity

    def opacity_without_hessian():
        nonlocal pending
        result = opacity()
        pending = True
        return result

    def finish():
        nonlocal pending
        if pending:
            pruning.prune(mapper.gaussians)
            pending = False

    def update_frame():
        if pending:
            raise RuntimeError("Hessian pruning was not finalized for the current keyframe")
        result = update()
        is_last_frame, is_key_frame = result[:2]
        if not is_last_frame and not is_key_frame:
            finish()
        return result

    mapper.gaussians.prune_w_opacity = opacity_without_hessian
    mapper.update_kf = update_frame
    return finish
