"""Record actual MODP optimizer dispatch and step calls without changing the schedule."""


def observe_optimizer_budget(mapper):
    trace = {"optimization_windows": [], "frame_updates": []}
    active = None
    update = mapper.gaussians.update
    step = mapper.camera_optimizer.step
    keyframe = mapper.update_kf
    optimize = mapper.optimize

    def gaussian_update(*args, **kwargs):
        if active is not None:
            active["gaussian_update_calls"] += 1
        return update(*args, **kwargs)

    def pose_step(*args, **kwargs):
        if active is not None:
            active["camera_step_calls"] += 1
        return step(*args, **kwargs)

    def update_keyframe():
        result = keyframe()
        last, is_keyframe = result[:2]
        trace["frame_updates"].append(dict(is_last_frame=bool(last), is_key_frame=bool(is_keyframe),
                                           index=None if last else int(mapper.cur_view.cam_idx)))
        return result

    def optimize_frame(is_last_frame=False, is_key_frame=False, level=0, steps=-1):
        nonlocal active
        active = dict(index=int(mapper.cur_view.cam_idx), is_last_frame=bool(is_last_frame),
                      is_key_frame=bool(is_key_frame), level=int(level), explicit_steps=int(steps),
                      initialization_counter_before=int(mapper.initialization_frames),
                      gaussian_update_calls=0, camera_step_calls=0)
        trace["optimization_windows"].append(active)
        try:
            return optimize(is_last_frame=is_last_frame, is_key_frame=is_key_frame, level=level, steps=steps)
        finally:
            active["initialization_counter_after"] = int(mapper.initialization_frames)
            active = None

    mapper.gaussians.update = gaussian_update
    mapper.camera_optimizer.step = pose_step
    mapper.update_kf = update_keyframe
    mapper.optimize = optimize_frame
    return trace
