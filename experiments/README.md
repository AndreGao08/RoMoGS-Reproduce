# RoMo-GS 实验脚本

本目录含 106 份从 `/home/gao/Documents/Codex/2026-11-20/new-chat/work` 原样复制的文件。保留原文件名、内容和本地脚本引用。原件校验值见 `SHA256SUMS`。

许多入口有写死路径。旧工程根为 `/home/gao/Documents/RoMo-GS`。核心模块在仓库的 `romo_gs/`，实验命令行入口在 `scripts/`。数据清单、评分配准、模型 PLY 和多数运行日志也引用原工程 `runs/` 中的历史档案。

部分 shell/Python 从脚本所在目录解析 `romo-sources/` 等文件，须在原工作区运行或在恢复后显式指向原依赖路径。原有路径仍包含独立的 MODP、ORB_SLAM3、fused-ssim 和桥接二进制。

环境沿用工作区记录的 `/home/gao/anaconda3/envs/exploration` 和 CUDA 12.1。用户数据通常在 `/media/gao/disk/motion_3dgs_dataset` 和旧工程的相对清单路径下。部分评分脚本需要相应运行生成的留出视角、位姿配准和地图快照。

以下为历史用途分类。候选补丁和 before 文件只作版本定位。队列沿用实验当时的输出路径。新的本地运行可从仓库首页的单场景命令开始。

## Pinned public MODP reconstruction

- `run_synthetic_public_backend.py`
- `audit_synthetic_public_backend.py`
- `report_synthetic_public_backend.py`
- `run_synthetic_active_shutter.py`
- `queue_modp_sparse_depth_factorial.sh`
- `queue_evblender_depthcov_pixel_index.sh`
- `queue_modp_log_weight_control.sh`
- `queue_synthetic_modp_current_frame_insertion.sh`
- `queue_tum_current_insertion_hessian.sh`
- `queue_synthetic_modp_table7_density.sh`
- `queue_synthetic_modp_table7_count_calibrated.sh`

## EvBlender and fixed dataset poses

- `queue_evblender_oracle_fixed.sh`
- `queue_evblender_oracle_fixed_1000.sh`
- `run_evblender_factory_shutter.py`
- `run_evblender_audit.sh`
- `check_evblender_dataset_entry.sh`
- `check_evblender_final_entry.sh`
- `check_evblender_public_shutter.sh`
- `evblender-readme-smoke.sh`
- `review_evblender_public_metadata.py`
- `verify_modp_pose_components.py`
- `rerender_modp_pose_components.py`
- `audit_evblender_fixed_gt_shutter.py`
- `run_evblender_pose_motion_factor.py`

## EvBlender event comparisons

- `run_evblender_event_shutter_triplets.py`
- `queue_tanabata_event_triplet_maps.sh`
- `run_tanabata_event_triplet_maps.py`
- `verify_event_triplet_maps_world.py`
- `check_event_gamma_features.py`
- `verify_event_midpoint_pixels.py`
- `verify_event_subpose_geometry.py`
- `verify_multiphase_event_features.py`

## Iteration reproduction and analysis

- `queue_modp_1000.sh`
- `queue_synthetic_modp_iteration_budget.sh`
- `queue_evblender_modp_iteration_budget.sh`
- `queue_tanabata_birth_observations.sh`
- `check_1000_iteration.py`
- `collect_1000_diagnostics.py`
- `collect_tanabata_1000.py`
- `diagnose_1000_iteration.py`
- `report_1000_iteration.py`
- `monitor_independent_1000.py`
- `review_modp_iteration_budget.py`
- `birth_depth_1000.py`
- `swap_birth_geometry_1000.py`

## Historical implementation snapshots and diagnostic patches

- `modp_render_control_before_score_batch.py`
- `gaussian-models-before-dense-pose.py`
- `paper-pose-active-candidate.patch`
- `paper-pose-cache-candidate.patch`
- `romo-buffer-mapper-logs.patch`

## 从本地引用追加的原件

- `audit_colmap_matched_mapping.py`
- `audit_eth3d_figure6.py`
- `audit_eth3d_sampled_lm.py`
- `audit_evblender_heldout_sparse_depth.py`
- `audit_evblender_phase_relative.py`
- `audit_evblender_rgb_event_clock.py`
- `audit_evblender_sensor_response.py`
- `audit_factory_coverage_depth.py`
- `audit_frozen_map_pose_support.py`
- `audit_frozen_map_shutter_five.py`
- `audit_public_coverage_bound.py`
- `audit_sharp_frontend_geometry.py`
- `audit_synthetic_active_shutter.py`
- `audit_synthetic_camera_calibration_cv.py`
- `audit_synthetic_figure4.py`
- `audit_synthetic_five_exposure.py`
- `audit_synthetic_nominal_pose_factor.py`
- `audit_synthetic_public_lm.py`
- `audit_synthetic_public_motion.py`
- `audit_synthetic_rerender_input.py`
- `audit_synthetic_training_pose_drift.py`
- `check_active_paper_pose.py`
- `check_factory_pose_transport_ceiling.py`
- `check_native_orb_camera_geometry.py`
- `check_paper_pose_cache.py`
- `cross_synthetic_pose_landmarks.py`
- `fit_factory_shutter_from_training_pairs.py`
- `fit_pool_blur_pairs.py`
- `report_iteration_budgets.py`
- `review_budget_reference_depth.py`
- `review_ev_iteration_budget.py`
- `review_evblender_causal_phase_results.py`
- `review_iteration_edges.py`
- `review_iteration_perceptual.py`
- `review_iteration_pose_geometry.py`
- `review_iteration_rigid_drift.py`
- `review_iteration_sharp_training.py`
- `review_original_triplet_maps.py`
- `run_eth3d_sampled_lm.py`
- `run_frozen_map_pose_support.py`
- `run_synthetic_active_pose.py`
- `run_synthetic_nominal_pose_factor.py`
- `run_synthetic_public_lm.py`
- `run_synthetic_public_motion.py`
- `run_synthetic_reference_camera_steps.py`
- `run_synthetic_rerender_input.py`
- `run_tanabata_shape_loss_pair.py`
- `run_tum_scored_batch.py`
- `score_tanabata_event_triplet_maps.py`
- `validate_orb_takes_by_triplets.py`
- `verify_ev_dataset_gt.py`
- `verify_ev_three_view_midpoint.py`
- `verify_factory_reference_depth.py`
- `verify_iteration_archives.py`
- `verify_synthetic_pose_trials.py`
- `verify_wall_pacing_on_fixed_features.py`

## 对原工程的模块依赖

- `romo_gs.color`
- `romo_gs.cuda_renderer`
- `romo_gs.deblurnerf`
- `romo_gs.evblender`
- `romo_gs.geometry`
- `romo_gs.losses`
- `romo_gs.mapper`
- `romo_gs.modp_render_control`
- `romo_gs.render`
- `romo_gs.run`
- `romo_gs.sequence`
- `scripts.audit_deblurnerf_batch`
- `scripts.audit_pose_alignment`
- `scripts.audit_training_views`
- `scripts.fit_modp_reprojection_gauge`
- `scripts.modp.reference_cameras`
- `scripts.prepare_evblender_event_frontend`
- `scripts.refine_shutter_from_map`
- `scripts.run_evblender_depthcov_pixel_index`
- `scripts.run_evblender_fixed_oracle_poses`
- `scripts.run_evblender_modp_iteration_budget`
- `scripts.run_modp_control`
- `scripts.run_modp_log_weight_control`
- `scripts.run_modp_sparse_depth_factorial`
- `scripts.run_synthetic_modp_current_frame_insertion`
- `scripts.run_synthetic_modp_iteration_budget`
- `scripts.run_synthetic_modp_table7_density`
- `scripts.score_modp_reprojection_gauge`
