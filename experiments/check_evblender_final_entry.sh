#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH" CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1 ROMO_ORB_CALIBRATED_BOOTSTRAP=1
review_dir=/home/gao/Documents/Codex/2026-11-20/new-chat/work
vendor="$review_dir/romo-sources"
cd /home/gao/Documents/RoMo-GS
export PYTHONPATH="$PWD:$review_dir:$PWD/.local-deps:$vendor/fused-ssim:$vendor/MODP:$vendor/MODP/DepthCov-Modified"
scene=/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender/blurfactory
dir=runs/validation/evblender-map-generation-smoke/factory-end-to-end
mkdir -p "$dir"
python -m romo_gs.deblurnerf track --scene "$scene" --evblender-metadata --realtime --orb "$vendor/orb-generation-bridge/romo_orb" --vocab "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" --features 8500 --fast-threshold 8 --min-fast 3 --output "$dir/track" > "$dir/track.log" 2>&1
python -m romo_gs.deblurnerf prepare --scene "$scene" --evblender-metadata --tracks "$dir/track" --output "$dir/input" --no-depth-cache --device cpu --alignment robust_orientation --depth-model "$vendor/MODP/DepthCov-Modified/models/scannet.ckpt" > "$dir/prepare.log" 2>&1
python -m scripts.run_modp_control --modp "$vendor/MODP" --manifest "$dir/input/sequence.json" --output "$dir/map" --width 0 --evaluation-width 0 --steps 25 --pose-opt-steps 8 --color-transfer gamma22 --pose-update paper --log-densification --extra-points 2600 --depthcov-preserve-aspect --full-resolution-optimization --analytic --refine-motion --motion-adam per-camera --full-lm --lm-residual huber_ssim --keyframe-interval 0 > "$dir/map.log" 2>&1
