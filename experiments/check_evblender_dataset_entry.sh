#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH" CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
review_dir=/home/gao/Documents/Codex/2026-11-20/new-chat/work
vendor="$review_dir/romo-sources"
dataset=/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender
cd /home/gao/Documents/RoMo-GS
export PYTHONPATH="$PWD:$review_dir:$PWD/.local-deps:$vendor/fused-ssim:$vendor/MODP:$vendor/MODP/DepthCov-Modified"
evroot=runs/validation/evblender-public-four
mkdir -p "$evroot"
phase="$1"
shift
for s in "$@"; do
  sub="$evroot/$s"
  mkdir -p "$sub"
  case "$phase" in
    track)
      ROMO_ORB_CALIBRATED_BOOTSTRAP=1 python -m romo_gs.deblurnerf track --scene "$dataset/$s" --evblender-metadata --realtime --orb-diagnostics --orb "$vendor/orb-bridge/romo_orb" --vocab "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" --features 8500 --fast-threshold 8 --min-fast 3 --output "$sub/track" > "$sub/track.log" 2>&1
      ;;
    prepare)
      python -m romo_gs.deblurnerf prepare --scene "$dataset/$s" --evblender-metadata --tracks "$sub/track" --output "$sub/input" --alignment robust_orientation --depth-model "$vendor/MODP/DepthCov-Modified/models/scannet.ckpt" --no-depth-cache > "$sub/prepare.log" 2>&1
      ;;
    map)
      python -m scripts.run_modp_control --modp "$vendor/MODP" --manifest "$sub/input/sequence.json" --output "$sub/map" \
        --width 0 --evaluation-width 0 --steps 25 --pose-opt-steps 8 --color-transfer gamma22 \
        --pose-update paper --log-densification --extra-points 2600 --depthcov-preserve-aspect \
        --full-resolution-optimization --analytic --refine-motion --motion-adam per-camera \
        --full-lm --lm-residual huber_ssim --keyframe-interval 0 > "$sub/map.log" 2>&1
      ;;
    *) exit 2 ;;
  esac
done
