#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH" CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
review_dir=/home/gao/Documents/Codex/2026-11-20/new-chat/work
vendor="$review_dir/romo-sources"
cd /home/gao/Documents/RoMo-GS
export PYTHONPATH="$PWD:$review_dir:$PWD/.local-deps:$vendor/fused-ssim:$vendor/MODP:$vendor/MODP/DepthCov-Modified"
evroot=runs/validation/evblender-factory-public-shutter
mkdir -p "$evroot"
for tag in "$@"; do
  data=runs/validation/evblender-factory-shutter-matched/adjacent-data
  override=()
  case "$tag" in
      explicit-20ms) override=(--exposure-ms 20) ;;
      metadata-explicit) override=(--exposure-ms 39.77272727272728) ;;
      metadata-default) ;;
      recorded-motion-orb) data=runs/validation/evblender-factory-shutter-matched/recorded-data; override=(--exposure-ms 39.77272727272728) ;;
      recorded-motion-known-midpoint) data=runs/validation/evblender-factory-pose-motion/midpoint-input-recorded; override=(--exposure-ms 39.77272727272728) ;;
      *) exit 2 ;;
  esac
  python -m scripts.run_modp_control --modp "$vendor/MODP" --manifest "$data/sequence.json" --output "$evroot/$tag" \
    --width 0 --evaluation-width 0 --steps 25 --pose-opt-steps 8 "${override[@]}" --color-transfer gamma22 \
    --pose-update paper --log-densification --extra-points 2600 --depthcov-preserve-aspect \
    --full-resolution-optimization --analytic --refine-motion --motion-adam per-camera \
    --full-lm --lm-residual huber_ssim --keyframe-interval 0 > "$evroot/$tag.log" 2>&1
done
