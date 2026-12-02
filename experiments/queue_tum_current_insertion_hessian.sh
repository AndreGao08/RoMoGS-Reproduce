#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
D=runs/validation/tum-current-insertion-hessian-regression
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
python -u -m scripts.run_modp_control --modp "$V/MODP" --manifest "$D/sequence.json" --output "$D/map" \
  --analytic --exposure-ms 0 --color-transfer encoded --pose-update paper --pose-opt-steps 8 --steps 10 \
  --startup-keyframes 8 --extra-points 1000 --keyframe-interval 0 --width 320 --full-resolution-optimization \
  --current-keyframe-insertion --audit-adam-budget --full-lm --lm-residual huber_ssim --log-densification \
  --hessian-prune-ratio .05 --hessian-prune-interval 16 --depthcov-preserve-aspect --skip-held-out-evaluation > "$D/map.log" 2>&1
