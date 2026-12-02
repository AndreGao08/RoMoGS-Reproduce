#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
O="$T/evblender-fixed-oracle-poses"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
steps="${1:-100}"
shift || true
for scene in "$@"; do
    mkdir -p "$O/$scene/$steps-steps"
    for stage in prepare map score; do
        python -u -m scripts.run_evblender_fixed_oracle_poses "$stage" --scene "$scene" --steps "$steps" --modp "$V/MODP" \
          --baseline "$T/evblender-depthcov-pixel-index" --gauges "$T/evblender-public-four" --output "$O" \
          >> "$O/$scene/$steps-steps/queue.log" 2>&1
    done
done
