#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
V=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
T=runs/validation
O="$T/synthetic-modp-literal-log-ssim"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
test -s "$T/evblender-depthcov-pixel-index/paired-scores.json"
mkdir -p "$O"
for stage in map score; do
    python -u -m scripts.run_modp_log_weight_control "$stage" --modp "$V/MODP" \
       --baseline "$T/synthetic-orb-measured-sparse-depth" --archive "$T/synthetic-rgb-orb-triplets/maps" \
       --output "$O" > "$O/$stage.log" 2>&1
done
