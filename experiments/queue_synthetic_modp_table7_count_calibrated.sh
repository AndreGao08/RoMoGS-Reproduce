#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
O="$T/synthetic-modp-table7-count-calibrated"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
mkdir -p "$O"
options=(--baseline "$T/synthetic-orb-measured-sparse-depth" --archive "$T/synthetic-rgb-orb-triplets/maps"
    --output "$O" --modp "$V/MODP" --calibrate-from "$T/synthetic-modp-table7-density")
python -u -m scripts.run_synthetic_modp_table7_density plan "${options[@]}" > "$O/plan.log" 2>&1
for stage in map score; do
    python -u -m scripts.run_synthetic_modp_table7_density "$stage" "${options[@]}" > "$O/$stage.log" 2>&1
done
