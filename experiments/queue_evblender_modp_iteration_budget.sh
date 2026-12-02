#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
O="$T/evblender-modp-iteration-budget"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
mkdir -p "$O"
while ! test -s "$T/synthetic-modp-iteration-budget/paired-scores.json"; do
    pid="$(cat "$W/queue_synthetic_modp_iteration_budget.pid")"
    stat="$(ps -o stat= -p "$pid")"
    if test -z "$stat" || [[ "$stat" == Z* ]]; then echo "Synthetic budget queue stopped"; exit 1; fi
    sleep 10
done
options=(--baseline "$T/evblender-depthcov-pixel-index" --gauges "$T/evblender-public-four"
    --output "$O" --modp "$V/MODP")
for stage in map score; do
    python -u -m scripts.run_evblender_modp_iteration_budget "$stage" "${options[@]}" > "$O/$stage.log" 2>&1
done
