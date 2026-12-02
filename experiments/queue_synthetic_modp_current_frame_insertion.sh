#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
O="$T/synthetic-modp-current-frame-insertion"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
mkdir -p "$O"
while ! test -s "$T/synthetic-modp-table7-count-calibrated/paired-scores.json"; do
    pid="$(cat "$W/queue_synthetic_modp_table7_count_calibrated.pid")"
    stat="$(ps -o stat= -p "$pid")" || true
    if test -z "$stat" || [[ "$stat" == Z* ]]; then echo "Count calibrated queue stopped"; exit 1; fi
    sleep 5
done
options=(--baseline "$T/synthetic-orb-measured-sparse-depth" --archive "$T/synthetic-rgb-orb-triplets/maps"
    --output "$O" --modp "$V/MODP")
for stage in map score; do
    python -u -m scripts.run_synthetic_modp_current_frame_insertion "$stage" "${options[@]}" > "$O/$stage.log" 2>&1
done
