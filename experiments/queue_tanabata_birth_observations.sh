#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
O="$T/synthetic-modp-tanabata-birth-audit"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
mkdir -p "$O"
while ! test -s "$T/evblender-modp-1000-iteration/paired-scores.json"; do
    stat="$(ps -o stat= -p "$(cat "$W/queue_modp_1000.pid")")" || true
    if test -z "$stat" || [[ "$stat" == Z* ]]; then echo "1000 queue stopped"; exit 1; fi
    sleep 10
done
for label in 25-pose8 100-pose8; do
    mkdir -p "$O/blurtanabata/$label"
    touch "$O/blurtanabata/$label/record-gaussian-births.request"
    python -u -m scripts.run_synthetic_modp_iteration_budget map --scene blurtanabata --arm "$label" \
      --modp "$V/MODP" --output "$O" --projected-correct "$T/synthetic-orb-measured-sparse-depth" \
      --archive "$T/synthetic-rgb-orb-triplets/maps" >> "$O/queue.log" 2>&1
done
