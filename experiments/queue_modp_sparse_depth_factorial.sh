#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
V=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
R=runs/validation/synthetic-rgb-orb-triplets/maps
O=runs/validation/synthetic-orb-measured-sparse-depth
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
python=/home/gao/anaconda3/envs/exploration/bin/python
for stage in map score; do
   "$python" -u -m scripts.run_modp_sparse_depth_factorial "$stage" --modp "$V/MODP" --archive "$R" --output "$O"      > "$O/$stage.log" 2>&1
done
