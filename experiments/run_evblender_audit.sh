#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH" CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
review_dir=/home/gao/Documents/Codex/2026-11-20/new-chat/work
cd /home/gao/Documents/RoMo-GS
export PYTHONPATH="$PWD:$review_dir:$PWD/.local-deps:$review_dir/romo-sources/fused-ssim:$review_dir/romo-sources/MODP:$review_dir/romo-sources/MODP/DepthCov-Modified"
python "$review_dir/review_evblender_public_metadata.py" fit > "$review_dir/review_evblender_public_metadata_fit_correct.log" 2>&1
python "$review_dir/review_evblender_public_metadata.py" score > "$review_dir/review_evblender_public_metadata_score.log" 2>&1
