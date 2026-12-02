#!/usr/bin/env bash
set -euo pipefail
W="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
V="$W/romo-sources"
cd /home/gao/Documents/RoMo-GS
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
ulimit -s 65536
exec taskset -c 24-27 python -u "$W/run_tanabata_event_triplet_maps.py" "${1:-queue}"
