#!/usr/bin/env bash
# Compile the repository-owned front end against installed, read-only dependencies.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec python -m romo_gs.pipeline --help
fi
vendor=$(realpath "${ROMO_VENDOR_DIR:-$repo/third_party}")
build="$repo/build/orb"
export ROMO_VENDOR_DIR="$vendor"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo:$repo/.local-deps:$vendor/fused-ssim:$vendor/MODP:$vendor/MODP/DepthCov-Modified${PYTHONPATH:+:$PYTHONPATH}"
cmake -S scripts/orb -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DORB_SLAM3="$vendor/ORB_SLAM3" -DPangolin_DIR="$vendor/Pangolin/build/src" \
    -DCMAKE_PREFIX_PATH="${ROMO_CMAKE_PREFIX_PATH:-/usr}" -U Ceres_DIR -U glog_DIR -U gflags_DIR
cmake --build "$build" --parallel "${ROMO_BUILD_JOBS:-2}"
python -m romo_gs.check --device cpu
python -m romo_gs.check --device cuda
exec python -m romo_gs.pipeline "$@"
