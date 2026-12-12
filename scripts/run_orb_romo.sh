#!/usr/bin/env bash
# Compile the repository-owned front end against installed, read-only dependencies.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
entry=romo_gs.pipeline
if [[ ${1:-} == --stream ]]; then
    entry=romo_gs.stream
    shift
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec python -m "$entry" --help
fi
vendor=$(realpath "${ROMO_VENDOR_DIR:-$repo/third_party}")
build="$repo/build/orb"
export ROMO_VENDOR_DIR="$vendor"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$repo:$repo/.local-deps:$vendor/fused-ssim${PYTHONPATH:+:$PYTHONPATH}"
# Replaying saved tracks uses only the Python capture-preparation path.
build_tracker=true
for arg in "$@"; do
    case "$arg" in
        --captures|--captures=*|--resume) build_tracker=false; break ;;
    esac
done
if [[ $build_tracker == true ]]; then
    cmake -S scripts/orb -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DORB_SLAM3="$vendor/ORB_SLAM3" -DPangolin_DIR="$vendor/Pangolin/build/src" \
        -DCMAKE_PREFIX_PATH="${ROMO_CMAKE_PREFIX_PATH:-/usr}"
    cmake --build "$build" --parallel "${ROMO_BUILD_JOBS:-2}"
fi
python -m romo_gs.check --device cpu
python -m romo_gs.check --device cuda
exec python -m "$entry" "$@"
