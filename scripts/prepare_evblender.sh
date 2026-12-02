#!/usr/bin/env bash
# Read the local dataset and local Depth Anything checkpoint. No data is fetched.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset="${1:?Ev-DeblurNeRF-Blender root directory required}"
depth_model="${2:?Local Depth Anything V2 checkpoint directory required}"
python_bin="${ROMO_PYTHON:-python}"
data_dir="${ROMO_DATA_DIR:-data}"
shift 2
if [[ "$#" -eq 0 ]]; then
    set -- blurtanabata blurfactory bluroutdoorpool blurwine
fi
mkdir -p "$data_dir"
for scene in "$@"; do
    "$python_bin" -m romo_gs.evblender --scene "$dataset/$scene" \
        --depth-model "$depth_model" --output "$data_dir/$scene" \
        2>&1 | tee "$data_dir/prep-$scene.log"
done
