#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
V=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
F=runs/validation/evblender-public-four
O=runs/validation/evblender-depthcov-pixel-index
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
python=/home/gao/anaconda3/envs/exploration/bin/python
while ! test -s runs/validation/synthetic-orb-measured-sparse-depth/factorial-scores.json; do sleep 5; done
mkdir -p "$O"
for stage in map score; do
   "$python" -u -m scripts.run_evblender_depthcov_pixel_index "$stage" --modp "$V/MODP" --output "$O"      --scene blurfactory runs/validation/evblender-factory-public-shutter/metadata-default "$F/blurfactory/training-pixel-gauge.json"      --scene bluroutdoorpool "$F/bluroutdoorpool/equalized-8500/map" "$F/bluroutdoorpool/equalized-8500/training-pixel-gauge.json"      --scene blurtanabata "$F/blurtanabata/single-map/map" "$F/blurtanabata/single-map/training-pixel-gauge.json"      --scene blurwine "$F/blurwine/map" "$F/blurwine/training-pixel-gauge.json" > "$O/$stage.log" 2>&1
done
