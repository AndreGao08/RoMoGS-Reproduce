#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
arm=1000-pose8
for protocol in synthetic evblender; do
  O="$T/$protocol-modp-1000-iteration"
  mkdir -p "$O"
  if [[ "$protocol" == synthetic ]]; then
    options=(--projected-correct "$T/synthetic-orb-measured-sparse-depth" --archive "$T/synthetic-rgb-orb-triplets/maps")
    scenes=(blurfactory blurtanabata blurpool blurwine blurcozy2room)
  else
    options=(--baseline "$T/evblender-depthcov-pixel-index" --gauges "$T/evblender-public-four")
    scenes=(blurfactory bluroutdoorpool blurtanabata blurwine)
  fi
  for scene in "${scenes[@]}"; do
    mkdir -p "$O/$scene"
    for stage in map score; do
      python -u -m "scripts.run_${protocol}_modp_iteration_budget" "$stage" --scene "$scene" --arm "$arm" \
        --modp "$V/MODP" --output "$O" "${options[@]}" >> "$O/$scene/queue.log" 2>&1
    done
  done
  python - "$O" "$protocol" "$arm" "${scenes[@]}" <<'PY'
from pathlib import Path
from sys import argv
from scripts.fit_modp_reprojection_gauge import load, save
out, protocol, arm = Path(argv[1]), argv[2], argv[3]
results = {}
for scene in argv[4:]:
    base = (Path('runs/validation/synthetic-orb-measured-sparse-depth') / scene / 'factorial-scores.json'
            if protocol == 'synthetic' else Path('runs/validation/evblender-depthcov-pixel-index') / scene / 'paired-scores.json')
    original = load(base)
    baseline = original['scores']['projected-correct'] if protocol == 'synthetic' else original['pixel_index']
    results[scene] = {'25-pose8': baseline, arm: load(out / scene / arm / 'scores.json')}
save(out / 'paired-scores.json', dict(protocol=protocol, scenes=results))
PY
done
