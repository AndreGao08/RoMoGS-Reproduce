#!/usr/bin/env bash
set -euo pipefail
cd /home/gao/Documents/RoMo-GS
W=/home/gao/Documents/Codex/2026-11-20/new-chat/work
V="$W/romo-sources"
T=runs/validation
O="$T/synthetic-modp-iteration-budget"
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH="$PWD:$V/fused-ssim:$V/MODP:$PWD/.local-deps:$V/MODP/DepthCov-Modified"
mkdir -p "$O"
while ! test -s "$T/synthetic-orb-blurred-lk/full-blurred/paired-scores.json"; do
    if ! kill -0 "$(cat "$W/queue_synthetic_orb_blurred_lk.pid")" 2>/dev/null; then
        echo "LK queue ended without the final scores"; exit 1
    fi
    sleep 5
done
options=(--projected-correct "$T/synthetic-orb-measured-sparse-depth"
    --archive "$T/synthetic-rgb-orb-triplets/maps" --output "$O" --modp "$V/MODP")
for arm in 50-pose8 100-pose8 100-pose32; do
    for stage in map score; do
        python -u -m scripts.run_synthetic_modp_iteration_budget "$stage" --arm "$arm" "${options[@]}" > "$O/$arm-$stage.log" 2>&1
    done
done
python - <<'PY'
import json
from pathlib import Path
o=Path('runs/validation/synthetic-modp-iteration-budget')
scenes={}
for score in sorted(o.glob('*/100-pose32/scores.json')):
    scene=score.parent.parent.name
    base=Path('runs/validation/synthetic-orb-measured-sparse-depth')/scene/'factorial-scores.json'
    arms={'25-pose8':json.loads(base.read_text())['scores']['projected-correct']}
    for label in ('50-pose8','100-pose8','100-pose32'):
        arms[label]=json.loads((o/scene/label/'scores.json').read_text())
    scenes[scene]=arms
assert len(scenes)==5
(o/'paired-scores.json').write_text(json.dumps(dict(scenes=scenes),indent=2,allow_nan=False)+'\n')
PY
