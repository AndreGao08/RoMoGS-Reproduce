#!/usr/bin/env bash
# Read the local prepared manifests and run the same mapping schedule across modes.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:-runs/evblender}"
preset="${2:-all}"
python_bin="${ROMO_PYTHON:-python}"
data_dir="${ROMO_DATA_DIR:-data}"
case "$preset" in
    main|ablation|all) ;;
    *) printf 'Expected main, ablation or all; received %s\n' "$preset" >&2; exit 2 ;;
esac
mkdir -p "$output"

run_case() {
    local scene="$1" label="$2"
    shift 2
    "$python_bin" -m romo_gs.run --manifest "$data_dir/$scene/sequence.json" \
        --output "$output/$label" --width 240 --steps 18 --bootstrap-steps 64 \
        --initial-points 2600 --spawn-points 400 --lpips "$@" \
        2>&1 | tee "$output/$label.log"
}

if [[ "$preset" == all || "$preset" == main ]]; then
    for scene in blurtanabata blurfactory bluroutdoorpool blurwine; do
        run_case "$scene" "$scene-analytic" --mode analytic
    done
fi

if [[ "$preset" == all || "$preset" == ablation ]]; then
    run_case blurtanabata tanabata-static --mode sharp
    run_case blurtanabata tanabata-sampled5 --mode sampled --samples 5
    run_case blurtanabata tanabata-sampled10 --mode sampled --samples 10
    run_case blurtanabata tanabata-prune05 --prune-ratio 0.05
    run_case blurtanabata tanabata-prune10 --prune-ratio 0.10
    run_case blurtanabata tanabata-no-lm --lm-points 0
    run_case blurtanabata tanabata-fixed-camera --fixed-camera
fi
