#!/usr/bin/env bash
# Run Deblur-NeRF with upstream ORB-SLAM3 and online MODP DepthCov.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${ROMO_PYTHON:-python}"
vendor="${ROMO_VENDOR_DIR:-$PWD/third_party}"
export PATH="$(dirname "$(command -v "$python_bin")"):$PATH"
depth_cov="$vendor/MODP/DepthCov-Modified"
export PYTHONPATH="${PWD}/.local-deps:$depth_cov${PYTHONPATH:+:$PYTHONPATH}"
output="${1:?Specify a fresh experiment directory}"
shift
if [[ "$#" -eq 0 ]]; then
    set -- blurtanabata blurfactory blurpool blurwine blurcozy2room
fi
fps="${ROMO_TRACK_FPS:-5}"
features="${ROMO_TRACK_FEATURES:-8500}"
fast="${ROMO_TRACK_FAST:-8}"
min_fast="${ROMO_TRACK_MIN_FAST:-3}"
tracking_flags=()
if [[ "${ROMO_TRACK_CLAHE:-0}" == 1 ]]; then tracking_flags+=(--clahe); fi
if [[ "${ROMO_TRACK_REALTIME:-0}" == 1 ]]; then tracking_flags+=(--realtime); fi
mkdir -p "$output"
failed=0
for scene in "$@"; do
    bash -euo pipefail -c '
        python_bin="$1"; scene="$2"; vendor="$3"; output="$4"; model="$5"
        fps="$6"; features="$7"; fast="$8"; min_fast="$9"
        shift 9
        "$python_bin" -m romo_gs.deblurnerf track --scene "data/deblurnerf/$scene" \
            --orb "$vendor/orb-bridge/romo_orb" --vocab "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
            --features "$features" --fast-threshold "$fast" --min-fast "$min_fast" --fps "$fps" \
            --output "$output/$scene-orb" "$@"
        "$python_bin" -m romo_gs.deblurnerf prepare --scene "data/deblurnerf/$scene" \
            --tracks "$output/$scene-orb" --depth-model "$model" --no-depth-cache --fps "$fps" \
            --exposure-fraction 0.35 --output "$output/$scene-data"
        "$python_bin" -m romo_gs.run --manifest "$output/$scene-data/sequence.json" \
            --output "$output/$scene" --backend cuda --mode analytic --lm-solver full --lm-residual huber_ssim \
            --color-transfer gamma22 \
            --depthcov-model "$model" --width 0 --initial-points 11000 --spawn-points 3500 \
            --spawn-coverage-weight 0 \
            --steps 96 --bootstrap-steps 440 --bootstrap-frames 8 --window 18 --lpips \
            --pose-step-scale 0.065 --motion-step-scale 0.45 --camera-offset-penalty 0 --refine-anchor-velocity \
            --exposure-ms 20 --optimization-profile modp --modp-density --multiresolution
    ' _ "$python_bin" "$scene" "$vendor" "$output" "$depth_cov/models/scannet.ckpt" \
        "$fps" "$features" "$fast" "$min_fast" "${tracking_flags[@]}" > "$output/$scene.log" 2>&1 || {
        printf 'Incomplete scene %s, inspect %s/%s.log\n' "$scene" "$output" "$scene" >&2
        failed=1
    }
done
exit "$failed"
