set -euo pipefail
cd /home/gao/Documents/RoMo-GS
export ROMO_PYTHON=/home/gao/anaconda3/envs/exploration/bin/python
export ROMO_VENDOR_DIR=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
export EVBLENDER_DATASET=/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender
export ROMO_ORB_BRIDGE="$ROMO_VENDOR_DIR/orb-generation-bridge/romo_orb"
export ROMO_ORB_CALIBRATED_BOOTSTRAP=1
export PATH="$(dirname "$ROMO_PYTHON"):$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=2
export PYTHONPATH="$PWD:$ROMO_VENDOR_DIR/fused-ssim:$ROMO_VENDOR_DIR/MODP:$PWD/.local-deps:$ROMO_VENDOR_DIR/MODP/DepthCov-Modified"

run_root=runs/validation/evblender-map-generation-smoke/end-to-end
for scene in blurfactory; do
  target="$run_root/$scene"
  track_args=()
  if [[ "$scene" == bluroutdoorpool ]]; then
    track_args+=(--clahe)
  fi
  OMP_NUM_THREADS=1 "$ROMO_PYTHON" -m romo_gs.deblurnerf track \
    --scene "$EVBLENDER_DATASET/$scene" --evblender-metadata --realtime \
    --orb "$ROMO_ORB_BRIDGE" --vocab "$ROMO_VENDOR_DIR/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
    --features 8500 --fast-threshold 8 --min-fast 3 "${track_args[@]}" --output "$target/track" || break

  "$ROMO_PYTHON" -m romo_gs.deblurnerf prepare \
    --scene "$EVBLENDER_DATASET/$scene" --evblender-metadata --tracks "$target/track" \
    --output "$target/input" --no-depth-cache --device cpu --motion-init adjacent \
    --alignment robust_orientation \
    --depth-model "$ROMO_VENDOR_DIR/MODP/DepthCov-Modified/models/scannet.ckpt" || break

  "$ROMO_PYTHON" -m scripts.run_modp_control --modp "$ROMO_VENDOR_DIR/MODP" \
    --manifest "$target/input/sequence.json" --output "$target/map" \
    --width 0 --evaluation-width 0 --steps 25 --pose-opt-steps 8 --startup-keyframes 8 \
    --pose-update paper --analytic --color-transfer gamma22 --refine-motion --motion-adam per-camera \
    --full-lm --lm-residual huber_ssim --log-densification --extra-points 2600 \
    --depthcov-preserve-aspect --full-resolution-optimization --keyframe-interval 0 || break
done
