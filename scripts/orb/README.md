# Native ORB-SLAM3 frontend

The tracker reads `images_1/000.png` through `033.png` once, in order, with 30 Hz timestamps. All 34 images enter tracking. Only covered blurred training frames supply landmark pixels and colors to the mapper.

For the direct path use `scripts/run_orb_romo.sh --stream --output outputs/live`. The native process publishes a packet after flushing each pose and its current map points. A request from the mapper lets the tracker start the next input. This bounds overlap to one subsequent tracking call. The camera-to-world transform in `orb_poses.tsv` is the inverse of the returned world-to-camera transform. `--captures` replays that file and `orb_landmarks.tsv`. The historical `run` and `prepare` commands below use a different, final-trajectory protocol.

From the repository root, build the tracker against the patched ORB-SLAM3 checkout, Pangolin, Eigen and OpenCV 4.4 or later. The pipeline wrapper performs this build automatically. [Pipeline quick start](../../README.md#quick-start)

```bash
vendor=${ROMO_VENDOR_DIR:-"$PWD/third_party"}
cmake -S scripts/orb -B build/orb -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/usr \
  -DORB_SLAM3="$vendor/ORB_SLAM3" -DPangolin_DIR="$vendor/Pangolin/build/src"
cmake --build build/orb --parallel 2
python -m romo_gs.orb_frontend run --scene data/deblurnerf/blurwine --output outputs/wine-frontend \
  --tracker build/orb/romo_orb --vocabulary "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt"
```

`run` saves the native record in `capture/`. Preparation reads the final EuRoC trajectory, fills missing poses from gauge-aligned native keyframes, and triangulates training tracks. The first training center sets the origin and its median landmark depth sets the scale to 2. The mapper reads `input/sequence.json` and the per-training-frame `landmarks_*.npy` arrays. Use `capture` to record only, or reuse a record with the following command.

```bash
python -m romo_gs.orb_frontend prepare --scene data/deblurnerf/blurwine \
  --capture outputs/wine-frontend/capture --output outputs/wine-prepared
```

The frontend uses 4,000 features and FAST thresholds 12/5. Wall-clock delivery intervals are 1,000 ms for Factory and Tanabata and 500 ms elsewhere. Cozy2Room uses `--no-calibrated-bootstrap`. Thread scheduling can change fresh tracks. Replay uses the recorded trajectory and its original image paths. [Camera calibration](../../configs/deblurnerf-intrinsics.json)

## Building dependencies

On a new Linux machine, install Git, CMake, a CUDA 12.1 toolkit and compatible C++ compiler, OpenCV and Eigen headers, and the OpenGL, GLEW and X11 development packages. In a dedicated Python 3.10 environment, run the following commands from the repository root. The build script pins and patches the native and Python dependencies in `third_party/`. Set `ROMO_BUILD_VENDOR_DIR` to use a different empty directory. [Dependency build script](../build_dependencies.sh)

```bash
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
CUDA_HOME=/usr/local/cuda-12.1 ROMO_PYTHON="$(command -v python)" scripts/build_dependencies.sh
export ROMO_VENDOR_DIR="$PWD/third_party"
```
