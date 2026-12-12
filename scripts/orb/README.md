# Native ORB-SLAM3 frontend

The tracker reads `images_1/000.png` through `033.png` once, in order, with 30 Hz timestamps. All 34 images enter tracking. Only covered blurred training frames supply landmark pixels and colors to the mapper.

For the direct path use `scripts/run_orb_romo.sh --stream --output outputs/live`. The live stream uses 4,000 features and a 1.23 pyramid scale factor. The separate capture command keeps its original 1.2 scale factor. A request from the mapper lets the tracker start the next input. This bounds overlap to one subsequent tracking call. Each packet contains the following data, flushed before that next call.

| File | Per-visit data |
|---|---|
| `orb_poses.tsv` | Input index, timestamp, state, map ID and the inverse of the pose returned by `TrackMonocular` on success |
| `orb_landmarks.tsv` | Input index, map ID, world XYZ and observed pixel coordinates |
| `orb_poses.tsv.updates.tsv` | Visit, map ID, **earlier** keyframe index, current keyframe center and camera-to-world quaternion in xyzw order |

`--captures` replays these files. Older captures without the update file retain their original camera bases. The mapper accepts only training keyframe revisions published at training visits. It retains the raw trajectory for scoring. The direct path uses the repository's snapshot patch and enables the [calibrated monocular initialization patch](calibrated-bootstrap.patch) except on Cozy2Room. It uses the request protocol and a 33 ms minimum interval. The historical `run` and `prepare` commands below use the final trajectory.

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

The frontend uses 4,000 features and FAST thresholds 12/5. Historical captures use wall-clock delivery intervals of 1,000 ms for Factory and Tanabata and 500 ms elsewhere. Cozy2Room uses `--no-calibrated-bootstrap`. Thread scheduling can change fresh tracks. Replay uses the recorded trajectory and its original image paths. [Camera calibration](../../configs/deblurnerf-intrinsics.json)

## Building dependencies

On a new Linux machine, install Git, CMake, a CUDA 12.1 toolkit and compatible C++ compiler, OpenCV and Eigen headers, and the OpenGL, GLEW and X11 development packages. In a dedicated Python 3.10 environment, run the following commands from the repository root. The build script pins and patches the native and Python dependencies in `third_party/`. Set `ROMO_BUILD_VENDOR_DIR` to use a different empty directory. [Dependency build script](../build_dependencies.sh)

```bash
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
CUDA_HOME=/usr/local/cuda-12.1 ROMO_PYTHON="$(command -v python)" scripts/build_dependencies.sh
export ROMO_VENDOR_DIR="$PWD/third_party"
```
