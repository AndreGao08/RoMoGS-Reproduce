# Native ORB-SLAM3 + RoMo-GS

A moving camera spreads each projected Gaussian over its exposure path. The online mapper replaces that sweep with one mass-preserving ellipse. Offline photometric bundle adjustment continues the saved map, camera midpoints and shutter velocities using nonlinear exposure integration. Both maps render sharp views at zero exposure.

[中文方法推导与取舍](docs/stream-method.zh.md) · [Paired evaluation](docs/validation/direct-orb-results.md) · [Live tracker](romo_gs/orb_stream.py) · [Online updates](romo_gs/stream_mapping.py) · [Offline BA](romo_gs/offline_ode.py)

## Quick start

Use the [reference environment](#reproduce-the-historical-baselines) or [build dependencies](scripts/orb/README.md#building-dependencies). Put `--stream` first. Choose a fresh directory. Add `--scene blurwine` for a single scene.

```bash
# Live tracking, 40 updates per mapped frame, only the online snapshot.
scripts/run_orb_romo.sh --stream --output outputs/my-live-run

# Continue the same map. The online snapshot is immutable.
scripts/run_orb_romo.sh --stream --resume --output outputs/my-live-run --refine-steps 5000

# Or collect, refine and score both snapshots in one command.
scripts/run_orb_romo.sh --stream --output outputs/my-paired-run --refine-steps 5000
```

The stream uses the **current TrackMonocular return** in ORB coordinates. It skips uninitialized visits and stops on loss of the active map. Tracking sees every input, including the test frames. The mapper receives only covered blurred training views. The final EuRoC trajectory and a full-sequence triangulation are unnecessary. Native scores use the original test cameras. Fitted scores use each test image both for pose optimization and scoring, with the map frozen.

Use `--no-eval` to avoid test fitting during collection. Use `--captures outputs/my-live-run` with a new output directory to replay the saved frame packets. Replay timing excludes tracking. If interrupted, use `--resume --scene NAME` for each unfinished scene and regenerate the full report with `python -m romo_gs.report --experiment outputs/my-live-run` in the configured environment. The two snapshots live in `SCENE/map/online-before-global/` and `SCENE/map/` respectively. The report labels the latter as offline and preserves the JSON key `refined`.

## Direct ORB results

The five live runs on an RTX 4090 D and an i9-14900KF processed 170 visits in 12.71 seconds including tracking, input preparation and synchronized updates. This gives **13.38 input FPS** and **11.17 mapped training FPS** across 142 covered training frames. The pooled P95 interval was 103.8 ms. Tanabata averaged 9.93 mapped FPS. Setup, final export, BA and scoring are excluded. These measurements cover short 600 × 400 sequences with a fixed capacity of 64,000 Gaussians.

| Five-scene mean PSNR (dB) | Original ORB test pose | Transferred correction | Fitted to test image | Cumulative seconds / scene |
|---|---:|---:|---:|---:|
| Online | 18.468 | 20.768 | 22.189 | 2.54 |
| Offline, 5,000 BA steps | 18.205 | 22.120 | 24.848 | 76.47 |

The post-run transfer diagnostic interpolates the neighboring training-camera corrections without fitting to test RGB. It requires the next training camera. Offline refinement improves LPIPS under all three evaluations, but PSNR at unchanged native test poses drops by 0.263 dB. These results fall short of the BAD-Gaussians reference below.

The historical tables below use a different protocol. They start from a trajectory exported after the entire sequence, re-triangulate training observations and cover 24 test views. Live mapping covers 20 views and uses the immediate raw poses. A reset during the first Tanabata acquisition invalidated its coordinate system. The paired report uses the next uninterrupted run. See the paired evaluation for individual timings, test coverage and image quality.

## Historical training modes

| Trainer | Exposure model | Initialization and appearance | Optimization and snapshots |
|---|---|---|---|
| Online (default) | Linear (default) | ORB landmarks and DepthCov insertion, SH-0 | MODP keyframe mapping with analytic exposure integration, midpoint pose and velocity updates. Save the online map, then refine the map and motion for 400 updates. |
| Online | ODE | Same insertion schedule and SH-0 | A single ODE compensator learns midpoint and shutter corrections around the frozen ORB pose and finite-difference velocity. Global refinement fixes the training midpoints by default. |
| Offline | ODE | Merged training-only ORB landmarks, progressive SH-0 through SH-3 | Jointly optimize the map, camera midpoints and shutter trajectories for 30,000 shuffled single-frame updates. Save at 15,000 and 30,000 updates. |

Both ODE modes pin the first training midpoint. A shared vector field and per-frame codes integrate residual twists in both shutter directions from each midpoint. The renderer projects five RK4 pose nodes, subdivides the quadratic image trajectories, and integrates each Gaussian's exposure with five-point Gauss–Legendre quadrature before a single front-to-back compositing pass. The default CUDA path uses up to eight segments per Gaussian, 8×8 tiles, a 3.5-standard-deviation radius, a combined-alpha cutoff of 1/255 and a transmission threshold of 1e-5. [Compensator and trajectory geometry](romo_gs/ode.py) · [Single-pass rasterizer](romo_gs/cuda/ode_rasterize.cu)

Offline training starts from zero base shutter velocity. Adaptive density control uses the larger of the camera bounding radius and the median training-landmark distance from the camera centroid for scale thresholds and the position learning rate. The midpoint translation learning rate uses the camera radius. Periodic opacity resets are disabled by default. [Offline trainer](romo_gs/offline_ode.py) · [Online MODP trainer](romo_gs/online_mapping.py) · [DepthCov insertion](romo_gs/keyframe_insertion.py) · [ORB capture preparation](romo_gs/orb_frontend.py)

## Historical Deblur-NeRF Synthetic validation

**Table 1. Equal-weight five-scene means.** Repository rows use seed 7 and the same saved ORB captures. Fitted scores use each covered sharp image to optimize and score its test camera with the map frozen. The evaluation covers 24 of 25 official views because Factory frame 0 lacks a native test pose. Map time is cumulative per scene and excludes test-camera fitting. Repository runs used an RTX 4090 D. Published rows use the RoMo-GS authors’ protocol and RTX A6000. [RoMo-GS Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

| Method and snapshot | Sharp PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Gaussians | Map / train s |
|---|---:|---:|---:|---:|---:|
| Deblurring 3DGS (published) | 24.174 | 0.768 | 0.097 | 168,837 | 623.92 |
| BAGS (published) | 24.606 | 0.767 | 0.090 | 141,271 | 1,938.75 |
| GSOM (published) | 22.895 | 0.775 | 0.274 | 121,553 | 1,431.63 |
| CoMoGaussian (published) | 23.650 | 0.748 | 0.102 | 55,845 | 6,203.25 |
| BAD-Gaussians (published reference) | 28.367 | 0.903 | 0.055 | 261,602 | 2,073.03 |
| RoMo-GS (published) | 25.148 | 0.799 | 0.179 | 75,813 | 41.68 |
| Online linear, before global refinement | 24.322 | 0.768 | 0.191 | 76,576 | 175.8 |
| Online linear, refined | 25.008 | 0.793 | 0.169 | 76,576 | 195.2 |
| Online Pure ODE v2, before global refinement | 25.045 | 0.792 | 0.172 | 76,481 | 332.6 |
| Online Pure ODE v2, refined | 25.564 | 0.813 | 0.156 | 76,481 | 367.2 |
| Offline SH-3 ODE, 15k | 28.330 | 0.890 | 0.079 | 300,000 | 826.0 |
| Offline SH-3 ODE, 30k | 28.520 | 0.891 | 0.069 | 300,000 | 1,795.9 |

The offline 30k fitted PSNR exceeds the published BAD-Gaussians reference by 0.153 dB. BAD-Gaussians has higher SSIM and lower LPIPS in the published comparison. At the unmodified native ORB test poses, offline 30k averages 21.908 dB. The archived reports give both pose modes at each snapshot. [Linear baseline](docs/validation/orb-romo-results.md) · [Online Pure ODE v2](docs/validation/orb-ode-online-results.md) · [Offline SH-3 ODE](docs/validation/orb-ode-offline-results.md)

**Table 2. Offline SH-3 ODE at 30,000 updates (b4d0eb6).** Pose RMSE uses independent training-camera similarity alignments. Center error is a percentage of the bounding-box diagonal of the official training camera centers.

| Scene | Native PSNR | Fitted PSNR | Fitted SSIM | Fitted LPIPS | Gaussians | Map s | Train center % initial → final | Train rotation ° initial → final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cozy2Room | 24.903 | 32.297 | 0.956 | 0.027 | 300,000 | 1,825.0 | 0.9879 → 0.2290 | 0.3240 → 0.0998 |
| Factory | 18.807 | 23.592 | 0.780 | 0.147 | 300,000 | 1,905.5 | 4.6243 → 3.4275 | 1.7239 → 1.2676 |
| Pool | 26.239 | 32.498 | 0.915 | 0.053 | 300,000 | 1,628.0 | 2.3290 → 0.3706 | 1.3246 → 0.2798 |
| Tanabata | 18.509 | 26.498 | 0.894 | 0.060 | 300,000 | 1,804.2 | 4.5168 → 3.0842 | 0.9215 → 0.4942 |
| Wine | 21.083 | 27.715 | 0.912 | 0.059 | 300,000 | 1,817.0 | 0.3763 → 0.1149 | 0.0928 → 0.0305 |

## Reproduce the historical baselines

Use the reference environment below or follow the [dependency build instructions](scripts/orb/README.md#building-dependencies). Run each command from the repository root and choose a new output directory.

```bash
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1
export TORCH_CUDA_ARCH_LIST=8.9
export ROMO_VENDOR_DIR=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
captures=runs/orb34-forward-audit-20261207/matched-a
```

Replay the five scenes with the **online Pure ODE** trainer.

```bash
scripts/run_orb_romo.sh --data data/deblurnerf --seed 7 --captures "$captures" \
  --trainer online --exposure-model ode --output outputs/replay-online-ode
```

Replay the same captures with the **offline SH-3 ODE** trainer.

```bash
scripts/run_orb_romo.sh --data data/deblurnerf --seed 7 --captures "$captures" \
  --trainer offline --exposure-model ode --iterations 30000 --sh-degree 3 \
  --output outputs/replay-offline-ode
```

For the linear baseline, use `--trainer online --exposure-model linear` or omit both flags. Add `--scene blurwine` to select a single scene. Omit `--captures` to build the tracker and record fresh reusable captures. The wrapper runs the CPU and CUDA checks before mapping. Use `scripts/run_orb_romo.sh --help` to see the controls for each trainer.

Each run writes `summary.md` and `results.json`. The JSON stage keys are `online` and `refined` for both trainers. They identify the intermediate and final checkpoints, respectively. For ODE runs, each snapshot includes its settings in `control.json` and the five residual body twists, base shutter velocity, and frame codes in `camera_motion.json`. [Frozen-map scoring](romo_gs/test_pose_eval.py) · [Report generation](romo_gs/report.py)
