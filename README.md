# Native ORB-SLAM3 + RoMo-GS

A moving camera sweeps each projected Gaussian across the image. **Online mapping approximates the sweep with one mass-preserving ellipse. Offline bundle adjustment integrates the same sweep along a line.** Both stages share a camera midpoint and one six-dimensional shutter motion per training frame. Zero exposure gives a sharp view.

![Sharp, integrated and moment-matched Gaussian profiles at three sweep lengths](docs/validation/shutter-profiles.svg)

[中文流程图解与渲染示例](docs/pipeline.zh.md) · [中文方法推导与取舍](docs/stream-method.zh.md) · [Paired evaluation](docs/validation/relative-results.md) · [Live tracker](romo_gs/orb_stream.py) · [Online updates](romo_gs/stream_mapping.py) · [Offline BA](romo_gs/refine.py)

## Quick start

Use the [dependency build instructions](scripts/orb/README.md#building-dependencies) or the local environment below. Put `--stream` first. Choose a fresh directory. Add `--scene blurwine` for a single scene.

<details>
<summary>Local benchmark environment</summary>

```bash
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1
export TORCH_CUDA_ARCH_LIST=8.9
export ROMO_VENDOR_DIR=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
export PYTHONPATH="$PWD:$PWD/.local-deps:$ROMO_VENDOR_DIR/fused-ssim${PYTHONPATH:+:$PYTHONPATH}"
```

</details>

```bash
# Live tracking, 52 updates per mapped frame, only the online snapshot.
scripts/run_orb_romo.sh --stream --output outputs/my-live-run

# Continue the same map. The online snapshot is immutable.
scripts/run_orb_romo.sh --stream --resume --output outputs/my-live-run --refine-steps 10000

# Or collect, refine and score both snapshots in one command.
scripts/run_orb_romo.sh --stream --output outputs/my-paired-run --refine-steps 10000

# Optional diagnostic in the configured environment. Writes one small JSON file.
python -m scripts.validate_shutter outputs/my-paired-run
```

Each frame starts at the **current TrackMonocular return** in ORB coordinates. The stream retains that original pose. If local BA revises an earlier training keyframe, its replay camera and all Gaussian centers initialized from that view follow the new pose. Other training frames follow the latest available training keyframe through a fixed relative transform until they receive a keyframe pose of their own. The centers use source-camera rays and log depth until export. The tracker skips uninitialized visits and the mapper stops on loss of its active map. The existing [ORB-SLAM3 patches](scripts/orb/README.md) provide frame snapshots and calibrated two-view initialization, the latter disabled for Cozy2Room.

Tracking sees every input, including the test frames. Only covered blurred training images enter the photometric loss. The stream never reads a final EuRoC trajectory or uses full-sequence triangulation. Native scores use the original test cameras. Fitted scores use the same test image for camera optimization and scoring, with the map frozen.

Use `--no-eval` to skip both at-arrival predictions and post-run scores. A later report can score the frozen map. Recreating the arrival predictions requires replaying the stream. Use `--captures outputs/my-live-run` with a new output directory to replay the saved frame packets. Replay timing excludes tracking. If interrupted, use `--resume --scene NAME` for each unfinished scene and regenerate the full report with `python -m romo_gs.report --experiment outputs/my-live-run` in the configured environment. The two snapshots live in `SCENE/map/online-before-global/` and `SCENE/map/` respectively. The report labels the latter as offline and preserves the JSON key `refined`.

## Direct ORB results

[Latest paired run](docs/validation/relative-results.md) · [Fixed-packet comparisons](docs/validation/stream-optimization.json) · [Earlier 46-step run](docs/validation/stream-results.md) · [40-step run](docs/validation/anchor-results.md) · [First direct baseline](docs/validation/direct-orb-results.md)

The live 52-step run on an RTX 4090 D and i9-14900KF took 12.815 s for 170 inputs and 142 mapped frames at 600 × 400. Throughput was **13.27 input FPS and 11.08 mapped FPS**. Every scene exceeded 10 mapped FPS (10.74–11.51). The pooled P95 completion interval was 111.9 ms. Timing includes tracking, loading, GPU-synchronized mapping and rendering at test-frame arrival. It excludes 2.67–2.84 s of per-scene setup, final export, BA and scoring.

**At frame arrival** the map rendered 19.510 dB PSNR, 0.592 SSIM and 0.334 LPIPS at the direct ORB pose. These predictions used only previous training frames. Tracking saw the current image. Ground-truth pixels were read for scoring after mapping. In two fixed-packet replays, propagating the previous training camera's correction to a new view improved mean PSNR by 0.88 dB in each run. This optional inference path uses `mapper.sharp(view, transfer=True)`. The live benchmark keeps the original pose.

The following scores evaluate **end-of-stage maps**, which also saw later training views.

| Five-scene PSNR in dB | Original ORB | Transferred correction | Fitted to test RGB | Cumulative s / scene |
|---|---:|---:|---:|---:|
| Online | 20.518 | 22.552 | 24.257 | 2.56 |
| Offline, 10,000 BA steps | 21.008 | 23.470 | 27.071 | 130.25 |

Frame 0 lacks a direct pose in every scene. The report averages frames 8, 16, 24 and 32 within each scene and weights scenes equally. Transfer interpolates two training camera corrections, including one from a later frame. Fitting and scoring on the same test RGB measures map quality after alignment. We use the [published RoMo-GS and BAD-Gaussians results](https://arxiv.org/html/2610.24605v1#S4.T1) as online and offline references, respectively. Camera protocols and test coverage differ. Historical runs below used full-sequence trajectories and 24 test views.

The offline fitted average fell by 0.36 dB from the previous live run. Tanabata fell from 22.758 to 20.470 dB. Repeating that scene with the previous ORB packets and the new mapper yielded 22.992 dB after BA. This separate [fixed-input test](docs/validation/stream-optimization.json) is excluded from the live average.

For the frozen online map, modeling the shutter raises training-view PSNR against blurred RGB from 25.010 to 29.042 dB. On the frozen offline map, the integral scores 36.532 dB, compared with 34.268 dB for the ellipse. These [training-view diagnostics](docs/validation/relative-shutter.json) measure how well each observation model explains its training inputs.

<details>
<summary>Historical MODP and ODE baselines, results and reproduction commands</summary>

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

Use the environment in [Quick start](#quick-start). Run each command from the repository root and choose a new output directory.

```bash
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

</details>
