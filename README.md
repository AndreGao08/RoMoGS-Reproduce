# Native ORB-SLAM3 + RoMo-GS

**Integrate changing visibility with one sort.** A foreground Gaussian can reveal a background pixel without swapping depth order. We keep four transmittances at that pixel, one per exposure interval, and accumulate their contributions into one RGB value during a single front-to-back traversal.

ORB-SLAM3 initializes the exposure midpoint. A shared MLP maps time and a frame code to six motion rates. Simpson integration at nine times gives five camera poses. We project each Gaussian at these poses in one batch and sort the visible footprints by mean depth.

- **Online** fits a moving ellipse to the projected path. Its four centers share a conic, peak opacity and color. The covariance excludes the motion already explained by these centers.
- **Offline** continues the same map, midpoint poses, shutter codes and MLP with global photometric BA. Each interval gets its own ellipse. Both stages keep one depth order, so a depth swap during exposure remains an approximation.

One pass refers to one forward render. Each mapped frame triggers 58 single-view updates including replay, plus one prediction for point insertion after the first frame. A held-out frame with a pose gets one sharp prediction on arrival.

[中文方法和实验](docs/temporal-ellipse.zh.md) · [Live tracker](romo_gs/orb_stream.py) · [Motion](romo_gs/time_shutter.py) · [Online](romo_gs/stream_mapping.py) · [Offline BA](romo_gs/refine.py) · [CUDA](romo_gs/cuda/rasterize.cu)

## Measured performance

The [paired run](docs/validation/temporal-results.md) used a GeForce RTX 4090 D and i9-14900KF on five 600 × 400 Deblur-NeRF sequences, with 4,000 ORB features and a pyramid scale factor of 1.23. Processing 170 inputs and 142 mapped frames took 13.892 seconds, giving **12.24 input FPS and 10.22 mapped FPS**. Factory and Tanabata ran at 9.49 and 9.89 mapped FPS. P95 was 121.2 ms and 43 of 170 intervals exceeded 100 ms. Timing includes tracking, the minimum 72 ms delivery interval, mapping, at-arrival rendering and synchronization. Setup (about 2.8 seconds per scene), export, scoring and offline BA are excluded.

| Snapshot | Native PSNR | Transfer PSNR | Fitted PSNR | Fitted SSIM | Fitted LPIPS | Cumulative s / scene |
|---|---:|---:|---:|---:|---:|---:|
| Online, 58 updates | 19.079 | 22.306 | 26.024 | 0.843 | 0.200 | 2.78 |
| Offline, 15,000 additional updates | 19.234 | 22.679 | 28.467 | 0.900 | 0.076 | 174.96 |

The **at-arrival** score was 19.003 dB, 0.583 SSIM and 0.318 LPIPS. Only this prediction uses the map available at the time of each test frame. The table uses frozen maps after all training frames. Transfer uses a later training camera. Fitted scores use the same sharp test image for pose alignment and scoring. ORB sees all inputs. Only blurred training images supply mapping losses and training pose recovery. Frame 0 lacks an ORB pose in each scene, leaving 20 of 25 test views. Scores average the four covered views within each scene and weight scenes equally.

These are results from one complete run during development. The same scenes informed parameter selection. Two independent runs with the same defaults failed to reproduce both targets. One lost tracking on Tanabata at frame 24. The other completed at 24.607 dB and 9.89 mapped FPS with substantial drift on Tanabata. See the [live trials](docs/validation/temporal-live.json), [matched replay](docs/validation/temporal-controls.json), [visibility diagnostics](docs/validation/temporal-grid.json) and [previous early/late model](docs/visibility.zh.md).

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
# Live tracking, 58 updates per mapped frame, only the online snapshot.
scripts/run_orb_romo.sh --stream --output outputs/my-live-run

# Continue the same map. The online snapshot is immutable.
scripts/run_orb_romo.sh --stream --resume --output outputs/my-live-run --refine-steps 15000

# Or collect, refine and score both snapshots in one command.
scripts/run_orb_romo.sh --stream --output outputs/my-paired-run --refine-steps 15000

# Replay the same ORB inputs. Timing excludes tracking.
scripts/run_orb_romo.sh --stream --captures outputs/my-live-run --output outputs/my-replay

# Optional diagnostics in the configured environment.
python -m scripts.validate_shutter outputs/my-paired-run
python -m scripts.visibility_ablation outputs/my-paired-run --stride 10
python -m scripts.validate_visibility --samples 4096
```

Each frame starts at the **current TrackMonocular return** in ORB coordinates. The stream retains that original pose. When tracking support drops, [sparse LK and PnP](romo_gs/relocalize.py) can initialize a training camera from earlier blurred views. Accepted corrections keep the seed rays and depths and ignore later promotion of that camera. If the mapper accepts a revision of an earlier training keyframe, its replay camera and all Gaussian centers initialized from that view follow the new pose. Other training frames follow the latest available training keyframe through a fixed relative transform until a new pose is accepted. The centers use source-camera rays and log depth until export. The tracker skips uninitialized visits and the mapper stops on loss of its active map. The existing [ORB-SLAM3 patches](scripts/orb/README.md) provide frame snapshots and calibrated two-view initialization, the latter disabled for Cozy2Room.

Tracking sees every input, including the test frames. Only covered blurred training images enter the photometric loss. The stream never reads a final EuRoC trajectory or uses full-sequence triangulation. Native scores use the original test cameras. Fitted scores use the same test image for camera optimization and scoring, with the map frozen.

Use `--no-eval` to skip both at-arrival predictions and post-run scores. A later report can score the frozen map. Recreating the arrival predictions requires replaying the stream. Use `--captures outputs/my-live-run` with a new output directory to replay the saved frame packets. Replay timing excludes tracking. If interrupted, use `--resume --scene NAME` for each unfinished scene and regenerate the full report with `python -m romo_gs.report --experiment outputs/my-live-run` in the configured environment. The two snapshots live in `SCENE/map/online-before-global/` and `SCENE/map/` respectively. The report labels the latter as offline and preserves the JSON key `refined`.

## Historical constant-motion baseline at 8412b7b

[Previous default, 52 steps](docs/validation/shutter52-results.md) · [56 steps](docs/validation/shutter56-results.md) · [Fixed-packet comparisons](docs/validation/shutter-initialization.json) · [Previous initialization](docs/validation/relative-results.md)

We ran each budget live on an RTX 4090 D and i9-14900KF at 600 × 400. Each run processed 170 inputs, including 142 mapped frames. Tracking, loading, synchronized mapping and test-frame rendering are timed. Setup, final export, BA and scoring are excluded. The P95 measures the interval between consecutive completions. Each sequence is only 34 frames long.

| Updates / frame | Input FPS | Mapped FPS | Scene range, mapped FPS | P95 ms | At-arrival PSNR / SSIM / LPIPS |
|---|---:|---:|---|---:|---|
| **52** | 13.16 | **10.99** | 10.56–11.36 | 115.1 | 18.877 / 0.564 / 0.333 |
| 56 | 12.15 | 10.15 | 9.95–10.47 | 120.9 | 19.596 / 0.594 / 0.302 |

**At arrival** the mapper renders at the original ORB camera from the preceding training frames. The tracker has seen the current image. Scores are computed after mapping. The earlier default of 52 updates kept all five scenes above 10 mapped FPS. Of the 142 mapping intervals, 21 exceeded 100 ms.

**After the sequence** we freeze the online map and refine a copy for 10,000 steps of global photometric BA. Each online and offline pair shares the same tracking data. The two budgets used independent live captures. [Replaying each capture with the other budget](docs/stream-method.zh.md) showed that four extra updates changed at-arrival PSNR by less than 0.02 dB and improved fitted PSNR by 0.09 and 0.15 dB.

| Updates / frame | Frozen map | Native ORB dB | Transferred correction dB | Fitted to test RGB dB | Cumulative s / scene |
|---|---|---:|---:|---:|---:|
| 52 | Online | 19.895 | 21.982 | 24.200 | 2.58 |
| 52 | Offline | 20.121 | 23.535 | 27.086 | 137.99 |
| 56 | Online | 20.702 | 23.177 | 25.153 | 2.80 |
| 56 | Offline | 20.948 | 24.039 | 28.321 | 124.72 |

Frame 0 lacks a direct pose in every scene. We average frames 8, 16, 24 and 32 within each scene and weight scenes equally. Transfer uses the corrections of both neighboring training cameras, including a later one. The last quality column uses the same sharp test image to align the camera and score it. The [published RoMo-GS and BAD-Gaussians results](https://arxiv.org/html/2610.24605v1#S4.T1) are online and offline references. Differences in test coverage and camera handling limit direct comparison.

On the [historical frozen online map](docs/validation/shutter52-train.json), modeling the shutter raises PSNR against blurred training RGB from 24.001 to 28.735 dB. The frozen offline map scores 36.768 dB with the integral and 34.242 dB with the ellipse. [The second capture](docs/validation/shutter56-train.json) uses the same diagnostic.

## Additional ODE trainers and historical depth experiments

With `--exposure-model ode`, both additional ODE trainers integrate time-only rates by default. Use `--ode-stateful` to reproduce the original RK4 field. Both paths reproject each Gaussian at five poses. Each of the four intervals has its own footprint, camera-space depth and visibility order. The renderer composites each interval before averaging colors. All four share one batched tile sort. The 10 FPS measurements above apply to `--stream` only.

With the historical stateful field on [142 frozen training views](docs/validation/ode-depth-physical.json), mean depth AbsRel against 41 independently composited time samples fell from 0.650% to 0.116%. RGB forward and backward time fell from 21.06 to 9.59 ms. See the [method, limitations, retrained sharp-view scores and Gen3 controls](docs/ode-depth.zh.md). The reference measures numerical integration error. The live FPS table uses the stream pipeline.

```bash
# Train one scene from scratch. Use --ode-stateful --ode-midpoint for the historical control.
scripts/run_orb_romo.sh --scene blurpool --trainer offline --exposure-model ode \
  --iterations 3000 --seed 7 --output outputs/depth-aware-pool
```

Earlier stream runs used [46](docs/validation/stream-results.md) or [40 updates](docs/validation/anchor-results.md). The historical MODP and ODE results below use full-sequence trajectories and cover 24 test views.

<details>
<summary>Historical MODP and ODE baselines, results and reproduction commands</summary>

## Historical training modes

| Trainer | Exposure model | Initialization and appearance | Optimization and snapshots |
|---|---|---|---|
| Online (default) | Linear (default) | ORB landmarks and DepthCov insertion, SH-0 | MODP keyframe mapping with analytic exposure integration, midpoint pose and velocity updates. Save the online map, then refine the map and motion for 400 updates. |
| Online | ODE | Same insertion schedule and SH-0 | A single ODE compensator learns midpoint and shutter corrections around the frozen ORB pose and finite-difference velocity. Global refinement fixes the training midpoints by default. |
| Offline | ODE | Merged training-only ORB landmarks, progressive SH-0 through SH-3 | Jointly optimize the map, camera midpoints and shutter trajectories for 30,000 shuffled single-frame updates. Save at 15,000 and 30,000 updates. |

The historical results use `--ode-stateful --ode-midpoint`. Both ODE modes pin the first training midpoint. A shared vector field and per-frame codes integrate residual twists in both shutter directions from each midpoint. The renderer projects five RK4 pose nodes, subdivides the quadratic image trajectories, and integrates each Gaussian's exposure with five-point Gauss–Legendre quadrature before a single front-to-back compositing pass. This historical CUDA path uses up to eight segments per Gaussian, 8×8 tiles, a 3.5-standard-deviation radius, a combined-alpha cutoff of 1/255 and a transmission threshold of 1e-5. [Compensator and trajectory geometry](romo_gs/ode.py) · [Single-pass rasterizer](romo_gs/cuda/ode_rasterize.cu)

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
  --trainer online --exposure-model ode --ode-stateful --ode-midpoint --output outputs/replay-online-ode
```

Replay the same captures with the **offline SH-3 ODE** trainer.

```bash
scripts/run_orb_romo.sh --data data/deblurnerf --seed 7 --captures "$captures" \
  --trainer offline --exposure-model ode --ode-stateful --ode-midpoint --iterations 30000 --sh-degree 3 \
  --output outputs/replay-offline-ode
```

For the linear baseline, use `--trainer online --exposure-model linear` or omit both flags. Add `--scene blurwine` to select a single scene. Omit `--captures` to build the tracker and record fresh reusable captures. The wrapper runs the CPU and CUDA checks before mapping. Use `scripts/run_orb_romo.sh --help` to see the controls for each trainer.

Each run writes `summary.md` and `results.json`. The JSON stage keys are `online` and `refined` for both trainers. They identify the intermediate and final checkpoints, respectively. For ODE runs, each snapshot includes its settings in `control.json` and the five residual body twists, base shutter velocity, and frame codes in `camera_motion.json`. [Frozen-map scoring](romo_gs/test_pose_eval.py) · [Report generation](romo_gs/report.py)

</details>
