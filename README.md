# Native ORB-SLAM3 + RoMo-GS

## Overview

ORB-SLAM3 tracks Deblur-NeRF Synthetic frames 0–33 in a single forward pass. The RoMo-GS mapper uses the final native trajectory and landmarks triangulated from blurred training frames. It renders a 20 ms exposure and jointly optimizes camera pose, exposure velocity, and Gaussians. Camera updates use only photometric error. A shape regularizer acts on the Gaussians.

The **online** snapshot captures the map after the last training frame. The **refined** snapshot adds 400 updates to the Gaussians and exposure velocities with the training poses fixed. At each snapshot, evaluation renders the held-out sharp views twice, first at their native ORB poses and then after fitting each camera to its own sharp image with the map frozen.

## Method and source code

| Component | Implementation |
|---|---|
| Single forward-pass native ORB-SLAM3 tracking, gauge-aligned keyframe fallback, and training-only landmark triangulation | [Native tracker](scripts/orb/track.cpp) · [Sequence preparation](romo_gs/orb_frontend.py) |
| §3.1 Exposure-integrated motion blur rendering and Blur-Aware AccuTile | [CUDA rasterizer](romo_gs/cuda/rasterize.cu) · [Swept tile coverage](romo_gs/cuda/swept_tiles.cu) |
| §3.2 Photometric joint optimization of camera pose, exposure velocity, and Gaussians | [Camera updates](romo_gs/pose_optimization.py) · [Exposure model](romo_gs/exposure_mapping.py) · [Mapping loop](romo_gs/mapping.py) |
| Depth-based initialization of additional Gaussians | [DepthCov](romo_gs/depthcov.py) · [Keyframe insertion](romo_gs/keyframe_insertion.py) |
| Frozen-map test-time photometric pose fitting and evaluation | [Pose fitting and scoring](romo_gs/test_pose_eval.py) · [Scene reports](romo_gs/report.py) |

## Comparison with Table 1 of RoMo-GS

**Table 1. Five-scene averages on Deblur-NeRF Synthetic.** The first six rows are published values. The last two use the verified seed-7 maps with test-time pose fitting. [RoMo-GS, Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

| Method | Sharp PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Gaussians |
|---|---:|---:|---:|---:|
| Deblurring 3DGS | 24.174 | 0.768 | 0.097 | 168,837 |
| BAGS | 24.606 | 0.767 | 0.090 | 141,271 |
| GSOM | 22.895 | 0.775 | 0.274 | 121,553 |
| CoMoGaussian | 23.650 | 0.748 | 0.102 | 55,845 |
| BAD-Gaussians (reference upper bound) | 28.367 | 0.903 | 0.055 | 261,602 |
| RoMo-GS | 25.148 | 0.799 | 0.179 | 75,813 |
| This baseline, online · fitted poses | 24.322 | 0.768 | 0.191 | 76,576 |
| This baseline, refined · fitted poses | **25.008** | **0.793** | **0.169** | 76,576 |

At the unfitted native ORB poses, mean PSNR was **22.519 dB online** and **22.849 dB refined**. Both evaluations cover **24 of 25** held-out views. Factory frame 0 has no native ORB pose. We average covered views within each scene, then give each scene equal weight.

**Table 2. Refined map, fitted sharp views and training pose accuracy (seed 7).** Initial and optimized training poses each receive a similarity alignment using the covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers.

| Scene | Sharp PSNR ↑ (fitted, dB) | SSIM ↑ | LPIPS ↓ | Gaussians | Training center RMSE (% span), initial → optimized | Training rotation RMSE (°), initial → optimized |
|---|---:|---:|---:|---:|---:|---:|
| Cozy2Room | 30.199 | 0.928 | 0.052 | 71,193 | 0.9879 → 0.6962 | 0.3240 → 0.2513 |
| Factory | 21.122 | 0.648 | 0.272 | 69,733 | 4.6243 → 4.3944 | 1.7239 → 1.6643 |
| Pool | 26.861 | 0.784 | 0.207 | 71,431 | 2.3290 → 1.6259 | 1.3246 → 1.2096 |
| Tanabata | 22.453 | 0.772 | 0.180 | 84,073 | 4.5168 → 4.0240 | 0.9215 → 0.8618 |
| Wine | 24.403 | 0.830 | 0.132 | 86,448 | 0.3763 → 0.1556 | 0.0928 → 0.0334 |

The validation report gives both pose modes at both snapshots, per-scene coverage, and timing. The JSON includes the per-view scores and fitted camera matrices. [Validation report](docs/validation/orb-romo-results.md) · [Full-precision results](docs/validation/orb-romo-results.json)

## Quick start

Use the following environment on the reference machine. The examples run Wine with the verified mapping settings. Choose a new output directory for each run. For a new installation, follow the [dependency build instructions](scripts/orb/README.md#building-dependencies).

```bash
cd /home/gao/Documents/RoMo-GS
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1
export TORCH_CUDA_ARCH_LIST=8.9
export ROMO_VENDOR_DIR=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
run_dir=outputs/seed7-wine
```

Record fresh forward tracks, map the scene, and evaluate both snapshots.

```bash
scripts/run_orb_romo.sh --data data/deblurnerf --scene blurwine --seed 7 --output "$run_dir/fresh"
```

Add `--exposure-model ode` for a single Neural ODE camera compensator. Its base uses
the frozen ORB pose and finite-difference body velocity. Each training camera learns
a midpoint twist initialized at zero, with the first training midpoint fixed. A shared
vector field and frame codes integrate from that twist in both shutter directions.
DepthCov unprojects with the raw ORB pose. Both exposure models insert the current
keyframe's Gaussians before joint optimization. The ODE defaults use five pose nodes,
five-point quadrature, and up to eight quadratic segments per Gaussian.
The CUDA path uses 8×8 tiles and a 3.5-standard-deviation radius. It applies the
1/255 cutoff to the combined exposure alpha and stops at transmittance below 1e-5.
`--ode-b-thresh` controls the midpoint deviation in ellipse standard deviations.
Both map snapshots include the ODE controls in `control.json` and the five residual body
twists (including the midpoint correction), frozen ORB velocities, and frame codes in `camera_motion.json`. Held-out views use the
sharp renderer. The optional `--full-lm` update uses the linear renderer's Jacobian.

To reproduce the verified capture geometry, replay the saved native tracks.

```bash
scripts/run_orb_romo.sh --data data/deblurnerf --scene blurwine --seed 7 \
  --captures runs/orb34-forward-audit-20261207/matched-a --output "$run_dir/replay"
```

The wrapper builds the tracker and runs the CPU and CUDA checks before starting the pipeline. Omit `--scene blurwine` to process all five scenes. A fresh run also saves reusable captures under `<output>/<scene>/capture/`, so its output directory can be passed to `--captures`. Each run writes `results.json` and `summary.md` at the output root. Run `scripts/run_orb_romo.sh --help` for the mapping controls.
