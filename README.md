# ORB-SLAM3 + RoMo-GS

## Overview

This repository reproduces the exposure-integrated 3D Gaussian Splatting method for mapping described in RoMo-GS (arXiv:2610.24605v1). ORB-SLAM3 estimates the camera trajectory. The mapping backend uses blurred training images and measured ORB keypoints to jointly optimize camera poses, camera motion during exposure, and the Gaussian map.

## Method and source code

| Component | Implementation |
|---|---|
| Bidirectional ORB-SLAM3 tracking and two-pass global bundle adjustment (BA) using ORB tracks | [Tracker](scripts/orb/track.cpp) · [Observation graph and outlier rejection](romo_gs/orb_frontend_graph.py) · [Ceres solver](scripts/orb/global_ba.cpp) |
| Training-only landmark triangulation and measured 2D observations | [Data preparation](romo_gs/orb_frontend.py) · [Observation export and split validation](scripts/modp/pose_orb_observations.py) |
| §3.1 Exposure-integrated motion blur rendering and Blur-Aware AccuTile | [CUDA rasterizer](romo_gs/cuda/rasterize.cu) · [Swept tile coverage](romo_gs/cuda/swept_tiles.cu) |
| §3.2 Joint optimization of camera pose and exposure velocity with a training-frame ORB reprojection loss | [Pose optimization](romo_gs/pose_optimization.py) · [Exposure motion](romo_gs/exposure_mapping.py) |
| Online Levenberg–Marquardt and §3.3 Hessian-based online pruning (both disabled for the reported results) | [LM solver](romo_gs/full_lm.py) · [Pruning](romo_gs/exposure_mapping.py) |
| Depth-based initialization of additional Gaussians | [DepthCov interface](romo_gs/depthcov.py) · [Keyframe insertion](romo_gs/keyframe_insertion.py) |

## Comparison with Table 1 of RoMo-GS

**Table 1. Five-scene averages on Deblur-NeRF Synthetic**

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians |
|---|---:|---:|---:|---:|
| Deblurring 3DGS | 24.174 | 0.768 | 0.097 | 168,837 |
| BAGS | 24.606 | 0.767 | 0.090 | 141,271 |
| GSOM | 22.895 | 0.775 | 0.274 | 121,553 |
| CoMoGaussian | 23.650 | 0.748 | 0.102 | 55,845 |
| BAD-Gaussians (reference upper bound) | 28.367 | 0.903 | 0.055 | 261,602 |
| RoMo-GS | 25.148 | 0.799 | 0.179 | 75,813 |
| This implementation · ORB-SLAM3 + RoMo-GS (online mapping) | 25.108 | 0.790 | 0.154 | 84,744 |
| This implementation · ORB-SLAM3 + RoMo-GS (400 steps of global refinement) | 25.352 | 0.800 | 0.144 | 84,744 |

Both variants of this implementation use native ORB camera poses to evaluate all 25 held-out sharp views. “Online mapping” refers to the backend. In both variants, bidirectional tracking and two-pass global BA run offline on all 34 frames per scene.

Landmark retriangulation, DepthCov, and joint 3DGS optimization use only the 29 blurred training frames per scene.

With global refinement, a repeat run with seed 17 scored 25.135 PSNR / 0.779 SSIM / 0.169 LPIPS. Mean PSNR across the two seeds was 25.244 dB.

**Table 2. Per-scene results after joint optimization and global refinement (seed 7)**

| Scene | Sharp PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | Training camera center RMSE (scene units), initial → optimized | Training rotation RMSE (°), initial → optimized |
|---|---:|---:|---:|---:|---:|---:|
| Cozy2Room | 29.324 | 0.919 | 0.054 | 81,333 | 0.0080 → 0.0064 | 0.3094 → 0.2699 |
| Factory | 20.350 | 0.605 | 0.286 | 80,781 | 0.1176 → 0.1151 | 1.6613 → 1.6221 |
| Pool | 28.684 | 0.822 | 0.139 | 78,079 | 0.0046 → 0.0021 | 0.1557 → 0.1278 |
| Tanabata | 24.426 | 0.831 | 0.114 | 92,798 | 0.0584 → 0.0411 | 0.2979 → 0.2563 |
| Wine | 23.977 | 0.824 | 0.128 | 90,731 | 0.0134 → 0.0084 | 0.0906 → 0.0556 |
| Five-scene mean | 25.352 | 0.800 | 0.144 | 84,744 | 0.0404 → 0.0346 | 0.5030 → 0.4663 |

[Evaluation protocol](docs/validation/orb-romo-results.md) · [Full-precision results](docs/validation/orb-romo-results.json)

## Quick start

The commands below use the CUDA environment on the reference machine. For a new machine, follow the [dependency build instructions](scripts/orb/README.md) first. The script builds the frontend, runs the CPU and CUDA checks, and processes all five scenes through tracking, BA, data preparation, mapping, and evaluation at the native ORB poses. Choose a new output directory. Its `results.json` contains the scores for both online mapping and global refinement.

```bash
cd /home/gao/Documents/RoMo-GS
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9
export ROMO_VENDOR_DIR=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
bash scripts/run_orb_romo.sh --data data/deblurnerf --output outputs/orb-romo --seed 7
```
