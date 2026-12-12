# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.7 | 22.499 | 0.727 | 0.125 | 0.18 | 28.547 | 0.908 | 0.102 | 6.05 |
| online | blurfactory | 76,400 | 2.4 | 18.348 | 0.507 | 0.430 | 0.01 | 19.642 | 0.584 | 0.419 | 5.67 |
| online | blurpool | 81,200 | 2.6 | 20.746 | 0.564 | 0.339 | 0.01 | 28.734 | 0.834 | 0.219 | 5.92 |
| online | blurtanabata | 81,200 | 2.7 | 16.860 | 0.488 | 0.393 | 0.01 | 19.371 | 0.625 | 0.368 | 5.83 |
| online | blurwine | 81,200 | 2.8 | 20.861 | 0.704 | 0.259 | 0.01 | 23.425 | 0.798 | 0.249 | 5.90 |
| online | **Mean** | 79,760 | 2.6 | 19.863 | 0.598 | 0.309 | 0.05 | 23.944 | 0.750 | 0.271 | 5.88 |
| offline 10,000 | blurcozy2room | 226,561 | 118.6 | 22.608 | 0.730 | 0.066 | 0.02 | 32.086 | 0.955 | 0.030 | 11.70 |
| offline 10,000 | blurfactory | 188,051 | 130.1 | 19.193 | 0.558 | 0.193 | 0.02 | 23.462 | 0.769 | 0.162 | 9.95 |
| offline 10,000 | blurpool | 216,304 | 112.9 | 20.639 | 0.551 | 0.240 | 0.02 | 32.016 | 0.906 | 0.067 | 11.18 |
| offline 10,000 | blurtanabata | 300,000 | 141.6 | 16.668 | 0.463 | 0.213 | 0.02 | 22.758 | 0.749 | 0.156 | 13.44 |
| offline 10,000 | blurwine | 254,842 | 137.9 | 21.588 | 0.746 | 0.090 | 0.02 | 26.838 | 0.894 | 0.068 | 12.53 |
| offline 10,000 | **Mean** | 237,152 | 128.2 | 20.139 | 0.610 | 0.160 | 0.02 | 27.432 | 0.855 | 0.097 | 11.76 |

Online mapping matched the mass and covariance of a swept Gaussian.
Each camera started at its direct TrackMonocular pose. When ORB revised a past training keyframe, its replay camera and the centers seeded in it moved together. The original camera records and the native test poses stayed unchanged.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
Each exposure used one constant body twist. The rasterizer integrated each Gaussian along the straight line between its projected shutter endpoints, centered at the midpoint projection.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 27.243 | 0.878 | 0.106 |
| online | blurfactory | 18.762 | 0.541 | 0.423 |
| online | blurpool | 24.676 | 0.695 | 0.284 |
| online | blurtanabata | 18.689 | 0.583 | 0.373 |
| online | blurwine | 22.569 | 0.773 | 0.253 |
| online | **Mean** | 22.388 | 0.694 | 0.288 |
| offline 10,000 | blurcozy2room | 28.662 | 0.906 | 0.037 |
| offline 10,000 | blurfactory | 21.537 | 0.688 | 0.171 |
| offline 10,000 | blurpool | 27.185 | 0.754 | 0.133 |
| offline 10,000 | blurtanabata | 20.776 | 0.672 | 0.166 |
| offline 10,000 | blurwine | 24.558 | 0.849 | 0.075 |
| offline 10,000 | **Mean** | 24.544 | 0.774 | 0.116 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 12.75 | 10.50 | 118.7 |
| blurfactory | live | 34 | 27 | 14.15 | 11.23 | 103.8 |
| blurpool | live | 34 | 29 | 13.26 | 11.31 | 113.7 |
| blurtanabata | live | 34 | 29 | 12.77 | 10.89 | 112.8 |
| blurwine | live | 34 | 29 | 12.22 | 10.42 | 123.4 |
| **Pooled** | live | 170 | 142 | 13.00 | 10.86 | 119.6 |

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 10,000 center % | Initial ° | Online ° | Offline 10,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 5.8649 | 0.7163 | 0.1985 | 1.2726 | 0.2866 | 0.1708 |
| blurfactory | 27 / 4 | 4.8750 | 3.5307 | 2.2349 | 1.8739 | 1.2908 | 0.7918 |
| blurpool | 29 / 4 | 10.5801 | 2.5940 | 1.2210 | 1.4266 | 1.1002 | 0.7324 |
| blurtanabata | 29 / 4 | 8.6950 | 6.8582 | 6.3278 | 3.3102 | 2.9311 | 2.7525 |
| blurwine | 29 / 4 | 0.5946 | 0.2384 | 0.1768 | 0.1791 | 0.2166 | 0.1952 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](stream-results.json)
