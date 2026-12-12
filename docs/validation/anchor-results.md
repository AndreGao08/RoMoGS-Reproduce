# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.7 | 24.623 | 0.789 | 0.132 | 0.17 | 27.981 | 0.891 | 0.121 | 5.99 |
| online | blurfactory | 76,400 | 2.7 | 17.624 | 0.486 | 0.475 | 0.02 | 18.752 | 0.544 | 0.465 | 5.93 |
| online | blurpool | 81,200 | 2.8 | 21.001 | 0.580 | 0.361 | 0.01 | 27.586 | 0.805 | 0.247 | 6.05 |
| online | blurtanabata | 81,200 | 2.9 | 16.277 | 0.465 | 0.436 | 0.02 | 20.187 | 0.649 | 0.384 | 6.14 |
| online | blurwine | 81,200 | 2.9 | 20.009 | 0.660 | 0.305 | 0.01 | 22.265 | 0.754 | 0.296 | 6.06 |
| online | **Mean** | 79,760 | 2.8 | 19.907 | 0.596 | 0.342 | 0.05 | 23.354 | 0.729 | 0.303 | 6.03 |
| offline 10,000 | blurcozy2room | 234,251 | 121.9 | 25.338 | 0.802 | 0.050 | 0.02 | 32.048 | 0.955 | 0.030 | 11.98 |
| offline 10,000 | blurfactory | 199,113 | 139.7 | 18.032 | 0.515 | 0.198 | 0.02 | 23.797 | 0.783 | 0.155 | 10.75 |
| offline 10,000 | blurpool | 220,139 | 114.7 | 20.584 | 0.550 | 0.253 | 0.02 | 32.423 | 0.913 | 0.065 | 12.03 |
| offline 10,000 | blurtanabata | 299,694 | 147.1 | 15.883 | 0.442 | 0.219 | 0.02 | 25.693 | 0.868 | 0.085 | 13.94 |
| offline 10,000 | blurwine | 256,051 | 139.0 | 20.513 | 0.696 | 0.105 | 0.02 | 26.696 | 0.889 | 0.078 | 13.09 |
| offline 10,000 | **Mean** | 241,850 | 132.5 | 20.070 | 0.601 | 0.165 | 0.02 | 28.131 | 0.882 | 0.083 | 12.36 |

Online mapping matched the mass and covariance of a swept Gaussian.
Each camera started at its direct TrackMonocular pose. When ORB revised a past training keyframe, its replay camera and the centers seeded in it moved together. The original camera records and the native test poses stayed unchanged.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
Each exposure used one constant body twist. The rasterizer integrated each Gaussian along the straight line between its projected shutter endpoints, centered at the midpoint projection.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 26.563 | 0.864 | 0.124 |
| online | blurfactory | 18.264 | 0.515 | 0.469 |
| online | blurpool | 23.696 | 0.668 | 0.316 |
| online | blurtanabata | 17.468 | 0.521 | 0.413 |
| online | blurwine | 21.493 | 0.725 | 0.300 |
| online | **Mean** | 21.497 | 0.659 | 0.324 |
| offline 10,000 | blurcozy2room | 28.202 | 0.908 | 0.038 |
| offline 10,000 | blurfactory | 20.801 | 0.655 | 0.172 |
| offline 10,000 | blurpool | 26.049 | 0.722 | 0.139 |
| offline 10,000 | blurtanabata | 17.369 | 0.522 | 0.218 |
| offline 10,000 | blurwine | 24.069 | 0.836 | 0.087 |
| offline 10,000 | **Mean** | 23.298 | 0.729 | 0.131 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 12.42 | 10.22 | 118.5 |
| blurfactory | live | 34 | 27 | 12.72 | 10.10 | 118.4 |
| blurpool | live | 34 | 29 | 12.11 | 10.33 | 116.6 |
| blurtanabata | live | 34 | 29 | 11.85 | 10.11 | 119.1 |
| blurwine | live | 34 | 29 | 11.85 | 10.10 | 122.4 |
| **Pooled** | live | 170 | 142 | 12.18 | 10.17 | 121.9 |

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 10,000 center % | Initial ° | Online ° | Offline 10,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 5.6310 | 1.1135 | 0.2049 | 1.2928 | 0.3533 | 0.1808 |
| blurfactory | 27 / 4 | 5.2878 | 3.7593 | 2.3570 | 1.8830 | 1.3567 | 0.8182 |
| blurpool | 29 / 4 | 11.5507 | 3.8887 | 1.0637 | 1.2079 | 1.1650 | 0.6601 |
| blurtanabata | 29 / 4 | 7.3437 | 5.0549 | 0.2814 | 1.9230 | 1.4191 | 0.6237 |
| blurwine | 29 / 4 | 1.0568 | 0.2689 | 0.1605 | 0.1618 | 0.1402 | 0.1342 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](anchor-results.json)
