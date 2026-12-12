# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.6 | 24.252 | 0.787 | 0.101 | 0.17 | 29.179 | 0.920 | 0.082 | 5.82 |
| online | blurfactory | 76,400 | 2.5 | 19.629 | 0.576 | 0.398 | 0.02 | 20.123 | 0.607 | 0.393 | 5.70 |
| online | blurpool | 81,200 | 2.5 | 20.666 | 0.560 | 0.330 | 0.01 | 29.356 | 0.846 | 0.193 | 5.76 |
| online | blurtanabata | 81,200 | 2.6 | 16.563 | 0.479 | 0.392 | 0.01 | 18.890 | 0.603 | 0.361 | 5.65 |
| online | blurwine | 81,200 | 2.6 | 21.478 | 0.729 | 0.242 | 0.01 | 23.736 | 0.809 | 0.233 | 5.69 |
| online | **Mean** | 79,760 | 2.6 | 20.518 | 0.626 | 0.293 | 0.05 | 24.257 | 0.757 | 0.252 | 5.72 |
| offline 10,000 | blurcozy2room | 223,529 | 118.4 | 24.661 | 0.788 | 0.055 | 0.02 | 32.181 | 0.956 | 0.029 | 11.19 |
| offline 10,000 | blurfactory | 186,317 | 131.0 | 21.251 | 0.682 | 0.167 | 0.02 | 23.430 | 0.777 | 0.155 | 9.77 |
| offline 10,000 | blurpool | 223,319 | 111.2 | 20.572 | 0.543 | 0.238 | 0.02 | 32.300 | 0.908 | 0.067 | 11.08 |
| offline 10,000 | blurtanabata | 300,000 | 156.2 | 16.649 | 0.454 | 0.273 | 0.02 | 20.470 | 0.660 | 0.220 | 13.09 |
| offline 10,000 | blurwine | 248,709 | 134.5 | 21.910 | 0.751 | 0.090 | 0.02 | 26.977 | 0.896 | 0.067 | 12.02 |
| offline 10,000 | **Mean** | 236,375 | 130.3 | 21.008 | 0.644 | 0.165 | 0.02 | 27.071 | 0.840 | 0.108 | 11.43 |

Online mapping matched the mass and covariance of a swept Gaussian.
Each camera started at its direct TrackMonocular pose. When ORB revised a past training keyframe, its replay camera and the centers seeded in it moved together. The original camera records and the native test poses stayed unchanged.
Other training cameras kept their arrival transform relative to the most recent available training keyframe until ORB published their own keyframe poses.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
Each exposure used one constant body twist. The rasterizer integrated each Gaussian along the straight line between its projected shutter endpoints, centered at the midpoint projection.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 27.110 | 0.891 | 0.087 |
| online | blurfactory | 19.513 | 0.575 | 0.398 |
| online | blurpool | 25.422 | 0.713 | 0.257 |
| online | blurtanabata | 18.060 | 0.547 | 0.369 |
| online | blurwine | 22.657 | 0.774 | 0.237 |
| online | **Mean** | 22.552 | 0.700 | 0.269 |
| offline 10,000 | blurcozy2room | 28.554 | 0.914 | 0.036 |
| offline 10,000 | blurfactory | 21.741 | 0.705 | 0.164 |
| offline 10,000 | blurpool | 25.661 | 0.707 | 0.144 |
| offline 10,000 | blurtanabata | 17.775 | 0.517 | 0.250 |
| offline 10,000 | blurwine | 23.618 | 0.823 | 0.078 |
| offline 10,000 | **Mean** | 23.470 | 0.733 | 0.134 |

## Predictions at frame arrival

Render at the current TrackMonocular pose with zero exposure before consuming the next packet. Only previous training views have updated the map. Timing includes rendering. Scoring reads the sharp images after mapping. The tracker saw those images at arrival.

| Scene | Views | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| blurcozy2room | 4 | 23.836 | 0.782 | 0.146 |
| blurfactory | 4 | 18.958 | 0.535 | 0.451 |
| blurpool | 4 | 19.492 | 0.535 | 0.364 |
| blurtanabata | 4 | 16.400 | 0.470 | 0.404 |
| blurwine | 4 | 18.864 | 0.637 | 0.304 |
| **Mean** | 20 | 19.510 | 0.592 | 0.334 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 13.04 | 10.74 | 110.0 |
| blurfactory | live | 34 | 27 | 13.65 | 10.84 | 107.6 |
| blurpool | live | 34 | 29 | 13.49 | 11.51 | 100.0 |
| blurtanabata | live | 34 | 29 | 12.92 | 11.02 | 109.6 |
| blurwine | live | 34 | 29 | 13.25 | 11.31 | 114.4 |
| **Pooled** | live | 170 | 142 | 13.27 | 11.08 | 111.9 |

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 10,000 center % | Initial ° | Online ° | Offline 10,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 5.7432 | 0.3534 | 0.2315 | 1.2407 | 0.1142 | 0.1011 |
| blurfactory | 27 / 4 | 4.2693 | 3.0881 | 1.9276 | 1.6668 | 1.1881 | 0.6756 |
| blurpool | 29 / 4 | 11.0569 | 1.4210 | 0.6918 | 1.2114 | 0.5701 | 0.4221 |
| blurtanabata | 29 / 4 | 10.9292 | 9.6774 | 9.2016 | 4.1191 | 3.6407 | 3.5392 |
| blurwine | 29 / 4 | 0.9267 | 0.2551 | 0.1556 | 0.1599 | 0.0980 | 0.0912 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](relative-results.json)
