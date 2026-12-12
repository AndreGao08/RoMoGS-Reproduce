# Native ORB-SLAM3 · 56 updates per training frame

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.8 | 25.253 | 0.799 | 0.083 | 0.18 | 29.621 | 0.930 | 0.065 | 5.71 |
| online | blurfactory | 76,400 | 2.7 | 17.572 | 0.471 | 0.362 | 0.02 | 20.561 | 0.625 | 0.338 | 5.99 |
| online | blurpool | 81,200 | 2.8 | 21.255 | 0.590 | 0.306 | 0.02 | 29.812 | 0.856 | 0.186 | 6.07 |
| online | blurtanabata | 81,200 | 2.9 | 17.379 | 0.525 | 0.324 | 0.02 | 21.337 | 0.718 | 0.282 | 5.86 |
| online | blurwine | 81,200 | 2.9 | 22.051 | 0.760 | 0.194 | 0.02 | 24.432 | 0.834 | 0.184 | 5.84 |
| online | **Mean** | 79,760 | 2.8 | 20.702 | 0.629 | 0.254 | 0.05 | 25.153 | 0.792 | 0.211 | 5.89 |
| offline 10,000 | blurcozy2room | 206,964 | 112.8 | 25.683 | 0.812 | 0.050 | 0.02 | 32.505 | 0.958 | 0.028 | 10.66 |
| offline 10,000 | blurfactory | 180,349 | 130.3 | 16.859 | 0.408 | 0.196 | 0.02 | 24.269 | 0.808 | 0.131 | 10.33 |
| offline 10,000 | blurpool | 206,536 | 108.4 | 21.454 | 0.583 | 0.215 | 0.02 | 32.394 | 0.910 | 0.068 | 11.17 |
| offline 10,000 | blurtanabata | 291,163 | 140.3 | 18.046 | 0.548 | 0.163 | 0.02 | 25.593 | 0.868 | 0.080 | 13.54 |
| offline 10,000 | blurwine | 241,760 | 131.7 | 22.699 | 0.789 | 0.084 | 0.02 | 26.842 | 0.894 | 0.068 | 12.10 |
| offline 10,000 | **Mean** | 225,354 | 124.7 | 20.948 | 0.628 | 0.142 | 0.02 | 28.321 | 0.888 | 0.075 | 11.56 |

Online mapping matched the mass and covariance of a swept Gaussian.
The current blurred training image supplied the initial shutter direction. Optimization then updated all six components of camera motion.
Each camera started at its direct TrackMonocular pose. When ORB revised a past training keyframe, its replay camera and the centers seeded in it moved together. The original camera records and the native test poses stayed unchanged.
Other training cameras kept their arrival transform relative to the most recent available training keyframe until ORB published their own keyframe poses.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
Each exposure used one constant body twist. The rasterizer integrated each Gaussian along the straight line between its projected shutter endpoints, centered at the midpoint projection.
BA compared pooled images first and finished at full resolution.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 27.452 | 0.895 | 0.070 |
| online | blurfactory | 19.808 | 0.588 | 0.343 |
| online | blurpool | 25.770 | 0.724 | 0.242 |
| online | blurtanabata | 19.105 | 0.607 | 0.299 |
| online | blurwine | 23.751 | 0.817 | 0.186 |
| online | **Mean** | 23.177 | 0.726 | 0.228 |
| offline 10,000 | blurcozy2room | 28.211 | 0.908 | 0.037 |
| offline 10,000 | blurfactory | 21.134 | 0.681 | 0.150 |
| offline 10,000 | blurpool | 26.480 | 0.731 | 0.124 |
| offline 10,000 | blurtanabata | 19.808 | 0.644 | 0.174 |
| offline 10,000 | blurwine | 24.562 | 0.848 | 0.076 |
| offline 10,000 | **Mean** | 24.039 | 0.762 | 0.112 |

## Predictions at frame arrival

Render at the current TrackMonocular pose with zero exposure before consuming the next packet. Only previous training views have updated the map. Timing includes rendering. Scoring reads the sharp images after mapping. The tracker saw those images at arrival.

| Scene | Views | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| blurcozy2room | 4 | 24.301 | 0.789 | 0.122 |
| blurfactory | 4 | 18.901 | 0.525 | 0.414 |
| blurpool | 4 | 19.356 | 0.544 | 0.357 |
| blurtanabata | 4 | 16.679 | 0.481 | 0.349 |
| blurwine | 4 | 18.745 | 0.629 | 0.266 |
| **Mean** | 20 | 19.596 | 0.594 | 0.302 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 12.08 | 9.95 | 118.9 |
| blurfactory | live | 34 | 27 | 12.78 | 10.15 | 115.0 |
| blurpool | live | 34 | 29 | 12.28 | 10.47 | 119.4 |
| blurtanabata | live | 34 | 29 | 11.79 | 10.05 | 120.8 |
| blurwine | live | 34 | 29 | 11.88 | 10.13 | 118.9 |
| **Pooled** | live | 170 | 142 | 12.15 | 10.15 | 120.9 |

## Published references

[RoMo-GS Table 1](https://arxiv.org/html/2610.24605v1#S4.T1) reports these five-scene means on Deblur-NeRF synthetic. Camera alignment and view coverage may differ from this run.

| Stage | Reference | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians |
|---|---|---:|---:|---:|---:|
| Online | RoMo-GS | 25.148 | 0.799 | 0.179 | 75,813 |
| Offline | BAD-Gaussians | 28.367 | 0.903 | 0.055 | 261,602 |

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 10,000 center % | Initial ° | Online ° | Offline 10,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 5.5714 | 0.4049 | 0.1876 | 1.2802 | 0.1053 | 0.0998 |
| blurfactory | 27 / 4 | 4.2219 | 2.6679 | 1.3629 | 1.6440 | 0.9940 | 0.4656 |
| blurpool | 29 / 4 | 10.5214 | 1.5375 | 0.3765 | 1.2359 | 0.6598 | 0.3934 |
| blurtanabata | 29 / 4 | 8.5502 | 6.1264 | 4.3840 | 2.0505 | 1.5007 | 1.0869 |
| blurwine | 29 / 4 | 0.8176 | 0.2167 | 0.1651 | 0.1520 | 0.1482 | 0.1305 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](shutter56-results.json)
