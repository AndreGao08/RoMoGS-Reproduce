# Native ORB-SLAM3 · 52 updates per training frame

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.6 | 25.153 | 0.804 | 0.090 | 0.18 | 29.610 | 0.927 | 0.071 | 5.89 |
| online | blurfactory | 76,400 | 2.6 | 18.428 | 0.505 | 0.384 | 0.01 | 20.221 | 0.598 | 0.372 | 5.49 |
| online | blurpool | 81,200 | 2.6 | 20.591 | 0.566 | 0.341 | 0.01 | 28.920 | 0.834 | 0.213 | 5.95 |
| online | blurtanabata | 81,200 | 2.6 | 14.438 | 0.391 | 0.445 | 0.02 | 17.946 | 0.591 | 0.361 | 5.68 |
| online | blurwine | 81,200 | 2.6 | 20.865 | 0.712 | 0.206 | 0.02 | 24.302 | 0.830 | 0.190 | 5.99 |
| online | **Mean** | 79,760 | 2.6 | 19.895 | 0.595 | 0.293 | 0.05 | 24.200 | 0.756 | 0.241 | 5.80 |
| offline 10,000 | blurcozy2room | 210,398 | 115.0 | 25.572 | 0.810 | 0.050 | 0.02 | 32.454 | 0.956 | 0.029 | 11.07 |
| offline 10,000 | blurfactory | 189,798 | 140.7 | 18.248 | 0.532 | 0.187 | 0.02 | 23.810 | 0.789 | 0.144 | 10.65 |
| offline 10,000 | blurpool | 207,626 | 108.5 | 20.542 | 0.552 | 0.242 | 0.02 | 32.393 | 0.909 | 0.069 | 10.95 |
| offline 10,000 | blurtanabata | 300,000 | 190.9 | 14.700 | 0.387 | 0.357 | 0.03 | 19.984 | 0.664 | 0.236 | 13.88 |
| offline 10,000 | blurwine | 244,142 | 134.8 | 21.544 | 0.746 | 0.090 | 0.02 | 26.792 | 0.894 | 0.068 | 12.14 |
| offline 10,000 | **Mean** | 230,393 | 138.0 | 20.121 | 0.605 | 0.185 | 0.02 | 27.086 | 0.842 | 0.109 | 11.74 |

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
| online | blurcozy2room | 26.790 | 0.887 | 0.078 |
| online | blurfactory | 18.769 | 0.547 | 0.379 |
| online | blurpool | 24.708 | 0.690 | 0.268 |
| online | blurtanabata | 16.168 | 0.485 | 0.416 |
| online | blurwine | 23.474 | 0.808 | 0.194 |
| online | **Mean** | 21.982 | 0.684 | 0.267 |
| offline 10,000 | blurcozy2room | 28.337 | 0.910 | 0.037 |
| offline 10,000 | blurfactory | 21.011 | 0.691 | 0.160 |
| offline 10,000 | blurpool | 26.355 | 0.728 | 0.127 |
| offline 10,000 | blurtanabata | 17.454 | 0.521 | 0.302 |
| offline 10,000 | blurwine | 24.519 | 0.850 | 0.075 |
| offline 10,000 | **Mean** | 23.535 | 0.740 | 0.140 |

## Predictions at frame arrival

Render at the current TrackMonocular pose with zero exposure before consuming the next packet. Only previous training views have updated the map. Timing includes rendering. Scoring reads the sharp images after mapping. The tracker saw those images at arrival.

| Scene | Views | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| blurcozy2room | 4 | 24.252 | 0.794 | 0.126 |
| blurfactory | 4 | 17.384 | 0.475 | 0.422 |
| blurpool | 4 | 19.190 | 0.528 | 0.378 |
| blurtanabata | 4 | 14.946 | 0.409 | 0.457 |
| blurwine | 4 | 18.613 | 0.616 | 0.279 |
| **Mean** | 20 | 18.877 | 0.564 | 0.333 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 13.08 | 10.77 | 120.3 |
| blurfactory | live | 34 | 27 | 13.30 | 10.56 | 114.0 |
| blurpool | live | 34 | 29 | 13.31 | 11.36 | 106.7 |
| blurtanabata | live | 34 | 29 | 13.06 | 11.14 | 112.4 |
| blurwine | live | 34 | 29 | 13.03 | 11.11 | 122.9 |
| **Pooled** | live | 170 | 142 | 13.16 | 10.99 | 115.1 |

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
| blurcozy2room | 28 / 4 | 5.6697 | 0.4645 | 0.1857 | 1.2972 | 0.1147 | 0.0887 |
| blurfactory | 27 / 4 | 6.0597 | 4.5893 | 1.9858 | 2.2345 | 1.6911 | 0.7026 |
| blurpool | 29 / 4 | 11.4308 | 1.8966 | 0.5505 | 1.2824 | 0.7076 | 0.4147 |
| blurtanabata | 29 / 4 | 14.2125 | 13.3419 | 12.5847 | 4.0560 | 3.8216 | 3.6983 |
| blurwine | 29 / 4 | 0.7688 | 0.2046 | 0.1638 | 0.1511 | 0.1570 | 0.1409 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](shutter52-results.json)
