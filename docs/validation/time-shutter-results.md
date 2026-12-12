# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.6 | 24.282 | 0.792 | 0.091 | 0.01 | 29.318 | 0.924 | 0.074 | 5.74 |
| online | blurfactory | 76,400 | 2.7 | 18.094 | 0.511 | 0.353 | 0.01 | 21.067 | 0.651 | 0.327 | 5.30 |
| online | blurpool | 81,200 | 2.6 | 20.850 | 0.578 | 0.339 | 0.01 | 28.906 | 0.838 | 0.214 | 5.40 |
| online | blurtanabata | 81,200 | 2.6 | 14.001 | 0.389 | 0.444 | 0.01 | 17.871 | 0.634 | 0.338 | 6.26 |
| online | blurwine | 81,200 | 2.5 | 19.805 | 0.662 | 0.223 | 0.01 | 23.570 | 0.812 | 0.204 | 5.66 |
| online | **Mean** | 79,760 | 2.6 | 19.406 | 0.586 | 0.290 | 0.01 | 24.146 | 0.772 | 0.231 | 5.67 |
| offline 3,000 | blurcozy2room | 125,655 | 21.1 | 24.413 | 0.795 | 0.056 | 0.02 | 31.231 | 0.953 | 0.033 | 7.95 |
| offline 3,000 | blurfactory | 113,871 | 20.5 | 18.225 | 0.526 | 0.252 | 0.02 | 23.788 | 0.796 | 0.211 | 7.24 |
| offline 3,000 | blurpool | 130,836 | 22.4 | 21.040 | 0.584 | 0.251 | 0.02 | 31.976 | 0.902 | 0.099 | 8.20 |
| offline 3,000 | blurtanabata | 181,381 | 24.9 | 14.157 | 0.402 | 0.367 | 0.02 | 21.234 | 0.741 | 0.209 | 10.23 |
| offline 3,000 | blurwine | 139,988 | 22.3 | 20.035 | 0.680 | 0.135 | 0.02 | 26.478 | 0.890 | 0.103 | 8.44 |
| offline 3,000 | **Mean** | 138,346 | 22.2 | 19.574 | 0.597 | 0.212 | 0.02 | 26.941 | 0.856 | 0.131 | 8.41 |

The shared network evaluated nine shutter times in one batch using a frame code. Simpson integration produced five poses around the midpoint. Online mapping combined the changing projected centers, depths and covariances into one ellipse and one depth key per Gaussian. The single sort cannot represent order changes.
The current blurred training image supplied the initial shutter direction. Optimization then updated all six components of camera motion.
Each camera started at its direct TrackMonocular pose. When ORB revised a past training keyframe, its replay camera and the centers seeded in it moved together. The original camera records and the native test poses stayed unchanged.
Other training cameras kept their arrival transform relative to the most recent available training keyframe until ORB published their own keyframe poses.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
BA continued the saved field and frame codes. It sorted and composited each of four exposure intervals independently, then averaged the four colors.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 27.260 | 0.894 | 0.079 |
| online | blurfactory | 19.601 | 0.588 | 0.336 |
| online | blurpool | 24.582 | 0.693 | 0.269 |
| online | blurtanabata | 15.694 | 0.473 | 0.419 |
| online | blurwine | 22.229 | 0.774 | 0.211 |
| online | **Mean** | 21.873 | 0.684 | 0.263 |
| offline 3,000 | blurcozy2room | 28.354 | 0.913 | 0.041 |
| offline 3,000 | blurfactory | 21.317 | 0.707 | 0.223 |
| offline 3,000 | blurpool | 25.705 | 0.717 | 0.149 |
| offline 3,000 | blurtanabata | 18.809 | 0.604 | 0.248 |
| offline 3,000 | blurwine | 23.480 | 0.827 | 0.115 |
| offline 3,000 | **Mean** | 23.533 | 0.754 | 0.155 |

## Predictions at frame arrival

Render at the current TrackMonocular pose with zero exposure before consuming the next packet. Only previous training views have updated the map. Timing includes rendering. Scoring reads the sharp images after mapping. The tracker saw those images at arrival.

| Scene | Views | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| blurcozy2room | 4 | 23.948 | 0.791 | 0.133 |
| blurfactory | 4 | 19.236 | 0.555 | 0.409 |
| blurpool | 4 | 19.366 | 0.536 | 0.376 |
| blurtanabata | 4 | 14.123 | 0.380 | 0.472 |
| blurwine | 4 | 18.235 | 0.593 | 0.287 |
| **Mean** | 20 | 18.981 | 0.571 | 0.335 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 13.11 | 10.79 | 106.9 |
| blurfactory | live | 34 | 27 | 12.60 | 10.01 | 110.9 |
| blurpool | live | 34 | 29 | 12.89 | 11.00 | 102.5 |
| blurtanabata | live | 34 | 29 | 13.11 | 11.18 | 103.7 |
| blurwine | live | 34 | 29 | 13.37 | 11.41 | 103.7 |
| **Pooled** | live | 170 | 142 | 13.01 | 10.87 | 105.2 |

## Published references

[RoMo-GS Table 1](https://arxiv.org/html/2610.24605v1#S4.T1) reports these five-scene means on Deblur-NeRF synthetic. Camera alignment and view coverage may differ from this run.

| Stage | Reference | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians |
|---|---|---:|---:|---:|---:|
| Online | RoMo-GS | 25.148 | 0.799 | 0.179 | 75,813 |
| Offline | BAD-Gaussians | 28.367 | 0.903 | 0.055 | 261,602 |

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 3,000 center % | Initial ° | Online ° | Offline 3,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 5.3215 | 0.4363 | 0.1515 | 1.1592 | 0.1074 | 0.0526 |
| blurfactory | 27 / 4 | 3.5999 | 2.4401 | 1.4116 | 1.3574 | 0.9063 | 0.4980 |
| blurpool | 29 / 4 | 10.7304 | 1.7949 | 0.6243 | 1.3626 | 0.8690 | 0.4438 |
| blurtanabata | 29 / 4 | 12.4745 | 10.1622 | 3.3910 | 4.3319 | 3.9048 | 1.9763 |
| blurwine | 29 / 4 | 1.0854 | 0.2372 | 0.1362 | 0.1736 | 0.1281 | 0.1117 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](time-shutter-results.json)
