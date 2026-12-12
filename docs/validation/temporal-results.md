# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper started from per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses. Initial training pose errors use uncorrected ORB poses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 52,450 | 2.7 | 23.180 | 0.750 | 0.093 | 0.09 | 29.518 | 0.934 | 0.068 | 4.88 |
| online | blurfactory | 51,100 | 2.8 | 20.513 | 0.663 | 0.316 | 0.01 | 22.859 | 0.770 | 0.304 | 4.61 |
| online | blurpool | 53,800 | 2.7 | 20.201 | 0.555 | 0.366 | 0.01 | 29.168 | 0.837 | 0.225 | 5.49 |
| online | blurtanabata | 53,800 | 2.9 | 16.135 | 0.503 | 0.341 | 0.01 | 24.322 | 0.843 | 0.188 | 4.60 |
| online | blurwine | 53,800 | 2.7 | 15.367 | 0.464 | 0.324 | 0.01 | 24.252 | 0.829 | 0.217 | 4.61 |
| online | **Mean** | 52,990 | 2.8 | 19.079 | 0.587 | 0.288 | 0.03 | 26.024 | 0.843 | 0.200 | 4.84 |
| offline 15,000 | blurcozy2room | 214,097 | 164.3 | 23.915 | 0.763 | 0.055 | 0.02 | 31.639 | 0.957 | 0.029 | 11.04 |
| offline 15,000 | blurfactory | 173,123 | 170.5 | 19.735 | 0.605 | 0.190 | 0.01 | 23.866 | 0.812 | 0.161 | 9.78 |
| offline 15,000 | blurpool | 201,294 | 165.0 | 20.535 | 0.557 | 0.248 | 0.02 | 33.264 | 0.925 | 0.053 | 11.34 |
| offline 15,000 | blurtanabata | 231,749 | 177.0 | 15.626 | 0.470 | 0.265 | 0.02 | 26.759 | 0.905 | 0.064 | 12.02 |
| offline 15,000 | blurwine | 248,116 | 198.1 | 16.356 | 0.503 | 0.205 | 0.02 | 26.805 | 0.901 | 0.073 | 12.53 |
| offline 15,000 | **Mean** | 213,676 | 175.0 | 19.234 | 0.579 | 0.193 | 0.02 | 28.467 | 0.900 | 0.076 | 11.34 |

The shared network evaluated nine shutter times in one batch using a frame code. Simpson integration produced five poses around the midpoint. Online mapping used one depth order for the exposure, so it could not represent changes in that order.
Online mapping fitted a linear velocity to each Gaussian's five projected centers. Four samples along that line shared an ellipse whose shape accounted for depth variation and residual motion. One traversal tracked four transmittances and averaged the composited colors.
The current blurred training image supplied the initial shutter direction. Optimization then updated all six components of camera motion.
The original TrackMonocular records and native test poses stayed unchanged. When the mapper accepted a keyframe revision, its camera and the Gaussian centers seeded in it moved together.
For 18 weak training poses, sparse optical flow from earlier training views and PnP supplied the mapper's initialization. These cameras ignored later ORB promotion and retained their training reference.
Non-keyframes retained their transform relative to the latest available training keyframe until the mapper accepted a new pose.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
BA continued the saved field and frame codes.
BA computed a separate ellipse for each of four exposure intervals. One traversal of a shared depth order tracked four transmittances and averaged the composited colors.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 26.217 | 0.857 | 0.079 |
| online | blurfactory | 21.106 | 0.693 | 0.313 |
| online | blurpool | 24.232 | 0.678 | 0.277 |
| online | blurtanabata | 18.825 | 0.624 | 0.260 |
| online | blurwine | 21.150 | 0.732 | 0.229 |
| online | **Mean** | 22.306 | 0.717 | 0.232 |
| offline 15,000 | blurcozy2room | 26.849 | 0.863 | 0.044 |
| offline 15,000 | blurfactory | 21.168 | 0.692 | 0.178 |
| offline 15,000 | blurpool | 24.563 | 0.682 | 0.123 |
| offline 15,000 | blurtanabata | 19.412 | 0.634 | 0.163 |
| offline 15,000 | blurwine | 21.403 | 0.745 | 0.096 |
| offline 15,000 | **Mean** | 22.679 | 0.723 | 0.121 |

## Predictions at frame arrival

Render at the current TrackMonocular pose with zero exposure before consuming the next packet. Only previous training views have updated the map. Timing includes rendering. Scoring reads the sharp images after mapping. The tracker saw those images at arrival.

| Scene | Views | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| blurcozy2room | 4 | 22.395 | 0.748 | 0.129 |
| blurfactory | 4 | 20.007 | 0.614 | 0.374 |
| blurpool | 4 | 19.068 | 0.507 | 0.401 |
| blurtanabata | 4 | 15.614 | 0.480 | 0.372 |
| blurwine | 4 | 17.930 | 0.567 | 0.314 |
| **Mean** | 20 | 19.003 | 0.583 | 0.318 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 12.46 | 10.26 | 114.9 |
| blurfactory | live | 34 | 27 | 11.95 | 9.49 | 124.3 |
| blurpool | live | 34 | 29 | 12.45 | 10.62 | 112.7 |
| blurtanabata | live | 34 | 29 | 11.59 | 9.89 | 118.0 |
| blurwine | live | 34 | 29 | 12.82 | 10.93 | 110.9 |
| **Pooled** | live | 170 | 142 | 12.24 | 10.22 | 121.2 |

## Published references

[RoMo-GS Table 1](https://arxiv.org/html/2610.24605v1#S4.T1) reports these five-scene means on Deblur-NeRF synthetic. Camera alignment and view coverage may differ from this run.

| Stage | Reference | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians |
|---|---|---:|---:|---:|---:|
| Online | RoMo-GS | 25.148 | 0.799 | 0.179 | 75,813 |
| Offline | BAD-Gaussians | 28.367 | 0.903 | 0.055 | 261,602 |

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 15,000 center % | Initial ° | Online ° | Offline 15,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 6.6639 | 0.2522 | 0.1494 | 1.4048 | 0.0695 | 0.0802 |
| blurfactory | 27 / 4 | 2.9875 | 1.5571 | 0.6549 | 1.1873 | 0.6169 | 0.2337 |
| blurpool | 29 / 4 | 11.4868 | 2.1736 | 0.3738 | 1.4652 | 0.3987 | 0.4109 |
| blurtanabata | 29 / 4 | 9.8430 | 0.2746 | 0.1702 | 2.5105 | 0.4874 | 0.3760 |
| blurwine | 29 / 4 | 5.3971 | 0.4328 | 0.2763 | 1.1218 | 0.4738 | 0.4140 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](temporal-results.json)
