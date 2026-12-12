# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper started from per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses. Initial training pose errors use uncorrected ORB poses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 78,800 | 2.6 | 24.317 | 0.790 | 0.095 | 0.09 | 29.672 | 0.928 | 0.077 | 5.37 |
| online | blurfactory | 76,400 | 2.5 | 17.622 | 0.497 | 0.383 | 0.01 | 20.780 | 0.639 | 0.357 | 5.23 |
| online | blurpool | 81,200 | 2.5 | 20.917 | 0.571 | 0.330 | 0.01 | 28.329 | 0.819 | 0.213 | 5.35 |
| online | blurtanabata | 81,200 | 2.7 | 15.303 | 0.438 | 0.365 | 0.01 | 22.840 | 0.782 | 0.256 | 5.41 |
| online | blurwine | 81,200 | 2.6 | 19.680 | 0.654 | 0.239 | 0.01 | 24.046 | 0.821 | 0.218 | 5.59 |
| online | **Mean** | 79,760 | 2.6 | 19.568 | 0.590 | 0.282 | 0.03 | 25.133 | 0.798 | 0.224 | 5.39 |
| offline 12,000 | blurcozy2room | 202,402 | 135.2 | 24.404 | 0.796 | 0.053 | 0.02 | 31.548 | 0.956 | 0.029 | 10.62 |
| offline 12,000 | blurfactory | 182,099 | 139.7 | 17.137 | 0.468 | 0.228 | 0.02 | 23.547 | 0.793 | 0.175 | 9.40 |
| offline 12,000 | blurpool | 208,156 | 128.0 | 20.649 | 0.555 | 0.230 | 0.02 | 32.782 | 0.915 | 0.059 | 10.68 |
| offline 12,000 | blurtanabata | 231,123 | 142.3 | 14.996 | 0.416 | 0.244 | 0.02 | 26.131 | 0.889 | 0.076 | 11.28 |
| offline 12,000 | blurwine | 237,189 | 156.7 | 19.812 | 0.675 | 0.105 | 0.02 | 26.747 | 0.900 | 0.073 | 11.59 |
| offline 12,000 | **Mean** | 212,194 | 140.4 | 19.400 | 0.582 | 0.172 | 0.02 | 28.151 | 0.890 | 0.082 | 10.71 |

The shared network evaluated nine shutter times in one batch using a frame code. Simpson integration produced five poses around the midpoint. Online mapping combined the changing projected centers, depths and covariances into one ellipse and one depth key per Gaussian. The single sort cannot represent order changes.
One traversal maintained early and late transmittance. The two alpha values share a footprint and their mean equals its opacity at each pixel.
The current blurred training image supplied the initial shutter direction. Optimization then updated all six components of camera motion.
The original TrackMonocular records and native test poses stayed unchanged. When the mapper accepted a keyframe revision, its camera and the Gaussian centers seeded in it moved together.
For 12 weak training poses, sparse optical flow from earlier training views and PnP supplied the mapper's initialization. These cameras ignored later ORB promotion and retained their training reference.
Non-keyframes retained their transform relative to the latest available training keyframe until the mapper accepted a new pose.
Offline photometric bundle adjustment continued the saved map, midpoints and motion.
BA continued the saved field and frame codes.
BA kept four interval ellipses per Gaussian and accumulated four transmittances in one traversal of the same sorted list.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 27.998 | 0.901 | 0.082 |
| online | blurfactory | 20.015 | 0.611 | 0.363 |
| online | blurpool | 24.766 | 0.689 | 0.250 |
| online | blurtanabata | 19.921 | 0.653 | 0.281 |
| online | blurwine | 22.977 | 0.793 | 0.223 |
| online | **Mean** | 23.136 | 0.729 | 0.240 |
| offline 12,000 | blurcozy2room | 28.626 | 0.916 | 0.037 |
| offline 12,000 | blurfactory | 21.256 | 0.714 | 0.186 |
| offline 12,000 | blurpool | 27.890 | 0.770 | 0.101 |
| offline 12,000 | blurtanabata | 20.543 | 0.690 | 0.119 |
| offline 12,000 | blurwine | 24.279 | 0.847 | 0.082 |
| offline 12,000 | **Mean** | 24.519 | 0.787 | 0.105 |

## Predictions at frame arrival

Render at the current TrackMonocular pose with zero exposure before consuming the next packet. Only previous training views have updated the map. Timing includes rendering. Scoring reads the sharp images after mapping. The tracker saw those images at arrival.

| Scene | Views | PSNR | SSIM | LPIPS |
|---|---:|---:|---:|---:|
| blurcozy2room | 4 | 24.023 | 0.794 | 0.140 |
| blurfactory | 4 | 18.832 | 0.545 | 0.427 |
| blurpool | 4 | 19.173 | 0.534 | 0.389 |
| blurtanabata | 4 | 14.931 | 0.409 | 0.416 |
| blurwine | 4 | 18.558 | 0.609 | 0.313 |
| **Mean** | 20 | 19.103 | 0.578 | 0.337 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 13.29 | 10.95 | 137.4 |
| blurfactory | live | 34 | 27 | 13.54 | 10.75 | 139.6 |
| blurpool | live | 34 | 29 | 13.43 | 11.45 | 132.9 |
| blurtanabata | live | 34 | 29 | 12.78 | 10.90 | 118.7 |
| blurwine | live | 34 | 29 | 13.23 | 11.28 | 123.7 |
| **Pooled** | live | 170 | 142 | 13.25 | 11.07 | 136.3 |

## Published references

[RoMo-GS Table 1](https://arxiv.org/html/2610.24605v1#S4.T1) reports these five-scene means on Deblur-NeRF synthetic. Camera alignment and view coverage may differ from this run.

| Stage | Reference | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians |
|---|---|---:|---:|---:|---:|
| Online | RoMo-GS | 25.148 | 0.799 | 0.179 | 75,813 |
| Offline | BAD-Gaussians | 28.367 | 0.903 | 0.055 | 261,602 |

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 12,000 center % | Initial ° | Online ° | Offline 12,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 5.5056 | 0.4115 | 0.1461 | 1.1600 | 0.0855 | 0.0774 |
| blurfactory | 27 / 4 | 4.8064 | 3.7823 | 1.3996 | 1.8244 | 1.4122 | 0.4883 |
| blurpool | 29 / 4 | 10.1860 | 2.4801 | 0.4309 | 1.3647 | 0.4617 | 0.4679 |
| blurtanabata | 29 / 4 | 7.5355 | 0.4057 | 0.2072 | 1.7620 | 0.6397 | 0.5451 |
| blurwine | 29 / 4 | 1.1190 | 0.2440 | 0.1429 | 0.1724 | 0.1314 | 0.1311 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](visibility-results.json)
