# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 20 of 25 held-out sharp views. The mapper used native per-frame ORB poses and points without trajectory completion. Tracking saw all inputs. Only blurred training images supplied mapping losses.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 62,000 | 2.5 | 20.637 | 0.715 | 0.178 | 0.19 | 26.918 | 0.849 | 0.165 | 5.78 |
| online | blurfactory | 60,000 | 2.4 | 16.803 | 0.439 | 0.523 | 0.01 | 18.635 | 0.535 | 0.512 | 5.45 |
| online | blurpool | 64,000 | 2.4 | 20.744 | 0.560 | 0.417 | 0.02 | 24.629 | 0.706 | 0.361 | 5.55 |
| online | blurtanabata | 64,000 | 2.9 | 14.632 | 0.391 | 0.501 | 0.01 | 18.838 | 0.586 | 0.437 | 5.46 |
| online | blurwine | 64,000 | 2.5 | 19.521 | 0.629 | 0.332 | 0.02 | 21.926 | 0.737 | 0.321 | 5.60 |
| online | **Mean** | 62,800 | 2.5 | 18.468 | 0.547 | 0.390 | 0.05 | 22.189 | 0.683 | 0.359 | 5.57 |
| offline 5,000 | blurcozy2room | 189,616 | 70.9 | 20.616 | 0.722 | 0.087 | 0.02 | 29.764 | 0.912 | 0.063 | 10.78 |
| offline 5,000 | blurfactory | 148,750 | 80.7 | 15.872 | 0.406 | 0.292 | 0.02 | 22.468 | 0.705 | 0.250 | 9.06 |
| offline 5,000 | blurpool | 167,262 | 70.0 | 20.161 | 0.514 | 0.332 | 0.02 | 25.055 | 0.714 | 0.252 | 9.65 |
| offline 5,000 | blurtanabata | 231,034 | 84.2 | 14.043 | 0.354 | 0.351 | 0.02 | 21.628 | 0.726 | 0.214 | 12.03 |
| offline 5,000 | blurwine | 190,751 | 76.6 | 20.332 | 0.683 | 0.150 | 0.02 | 25.326 | 0.856 | 0.129 | 10.84 |
| offline 5,000 | **Mean** | 185,483 | 76.5 | 18.205 | 0.536 | 0.242 | 0.02 | 24.848 | 0.783 | 0.182 | 10.47 |

Online mapping matched the mass and covariance of a swept Gaussian. Offline refinement, when present, continued the same map with photometric bundle adjustment and Neural ODE exposure integration.

## Post-run pose transfer

Apply the two bracketing training pose corrections to the native test camera. Interpolate the corrected centers linearly and orientations by SLERP. This diagnostic needs a later training frame. It uses no test-image pose fitting.

| Stage | Scene | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|
| online | blurcozy2room | 25.670 | 0.824 | 0.167 |
| online | blurfactory | 18.047 | 0.496 | 0.517 |
| online | blurpool | 22.818 | 0.635 | 0.382 |
| online | blurtanabata | 15.937 | 0.448 | 0.481 |
| online | blurwine | 21.368 | 0.715 | 0.325 |
| online | **Mean** | 20.768 | 0.624 | 0.374 |
| offline 5,000 | blurcozy2room | 27.600 | 0.880 | 0.067 |
| offline 5,000 | blurfactory | 19.901 | 0.607 | 0.261 |
| offline 5,000 | blurpool | 23.362 | 0.634 | 0.270 |
| offline 5,000 | blurtanabata | 16.736 | 0.487 | 0.286 |
| offline 5,000 | blurwine | 23.002 | 0.792 | 0.137 |
| offline 5,000 | **Mean** | 22.120 | 0.680 | 0.204 |

## Online throughput

Live time runs from the first input request through the last synchronized update. Replay excludes tracking. Startup, serialization of the final map, BA and scoring are excluded. P95 measures inter-completion intervals over all visits.

| Scene | Source | Inputs | Mapped | Input FPS | Mapped FPS | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| blurcozy2room | live | 34 | 28 | 13.49 | 11.11 | 103.0 |
| blurfactory | live | 34 | 27 | 14.36 | 11.40 | 100.4 |
| blurpool | live | 34 | 29 | 13.94 | 11.89 | 102.0 |
| blurtanabata | live | 34 | 29 | 11.64 | 9.93 | 112.9 |
| blurwine | live | 34 | 29 | 13.81 | 11.78 | 101.1 |
| **Pooled** | live | 170 | 142 | 13.38 | 11.17 | 103.8 |

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Offline 5,000 center % | Initial ° | Online ° | Offline 5,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 4 | 4.8039 | 2.5642 | 2.2439 | 1.1193 | 0.6734 | 0.6114 |
| blurfactory | 27 / 4 | 5.0921 | 3.7884 | 3.4011 | 1.8010 | 1.3254 | 1.2040 |
| blurpool | 29 / 4 | 12.7099 | 8.0831 | 7.0171 | 1.1974 | 0.9155 | 0.7196 |
| blurtanabata | 29 / 4 | 7.5000 | 5.8607 | 5.0536 | 1.8607 | 1.7015 | 1.6996 |
| blurwine | 29 / 4 | 0.6487 | 0.3003 | 0.1883 | 0.1213 | 0.1745 | 0.1716 |

blurcozy2room lacks a native test pose for frame 0.

blurfactory lacks a native test pose for frame 0.

blurpool lacks a native test pose for frame 0.

blurtanabata lacks a native test pose for frame 0.

blurwine lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](direct-orb-results.json)
