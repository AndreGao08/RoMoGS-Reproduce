# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 24 of 25 held-out sharp views. The mapper triangulated landmarks from covered training views and normalized their median depth in the first training camera to 2.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 71,193 | 164.5 | 26.547 | 0.877 | 0.067 | 0.16 | 29.621 | 0.920 | 0.060 | 6.75 |
| online | blurfactory | 69,733 | 173.8 | 20.084 | 0.594 | 0.292 | 0.01 | 20.832 | 0.632 | 0.287 | 4.82 |
| online | blurpool | 71,431 | 164.4 | 23.859 | 0.665 | 0.294 | 0.02 | 26.138 | 0.759 | 0.235 | 6.37 |
| online | blurtanabata | 84,073 | 191.7 | 18.735 | 0.586 | 0.258 | 0.01 | 20.998 | 0.712 | 0.225 | 7.36 |
| online | blurwine | 86,448 | 184.8 | 23.368 | 0.799 | 0.150 | 0.01 | 24.021 | 0.818 | 0.146 | 6.85 |
| online | **Mean** | 76,576 | 175.8 | 22.519 | 0.704 | 0.212 | 0.04 | 24.322 | 0.768 | 0.191 | 6.43 |
| refined | blurcozy2room | 71,193 | 182.5 | 26.672 | 0.882 | 0.060 | 0.01 | 30.199 | 0.928 | 0.052 | 6.69 |
| refined | blurfactory | 69,733 | 194.5 | 20.290 | 0.606 | 0.277 | 0.01 | 21.122 | 0.648 | 0.272 | 5.01 |
| refined | blurpool | 71,431 | 180.2 | 24.314 | 0.683 | 0.272 | 0.02 | 26.861 | 0.784 | 0.207 | 6.42 |
| refined | blurtanabata | 84,073 | 213.4 | 19.328 | 0.613 | 0.223 | 0.02 | 22.453 | 0.772 | 0.180 | 7.11 |
| refined | blurwine | 86,448 | 205.1 | 23.640 | 0.810 | 0.136 | 0.01 | 24.403 | 0.830 | 0.132 | 6.83 |
| refined | **Mean** | 76,576 | 195.2 | 22.849 | 0.719 | 0.194 | 0.01 | 25.008 | 0.793 | 0.169 | 6.41 |

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Refined center % | Initial ° | Online ° | Refined ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 5 | 0.9879 | 0.6962 | 0.6962 | 0.3240 | 0.2513 | 0.2513 |
| blurfactory | 27 / 4 | 4.6243 | 4.3944 | 4.3944 | 1.7239 | 1.6643 | 1.6643 |
| blurpool | 29 / 5 | 2.3290 | 1.6259 | 1.6259 | 1.3246 | 1.2096 | 1.2096 |
| blurtanabata | 29 / 5 | 4.5168 | 4.0240 | 4.0240 | 0.9215 | 0.8618 | 0.8618 |
| blurwine | 29 / 5 | 0.3763 | 0.1556 | 0.1556 | 0.0928 | 0.0334 | 0.0334 |

blurfactory lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](orb-romo-results.json)
