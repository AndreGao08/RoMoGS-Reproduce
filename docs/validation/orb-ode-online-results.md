# Native ORB-SLAM3 RoMo-GS validation

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 24 of 25 held-out sharp views. The mapper triangulated landmarks from covered training views and normalized their median depth in the first training camera to 2.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| online | blurcozy2room | 71,280 | 317.4 | 26.542 | 0.877 | 0.064 | 0.24 | 29.979 | 0.924 | 0.056 | 9.90 |
| online | blurfactory | 69,766 | 309.7 | 20.102 | 0.613 | 0.262 | 0.02 | 21.164 | 0.660 | 0.257 | 7.91 |
| online | blurpool | 71,315 | 332.4 | 25.262 | 0.712 | 0.249 | 0.03 | 28.448 | 0.824 | 0.181 | 9.81 |
| online | blurtanabata | 84,103 | 352.8 | 18.880 | 0.587 | 0.249 | 0.03 | 21.698 | 0.738 | 0.209 | 10.08 |
| online | blurwine | 85,940 | 350.6 | 23.405 | 0.799 | 0.159 | 0.03 | 23.938 | 0.814 | 0.157 | 10.02 |
| online | **Mean** | 76,481 | 332.6 | 22.838 | 0.718 | 0.197 | 0.07 | 25.045 | 0.792 | 0.172 | 9.54 |
| refined | blurcozy2room | 71,280 | 349.6 | 26.657 | 0.881 | 0.064 | 0.03 | 29.949 | 0.927 | 0.056 | 9.89 |
| refined | blurfactory | 69,766 | 345.0 | 20.359 | 0.628 | 0.243 | 0.02 | 21.525 | 0.680 | 0.238 | 7.80 |
| refined | blurpool | 71,315 | 363.4 | 25.489 | 0.723 | 0.234 | 0.03 | 29.171 | 0.845 | 0.161 | 9.62 |
| refined | blurtanabata | 84,103 | 390.6 | 19.279 | 0.609 | 0.225 | 0.03 | 22.887 | 0.787 | 0.177 | 10.10 |
| refined | blurwine | 85,940 | 387.2 | 23.648 | 0.808 | 0.148 | 0.03 | 24.286 | 0.825 | 0.146 | 10.04 |
| refined | **Mean** | 76,481 | 367.2 | 23.086 | 0.730 | 0.183 | 0.02 | 25.564 | 0.813 | 0.156 | 9.49 |

blurcozy2room used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurfactory used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurpool used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurtanabata used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurwine used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Online center % | Refined center % | Initial ° | Online ° | Refined ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 5 | 0.9879 | 0.6809 | 0.6809 | 0.3240 | 0.2468 | 0.2468 |
| blurfactory | 27 / 4 | 4.6243 | 4.3968 | 4.3968 | 1.7239 | 1.6704 | 1.6704 |
| blurpool | 29 / 5 | 2.3290 | 1.7504 | 1.7504 | 1.3246 | 1.2199 | 1.2199 |
| blurtanabata | 29 / 5 | 4.5168 | 3.9397 | 3.9397 | 0.9215 | 0.8573 | 0.8573 |
| blurwine | 29 / 5 | 0.3763 | 0.1660 | 0.1660 | 0.0928 | 0.0370 | 0.0370 |

blurfactory lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](orb-ode-online-results.json)
