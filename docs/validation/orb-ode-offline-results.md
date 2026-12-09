# Native ORB-SLAM3 RoMo-GS validation · offline bundle adjustment

Seed 7. The forward tracker visited frames 0–33 in each scene. The evaluation covers 24 of 25 held-out sharp views. The mapper triangulated landmarks from covered training views and normalized their median depth in the first training camera to 2.

## Frozen-map image quality

Native scores use the exported ORB camera. Fitted scores use the same sharp image to fit and score each camera independently, holding the map fixed. Adam minimizes 0.8 L1 + 0.2 (1 − SSIM) at reduction factors 12, 4, 2 and 1. The fit retains the checkpoint with the lowest full-resolution loss, including the initial pose.

Scores average covered views within each scene, then weight scenes equally. Mapping time is cumulative through each snapshot. Evaluation time covers all scored views in a scene. Offline stages give the number of shuffled single-frame training updates.

| Stage | Scene | Gaussians | Map s | Native PSNR | SSIM | LPIPS | Eval s | Fitted PSNR | SSIM | LPIPS | Eval s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| offline 15,000 | blurcozy2room | 300,000 | 834.6 | 24.822 | 0.841 | 0.051 | 0.24 | 31.643 | 0.954 | 0.034 | 21.48 |
| offline 15,000 | blurfactory | 300,000 | 827.8 | 18.986 | 0.525 | 0.199 | 0.03 | 23.513 | 0.776 | 0.166 | 16.91 |
| offline 15,000 | blurpool | 300,000 | 756.5 | 26.321 | 0.740 | 0.157 | 0.03 | 32.510 | 0.916 | 0.065 | 21.20 |
| offline 15,000 | blurtanabata | 300,000 | 862.6 | 18.567 | 0.551 | 0.152 | 0.03 | 26.594 | 0.897 | 0.066 | 20.62 |
| offline 15,000 | blurwine | 300,000 | 848.4 | 21.037 | 0.683 | 0.098 | 0.03 | 27.392 | 0.910 | 0.068 | 21.29 |
| offline 15,000 | **Mean** | 300,000 | 826.0 | 21.947 | 0.668 | 0.131 | 0.07 | 28.330 | 0.890 | 0.079 | 20.30 |
| offline 30,000 | blurcozy2room | 300,000 | 1825.0 | 24.903 | 0.841 | 0.045 | 0.03 | 32.297 | 0.956 | 0.027 | 21.63 |
| offline 30,000 | blurfactory | 300,000 | 1905.5 | 18.807 | 0.512 | 0.184 | 0.03 | 23.592 | 0.780 | 0.147 | 16.88 |
| offline 30,000 | blurpool | 300,000 | 1628.0 | 26.239 | 0.734 | 0.147 | 0.03 | 32.498 | 0.915 | 0.053 | 21.08 |
| offline 30,000 | blurtanabata | 300,000 | 1804.2 | 18.509 | 0.546 | 0.149 | 0.03 | 26.498 | 0.894 | 0.060 | 20.30 |
| offline 30,000 | blurwine | 300,000 | 1817.0 | 21.083 | 0.681 | 0.090 | 0.04 | 27.715 | 0.912 | 0.059 | 21.87 |
| offline 30,000 | **Mean** | 300,000 | 1795.9 | 21.908 | 0.663 | 0.123 | 0.03 | 28.520 | 0.891 | 0.069 | 20.35 |

blurcozy2room used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurfactory used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurpool used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurtanabata used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

blurwine used Neural ODE exposure integration with 5-point quadrature and up to 8 segments per Gaussian.

RoMo-GS reports five-scene means of 25.148 dB PSNR, 0.799 SSIM, 0.179 LPIPS and 75,813 Gaussians. [Paper Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

## Training pose RMSE

Each trajectory receives its own robust Sim(3) alignment on covered training cameras. Center RMSE is a percentage of the bounding-box diagonal of all official training centers. Rotation RMSE is in degrees.

| Scene | Train / test | Initial center % | Offline 15,000 center % | Offline 30,000 center % | Initial ° | Offline 15,000 ° | Offline 30,000 ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| blurcozy2room | 28 / 5 | 0.9879 | 0.2414 | 0.2290 | 0.3240 | 0.1061 | 0.0998 |
| blurfactory | 27 / 4 | 4.6243 | 3.4832 | 3.4275 | 1.7239 | 1.2920 | 1.2676 |
| blurpool | 29 / 5 | 2.3290 | 0.3856 | 0.3706 | 1.3246 | 0.2898 | 0.2798 |
| blurtanabata | 29 / 5 | 4.5168 | 3.1555 | 3.0842 | 0.9215 | 0.5040 | 0.4942 |
| blurwine | 29 / 5 | 0.3763 | 0.1162 | 0.1149 | 0.0928 | 0.0301 | 0.0305 |

blurfactory lacks a native test pose for frame 0.

The full-precision results include physical frame IDs, per-view scores, camera matrices and aligned pose errors. [Results JSON](orb-ode-offline-results.json)
