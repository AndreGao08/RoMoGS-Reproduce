# RoMo-GS 复现

这个仓库保存 Jung 等人 RoMo-GS 的独立复现。主流程从模糊单目 RGB 图像估计 ORB-SLAM3 位姿和地标，以 MODP、DepthCov 增量建图，用解析曝光积分拟合模糊观测，最后以零曝光渲染清晰视角。[当前方法流程](当前方法流程.md) · [论文](https://arxiv.org/abs/2610.24605)

11 月的原版 Deblur-NeRF 五场实验在清晰留出视角上得到 **18.062 dB PSNR**，论文表 1 为 **25.148 dB**。EvBlender 的固定相机对照使用另一套数据，四场从固定 ORB 位姿的 **17.301 dB** 提高到固定数据集 GT 位姿的 **20.519 dB**。下面的短运行用于检查本机代码；历史实验设置和结果见方法文档。

## 本机从 EvBlender 原始图像建图

下面使用本机已有的 Tanabata 场景、ORB 词典和 DepthCov 权重。结果写入新建的运行目录。命令在 Bash 中执行。

```bash
cd /home/gao/Documents/RoMo-GS
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9
export OPENCV_IO_ENABLE_OPENEXR=1 OPENBLAS_NUM_THREADS=1
vendor=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
export PYTHONPATH="$PWD:$PWD/.local-deps:$vendor/fused-ssim:$vendor/MODP:$vendor/MODP/DepthCov-Modified${PYTHONPATH:+:$PYTHONPATH}"
scene=/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender/blurtanabata
mkdir -p runs
out=$(mktemp -d "$PWD/runs/tanabata-XXXXXX")

ROMO_ORB_CALIBRATED_BOOTSTRAP=1 python -m romo_gs.deblurnerf track \
  --scene "$scene" --evblender-metadata --realtime \
  --orb "$vendor/orb-generation-bridge/romo_orb" --vocab "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
  --features 8500 --fast-threshold 8 --min-fast 3 --output "$out/track"

python -m romo_gs.deblurnerf prepare \
  --scene "$scene" --evblender-metadata --tracks "$out/track" --output "$out/input" \
  --no-depth-cache --device cpu --alignment robust_orientation \
  --depth-model "$vendor/MODP/DepthCov-Modified/models/scannet.ckpt"

python -m scripts.run_modp_control \
  --modp "$vendor/MODP" --manifest "$out/input/sequence.json" --output "$out/map" \
  --width 192 --evaluation-width 192 --steps 2 --pose-opt-steps 1 --extra-points 160 \
  --pose-update paper --analytic --refine-motion --motion-adam per-camera \
  --keyframe-interval 0 --full-resolution-optimization --depthcov-preserve-aspect \
  --current-keyframe-insertion --log-densification --log-densification-weight ssim \
  --full-lm --lm-residual huber_ssim --color-transfer gamma22
```

地图位于 `$out/map/point_cloud.ply`，逐视角指标在 `$out/map/summary.json`，`sharp_*.png` 将清晰参考图和同视角渲染并排显示。这个示例把训练与评估分辨率降到 192 × 128，每个常规关键帧只做两步更新；与历史论文对照时还需对齐训练预算、相机配准和评分协议。

## 代码入口

| 用途 | 文件 |
| --- | --- |
| ORB 跟踪、原始帧与几何数据准备 | [deblurnerf.py](romo_gs/deblurnerf.py) · [ORB 桥接源码](scripts/orb/track.cpp) |
| 关键帧插入、曝光渲染、位姿和地图优化 | [主程序](scripts/run_modp_control.py) · [MODP 渲染适配](romo_gs/modp_render_control.py) · [CUDA 源码](romo_gs/cuda) · [LM 求解](romo_gs/full_lm.py) |
| EvBlender 固定数据集 GT 与固定 ORB 对照 | [位姿对照](scripts/run_evblender_fixed_oracle_poses.py) |
| 事件中点图、曝光 25%、50%、75% 时刻的跟踪 | [中点前端](scripts/prepare_evblender_event_frontend.py) · [三时刻前端](scripts/evblender_shutter_triplets.py) |
| 迭代预算、训练相机配准与清晰留出评估 | [EvBlender 迭代预算](scripts/run_evblender_modp_iteration_budget.py) · [拟合配准](scripts/fit_modp_reprojection_gauge.py) · [评分](scripts/score_modp_reprojection_gauge.py) |
| CPU 和 CUDA 公式、梯度及渲染一致性检查 | [check.py](romo_gs/check.py) |
| 11 月的实验入口和记录 | [实验脚本索引](experiments/README.md) · [历史实验说明](历史实验记录.md) |

## 环境与核验

复用上面的环境变量可直接检查数值实现。事件 HDF5 工具使用本机的 `iegs` 环境。

```bash
python -m romo_gs.check --device cpu
python -m romo_gs.check --device cuda
/home/gao/anaconda3/envs/iegs/bin/python -m scripts.evblender_shutter_triplets --help
```

[基础 Python 依赖](requirements.txt) 用于独立渲染与建图模块。主流程还依赖公开 MODP、ORB-SLAM3、Pangolin、DepthCov、fused-ssim，以及与 PyTorch/CUDA 匹配的 gsplat、lietorch。仓库附有[固定上游版本的构建脚本](scripts/build_paper_dependencies.sh)、[ORB 补丁](scripts/orb)和 [MODP 补丁](scripts/modp)。本机示例复用已经编译好的依赖。新构建的 ORB 桥默认生成在 `$ROMO_VENDOR_DIR/orb-bridge/romo_orb`。

本机 `.local-deps/` 使用 pytorch-lightning 1.8.6，并引用 `motion_3dgs` 环境中与本机匹配的 gsplat 1.4.0 和 lietorch。数据、权重、编译产物和运行输出独立保存在 Git 之外。这个 Git 快照依据留存的工程文件、写入记录、补丁及实验报告重建；旧运行的逐帧日志和地图只保留了一部分。
