# RoMo-GS 独立复现

从模糊单目 RGB 估计相机轨迹和稀疏地标，用 DepthCov 初始化深度、用 MODP 增量建图。训练时对每个投影高斯做解析曝光积分，评测时将曝光设为零，渲染清晰留出视角。原版 Deblur-NeRF 五场中，固定名义位姿的在线后端达到 **25.475 dB**；从模糊 RGB 估计相机的批量 COLMAP 加全局优化达到 **22.938 dB**。两者使用不同的相机信息和优化预算。[RoMo-GS，arXiv:2610.24605v1](https://arxiv.org/html/2610.24605v1)

## 论文方法与源码

| 章节与方法 | 本仓库实现 | 源码 |
| --- | --- | --- |
| §3.1 Exposure-Integrated Motion Blur | 投影中心沿曝光轨迹移动，解析积分每个高斯的不透明度。`attach_exposure_integrated_renderer` 接入 MODP 的单相机和批量渲染。 | [投影](romo_gs/geometry.py) · [渲染适配](romo_gs/modp_render_control.py) |
| §3.1 Blur-Aware AccuTile Rasterization | 计算曝光期间椭圆扫过的 tile，按深度排序并合成像素。 | [tile 列表](romo_gs/render.py) · [CUDA 覆盖](romo_gs/cuda/swept_tiles.cu) · [光栅化](romo_gs/cuda/rasterize.cu) |
| §3.2 Pose and Velocity Optimization | `CameraPoseOptimizer` 对相机到世界的旋转左乘指数映射，对世界坐标中的相机中心加平移。支持平移、旋转各自的学习率、首关键帧锚定和逐相机速度 Adam。 | [相机与速度优化](romo_gs/modp_render_control.py) |
| §3.2 Online LM Refinement | `online_lm_refinement` 在关键帧 Adam 之后冻结相机，对活跃高斯调用 `full_lm_step`，接受后写回参数。 | [MODP 接口](romo_gs/modp_render_control.py) · [LM 与 PCG](romo_gs/full_lm.py) |
| §3.3 Hessian-based Online Gaussian Pruning | `HessianOnlinePruning` 累积不透明度曲率分数与可见次数，在观测超过 10 次的高斯中按分数剪除。 | [评分与剪枝](romo_gs/modp_render_control.py) · [增点与剪枝顺序](scripts/modp/current_frame_insertion.py) |
| §3.3 Depth-based Additional Gaussian Initialization | `depth_based_init_weights` 结合 LoG 与结构相似度选择补充像素，`use_depth_based_initialization` 将采样接入 DepthCov 和体素筛选。 | [像素采样](romo_gs/modp_render_control.py) · [深度估计接口](romo_gs/depthcov.py) |

## 已验证的结果

**原版 Deblur-NeRF Synthetic** 包含 Cozy2Room、Factory、Pool、Tanabata、Wine。每场 34 帧，29 张模糊图供训练，序号 0、8、16、24、32 的五张清晰图供评测。先对场内留出视角求均值，再对五场等权平均。视觉前端行报告训练位姿重拟合后的 Sim(3) 评分。表内“在线”指建图阶段，批量 COLMAP 和 ORB post-BA 均使用整段训练序列。[逐场数据与计时](docs/validation/stage1-4-results.json) · [论文 Table 1](https://arxiv.org/html/2610.24605v1#S4.T1)

| 相机来源与建图预算 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | 平均高斯数 | 平均建图时间 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 论文 Table 1 | 25.148 | 0.799 | 0.179 | 75,813 | 41.68 |
| 固定名义位姿 · `online_25` | 23.312 | 0.734 | 0.260 | 72,813 | 73.9（复测折合 57.8） |
| 固定名义位姿 · `online_50` | 24.540 | 0.776 | 0.198 | 73,132 | 178.7 |
| 固定名义位姿 · `online_100` | **25.475** | **0.812** | **0.154** | **73,300** | 413.0 |
| 固定名义位姿 · `global_100_400` | 25.746–25.789 | 0.821–0.823 | 0.142–0.144 | 73,279¹ | 447.7¹ |
| 模糊 RGB COLMAP · `online_25` | 22.519 | 0.697 | 0.255 | 75,862 | 138.3 |
| 模糊 RGB COLMAP · `global_100_400` | **22.938** | **0.713** | **0.149** | **75,868** | 715.9 |
| 单目 ORB-SLAM3 post-BA · `global_100_400` | 16.342 | 0.421 | 0.456 | 68,656 | 583.3 |

¹ 范围两端来自 Stage 3 本机和 Stage 4 A100 的独立运行；点数、用时取 A100。仓库时间从启动 mapper 建图循环计至地图导出，包含启用的全局优化，前端、准备与留出评测另计。`online_25` 首轮并发实测为 73.9 s；用独占设备复测的 Tanabata、Wine 替换同场原计时后，五场平均为 57.8 s。

**ORB 的误差有明显的场景差异。** post-BA 全局建图在 Pool 的原始 / 重拟合坐标系分别得到 23.05 / **24.78 dB**，Wine 为 **22.19** / 21.76 dB。Factory 和 Tanabata 的宽基线模糊特征引起轨迹漂移，重拟合后分别为 16.30 和 12.26 dB。Cozy2Room 出现初始化翻转，按相机中心配准后仍只有 6.61 dB。

**EvBlender 补充验证** 使用数据集记录的曝光时长。Stage 1 在固定 GT 相机的 blurfactory 上将清晰视角 PSNR 从 **20.721 提高到 21.544 dB**，高斯长短轴比的 P90 从 **54.96 降至 6.02**。Stage 2 在真实 ORB 轨迹的 blurwine 上，从基线到解锁位姿并全局优化，训练配准后的 PSNR 从 **15.147 提高到 20.575 dB（+5.428）**；训练相机平移 ATE 从初始 0.05359 降到 0.00871（−83.7%，归一化 GT 单位）。

修复覆盖三个环节。首先按 MODP 的批量与场景缩放反算有效 `means_lr`、`opacities_lr`，对过大的对数轴比施加约束。其次解锁曝光内平移和旋转的速度修正尺度，原版 Synthetic 在论文对照中直接拟合 `encoded` RGB。最后分别设置位姿平移与旋转步长、锚定首关键帧，并在 post-BA 轨迹下用共同观测的 ORB 地标 ID 重新三角化。

## 快速复现

以下代码块在本机**同一个 Bash 会话**中顺序运行。建图依赖已编译的 MODP、DepthCov（含 ScanNet 权重）、gsplat、lietorch、fused-ssim；ORB 跟踪另需桥接程序和词典。新机器可按固定提交构建依赖，并相应修改路径和 GPU 架构。[基础依赖](requirements.txt) · [构建脚本](scripts/build_paper_dependencies.sh)

```bash
cd /home/gao/Documents/RoMo-GS
export PATH="/home/gao/anaconda3/envs/exploration/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.1 TORCH_CUDA_ARCH_LIST=8.9
export OPENBLAS_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
vendor=/home/gao/Documents/Codex/2026-11-20/new-chat/work/romo-sources
export PYTHONPATH="$PWD:$PWD/.local-deps:$vendor/fused-ssim:$vendor/MODP:$vendor/MODP/DepthCov-Modified${PYTHONPATH:+:$PYTHONPATH}"
python -m romo_gs.check --device cpu
python -m romo_gs.check --device cuda
mkdir -p runs
out=$(mktemp -d "$PWD/runs/repro-XXXXXX")
prep=(--no-depth-cache --device cpu --depth-model "$vendor/MODP/DepthCov-Modified/models/scannet.ckpt")
map=(python -m scripts.run_modp_control --modp "$vendor/MODP" --analytic --color-transfer encoded
     --refine-motion --motion-adam per-camera --motion-linear-scale .08 --motion-angular-scale .04
     --means-lr .00024 --opacities-lr .05 --gaussian-shape-loss log-ratio --min-scale-ratio 10 --lambda-g 1
     --keyframe-interval 0 --full-resolution-optimization --depthcov-preserve-aspect
     --current-keyframe-insertion --depth-based-init --depth-based-init-weight dssim)
```

### 五场下载与固定名义位姿

`prepare` 用训练帧的标称相机和模糊 RGB 特征构造稀疏点。原版数据采用 30 Hz、曝光占帧间隔 0.6 的假设（20 ms）。以下为原图分辨率的 `online_100`。复现 25 / 50 步时，将常规关键帧步数与全局窗口大小分别改为 25 / 4、50 / 6。`global_100_400` 在 100 / 8 基础上增加 `--post-refinement-steps 400 --post-refine-motion`，输出到新目录。

```bash
python scripts/fetch_deblurnerf.py --output data/deblurnerf
scenes=(blurcozy2room blurfactory blurpool blurtanabata blurwine)
for scene in "${scenes[@]}"; do
  python -m romo_gs.deblurnerf prepare --scene "data/deblurnerf/$scene" \
    "${prep[@]}" --known-cameras --alignment robust_orientation --exposure-fraction .6 \
    --output "$out/nominal/$scene"
  "${map[@]}" --manifest "$out/nominal/$scene/sequence.json" --output "$out/online_100/$scene" \
    --fixed-camera --steps 100 --global-window-size 8 --extra-points 2600
done
```

该组实测采用 LoG × DSSIM 权重。检验 §3.3 的 SSIM 权重可选 `--depth-based-init-weight ssim`。单独启用论文的在线 LM 和 Hessian 剪枝可分别加入 `--full-lm --lm-residual huber_ssim` 与 `--hessian-prune-ratio .05`；上表的预算对照关闭了这两项。

### 模糊 RGB 前端与训练位姿重对齐

Pool 示例复用 Stage 4 的前端设置。ORB 只跟踪训练帧；`--orb-diagnostics` 记录最终 EuRoC 轨迹和逐帧地标观测。`--use-final-orb-poses` 使用无重置轨迹的 post-BA 位姿并重建稀疏点，省略它可使用首次跟踪位姿。五场实验中，Pool 与 Wine 使用 2,500 个特征、FAST 阈值 15 / 5；其余三场使用 4,000 个特征、阈值 12 / 5。除 Pool 外均启用 calibrated bootstrap。Cozy2Room 的方向配准得到非正尺度，归档评测改用 `--alignment positions`。

```bash
scene=blurpool
rgb="data/deblurnerf/$scene"
orb="$vendor/orb-generation-bridge/romo_orb"
ROMO_ORB_CALIBRATED_BOOTSTRAP=0 python -m romo_gs.deblurnerf track --scene "$rgb" \
  --orb "$orb" --vocab "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" --orb-diagnostics \
  --features 2500 --fast-threshold 15 --min-fast 5 --min-wall-interval-ms 500 --output "$out/orb-tracks"
python -m romo_gs.deblurnerf prepare --scene "$rgb" "${prep[@]}" --exposure-fraction .6 \
  --tracks "$out/orb-tracks" --use-final-orb-poses --alignment robust_orientation --output "$out/orb-input"
global=(--steps 100 --global-window-size 8 --extra-points 2600 --pose-update romo --anchor-first-pose
        --pose-opt-steps 100 --pose-lr .003 --pose-rot-lr .0015
        --post-refinement-steps 400 --post-refine-pose --post-refine-motion)
"${map[@]}" "${global[@]}" --manifest "$out/orb-input/sequence.json" --output "$out/orb-global"
python -m scripts.audit_modp_pose_refit --scene "$rgb" "$out/orb-global"
```

同场的批量 COLMAP 前端只读取名义清单中的训练图像路径、编号和内参。下例使用本机 PyCOLMAP 0.6.0。Pool 采用低视差设置，其余四场使用默认三角化参数。

```bash
/home/gao/anaconda3/envs/magician/bin/python -m scripts.prepare_blurred_colmap \
  --manifest "$out/nominal/$scene/sequence.json" --low-parallax --output "$out/colmap-tracks"
python -m romo_gs.deblurnerf prepare --scene "$rgb" "${prep[@]}" --exposure-fraction .6 \
  --tracks "$out/colmap-tracks" --alignment robust_orientation --output "$out/colmap-input"
"${map[@]}" "${global[@]}" --manifest "$out/colmap-input/sequence.json" --output "$out/colmap-global"
python -m scripts.audit_modp_pose_refit --scene "$rgb" "$out/colmap-global"
```

`summary.json` 记录原始配准下的逐视角指标。评测工具冻结 `point_cloud.ply`，只用跟踪到的训练相机与对应参考位姿拟合 Sim(3)，校验原始评分可重放，再用优化后的训练位姿重新拟合。两组清晰留出评分在 `pose-refit-audit.json` 的 `held_out_sharp.raw` 和 `held_out_sharp.refit`。[训练位姿评测源码](scripts/audit_modp_pose_refit.py)

### EvBlender 本机短运行

用 blurfactory 的曝光元数据和固定 GT 相机检查从原始图像到地图的流程。192 像素宽、每关键帧 5 步的预算用于冒烟测试。

```bash
ev=/media/gao/disk/motion_3dgs_dataset/evdeblurnerf_blender/evdeblurnerf_blender/blurfactory
python -m romo_gs.deblurnerf prepare --scene "$ev" "${prep[@]}" --evblender-metadata \
  --known-cameras --alignment robust_orientation --output "$out/ev-input"
"${map[@]}" --manifest "$out/ev-input/sequence.json" --output "$out/ev-smoke" \
  --fixed-camera --width 192 --evaluation-width 192 --steps 5 --extra-points 160
```

## 目录与历史记录

| 入口 | 用途 |
| --- | --- |
| [romo_gs/](romo_gs) | 数据准备、相机几何、解析渲染、数值核验及 LM 求解 |
| [scripts/run_modp_control.py](scripts/run_modp_control.py) · [scripts/modp/](scripts/modp) | 建图命令、关键帧增点、相机更新、全局优化与诊断 |
| [scripts/orb/](scripts/orb) · [romo_gs/deblurnerf.py](romo_gs/deblurnerf.py) | ORB-SLAM3 桥接、轨迹导出与序列清单 |
| [验证记录](docs/validation) · [早期实验归档](experiments/README.md) | 逐场结果、历史实验的原始脚本与校验值 |

[当前方法流程.md](当前方法流程.md) · [历史实验记录.md](历史实验记录.md)
