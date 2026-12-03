# ORB 前端

前端接受 Deblur-NeRF 原始的 34 张连续编号视图（`images_1/000.png`–`033.png`）。依次送入 0–33、32–0，67 个到达时间始终以 30 Hz 递增。原生 ORB 轨迹和两轮 Ceres BA 允许五张清晰视图参与相机跟踪。生成地图的路标、颜色和实测像素只来自其余 29 张模糊训练图，每个训练相机必须有可用的重三角化点。

## 构建与运行

使用已构建的 ORB-SLAM3 与 Pangolin、OpenCV ≥4.4、Eigen 和 Ceres。ORB-SLAM3 checkout 必须带工程桥所用的原生帧快照和地标标记接口。编译产物位于本工程 `build/orb`，现有依赖目录可保持只读。

```bash
vendor=${ROMO_VENDOR_DIR:-"$PWD/third_party"}
cmake -S scripts/orb -B build/orb -DORB_SLAM3="$vendor/ORB_SLAM3" \
  -DPangolin_DIR="$vendor/Pangolin/build/src" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/usr
cmake --build build/orb --parallel 2
python -m romo_gs.orb_frontend run --scene data/deblurnerf/blurwine --output /tmp/orb-wine \
  --tracker build/orb/romo_orb --vocabulary "$vendor/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
  --solver build/orb/romo_orb_ba
```

所有场景使用 4000 特征、FAST 12/5。Factory 和 Tanabata 使用 `--pace-ms 1000`。Pool 和 Wine 用默认 500 ms。Cozy2Room 用 500 ms 和 `--no-calibrated-bootstrap`。送帧节奏只影响等待时间。新录制受 ORB 线程调度影响，复算应使用固定录制。

只录制时用 `capture`，省略 `--solver`。复算时用 `replay --capture PATH`，保留 `--scene`、`--output` 和 `--solver`，省略捕获参数。所有命令都可传 `--calibration PATH` 读取独立 JSON，字段为 `width`、`height` 和 `intrinsics`（`[fx, fy, cx, cy]`）。省略时读取工程的 `configs/deblurnerf-intrinsics.json`。

`run` 将原始录制放在 `capture/`，将两轮输入、解和日志放在 `ba/`，将轨迹和每帧的剔除统计写到 `trajectory.json`。地图入口为 `input/sequence.json`，对应的训练观测为 `input/orb-reprojection-observations.npz`。前端输出使用自身坐标系。

## 新建依赖目录

`scripts/build_dependencies.sh` 将固定版本和所需补丁安装在工程的 `third_party/`。可用 `ROMO_BUILD_VENDOR_DIR` 指向另一个空目录。脚本拒绝接管已有的共享依赖目录。`--sources-only` 只取源并核验补丁和 DepthCov 权重，`--native-only` 继续构建 ORB、桥和 Ceres 求解器。

完整构建在 Linux 上需要 Git、CMake、兼容 CUDA 12.1 的 C++ 编译器、CUDA 12.1 Toolkit、OpenCV C++ 开发文件、Eigen、Ceres、Pangolin 所需的 OpenGL、GLEW 和 X11 开发文件。Ceres 与 glog/gflags 必须来自同一系统工具链。依赖安装在非系统前缀时可设置 `ROMO_CMAKE_PREFIX_PATH`。在专用 Python 3.10 环境预先安装匹配的 CUDA wheel，再构建其余依赖。

```bash
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
CUDA_HOME=/usr/local/cuda-12.1 ROMO_PYTHON="$(command -v python)" scripts/build_dependencies.sh
export ROMO_VENDOR_DIR="$PWD/third_party"
```

编译时如无可见 CUDA 设备，设置 `TORCH_CUDA_ARCH_LIST` 为部署 GPU 的计算能力。运行时使用同一个 Python 环境和 Toolkit。GSplat 与本工程的 CUDA 渲染器首次调用时会编译扩展。LPIPS 首次评分需要 torchvision 的 AlexNet 权重缓存或网络访问。
