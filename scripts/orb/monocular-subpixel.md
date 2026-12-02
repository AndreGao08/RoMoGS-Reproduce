# 可选单目 ORB 亚像素几何诊断

在 RoMo-GS 根目录执行以下命令，把依赖构建到独立目录。构建开关只有显式设为 `1` 才会在新源码中应用 [monocular-subpixel.patch](monocular-subpixel.patch)。

```bash
export ROMO_VENDOR_DIR="$PWD/third_party/orb-subpixel-diagnostic"
export ROMO_PYTHON=/home/gao/anaconda3/envs/exploration/bin/python
ROMO_ORB_BUILD_MONO_SUBPIXEL=1 bash scripts/build_paper_dependencies.sh
export ISOLATED_ORB_BRIDGE="$ROMO_VENDOR_DIR/orb-bridge/romo_orb"
export VOCAB="$ROMO_VENDOR_DIR/ORB_SLAM3/Vocabulary/ORBvoc.txt"
```

已有独立 ORB 源码和构建目录时，可只应用补丁并增量构建，将 `$ISOLATED_ORB_SOURCE` 指向这份源码。重编译只涉及本补丁修改的 `src/Frame.cc`，保持其他依赖设置。

```bash
ROMO_ORB_BUILD_MONO_SUBPIXEL=1 bash scripts/build_paper_dependencies.sh \
  --orb-patches-only "$ISOLATED_ORB_SOURCE"
cmake --build "$ISOLATED_ORB_SOURCE/build" --target ORB_SLAM3 -j 2
```

重复启用是幂等的。同一独立源码树可通过 `ROMO_ORB_BUILD_MONO_SUBPIXEL=0` 显式撤回其可选补丁。未设置构建开关会保留已有源码选择，共享旧二进制无需更新。

补丁调用点为单目 Frame 的 `ExtractORB` 完成后、`UndistortKeyPoints` 和特征网格建立前。特征按原索引顺序保留，描述子、尺度、方向、响应和金字塔层不变。开启后在全分辨率模糊灰度图用半窗 3 的 `cornerSubPix`，迭代不超过 20 次，收敛阈值 0.01 像素。只保留不超过 1.5 像素的有限位移。靠近边界、局部梯度结构张量最小特征值低于 25 灰度单位平方或越界的更新保留原检测坐标。未设环境变量时关闭。

运行同一隔离入口的两组对照时，以原归档 `camera.yaml` 和 `frames.tsv` 保留原始模糊图和传感器时间戳。以下示例使用地图代诊断桥接程序，`$MODE` 取 `0` 或 `1`，两组写各自的新目录。

```bash
ROMO_ORB_CALIBRATED_BOOTSTRAP=1 \
ROMO_ORB_MONO_SUBPIXEL="$MODE" \
ROMO_ORB_SUBPIXEL_AUDIT="$OUT/subpixel.tsv" \
"$ISOLATED_ORB_BRIDGE" "$VOCAB" "$CAMERA_YAML" "$FRAME_TSV" \
  "$OUT/orb_poses.tsv" "$OUT/orb_landmarks.tsv" \
  --realtime --min-wall-interval-ms 1 --diagnostics "$OUT/orb_final"
```

`subpixel.tsv` 逐帧记录候选、实际移动、拒绝原因、位移分布以及坐标和不可变特征字段摘要。原生追踪 TSV 保存首见位姿、地标和地图代。该入口用于诊断，常规管线默认维持原始单目定位。
