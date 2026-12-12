# 基于 Neural ODE 的统一单次光栅化非线性曝光积分方案

> 本文留存初版固定中点方案，可用 `--ode-midpoint` 复现。当前 ODE 渲染器在四个曝光区间内独立计算深度与遮挡，详见[方法图解与实验](docs/ode-depth.zh.md)。

> **适用场景**：连续机器人视频流、高速机动与复杂运动序列的 3D Gaussian Splatting (3DGS) 运动去模糊与在线/高效重建。
>
> **核心目标**：突破 RoMo-GS 的屏幕空间匀速直线假设，支持任意非线性相机运动（加速、减速、急转弯、大 U 型、原位折返、高频抖动），同时保留**单次排序、单次光栅化、单次 Alpha 混合**的高效主干，并在像素级实现**无模式切换的唯一统一计算路径**。

## 1. 核心设计原则

1. **轻量共享位姿查询，兼顾在线速度**：采用锚定在前端位姿先验上的轻量残差 Neural ODE（固定步长显式 RK4，末层零初始化），每帧仅在 PyTorch 端执行 1 次求解并批量吐出共享相机位姿节点，避免昂贵的自适应 `odeint` 调度开销，绝不在高斯或像素循环内调用 ODE。
2. **纯位置插值，去除 Hermite 速度耦合**：不对隐空间或解码器求时间导数，直接在屏幕空间基于查询到的 2D 投影位置构建连续非线性曲线（如三点二次、四点三次或自适应多子段）。
3. **原始椭圆空间度量**：不显式将 2D 椭圆白化为正圆，直接使用原始 2D Conic 矩阵 $\mathbf{A}_j = (\boldsymbol{\Sigma}'_j)^{-1}$ 计算马氏距离与曲线偏差上界。
4. **复杂度前置，像素内核唯一统一**：将所有大曲率、高频抖动与原位折返的曲线拆分全部提前至**每高斯仅跑 1 次的预处理阶段**完成；彻底砍掉像素循环内的 ERF 快捷分支与递归回退路由，确保 GPU 像素线程只执行一条完全展开的统一求积主干，消除 Warp 线程束分化与梯度断层。

## 2. 六阶段全链路执行流程

### 阶段一：轻量残差 Neural ODE 共享位姿查询（每帧 1 次）

在当前帧曝光区间 $[t_s, t_e]$（总时长 $T = t_e - t_s$，归一化时间 $u \in [0, 1]$）内，每帧仅运行一次相机运动模型：

* **基准轨道 + 局部残差 ODE**：以前端跟踪器（如 ORB-SLAM3 / VIO）或帧间差分提供的线性轨道 $\mathbf{T}_i^{\mathrm{base}}(u)$ 打底，用极窄平滑 MLP（如 2 层、宽 32～64、SiLU 激活、末层零初始化）在局部李代数 $\mathfrak{se}(3) \cong \mathbb{R}^6$ 上建模非线性残差 $\Delta\boldsymbol{\xi}_i(u)$：
  $$
  \frac{d\,\Delta\boldsymbol{\xi}_i(u)}{du} = f_\theta\big(\Delta\boldsymbol{\xi}_i(u),\; u,\; \mathbf{c}_i\big), \qquad \mathbf{T}_i(u) = \mathbf{T}_i^{\mathrm{base}}(u)\,\exp\!\big(\Delta\boldsymbol{\xi}_i(u)\big)
  $$
  其中 $\theta$ 在滑动窗口内跨帧共享以学习机器人通用动力学先验，$\mathbf{c}_i \in \mathbb{R}^{16}$ 为逐帧轻量条件码。
* **固定步长 RK4 批量产出共享节点**：采用手写展开的固定步长 RK4（如 4 步，$h = 0.25$）配合算子融合，一次前向直接输出 $u \in \{0, 0.25, 0.5, 0.75, 1.0\}$ 等共享位姿节点，供当前帧所有 3D 高斯复用。

### 阶段二：屏幕空间纯位置轨迹构建与前置细分（每个高斯 1 次）

将共享位姿投影至 2D 屏幕，在预处理阶段完成所有轨迹拟合、偏差评估与复杂段拆分：

1. **纯位置多项式曲线**：对曝光子区间 $[t_a, t_b]$（归一化时间 $u \in [0, 1]$），由投影点 $\mathbf{P}_0, \mathbf{P}_m, \mathbf{P}_1$ 构建基础三点二次曲线（复杂段可扩展为四点三次插值）：
   $$
   \mathbf{H}(u) = \mathbf{P}_0 + u\mathbf{d} + 4u(1-u)\mathbf{r} = \mathbf{P}_0 + \mathbf{h}_1 u + \mathbf{h}_2 u^2
   $$
   其中 $\mathbf{d} = \mathbf{P}_1 - \mathbf{P}_0$，$\mathbf{r} = \mathbf{P}_m - \frac{\mathbf{P}_0 + \mathbf{P}_1}{2}$，$\mathbf{h}_1 = \mathbf{d} + 4\mathbf{r}$，$\mathbf{h}_2 = -4\mathbf{r}$。
2. **原始椭圆空间偏差上界 $B_{j,k}$**：直接用原始 Conic 矩阵 $\mathbf{A}_j$ 计算曲线相对参考直线 $\mathbf{l}(u) = \mathbf{P}_0 + u\mathbf{d}$ 的最大马氏偏差上界（同时包住横向弯曲与沿轨加减速偏差）：
   * **二次曲线（精确值）**：$B_j = \sqrt{\mathbf{r}^\top \mathbf{A}_j \mathbf{r}}$。
   * **三次 Bézier 曲线（保守上界）**：$B_j \le \frac{3}{4} \max\!\left(\Vert\mathbf{B}_1 - \mathbf{Q}_1\Vert_{\mathbf{A}_j},\; \Vert\mathbf{B}_2 - \mathbf{Q}_2\Vert_{\mathbf{A}_j}\right)$。
3. **前置细分（消灭像素级回退）**：
   * 若内部检查点的投影采样误差超标，则增加共享位姿节点拆分子区间（轨迹重建细分）。
   * 若某段曲线过弯或发生原位折返（如 $B_{j,k} > B_{\mathrm{th}}$），在预处理阶段直接用 De Casteljau 算法将其精确一分为二，确保送入后续光栅化器的每一段都是**温和、单峰、小偏差**的普通子段。

### 阶段三：紧致 Tile 分配与 Segment Mask（空间粗筛 + 单次排序）

* **凸包 + AccuTile 逐行扫描**：利用每段 Bézier 控制点凸包向外扩张 $R_{\mathrm{cut}}$ 倍椭圆半径，结合 Blur-Aware AccuTile 的逐行扫描思想收紧范围，剔除无关空白 Tile。
* **单条目登记 + Segment Mask**：同一个 `(Tile, Gaussian)` 仅生成 **1 条** 记录，通过按位 OR 合并 **Segment Mask** 标记真正碰到该 $16 \times 16$ 图块的子段索引（大 U 型轨迹中间的镂空图块直接不分配）。全局依然仅执行 **1 次** 参考深度排序。

### 阶段四：逐像素统一解析锁窗（空间 + 时间双重剪枝）

像素线程仅遍历当前图块 `mask` 中亮起的活跃子段，对所有运动状态执行同一套剪枝与锁窗逻辑：

* 令 $\boldsymbol{\delta} = \mathbf{P}_0 - \mathbf{x}$，计算马氏二次型系数 $a = \mathbf{d}^\top \mathbf{A}_j \mathbf{d}$、$b = \mathbf{d}^\top \mathbf{A}_j \boldsymbol{\delta}$、$c = \boldsymbol{\delta}^\top \mathbf{A}_j \boldsymbol{\delta}$，以及安全包络半径平方 $R_{\mathrm{eff}}^2 = (R_{\mathrm{cut}} + B_{j,k})^2$。
* **运动状态（$a > \epsilon_a$）**：计算垂直距离平方 $c_\perp = \max(0,\, c - b^2/a)$。若 $c_\perp \ge R_{\mathrm{eff}}^2$ 则直接跳过；否则闭式截断出保守有效时间窗 $[u_L, u_R] \subseteq [0, 1]$：
  $$
  u_L = \max\!\left(0,\; -\frac{b}{a} - \sqrt{\frac{R_{\mathrm{eff}}^2 - c_\perp}{a}}\right), \qquad u_R = \min\!\left(1,\; -\frac{b}{a} + \sqrt{\frac{R_{\mathrm{eff}}^2 - c_\perp}{a}}\right)
  $$
  若 $u_L \ge u_R$ 则跳过，砍掉贡献趋近于 0 的无效曝光时间。
* **静止或极慢状态（$a \le \epsilon_a$）**：不做除法；若 $c \ge R_{\mathrm{eff}}^2$ 直接跳过，否则自动保留完整区间 $[u_L, u_R] = [0, 1]$，天然避开除零奇点，无需切回静态公式分支。

### 阶段五：窗内统一 $M$ 点局域求积与段汇总

拿到有效时间窗 $[u_L, u_R]$ 后，无论当前段是静止、匀速直线还是加速弯道，全部进入同一个固定 $M$ 点（如 $M = 5$ 或 $7$）的完全展开求积循环：

1. **映射节点并沿真实曲线求积**：令 $u_c = \frac{u_L + u_R}{2}$，$\ell = \frac{u_R - u_L}{2}$，$u_m = u_c + \ell \xi_m$，代入真实非线性曲线 $\mathbf{H}_{j,k}(u_m)$ 加权求和：
   $$
   I_{j,k}(\mathbf{x}) \approx \ell \sum_{m=1}^{M} w_m \exp\!\left(-\frac{1}{2}\big\Vert\mathbf{H}_{j,k}(u_m) - \mathbf{x}\big\Vert_{\mathbf{A}_j}^2\right)
   $$
2. **按时长占比汇总**：将同一高斯所有活跃子段的积分加权累加，乘以固有不透明度 $o_j$ 得到曝光平均 Alpha：
   $$
   \bar{\alpha}_j(\mathbf{x}) \approx o_j \sum_{k \in \mathrm{mask}} \frac{\Delta t_k}{T}\, I_{j,k}(\mathbf{x})
   $$

### 阶段六：单次 Alpha 混合与端到端反传训练

* **单次颜色合成**：拿到 $\bar{\alpha}_j(\mathbf{x})$ 后，按标准 3DGS 执行 **1 遍**前向到后向 Alpha 混合输出模糊图像 $\hat{I}_{\mathrm{blur}}$：
  $$
  \hat{C}(\mathbf{x}) = \sum_j \mathbf{c}_j \bar{\alpha}_j(\mathbf{x}) \prod_{l < j}\big(1 - \bar{\alpha}_l(\mathbf{x})\big)
  $$
* **平滑一致的端到端反传**：使用光度损失（如 $\mathcal{L}_{\mathrm{blur}} = (1-\lambda)\mathcal{L}_1 + \lambda(1 - \mathrm{SSIM})$）配合轻量轨迹曲率正则，梯度沿以下路径直接回传，同时更新 3D 高斯地图与残差 ODE：
  $$
  \mathcal{L}_{\mathrm{blur}} \longrightarrow \bar{\alpha}_j(\mathbf{x}) \longrightarrow \mathbf{H}_{j,k}(u_m) \longrightarrow \text{投影点 } (\mathbf{P}_0, \mathbf{P}_m, \mathbf{P}_1) \longrightarrow \mathbf{T}_i(u) \longrightarrow (\mathbf{c}_i, \theta)
  $$
  由于去除了 ERF 分支，所有运动从初始化起都能向非线性弯曲残差传回平滑梯度；锁窗端点 $[u_L, u_R]$ 在第一版采用 stop-gradient 近似，并通过全区间高精度自动微分/有限差分校验梯度偏差。

## 3. 统一像素核心伪代码（CUDA 风格）

```cpp
// 像素线程内：对单个高斯 j，全场景唯一统一路径
float integrated = 0.0f;

for (Segment seg : active_segments(j, tile)) {
    float2 delta = seg.P0 - pixel;
    float b = bilinear_form(j.A, seg.d, delta);
    float c = quad_form(j.A, delta);
    float R_eff2 = (R_cut + seg.B) * (R_cut + seg.B);

    // 1. 统一解析锁窗（静止/移动无缝衔接，无除零）
    float uL = 0.0f, uR = 1.0f;
    if (seg.a > 1e-6f) {
        float c_perp = fmaxf(0.0f, c - (b * b) / seg.a);
        if (c_perp >= R_eff2) continue;            // 空间剪枝
        float u_star = -b / seg.a;
        float du = sqrtf((R_eff2 - c_perp) / seg.a);
        uL = fmaxf(0.0f, u_star - du);
        uR = fminf(1.0f, u_star + du);
        if (uL >= uR) continue;                    // 时间剪枝
    } else if (c >= R_eff2) {
        continue;                                  // 静止且离太远
    }

    // 2. 唯一统一的 M 点局域求积（直线、弯道、加速、静止全走这里）
    float mid  = 0.5f * (uL + uR);
    float half = 0.5f * (uR - uL);
    float sum  = 0.0f;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float u = mid + half * GL_nodes[m];
        float2 diff = (seg.P0 + u * (seg.h1 + u * seg.h2)) - pixel;
        sum += GL_weights[m] * expf(-0.5f * quad_form(j.A, diff));
    }
    integrated += seg.weight * (half * sum);
}

// 3. 单次 Alpha 混合
float alpha = fminf(0.99f, j.opacity * integrated);
color += transmittance * alpha * j.color;
transmittance *= (1.0f - alpha);
```

## 4. 方案优势与分阶段验证计划

### 核心优势总结

| 维度 | 设计亮点 |
| :--- | :--- |
| **硬件友好** | 像素核无 ERF/GL/递归回退多路分支，显著降低 GPU Warp 分化，代码极简 |
| **梯度稳定** | 全场景统一求积路径，避免线性/非线性分支切换断层与弯曲残差梯度丢失 |
| **速度可控** | 前端先验 + 固定步长残差 ODE 压低收敛迭代数，单次排序与单次混合逼近在线帧率 |
| **运动完备** | 静止、匀速、加减速、急转弯、U 型与原位折返均由同一套公式无缝覆盖 |

*(注：若后续需要进一步突破 RoMo-GS“先平均再混合”导致的遮挡边缘平滑上限，可在同一架构下将单标量 `transmittance` 扩展为与 RK4 子段对齐的 $N_{\mathrm{bin}}$ 时间槽透射率数组作为进阶消融项。)*

### 推荐分阶段落地顺序

1. **Phase A（单 Gaussian 数学验证）**：在静止、匀速、加减速、弯道、折返、高频抖动等可控轨迹上，对比高精度数值积分真值与统一锁窗 GL 的 Alpha 误差和梯度误差。
2. **Phase B（PyTorch 可微原型）**：实现轻量残差 RK4 ODE、纯位置插值、前置细分、解析锁窗与 GL 求积，验证端到端梯度与 stop-gradient 稳定性。
3. **Phase C（CUDA Rasterizer 集成）**：落地上述统一像素核、保守 Tile 分配与 Segment Mask，分模块计时剖析各阶段耗时。
4. **Phase D（完整机器人序列对比与消融）**：在相同初始化与算力预算下对比 RoMo-GS 与多帧渲染（如 CoMoGaussian / BAD-Gaussians），验证画质、轨迹精度与在线速度。