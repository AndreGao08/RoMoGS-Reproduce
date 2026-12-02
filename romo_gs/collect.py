"""Collect the completed local EvBlender experiments and draw comparison panels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SCENES = ("blurtanabata", "blurfactory", "bluroutdoorpool", "blurwine")
ABLATIONS = (
    ("无去模糊", "tanabata-static"),
    ("5 次采样", "tanabata-sampled5"),
    ("10 次采样", "tanabata-sampled10"),
    ("解析曝光", "blurtanabata-analytic"),
    ("解析曝光 + 5% 剪枝", "tanabata-prune05"),
    ("解析曝光 + 10% 剪枝", "tanabata-prune10"),
    ("解析曝光，关闭 LM", "tanabata-no-lm"),
    ("解析曝光，固定相机", "tanabata-fixed-camera"),
)


def get(run, label):
    with (run / label / "summary.json").open() as file:
        return json.load(file)


def table(run, labels, title):
    result = [
        f"### {title}", "",
        "| 配置 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 保留高斯 | 剪除数 | 建图关键帧每秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, folder in labels:
        row = get(run, folder)
        values = row["held_out_sharp"]
        result.append(f"| {label} | {values['psnr']:.2f} | {values['ssim']:.3f} | {values['lpips']:.3f} | "
                      f"{row['gaussians']:,} | {row['total_pruned']:,} | {row['mapping_keyframes_per_second']:.2f} |")
    return result + [""]


def sharp_images(run, label, index):
    with Image.open(run / label / f"sharp_{index:03d}.png") as img:
        data = np.array(img)
    return np.split(data, 2, axis=1)


def panels(run, output):
    keys = ("blurtanabata-analytic", "tanabata-static", "tanabata-sampled5", "tanabata-sampled10")
    headers = ("Sharp reference", "No blur model", "5 samples", "10 samples", "Analytic exposure")
    fig, axes = plt.subplots(2, 5, figsize=(12.4, 3.7), layout="constrained")
    for col, header in enumerate(headers):
        axes[0, col].set_title(header, fontsize=12)
    for row, index in enumerate((16, 24)):
        ref, pred = sharp_images(run, keys[0], index)
        alt = [sharp_images(run, key, index)[1] for key in keys[1:]]
        for ax, image in zip(axes[row], [ref, *alt, pred]):
            ax.imshow(image)
            ax.axis("off")
    fig.savefig(output / "EvBlender-Tanabata.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(8, 3.0), layout="constrained")
    for ax, scene in zip(axes, SCENES):
        ref, reconstruction = sharp_images(run, scene + "-analytic", 24)
        ax.imshow(np.concatenate([ref, np.full((4, ref.shape[1], 3), 255, dtype=ref.dtype), reconstruction]))
        ax.set_title(scene.removeprefix("blur"), fontsize=11)
        ax.axis("off")
    fig.savefig(output / "EvBlender-scenes.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    for label, legend in zip(("blurtanabata-analytic", "tanabata-prune05", "tanabata-prune10"),
                             ("0%", "5%", "10%")):
        rows = [json.loads(line) for line in (run / label / "history.jsonl").read_text().splitlines()]
        ax.plot([r["step"] for r in rows], [r["count"] for r in rows], label=legend, linewidth=2)
    ax.set(xlabel="Training keyframe", ylabel="Number of Gaussians", title="Tanabata")
    ax.legend(title="Hessian pruning ratio")
    ax.grid(alpha=0.24, linewidth=0.7)
    fig.savefig(output / "EvBlender-pruning.png", dpi=170)
    plt.close(fig)


def collect(experiment, output):
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RoMo-GS 本地 EvBlender 实验", "",
        "工程目录为 `/home/gao/Documents/RoMo-GS`。运行命令和完整实现说明见该目录下的 `README.md`。"
        "原始逐视角结果、每帧日志、轨迹和高斯地图位于 `runs/evblender`。", "",
        "使用 RTX 4090 D，分辨率为 240 × 160。每场 29 张模糊图用于在线建图，"
        "5 张清晰图用于最终冻结地图的新视角评估。全部消融共享输入序列和 Adam 迭代预算。"
        "表中的速度只计建图循环，排除了深度与稀疏点的准备以及测试渲染。", "",
    ]
    lines += table(experiment, [(s, s + "-analytic") for s in SCENES], "四场景解析曝光")
    means = {key: np.mean([get(experiment, s + "-analytic")["held_out_sharp"][key] for s in SCENES])
             for key in ("psnr", "ssim", "lpips")}
    lines += [f"四场景等权平均为 {means['psnr']:.2f} dB PSNR、{means['ssim']:.3f} SSIM、"
              f"{means['lpips']:.3f} LPIPS。", ""]
    lines += table(experiment, ABLATIONS, "Tanabata 消融")
    baseline = get(experiment, "tanabata-static")["held_out_sharp"]
    analytic = get(experiment, "blurtanabata-analytic")
    prune05 = get(experiment, "tanabata-prune05")
    prune10 = get(experiment, "tanabata-prune10")
    lines += [
        f"解析曝光相对无去模糊基线将 LPIPS 从 {baseline['lpips']:.3f} 降至 "
        f"{analytic['held_out_sharp']['lpips']:.3f}。"
        f"5% 和 10% 指每次剪枝的比例，最终高斯数分别减少 "
        f"{(1-prune05['gaussians']/analytic['gaussians']):.1%} 和 "
        f"{(1-prune10['gaussians']/analytic['gaussians']):.1%}。",
        "",
    ]
    bench_file = experiment / "renderer_benchmark.json"
    if bench_file.is_file():
        values = json.loads(bench_file.read_text())
        times = values["median_forward_backward_ms"]
        lines += [
            "### 同地图、同视角的光栅器计时", "",
            f"固定 Tanabata 的 {values['gaussians']:,} 个高斯，每个模式测 {values['repeats']} 次，"
            "统计前向渲染加一次 L1 反向的中位数。", "",
            "| 静止（ms） | 解析曝光（ms） | 5 次采样（ms） | 10 次采样（ms） |",
            "| ---: | ---: | ---: | ---: |",
            f"| {times['static']:.2f} | {times['analytic']:.2f} | {times['samples_5']:.2f} | {times['samples_10']:.2f} |",
            "",
        ]
    lines += [
        "### 核对与实验差异", "",
        "- 单高斯解析积分在双精度下与 128 点 Gauss–Legendre 积分的最大绝对误差低于 `4e-15`。"
        "检查同时覆盖静止极限、投影速度、梯度、tile 覆盖、透明度敏感度和 PCG。",
        "- 使用 Ev-DeblurNeRF-Blender 自带的相机和曝光轨迹，"
        "稀疏点及深度由模糊图、SIFT 和 Depth Anything V2 预计算。"
        "EvBlender 由 Deblur-NeRF 的场景沿新轨迹重渲染。"
        "后端用 PyTorch 光栅器和局部 LM，测得的质量和速度对应这一数据与实现配置。"
        "论文代码栏显示「TBD」，原始表格使用其他配置与数据。",
        "- `EvBlender-Tanabata.png` 比较两张测试视角。"
        " `EvBlender-scenes.png` 中上排为参考、下排为解析曝光结果。"
        " `EvBlender-pruning.png` 展示剪枝下的地图规模变化。",
        "",
        "[RoMo-GS 论文](https://arxiv.org/abs/2610.24605) · [作者项目页](https://romo-gs.github.io/) · "
        "[Ev-DeblurNeRF-Blender](https://arxiv.org/html/2403.19780#S4.SS1)",
        "",
    ]
    (output / "RoMo-GS-实验结果.md").write_text("\n".join(lines))
    panels(experiment, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.experiment, args.output)


if __name__ == "__main__":
    main()
