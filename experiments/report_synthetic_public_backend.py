"""Publish the verified synthetic scheduling comparison and two held-out examples."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from audit_synthetic_public_backend import load
from run_synthetic_public_backend import ROOT, VARIANTS


TITLE = "## Deblur-NeRF 五场的公开 MODP 启动和关键帧调度"
NAMES = {"blurfactory": "Factory", "blurtanabata": "Tanabata", "blurpool": "Pool", "blurwine": "Wine", "blurcozy2room": "Cozyroom"}
LABELS = dict(zip(VARIANTS, ("MODP 默认调度", "每个合格帧均做关键帧", "原关键帧，仅缩短启动")))
LABELS["independent_archive"] = "本机独立建图档案"


def figure():
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.15), layout="constrained")
    keys = ("default", "short-startup", "every-frame")
    labels = ("Clear reference", "MODP default", "Short startup", "Every eligible frame")
    for line, scene in enumerate(("blurfactory", "blurpool")):
        images = []
        for variant in keys:
            path = ROOT / scene if variant == "default" else ROOT / variant / scene
            manifest = Path(load(path / "control.json")["manifest"])
            rows = load(manifest)["frames"]
            idx = next(i for i, row in enumerate(rows) if row["dataset_index"] == 16 and row["split"] == "test")
            with Image.open(path / f"sharp_{idx:03d}.png") as source:
                width, height = source.size
                if not images:
                    images.append(source.crop((0, 0, width // 2, height)))
                images.append(source.crop((width // 2, 0, width, height)))
        for col, visual in enumerate(images):
            panel = axes[line, col]
            panel.imshow(visual)
            panel.set_xticks([])
            panel.set_yticks([])
            panel.spines[:].set_visible(False)
            if line == 0:
                panel.set_title(labels[col], fontsize=10)
            if col == 0:
                panel.set_ylabel(NAMES[scene], fontsize=10)
    fig.savefig(ROOT / "schedule-held-out.png", dpi=160, facecolor="white")
    plt.close(fig)


def quality(row):
    return f"{row['psnr']:.3f} / {row['ssim']:.3f} / {row['lpips']:.3f}"


def add_report(data):
    scores = data["scene_means"]
    target = data["paper_table_1"]
    before, dense, short = (scores[k] for k in VARIANTS)
    section = f"""{TITLE}

复用原版五场同一份 ORB-SLAM3 输入，共 136 个原始模糊视角，每场最后只按清晰帧 0、8、16、24、32 评分。采用公开 MODP 在线循环、RoMo-GS 位姿公式、相机速度联合更新、解析曝光、LoG 配合 DepthCov、Huber RGB 与 DSSIM 的全量 LM。五场按原图 600 × 400 运行，常规 25 步 Adam，前 8 步更新位姿。使用实验设定的 20 ms 曝光，颜色按 gamma 2.2 合成。Hessian 剪枝与离线后优化均关闭。 [论文 §3、§4.2 与表 1](https://arxiv.org/html/2610.24605v1) · [公开 MODP 调度](https://github.com/facebookresearch/Online-3DGS-Monocular/blob/54395996de215928f6c2d2a907f30988ff14c934/utils_new/scene_mapper.py)

公开 MODP 的启动计数按关键帧更新。默认组一场只选到 5–7 个关键帧，低于启动配置的 8 个，五场的 LoG 候选数均为 0。只把 `--startup-keyframes` 改为 1 时，关键帧选择不变，稠密增点从首个关键帧开始。另一组只把 `--keyframe-interval` 改为 0，仍使用 8 个启动关键帧。五场中所有有记录的训练帧都通过筛选并被选为关键帧。逐次核对候选事件及点云最终数目。

| 场景 | 默认关键帧数 | 默认 PSNR | 缩短启动 PSNR | 每帧关键帧数 | 每帧关键帧 PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for scene, runs in data["scenes"].items():
        base, full, reduced = (runs[k] for k in VARIANTS)
        section += (f"| {NAMES[scene]} | {base['keyframes']} | {base['held_out_sharp']['psnr']:.3f} | "
                    f"{reduced['held_out_sharp']['psnr']:.3f} | {full['keyframes']} | {full['held_out_sharp']['psnr']:.3f} |\n")
    section += """
| 五场等权 | PSNR / SSIM / LPIPS | 平均高斯数 | 平均建图秒数 |
| --- | ---: | ---: | ---: |
"""
    for label in ("default", "short-startup", "every-frame", "independent_archive"):
        v = scores[label]
        section += f"| {LABELS[label]} | {quality(v)} | {v['gaussians']:,.0f} | {v['mapping_seconds']:.2f} |\n"
    relative = dense["gaussians"] / target["gaussians"] - 1
    error = max(run["errors"]["psnr"] for modes in data["scenes"].values() for key, run in modes.items() if key in VARIANTS)
    section += f"""| 论文表 1 | {quality(target)} | {target['gaussians']:,} | {target['mapping_seconds']:.2f} |

每帧组相对默认提高 **{dense['psnr'] - before['psnr']:.3f} dB**。只缩短启动后变化 **{short['psnr'] - before['psnr']:+.3f} dB**。每帧组平均高斯数距论文 **{relative:+.2%}**，PSNR 仍差 **{target['psnr'] - dense['psnr']:.3f} dB**。公开后端计时为本机共享 RTX 4090 D 的在线循环，独立档案的计时按同步的逐关键帧处理累加，原文使用 RTX A6000。15 个新点云各独立重渲染五张留出图，逐图 PSNR 最大差为 `{error:.2e} dB`。逐图数据、配置和点数见 `synthetic-public-paper-backend/matched-backend-audit.json`。图片对照使用 Factory 和 Pool 的留出帧 16。

同轮修正了无显式速度时的位姿差分。清单标为 `test` 的位姿和 `--holdout-every` 动态留出的位姿均排除出训练速度与角速度的估计。独立合成输入和 CPU 正常入口测试确认改变留出位姿不会影响训练差分。这里五场的 136 张训练图均提供显式速度，且使用原始训练轨迹生成初值。

"""
    report = Path("runs/validation/复现核验.md")
    text = report.read_text()
    marker = "## 当前结论\n"
    assert text.count(marker) == 1 and TITLE not in text
    report.write_text(text.replace(marker, section + marker))


if __name__ == "__main__":
    figure()
    add_report(load(ROOT / "matched-backend-audit.json"))
