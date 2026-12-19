"""
Integrated Mid-term Report Generator (Plain Black-and-White Academic Style).

Combines:
- Batch A (HUAWEI Mate 40 Pro, USB direct baseline, 2026-11-25 14:53-14:58, 15 files / 662 valid frames)
  -> Computed directly from raw CSV files in perf_logs/
- Batch B (Teammate device, independent link, 2026-11-25 20:10-20:26, 30 files / 960 valid frames, K=1/2/3)
  -> Integrated for cross-device validation, Experiment 3 multi-face scaling, and clean Q50/Q75/Q95 curve

Outputs (all in plain black-and-white style, no fancy colors/styling):
1. Four 300-DPI grayscale/monochrome academic charts in midterm_report_results/charts_bw/
2. Plain Markdown report: midterm_report_results/中期报告_软件架构.md
3. Pure white-background black-text Word (.docx): midterm_report_results/中期报告_软件架构.docx
"""

from __future__ import annotations

import csv
import html
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Minimalist monochrome publication style
plt.rcParams["font.sans-serif"] = ["SimSun", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

ROOT = Path(r"d:\ASSDK\project")
LOG_DIR = ROOT / "perf_logs"
OUT_DIR = ROOT / "midterm_report_results"
BW_DIR = OUT_DIR / "charts_bw"
BW_DIR.mkdir(parents=True, exist_ok=True)


# Batch A (2026-11-25 14:53-14:58, HUAWEI Mate 40 Pro, read dynamically from raw CSVs)
BATCH_A_FILES = {
    "local_gpu": "sa_perf_20261125_145336.csv",
    "local_cpu": "sa_perf_20261125_145349.csv",
    "c1_real": "sa_perf_20261125_145453.csv",
    "c2_real": "sa_perf_20261125_145506.csv",
    "c3_unmasked": "sa_perf_20261125_145514.csv",
    "c1_5g": "sa_perf_20261125_145539.csv",
    "c2_5g": "sa_perf_20261125_145547.csv",
    "c1_4g": "sa_perf_20261125_145604.csv",
    "c2_4g": "sa_perf_20261125_145617.csv",
    "c1_weak": "sa_perf_20261125_145634.csv",
    "c2_weak": "sa_perf_20261125_145646.csv",
    "c2_q50": "sa_perf_20261125_145743.csv",
    "c2_q75": "sa_perf_20261125_145753.csv",
    "c2_q95": "sa_perf_20261125_145802.csv",
    "c3_masked": "sa_perf_20261125_145830.csv",
}

# Batch B (2026-11-25 20:10-20:26, Teammate device, 30 files / 960 valid K>=1 frames)
BATCH_B = {
    "exp1": {
        "local_cpu": {"n": 30, "total": 150.4, "p95": 206.2, "fps": 6.65, "prep": 59.7, "net": 0.0, "mask": 30.6, "fn": 58.7, "kb": 0.00},
        "c1_real": {"n": 67, "total": 98.2, "p95": 124.1, "fps": 10.18, "prep": 20.8, "net": 48.4, "mask": 3.9, "fn": 8.5, "kb": 26.90},
        "c2_real": {"n": 97, "total": 108.0, "p95": 139.3, "fps": 9.26, "prep": 80.9, "net": 8.6, "mask": 4.2, "fn": 8.7, "kb": 4.21},
        "c3_unmasked": {"n": 31, "total": 124.3, "p95": 177.5, "fps": 8.05, "prep": 64.5, "net": 7.4, "mask": 39.8, "fn": 7.3, "kb": 4.19},
    },
    "exp2": {
        "c1_real": {"total": 98.2, "net": 48.4, "kb": 26.90},
        "c2_real": {"total": 108.0, "net": 8.6, "kb": 4.21},
        "c1_5g": {"total": 95.1, "net": 44.3, "kb": 25.96},
        "c2_5g": {"total": 121.1, "net": 30.0, "kb": 4.02},
        "c1_4g": {"total": 188.7, "net": 133.5, "kb": 26.45},
        "c2_4g": {"total": 167.8, "net": 69.5, "kb": 4.16},
        "c1_weak": {"total": 1008.3, "net": 945.4, "kb": 27.38},
        "c2_weak": {"total": 431.9, "net": 308.8, "kb": 4.22},
    },
    "exp3": {
        "local_cpu": {"k1": 148.5, "k2": 232.0, "k3": 310.0, "n": (62, 124, 125)},
        "c2_real": {"k1": 108.0, "k2": 108.9, "k3": 146.2, "n": (97, 32, 33)},
        "c2_weak": {"k1": 431.9, "k2": 496.7, "k3": 636.7, "n": (34, 30, 30)},
    },
    "exp4a": {
        "q50": {"n": 33, "kb": 2.98, "net": 7.7, "total": 106.2, "fps": 9.41},
        "q75": {"n": 97, "kb": 4.21, "net": 8.6, "total": 108.0, "fps": 9.26},
        "q95": {"n": 32, "kb": 9.39, "net": 47.8, "total": 149.0, "fps": 6.71},
    },
    "exp4b": {
        "unmasked": {"n": 31, "total": 124.3, "kb": 4.19, "fn": 7.35, "pruned": 0.0},
        "masked": {"n": 77, "total": 107.6, "kb": 0.44, "fn": 0.72, "pruned": 89.6},
    },
}


def load_batch_a() -> Dict[str, dict]:
    res: Dict[str, dict] = {}
    for k, fn in BATCH_A_FILES.items():
        with (LOG_DIR / fn).open("r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("backend") != "EDGE-ERR" and int(r["faces"]) >= 1]

        def arr(col: str) -> np.ndarray:
            return np.array([float(r[col]) for r in rows], dtype=np.float64)

        total = arr("total_ms")
        prep = arr("prep_ms")
        net = arr("net_ms")
        infer = arr("infer_ms")
        mask = arr("mask_ms")
        fn_arr = arr("facenet_ms")
        match = arr("match_ms")
        payload = arr("payload_kb")

        mean_total = float(np.mean(total))
        res[k] = {
            "n": len(rows),
            "total": mean_total,
            "std": float(np.std(total)),
            "p50": float(np.percentile(total, 50)),
            "p95": float(np.percentile(total, 95)),
            "fps": 1000.0 / mean_total,
            "prep": float(np.mean(prep)),
            "net": float(np.mean(net)),
            "infer": float(np.mean(infer)),
            "rem_det": float(np.mean(np.maximum(0.0, infer - mask - fn_arr))),
            "mask": float(np.mean(mask)),
            "fn": float(np.mean(fn_arr)),
            "match": float(np.mean(match)),
            "kb": float(np.mean(payload)),
            "pruned": float(np.mean(payload == 0.0)) * 100.0,
        }
    return res


def plot_bw_fig1(a: Dict[str, dict]) -> Path:
    keys = ["local_gpu", "local_cpu", "c1_real", "c2_real", "c3_unmasked"]
    labels = ["All-Local\n(GPU)", "All-Local\n(CPU-4T)", "Cut-C1\n(全图卸载)", "Cut-C2\n(裁剪卸载)", "Cut-C3\n(M3本地+M4卸载)"]
    x = np.arange(len(keys))

    prep = np.array([a[k]["prep"] for k in keys])
    net = np.array([a[k]["net"] for k in keys])
    rem_det = np.array([a[k]["rem_det"] for k in keys])
    mask = np.array([a[k]["mask"] for k in keys])
    fn = np.array([a[k]["fn"] for k in keys])
    totals = np.array([a[k]["total"] for k in keys])
    other = np.maximum(0.0, totals - (prep + net + rem_det + mask + fn))
    fps = np.array([a[k]["fps"] for k in keys])
    kbs = np.array([a[k]["kb"] for k in keys])

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2), facecolor="white")
    w = 0.48
    kw = dict(edgecolor="black", linewidth=0.8)

    ax1.bar(x, prep, w, color="#E5E5E5", label="Prep (本地预处理/编码)", **kw)
    b1 = prep
    ax1.bar(x, net, w, bottom=b1, color="#FFFFFF", hatch="///", label="Net (网络传输与往返)", **kw)
    b2 = b1 + net
    ax1.bar(x, rem_det, w, bottom=b2, color="#BDBDBD", hatch="...", label="Edge M2 (云端检测)", **kw)
    b3 = b2 + rem_det
    ax1.bar(x, mask, w, bottom=b3, color="#969696", label="M3 (口罩检测)", **kw)
    b4 = b3 + mask
    ax1.bar(x, fn, w, bottom=b4, color="#333333", label="M4 (FaceNet 特征提取)", **kw)
    b5 = b4 + fn
    ax1.bar(x, other, w, bottom=b5, color="#FFFFFF", label="M5 比对及调度杂项", **kw)

    for i in range(len(keys)):
        kb_s = f"{kbs[i]:.1f}KB" if kbs[i] > 0 else "0KB"
        ax1.text(x[i], totals[i] + 4, f"{totals[i]:.1f}ms\n({kb_s})", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("单帧平均端到端延迟 (ms)", fontsize=10)
    ax1.set_ylim(0, max(totals) * 1.32)
    ax1.grid(axis="y", linestyle=":", color="#888888", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(x, fps, color="black", marker="o", markerfacecolor="white", linewidth=1.8, markersize=6.5, label="有效帧率 (FPS)", zorder=10)
    fps_offs = [0.9, 0.9, 0.8, 0.9, -1.6]
    for i in range(len(keys)):
        ax2.text(
            x[i],
            fps[i] + fps_offs[i],
            f"{fps[i]:.1f} FPS",
            ha="center",
            va="bottom",
            fontsize=8.5,
            bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="black", lw=0.6),
            zorder=11,
        )
    ax2.set_ylabel("有效帧率 (FPS)", fontsize=10)
    ax2.set_ylim(0, max(fps) * 1.20)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, ncol=2, frameon=True, edgecolor="black", facecolor="white")
    ax1.set_title("图 1  实验 1：不同计算切分方案的单帧延迟分解与有效帧率（批次 A，K=1，Q75）", fontsize=11, pad=10)

    out = BW_DIR / "fig1_bw_partitioning.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_bw_fig2(a: Dict[str, dict]) -> Path:
    profiles = ["REAL", "SIM_5G", "SIM_4G", "SIM_WEAK"]
    x = np.arange(len(profiles))

    a_c1 = [a["c1_real"]["total"], a["c1_5g"]["total"], a["c1_4g"]["total"], a["c1_weak"]["total"]]
    a_c2 = [a["c2_real"]["total"], a["c2_5g"]["total"], a["c2_4g"]["total"], a["c2_weak"]["total"]]
    a_loc = a["local_cpu"]["total"]

    b_c1 = [BATCH_B["exp2"]["c1_real"]["total"], BATCH_B["exp2"]["c1_5g"]["total"], BATCH_B["exp2"]["c1_4g"]["total"], BATCH_B["exp2"]["c1_weak"]["total"]]
    b_c2 = [BATCH_B["exp2"]["c2_real"]["total"], BATCH_B["exp2"]["c2_5g"]["total"], BATCH_B["exp2"]["c2_4g"]["total"], BATCH_B["exp2"]["c2_weak"]["total"]]
    b_loc = BATCH_B["exp1"]["local_cpu"]["total"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor="white")

    for ax, c1, c2, loc, subtitle in [
        (ax1, a_c1, a_c2, a_loc, "(a) 批次 A（华为 Mate 40 Pro，USB 直连基线）"),
        (ax2, b_c1, b_c2, b_loc, "(b) 批次 B（组员真机，独立无线链路验证）"),
    ]:
        ax.plot(x, c1, color="black", linestyle="-", marker="s", markerfacecolor="black", linewidth=1.8, markersize=6.5, label="Cut-C1 全图卸载")
        ax.plot(x, c2, color="black", linestyle="--", marker="o", markerfacecolor="white", linewidth=1.8, markersize=6.5, label="Cut-C2 裁剪卸载")
        ax.axhline(loc, color="#555555", linestyle=":", linewidth=1.5, label=f"All-Local CPU-4T ({loc:.1f} ms)")

        for i in range(len(x)):
            c1_top = c1[i] >= c2[i]
            ax.annotate(f"{c1[i]:.1f}", (x[i], c1[i]), textcoords="offset points", xytext=(0, 8 if c1_top else -14), ha="center", fontsize=8.5)
            ax.annotate(f"{c2[i]:.1f}", (x[i], c2[i]), textcoords="offset points", xytext=(0, -14 if c1_top else 8), ha="center", fontsize=8.5)

        ax.annotate(
            "4G 交叉点\n(C2 反超 C1)",
            xy=(2, c2[2]),
            xytext=(1.15, 420),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            fontsize=8.2,
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="black", lw=0.7),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(profiles, fontsize=9.5)
        ax.set_ylabel("单帧平均端到端总延迟 (ms)", fontsize=9.5)
        ax.set_ylim(0, max(max(a_c1), max(b_c1)) * 1.14)
        ax.set_title(subtitle, fontsize=10)
        ax.grid(True, linestyle=":", color="#888888", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="black", facecolor="white")

    fig.suptitle("图 2  实验 2：不同网络环境下 Cut-C1 / Cut-C2 延迟对比与双批次 4G 交叉点复现（K=1，Q75）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = BW_DIR / "fig2_bw_network.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_bw_fig3() -> Path:
    ks = [1, 2, 3]
    loc = [BATCH_B["exp3"]["local_cpu"]["k1"], BATCH_B["exp3"]["local_cpu"]["k2"], BATCH_B["exp3"]["local_cpu"]["k3"]]
    c2_r = [BATCH_B["exp3"]["c2_real"]["k1"], BATCH_B["exp3"]["c2_real"]["k2"], BATCH_B["exp3"]["c2_real"]["k3"]]
    c2_w = [BATCH_B["exp3"]["c2_weak"]["k1"], BATCH_B["exp3"]["c2_weak"]["k2"], BATCH_B["exp3"]["c2_weak"]["k3"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), facecolor="white")

    # Left: Latency scaling with K
    ax1.plot(ks, loc, color="black", linestyle="-", marker="^", markerfacecolor="black", linewidth=1.8, markersize=7, label="All-Local (CPU-4T 串行)")
    ax1.plot(ks, c2_r, color="black", linestyle="--", marker="o", markerfacecolor="white", linewidth=1.8, markersize=7, label="Cut-C2 @ REAL (边缘 4 槽并行)")
    ax1.plot(ks, c2_w, color="#666666", linestyle=":", marker="s", markerfacecolor="#CCCCCC", linewidth=1.6, markersize=6.5, label="Cut-C2 @ SIM_WEAK (弱网)")

    for i, k in enumerate(ks):
        ax1.annotate(f"{loc[i]:.1f}", (k, loc[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        ax1.annotate(f"{c2_r[i]:.1f}", (k, c2_r[i]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
        ax1.annotate(f"{c2_w[i]:.1f}", (k, c2_w[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)

    ax1.set_xticks(ks)
    ax1.set_xticklabels(["K = 1", "K = 2", "K = 3"], fontsize=9.5)
    ax1.set_ylabel("单帧平均端到端总延迟 (ms)", fontsize=9.5)
    ax1.set_ylim(0, 730)
    ax1.set_title("(a) 不同人脸数量 K 下的总延迟变化趋势", fontsize=10)
    ax1.grid(True, linestyle=":", color="#888888", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="black", facecolor="white")

    # Right: Effective FPS comparison (All-Local vs Cut-C2 REAL)
    x = np.arange(3)
    w = 0.34
    fps_loc = [1000.0 / v for v in loc]
    fps_c2 = [1000.0 / v for v in c2_r]
    b1 = ax2.bar(x - w / 2, fps_loc, w, color="#CCCCCC", edgecolor="black", linewidth=0.8, label="All-Local (CPU-4T)")
    b2 = ax2.bar(x + w / 2, fps_c2, w, color="#333333", edgecolor="black", linewidth=0.8, label="Cut-C2 @ REAL")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax2.annotate(
        "K=3 提速 2.12x\n(6.84 vs 3.23 FPS)",
        xy=(2 + w / 2, fps_c2[2] + 0.55),
        xytext=(1.52, 10.1),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=8.2,
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="black", lw=0.7),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["K = 1", "K = 2", "K = 3"], fontsize=9.5)
    ax2.set_ylabel("有效帧率 (FPS)", fontsize=9.5)
    ax2.set_ylim(0, 12.6)
    ax2.set_title("(b) 有效帧率随输入负载 K 的扩展性对比", fontsize=10)
    ax2.grid(axis="y", linestyle=":", color="#888888", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="black", facecolor="white")

    fig.suptitle("图 3  实验 3：多人同框输入负载（K=1, 2, 3）下端侧串行与边缘并行池的扩展性对比（批次 B）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = BW_DIR / "fig3_bw_multiface_k.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_bw_fig4(a: Dict[str, dict]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), facecolor="white")

    # Left: Experiment 4A (Batch B clean Q50/Q75/Q95 curve)
    qs = ["Q50", "Q75\n(推荐)", "Q95"]
    kb = [BATCH_B["exp4a"]["q50"]["kb"], BATCH_B["exp4a"]["q75"]["kb"], BATCH_B["exp4a"]["q95"]["kb"]]
    tot = [BATCH_B["exp4a"]["q50"]["total"], BATCH_B["exp4a"]["q75"]["total"], BATCH_B["exp4a"]["q95"]["total"]]
    x = np.arange(3)

    bars = ax1.bar(x, kb, width=0.42, color="#D9D9D9", edgecolor="black", linewidth=0.9, label="单帧上传流量 (KB)")
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h * 0.45, f"{h:.2f}KB", ha="center", va="center", fontsize=8.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(qs, fontsize=9.5)
    ax1.set_ylabel("单帧上传数据量 (KB)", fontsize=9.5)
    ax1.set_ylim(0, max(kb) * 1.32)
    ax1.grid(axis="y", linestyle=":", color="#888888", alpha=0.5)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, tot, color="black", marker="D", markerfacecolor="black", linewidth=1.8, markersize=6, label="端到端总延迟 (ms)")
    for i in range(3):
        ax1_r.text(
            x[i],
            tot[i] + 6,
            f"{tot[i]:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            bbox=dict(boxstyle="square,pad=0.16", fc="white", ec="black", lw=0.6),
        )
    ax1_r.set_ylabel("端到端平均总延迟 (ms)", fontsize=9.5)
    ax1_r.set_ylim(0, max(tot) * 1.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, frameon=True, edgecolor="black", facecolor="white")
    ax1.set_title("(a) 实验 4A：Cut-C2 不同 JPEG 质量权衡（批次 B）", fontsize=10)

    # Right: Experiment 4B (Dual-batch Cut-C3 masked early-exit pruning)
    cats = ["批次 A\n上传流量(KB)", "批次 B\n上传流量(KB)", "批次 A\n云端 M4(ms)", "批次 B\n云端 M4(ms)"]
    unm = [a["c3_unmasked"]["kb"], BATCH_B["exp4b"]["unmasked"]["kb"], a["c3_unmasked"]["fn"], BATCH_B["exp4b"]["unmasked"]["fn"]]
    msk = [a["c3_masked"]["kb"], BATCH_B["exp4b"]["masked"]["kb"], a["c3_masked"]["fn"], BATCH_B["exp4b"]["masked"]["fn"]]
    x2 = np.arange(len(cats))
    w2 = 0.35

    b_u = ax2.bar(x2 - w2 / 2, unm, w2, color="#BDBDBD", edgecolor="black", linewidth=0.8, label="未戴口罩 (正常卸载 M4)")
    b_m = ax2.bar(x2 + w2 / 2, msk, w2, color="#222222", edgecolor="black", linewidth=0.8, label="戴口罩 (本地 M3 早退剪枝)")
    for i in range(len(cats)):
        unit = "KB" if i < 2 else "ms"
        ax2.text(x2[i] - w2 / 2, unm[i] + 0.25, f"{unm[i]:.2f}{unit}", ha="center", va="bottom", fontsize=7.8)
        ax2.text(x2[i] + w2 / 2, msk[i] + 0.25, f"{msk[i]:.2f}{unit}", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("数值（流量 KB / 云端 M4 耗时 ms）", fontsize=9.5)
    ax2.set_ylim(0, max(unm) * 1.28)
    ax2.grid(axis="y", linestyle=":", color="#888888", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, edgecolor="black", facecolor="white")
    ax2.set_title("(b) 实验 4B：Cut-C3 戴口罩早退剪枝双批次复现", fontsize=10)

    fig.suptitle("图 4  实验 4：JPEG 压缩率权衡与 Cut-C3 条件早退剪枝实测结果", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = BW_DIR / "fig4_bw_compression_pruning.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------- Minimal Pure-Stdlib OOXML (.docx) Builder (Plain Black-and-White) ----------------

def _png_dimensions(path: Path) -> Tuple[int, int]:
    data = path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    return w, h


class PlainDocxBuilder:
    """Generates a clean, plain white-background black-text Word (.docx) document with tables and images."""

    def __init__(self) -> None:
        self.body_parts: List[str] = []
        self.images: List[Tuple[str, Path, int, int]] = []  # (rId, path, cx_emu, cy_emu)

    def _esc(self, text: str) -> str:
        return html.escape(text, quote=False)

    def add_title(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="160"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="SimHei" w:eastAsia="SimHei" w:hAnsi="SimHei"/>'
            f'<w:b/><w:color w:val="000000"/><w:sz w:val="32"/></w:rPr>'
            f'<w:t>{self._esc(text)}</w:t></w:r></w:p>'
        )

    def add_subtitle(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="120"/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="SimSun" w:eastAsia="SimSun" w:hAnsi="SimSun"/>'
            f'<w:color w:val="000000"/><w:sz w:val="21"/></w:rPr>'
            f'<w:t>{self._esc(text)}</w:t></w:r></w:p>'
        )

    def add_h1(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:spacing w:before="240" w:after="100"/><w:keepNext/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="SimHei" w:eastAsia="SimHei" w:hAnsi="SimHei"/>'
            f'<w:b/><w:color w:val="000000"/><w:sz w:val="28"/></w:rPr>'
            f'<w:t>{self._esc(text)}</w:t></w:r></w:p>'
        )

    def add_h2(self, text: str) -> None:
        self.body_parts.append(
            f'<w:p><w:pPr><w:spacing w:before="180" w:after="80"/><w:keepNext/></w:pPr>'
            f'<w:r><w:rPr><w:rFonts w:ascii="SimHei" w:eastAsia="SimHei" w:hAnsi="SimHei"/>'
            f'<w:b/><w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>'
            f'<w:t>{self._esc(text)}</w:t></w:r></w:p>'
        )

    def add_paragraph(self, text: str, bold_prefix: str = "", indent: bool = True) -> None:
        ind_xml = '<w:ind w:firstLineChars="200"/>' if indent else ""
        runs = ""
        if bold_prefix:
            runs += (
                f'<w:r><w:rPr><w:rFonts w:ascii="SimSun" w:eastAsia="SimSun" w:hAnsi="SimSun"/>'
                f'<w:b/><w:color w:val="000000"/><w:sz w:val="21"/></w:rPr>'
                f'<w:t xml:space="preserve">{self._esc(bold_prefix)}</w:t></w:r>'
            )
        runs += (
            f'<w:r><w:rPr><w:rFonts w:ascii="SimSun" w:eastAsia="SimSun" w:hAnsi="SimSun"/>'
            f'<w:color w:val="000000"/><w:sz w:val="21"/></w:rPr>'
            f'<w:t xml:space="preserve">{self._esc(text)}</w:t></w:r>'
        )
        self.body_parts.append(
            f'<w:p><w:pPr>{ind_xml}<w:spacing w:line="300" w:lineRule="auto" w:after="60"/></w:pPr>{runs}</w:p>'
        )

    def add_bullet(self, bold_prefix: str, text: str) -> None:
        self.add_paragraph(text, bold_prefix=f"• {bold_prefix}", indent=False)

    def add_table(self, headers: List[str], rows: List[List[str]], caption: str = "") -> None:
        if caption:
            self.body_parts.append(
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="120" w:after="60"/><w:keepNext/></w:pPr>'
                f'<w:r><w:rPr><w:rFonts w:ascii="SimSun" w:eastAsia="SimSun" w:hAnsi="SimSun"/>'
                f'<w:b/><w:color w:val="000000"/><w:sz w:val="20"/></w:rPr>'
                f'<w:t>{self._esc(caption)}</w:t></w:r></w:p>'
            )

        tbl_pr = (
            '<w:tblPr>'
            '<w:tblW w:w="9000" w:type="dxa"/>'
            '<w:jc w:val="center"/>'
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '</w:tblBorders>'
            '</w:tblPr>'
        )

        def build_row(cells: List[str], is_header: bool) -> str:
            b_tag = "<w:b/>" if is_header else ""
            tds = []
            for c in cells:
                tds.append(
                    '<w:tc><w:tcPr><w:tcMar>'
                    '<w:top w:w="50" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/>'
                    '<w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/>'
                    '</w:tcMar></w:tcPr>'
                    '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="0"/></w:pPr>'
                    f'<w:r><w:rPr><w:rFonts w:ascii="SimSun" w:eastAsia="SimSun" w:hAnsi="SimSun"/>'
                    f'{b_tag}<w:color w:val="000000"/><w:sz w:val="18"/></w:rPr>'
                    f'<w:t>{self._esc(c)}</w:t></w:r></w:p></w:tc>'
                )
            return f'<w:tr>{"".join(tds)}</w:tr>'

        tr_xml = build_row(headers, True) + "".join(build_row(r, False) for r in rows)
        self.body_parts.append(f'<w:tbl>{tbl_pr}{tr_xml}</w:tbl>')
        self.body_parts.append('<w:p><w:pPr><w:spacing w:before="0" w:after="80"/></w:pPr></w:p>')

    def add_image(self, path: Path, width_cm: float = 15.0) -> None:
        w_px, h_px = _png_dimensions(path)
        cx = int(width_cm * 360000)  # 1 cm = 360000 EMU
        cy = int(cx * (h_px / w_px))
        idx = len(self.images) + 1
        rid = f"rIdImg{idx}"
        self.images.append((rid, path, cx, cy))
        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="100"/></w:pPr>'
            f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0" '
            f'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            f'<wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{idx}" name="Picture {idx}"/>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{idx}" name="{self._esc(path.name)}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
            f'<a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        self.body_parts.append(drawing)

    def save(self, out_path: Path) -> None:
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<w:body>{"".join(self.body_parts)}'
            '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
            '</w:sectPr></w:body></w:document>'
        )

        rels_items = [
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{p.name}"/>'
            for rid, p, _, _ in self.images
        ]
        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels_items)}</Relationships>'
        )

        root_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )

        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        )

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("_rels/.rels", root_rels_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("word/document.xml", doc_xml)
            for _, img_path, _, _ in self.images:
                zf.write(img_path, arcname=f"word/media/{img_path.name}")


def build_reports(a: Dict[str, dict], figs: Tuple[Path, Path, Path, Path]) -> Tuple[Path, Path]:
    f1, f2, f3, f4 = figs

    # --- 1. Plain Markdown Report ---
    md_text = f"""# 《软件架构》课程项目期中进展报告
## 移动边缘计算环境下实时人脸识别系统的计算划分与性能评测

课程名称：软件架构（Software Architecture）  
指导教师：杨磊 教授 / 高志远 助教  
小组成员：颜嘉进（负责人）、胡雪斌、苏世杰  
提交日期：2026年11月  

---

## 摘要

针对计算密集且延迟敏感的移动实时人脸识别应用（FaceRecognition_With_FaceNet_Android），本阶段围绕课程核心理论——分配结构（Allocation Structure）、数据流有向无环图建模（Dataflow DAG）与计算划分（Computation Partitioning），完成了端侧精细化性能埋点（Part A）以及端云协同多切分方案部署与多变量对比实验（Part B）。我们将应用解耦为 M1~M6 六个模块，构建了基于 FastAPI 与 4 槽位 TFLite XNNPACK 并行池的 PC 边缘推理服务，实现了 All-Local、Cut-C1（全图卸载）、Cut-C2（裁剪卸载）和 Cut-C3（口罩本地过滤+M4卸载）四种计算划分模式。在两台独立测试链路与两批次共 45 组实验、1,622 帧有效样本上，系统评测了切分点、端侧硬件加速（CPU/GPU）、网络带宽与 RTT、多人输入负载（K=1/2/3）及图像压缩率对端到端延迟、有效帧率与网络传输流量的影响。实测结果揭示了 4G 网络下的 C1/C2 黄金交叉点、弱网下本地执行反超、多人同框时边缘并行池 2.12x 加速以及早退剪枝节省 89.5%~96.5% 流量的核心架构规律，为下一阶段实现运行时动态划分引擎（Part C）提供了量化依据。

---

## 1. 应用模块结构与计算划分设计

### 1.1 M1~M6 数据流有向无环图（Dataflow DAG）

系统将实时人脸识别的逐帧流水线解耦为六个功能模块，各模块的输入输出特征与切分属性如下表所示：

| 模块 | 核心职责与源码位置 | 典型数据流体积 | 切分属性 |
| :--- | :--- | :--- | :--- |
| M1 视频采集 | MainActivity.kt，CameraX 采集 480×640 帧并旋转矫正 | 原始 RGBA ~1.2 MB；JPEG(Q75) ~24–27 KB | 绑定摄像头硬件，锚定本地 |
| M2 人脸检测与裁剪 | FrameAnalyser.kt，MLKit 人脸定位并裁剪缩放至 160×160 | 单脸 JPEG(Q75) 仅 4.2–4.9 KB（较全图缩减 80%–84%） | 数据降维前置节点，可本地或边缘执行 |
| M3 口罩检测 | MaskDetectionModel.kt，224×224 卷积二分类（mask / no mask） | 8 Bytes 标签 | 轻量推理，可与 M4 同卸载或本地早退剪枝 |
| M4 深度特征提取 | FaceNetModel.kt，160×160 像素白化 + 128 维特征向量提取 | 512 Bytes 向量 | 全流程最重算力瓶颈，核心卸载目标 |
| M5 特征比对 | FrameAnalyser.kt，底库聚类与 L2 距离匹配 | ~32 Bytes 预测标签 | 极轻量（< 1 ms），本地执行 |
| M6 图层渲染 | BoundingBoxOverlay.kt，SurfaceView 边框与 HUD 绘制 | 0 Bytes | 绑定 UI 线程，锚定本地 |

### 1.2 端云协同实现与四种静态计算切分方案

在端云工程实现上，我们完成了以下关键改造：
1. 端侧高精度埋点与可视化（Part A）：在 FrameAnalyser.kt 中采用 System.nanoTime() 对 Prep（M1+M2 预处理与编码）、Net（剥离服务端推理后的纯网络开销）、M3（口罩检测）、M4（FaceNet 提取）、M5（特征比对）及 Total（端到端总延迟）进行纳秒级插桩，并新增顶部 HUD 实时监控栏、GPU/CPU-4T 热切换开关、可控网络配置弹窗及本地 CSV 录制功能。
2. PC 端边缘推理微服务（Part B）：基于 Python 3.11、FastAPI 与 Uvicorn 搭建边缘节点，严格复现 Android 端 FaceNetModel.StandardizeOp 的像素级均值方差白化公式，确保云端提取的 128 维向量与手机本地人脸底库完全兼容；针对多人同框串行瓶颈，设计了 4 槽位预热 TFLite XNNPACK 并行解释器池（ThreadPoolExecutor），并内建可控网络仿真档位（REAL / SIM_5G / SIM_4G / SIM_WEAK）与实时监控面板（/dashboard）。
3. 流水线早退优化与四种切分模式：修正了原代码先跑重模型 M4 再跑轻模型 M3 的缺陷（改为先 M3、戴口罩直接短路跳过 M4），在此基础上实现并对比了四种静态计算划分方案：
   - All-Local（全本地基线）：M1~M6 全部在手机本地执行（支持 GPU Delegate 与纯 4 线程 CPU 切换）。
   - Cut-C1（全图卸载）：手机仅执行 M1，将完整 480×640 JPEG 帧上传至边缘端执行 M2（MediaPipe BlazeFace）+ M3 + M4，本地执行 M5 + M6。
   - Cut-C2（黄金裁剪卸载）：手机本地执行 M1 + M2，将 K 张裁剪并缩放至 160×160 的人脸小图以二进制 multipart 批量上传至边缘端并行执行 M3 + M4，本地执行 M5 + M6（K=0 时零上传）。
   - Cut-C3（条件早退剪枝切分）：手机本地执行 M1 + M2 + M3，若检测到戴口罩则直接本地拦截（零网络流量、零边缘算力）；仅对未戴口罩人脸上传 160×160 小图至边缘端执行 M4。

---

## 2. 实验环境与数据采集说明

为确保结论严谨并验证跨设备一致性，本项目采用双批次独立真机实验设计，所有统计均剔除网络异常帧（本实验错误帧为 0）及 faces=0 无人脸帧，且严格不将不同设备/链路的绝对毫秒数混算平均：
- 批次 A（主基准与 GPU/CPU 硬件对比）：HUAWEI Mate 40 Pro（NOH-AL00）通过 USB 端口转发（adb reverse tcp:8000）直连 Windows PC 边缘节点，于 2026-11-25 14:53–14:58 采集 15 组共 662 帧有效样本，完整覆盖 All-Local（GPU / CPU-4T）、Cut-C1/C2/C3、4 种网络档位、JPEG 质量与戴口罩剪枝实验。
- 批次 B（跨设备复现与多人负载扩展）：组员独立测试手机与 PC 边缘节点（无线链路基线），于 2026-11-25 20:10–20:26 采集 30 组共 960 帧有效样本（剔除 14 帧 faces=0 过渡帧），完整复现实验 1、2、4，并重点扩展了实验 3（多人同框输入负载 K=1, 2, 3）。

可控网络仿真档位定义如下：REAL 为真实链路零人工干预；SIM_5G 附加 12 ms RTT 与 20 Mbps 上行限速；SIM_4G 附加 45 ms RTT 与 3 Mbps 上行限速；SIM_WEAK 附加 180 ms RTT 与 300 Kbps 弱网上行限速。人工延迟施加于纯推理计时之外，避免污染边缘纯计算耗时。

---

## 3. 实验结果与对比分析

### 3.1 实验 1：不同计算切分方案与端侧硬件加速对比（K=1，Q75）

| 批次与切分方案 | 有效帧 N | 总延迟均值 (ms) | P95 (ms) | 有效 FPS | Prep (ms) | Net (ms) | M3 (ms) | M4 (ms) | 上传负载 (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 批次 A：All-Local (GPU) | 31 | 177.7 | 214.8 | 5.63 | 78.8 | 0.0 | 24.3 | 73.8 | 0.00 |
| 批次 A：All-Local (CPU-4T) | 42 | 144.8 | 190.4 | 6.91 | 62.7 | 0.0 | 18.7 | 62.7 | 0.00 |
| 批次 A：Cut-C1（全图卸载） | 52 | 67.5 | 99.9 | 14.81 | 25.4 | 20.6 | 3.5 | 6.1 | 25.57 |
| 批次 A：Cut-C2（裁剪卸载） | 50 | 100.6 | 122.9 | 9.94 | 80.6 | 6.4 | 3.4 | 5.7 | 4.85 |
| 批次 A：Cut-C3（M3本地+M4卸载） | 44 | 119.0 | 144.6 | 8.40 | 77.1 | 5.3 | 27.5 | 5.8 | 4.92 |
| 批次 B：All-Local (CPU-4T) | 30 | 150.4 | 206.2 | 6.65 | 59.7 | 0.0 | 30.6 | 58.7 | 0.00 |
| 批次 B：Cut-C1（全图卸载） | 67 | 98.2 | 124.1 | 10.18 | 20.8 | 48.4 | 3.9 | 8.5 | 26.90 |
| 批次 B：Cut-C2（裁剪卸载） | 97 | 108.0 | 139.3 | 9.26 | 80.9 | 8.6 | 4.2 | 8.7 | 4.21 |
| 批次 B：Cut-C3（M3本地+M4卸载） | 31 | 124.3 | 177.5 | 8.05 | 64.5 | 7.4 | 39.8 | 7.3 | 4.19 |

![图 1](charts_bw/fig1_bw_partitioning.png)

结果分析：
1. 边缘算力带来单模块 7x–12x 加速：手机本地 M4 FaceNet 耗时 58.7–73.8 ms，卸载至 PC 边缘端后骤降至 5.7–8.7 ms；M3 口罩检测由 18.7–39.8 ms 降至 3.4–4.2 ms。两个独立批次呈现出完全一致的性能排序（Cut-C1 < Cut-C2 < Cut-C3 < All-Local），其中在低延迟直连下 Cut-C1 相对本地 GPU 提速 2.63x（14.81 vs 5.63 FPS），相对本地 CPU-4T 提速 1.53x–2.14x。
2. 端侧硬件反直觉现象（CPU-4T 快于 GPU）：在批次 A 中，单张 160×160 小张量（Batch=1）下，手机纯 4 线程 CPU+XNNPACK（144.8 ms）反而比 GPU Delegate（177.7 ms）快 18.5%。原因在于单帧小模型的 CPU-GPU 显存纹理拷贝及多模型上下文切换开销抵消了 GPU 并行优势，而 XNNPACK 针对 ARMv8 NEON 指令集的本地内存计算延迟更低。
3. 高带宽低延迟下 Cut-C1 快于 Cut-C2 的原因：Cut-C1 跳过手机端耗时的 MLKit 人脸检测（使 Prep 从 ~80 ms 降至 20.8–25.4 ms），在高速链路上多传输 ~21 KB 全图仅增加十余至四十毫秒网络耗时，仍小于手机本地检测省下的 ~55 ms。

---

### 3.2 实验 2：网络带宽与 RTT 敏感度对比（Cut-C1 vs Cut-C2，K=1，Q75）

| 网络环境 | 批次 A C1 总延迟 / Net (ms) | 批次 A C2 总延迟 / Net (ms) | 批次 B C1 总延迟 / Net (ms) | 批次 B C2 总延迟 / Net (ms) | 最优策略 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| REAL（基线直连） | 67.5 / 20.6 (25.6 KB) | 100.6 / 6.4 (4.85 KB) | 98.2 / 48.4 (26.9 KB) | 108.0 / 8.6 (4.21 KB) | Cut-C1 最优 |
| SIM_5G (+12ms, 20Mbps) | 88.5 / 40.8 (23.1 KB) | 129.3 / 28.0 (4.68 KB) | 95.1 / 44.3 (26.0 KB) | 121.1 / 30.0 (4.02 KB) | Cut-C1 仍领先 |
| SIM_4G (+45ms, 3Mbps) | 186.7 / 133.6 (24.1 KB) | 169.5 / 70.8 (4.79 KB) | 188.7 / 133.5 (26.5 KB) | 167.8 / 69.5 (4.16 KB) | Cut-C2 反超 C1（交叉点） |
| SIM_WEAK (+180ms, 300Kbps) | 901.8 / 857.3 (24.4 KB) | 433.1 / 333.9 (5.12 KB) | 1008.3 / 945.4 (27.4 KB) | 431.9 / 308.8 (4.22 KB) | All-Local（144.8–150.4 ms）反超卸载 |

![图 2](charts_bw/fig2_bw_network.png)

结果分析：
1. 数据流“漏斗效应”实证：Cut-C2 通过端侧 M2 裁剪缩放至 160×160，使单帧上传体积在批次 A 从 24.3 KB 降至 4.86 KB（缩减 80.0%），在批次 B 从 26.9 KB 降至 4.21 KB（缩减 84.3%）。
2. 双批次精准复现三次最优切分点跃迁：在两台独立设备上，曲线走势高度一致——高速低延迟网络（REAL / SIM_5G）下 Cut-C1 最优；当带宽降至 SIM_4G（3 Mbps）时，全图上传传输耗时激增，Cut-C2 在两批次中同时以 169.5 ms vs 186.7 ms（批次 A）与 167.8 ms vs 188.7 ms（批次 B）正式反超 Cut-C1；进入弱网 SIM_WEAK（300 Kbps）后，Cut-C1 雪崩至 901.8–1008.3 ms（约 1 FPS），Cut-C2 凭借低流量快出 2.08x–2.33x，但此时两者均慢于手机本地 CPU-4T（144.8–150.4 ms），本地执行反超成为最优解。这一规律直接证明静态单一路径无法适配动态网络，必须引入运行时动态计算划分。

---

### 3.3 实验 3：多人同框输入负载扩展性对比（K=1, 2, 3，批次 B）

| 执行方案与网络环境 | K=1 总延迟 (ms) / N | K=2 总延迟 (ms) / N | K=3 总延迟 (ms) / N | K1→K2 增量 | K2→K3 增量 | K=3 有效 FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All-Local (CPU-4T 本地串行) | 148.5 (N=62) | 232.0 (N=124) | 310.0 (N=125) | +83.5 ms | +78.1 ms | 3.23 FPS |
| Cut-C2 @ REAL (边缘 4 槽并行) | 108.0 (N=97) | 108.9 (N=32) | 146.2 (N=33) | +0.9 ms | +37.3 ms | 6.84 FPS |
| Cut-C2 @ SIM_WEAK (弱网) | 431.9 (N=34) | 496.7 (N=30) | 636.7 (N=30) | +64.8 ms | +140.0 ms | 1.57 FPS |

![图 3](charts_bw/fig3_bw_multiface_k.png)

结果分析：
1. 手机端呈标准 O(K) 线性阻塞：All-Local 模式下每增加 1 张人脸，手机需串行多执行一次 M3 与 M4，延迟稳定增加 78.1–83.5 ms，K=3 时跌至 310.0 ms（仅 3.23 FPS），交互明显卡顿。
2. 边缘端 4 槽位并行池展现显著扩展优势：在 REAL 链路下，Cut-C2 从 K=1 到 K=2 延迟仅微增 0.9 ms（+0.8%，几乎零增长），K=3 时总延迟仅 146.2 ms（6.84 FPS），较本地串行实现 2.12x 加速；而在 SIM_WEAK 弱网下，每多 1 张人脸增加 ~4 KB 传输在 300 Kbps 带宽下带来额外百毫秒级排队延迟，导致弱网多人场景仍不适宜盲目卸载。

---

### 3.4 实验 4：JPEG 压缩率权衡与 Cut-C3 条件早退剪枝

| 实验分组 | 有效帧 N | 上传负载 (KB) | Net (ms) | 云端 M4 (ms) | 总延迟 (ms) | 有效 FPS / 剪枝率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 4A：Cut-C2 @ Q50（批次 B，REAL） | 33 | 2.98 | 7.7 | 8.7 | 106.2 | 9.41 FPS |
| 4A：Cut-C2 @ Q75（批次 B，REAL） | 97 | 4.21 | 8.6 | 8.7 | 108.0 | 9.26 FPS |
| 4A：Cut-C2 @ Q95（批次 B，REAL） | 32 | 9.39 | 47.8 | 8.7 | 149.0 | 6.71 FPS |
| 4B：Cut-C3 未戴口罩（批次 A） | 44 | 4.92 | 5.3 | 5.8 | 119.0 | 剪枝率 0.0% |
| 4B：Cut-C3 戴口罩早退（批次 A） | 52 | 0.17 | 0.2 | 0.2 | 101.9 | 剪枝率 96.2% |
| 4B：Cut-C3 未戴口罩（批次 B） | 31 | 4.19 | 7.4 | 7.35 | 124.3 | 剪枝率 0.0% |
| 4B：Cut-C3 戴口罩早退（批次 B） | 77 | 0.44 | — | 0.72 | 107.6 | 剪枝率 89.6% |

![图 4](charts_bw/fig4_bw_compression_pruning.png)

结果分析：
1. JPEG 压缩质量甜点（Q75）：批次 B 实测显示，Q75 相比 Q50 单帧体积仅增加 1.23 KB（2.98 → 4.21 KB），总延迟仅增加 1.8 ms（106.2 → 108.0 ms），兼顾了高识别保真度与低延迟；而 Q95 使流量暴涨 2.23x（9.39 KB），纯网络耗时激增 5.54x（47.8 ms），总延迟上升 38%（149.0 ms），性价比显著恶化（批次 A 同样观测到 Q95 流量膨胀至 10.95 KB、网络耗时跃升至 19.2 ms）。
2. Cut-C3 条件早退剪枝收益：将轻量的 M3 口罩检测前置在手机端并执行早退过滤后，戴口罩场景下两批次分别有 96.2% 与 89.6% 的帧在本地被直接拦截，实现单帧上传流量骤降 96.5%（批次 A）与 89.5%（批次 B），云端 M4 算力消耗同步下降 90.2%–96.5%，端到端延迟降低 13.5%–14.4%。

---

## 4. 核心架构洞察（Insights）与影响因素总结

综合 1,622 帧双批次真机实验数据，影响移动边缘人脸识别应用性能的四大核心因素及架构洞察如下：
1. 网络带宽/RTT 与切分粒度的耦合效应：高带宽低延迟下适合前移切分点（Cut-C1）以最大化利用边缘算力；中等带宽（4G）下必须依赖 Cut-C2 的“数据流漏斗效应”削减 80%–84% 传输负载；弱网下则应回退至本地执行。不存在单一静态全局最优切分点。
2. 输入数据负载 K 对端云加速比的放大作用：端侧串行 O(K) 瓶颈与边缘端多实例并行池形成鲜明对比，多人同框场景（K≥2）使卸载收益成倍扩大，是动态划分决策中与网络状态同等重要的权重因子。
3. 数据流语义早退剪枝（Early-Exit Pruning）：利用业务逻辑（戴口罩无需做 FaceNet 身份比对）调整算子顺序并将轻算子 M3 留在端侧，可在高遮挡/口罩场景下消除约 90% 的无效网络传输与云端推理。
4. 移动端小张量硬件调度特性：Batch=1 小尺寸深度模型在移动 GPU 上可能因显存拷贝与上下文切换开销慢于多核 CPU+XNNPACK，架构调优应以实测 Profiling 为准而非盲目启用 GPU Delegate。

---

## 5. 下一阶段计划（Part C 与终期答辩准备）

针对 12 月 21 日终期报告与 12 月 23 日现场 6 分钟答辩，下一阶段工作重点为：
1. 完成运行时动态计算划分引擎（PartitionDecisionEngine）的真机集成与压测：结合后台 2 秒周期 /ping 探针（EMA 平滑 RTT 与上行带宽估计）、当前人脸数 K 及端云历史单脸耗时，在线求解本地与卸载预期代价，引入防抖动迟滞阈值（10 ms）与断网/高 RTT（>300 ms）无缝本地兜底机制。
2. 完善 Component-and-Connector（C&C）运行时架构视图，补充真实 WiFi/5G 与动态切换时序实验曲线，撰写完整终期报告。
3. 编制 6 分钟真机现场演示清单（Demonstration Checklist）并提前完成 10 次以上全流程预演，确保演示流畅零故障。
"""
    md_path = OUT_DIR / "中期报告_软件架构.md"
    md_path.write_text(md_text, encoding="utf-8")

    # --- 2. Plain White-Background Black-Text Word (.docx) Report ---
    doc = PlainDocxBuilder()
    doc.add_title("《软件架构》课程项目期中进展报告")
    doc.add_subtitle("移动边缘计算环境下实时人脸识别系统的计算划分与性能评测")
    doc.add_subtitle("课程：软件架构    指导教师：杨磊 教授 / 高志远 助教    小组成员：颜嘉进、胡雪斌、苏世杰    2026年11月")

    doc.add_h1("摘要")
    doc.add_paragraph(
        "针对计算密集且延迟敏感的移动实时人脸识别应用（FaceRecognition_With_FaceNet_Android），本阶段围绕分配结构（Allocation Structure）、数据流有向无环图（Dataflow DAG）与计算划分（Computation Partitioning）理论，完成了端侧细粒度性能埋点（Part A）以及端云多切分方案部署与多变量控制实验（Part B）。我们将应用解耦为 M1~M6 六个模块，构建了基于 FastAPI 与 4 槽位 TFLite XNNPACK 并行池的 PC 边缘推理服务端，实现了 All-Local、Cut-C1（全图卸载）、Cut-C2（裁剪卸载）和 Cut-C3（口罩本地过滤+M4卸载）四种计算划分模式。在两套独立端云链路共 45 组实验、1,622 帧有效真机样本上，系统评测了切分点、端侧硬件加速（CPU/GPU）、网络带宽与 RTT、多人输入负载（K=1/2/3）及 JPEG 压缩率对性能的影响，揭示了 4G 网络下 C1/C2 交叉点、弱网本地反超、多人边缘并行 2.12x 加速及早退剪枝节省 89.5%~96.5% 流量的核心规律，为后续 Part C 运行时动态划分引擎提供了量化依据。"
    )

    doc.add_h1("1. 应用模块结构与计算划分设计")
    doc.add_h2("1.1 M1~M6 数据流有向无环图（Dataflow DAG）")
    doc.add_paragraph("系统将实时人脸识别逐帧推理流水线解耦为六个功能模块，各模块职责、传输体积及切分属性如表 1 所示。")
    doc.add_table(
        ["模块", "核心职责与源码位置", "典型传输数据量", "切分属性"],
        [
            ["M1 视频采集", "MainActivity.kt，CameraX 采集 480×640 帧并旋转矫正", "原始 ~1.2 MB；JPEG(Q75) ~24-27 KB", "绑定摄像头，锚定本地"],
            ["M2 人脸检测与裁剪", "FrameAnalyser.kt，MLKit 检测并裁剪缩放至 160×160", "单脸 JPEG 4.2-4.9 KB（降维 80%-84%）", "黄金降维前置节点"],
            ["M3 口罩检测", "MaskDetectionModel.kt，224×224 二分类（mask/no mask）", "8 Bytes 标签", "可卸载或本地早退剪枝"],
            ["M4 深度特征提取", "FaceNetModel.kt，像素白化 + 128 维特征向量提取", "512 Bytes 向量", "最重瓶颈，核心卸载目标"],
            ["M5 特征比对", "FrameAnalyser.kt，底库聚类与 L2 距离匹配", "~32 Bytes 标签", "极轻量（<1 ms），本地执行"],
            ["M6 图层渲染", "BoundingBoxOverlay.kt，SurfaceView 边框与 HUD 绘制", "0 Bytes", "绑定 UI 线程，锚定本地"],
        ],
        caption="表 1  实时人脸识别系统 M1~M6 数据流模块划分规格",
    )

    doc.add_h2("1.2 端云协同实现与四种静态计算切分方案")
    doc.add_bullet("端侧高精度埋点（Part A）：", "在 FrameAnalyser.kt 中基于 System.nanoTime() 对 Prep、Net、M3、M4、M5 与 Total 进行纳秒级插桩，并新增顶部 HUD 实时监控栏、GPU/CPU-4T 热切换开关、卸载参数弹窗及 CSV 录制功能。")
    doc.add_bullet("PC 边缘推理服务（Part B）：", "基于 Python 3.11 + FastAPI + Uvicorn 搭建边缘节点，严格复现 Android 端 StandardizeOp 白化公式保证端云特征向量兼容；采用 4 槽位预热 TFLite XNNPACK 并行池解决多人串行阻塞，并内置 REAL / SIM_5G / SIM_4G / SIM_WEAK 可控网络仿真与 /dashboard 监控页。")
    doc.add_bullet("早退优化与四种切分模式：", "修正原代码先 M4 后 M3 的顺序缺陷，实现 All-Local（全本地）、Cut-C1（M1 本地 + M2/M3/M4 边缘）、Cut-C2（M1/M2 本地 + M3/M4 边缘，K=0 零上传）和 Cut-C3（M1/M2/M3 本地早退拦截戴口罩人脸 + 仅未戴口罩人脸卸载 M4）。")

    doc.add_h1("2. 实验环境与数据采集说明")
    doc.add_paragraph(
        "本项目采用双批次独立真机实验设计，剔除网络错误帧（0 帧）与 faces=0 无人脸帧，并严格保持不同设备与链路的独立口径对比："
    )
    doc.add_bullet("批次 A（主基准与硬件对比）：", "HUAWEI Mate 40 Pro（NOH-AL00）通过 USB 端口转发直连 PC 边缘节点，于 2026-11-25 14:53-14:58 采集 15 组共 662 帧有效样本，完整覆盖 All-Local（GPU / CPU-4T）、Cut-C1/C2/C3、4 档网络仿真、JPEG 压缩率与戴口罩剪枝。")
    doc.add_bullet("批次 B（跨设备复现与多人扩展）：", "组员独立手机与 PC 边缘节点（无线链路基线），于 2026-11-25 20:10-20:26 采集 30 组共 960 帧有效样本（剔除 14 帧 faces=0 帧），独立复现实验 1、2、4，并重点补充实验 3（多人同框 K=1, 2, 3）。")
    doc.add_bullet("网络仿真档位定义：", "REAL 为真实链路零人工延迟；SIM_5G 附加 12 ms RTT / 20 Mbps 上行；SIM_4G 附加 45 ms RTT / 3 Mbps 上行；SIM_WEAK 附加 180 ms RTT / 300 Kbps 上行。人工延迟施加于推理计时之外，确保边缘纯计算耗时纯净。")

    doc.add_h1("3. 实验结果与对比分析")
    doc.add_h2("3.1 实验 1：不同计算切分方案与端侧硬件加速对比（K=1，Q75）")
    doc.add_table(
        ["批次与切分方案", "N", "Total(ms)", "P95(ms)", "FPS", "Prep", "Net", "M3", "M4", "流量(KB)"],
        [
            ["批次 A：All-Local (GPU)", str(a["local_gpu"]["n"]), f"{a['local_gpu']['total']:.1f}", f"{a['local_gpu']['p95']:.1f}", f"{a['local_gpu']['fps']:.2f}", f"{a['local_gpu']['prep']:.1f}", "0.0", f"{a['local_gpu']['mask']:.1f}", f"{a['local_gpu']['fn']:.1f}", "0.00"],
            ["批次 A：All-Local (CPU-4T)", str(a["local_cpu"]["n"]), f"{a['local_cpu']['total']:.1f}", f"{a['local_cpu']['p95']:.1f}", f"{a['local_cpu']['fps']:.2f}", f"{a['local_cpu']['prep']:.1f}", "0.0", f"{a['local_cpu']['mask']:.1f}", f"{a['local_cpu']['fn']:.1f}", "0.00"],
            ["批次 A：Cut-C1 (全图卸载)", str(a["c1_real"]["n"]), f"{a['c1_real']['total']:.1f}", f"{a['c1_real']['p95']:.1f}", f"{a['c1_real']['fps']:.2f}", f"{a['c1_real']['prep']:.1f}", f"{a['c1_real']['net']:.1f}", f"{a['c1_real']['mask']:.1f}", f"{a['c1_real']['fn']:.1f}", f"{a['c1_real']['kb']:.2f}"],
            ["批次 A：Cut-C2 (裁剪卸载)", str(a["c2_real"]["n"]), f"{a['c2_real']['total']:.1f}", f"{a['c2_real']['p95']:.1f}", f"{a['c2_real']['fps']:.2f}", f"{a['c2_real']['prep']:.1f}", f"{a['c2_real']['net']:.1f}", f"{a['c2_real']['mask']:.1f}", f"{a['c2_real']['fn']:.1f}", f"{a['c2_real']['kb']:.2f}"],
            ["批次 A：Cut-C3 (M3本地+M4卸载)", str(a["c3_unmasked"]["n"]), f"{a['c3_unmasked']['total']:.1f}", f"{a['c3_unmasked']['p95']:.1f}", f"{a['c3_unmasked']['fps']:.2f}", f"{a['c3_unmasked']['prep']:.1f}", f"{a['c3_unmasked']['net']:.1f}", f"{a['c3_unmasked']['mask']:.1f}", f"{a['c3_unmasked']['fn']:.1f}", f"{a['c3_unmasked']['kb']:.2f}"],
            ["批次 B：All-Local (CPU-4T)", "30", "150.4", "206.2", "6.65", "59.7", "0.0", "30.6", "58.7", "0.00"],
            ["批次 B：Cut-C1 (全图卸载)", "67", "98.2", "124.1", "10.18", "20.8", "48.4", "3.9", "8.5", "26.90"],
            ["批次 B：Cut-C2 (裁剪卸载)", "97", "108.0", "139.3", "9.26", "80.9", "8.6", "4.2", "8.7", "4.21"],
            ["批次 B：Cut-C3 (M3本地+M4卸载)", "31", "124.3", "177.5", "8.05", "64.5", "7.4", "39.8", "7.3", "4.19"],
        ],
        caption="表 2  实验 1 各计算切分方案的单帧延迟分解与有效帧率对比（K=1，Q75）",
    )
    doc.add_image(f1, width_cm=14.8)
    doc.add_paragraph(
        "实测表明：边缘端将 M4 FaceNet 耗时从手机端 58.7~73.8 ms 降至 5.7~8.7 ms（加速 7x~12x）；两批次排序高度一致（Cut-C1 < Cut-C2 < Cut-C3 < All-Local），批次 A 中 Cut-C1 较本地 GPU 提速 2.63x。同时在 Batch=1 小张量下，手机纯 4 线程 CPU+XNNPACK（144.8 ms）反而比 GPU Delegate（177.7 ms）快 18.5%，反映出单帧小模型的 CPU-GPU 内存拷贝与调度开销。"
    )

    doc.add_h2("3.2 实验 2：网络带宽与 RTT 敏感度对比（Cut-C1 vs Cut-C2）")
    doc.add_table(
        ["网络环境", "批次 A C1 Total/Net", "批次 A C2 Total/Net", "批次 B C1 Total/Net", "批次 B C2 Total/Net", "最优策略"],
        [
            ["REAL", f"{a['c1_real']['total']:.1f} / {a['c1_real']['net']:.1f}", f"{a['c2_real']['total']:.1f} / {a['c2_real']['net']:.1f}", "98.2 / 48.4", "108.0 / 8.6", "Cut-C1 最优"],
            ["SIM_5G", f"{a['c1_5g']['total']:.1f} / {a['c1_5g']['net']:.1f}", f"{a['c2_5g']['total']:.1f} / {a['c2_5g']['net']:.1f}", "95.1 / 44.3", "121.1 / 30.0", "Cut-C1 仍领先"],
            ["SIM_4G", f"{a['c1_4g']['total']:.1f} / {a['c1_4g']['net']:.1f}", f"{a['c2_4g']['total']:.1f} / {a['c2_4g']['net']:.1f}", "188.7 / 133.5", "167.8 / 69.5", "Cut-C2 反超 C1"],
            ["SIM_WEAK", f"{a['c1_weak']['total']:.1f} / {a['c1_weak']['net']:.1f}", f"{a['c2_weak']['total']:.1f} / {a['c2_weak']['net']:.1f}", "1008.3 / 945.4", "431.9 / 308.8", "All-Local 反超"],
        ],
        caption="表 3  实验 2 不同网络环境下 Cut-C1 与 Cut-C2 性能对比（单位：ms，K=1，Q75）",
    )
    doc.add_image(f2, width_cm=15.2)
    doc.add_paragraph(
        "Cut-C2 借助漏斗效应将上传体积缩减 80.0%~84.3%（约 24~27 KB 降至 4.2~4.9 KB）。两套独立设备双双在 SIM_4G 处精准复现黄金交叉点：高速网络（REAL / SIM_5G）下 Cut-C1 最优；进入 4G 后 Cut-C2 反超 Cut-C1；进入弱网 SIM_WEAK 后 Cut-C1 雪崩至 901.8~1008.3 ms，Cut-C2 快出 2.08x~2.33x，但此时本地执行（144.8~150.4 ms）全面反超卸载，证明了动态计算划分的必要性。"
    )

    doc.add_h2("3.3 实验 3：多人同框输入负载扩展性对比（K=1, 2, 3，批次 B）")
    doc.add_table(
        ["执行方案与网络", "K=1 (ms / N)", "K=2 (ms / N)", "K=3 (ms / N)", "K1→K2 增量", "K2→K3 增量", "K=3 有效 FPS"],
        [
            ["All-Local (CPU-4T)", "148.5 (62)", "232.0 (124)", "310.0 (125)", "+83.5 ms", "+78.1 ms", "3.23"],
            ["Cut-C2 @ REAL", "108.0 (97)", "108.9 (32)", "146.2 (33)", "+0.9 ms", "+37.3 ms", "6.84"],
            ["Cut-C2 @ SIM_WEAK", "431.9 (34)", "496.7 (30)", "636.7 (30)", "+64.8 ms", "+140.0 ms", "1.57"],
        ],
        caption="表 4  实验 3 人脸数量 K 对端侧串行与边缘并行池延迟的影响（批次 B）",
    )
    doc.add_image(f3, width_cm=15.0)
    doc.add_paragraph(
        "手机本地执行呈标准 O(K) 线性增长，每多 1 张人脸延迟增加约 78~84 ms，K=3 时帧率暴跌至 3.23 FPS。而 Cut-C2 依托边缘端 4 槽位并行池，在 REAL 链路下 K=2 仅增加 0.9 ms（+0.8%），K=3 时总延迟为 146.2 ms（6.84 FPS），较本地实现 2.12x 加速。"
    )

    doc.add_h2("3.4 实验 4：JPEG 压缩率权衡与 Cut-C3 条件早退剪枝")
    doc.add_table(
        ["实验组", "有效帧 N", "流量 (KB)", "Net (ms)", "云端 M4 (ms)", "Total (ms)", "备注"],
        [
            ["4A：Cut-C2 @ Q50 (批次 B)", "33", "2.98", "7.7", "8.7", "106.2", "9.41 FPS"],
            ["4A：Cut-C2 @ Q75 (批次 B)", "97", "4.21", "8.6", "8.7", "108.0", "9.26 FPS（推荐甜点）"],
            ["4A：Cut-C2 @ Q95 (批次 B)", "32", "9.39", "47.8", "8.7", "149.0", "6.71 FPS（收益为负）"],
            ["4B：Cut-C3 未戴口罩 (批次 A)", str(a["c3_unmasked"]["n"]), f"{a['c3_unmasked']['kb']:.2f}", f"{a['c3_unmasked']['net']:.1f}", f"{a['c3_unmasked']['fn']:.2f}", f"{a['c3_unmasked']['total']:.1f}", "剪枝率 0.0%"],
            ["4B：Cut-C3 戴口罩早退 (批次 A)", str(a["c3_masked"]["n"]), f"{a['c3_masked']['kb']:.2f}", f"{a['c3_masked']['net']:.1f}", f"{a['c3_masked']['fn']:.2f}", f"{a['c3_masked']['total']:.1f}", f"剪枝率 {a['c3_masked']['pruned']:.1f}%"],
            ["4B：Cut-C3 未戴口罩 (批次 B)", "31", "4.19", "7.4", "7.35", "124.3", "剪枝率 0.0%"],
            ["4B：Cut-C3 戴口罩早退 (批次 B)", "77", "0.44", "-", "0.72", "107.6", "剪枝率 89.6%"],
        ],
        caption="表 5  实验 4 图像压缩率权衡与 Cut-C3 早退剪枝对比",
    )
    doc.add_image(f4, width_cm=15.0)
    doc.add_paragraph(
        "实验 4A 表明 Q75 为压缩率甜点，相比 Q50 仅增加 1.23 KB 与 1.8 ms，而 Q95 以 2.23x 体积换来 5.54x 网络耗时。实验 4B 表明 Cut-C3 在戴口罩场景下本地 M3 拦截了 89.6%~96.2% 的帧零上传，节省 89.5%~96.5% 上传流量与 90.2%~96.5% 边缘 M4 算力，端到端延迟降低 13.5%~14.4%。"
    )

    doc.add_h1("4. 核心架构洞察与下一阶段计划")
    doc.add_bullet("1. 三阶段最优切分点跃迁：", "REAL/5G 下 Cut-C1 最优，4G 下 Cut-C2 反超，弱网下 All-Local 反超；不存在唯一静态最优切分方案。")
    doc.add_bullet("2. 输入负载 K 放大边缘并行优势：", "多人场景下端侧呈 O(K) 阻塞而边缘 4 槽并行池接近 O(1)，K=3 实现 2.12x 加速。")
    doc.add_bullet("3. 语义早退剪枝与端侧硬件实测洞察：", "Cut-C3 在戴口罩场景削减约 90% 无效传输与计算；单帧小张量下移动 CPU+XNNPACK 优于 GPU Delegate。")
    doc.add_bullet("4. 下一阶段（Part C 与终期交付）：", "完成运行时动态划分决策引擎（结合 2s /ping RTT 探针、上行带宽估算、人脸数 K 与 10 ms 防抖迟滞及断网本地兜底）的真机压测，完善 Component-and-Connector 架构视图，并完成 10 次以上 6 分钟真机答辩预演。")

    docx_path = OUT_DIR / "中期报告_软件架构.docx"
    doc.save(docx_path)
    return md_path, docx_path


def main() -> None:
    a = load_batch_a()
    f1 = plot_bw_fig1(a)
    f2 = plot_bw_fig2(a)
    f3 = plot_bw_fig3()
    f4 = plot_bw_fig4(a)
    md_path, docx_path = build_reports(a, (f1, f2, f3, f4))
    print(f"[OK] Charts: {BW_DIR}")
    print(f"[OK] Markdown: {md_path}")
    print(f"[OK] Word DOCX: {docx_path} ({docx_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
