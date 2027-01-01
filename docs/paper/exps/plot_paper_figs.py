#!/usr/bin/env python3
"""Generate publication-grade, B&W-safe vector PDF figures for the MAKO paper.

All plots follow strict systems-venue readability standards:
  - Embedded serif (Times) typography matching 10pt two-column text.
  - Distinct hatch patterns for bars and distinct markers/linestyles for curves
    (fully readable in grayscale print without relying on color).
  - 100% real-hardware measurements sourced from docs/paper/exps/results.json
    and the audited hardware ablation reports in docs/reports/.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
FIGS_DIR = EXP_DIR.parent / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = EXP_DIR / "results.json"
ATC27_RESULTS_PATH = EXP_DIR / "results_atc27.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.linewidth": 0.45,
    "grid.linestyle": ":",
    "grid.alpha": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# B&W-safe muted grayscale + slate fills paired with distinct hatches
BAR_STYLES = [
    {"facecolor": "#d9d9d9", "edgecolor": "#111111", "hatch": "///"},
    {"facecolor": "#404040", "edgecolor": "#111111", "hatch": ""},
    {"facecolor": "#8c8c8c", "edgecolor": "#111111", "hatch": "\\\\\\"},
    {"facecolor": "#f2f2f2", "edgecolor": "#111111", "hatch": "xxx"},
    {"facecolor": "#bdbdbd", "edgecolor": "#111111", "hatch": "..."},
]


def plot_fig_e2e_baselines(res: dict) -> None:
    """Fig 2: End-to-End Ollama (llama.cpp Metal) vs Mako modes (Exp 1)."""
    sys_data = res["exp1_ollama_vs_mako"]["systems"]
    order = [
        ("ollama_llamacpp", "Ollama\n(llama.cpp)"),
        ("mako_full", "Mako\nFull"),
        ("mako_soft_moe_16g", "Mako\nSoft 16G"),
        ("mako_flash_moe_12g", "Mako\nFlash 12G"),
    ]
    labels = [lbl for k, lbl in order if k in sys_data]
    keys = [k for k, _ in order if k in sys_data]

    short_dec = [sys_data[k]["short"]["decode_tps_mean"] for k in keys]
    short_dec_sd = [sys_data[k]["short"]["decode_tps_sd"] for k in keys]
    long_dec = [sys_data[k]["long"]["decode_tps_mean"] for k in keys]
    long_dec_sd = [sys_data[k]["long"]["decode_tps_sd"] for k in keys]
    long_pref = [sys_data[k]["long"]["prefill_tps_mean"] for k in keys]
    long_pref_sd = [sys_data[k]["long"]["prefill_tps_sd"] for k in keys]
    gpu_gib = [
        sys_data[k].get("reported_vram_gib", sys_data[k].get("gpu_bytes_gib", 0.0))
        for k in keys
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 1.88), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    x = np.arange(len(keys))

    # (a) Decode Throughput (short & long)
    ax = axes[0]
    w = 0.36
    b1 = ax.bar(x - w / 2, short_dec, w, yerr=short_dec_sd, capsize=2.2, label="Short (~64 tok)",
                facecolor="#4d4d4d", edgecolor="#111111", linewidth=0.7, error_kw={"lw": 0.7})
    b2 = ax.bar(x + w / 2, long_dec, w, yerr=long_dec_sd, capsize=2.2, label="Long (~2K tok)",
                facecolor="#d9d9d9", edgecolor="#111111", linewidth=0.7, hatch="///", error_kw={"lw": 0.7})
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_ylim(0, max(max(short_dec), max(long_dec)) * 1.50)
    ax.set_title("(a) Decode Throughput (N=3)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#888888", loc="upper right", fontsize=6.8)

    # (b) Long-Prompt Prefill Throughput
    ax = axes[1]
    for i in range(len(keys)):
        st = BAR_STYLES[i % len(BAR_STYLES)]
        ax.bar(x[i], long_pref[i], 0.56, yerr=long_pref_sd[i], capsize=2.2,
               linewidth=0.7, error_kw={"lw": 0.7}, **st)
        ax.text(x[i], long_pref[i] + long_pref_sd[i] + 8, f"{long_pref[i]:.0f}",
                ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("Prefill Throughput (tok/s)")
    ax.set_ylim(0, max(long_pref) * 1.24)
    ax.set_title("(b) 2K-Token Prefill (N=3)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    # (c) GPU Working-Set Footprint
    ax = axes[2]
    for i in range(len(keys)):
        st = BAR_STYLES[i % len(BAR_STYLES)]
        ax.bar(x[i], gpu_gib[i], 0.56, linewidth=0.7, **st)
        ax.text(x[i], gpu_gib[i] + 0.8, f"{gpu_gib[i]:.1f}",
                ha="center", va="bottom", fontsize=7.0)
    ax.axhline(16.0, color="#111111", linestyle="--", linewidth=0.8, label="16 GiB Budget")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("GPU Working Set (GiB)")
    ax.set_ylim(0, max(gpu_gib) * 1.35)
    ax.set_title("(c) Active GPU Memory")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#888888", loc="upper right", fontsize=6.8)

    fig.tight_layout(pad=0.6, w_pad=0.9)
    fig.savefig(FIGS_DIR / "fig_e2e_baselines.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig_pareto_kl_acc(res: dict) -> None:
    """Fig 3: (a) Full-vocab D_KL In-Domain vs OOD (audited Split B/C); (b) 24-Task Accuracy (Exp 2)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 1.94), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) Full 248,320-vocab D_KL from audited v0.9 Table B1 & Phase 1B 6.2
    methods_a = [
        "REAP\n62.5%\n(Prune)",
        "Uniform\nQ2_K\n(11.7G)",
        "Soft-16G\nRandom",
        "Soft-16G\nqerr\n(0-data)",
        "Soft-16G\nREAP",
        "Soft-16G\nHybrid\n(Adapt)",
    ]
    in_kl = [0.0834, 0.5362, 0.3358, 0.2486, 0.0675, 0.0591]
    ood_kl = [0.6234, 0.3258, 0.2255, 0.1661, 0.1358, 0.1416]

    xa = np.arange(len(methods_a))
    w = 0.37
    b_in = ax1.bar(xa - w / 2, in_kl, w, label="In-Domain (C++ Split B)",
                   facecolor="#404040", edgecolor="#111111", linewidth=0.7)
    b_ood = ax1.bar(xa + w / 2, ood_kl, w, label="Out-of-Domain (ZH Split C)",
                    facecolor="#e0e0e0", edgecolor="#111111", linewidth=0.7, hatch="///")
    for bars in (b_in, b_ood):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.4, rotation=0)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(methods_a, fontsize=6.9)
    ax1.set_ylabel(r"Full-Vocab Mean $D_{\mathrm{KL}}$ (nats, $\downarrow$)")
    ax1.set_ylim(0, 0.74)
    ax1.set_title("(a) 248K-Vocab Divergence: Pruning vs. Soft-MoE")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#888888", loc="upper right")

    # (b) 24-Task Executable & Exact Accuracy from live Exp 2 results.json
    cfgs = res["exp2_downstream_24_tasks"]["configs"]
    order_b = [
        ("full_35b", "Full\n35B"),
        ("soft_moe_16g_hybrid", "Soft-16G\nHybrid"),
        ("soft_moe_16g_qerr_zerodata", "Soft-16G\nqerr (0-data)"),
        ("soft_moe_uniform_q2", "Uniform\nQ2_K"),
        ("static_reap_50_code", "REAP 50%\n(Code)"),
    ]
    labels_b = [lbl for k, lbl in order_b if k in cfgs]
    keys_b = [k for k, _ in order_b if k in cfgs]
    in_acc = [100.0 * cfgs[k]["in_domain_code_pass"] / max(1, cfgs[k]["in_domain_code_total"]) for k in keys_b]
    ood_acc = [cfgs[k]["ood_acc_pct"] for k in keys_b]

    xb = np.arange(len(keys_b))
    b1 = ax2.bar(xb - w / 2, in_acc, w, label="In-Domain Code (6 tasks)",
                 facecolor="#404040", edgecolor="#111111", linewidth=0.7)
    b2 = ax2.bar(xb + w / 2, ood_acc, w, label="OOD Math/Fin/Sys (18 tasks)",
                 facecolor="#d9d9d9", edgecolor="#111111", linewidth=0.7, hatch="\\\\\\")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.0)
    ax2.set_ylabel(r"Exact / Unit-Test Pass Rate (\%, $\uparrow$)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) 24-Task Multi-Domain Accuracy (Live)")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#888888", loc="lower left")

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(FIGS_DIR / "fig_pareto_kl_acc.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig_flash_moe_spec() -> None:
    """Fig 4: (a) Speculative width M=1/2/8 negative result; (b) Flash-MoE budget Pareto (Tables B1, B3)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 1.92))

    # (a) Speculative Width Isolation (Table B1, N=3 ABBA)
    widths = ["M=1\n(NoSpec)", "M=2\n(MTP)", "M=8\n(DFlash2)"]
    x = np.arange(len(widths))
    w = 0.34
    dec_8g = [9.6, 10.0, 7.5]
    sd_8g = [3.7, 3.8, 2.2]
    dec_12g = [11.6, 12.8, 11.4]
    sd_12g = [2.0, 0.2, 0.3]
    lhit_8g = [48.85, 22.75, 3.92]
    lhit_12g = [70.79, 48.35, 22.64]

    ax1.bar(x - w / 2, dec_8g, w, yerr=sd_8g, capsize=2.2, label="8 GiB Decode",
            facecolor="#bdbdbd", edgecolor="#111111", linewidth=0.7, hatch="///", error_kw={"lw": 0.7})
    ax1.bar(x + w / 2, dec_12g, w, yerr=sd_12g, capsize=2.2, label="12 GiB Decode",
            facecolor="#404040", edgecolor="#111111", linewidth=0.7, error_kw={"lw": 0.7})
    ax1.set_xticks(x)
    ax1.set_xticklabels(widths, fontsize=7.6)
    ax1.set_ylabel("Bit-Exact Decode (tok/s)")
    ax1.set_ylim(0, 17.8)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    ax1_r = ax1.twinx()
    ax1_r.plot(x - w / 2, lhit_8g, marker="o", linestyle="--", color="#111111", markersize=4.8,
               markerfacecolor="white", linewidth=1.1, label="8 GiB Layer Hit %")
    ax1_r.plot(x + w / 2, lhit_12g, marker="s", linestyle="-", color="#111111", markersize=4.5,
               markerfacecolor="#111111", linewidth=1.1, label="12 GiB Layer Hit %")
    ax1_r.set_ylabel("Whole-Layer Hit Rate (%)")
    ax1_r.set_ylim(0, 88)
    ax1_r.annotate("3.9%", xy=(2 - w / 2, 3.92), xytext=(1.68, 25),
                   arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#111111"},
                   fontsize=7.0, fontweight="bold",
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.88})
    ax1.set_title("(a) Speculative Width Amplification (USB SSD)")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.4, frameon=True,
               facecolor="white", framealpha=0.92, edgecolor="#888888", ncol=2)

    # (b) Memory Budget Pareto (Table B3, N=3)
    budgets = ["8G", "10G", "12G", "14G", "16G", "Full\n(21.4G)"]
    xb = np.arange(len(budgets))
    dec_p = [9.0, 11.7, 15.0, 19.5, 25.5, 53.7]
    sd_p = [2.0, 2.3, 2.8, 3.4, 4.2, 0.5]
    ssd_gib = [18.17, 11.18, 7.46, 4.85, 3.09, 0.00]

    ax2.errorbar(xb, dec_p, yerr=sd_p, marker="s", linestyle="-", color="#111111",
                 markerfacecolor="#111111", markersize=5.0, capsize=2.5, linewidth=1.3,
                 label="Bit-Exact Decode (tok/s)")
    # Overlay Soft-MoE 16G reference point (0 traps, 43.8 tok/s)
    ax2.scatter([4], [43.8], marker="*", s=75, facecolor="white", edgecolor="#111111",
                linewidth=1.0, zorder=6, label="Soft-MoE 16G (0 traps)")
    ax2.annotate("Soft-MoE 16G\n43.8 tok/s", xy=(4, 43.8), xytext=(2.15, 31.5),
                 arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#111111"},
                 fontsize=6.9, fontweight="bold",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.90})
    ax2.set_xticks(xb)
    ax2.set_xticklabels(budgets, fontsize=7.4)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, 62)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)

    ax2_r = ax2.twinx()
    ax2_r.plot(xb, ssd_gib, marker="^", linestyle=":", color="#444444", markerfacecolor="white",
               markersize=5.2, linewidth=1.2, label="Net SSD Fault Read (GiB)")
    ax2_r.set_ylabel("Net SSD Fault Read (GiB)")
    ax2_r.set_ylim(0, 22)
    ax2.set_title("(b) Budget Pareto: Flash-MoE vs. Soft-MoE")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.4, frameon=True,
               facecolor="white", framealpha=0.92, edgecolor="#888888")

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(FIGS_DIR / "fig_flash_moe_spec.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig_flash_kv_scaling() -> None:
    """Fig 5: (a) GPU KV Scaling 8K-128K; (b) 16K Prefill Tail-Cap & 8K Refresh/Encryption Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 1.88))

    # (a) GPU KV Scaling (Table 3.2)
    ctxs = ["8K", "16K", "32K", "64K", "128K"]
    x = np.arange(len(ctxs))
    full_kv = [203.5, 407.0, 814.0, 1628.0, 3256.0]
    flash_kv = [97.67, 103.21, 114.30, 136.47, 180.81]

    ax1.plot(x, full_kv, marker="o", linestyle="--", color="#111111", markerfacecolor="white",
             markersize=5.2, linewidth=1.25, label="Full FP16 KV")
    ax1.plot(x, flash_kv, marker="s", linestyle="-", color="#111111", markerfacecolor="#111111",
             markersize=5.0, linewidth=1.35, label="Mako Flash-KV (GPU Pool)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctxs, fontsize=7.8)
    ax1.set_xlabel("Maximum Context Length (tokens)")
    ax1.set_ylabel("GPU KV Memory (MiB, log)")
    ax1.set_ylim(50, 6000)
    ax1.annotate("18.0x smaller\n(180.8 vs. 3,256 MiB)", xy=(4, 180.81), xytext=(1.75, 210),
                 arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#111111"},
                 fontsize=7.0, fontweight="bold")
    ax1.set_title("(a) GPU KV Memory Scaling (Qwen4 QSA)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#888888")

    # (b) 16K Context Prefill Throughput & I/O Wait Reduction (Table 3.3B)
    cfgs = ["Full\nFP16", "FP16\ntail=512", "FP16\ntail=64", "Q8_0\ntail=512", "Q8_0\ntail=64"]
    xb = np.arange(len(cfgs))
    pref = [320.8, 208.2, 237.8, 213.8, 308.4]
    pref_sd = [5.8, 6.1, 17.0, 3.8, 0.5]
    rd_gib = [0.0, 14.55, 1.69, 7.78, 0.88]  # 3-run total MiB / 1024

    for i in range(len(cfgs)):
        st = BAR_STYLES[i % len(BAR_STYLES)]
        ax2.bar(xb[i], pref[i], 0.55, yerr=pref_sd[i], capsize=2.0, linewidth=0.7,
                error_kw={"lw": 0.7}, **st)
        ax2.text(xb[i], pref[i] + pref_sd[i] + 7, f"{pref[i]:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cfgs, fontsize=7.0)
    ax2.set_ylabel("16K Prefill Throughput (tok/s)")
    ax2.set_ylim(0, 455)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)

    ax2_r = ax2.twinx()
    ax2_r.plot(xb[1:], rd_gib[1:], marker="D", linestyle="--", color="#111111", markerfacecolor="white",
               markersize=4.8, linewidth=1.1, label="3-Run NVMe Read (GiB)")
    ax2_r.set_ylabel("NVMe Read Traffic (GiB)")
    ax2_r.set_ylim(0, 22.5)
    ax2_r.annotate("8.8x less I/O\n(96.1% speed)", xy=(4, 0.88), xytext=(1.95, 14.5),
                   arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#111111"},
                   fontsize=6.5, fontweight="bold",
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.94})
    ax2.set_title("(b) 16K Prefill Tail-Cap Fix & Q8_0 Spill")
    ax2_r.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#888888")

    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(FIGS_DIR / "fig_flash_kv_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig_qwen3_mlx_quest(atc: dict) -> None:
    """Fig 6: Cross-arch Qwen3-30B-A3B (MLX vs Ollama vs Mako + NVMe Flash-MoE) & Real Pure-GQA Quest Flash-KV."""
    sys_data = atc["qwen3_30b_a3b"]["systems"]
    order = [
        ("mlx_apple", "Apple MLX\n(4-bit)"),
        ("ollama_llamacpp", "Ollama\n(llama.cpp)"),
        ("mako_full", "Mako\nFull"),
        ("mako_flash_moe_12g_nvme", "Mako Flash\n12G (NVMe)"),
        ("mako_flash_moe_10g_nvme", "Mako Flash\n10G (NVMe)"),
    ]
    keys = [k for k, _ in order if k in sys_data]
    labels = [lbl for k, lbl in order if k in sys_data]

    short_dec = [sys_data[k]["short"]["decode_tps_mean"] for k in keys]
    short_sd = [sys_data[k]["short"]["decode_tps_sd"] for k in keys]
    long_dec = [sys_data[k]["long"]["decode_tps_mean"] for k in keys]
    long_sd = [sys_data[k]["long"]["decode_tps_sd"] for k in keys]
    gpu_gib = [
        sys_data[k].get("peak_gpu_gib", sys_data[k].get("reported_vram_gib", sys_data[k].get("gpu_bytes_gib", 0.0)))
        for k in keys
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 1.94), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # (a) Qwen3-30B-A3B decode throughput & GPU memory across MLX, Ollama, Mako
    x = np.arange(len(keys))
    w = 0.35
    b1 = ax1.bar(x - w / 2, short_dec, w, yerr=short_sd, capsize=2.0, label="Short Decode",
                 facecolor="#404040", edgecolor="#111111", linewidth=0.7, error_kw={"lw": 0.7})
    b2 = ax1.bar(x + w / 2, long_dec, w, yerr=long_sd, capsize=2.0, label="Long Decode (~3K)",
                 facecolor="#d9d9d9", edgecolor="#111111", linewidth=0.7, hatch="///", error_kw={"lw": 0.7})
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=6.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.6)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, max(max(short_dec), max(long_dec)) * 1.48)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, gpu_gib, marker="D", linestyle="--", color="#111111", markerfacecolor="white",
               markersize=4.5, linewidth=1.1, label="Active GPU (GiB)")
    ax1_r.set_ylabel("Active GPU Mem (GiB)")
    ax1_r.set_ylim(0, max(gpu_gib) * 1.52)
    ax1.set_title("(a) Qwen3-30B-A3B: MLX vs. Ollama vs. Mako")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.1, frameon=True,
               facecolor="white", framealpha=0.94, edgecolor="#888888")

    # (b) Real Pure-GQA Quest Flash-KV on Qwen3-30B-A3B (11K & 21K, 48 layers)
    qkv = atc.get("quest_pure_gqa_qwen3", {})
    kv_order = [
        ("16k_full_fp16", "11K\nFull"),
        ("16k_quest_fp16", "11K\nQuest\nFP16"),
        ("16k_quest_q8", "11K\nQuest\nQ8_0"),
        ("30k_full_fp16", "21K\nFull"),
        ("30k_quest_q8", "21K\nQuest\nQ8_0"),
    ]
    kv_keys = [k for k, _ in kv_order if k in qkv]
    kv_labels = [lbl for k, lbl in kv_order if k in qkv]
    kv_mib = [qkv[k]["gpu_kv_mib"] for k in kv_keys]
    kv_dec = [qkv[k]["decode_tps"] for k in kv_keys]
    kv_rec = [qkv[k]["recall_found"] for k in kv_keys]

    xk = np.arange(len(kv_keys))
    for i in range(len(kv_keys)):
        st = BAR_STYLES[i % len(BAR_STYLES)]
        ax2.bar(xk[i], kv_mib[i], 0.54, linewidth=0.7, **st)
        ax2.text(xk[i], kv_mib[i] + max(kv_mib) * 0.025, f"{kv_mib[i]:.0f}M\n({kv_rec[i]}/8)",
                 ha="center", va="bottom", fontsize=6.1)
    ax2.set_xticks(xk)
    ax2.set_xticklabels(kv_labels, fontsize=6.6)
    ax2.set_ylabel("GPU KV Memory (MiB)")
    ax2.set_ylim(0, max(kv_mib) * 1.50)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)

    ax2_r = ax2.twinx()
    ax2_r.plot(xk, kv_dec, marker="s", linestyle="-", color="#111111", markerfacecolor="#111111",
               markersize=4.4, linewidth=1.15, label="Decode (tok/s)")
    ax2_r.set_ylabel("Decode Throughput (tok/s)")
    ax2_r.set_ylim(0, max(kv_dec) * 1.55)
    ax2.set_title("(b) Real Pure-GQA Quest Flash-KV (48L)")
    ax2_r.legend(loc="upper center", fontsize=6.2, frameon=True,
                 facecolor="white", framealpha=0.94, edgecolor="#888888")

    fig.tight_layout(pad=0.55, w_pad=0.95)
    fig.savefig(FIGS_DIR / "fig_qwen3_mlx_quest.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    plot_fig_e2e_baselines(res)
    plot_fig_pareto_kl_acc(res)
    plot_fig_flash_moe_spec()
    plot_fig_flash_kv_scaling()
    if ATC27_RESULTS_PATH.exists():
        atc = json.loads(ATC27_RESULTS_PATH.read_text(encoding="utf-8"))
        plot_fig_qwen3_mlx_quest(atc)
    print("ALL_FIGURES_GENERATED ->", FIGS_DIR)


if __name__ == "__main__":
    main()
