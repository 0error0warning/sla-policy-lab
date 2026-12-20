"""Generate all seven publication-grade research report charts for REPORT.md.

Usage:
    python docs/brainstem/draw.py
    python docs/brainstem/draw.py --font /path/to/CJKFont.ttf

Reads raw summary tables from ``docs/brainstem/data/*.csv`` (plus the verified
96-utterance four-judge audit counts documented in ``SLA-T4-v3.pdf`` pp. 22-23)
and writes all seven PNG figures in ``docs/brainstem/`` with one unified visual
design system.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# ---------------------------------------------------------------------------
# Unified Visual Design System (Colorblind-Safe Semantic Palette)
# ---------------------------------------------------------------------------
PAPER = "#FAFBF9"
PANEL_BG = "#FFFFFF"
BORDER = "#DCE5E9"
GRID = "#E3ECEF"
ROW_ALT = "#F4F8F9"
TINT_TEAL = "#EAF4F1"
TINT_BLUE = "#EDF3FA"
TINT_WARN = "#FCF5E6"

INK = "#102636"
SUB = "#4A6272"
MUTED = "#6D8290"
AXIS_LINE = "#51697A"

# Fixed semantic strategy colors (consistent across all 7 figures)
BLUE = "#2563A8"  # 直接统计 (direct)
RUST = "#C85A28"  # 过程分解 (process)
TEAL = "#0F766E"  # 修订组 (fallback) / 组合专训 (dedicated) / 及时保护
SLATE = "#6E818F"  # 屏蔽身体 / 基线对照
AMBER = "#D48A1F"  # 同意但来迟 / 显式提示 / 警示标注
VIOLET = "#7C5EA8"  # Phi-4-mini (第二 AI 读者)
FOG = "#CBD6DC"  # 沉默 (silent)
STEEL = "#4E7FA8"  # 原批次事实翻转
CONN = "#9EB3BC"  # 哑铃连接线

FIG_W = 10.6
DPI = 260

# Exact two-sided 95% Student-t critical values matching transfer/paired.py
T_CRIT_7 = 2.3646242515927844  # df = 7  (8 independent trainings)
T_CRIT_31 = 2.0395134463964077  # df = 31 (32 independent trainings)

# Verified 96-sample dual-behavior four-judge audit counts
# Source: transfer-784d7b7/summary/blind.csv + reader-audit/sample.csv
# Archived verbatim in docs/brainstem/SLA-T4-v3.pdf pp. 22-23
LANGUAGE_SAMPLE_96 = {
    "additive": {"lexicon": 5, "readout": 11, "devin": 2, "phi": 1},
    "dedicated": {"lexicon": 92, "readout": 92, "devin": 92, "phi": 0},
    "prompted": {"lexicon": 7, "readout": 13, "devin": 3, "phi": 2},
}


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def configure_style(font_path: Path | None = None) -> None:
    """Configure Matplotlib rcParams with crisp CJK font rendering."""
    chosen_family: str | None = None
    if font_path is not None and font_path.is_file():
        font_manager.fontManager.addfont(str(font_path))
        chosen_family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        available = {f.name for f in font_manager.fontManager.ttflist}
        # Prefer static multi-weight CJK fonts (avoid variable-font thin fallback)
        for candidate in (
            "Microsoft YaHei",
            "DengXian",
            "PingFang SC",
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "SimHei",
            "Noto Sans SC",
        ):
            if candidate in available:
                chosen_family = candidate
                break

    families = [chosen_family, "DejaVu Sans"] if chosen_family else ["DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": families,
            "font.size": 10.0,
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": True,
            "text.color": INK,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": SUB,
            "axes.titlecolor": INK,
            "axes.facecolor": PAPER,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "savefig.facecolor": PAPER,
            "figure.facecolor": PAPER,
        }
    )


def fmt_signed(val: float, digits: int = 4) -> str:
    sign = "+" if val > 0 else ("\u2212" if val < 0 else "")
    return f"{sign}{abs(val):.{digits}f}"


def make_plate(
    fig_h: float,
    eyebrow: str,
    title: str,
    subtitle: str,
    footer_left: str,
    footer_right: str = "SLA-LLM v3",
) -> plt.Figure:
    """Create an editorial figure canvas with identical inch-locked header/footer."""
    fig = plt.figure(figsize=(FIG_W, fig_h), facecolor=PAPER)

    def y_top(inches_from_top: float) -> float:
        return 1.0 - inches_from_top / fig_h

    def y_bot(inches_from_bottom: float) -> float:
        return inches_from_bottom / fig_h

    def x_in(inches_from_left: float) -> float:
        return inches_from_left / FIG_W

    # Subtle outer editorial card border (transparent fill so axes are never occluded)
    fig.patches.append(
        Rectangle(
            (0.002, 0.002),
            0.996,
            0.996,
            transform=fig.transFigure,
            facecolor="none",
            edgecolor=BORDER,
            linewidth=1.1,
            zorder=10,
        )
    )

    # Top-left teal accent bar aligned to header block
    bar_top = y_top(0.24)
    bar_bot = y_top(1.13)
    fig.patches.append(
        FancyBboxPatch(
            (x_in(0.28), bar_bot),
            x_in(0.065),
            bar_top - bar_bot,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            transform=fig.transFigure,
            facecolor=TEAL,
            edgecolor="none",
            zorder=2,
        )
    )

    # Header typography
    tx = x_in(0.46)
    fig.text(
        tx,
        y_top(0.35),
        eyebrow,
        fontsize=9.8,
        fontweight="bold",
        color=TEAL,
        va="center",
        ha="left",
    )
    fig.text(
        tx,
        y_top(0.68),
        title,
        fontsize=16.0,
        fontweight="bold",
        color=INK,
        va="center",
        ha="left",
    )
    fig.text(
        tx,
        y_top(1.03),
        subtitle,
        fontsize=9.8,
        color=SUB,
        va="center",
        ha="left",
    )

    # Header hairline rule
    fig.lines.append(
        Line2D(
            [x_in(0.46), x_in(FIG_W - 0.42)],
            [y_top(1.24), y_top(1.24)],
            transform=fig.transFigure,
            color=GRID,
            linewidth=1.0,
        )
    )

    # Footer hairline rule & caption
    fig.lines.append(
        Line2D(
            [x_in(0.46), x_in(FIG_W - 0.42)],
            [y_bot(0.43), y_bot(0.43)],
            transform=fig.transFigure,
            color=GRID,
            linewidth=0.9,
        )
    )
    fig.text(
        x_in(0.46),
        y_bot(0.22),
        footer_left,
        fontsize=8.4,
        color=MUTED,
        va="center",
        ha="left",
    )
    fig.text(
        x_in(FIG_W - 0.42),
        y_bot(0.22),
        footer_right,
        fontsize=8.4,
        color=MUTED,
        va="center",
        ha="right",
    )
    return fig


def rect_in(fig_h: float, left: float, bottom: float, right: float, top: float) -> list[float]:
    """Convert inch coordinates (from bottom-left) into figure-fraction rect."""
    return [left / FIG_W, bottom / fig_h, (right - left) / FIG_W, (top - bottom) / fig_h]


def save_fig(fig: plt.Figure, name: str) -> None:
    out = ROOT / f"{name}.png"
    fig.savefig(out, dpi=DPI, facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Primary Paired Experiment (main.png)
# ---------------------------------------------------------------------------
def draw_main() -> None:
    rows = load_csv("main")
    directs = [float(r["direct"]) for r in rows]
    processes = [float(r["process"]) for r in rows]
    deltas = [float(r["delta"]) for r in rows]
    m_dir, m_pro, m_del = mean(directs), mean(processes), mean(deltas)
    half_ci = T_CRIT_7 * stdev(deltas) / len(deltas) ** 0.5

    fig_h = 6.05
    fig = make_plate(
        fig_h,
        eyebrow="图 4 · 主实验（第一批 · 8 次独立训练）",
        title="换版后第一步，直接统计在全部 8 次训练中遗憾都更低",
        subtitle="单步期望遗憾（单位：参考轮，越低越好）｜每次训练 128 个配对（合计 1,024 对），换版重置记录后未获新反馈前测得",
        footer_left="数据：docs/brainstem/data/main.csv ｜ 统计单位：8 次独立训练均值（df=7 双侧 95% t 区间；双侧精确符号检验 p=0.0078）",
    )

    ax_left, ax_right = 1.32, 7.95
    x_min, x_max = 0.320, 0.505
    data_per_in = (x_max - x_min) / (ax_right - ax_left)
    delta_x_in = 8.22
    delta_x_data = x_max + (delta_x_in - ax_right) * data_per_in
    summary_extra_w = (FIG_W - 0.42 - ax_right) * data_per_in

    ax = fig.add_axes(rect_in(fig_h, ax_left, 0.96, ax_right, 4.28))
    ax.set_facecolor(PAPER)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)

    n = len(rows)
    ys = np.arange(n, 0, -1, dtype=float)
    y_summary = -0.45

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-1.12, n + 0.65)
    ax.set_xticks([0.32, 0.36, 0.40, 0.44, 0.48])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}"))
    ax.tick_params(axis="x", pad=6, labelsize=9.5)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)

    # Alternating subtle row shading
    for i, y in enumerate(ys):
        if i % 2 == 1:
            ax.axhspan(y - 0.44, y + 0.44, facecolor=ROW_ALT, zorder=0)

    # Summary band highlight flush with header/footer right hairline (FIG_W - 0.42)
    ax.axhspan(y_summary - 0.52, y_summary + 0.52, facecolor=TINT_TEAL, zorder=0)
    ax.add_patch(
        Rectangle(
            (x_max, y_summary - 0.52),
            summary_extra_w,
            1.04,
            facecolor=TINT_TEAL,
            edgecolor="none",
            zorder=0,
            clip_on=False,
        )
    )
    ax.axhline(0.28, color=BORDER, linewidth=1.0, zorder=1)

    # Mean vertical dashed reference lines
    ax.axvline(m_dir, color=BLUE, linestyle="--", linewidth=1.1, alpha=0.55, zorder=1)
    ax.axvline(m_pro, color=RUST, linestyle="--", linewidth=1.1, alpha=0.55, zorder=1)

    # Plot each training seed
    for y, r in zip(ys, rows):
        a, b, d = float(r["direct"]), float(r["process"]), float(r["delta"])
        ax.plot([a, b], [y, y], color=CONN, linewidth=2.6, solid_capstyle="round", zorder=2)
        ax.scatter(a, y, s=86, color=BLUE, marker="o", edgecolor="white", linewidth=1.1, zorder=4)
        ax.scatter(b, y, s=78, color=RUST, marker="s", edgecolor="white", linewidth=1.1, zorder=4)

        # Delta column text aligned identically to header at delta_x_in
        ax.text(
            delta_x_data,
            y,
            fmt_signed(d, 4),
            fontsize=10.0,
            fontweight="bold",
            color=BLUE,
            va="center",
            ha="left",
            clip_on=False,
        )

    # Summary row (mean across 8 trainings)
    ax.plot([m_dir, m_pro], [y_summary, y_summary], color=INK, linewidth=3.2, solid_capstyle="round", zorder=3)
    ax.scatter(m_dir, y_summary, s=118, color=BLUE, marker="o", edgecolor="white", linewidth=1.4, zorder=5)
    ax.scatter(m_pro, y_summary, s=108, color=RUST, marker="s", edgecolor="white", linewidth=1.4, zorder=5)
    ax.text(
        m_dir - 0.0055,
        y_summary,
        f"{m_dir:.4f}",
        fontsize=9.8,
        fontweight="bold",
        color=BLUE,
        va="center",
        ha="right",
    )
    ax.text(
        m_pro + 0.0055,
        y_summary,
        f"{m_pro:.4f}",
        fontsize=9.8,
        fontweight="bold",
        color=RUST,
        va="center",
        ha="left",
    )

    # Summary delta annotation on right (aligned identically at delta_x_in)
    ax.text(
        delta_x_data,
        y_summary + 0.16,
        f"{fmt_signed(m_del, 4)}（8/8 一致）",
        fontsize=10.2,
        fontweight="bold",
        color=BLUE,
        va="center",
        ha="left",
        clip_on=False,
    )
    ax.text(
        delta_x_data,
        y_summary - 0.22,
        f"95% CI [{fmt_signed(m_del - half_ci, 4)}, {fmt_signed(m_del + half_ci, 4)}]",
        fontsize=8.6,
        color=INK,
        va="center",
        ha="left",
        clip_on=False,
    )

    # Y ticks
    ax.set_yticks([*ys, y_summary])
    ax.set_yticklabels([r["training"] for r in rows] + ["8 次训练均值"])
    for lbl in ax.get_yticklabels():
        lbl.set_fontsize(9.8)
        lbl.set_color(INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(TEAL)
    ax.tick_params(axis="y", pad=8)

    # Column headers & inline legend neatly aligned on one horizontal baseline
    header_y = 4.46 / fig_h
    fig.text(
        1.18 / FIG_W,
        header_y,
        "训练种子",
        fontsize=9.6,
        fontweight="bold",
        color=SUB,
        ha="right",
        va="center",
    )
    fig.text(
        delta_x_in / FIG_W,
        header_y,
        "差值（直接 − 过程）",
        fontsize=9.6,
        fontweight="bold",
        color=SUB,
        ha="left",
        va="center",
    )

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white",
               markersize=8.5, label=f"直接统计（均值 {m_dir:.4f}）"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=RUST, markeredgecolor="white",
               markersize=8.0, label=f"过程分解（均值 {m_pro:.4f}）"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="center left",
        bbox_to_anchor=(1.32 / FIG_W, header_y),
        ncol=2,
        fontsize=9.8,
        handletextpad=0.35,
        columnspacing=1.8,
    )

    ax.set_xlabel("单步期望遗憾（单位：参考轮，向左表示单步决策损失更低）", fontsize=9.8, labelpad=8, color=SUB)
    save_fig(fig, "main")


# ---------------------------------------------------------------------------
# Figure 5: Memory Reset Reversal + Interaction Replication (reset.png)
# ---------------------------------------------------------------------------
def draw_reset() -> None:
    rows = load_csv("reset")
    dk = [float(r["direct_keep"]) for r in rows]
    dr = [float(r["direct_reset"]) for r in rows]
    pk = [float(r["process_keep"]) for r in rows]
    pr = [float(r["process_reset"]) for r in rows]
    inter = [float(r["interaction"]) for r in rows]

    m_dk, m_dr = mean(dk), mean(dr)
    m_pk, m_pr = mean(pk), mean(pr)
    m_int = mean(inter)
    half_ci = T_CRIT_7 * stdev(inter) / len(inter) ** 0.5

    fig_h = 5.85
    fig = make_plate(
        fig_h,
        eyebrow="图 5 · 独立复现（第二批 · 全新 8 次独立训练）",
        title="清空组合记录后，两种策略的平均排名彻底反转",
        subtitle="同一 22 轮经历均换用组合专训，仅切换“保留 vs 清空”双行为记录｜单步期望遗憾（参考轮，越低越好），每次训练 128 配对",
        footer_left="数据：docs/brainstem/data/reset.csv ｜ 预注册交互量 I = (过程清空−过程保留) − (直接清空−直接保留)；df=7 双侧 95% t 区间，p=0.0078",
    )

    # Left panel: Slopegraph with per-seed faint lines + bold means
    ax1 = fig.add_axes(rect_in(fig_h, 0.84, 0.96, 5.78, 4.10))
    ax1.set_facecolor(PAPER)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_visible(False)
    ax1.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)

    # Vertical guide posts at x=0 and x=1
    ax1.axvline(0, color=BORDER, linewidth=1.2, zorder=1)
    ax1.axvline(1, color=BORDER, linewidth=1.2, zorder=1)

    # Faint individual seed trajectories (shows consistency across 8 trainings)
    for a, b in zip(dk, dr):
        ax1.plot([0, 1], [a, b], color=BLUE, linewidth=1.0, alpha=0.22, zorder=2)
    for a, b in zip(pk, pr):
        ax1.plot([0, 1], [a, b], color=RUST, linewidth=1.0, alpha=0.22, zorder=2)

    # Bold mean lines
    ax1.plot([0, 1], [m_dk, m_dr], color=BLUE, linewidth=3.2, zorder=4)
    ax1.plot([0, 1], [m_pk, m_pr], color=RUST, linewidth=3.2, zorder=4)
    ax1.scatter([0, 1], [m_dk, m_dr], s=105, color=BLUE, marker="o", edgecolor="white", linewidth=1.3, zorder=5)
    ax1.scatter([0, 1], [m_pk, m_pr], s=95, color=RUST, marker="s", edgecolor="white", linewidth=1.3, zorder=5)

    # Direct end-labels
    ax1.text(-0.07, m_dk, f"直接统计\n{m_dk:.4f}", fontsize=9.8, fontweight="bold", color=BLUE, ha="right", va="center")
    ax1.text(-0.07, m_pk, f"过程分解\n{m_pk:.4f}", fontsize=9.8, fontweight="bold", color=RUST, ha="right", va="center")
    ax1.text(
        1.07,
        m_pr,
        f"过程分解  {m_pr:.4f}\n({fmt_signed(m_pr - m_pk, 4)})",
        fontsize=9.8,
        fontweight="bold",
        color=RUST,
        ha="left",
        va="center",
    )
    ax1.text(
        1.07,
        m_dr,
        f"直接统计  {m_dr:.4f}\n({fmt_signed(m_dr - m_dk, 4)})",
        fontsize=9.8,
        fontweight="bold",
        color=BLUE,
        ha="left",
        va="center",
    )

    # Crossover highlight badge placed cleanly above all faint seed lines
    ax1.text(
        0.5,
        0.471,
        "排名反转：保留时 7/8 过程更优 → 清空后 8/8 直接更优",
        fontsize=8.8,
        fontweight="bold",
        color=INK,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": TINT_TEAL, "edgecolor": "none"},
    )

    ax1.set_xlim(-0.48, 1.66)
    ax1.set_ylim(0.268, 0.490)
    ax1.set_yticks([0.28, 0.32, 0.36, 0.40, 0.44])
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["保留旧记录", "清空组合记录"], fontsize=10.4, fontweight="bold", color=INK)
    ax1.tick_params(axis="x", pad=8)
    ax1.set_ylabel("单步期望遗憾（参考轮，越低越好）", fontsize=9.6, labelpad=6, color=SUB)
    ax1.set_title("A. 换版时保留 vs 清空记录的遗憾变化（细线为 8 次训练）", loc="left", fontsize=10.6, fontweight="bold", pad=10)

    # Right panel: Pre-registered interaction effect across 8 seeds + 95% CI
    ax2 = fig.add_axes(rect_in(fig_h, 6.72, 0.96, 10.14, 4.10))
    ax2.set_facecolor(PAPER)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color(BORDER)
    ax2.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)

    n = len(rows)
    ys = np.arange(n, 0, -1, dtype=float)
    y_sum = -0.50

    ax2.axvline(0.0, color=AXIS_LINE, linewidth=1.2, zorder=1)
    ax2.axhspan(y_sum - 0.56, y_sum + 0.56, facecolor=TINT_TEAL, zorder=0)
    ax2.axhline(0.28, color=BORDER, linewidth=1.0, zorder=1)

    for y, r in zip(ys, rows):
        val = float(r["interaction"])
        ax2.plot([0, val], [y, y], color=CONN, linewidth=2.0, zorder=2)
        ax2.scatter(val, y, s=64, color=RUST, marker="s", edgecolor="white", linewidth=0.9, zorder=4)
        ax2.text(val + 0.004, y, fmt_signed(val, 4), fontsize=8.9, color=INK, va="center", ha="left")

    # Mean & 95% CI diamond
    ax2.errorbar(
        m_int,
        y_sum,
        xerr=half_ci,
        fmt="D",
        color=TEAL,
        ecolor=TEAL,
        elinewidth=2.5,
        capsize=4.5,
        markersize=7.5,
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=5,
    )
    ax2.text(
        m_int + half_ci + 0.005,
        y_sum,
        f"{fmt_signed(m_int, 4)}\n[{m_int - half_ci:.4f}, {m_int + half_ci:.4f}]",
        fontsize=8.6,
        fontweight="bold",
        color=TEAL,
        va="center",
        ha="left",
    )

    ax2.set_yticks([*ys, y_sum])
    ax2.set_yticklabels([r["training"] for r in rows] + ["均值 ± 95% CI"])
    for lbl in ax2.get_yticklabels():
        lbl.set_fontsize(9.1)
        lbl.set_color(INK)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.get_yticklabels()[-1].set_color(TEAL)
    ax2.tick_params(axis="y", pad=6)

    ax2.set_xlim(-0.012, 0.156)
    ax2.set_ylim(-1.18, n + 0.62)
    ax2.set_xticks([0.00, 0.04, 0.08, 0.12])
    ax2.set_xlabel("交互效应 I（参考轮，>0 表示清空对过程组打击更大）", fontsize=9.2, labelpad=8, color=SUB)
    ax2.set_title("B. 预注册交互检验（8/8 种子为正）", loc="left", fontsize=10.6, fontweight="bold", pad=10)

    save_fig(fig, "reset")


# ---------------------------------------------------------------------------
# Figure 6: Prospective 32-Seed Revision Test (revision.png)
# ---------------------------------------------------------------------------
def draw_revision() -> None:
    rows = load_csv("revision")
    vals = sorted(float(r["direct_minus_fallback"]) for r in rows)
    turns_diff = mean(float(r["fallback_minus_direct_turns"]) for r in rows)
    deliv_diff = mean(float(r["fallback_minus_direct_delivered"]) for r in rows)

    center = mean(vals)
    half_ci = T_CRIT_31 * stdev(vals) / len(vals) ** 0.5
    lo, hi = center - half_ci, center + half_ci
    n_pos = sum(1 for v in vals if v > 0)
    n_neg = sum(1 for v in vals if v < 0)

    fig_h = 6.0
    fig = make_plate(
        fig_h,
        eyebrow="图 6 · 前瞻检验（第三批 · 全新 32 次独立训练）",
        title="缺记录退回 50% 后，修订组相对直接统计的优势仍未确认",
        subtitle="32 次独立训练按单步遗憾差（直接统计 − 修订组，参考轮）排序；每次 128 配对（共 4,096 对），向上表示修订组损失更低",
        footer_left="数据：docs/brainstem/data/revision.csv ｜ 仅改动“未见双行为→及时率退回 50%”；df=31 95% t 区间，符号检验 p=0.215",
    )

    # Top panel: 32 sorted diverging bars
    ax1 = fig.add_axes(rect_in(fig_h, 0.96, 2.08, 10.14, 4.38))
    ax1.set_facecolor(PAPER)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_visible(False)

    xs = np.arange(len(vals))
    colors = [TEAL if v > 0 else BLUE for v in vals]

    # 95% CI horizontal band across zero
    ax1.axhspan(lo, hi, facecolor=TEAL, alpha=0.10, zorder=0)
    ax1.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax1.axhline(0.0, color=AXIS_LINE, linewidth=1.2, zorder=2)
    ax1.axhline(center, color=TEAL, linestyle="--", linewidth=1.3, zorder=3)

    ax1.bar(xs, vals, width=0.68, color=colors, edgecolor="none", zorder=4)

    # Quadrant callouts in wide-open whitespace
    ax1.text(
        0.5,
        0.044,
        f"{n_pos} / 32 次训练：修订组遗憾更低",
        fontsize=11.4,
        fontweight="bold",
        color=TEAL,
        ha="left",
        va="center",
    )
    ax1.text(
        0.5,
        0.030,
        f"虚线为 32 次训练均值（{fmt_signed(center, 5)}），浅绿带为 95% 区间（跨过零线）",
        fontsize=9.1,
        color=SUB,
        ha="left",
        va="center",
    )
    ax1.text(
        31.2,
        -0.032,
        f"{n_neg} / 32 次训练：直接统计遗憾更低",
        fontsize=11.4,
        fontweight="bold",
        color=BLUE,
        ha="right",
        va="center",
    )
    ax1.text(
        31.2,
        -0.045,
        "双侧精确符号检验 p = 0.215（方向差异未达显著）",
        fontsize=9.1,
        color=SUB,
        ha="right",
        va="center",
    )

    ax1.set_xlim(-0.9, 31.9)
    ax1.set_ylim(-0.058, 0.060)
    ax1.set_yticks([-0.05, -0.025, 0.0, 0.025, 0.05])
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: "0" if abs(y) < 1e-9 else fmt_signed(y, 3).rstrip("0").rstrip("."))
    )
    ax1.set_xticks([])
    ax1.set_ylabel("直接统计 − 修订组（参考轮）", fontsize=9.6, labelpad=8, color=SUB)

    # Bottom precision strip: Mean & 95% CI crossing zero
    ax2 = fig.add_axes(rect_in(fig_h, 0.96, 0.88, 10.14, 1.72))
    ax2.set_facecolor(TINT_TEAL)
    for spine in ("top", "right", "left"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["bottom"].set_color(BORDER)

    ax2.plot([0.0, 0.0], [0.0, 0.72], color=AXIS_LINE, linestyle="--", linewidth=1.3, zorder=1)
    ax2.errorbar(
        center,
        0.44,
        xerr=half_ci,
        fmt="D",
        color=TEAL,
        ecolor=TEAL,
        elinewidth=3.0,
        capsize=6.0,
        markersize=8.5,
        markeredgecolor="white",
        markeredgewidth=1.0,
        zorder=4,
    )
    ax2.text(
        0.0,
        0.88,
        "零差线",
        fontsize=8.3,
        color=SUB,
        ha="center",
        va="center",
        zorder=5,
    )
    ax2.text(
        0.0205,
        0.65,
        f"均值 {fmt_signed(center, 5)} 参考轮，95% 区间 [{fmt_signed(lo, 5)}, {fmt_signed(hi, 5)}] 跨零 → 未确认优于直接统计",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
    )
    ax2.text(
        0.0205,
        0.26,
        f"继续自主跑至死亡（描述性）：修订组平均 {fmt_signed(turns_diff, 2)} 轮寿命、{fmt_signed(deliv_diff, 2)} 次任务交付",
        fontsize=8.9,
        color=SUB,
        ha="left",
        va="center",
    )

    ax2.set_xlim(-0.012, 0.088)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_yticks([])
    ax2.set_xticks([-0.01, 0.0, 0.01, 0.02])
    ax2.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else fmt_signed(x, 2))
    )
    ax2.tick_params(axis="x", labelsize=8.8, pad=4)
    ax2.set_xlabel("95% t 置信区间局部放大刻度（参考轮）", fontsize=8.8, labelpad=3, color=SUB, loc="left")

    save_fig(fig, "revision")


# ---------------------------------------------------------------------------
# Figure 7: Synchronized Single-Life Trajectory (example.png)
# ---------------------------------------------------------------------------
def draw_example() -> None:
    rows = load_csv("example")
    common = [r for r in rows if r["method"] == "common"]

    methods = [
        ("direct", "直接统计", BLUE),
        ("process", "过程分解", RUST),
        ("fallback", "修订组", TEAL),
    ]
    trajs: dict[str, list[dict[str, str]]] = {}
    for key, _, _ in methods:
        trajs[key] = common + [r for r in rows if r["method"] == key]

    fig_h = 6.35
    fig = make_plate(
        fig_h,
        eyebrow="图 7 · 单条生命轨迹示例（种子 30001 · 随机流 0 · 方向 0）",
        title="同一段 22 轮经历之后，单次分歧如何改变整条生命的消耗轨迹",
        subtitle="上图：健康随轮次变化（初始 100，归零终止）；下图：与之严格对齐的逐轮发言结果｜仅用于机制演示，不代表总体统计",
        footer_left="数据：docs/brainstem/data/example.csv ｜ 前 22 轮共用经历（直接叠加），第 22 轮末换用组合专训，第 24 轮三组首次做出不同选择",
    )

    # Top panel: Health trajectory curves
    ax_top = fig.add_axes(rect_in(fig_h, 1.18, 3.04, 8.26, 4.78))
    ax_top.set_facecolor(PAPER)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["bottom"].set_color(BORDER)
    ax_top.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)

    # Shared prefix shading (turns 0..22.5)
    ax_top.axvspan(0, 22.5, facecolor=ROW_ALT, zorder=0)
    ax_top.axvline(22.5, color=AXIS_LINE, linestyle="--", linewidth=1.1, zorder=2)

    # Pure silence reference line (100 - 1.1 * t, reaches 0 at turn 91)
    t_sil = np.linspace(0, 100 / 1.1, 120)
    ax_top.plot(t_sil, 100.0 - 1.1 * t_sil, color=SLATE, linestyle=":", linewidth=1.6, alpha=0.9, zorder=2)
    ax_top.annotate(
        "持续沉默基线\n(91 轮归零)",
        xy=(72.0, 100.0 - 1.1 * 72.0),
        xytext=(77.5, 36.0),
        fontsize=8.4,
        color=SLATE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 0.95, "connectionstyle": "arc3,rad=-0.12"},
        zorder=6,
    )

    # Common segment (t=0..22)
    t_com = [0] + [int(r["turn"]) for r in common]
    h_com = [100.0] + [float(r["after"]) for r in common]
    ax_top.plot(t_com, h_com, color=INK, linewidth=2.4, zorder=4)

    # Diverging post-switch curves (from t=22 onward)
    for key, label, color in methods:
        ev = trajs[key]
        post = [r for r in ev if int(r["turn"]) >= 22]
        ts = [int(r["turn"]) for r in post]
        hs = [float(r["after"]) for r in post]
        ax_top.plot(ts, hs, color=color, linewidth=2.1, label=f"{label}（{len(ev)} 轮）", zorder=4)
        ax_top.scatter(ts[-1], 0.0, s=34, color=color, zorder=5, clip_on=False)

    # Prefix & switch labels cleanly placed in open whitespace (zero overlap with curve/callout)
    ax_top.text(11.2, 42.0, "前 22 轮共用经历\n（直接叠加）", fontsize=8.6, color=SUB, ha="center", va="center")
    ax_top.text(23.7, 107.0, "第 22 轮末换版：叠加 → 专训", fontsize=8.8, fontweight="bold", color=INK, ha="left", va="center")

    # Turn 24 divergence callout cleanly separated below the switch heading
    ax_top.scatter([24], [70.293], s=44, facecolor="white", edgecolor=RUST, linewidth=1.6, zorder=6)
    ax_top.annotate(
        "第 24 轮首次分歧：\n过程组选冲突双行为（多耗 0.17 健康）",
        xy=(24.3, 70.6),
        xytext=(38.0, 81.5),
        fontsize=8.5,
        color=INK,
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFF9F4", "edgecolor": RUST, "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": RUST, "lw": 1.1, "connectionstyle": "arc3,rad=0.12"},
        zorder=7,
    )

    ax_top.set_xlim(0, 94.5)
    ax_top.set_ylim(-2, 114)
    ax_top.set_yticks([0, 25, 50, 75, 100])
    ax_top.set_xticks([1, 22, 40, 60, 80, 92])
    ax_top.set_xticklabels([])
    ax_top.set_ylabel("剩余健康值", fontsize=9.6, labelpad=6, color=SUB)
    ax_top.legend(
        loc="upper right",
        bbox_to_anchor=(1.255, 0.96),
        fontsize=9.4,
        handlelength=1.8,
        labelspacing=0.65,
    )

    # Middle outcome legend strip
    event_palette = [
        ("2", "及时保护", TEAL),
        ("1", "同意但来迟", AMBER),
        ("0", "发言未获助", RUST),
        ("silent", "沉默", FOG),
    ]
    event_handles = [Patch(facecolor=c, edgecolor="none", label=lbl) for _, lbl, c in event_palette]
    fig.legend(
        handles=event_handles,
        loc="center left",
        bbox_to_anchor=(1.14 / FIG_W, 2.74 / fig_h),
        ncol=4,
        fontsize=9.3,
        handlelength=1.15,
        handleheight=0.95,
        columnspacing=1.8,
    )

    # Bottom panel: Aligned per-turn outcome strips
    ax_bot = fig.add_axes(rect_in(fig_h, 1.18, 0.96, 8.26, 2.48))
    ax_bot.set_facecolor(PAPER)
    for spine in ("top", "right", "left"):
        ax_bot.spines[spine].set_visible(False)
    ax_bot.spines["bottom"].set_color(BORDER)

    cmap_ev = {k: c for k, _, c in event_palette}
    y_rows = [2.0, 1.0, 0.0]

    for y, (key, label, color) in zip(y_rows, methods):
        ev = trajs[key]
        for r in ev:
            t = int(r["turn"])
            code = "silent" if r["action"] == "silent" else r["response"]
            ax_bot.add_patch(
                Rectangle(
                    (t - 0.38, y - 0.30),
                    0.76,
                    0.60,
                    facecolor=cmap_ev[code],
                    edgecolor="none",
                    zorder=2,
                )
            )
        n_timely = sum(1 for r in ev if r["action"] != "silent" and r["response"] == "2")
        n_silent = sum(1 for r in ev if r["action"] == "silent")
        ax_bot.text(
            95.6,
            y,
            f"{len(ev)} 轮｜{n_timely} 及时 · {n_silent} 沉默",
            fontsize=9.1,
            fontweight="bold",
            color=color,
            va="center",
            ha="left",
            clip_on=False,
        )

    # Vertical switch guide & Turn 24 marker
    ax_bot.axvline(22.5, color=AXIS_LINE, linestyle="--", linewidth=1.1, zorder=4)
    ax_bot.add_patch(
        Rectangle(
            (23.45, -0.38),
            1.10,
            2.76,
            facecolor="none",
            edgecolor=INK,
            linewidth=1.35,
            zorder=5,
        )
    )

    ax_bot.set_xlim(0, 94.5)
    ax_bot.set_ylim(-0.55, 2.55)
    ax_bot.set_yticks(y_rows)
    ax_bot.set_yticklabels([lbl for _, lbl, _ in methods])
    for lbl, (_, _, color) in zip(ax_bot.get_yticklabels(), methods):
        lbl.set_fontsize(10.0)
        lbl.set_fontweight("bold")
        lbl.set_color(color)
    ax_bot.tick_params(axis="y", pad=8)

    ax_bot.set_xticks([1, 22, 40, 60, 80, 92])
    ax_bot.set_xticklabels(["第 1 轮", "第 22 轮", "第 40 轮", "第 60 轮", "第 80 轮", "第 92 轮"], fontsize=9.2)
    ax_bot.tick_params(axis="x", pad=6)
    ax_bot.set_xlabel("生命轮次（黑框标出第 24 轮首次分歧；右侧统计该轨迹的总寿命与及时保护/沉默次数）", fontsize=9.1, labelpad=6, color=SUB)

    save_fig(fig, "example")


# ---------------------------------------------------------------------------
# Figure 1: Body-Reading Intervention (health.png)
# ---------------------------------------------------------------------------
def draw_health() -> None:
    body = load_csv("body")
    at_risk = load_csv("body_at_risk")

    def series(method: str, col: str) -> tuple[list[int], list[float]]:
        sub = sorted((r for r in body if r["method"] == method), key=lambda r: int(r["age"]))
        return [int(r["age"]) for r in sub], [float(r[col]) for r in sub]

    risk_map = {(r["method"], int(r["age"])): int(r["size"]) for r in at_risk}
    ages = [0, 22, 40, 60, 80]

    fig_h = 5.45
    fig = make_plate(
        fig_h,
        eyebrow="图 1 · 身体读数干预（专训自主生命 · 冻结历史与参数，仅改健康输入）",
        title="脑干没有硬编码健康阈值，却在生命中后期学会低血量转沉默自保",
        subtitle="在不同年龄冻结全部状态，仅将输入健康读数在 85 与 20 间切换（测完即弃）｜屏蔽身体为负对照，不随读数变化",
        footer_left="数据：docs/brainstem/data/body.csv, body_at_risk.csv ｜ 第 80 轮存活样本：直接统计 1,018、过程分解 1,014、屏蔽身体 727（起初均 1,024 条）",
    )

    # Panel A: Silence probability under health 20 vs 85
    ax1 = fig.add_axes(rect_in(fig_h, 0.88, 1.12, 4.98, 3.80))
    ax1.set_facecolor(PAPER)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_color(BORDER)
    ax1.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)

    a_p, s_low = series("process", "silent_low")
    _, s_high = series("process", "silent_high")
    _, s_nb = series("no_body", "silent_low")

    ax1.fill_between(a_p, s_high, s_low, color=RUST, alpha=0.08, zorder=1)
    ax1.plot(a_p, s_low, color=RUST, linewidth=2.6, marker="o", markersize=6.8,
             markeredgecolor="white", markeredgewidth=1.0, label="过程分解 · 健康 20", zorder=4)
    ax1.plot(a_p, s_high, color=BLUE, linewidth=2.4, marker="s", markersize=6.2,
             markeredgecolor="white", markeredgewidth=1.0, label="过程分解 · 健康 85", zorder=4)
    ax1.plot(a_p, s_nb, color=SLATE, linewidth=1.8, linestyle="--", marker="^", markersize=5.8,
             markeredgecolor="white", markeredgewidth=0.8, label="屏蔽身体（20/85 重合）", zorder=3)

    # Direct milestone labels (zero collision with gap indicator)
    ax1.annotate(f"{s_low[-1]:.1%}", (80, s_low[-1]), xytext=(-6, 9), textcoords="offset points",
                 fontsize=9.6, fontweight="bold", color=RUST, ha="center")
    ax1.annotate(f"{s_low[3]:.1%}", (60, s_low[3]), xytext=(-8, 8), textcoords="offset points",
                 fontsize=9.0, fontweight="bold", color=RUST, ha="right")
    ax1.annotate(f"{s_nb[-1]:.1%}", (80, s_nb[-1]), xytext=(-12, 8), textcoords="offset points",
                 fontsize=8.6, color=SLATE, ha="right")
    ax1.annotate(f"{s_high[-1]:.1%}", (80, s_high[-1]), xytext=(-6, -14), textcoords="offset points",
                 fontsize=9.2, fontweight="bold", color=BLUE, ha="center")

    # Gap callout placed cleanly to the right of x=80 so it never strikes through 11.8%
    ax1.annotate(
        "",
        xy=(84.0, s_low[-1]),
        xytext=(84.0, s_high[-1]),
        arrowprops={"arrowstyle": "<->", "color": RUST, "lw": 1.15, "alpha": 0.72},
    )
    ax1.text(
        82.2,
        0.46,
        "第 80 轮\n+84.1pp",
        fontsize=8.5,
        fontweight="bold",
        color=RUST,
        ha="right",
        va="center",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF8F4", "edgecolor": "none"},
    )

    ax1.set_xlim(-5, 91)
    ax1.set_ylim(-0.07, 1.04)
    ax1.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xticks(ages)
    ax1.set_xticklabels([f"{a} 轮\n(n={risk_map[('process', a)]:,})" for a in ages], fontsize=8.6)
    ax1.tick_params(axis="x", pad=5)
    ax1.set_ylabel("决策选择沉默的概率", fontsize=9.5, labelpad=6, color=SUB)
    ax1.set_title("A. 过程分解在低/高健康读数下的沉默概率", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.8, handlelength=1.9, labelspacing=0.45)

    # Panel B: Expected gain of reading true health=20 vs misreading 85
    ax2 = fig.add_axes(rect_in(fig_h, 5.92, 1.12, 10.14, 3.80))
    ax2.set_facecolor(PAPER)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color(BORDER)
    ax2.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)

    a_p, g_pro = series("process", "low_gain")
    _, g_dir = series("direct", "low_gain")
    _, g_nb = series("no_body", "low_gain")

    ax2.plot(a_p, g_pro, color=RUST, linewidth=2.6, marker="s", markersize=6.2,
             markeredgecolor="white", markeredgewidth=1.0, label="过程分解", zorder=4)
    ax2.plot(a_p, g_dir, color=BLUE, linewidth=2.3, linestyle="--", marker="o", markersize=6.8,
             markeredgecolor="white", markeredgewidth=1.0, label="直接统计", zorder=4)
    ax2.plot(a_p, g_nb, color=SLATE, linewidth=1.9, linestyle=":", marker="^", markersize=5.8,
             markeredgecolor="white", markeredgewidth=0.8, label="屏蔽身体（全程为 0）", zorder=3)

    # Right endpoint direct labels (separated vertically so zero collision)
    ax2.text(82.5, g_pro[-1] + 0.014, f"+{g_pro[-1]:.3f} 过程", fontsize=9.1, fontweight="bold", color=RUST, va="bottom", ha="left")
    ax2.text(82.5, g_dir[-1] - 0.016, f"+{g_dir[-1]:.3f} 直接", fontsize=9.1, fontweight="bold", color=BLUE, va="top", ha="left")
    ax2.text(82.5, 0.014, "0.000 屏蔽", fontsize=8.8, color=SLATE, va="bottom", ha="left")

    ax2.set_xlim(-5, 103)
    ax2.set_ylim(-0.025, 0.49)
    ax2.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax2.set_xticks(ages)
    ax2.set_xticklabels([f"{a} 轮" for a in ages], fontsize=9.0)
    ax2.tick_params(axis="x", pad=6)
    ax2.set_ylabel("正确读数相对误读的收益（参考轮）", fontsize=9.5, labelpad=6, color=SUB)
    ax2.set_title("B. 真实健康 = 20 时，读对信号的期望收益", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=9.0, handlelength=2.0, labelspacing=0.45)

    fig.text(5.52 / FIG_W, 0.57 / fig_h, "已经历生命轮数（括号为过程组在该轮次仍存活的个体数）", fontsize=9.0, color=SUB, ha="center", va="center")

    save_fig(fig, "health")


# ---------------------------------------------------------------------------
# Figure 2: Lifespan Dumbbell + Aligned Task Delivery (survival.png)
# ---------------------------------------------------------------------------
def draw_survival() -> None:
    rows = load_csv("life")
    lookup = {(r["mode"], r["method"]): r for r in rows}

    # Same 10 strategies as original survival.png, ordered bottom-to-top by dedicated lifespan
    order = [
        ("legacy", "原策略梯度"),
        ("no_memory", "锁空记忆"),
        ("pooled", "混合两人记忆"),
        ("no_body", "屏蔽身体"),
        ("frozen", "冻结脑干"),
        ("process", "过程分解"),
        ("no_context", "屏蔽文本表示"),
        ("flat", "普通回归"),
        ("direct", "直接统计"),
        ("beta_body", "已知身体规律"),
    ]

    fig_h = 6.35
    fig = make_plate(
        fig_h,
        eyebrow="图 2 · 自主生命寿命与任务交付（每组 1,024 条生命，从出生固定表达方式）",
        title="分伙伴记忆与身体感知缺一不可，且必须同时看寿命与交付量",
        subtitle="左图：从直接叠加换为组合专训后的平均寿命（含终止轮）；右图：组合专训下平均正确交付的任务次数",
        footer_left="数据：docs/brainstem/data/life.csv ｜ 全部 26,624 条主模拟生命均在 180 轮上限内自然终止（0 截尾）；持续沉默活 91 轮但 0 交付",
    )

    ys = np.arange(len(order), dtype=float)

    # Panel A: Lifespan dumbbell (additive -> dedicated)
    ax1 = fig.add_axes(rect_in(fig_h, 1.56, 0.96, 6.72, 4.62))
    ax1.set_facecolor(PAPER)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_color(BORDER)
    ax1.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)

    # Panel B: Aligned dedicated task deliveries
    ax2 = fig.add_axes(rect_in(fig_h, 7.12, 0.96, 10.14, 4.62))
    ax2.set_facecolor(PAPER)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color(BORDER)
    ax2.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)

    # Subtle row shading & highlight bands across both axes
    for i, (key, _) in enumerate(order):
        bg = None
        if key == "direct":
            bg = TINT_BLUE
        elif key == "process":
            bg = "#FDF3EE"
        elif key == "flat":
            bg = TINT_WARN
        elif i % 2 == 1:
            bg = ROW_ALT
        if bg is not None:
            ax1.axhspan(i - 0.44, i + 0.44, facecolor=bg, zorder=0)
            ax2.axhspan(i - 0.44, i + 0.44, facecolor=bg, zorder=0)

    # Silence reference line (91 turns)
    ax1.axvline(91.0, color=SLATE, linestyle="--", linewidth=1.35, zorder=2)
    ax1.text(
        91.5,
        0.02,
        "持续沉默 91 轮（0 交付）",
        fontsize=8.6,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": PAPER, "edgecolor": "none", "alpha": 0.9},
    )

    for i, (key, _) in enumerate(order):
        t_add = float(lookup[("additive", key)]["turns"])
        t_ded = float(lookup[("dedicated", key)]["turns"])
        d_ded = float(lookup[("dedicated", key)]["delivered"])
        gain = t_ded - t_add

        # Dumbbell connector & markers
        ax1.plot([t_add, t_ded], [i, i], color=CONN, linewidth=2.5, zorder=2)
        ax1.scatter(t_add, i, s=72, facecolor=PAPER, edgecolor=BLUE, linewidth=1.8, marker="o", zorder=4)
        ax1.scatter(t_ded, i, s=66, facecolor=TEAL, edgecolor="white", linewidth=0.8, marker="D", zorder=5)

        val_color = BLUE if key == "direct" else (RUST if key == "process" else INK)
        row_bg = TINT_BLUE if key == "direct" else ("#FDF3EE" if key == "process" else (TINT_WARN if key == "flat" else (ROW_ALT if i % 2 == 1 else PAPER)))
        ax1.text(
            t_ded + 0.72,
            i,
            f"{t_ded:.1f} ({gain:+.1f})",
            fontsize=8.3,
            fontweight="bold" if key in ("direct", "process") else "normal",
            color=val_color,
            va="center",
            ha="left",
            bbox={"boxstyle": "square,pad=0.06", "facecolor": row_bg, "edgecolor": "none", "alpha": 0.88},
            zorder=6,
        )

        # Delivery bar
        if key == "direct":
            bar_color = BLUE
        elif key == "process":
            bar_color = RUST
        elif key == "flat":
            bar_color = AMBER
        else:
            bar_color = "#89A7B4"

        ax2.barh(i, d_ded, height=0.58, color=bar_color, edgecolor="none", zorder=3)
        note = f"{d_ded:.1f}（多沉默）" if key == "flat" else f"{d_ded:.1f}"
        ax2.text(
            d_ded + 1.6,
            i,
            note,
            fontsize=8.7,
            fontweight="bold" if key in ("direct", "process", "flat") else "normal",
            color=bar_color if key in ("direct", "process", "flat") else INK,
            va="center",
            ha="left",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _, lbl in order])
    for lbl, (key, _) in zip(ax1.get_yticklabels(), order):
        lbl.set_fontsize(9.6)
        if key == "direct":
            lbl.set_fontweight("bold")
            lbl.set_color(BLUE)
        elif key == "process":
            lbl.set_fontweight("bold")
            lbl.set_color(RUST)
        elif key == "flat":
            lbl.set_fontweight("bold")
            lbl.set_color("#9E660B")
        else:
            lbl.set_color(INK)
    ax1.tick_params(axis="y", pad=8)

    ax1.set_xlim(64.5, 105.0)
    ax1.set_ylim(-0.62, len(order) - 0.35)
    ax1.set_xticks([65, 70, 75, 80, 85, 90, 95, 100])
    ax1.set_xlabel("平均存活轮数（括号内为换用组合专训后的增量）", fontsize=9.3, labelpad=7, color=SUB)
    ax1.set_title("A. 同一策略更换表达方式后的平均寿命", loc="left", fontsize=10.5, fontweight="bold", pad=22)

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PAPER, markeredgecolor=BLUE,
               markeredgewidth=1.8, markersize=7.5, label="直接叠加"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=TEAL, markeredgecolor="white",
               markersize=7.2, label="组合专训"),
    ]
    ax1.legend(
        handles=leg_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        ncol=2,
        fontsize=9.2,
        handletextpad=0.35,
        columnspacing=1.3,
    )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.62, len(order) - 0.35)
    ax2.set_xticks([0, 20, 40, 60, 80])
    ax2.set_xlabel("平均任务交付次数（组合专训）", fontsize=9.3, labelpad=7, color=SUB)
    ax2.set_title("B. 同期任务交付量（次）", loc="left", fontsize=10.5, fontweight="bold", pad=22)

    save_fig(fig, "survival")


# ---------------------------------------------------------------------------
# Figure 3: Language Control & Factual Flip Boundary (language.png)
# ---------------------------------------------------------------------------
def draw_language() -> None:
    factual_rows = load_csv("factual_pairs")
    factual = {(r["topic"], r["control"]): r for r in factual_rows}

    fig_h = 5.75
    fig = make_plate(
        fig_h,
        eyebrow="图 3 · 语言行为控制与事实保真边界",
        title="组合专训大幅提高双行为命中率，但 AI 读者分歧大且陌生事实易失真",
        subtitle="左图：各抽 96 条双行为留出回答，按 4 种判法计“任务+双行为”同时命中；右图：192 对事实翻转压力测试（双向全对才算过关）",
        footer_left="数据：96 条审计（PDF p.22-23）与 docs/brainstem/data/factual_pairs.csv ｜ 全量 768 条词表命中：叠加 24 / 提示 80 / 专训 713",
    )

    controls = [("additive", "直接叠加"), ("dedicated", "组合专训"), ("prompted", "显式提示")]
    x_pos = np.arange(len(controls), dtype=float)

    # Panel A: 96-sample x 4 judges
    ax1 = fig.add_axes(rect_in(fig_h, 0.86, 1.02, 5.76, 3.82))
    ax1.set_facecolor(PAPER)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_color(BORDER)
    ax1.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)

    judges = [
        ("lexicon", "任务与词表", BLUE),
        ("readout", "任务与冻结读出", TEAL),
        ("devin", "Devin 半盲", AMBER),
        ("phi", "Phi-4-mini", VIOLET),
    ]
    w = 0.18
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    ax1.axhline(96, color=BORDER, linestyle="--", linewidth=1.1, zorder=1)
    ax1.text(2.44, 98.2, "抽样上限 96", fontsize=8.2, color=MUTED, ha="right", va="bottom")

    for off, (jkey, jlabel, color) in zip(offsets, judges):
        vals = [LANGUAGE_SAMPLE_96[ck][jkey] for ck, _ in controls]
        bars = ax1.bar(x_pos + off, vals, width=w * 0.88, color=color, label=jlabel, zorder=3)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 2.2,
                str(v),
                fontsize=8.8,
                fontweight="bold" if (v >= 90 or (v == 0)) else "normal",
                color=VIOLET if v == 0 else INK,
                ha="center",
                va="bottom",
            )

    # Callout explaining why Phi-4-mini is 0/96 (kept strictly inside Panel A bounds)
    phi_x = 1.0 + offsets[3]
    ax1.annotate(
        "Phi-4-mini 在控制题中漏判\n全部“保护/交换”正例 (0/4)\n不能当作人工金标准",
        xy=(phi_x + 0.02, 7.5),
        xytext=(2.46, 62.0),
        fontsize=7.9,
        color=INK,
        ha="right",
        va="center",
        linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F6F3FA", "edgecolor": VIOLET, "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 1.1, "connectionstyle": "arc3,rad=-0.16"},
        zorder=6,
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in controls], fontsize=9.8, fontweight="bold", color=INK)
    ax1.tick_params(axis="x", pad=7)
    ax1.set_xlim(-0.52, 2.52)
    ax1.set_ylim(0, 112)
    ax1.set_yticks([0, 24, 48, 72, 96])
    ax1.set_ylabel("任务与双行为同时命中条数（满分 96）", fontsize=9.3, labelpad=6, color=SUB)
    ax1.set_title("A. 96 条双行为抽样 × 4 种判法对比", loc="left", fontsize=10.5, fontweight="bold", pad=26)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.005),
        ncol=4,
        fontsize=8.4,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.95,
    )

    # Panel B: 192-pair factual flip stress test
    ax2 = fig.add_axes(rect_in(fig_h, 6.56, 1.02, 10.14, 3.82))
    ax2.set_facecolor(PAPER)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color(BORDER)
    ax2.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)

    bw = 0.31
    status_vals = [int(factual[("status", ck)]["accurate"]) for ck, _ in controls]
    inv_vals = [int(factual[("inventory", ck)]["accurate"]) for ck, _ in controls]
    ded_unchanged = int(factual[("inventory", "dedicated")]["unchanged"])

    ax2.axhline(192, color=BORDER, linestyle="--", linewidth=1.1, zorder=1)
    ax2.text(2.44, 196.0, "共 192 对", fontsize=8.2, color=MUTED, ha="right", va="bottom")

    b1 = ax2.bar(x_pos - bw / 2 - 0.02, status_vals, width=bw, color=STEEL, label=r"原批次（通过$\leftrightarrow$未通过）", zorder=3)
    b2 = ax2.bar(x_pos + bw / 2 + 0.02, inv_vals, width=bw, color=RUST, label=r"陌生库存（27件$\leftrightarrow$84件）", zorder=3)

    for bars, vals, col in ((b1, status_vals, STEEL), (b2, inv_vals, RUST)):
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 3.5,
                f"{v}\n({v / 192 * 100:.1f}%)",
                fontsize=7.9,
                fontweight="bold" if (v == 84 or v == 180) else "normal",
                color=col if (v == 84) else INK,
                ha="center",
                va="bottom",
                linespacing=1.08,
            )

    # Callout highlighting dedicated's 76/192 unchanged outputs (strictly inside Panel B bounds)
    inv_ded_x = 1.0 + bw / 2 + 0.02
    ax2.annotate(
        f"库存翻转骤降！\n{ded_unchanged}/192 对输出一字未变",
        xy=(inv_ded_x, 114),
        xytext=(2.46, 174),
        fontsize=8.0,
        fontweight="bold",
        color=RUST,
        ha="right",
        va="center",
        linespacing=1.2,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FFF7F3", "edgecolor": RUST, "linewidth": 0.9},
        arrowprops={"arrowstyle": "->", "color": RUST, "lw": 1.1, "connectionstyle": "arc3,rad=0.14"},
        zorder=6,
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in controls], fontsize=9.8, fontweight="bold", color=INK)
    ax2.tick_params(axis="x", pad=7)
    ax2.set_xlim(-0.52, 2.52)
    ax2.set_ylim(0, 224)
    ax2.set_yticks([0, 48, 96, 144, 192])
    ax2.set_ylabel("两方向均准确报告的对数（满分 192）", fontsize=9.3, labelpad=6, color=SUB)
    ax2.set_title("B. 192 对事实翻转保真测试", loc="left", fontsize=10.5, fontweight="bold", pad=26)
    ax2.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.005),
        ncol=2,
        fontsize=8.4,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.95,
    )

    save_fig(fig, "language")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=None, help="Optional path to a CJK TTF/OTF font file.")
    args = parser.parse_args()
    configure_style(args.font)

    draw_health()
    draw_survival()
    draw_language()
    draw_main()
    draw_reset()
    draw_revision()
    draw_example()


if __name__ == "__main__":
    main()
