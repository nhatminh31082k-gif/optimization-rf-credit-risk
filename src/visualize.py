"""Publication-quality visualization suite (300 DPI) saved to figures/."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import FIGURES_DIR, MAX_FPR, MAX_LATENCY_MS

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

COLOR_BASE = "#475569"
COLOR_RS = "#2563EB"
COLOR_TPE = "#DC2626"
COLOR_FEASIBLE = "#10B981"


def _compute_pareto_frontier(df_feasible: pd.DataFrame) -> pd.DataFrame:
    """Return non-dominated feasible points (minimize latency, maximize F2)."""
    if df_feasible.empty:
        return df_feasible
    sorted_df = df_feasible.sort_values(by=["latency_ms", "f2_cv"], ascending=[True, False])
    pareto_rows = []
    best_f2 = -np.inf
    for _, row in sorted_df.iterrows():
        if row["f2_cv"] > best_f2:
            pareto_rows.append(row)
            best_f2 = row["f2_cv"]
    return pd.DataFrame(pareto_rows)


def plot_convergence(
    df_rs: pd.DataFrame,
    df_tpe: pd.DataFrame,
    baseline_cv: dict[str, Any],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """01_convergence_plot.png: Best-so-far penalized objective & feasible F2-score."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "01_convergence_plot.png"

    trials_rs = df_rs["trial_number"].to_numpy() + 1
    trials_tpe = df_tpe["trial_number"].to_numpy() + 1

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panel A: Penalized Objective (minimization)
    ax = axes[0]
    ax.plot(
        trials_rs,
        df_rs["best_so_far_obj"],
        color=COLOR_RS,
        marker="o",
        markersize=4,
        linewidth=2.0,
        label="Random Search",
    )
    ax.plot(
        trials_tpe,
        df_tpe["best_so_far_obj"],
        color=COLOR_TPE,
        marker="s",
        markersize=4,
        linewidth=2.2,
        label="Optuna TPE (Multivariate)",
    )
    ax.axhline(
        baseline_cv["penalized_obj"],
        color=COLOR_BASE,
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline RF ({baseline_cv['penalized_obj']:.3f}, Infeasible)",
    )
    ax.set_title("Hội tụ Hàm mục tiêu Phạt $F_{\\mathrm{penalized}}(x)$ ($\\downarrow$)")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best-so-far $F_{\\mathrm{penalized}}$")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Panel B: Best-so-far Feasible F2-score (maximization)
    ax = axes[1]
    ax.plot(
        trials_rs,
        df_rs["best_so_far_feasible_f2"],
        color=COLOR_RS,
        marker="o",
        markersize=4,
        linewidth=2.0,
        label=f"Random Search (Best={df_rs['best_so_far_feasible_f2'].max():.4f})",
    )
    ax.plot(
        trials_tpe,
        df_tpe["best_so_far_feasible_f2"],
        color=COLOR_TPE,
        marker="s",
        markersize=4,
        linewidth=2.2,
        label=f"Optuna TPE (Best={df_tpe['best_so_far_feasible_f2'].max():.4f})",
    )
    ax.axhline(
        baseline_cv["f2_cv"],
        color=COLOR_BASE,
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline RF (F2={baseline_cv['f2_cv']:.4f}, Latency={baseline_cv['latency_ms']:.1f}ms)",
    )
    ax.set_title("Hội tụ $F_2$-score Khả thi ($\\uparrow$)")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Best-so-far Feasible $F_{2,\\mathrm{CV}}$")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle(
        "So sánh Tốc độ Hội tụ qua 40 Trials: Random Search vs Optuna Multivariate TPE",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pareto_f2_latency(
    df_rs: pd.DataFrame,
    df_tpe: pd.DataFrame,
    baseline_cv: dict[str, Any],
    best_tpe: dict[str, Any],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """02_pareto_f2_latency.png: F2-score vs Inference Latency scatter & Pareto frontier."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "02_pareto_f2_latency.png"

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=300)

    df_all = pd.concat([df_rs, df_tpe], ignore_index=True)
    x_min = min(df_all["latency_ms"].min(), baseline_cv["latency_ms"]) - 1.5
    x_max = max(df_all["latency_ms"].max(), baseline_cv["latency_ms"]) + 2.0

    ax.axvspan(x_min, MAX_LATENCY_MS, color=COLOR_FEASIBLE, alpha=0.06, label="Vùng đạt Độ trễ ($T_{\\mathrm{inf}} \\leq 20.0$ ms)")
    ax.axvspan(MAX_LATENCY_MS, x_max, color="#EF4444", alpha=0.06, label="Vùng vi phạm Độ trễ ($T_{\\mathrm{inf}} > 20.0$ ms)")
    ax.axvline(MAX_LATENCY_MS, color="#B91C1C", linestyle="--", linewidth=1.8)

    for df_m, color, name in [
        (df_rs, COLOR_RS, "Random Search"),
        (df_tpe, COLOR_TPE, "Optuna TPE"),
    ]:
        feas = df_m[df_m["is_feasible"]]
        infeas = df_m[~df_m["is_feasible"]]
        ax.scatter(
            feas["latency_ms"],
            feas["f2_cv"],
            c=color,
            marker="o",
            s=58,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.7,
            label=f"{name} - Khả thi ({len(feas)})",
            zorder=3,
        )
        ax.scatter(
            infeas["latency_ms"],
            infeas["f2_cv"],
            c=color,
            marker="X",
            s=52,
            alpha=0.45,
            label=f"{name} - Vi phạm ({len(infeas)})",
            zorder=2,
        )

    # Pareto frontier across all feasible trials
    pareto_df = _compute_pareto_frontier(df_all[df_all["is_feasible"]])
    if not pareto_df.empty:
        ax.plot(
            pareto_df["latency_ms"],
            pareto_df["f2_cv"],
            color="#111827",
            linestyle="-.",
            linewidth=1.8,
            marker="d",
            markersize=5,
            label="Biên Pareto Khả thi",
            zorder=4,
        )

    # Highlight Baseline & Best Optuna TPE
    ax.scatter(
        [baseline_cv["latency_ms"]],
        [baseline_cv["f2_cv"]],
        c=COLOR_BASE,
        marker="D",
        s=120,
        edgecolors="black",
        linewidth=1.2,
        label=f"Baseline RF ($F_2$={baseline_cv['f2_cv']:.3f}, {baseline_cv['latency_ms']:.1f}ms)",
        zorder=5,
    )
    ax.scatter(
        [best_tpe["latency_ms"]],
        [best_tpe["f2_cv"]],
        c="#F59E0B",
        marker="*",
        s=280,
        edgecolors="black",
        linewidth=1.1,
        label=f"Best Optuna TPE ($F_2$={best_tpe['f2_cv']:.3f}, {best_tpe['latency_ms']:.1f}ms)",
        zorder=6,
    )

    annot_x = max(x_min + 0.6, best_tpe["latency_ms"] - 4.0)
    annot_y = best_tpe["f2_cv"] - 0.06
    ax.annotate(
        f"Best Optuna TPE\n$F_2$={best_tpe['f2_cv']:.4f}\n$T_{{inf}}$={best_tpe['latency_ms']:.2f} ms\nFPR={best_tpe['fpr_cv']:.3f}",
        xy=(best_tpe["latency_ms"], best_tpe["f2_cv"]),
        xytext=(annot_x, annot_y),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.2),
        zorder=7,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_title("Đánh đổi Hiệu năng ($F_2$) và Độ trễ Suy luận ($T_{\\mathrm{inf}}$) cùng Biên Pareto", pad=12)
    ax.set_xlabel("Độ trễ suy luận $T_{\\mathrm{inf}}$ cho 6.000 khách hàng (ms)")
    ax.set_ylabel("3-Fold CV $F_2$-score")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.3, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_threshold_cost_sensitivity(
    df_sens: pd.DataFrame,
    optimal_threshold: float,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """03_threshold_cost_sensitivity.png: Threshold tau vs F2, FPR, and Financial Cost."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "03_threshold_cost_sensitivity.png"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 7.6), dpi=300, sharex=True)

    taus = df_sens["threshold"]
    feasible_mask = df_sens["fpr"] <= MAX_FPR
    if feasible_mask.any():
        tau_min_feas = taus[feasible_mask].min()
        ax1.axvspan(tau_min_feas, 0.90, color=COLOR_FEASIBLE, alpha=0.08, label="Vùng ngưỡng thỏa mãn FPR $\\leq 0.22$")
        ax2.axvspan(tau_min_feas, 0.90, color=COLOR_FEASIBLE, alpha=0.08)

    # Top subplot: F2 & FPR
    l1 = ax1.plot(taus, df_sens["f2"], color="#0284C7", linewidth=2.3, label="$F_2$-score (trục trái)")
    ax1.set_ylabel("$F_2$-score", color="#0284C7")
    ax1.tick_params(axis="y", labelcolor="#0284C7")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(taus, df_sens["fpr"], color="#E11D48", linestyle="--", linewidth=2.1, label="FPR (trục phải)")
    l3 = ax1_r.axhline(MAX_FPR, color="#9F1239", linestyle=":", linewidth=1.6, label="Giới hạn FPR = 0.22")
    ax1_r.set_ylabel("False Positive Rate (FPR)", color="#E11D48")
    ax1_r.tick_params(axis="y", labelcolor="#E11D48")

    # Vertical markers
    v1 = ax1.axvline(0.50, color=COLOR_BASE, linestyle="--", linewidth=1.5, label="Ngưỡng mặc định $\\tau = 0.50$")
    v2 = ax1.axvline(optimal_threshold, color="#D97706", linestyle="-.", linewidth=2.0, label=f"Ngưỡng tối ưu $\\tau^* = {optimal_threshold:.3f}$")

    lines = l1 + l2 + [l3, v1, v2]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title("Phân tích Độ nhạy Ngưỡng quyết định $\\tau \\in [0.10, 0.90]$ trên Tập Kiểm thử (Best Optuna RF)")

    # Bottom subplot: Expected Financial Loss Cost & Total Cost
    ax2.plot(taus, df_sens["expected_cost"], color="#7C3AED", linewidth=2.4, label="Chi phí kỳ vọng / khách hàng: $(5\\cdot FN + FP)/N$")
    ax2.axvline(0.50, color=COLOR_BASE, linestyle="--", linewidth=1.5)
    ax2.axvline(optimal_threshold, color="#D97706", linestyle="-.", linewidth=2.0)

    row_opt = df_sens.iloc[(df_sens["threshold"] - optimal_threshold).abs().argsort()[:1]].iloc[0]
    row_def = df_sens.iloc[(df_sens["threshold"] - 0.50).abs().argsort()[:1]].iloc[0]

    ax2.scatter([optimal_threshold], [row_opt["expected_cost"]], color="#D97706", s=85, zorder=5)
    ax2.scatter([0.50], [row_def["expected_cost"]], color=COLOR_BASE, s=75, zorder=5)

    ax2.annotate(
        f"$\\tau^*={optimal_threshold:.3f}$\nCost/KH={row_opt['expected_cost']:.3f}\nTổng={int(row_opt['total_cost']):,}",
        xy=(optimal_threshold, row_opt["expected_cost"]),
        xytext=(max(0.12, optimal_threshold - 0.21), row_opt["expected_cost"] + 0.06),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706"),
        arrowprops=dict(arrowstyle="->", color="#92400E"),
    )
    ax2.annotate(
        f"$\\tau=0.50$\nCost/KH={row_def['expected_cost']:.3f}\nTổng={int(row_def['total_cost']):,}",
        xy=(0.50, row_def["expected_cost"]),
        xytext=(0.58, row_def["expected_cost"] + 0.06),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec=COLOR_BASE),
        arrowprops=dict(arrowstyle="->", color=COLOR_BASE),
    )

    ax2.set_xlabel("Ngưỡng quyết định phân loại $\\tau$")
    ax2.set_ylabel("Chi phí tổn thất tài chính kỳ vọng / khách hàng")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_stability_boxplot(
    df_stability: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """04_stability_boxplot.png: Multi-seed (5 seeds) distribution of Test F2 and Latency."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "04_stability_boxplot.png"

    methods = ["Baseline", "Random Search", "Optuna TPE"]
    colors = [COLOR_BASE, COLOR_RS, COLOR_TPE]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.4), dpi=300)
    rng = np.random.default_rng(42)

    for ax, col, title, ylabel, add_latency_line in [
        (axes[0], "f2_test", "Độ ổn định $F_2$-score trên Tập Test (5 Seeds)", "Test $F_2$-score", False),
        (axes[1], "latency_ms_test", "Độ ổn định Độ trễ Suy luận (5 Seeds)", "Độ trễ $T_{\\mathrm{inf}}$ (ms)", True),
    ]:
        data = [df_stability[df_stability["method"] == m][col].to_numpy() for m in methods]
        bp = ax.boxplot(
            data,
            positions=range(1, len(methods) + 1),
            widths=0.45,
            patch_artist=True,
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=6),
            medianprops=dict(color="black", linewidth=1.8),
        )
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.35)
            patch.set_edgecolor(c)
            patch.set_linewidth(1.5)

        for idx, (vals, c) in enumerate(zip(data, colors), start=1):
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(np.full_like(vals, idx, dtype=float) + jitter, vals, color=c, s=42, alpha=0.9, zorder=4)

        if add_latency_line:
            ax.axhline(
                MAX_LATENCY_MS,
                color="#B91C1C",
                linestyle="--",
                linewidth=1.7,
                label=f"Ngưỡng tối đa $T_{{\\max}} = {MAX_LATENCY_MS:.1f}$ ms",
            )
            ax.legend(loc="upper right", frameon=True, facecolor="white")

        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels(methods)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Kiểm định Độ ổn định Đa hạt giống (Seeds: 42, 100, 2024, 777, 999)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
