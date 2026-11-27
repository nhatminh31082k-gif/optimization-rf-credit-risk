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

from src.config import FIGURES_DIR, MAX_FPR, MAX_TOTAL_NODES, SEED

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

COLOR_BASE_DEF = "#475569"
COLOR_BASE_BAL = "#7C3AED"
COLOR_RS = "#2563EB"
COLOR_TPE = "#DC2626"
COLOR_FEASIBLE = "#10B981"


def _compute_pareto_frontier(df_feasible: pd.DataFrame) -> pd.DataFrame:
    """Return non-dominated feasible points (minimize total_nodes, maximize f2_cv)."""
    if df_feasible.empty:
        return df_feasible
    sorted_df = df_feasible.sort_values(by=["total_nodes", "f2_cv"], ascending=[True, False])
    pareto_rows = []
    best_f2 = -np.inf
    for _, row in sorted_df.iterrows():
        if row["f2_cv"] > best_f2:
            pareto_rows.append(row)
            best_f2 = row["f2_cv"]
    return pd.DataFrame(pareto_rows)


def plot_convergence(
    df_rs_all: pd.DataFrame,
    df_tpe_all: pd.DataFrame,
    baseline_def_cv: dict[str, Any],
    baseline_bal_cv: dict[str, Any],
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """01_convergence_plot.png: 3-seed mean ± std convergence of F_penalized and Feasible F2."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "01_convergence_plot.png"

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    def _agg(df: pd.DataFrame, col: str) -> pd.DataFrame:
        return (
            df.groupby("trial_number")[col]
            .agg(mean="mean", std=lambda s: float(s.std(ddof=1)) if s.notna().sum() > 1 else 0.0)
            .reset_index()
        )

    # Panel A: Penalized Objective (minimization)
    ax = axes[0]
    for df_m, color, marker, label in [
        (df_rs_all, COLOR_RS, "o", "Random Search (Mean ± Std, 3 seeds)"),
        (df_tpe_all, COLOR_TPE, "s", "Optuna TPE (Mean ± Std, 3 seeds)"),
    ]:
        agg = _agg(df_m, "best_so_far_obj")
        x = agg["trial_number"].to_numpy() + 1
        y = agg["mean"].to_numpy()
        sd = agg["std"].to_numpy()
        ax.plot(x, y, color=color, marker=marker, markersize=3.6, linewidth=2.0, label=label)
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.16)

    def_status = "Feasible" if baseline_def_cv["is_feasible"] else "Infeasible"
    bal_status = "Feasible" if baseline_bal_cv["is_feasible"] else "Infeasible"
    ax.axhline(
        baseline_def_cv["penalized_obj"],
        color=COLOR_BASE_DEF,
        linestyle="--",
        linewidth=1.4,
        label=f"Baseline_Default ({baseline_def_cv['penalized_obj']:.2f}, {def_status})",
    )
    ax.axhline(
        baseline_bal_cv["penalized_obj"],
        color=COLOR_BASE_BAL,
        linestyle=":",
        linewidth=1.5,
        label=f"Baseline_Balanced ({baseline_bal_cv['penalized_obj']:.2f}, {bal_status})",
    )
    ax.set_yscale("log")
    ax.set_title("Hội tụ Hàm mục tiêu Phạt $F_{\\mathrm{penalized}}(x)$ ($\\downarrow$, log)")
    ax.set_xlabel("Trial (1–10: Startup giống hệt nhau 100%)")
    ax.set_ylabel("Best-so-far $F_{\\mathrm{penalized}}$ (log scale)")
    ax.axvline(10.5, color="#94A3B8", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Best-so-far Feasible F2-score (maximization)
    ax = axes[1]
    for df_m, color, marker, name in [
        (df_rs_all, COLOR_RS, "o", "Random Search"),
        (df_tpe_all, COLOR_TPE, "s", "Optuna TPE"),
    ]:
        agg = _agg(df_m, "best_so_far_feasible_f2")
        x = agg["trial_number"].to_numpy() + 1
        y = agg["mean"].to_numpy()
        sd = agg["std"].to_numpy()
        final_mean = float(df_m.groupby("opt_seed")["best_so_far_feasible_f2"].max().mean())
        ax.plot(x, y, color=color, marker=marker, markersize=3.6, linewidth=2.0, label=f"{name} (Mean Best={final_mean:.4f})")
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.16)

    ax.axhline(
        baseline_def_cv["f2_cv"],
        color=COLOR_BASE_DEF,
        linestyle="--",
        linewidth=1.4,
        label=f"Baseline_Default ($F_2$={baseline_def_cv['f2_cv']:.4f}, {def_status})",
    )
    ax.axhline(
        baseline_bal_cv["f2_cv"],
        color=COLOR_BASE_BAL,
        linestyle=":",
        linewidth=1.5,
        label=f"Baseline_Balanced ($F_2$={baseline_bal_cv['f2_cv']:.4f}, {bal_status})",
    )
    ax.axvline(10.5, color="#94A3B8", linestyle="-.", linewidth=1.1, alpha=0.8)
    ax.set_title("Hội tụ $F_2$-score Khả thi qua 3 Optimization Seeds ($\\uparrow$)")
    ax.set_xlabel("Trial (1–10: Startup giống hệt nhau 100%)")
    ax.set_ylabel("Best-so-far Feasible $F_{2,\\mathrm{CV}}$")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    fig.suptitle(
        "So sánh Tốc độ Hội tụ Đa hạt giống (Seeds: 42, 100, 2024 | 40 Trials/Seed)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_pareto_f2_latency(
    df_rs_rep: pd.DataFrame,
    df_tpe_rep: pd.DataFrame,
    baseline_def_cv: dict[str, Any],
    baseline_bal_cv: dict[str, Any],
    best_winner_cv: dict[str, Any],
    winning_method: str,
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """02_pareto_f2_latency.png: Trade-off between F2-score and Deterministic Model Complexity (Total Nodes)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "02_pareto_f2_latency.png"

    fig, ax = plt.subplots(figsize=(10.8, 6.4), dpi=300)

    df_all = pd.concat([df_rs_rep, df_tpe_rep], ignore_index=True)
    max_nodes_k = MAX_TOTAL_NODES / 1000.0
    x_min = 0.0
    x_max = max(df_all["total_nodes"].max(), baseline_def_cv["total_nodes"], baseline_bal_cv["total_nodes"]) / 1000.0 * 1.06

    ax.axvspan(x_min, max_nodes_k, color=COLOR_FEASIBLE, alpha=0.06, label=f"Vùng đạt Độ phức tạp ($\\leq {int(max_nodes_k)}$k nút)")
    ax.axvspan(max_nodes_k, x_max, color="#EF4444", alpha=0.05, label=f"Vùng vượt ngưỡng ($> {int(max_nodes_k)}$k nút)")
    ax.axvline(max_nodes_k, color="#B91C1C", linestyle="--", linewidth=1.8)

    for df_m, color, name in [
        (df_rs_rep, COLOR_RS, "Random Search"),
        (df_tpe_rep, COLOR_TPE, "Optuna TPE"),
    ]:
        feas = df_m[df_m["is_feasible"]]
        infeas = df_m[~df_m["is_feasible"]]
        ax.scatter(
            feas["total_nodes"] / 1000.0,
            feas["f2_cv"],
            c=color,
            marker="o",
            s=56,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.7,
            label=f"{name} - Khả thi ({len(feas)}/40)",
            zorder=3,
        )
        ax.scatter(
            infeas["total_nodes"] / 1000.0,
            infeas["f2_cv"],
            c=color,
            marker="X",
            s=50,
            alpha=0.42,
            label=f"{name} - Vi phạm ({len(infeas)}/40)",
            zorder=2,
        )

    pareto_df = _compute_pareto_frontier(df_all[df_all["is_feasible"]])
    if not pareto_df.empty:
        ax.plot(
            pareto_df["total_nodes"] / 1000.0,
            pareto_df["f2_cv"],
            color="#111827",
            linestyle="-.",
            linewidth=1.8,
            marker="d",
            markersize=5,
            label="Biên Pareto Khả thi",
            zorder=4,
        )

    # Baselines
    ax.scatter(
        [baseline_def_cv["total_nodes"] / 1000.0],
        [baseline_def_cv["f2_cv"]],
        c=COLOR_BASE_DEF,
        marker="D",
        s=115,
        edgecolors="black",
        linewidth=1.1,
        label=f"Baseline_Default ($F_2$={baseline_def_cv['f2_cv']:.3f}, {baseline_def_cv['total_nodes']/1000:.0f}k nút)",
        zorder=5,
    )
    ax.scatter(
        [baseline_bal_cv["total_nodes"] / 1000.0],
        [baseline_bal_cv["f2_cv"]],
        c=COLOR_BASE_BAL,
        marker="P",
        s=125,
        edgecolors="black",
        linewidth=1.1,
        label=f"Baseline_Balanced ($F_2$={baseline_bal_cv['f2_cv']:.3f}, {baseline_bal_cv['total_nodes']/1000:.0f}k nút)",
        zorder=5,
    )

    # Winner star
    win_nodes_k = best_winner_cv["total_nodes"] / 1000.0
    ax.scatter(
        [win_nodes_k],
        [best_winner_cv["f2_cv"]],
        c="#F59E0B",
        marker="*",
        s=290,
        edgecolors="black",
        linewidth=1.1,
        label=f"Best {winning_method} ($F_2$={best_winner_cv['f2_cv']:.4f}, {win_nodes_k:.1f}k nút)",
        zorder=6,
    )

    # Place annotation cleanly in empty upper-middle space to avoid overlapping feasible cluster
    annot_x = max_nodes_k + (x_max - max_nodes_k) * 0.12
    annot_y = min(0.62, best_winner_cv["f2_cv"] - 0.04)
    ax.annotate(
        f"Best {winning_method} (Seed {SEED})\n"
        f"$F_{{2,\\mathrm{{CV}}}}$ = {best_winner_cv['f2_cv']:.4f}\n"
        f"Nodes = {best_winner_cv['total_nodes']:,.0f} (<=100k)\n"
        f"FPR = {best_winner_cv['fpr_cv']:.4f} | 1T Lat = {best_winner_cv['latency_ms']:.1f}ms",
        xy=(win_nodes_k, best_winner_cv["f2_cv"]),
        xytext=(annot_x, annot_y),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.2, connectionstyle="arc3,rad=-0.12"),
        zorder=7,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_title(
        f"Đánh đổi Hiệu năng ($F_2$) và Độ phức tạp Mô hình (Tổng số nút cây) — Seed {SEED}",
        pad=12,
    )
    ax.set_xlabel("Tổng số nút cây trong Random Forest (nghìn nút, tất định 100%)")
    ax.set_ylabel("3-Fold CV $F_2$-score")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.0, ncol=2, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_threshold_cost_sensitivity(
    df_sens: pd.DataFrame,
    optimal_threshold: float,
    winning_method: str = "Optuna TPE",
    output_dir: Path = FIGURES_DIR,
) -> Path:
    """03_threshold_cost_sensitivity.png: OOF Train threshold sensitivity (zero test leakage)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "03_threshold_cost_sensitivity.png"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.4, 7.8), dpi=300, sharex=True)

    taus = df_sens["threshold"]
    feasible_mask = df_sens["fpr"] <= MAX_FPR
    if feasible_mask.any():
        tau_min_feas = float(taus[feasible_mask].min())
        ax1.axvspan(tau_min_feas, 0.90, color=COLOR_FEASIBLE, alpha=0.08, label=f"Vùng thỏa mãn FPR $\\leq 0.22$ ($\\tau \\geq {tau_min_feas:.3f}$)")
        ax2.axvspan(tau_min_feas, 0.90, color=COLOR_FEASIBLE, alpha=0.08)

    # Top subplot: F2 & FPR
    l1 = ax1.plot(taus, df_sens["f2"], color="#0284C7", linewidth=2.3, label="$F_2$-score OOF (trục trái)")
    ax1.set_ylabel("$F_2$-score (OOF Train)", color="#0284C7")
    ax1.tick_params(axis="y", labelcolor="#0284C7")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(taus, df_sens["fpr"], color="#E11D48", linestyle="--", linewidth=2.1, label="FPR OOF (trục phải)")
    l3 = ax1_r.axhline(MAX_FPR, color="#9F1239", linestyle=":", linewidth=1.6, label="Giới hạn FPR = 0.22")
    ax1_r.set_ylabel("False Positive Rate (OOF)", color="#E11D48")
    ax1_r.tick_params(axis="y", labelcolor="#E11D48")

    v1 = ax1.axvline(0.50, color=COLOR_BASE_DEF, linestyle="--", linewidth=1.5, label="Ngưỡng mặc định $\\tau = 0.50$")
    v2 = ax1.axvline(optimal_threshold, color="#D97706", linestyle="-.", linewidth=2.0, label=f"Ngưỡng tối ưu $\\tau^* = {optimal_threshold:.4f}$")

    lines = l1 + l2 + [l3, v1, v2]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_title(f"Phân tích Độ nhạy Ngưỡng $\\tau \\in [0.10, 0.90]$ trên OOF Tập Train ({winning_method}, Không dùng Test)")

    # Bottom subplot: OOF Expected Financial Cost
    ax2.plot(taus, df_sens["expected_cost"], color="#7C3AED", linewidth=2.4, label="Chi phí kỳ vọng OOF / khách hàng: $(5\\cdot FN + FP)/N$")
    ax2.axvline(0.50, color=COLOR_BASE_DEF, linestyle="--", linewidth=1.5)
    ax2.axvline(optimal_threshold, color="#D97706", linestyle="-.", linewidth=2.0)

    # Exact rows (optimal_threshold is guaranteed present in df_sens)
    row_opt = df_sens.iloc[(df_sens["threshold"] - optimal_threshold).abs().argsort()[:1]].iloc[0]
    row_def = df_sens.iloc[(df_sens["threshold"] - 0.50).abs().argsort()[:1]].iloc[0]

    ax2.scatter([row_opt["threshold"]], [row_opt["expected_cost"]], color="#D97706", s=85, zorder=5)
    ax2.scatter([row_def["threshold"]], [row_def["expected_cost"]], color=COLOR_BASE_DEF, s=75, zorder=5)

    opt_on_right = row_opt["threshold"] >= row_def["threshold"]
    opt_text_x = min(0.68, row_opt["threshold"] + 0.08) if opt_on_right else max(0.12, row_opt["threshold"] - 0.24)
    def_text_x = max(0.14, row_def["threshold"] - 0.24) if opt_on_right else min(0.62, row_def["threshold"] + 0.08)

    ax2.annotate(
        f"$\\tau^*={row_opt['threshold']:.4f}$\nCost/KH={row_opt['expected_cost']:.4f}\nOOF $F_2$={row_opt['f2']:.4f}\nOOF FPR={row_opt['fpr']:.4f}",
        xy=(row_opt["threshold"], row_opt["expected_cost"]),
        xytext=(opt_text_x, row_opt["expected_cost"] + 0.08),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706"),
        arrowprops=dict(arrowstyle="->", color="#92400E"),
    )
    ax2.annotate(
        f"$\\tau=0.5000$\nCost/KH={row_def['expected_cost']:.4f}\nOOF $F_2$={row_def['f2']:.4f}\nOOF FPR={row_def['fpr']:.4f}",
        xy=(row_def["threshold"], row_def["expected_cost"]),
        xytext=(def_text_x, row_def["expected_cost"] + 0.08),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec=COLOR_BASE_DEF),
        arrowprops=dict(arrowstyle="->", color=COLOR_BASE_DEF),
    )

    ax2.set_xlabel("Ngưỡng quyết định phân loại $\\tau$")
    ax2.set_ylabel("Chi phí tổn thất kỳ vọng / KH (OOF Train)")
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
    """04_stability_boxplot.png: 5-seed RF stability across all 4 methods (Test F2 & Single-Thread Latency)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "04_stability_boxplot.png"

    methods = ["Baseline_Default", "Baseline_Balanced", "Random Search", "Optuna TPE"]
    short_labels = ["Baseline\nDefault", "Baseline\nBalanced", "Random\nSearch", "Optuna\nTPE"]
    colors = [COLOR_BASE_DEF, COLOR_BASE_BAL, COLOR_RS, COLOR_TPE]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), dpi=300)
    rng = np.random.default_rng(42)

    for ax, col, title, ylabel in [
        (axes[0], "f2_test", "Độ ổn định $F_2$-score trên Tập Test (5 Seeds)", "Test $F_2$-score"),
        (axes[1], "latency_ms_test", "Độ ổn định Độ trễ Đơn luồng (n_jobs=1, Median 20 lần)", "Độ trễ $T_{\\mathrm{inf}}$ (ms, 6.000 mẫu)"),
    ]:
        data = [df_stability[df_stability["method"] == m][col].to_numpy() for m in methods]
        bp = ax.boxplot(
            data,
            positions=range(1, len(methods) + 1),
            widths=0.45,
            patch_artist=True,
            showmeans=True,
            showfliers=False,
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

        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels(short_labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Kiểm định Độ ổn định Đa hạt giống RF (Seeds: 42, 100, 2024, 777, 999)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
