"""Independent test-set evaluation, multi-seed aggregation, stability, and OOF threshold sensitivity."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    COST_FN,
    COST_FP,
    CV_FOLDS,
    MAX_FPR,
    MAX_TOTAL_NODES,
    OPT_SEEDS,
    SEED,
    STABILITY_SEEDS,
)
from src.objective import (
    build_rf_classifier,
    compute_classification_metrics,
    compute_total_nodes,
    evaluate_cv,
    measure_inference_latency_ms,
)

METHOD_ORDER = ["Baseline_Default", "Baseline_Balanced", "Random Search", "Optuna TPE"]
OPTIMIZER_METHODS = ["Random Search", "Optuna TPE"]


def evaluate_on_test(
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train model on full training set and evaluate ONCE on independent test set."""
    model = build_rf_classifier(params, seed=seed)
    model.fit(X_train, y_train)

    total_nodes = compute_total_nodes(model)
    y_prob = model.predict_proba(X_test)[:, 1]
    latency_ms = measure_inference_latency_ms(model, X_test)
    threshold = float(params["decision_threshold"])
    metrics = compute_classification_metrics(y_test, y_prob, threshold)

    g1_nodes = float(total_nodes - MAX_TOTAL_NODES)
    g2_fpr = float(metrics["fpr"] - MAX_FPR)
    is_feasible = bool(g1_nodes <= 0.0 and g2_fpr <= 0.0)

    return {
        "f2_test": metrics["f2"],
        "fpr_test": metrics["fpr"],
        "precision_test": metrics["precision"],
        "recall_test": metrics["recall"],
        "f1_test": metrics["f1"],
        "roc_auc_test": metrics["roc_auc"],
        "pr_auc_test": metrics["pr_auc"],
        "expected_cost_test": metrics["expected_cost"],
        "total_cost_test": metrics["total_cost"],
        "total_nodes_test": int(total_nodes),
        "latency_ms_test": latency_ms,
        "g1_nodes_test": g1_nodes,
        "g2_fpr_test": g2_fpr,
        "is_feasible_test": is_feasible,
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
    }


def _config_key(params: dict[str, Any]) -> tuple[Any, ...]:
    """Hashable canonical key for caching test evaluations (prevents duplicate calls)."""
    return (
        int(params["n_estimators"]),
        None if params["max_depth"] is None else int(params["max_depth"]),
        int(params["min_samples_split"]),
        int(params["min_samples_leaf"]),
        params["max_features"] if isinstance(params["max_features"], str) else round(float(params["max_features"]), 8),
        params["class_weight_pos"]
        if (params["class_weight_pos"] is None or isinstance(params["class_weight_pos"], str))
        else round(float(params["class_weight_pos"]), 8),
        round(float(params["decision_threshold"]), 8),
    )


def evaluate_on_test_cached(
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    cache: dict[tuple[tuple[Any, ...], int], dict[str, Any]],
) -> dict[str, Any]:
    """Single-source-of-truth cached wrapper around evaluate_on_test."""
    key = (_config_key(params), int(seed))
    if key not in cache:
        cache[key] = evaluate_on_test(params, X_train, y_train, X_test, y_test, seed=seed)
    return cache[key]


def run_multiseed_stability(
    configs_by_method: dict[str, dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seeds: list[int] = STABILITY_SEEDS,
    cache: dict[tuple[tuple[Any, ...], int], dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evaluate representative configuration of each method across 5 RF seeds (reusing cached runs)."""
    if cache is None:
        cache = {}
    rows: list[dict[str, Any]] = []
    for method_name, params in configs_by_method.items():
        for seed in seeds:
            test_res = evaluate_on_test_cached(params, X_train, y_train, X_test, y_test, seed=seed, cache=cache)
            rows.append(
                {
                    "method": method_name,
                    "seed": int(seed),
                    **test_res,
                }
            )
    return pd.DataFrame(rows)


def compute_threshold_sensitivity(
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
    cv_folds: int = CV_FOLDS,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep decision threshold tau in [0.10, 0.90] strictly on 3-Fold OOF Train predictions (NO test leakage)."""
    opt_tau = float(params["decision_threshold"])
    if thresholds is None:
        grid = np.round(np.linspace(0.10, 0.90, 81), 4)
        thresholds = np.unique(np.append(grid, round(opt_tau, 4)))

    cv_res = evaluate_cv(
        params,
        X_train,
        y_train,
        seed=seed,
        cv_folds=cv_folds,
        return_oof=True,
        measure_latency=False,
    )
    oof_probs = cv_res["oof_probs"]

    rows: list[dict[str, Any]] = []
    for tau in thresholds:
        m = compute_classification_metrics(y_train, oof_probs, float(tau))
        rows.append(
            {
                "threshold": float(tau),
                "f2": m["f2"],
                "fpr": m["fpr"],
                "precision": m["precision"],
                "recall": m["recall"],
                "expected_cost": m["expected_cost"],
                "total_cost": m["total_cost"],
                "is_fpr_feasible": bool(m["fpr"] <= MAX_FPR),
            }
        )
    return pd.DataFrame(rows)


def select_winning_method(df_opt_runs: pd.DataFrame) -> str:
    """Dynamically select winning optimizer by highest mean feasible f2_cv across optimization seeds."""
    candidates: list[tuple[int, float, float, str]] = []
    for method in OPTIMIZER_METHODS:
        sub = df_opt_runs[df_opt_runs["method"] == method]
        feas_sub = sub[sub["is_feasible_cv"]]
        has_feasible = 1 if not feas_sub.empty else 0
        mean_feas_f2 = float(feas_sub["f2_cv"].mean()) if not feas_sub.empty else -1.0
        neg_mean_obj = -float(sub["penalized_obj_cv"].mean())
        candidates.append((has_feasible, mean_feas_f2, neg_mean_obj, method))
    candidates.sort(reverse=True)
    return candidates[0][3]


def build_opt_runs_table(
    best_by_method_seed: dict[str, dict[int, dict[str, Any]]],
    test_by_method_seed: dict[str, dict[int, dict[str, Any]]],
    seeds: list[int] = OPT_SEEDS,
) -> pd.DataFrame:
    """Build per-seed summary table across all 4 methods and all optimization seeds."""
    rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        for seed in seeds:
            cv = best_by_method_seed[method][seed]
            te = test_by_method_seed[method][seed]
            rows.append(
                {
                    "method": method,
                    "opt_seed": int(seed),
                    "n_estimators": int(cv["n_estimators"]),
                    "max_depth": "None" if cv["max_depth"] is None else int(cv["max_depth"]),
                    "min_samples_split": int(cv["min_samples_split"]),
                    "min_samples_leaf": int(cv["min_samples_leaf"]),
                    "max_features": cv["max_features"]
                    if isinstance(cv["max_features"], str)
                    else round(float(cv["max_features"]), 4),
                    "class_weight_pos": "None"
                    if cv["class_weight_pos"] is None
                    else (
                        cv["class_weight_pos"]
                        if isinstance(cv["class_weight_pos"], str)
                        else round(float(cv["class_weight_pos"]), 4)
                    ),
                    "decision_threshold": round(float(cv["decision_threshold"]), 4),
                    "feasible_trials": int(cv["feasible_trials"]),
                    "feasible_rate": round(float(cv["feasible_rate"]), 4),
                    "f2_cv": round(float(cv["f2_cv"]), 4),
                    "fpr_cv": round(float(cv["fpr_cv"]), 4),
                    "roc_auc_cv": round(float(cv["roc_auc_cv"]), 4),
                    "pr_auc_cv": round(float(cv["pr_auc_cv"]), 4),
                    "expected_cost_cv": round(float(cv["expected_cost_cv"]), 4),
                    "total_nodes_cv": round(float(cv["total_nodes"]), 1),
                    "latency_ms_cv": round(float(cv["latency_ms"]), 2),
                    "penalized_obj_cv": round(float(cv["penalized_obj"]), 4),
                    "is_feasible_cv": bool(cv["is_feasible"]),
                    "search_runtime_sec": round(float(cv["search_runtime_sec"]), 2),
                    "f2_test": round(float(te["f2_test"]), 4),
                    "fpr_test": round(float(te["fpr_test"]), 4),
                    "precision_test": round(float(te["precision_test"]), 4),
                    "recall_test": round(float(te["recall_test"]), 4),
                    "roc_auc_test": round(float(te["roc_auc_test"]), 4),
                    "pr_auc_test": round(float(te["pr_auc_test"]), 4),
                    "expected_cost_test": round(float(te["expected_cost_test"]), 4),
                    "total_cost_test": int(round(float(te["total_cost_test"]))),
                    "total_nodes_test": int(te["total_nodes_test"]),
                    "latency_ms_test": round(float(te["latency_ms_test"]), 2),
                    "is_feasible_test": bool(te["is_feasible_test"]),
                }
            )
    return pd.DataFrame(rows)


def build_summary_table(
    df_opt_runs: pd.DataFrame,
    df_stability: pd.DataFrame,
    rep_seed: int = SEED,
) -> pd.DataFrame:
    """Build unified comparison table: 3-seed opt mean±std + representative seed=42 + 5-seed RF stability."""
    rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        sub_opt = df_opt_runs[df_opt_runs["method"] == method]
        rep = sub_opt[sub_opt["opt_seed"] == rep_seed].iloc[0]
        sub_stab = df_stability[df_stability["method"] == method]

        rows.append(
            {
                "method": method,
                # 3-seed optimization statistics (mean ± std across OPT_SEEDS)
                "best_f2_cv_mean": round(float(sub_opt["f2_cv"].mean()), 4),
                "best_f2_cv_std": round(float(sub_opt["f2_cv"].std(ddof=1)), 4),
                "feasible_rate_mean": round(float(sub_opt["feasible_rate"].mean()), 4),
                "feasible_rate_std": round(float(sub_opt["feasible_rate"].std(ddof=1)), 4),
                "f2_test_mean": round(float(sub_opt["f2_test"].mean()), 4),
                "f2_test_std": round(float(sub_opt["f2_test"].std(ddof=1)), 4),
                "fpr_test_mean": round(float(sub_opt["fpr_test"].mean()), 4),
                "fpr_test_std": round(float(sub_opt["fpr_test"].std(ddof=1)), 4),
                "roc_auc_test_mean": round(float(sub_opt["roc_auc_test"].mean()), 4),
                "roc_auc_test_std": round(float(sub_opt["roc_auc_test"].std(ddof=1)), 4),
                "pr_auc_test_mean": round(float(sub_opt["pr_auc_test"].mean()), 4),
                "pr_auc_test_std": round(float(sub_opt["pr_auc_test"].std(ddof=1)), 4),
                "expected_cost_test_mean": round(float(sub_opt["expected_cost_test"].mean()), 4),
                "expected_cost_test_std": round(float(sub_opt["expected_cost_test"].std(ddof=1)), 4),
                "total_nodes_cv_mean": round(float(sub_opt["total_nodes_cv"].mean()), 1),
                "total_nodes_test_mean": round(float(sub_opt["total_nodes_test"].mean()), 1),
                "total_nodes_test_std": round(float(sub_opt["total_nodes_test"].std(ddof=1)), 1),
                "latency_ms_test_mean": round(float(sub_opt["latency_ms_test"].mean()), 2),
                "latency_ms_test_std": round(float(sub_opt["latency_ms_test"].std(ddof=1)), 2),
                "search_runtime_sec_mean": round(float(sub_opt["search_runtime_sec"].mean()), 2),
                "search_runtime_sec_std": round(float(sub_opt["search_runtime_sec"].std(ddof=1)), 2),
                # Representative seed=42 configuration & single-source Test metrics
                "n_estimators_s42": rep["n_estimators"],
                "max_depth_s42": rep["max_depth"],
                "min_samples_split_s42": rep["min_samples_split"],
                "min_samples_leaf_s42": rep["min_samples_leaf"],
                "max_features_s42": rep["max_features"],
                "class_weight_pos_s42": rep["class_weight_pos"],
                "decision_threshold_s42": rep["decision_threshold"],
                "f2_test_s42": rep["f2_test"],
                "fpr_test_s42": rep["fpr_test"],
                "total_cost_test_s42": rep["total_cost_test"],
                "total_nodes_test_s42": rep["total_nodes_test"],
                "latency_ms_test_s42": rep["latency_ms_test"],
                "is_feasible_test_s42": bool(rep["is_feasible_test"]),
                # 5-seed RF training stability on representative seed=42 config
                "f2_test_mean_5seeds": round(float(sub_stab["f2_test"].mean()), 4),
                "f2_test_std_5seeds": round(float(sub_stab["f2_test"].std(ddof=1)), 4),
                "total_nodes_mean_5seeds": round(float(sub_stab["total_nodes_test"].mean()), 1),
                "latency_ms_mean_5seeds": round(float(sub_stab["latency_ms_test"].mean()), 2),
                "latency_ms_std_5seeds": round(float(sub_stab["latency_ms_test"].std(ddof=1)), 2),
                "feasible_rate_5seeds": round(float(sub_stab["is_feasible_test"].mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def build_best_config_payload(
    winning_method: str,
    df_opt_runs: pd.DataFrame,
    best_by_method_seed: dict[str, dict[int, dict[str, Any]]],
    test_by_method_seed: dict[str, dict[int, dict[str, Any]]],
    df_stability: pd.DataFrame,
    startup_verification: dict[str, Any],
    rep_seed: int = SEED,
) -> dict[str, Any]:
    """Assemble structured JSON summary with dynamically selected winning method."""
    win_cv = best_by_method_seed[winning_method][rep_seed]
    win_te = test_by_method_seed[winning_method][rep_seed]
    base_def_te = test_by_method_seed["Baseline_Default"][rep_seed]
    base_bal_te = test_by_method_seed["Baseline_Balanced"][rep_seed]

    win_opt_sub = df_opt_runs[df_opt_runs["method"] == winning_method]
    rs_opt_sub = df_opt_runs[df_opt_runs["method"] == "Random Search"]
    tpe_opt_sub = df_opt_runs[df_opt_runs["method"] == "Optuna TPE"]
    win_stab = df_stability[df_stability["method"] == winning_method]

    return {
        "problem_constraints": {
            "max_total_nodes": MAX_TOTAL_NODES,
            "max_fpr": MAX_FPR,
            "cost_fn_weight": COST_FN,
            "cost_fp_weight": COST_FP,
            "latency_protocol": "n_jobs=1, 3 warmup + median of 20 runs on 6000-sample batch (reporting only)",
        },
        "selection_criterion": "Highest mean feasible f2_cv across 3 optimization seeds [42, 100, 2024]",
        "best_method": winning_method,
        "representative_seed": int(rep_seed),
        "best_params": {
            "n_estimators": int(win_cv["n_estimators"]),
            "max_depth": None if win_cv["max_depth"] is None else int(win_cv["max_depth"]),
            "min_samples_split": int(win_cv["min_samples_split"]),
            "min_samples_leaf": int(win_cv["min_samples_leaf"]),
            "max_features": win_cv["max_features"]
            if isinstance(win_cv["max_features"], str)
            else round(float(win_cv["max_features"]), 4),
            "class_weight_pos": win_cv["class_weight_pos"]
            if (win_cv["class_weight_pos"] is None or isinstance(win_cv["class_weight_pos"], str))
            else round(float(win_cv["class_weight_pos"]), 4),
            "decision_threshold": round(float(win_cv["decision_threshold"]), 4),
        },
        "cv_metrics_rep_seed": {
            "f2_cv": round(float(win_cv["f2_cv"]), 4),
            "fpr_cv": round(float(win_cv["fpr_cv"]), 4),
            "roc_auc_cv": round(float(win_cv["roc_auc_cv"]), 4),
            "pr_auc_cv": round(float(win_cv["pr_auc_cv"]), 4),
            "expected_cost_cv": round(float(win_cv["expected_cost_cv"]), 4),
            "total_nodes_cv": round(float(win_cv["total_nodes"]), 1),
            "latency_ms_cv": round(float(win_cv["latency_ms"]), 2),
            "penalized_obj": round(float(win_cv["penalized_obj"]), 4),
            "is_feasible": bool(win_cv["is_feasible"]),
        },
        "test_metrics_rep_seed": {
            "f2_test": round(float(win_te["f2_test"]), 4),
            "fpr_test": round(float(win_te["fpr_test"]), 4),
            "precision_test": round(float(win_te["precision_test"]), 4),
            "recall_test": round(float(win_te["recall_test"]), 4),
            "roc_auc_test": round(float(win_te["roc_auc_test"]), 4),
            "pr_auc_test": round(float(win_te["pr_auc_test"]), 4),
            "expected_cost_test": round(float(win_te["expected_cost_test"]), 4),
            "total_cost_test": int(round(float(win_te["total_cost_test"]))),
            "total_nodes_test": int(win_te["total_nodes_test"]),
            "latency_ms_test": round(float(win_te["latency_ms_test"]), 2),
            "is_feasible_test": bool(win_te["is_feasible_test"]),
            "confusion_matrix": {
                "tn": int(win_te["tn"]),
                "fp": int(win_te["fp"]),
                "fn": int(win_te["fn"]),
                "tp": int(win_te["tp"]),
            },
        },
        "opt_multiseed_3seeds": {
            "seeds": OPT_SEEDS,
            "winning_method": winning_method,
            "best_f2_cv_mean": round(float(win_opt_sub["f2_cv"].mean()), 4),
            "best_f2_cv_std": round(float(win_opt_sub["f2_cv"].std(ddof=1)), 4),
            "feasible_rate_mean": round(float(win_opt_sub["feasible_rate"].mean()), 4),
            "feasible_rate_std": round(float(win_opt_sub["feasible_rate"].std(ddof=1)), 4),
            "f2_test_mean": round(float(win_opt_sub["f2_test"].mean()), 4),
            "f2_test_std": round(float(win_opt_sub["f2_test"].std(ddof=1)), 4),
            "total_nodes_test_mean": round(float(win_opt_sub["total_nodes_test"].mean()), 1),
            "latency_ms_test_mean": round(float(win_opt_sub["latency_ms_test"].mean()), 2),
            "search_runtime_sec_mean": round(float(win_opt_sub["search_runtime_sec"].mean()), 2),
            "random_search_f2_cv_mean": round(float(rs_opt_sub["f2_cv"].mean()), 4),
            "random_search_f2_test_mean": round(float(rs_opt_sub["f2_test"].mean()), 4),
            "random_search_feasible_rate_mean": round(float(rs_opt_sub["feasible_rate"].mean()), 4),
            "optuna_tpe_f2_cv_mean": round(float(tpe_opt_sub["f2_cv"].mean()), 4),
            "optuna_tpe_f2_test_mean": round(float(tpe_opt_sub["f2_test"].mean()), 4),
            "optuna_tpe_feasible_rate_mean": round(float(tpe_opt_sub["feasible_rate"].mean()), 4),
        },
        "stability_5seeds_rep_config": {
            "seeds": STABILITY_SEEDS,
            "f2_mean": round(float(win_stab["f2_test"].mean()), 4),
            "f2_std": round(float(win_stab["f2_test"].std(ddof=1)), 4),
            "total_nodes_mean": round(float(win_stab["total_nodes_test"].mean()), 1),
            "latency_ms_mean": round(float(win_stab["latency_ms_test"].mean()), 2),
            "latency_ms_std": round(float(win_stab["latency_ms_test"].std(ddof=1)), 2),
            "fpr_mean": round(float(win_stab["fpr_test"].mean()), 4),
            "feasible_rate": round(float(win_stab["is_feasible_test"].mean()), 2),
        },
        "comparison_highlights_rep_seed": {
            "f2_test_baseline_default": round(float(base_def_te["f2_test"]), 4),
            "f2_test_baseline_balanced": round(float(base_bal_te["f2_test"]), 4),
            "f2_test_winner": round(float(win_te["f2_test"]), 4),
            "f2_gain_vs_baseline_default": round(float(win_te["f2_test"] - base_def_te["f2_test"]), 4),
            "f2_gain_vs_baseline_balanced": round(float(win_te["f2_test"] - base_bal_te["f2_test"]), 4),
            "cost_reduction_pct_vs_baseline_default": round(
                float(
                    (base_def_te["expected_cost_test"] - win_te["expected_cost_test"])
                    / base_def_te["expected_cost_test"]
                    * 100.0
                ),
                2,
            ),
            "nodes_reduction_pct_vs_baseline_default": round(
                float(
                    (base_def_te["total_nodes_test"] - win_te["total_nodes_test"])
                    / base_def_te["total_nodes_test"]
                    * 100.0
                ),
                2,
            ),
            "latency_ms_baseline_default": round(float(base_def_te["latency_ms_test"]), 2),
            "latency_ms_baseline_balanced": round(float(base_bal_te["latency_ms_test"]), 2),
            "latency_ms_winner": round(float(win_te["latency_ms_test"]), 2),
        },
        "startup_trials_verification": startup_verification,
    }
