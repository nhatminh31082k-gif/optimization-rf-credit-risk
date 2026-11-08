"""Independent test-set evaluation, multi-seed stability, and threshold sensitivity."""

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
    MAX_FPR,
    MAX_LATENCY_MS,
    SEED,
    STABILITY_SEEDS,
)
from src.objective import (
    build_rf_classifier,
    compute_classification_metrics,
    measure_inference_latency_ms,
)


def evaluate_on_test(
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train model on full training set and evaluate on independent test set."""
    model = build_rf_classifier(params, seed=seed)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    latency_ms = measure_inference_latency_ms(model, X_test)
    threshold = float(params["decision_threshold"])
    metrics = compute_classification_metrics(y_test, y_prob, threshold)

    g1_latency = float(latency_ms - MAX_LATENCY_MS)
    g2_fpr = float(metrics["fpr"] - MAX_FPR)
    is_feasible = bool(g1_latency <= 0.0 and g2_fpr <= 0.0)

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
        "latency_ms_test": latency_ms,
        "g1_latency_test": g1_latency,
        "g2_fpr_test": g2_fpr,
        "is_feasible_test": is_feasible,
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
    }


def run_multiseed_stability(
    configs_by_method: dict[str, dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seeds: list[int] = STABILITY_SEEDS,
) -> pd.DataFrame:
    """Evaluate best configuration of each method across multiple random seeds."""
    rows: list[dict[str, Any]] = []
    for method_name, params in configs_by_method.items():
        for seed in seeds:
            test_res = evaluate_on_test(params, X_train, y_train, X_test, y_test, seed=seed)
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
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = SEED,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sweep decision threshold tau in [0.10, 0.90] to evaluate F2, FPR, and cost."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.10, 0.90, 81), 4)

    model = build_rf_classifier(params, seed=seed)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]

    rows: list[dict[str, Any]] = []
    for tau in thresholds:
        m = compute_classification_metrics(y_test, y_prob, float(tau))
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


def build_summary_table(
    cv_records: dict[str, dict[str, Any]],
    test_records: dict[str, dict[str, Any]],
    df_stability: pd.DataFrame,
) -> pd.DataFrame:
    """Create unified comparison DataFrame across Baseline, Random Search, and Optuna TPE."""
    rows: list[dict[str, Any]] = []
    for method in ["Baseline", "Random Search", "Optuna TPE"]:
        cv = cv_records[method]
        te = test_records[method]
        sub = df_stability[df_stability["method"] == method]

        rows.append(
            {
                "method": method,
                "n_estimators": cv["n_estimators"],
                "max_depth": "None" if cv["max_depth"] is None else int(cv["max_depth"]),
                "min_samples_split": int(cv["min_samples_split"]),
                "min_samples_leaf": int(cv["min_samples_leaf"]),
                "max_features": cv["max_features"]
                if isinstance(cv["max_features"], str)
                else round(float(cv["max_features"]), 4),
                "class_weight_pos": "None"
                if cv["class_weight_pos"] is None
                else round(float(cv["class_weight_pos"]), 4),
                "decision_threshold": round(float(cv["decision_threshold"]), 4),
                "f2_cv": round(float(cv["f2_cv"]), 4),
                "fpr_cv": round(float(cv["fpr_cv"]), 4),
                "roc_auc_cv": round(float(cv["roc_auc_cv"]), 4),
                "pr_auc_cv": round(float(cv["pr_auc_cv"]), 4),
                "expected_cost_cv": round(float(cv["expected_cost_cv"]), 4),
                "latency_ms_cv": round(float(cv["latency_ms"]), 2),
                "penalized_obj_cv": round(float(cv["penalized_obj"]), 4),
                "is_feasible_cv": bool(cv["is_feasible"]),
                "f2_test": round(float(te["f2_test"]), 4),
                "fpr_test": round(float(te["fpr_test"]), 4),
                "precision_test": round(float(te["precision_test"]), 4),
                "recall_test": round(float(te["recall_test"]), 4),
                "roc_auc_test": round(float(te["roc_auc_test"]), 4),
                "pr_auc_test": round(float(te["pr_auc_test"]), 4),
                "expected_cost_test": round(float(te["expected_cost_test"]), 4),
                "total_cost_test": int(round(float(te["total_cost_test"]))),
                "latency_ms_test": round(float(te["latency_ms_test"]), 2),
                "is_feasible_test": bool(te["is_feasible_test"]),
                "f2_test_mean_5seeds": round(float(sub["f2_test"].mean()), 4),
                "f2_test_std_5seeds": round(float(sub["f2_test"].std(ddof=1)), 4),
                "latency_ms_mean_5seeds": round(float(sub["latency_ms_test"].mean()), 2),
                "latency_ms_std_5seeds": round(float(sub["latency_ms_test"].std(ddof=1)), 2),
                "fpr_test_mean_5seeds": round(float(sub["fpr_test"].mean()), 4),
                "feasible_rate_5seeds": round(float(sub["is_feasible_test"].mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def build_best_config_payload(
    cv_records: dict[str, dict[str, Any]],
    test_records: dict[str, dict[str, Any]],
    df_trials_rs: pd.DataFrame,
    df_trials_tpe: pd.DataFrame,
    df_stability: pd.DataFrame,
) -> dict[str, Any]:
    """Assemble structured JSON summary for best configuration and comparisons."""
    base_te = test_records["Baseline"]
    rs_te = test_records["Random Search"]
    tpe_cv = cv_records["Optuna TPE"]
    tpe_te = test_records["Optuna TPE"]
    tpe_stab = df_stability[df_stability["method"] == "Optuna TPE"]

    return {
        "problem_constraints": {
            "max_latency_ms": MAX_LATENCY_MS,
            "max_fpr": MAX_FPR,
            "cost_fn_weight": COST_FN,
            "cost_fp_weight": COST_FP,
        },
        "best_method": "Optuna TPE",
        "best_params": {
            "n_estimators": int(tpe_cv["n_estimators"]),
            "max_depth": int(tpe_cv["max_depth"]),
            "min_samples_split": int(tpe_cv["min_samples_split"]),
            "min_samples_leaf": int(tpe_cv["min_samples_leaf"]),
            "max_features": round(float(tpe_cv["max_features"]), 4),
            "class_weight_pos": round(float(tpe_cv["class_weight_pos"]), 4),
            "decision_threshold": round(float(tpe_cv["decision_threshold"]), 4),
        },
        "cv_metrics": {
            "f2_cv": round(float(tpe_cv["f2_cv"]), 4),
            "fpr_cv": round(float(tpe_cv["fpr_cv"]), 4),
            "roc_auc_cv": round(float(tpe_cv["roc_auc_cv"]), 4),
            "pr_auc_cv": round(float(tpe_cv["pr_auc_cv"]), 4),
            "expected_cost_cv": round(float(tpe_cv["expected_cost_cv"]), 4),
            "latency_ms": round(float(tpe_cv["latency_ms"]), 2),
            "penalized_obj": round(float(tpe_cv["penalized_obj"]), 4),
            "is_feasible": bool(tpe_cv["is_feasible"]),
        },
        "test_metrics": {
            "f2_test": round(float(tpe_te["f2_test"]), 4),
            "fpr_test": round(float(tpe_te["fpr_test"]), 4),
            "precision_test": round(float(tpe_te["precision_test"]), 4),
            "recall_test": round(float(tpe_te["recall_test"]), 4),
            "roc_auc_test": round(float(tpe_te["roc_auc_test"]), 4),
            "pr_auc_test": round(float(tpe_te["pr_auc_test"]), 4),
            "expected_cost_test": round(float(tpe_te["expected_cost_test"]), 4),
            "total_cost_test": int(round(float(tpe_te["total_cost_test"]))),
            "latency_ms_test": round(float(tpe_te["latency_ms_test"]), 2),
            "is_feasible_test": bool(tpe_te["is_feasible_test"]),
            "confusion_matrix": {
                "tn": int(tpe_te["tn"]),
                "fp": int(tpe_te["fp"]),
                "fn": int(tpe_te["fn"]),
                "tp": int(tpe_te["tp"]),
            },
        },
        "stability_5seeds": {
            "seeds": STABILITY_SEEDS,
            "f2_mean": round(float(tpe_stab["f2_test"].mean()), 4),
            "f2_std": round(float(tpe_stab["f2_test"].std(ddof=1)), 4),
            "latency_ms_mean": round(float(tpe_stab["latency_ms_test"].mean()), 2),
            "latency_ms_std": round(float(tpe_stab["latency_ms_test"].std(ddof=1)), 2),
            "fpr_mean": round(float(tpe_stab["fpr_test"].mean()), 4),
            "feasible_rate": round(float(tpe_stab["is_feasible_test"].mean()), 2),
        },
        "comparison_highlights": {
            "feasible_trials_random_search": int(df_trials_rs["is_feasible"].sum()),
            "feasible_trials_optuna_tpe": int(df_trials_tpe["is_feasible"].sum()),
            "f2_test_baseline": round(float(base_te["f2_test"]), 4),
            "f2_test_random_search": round(float(rs_te["f2_test"]), 4),
            "f2_test_optuna_tpe": round(float(tpe_te["f2_test"]), 4),
            "f2_gain_vs_baseline": round(float(tpe_te["f2_test"] - base_te["f2_test"]), 4),
            "f2_gain_vs_random_search": round(float(tpe_te["f2_test"] - rs_te["f2_test"]), 4),
            "expected_cost_baseline": round(float(base_te["expected_cost_test"]), 4),
            "expected_cost_optuna_tpe": round(float(tpe_te["expected_cost_test"]), 4),
            "cost_reduction_pct_vs_baseline": round(
                float((base_te["expected_cost_test"] - tpe_te["expected_cost_test"]) / base_te["expected_cost_test"] * 100.0),
                2,
            ),
            "latency_ms_baseline": round(float(base_te["latency_ms_test"]), 2),
            "latency_ms_optuna_tpe": round(float(tpe_te["latency_ms_test"]), 2),
        },
    }
