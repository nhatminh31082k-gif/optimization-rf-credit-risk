"""Cross-validation objective, constraint evaluation, and latency benchmarking."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BASELINE_CONFIG,
    COST_FN,
    COST_FP,
    CV_FOLDS,
    LAMBDA_FPR,
    LAMBDA_LATENCY,
    LATENCY_BATCH_SIZE,
    MAX_FPR,
    MAX_LATENCY_MS,
    N_JOBS,
    N_LATENCY_RUNS,
    SEED,
)


def build_rf_classifier(params: dict[str, Any], seed: int = SEED) -> RandomForestClassifier:
    """Instantiate a RandomForestClassifier from a hyperparameter dictionary."""
    w_pos = params.get("class_weight_pos")
    class_weight = None if w_pos is None else {0: 1.0, 1: float(w_pos)}

    max_depth = params.get("max_depth")
    max_depth_val = None if max_depth is None else int(max_depth)

    max_features = params.get("max_features", "sqrt")
    max_features_val = max_features if isinstance(max_features, str) else float(max_features)

    return RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=max_depth_val,
        min_samples_split=int(params["min_samples_split"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features=max_features_val,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=N_JOBS,
    )


def measure_inference_latency_ms(
    model: RandomForestClassifier,
    X_sample: np.ndarray,
    batch_size: int = LATENCY_BATCH_SIZE,
    n_runs: int = N_LATENCY_RUNS,
) -> float:
    """Measure average predict_proba latency (ms) over `n_runs` for `batch_size` samples."""
    if len(X_sample) >= batch_size:
        X_bench = X_sample[:batch_size]
    else:
        reps = int(np.ceil(batch_size / len(X_sample)))
        X_bench = np.tile(X_sample, (reps, 1))[:batch_size]

    # Single warmup call to initialize thread pool / CPU cache consistently
    _ = model.predict_proba(X_bench)

    timings_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model.predict_proba(X_bench)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return float(np.mean(timings_ms))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute F2, FPR, ROC-AUC, PR-AUC, financial cost, and confusion counts."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f2 = float(fbeta_score(y_true, y_pred, beta=2, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    expected_cost = float((COST_FN * fn + COST_FP * fp) / len(y_true))
    total_cost = float(COST_FN * fn + COST_FP * fp)

    return {
        "f2": f2,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "expected_cost": expected_cost,
        "total_cost": total_cost,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_penalized_objective(
    f2: float,
    latency_ms: float,
    fpr: float,
) -> dict[str, Any]:
    """Compute penalized minimization objective F_penalized(x) and constraint slacks."""
    g1_latency = float(latency_ms - MAX_LATENCY_MS)
    g2_fpr = float(fpr - MAX_FPR)

    norm_latency_viol = max(0.0, (latency_ms - MAX_LATENCY_MS) / MAX_LATENCY_MS)
    fpr_viol = max(0.0, fpr - MAX_FPR)

    penalty_latency = LAMBDA_LATENCY * (norm_latency_viol ** 2)
    penalty_fpr = LAMBDA_FPR * (fpr_viol ** 2)
    penalized_obj = float((1.0 - f2) + penalty_latency + penalty_fpr)
    is_feasible = bool(g1_latency <= 0.0 and g2_fpr <= 0.0)

    return {
        "penalized_obj": penalized_obj,
        "g1_latency": g1_latency,
        "g2_fpr": g2_fpr,
        "penalty_latency": float(penalty_latency),
        "penalty_fpr": float(penalty_fpr),
        "is_feasible": is_feasible,
    }


def evaluate_cv(
    params: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
    cv_folds: int = CV_FOLDS,
    return_oof: bool = False,
) -> dict[str, Any]:
    """Evaluate parameter vector x via 3-Fold Stratified CV on training data."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    threshold = float(params["decision_threshold"])

    fold_metrics: list[dict[str, Any]] = []
    fold_latencies: list[float] = []
    oof_probs = np.zeros(len(y_train), dtype=np.float64) if return_oof else None

    for tr_idx, va_idx in skf.split(X_train, y_train):
        model = build_rf_classifier(params, seed=seed)
        model.fit(X_train[tr_idx], y_train[tr_idx])

        y_prob = model.predict_proba(X_train[va_idx])[:, 1]
        if oof_probs is not None:
            oof_probs[va_idx] = y_prob

        fold_metrics.append(compute_classification_metrics(y_train[va_idx], y_prob, threshold))
        fold_latencies.append(measure_inference_latency_ms(model, X_train[va_idx]))

    f2_cv = float(np.mean([m["f2"] for m in fold_metrics]))
    fpr_cv = float(np.mean([m["fpr"] for m in fold_metrics]))
    precision_cv = float(np.mean([m["precision"] for m in fold_metrics]))
    recall_cv = float(np.mean([m["recall"] for m in fold_metrics]))
    f1_cv = float(np.mean([m["f1"] for m in fold_metrics]))
    roc_auc_cv = float(np.mean([m["roc_auc"] for m in fold_metrics]))
    pr_auc_cv = float(np.mean([m["pr_auc"] for m in fold_metrics]))
    expected_cost_cv = float(np.mean([m["expected_cost"] for m in fold_metrics]))
    latency_ms = float(np.mean(fold_latencies))

    penalty_info = compute_penalized_objective(f2_cv, latency_ms, fpr_cv)

    result = {
        "f2_cv": f2_cv,
        "fpr_cv": fpr_cv,
        "precision_cv": precision_cv,
        "recall_cv": recall_cv,
        "f1_cv": f1_cv,
        "roc_auc_cv": roc_auc_cv,
        "pr_auc_cv": pr_auc_cv,
        "expected_cost_cv": expected_cost_cv,
        "latency_ms": latency_ms,
        **penalty_info,
    }
    if oof_probs is not None:
        result["oof_probs"] = oof_probs
    return result


if __name__ == "__main__":
    from src.data_loader import get_train_test_split

    X_tr, _, y_tr, _, _ = get_train_test_split()
    baseline_res = evaluate_cv(BASELINE_CONFIG, X_tr, y_tr)
    print(
        f"Baseline CV -> F2={baseline_res['f2_cv']:.4f}, FPR={baseline_res['fpr_cv']:.4f}, "
        f"AUC={baseline_res['roc_auc_cv']:.4f}, Cost={baseline_res['expected_cost_cv']:.4f}, "
        f"Latency={baseline_res['latency_ms']:.2f}ms, Feasible={baseline_res['is_feasible']}"
    )
