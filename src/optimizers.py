"""Baseline, Random Search, and Optuna TPE optimizers for joint HPO and threshold tuning."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BASELINE_CONFIG, N_TRIALS, RESULTS_DIR, SEARCH_SPACE, SEED
from src.objective import evaluate_cv

optuna.logging.set_verbosity(optuna.logging.WARNING)

PARAM_NAMES = [
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "max_features",
    "class_weight_pos",
    "decision_threshold",
]


def _suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample the 7 decision variables from Omega."""
    params: dict[str, Any] = {}
    for name in PARAM_NAMES:
        spec = SEARCH_SPACE[name]
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
        else:
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]))
    return params


def extract_params_from_record(record: dict[str, Any]) -> dict[str, Any]:
    """Extract clean 7-parameter config from a trial record."""
    return {
        "n_estimators": int(record["n_estimators"]),
        "max_depth": None if record["max_depth"] is None else int(record["max_depth"]),
        "min_samples_split": int(record["min_samples_split"]),
        "min_samples_leaf": int(record["min_samples_leaf"]),
        "max_features": record["max_features"] if isinstance(record["max_features"], str) else float(record["max_features"]),
        "class_weight_pos": None if record["class_weight_pos"] is None else float(record["class_weight_pos"]),
        "decision_threshold": float(record["decision_threshold"]),
    }


def run_baseline_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate default Random Forest baseline via 3-Fold Stratified CV."""
    metrics = evaluate_cv(BASELINE_CONFIG, X_train, y_train, seed=seed)
    return {
        "method": "Baseline",
        **BASELINE_CONFIG,
        **metrics,
    }


def _select_best_record(df_trials: pd.DataFrame) -> dict[str, Any]:
    """Select best feasible trial (max F2_cv); fallback to min penalized_obj if none feasible."""
    feasible_df = df_trials[df_trials["is_feasible"]]
    if not feasible_df.empty:
        best_idx = feasible_df["f2_cv"].idxmax()
    else:
        best_idx = df_trials["penalized_obj"].idxmin()
    return df_trials.loc[best_idx].to_dict()


def _run_optuna_study(
    method_name: str,
    sampler: optuna.samplers.BaseSampler,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run constrained HPO + threshold optimization with a given Optuna sampler."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial)
        metrics = evaluate_cv(params, X_train, y_train, seed=seed)
        record = {
            "trial_number": int(trial.number),
            "method": method_name,
            **params,
            **metrics,
        }
        records.append(record)
        return float(metrics["penalized_obj"])

    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    df_trials = pd.DataFrame(records)
    df_trials["best_so_far_obj"] = df_trials["penalized_obj"].cummin()

    feasible_f2 = np.where(df_trials["is_feasible"], df_trials["f2_cv"], np.nan)
    running_best_f2: list[float] = []
    cur_best = np.nan
    for val in feasible_f2:
        if not np.isnan(val):
            cur_best = val if np.isnan(cur_best) else max(cur_best, val)
        running_best_f2.append(cur_best)
    df_trials["best_so_far_feasible_f2"] = running_best_f2

    best_record = _select_best_record(df_trials)
    return df_trials, best_record


def run_random_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 40-trial Random Search over Omega."""
    sampler = optuna.samplers.RandomSampler(seed=seed)
    return _run_optuna_study("Random Search", sampler, X_train, y_train, n_trials=n_trials, seed=seed)


def run_optuna_tpe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 40-trial Optuna Multivariate TPE over Omega."""
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    return _run_optuna_study("Optuna TPE", sampler, X_train, y_train, n_trials=n_trials, seed=seed)


if __name__ == "__main__":
    from src.data_loader import get_train_test_split

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, _, y_tr, _, _ = get_train_test_split()

    base = run_baseline_cv(X_tr, y_tr, seed=SEED)
    df_rs, best_rs = run_random_search(X_tr, y_tr, n_trials=N_TRIALS, seed=SEED)
    df_tpe, best_tpe = run_optuna_tpe(X_tr, y_tr, n_trials=N_TRIALS, seed=SEED)

    df_rs.to_csv(RESULTS_DIR / "trials_random_search.csv", index=False)
    df_tpe.to_csv(RESULTS_DIR / "trials_optuna_tpe.csv", index=False)

    for label, rec in [("Baseline", base), ("Random Search", best_rs), ("Optuna TPE", best_tpe)]:
        print(
            f"{label:14s} | F2_cv={rec['f2_cv']:.4f} | FPR_cv={rec['fpr_cv']:.4f} | "
            f"Latency={rec['latency_ms']:.2f}ms | Feasible={rec['is_feasible']}"
        )
