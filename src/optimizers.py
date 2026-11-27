"""Baselines, multi-seed Random Search, and Optuna Multivariate TPE optimizers."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BASELINE_BALANCED_CONFIG,
    BASELINE_DEFAULT_CONFIG,
    N_TRIALS,
    OPT_SEEDS,
    RESULTS_DIR,
    SEARCH_SPACE,
    SEED,
)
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
    """Extract clean 7-parameter config from a trial or baseline record."""
    raw_depth = record.get("max_depth")
    if raw_depth is None or (isinstance(raw_depth, float) and np.isnan(raw_depth)) or str(raw_depth) == "None":
        max_depth = None
    else:
        max_depth = int(raw_depth)

    raw_w = record.get("class_weight_pos")
    if raw_w is None or (isinstance(raw_w, float) and np.isnan(raw_w)) or str(raw_w) == "None":
        class_weight_pos: Any = None
    elif isinstance(raw_w, str) and raw_w.lower() == "balanced":
        class_weight_pos = "balanced"
    else:
        class_weight_pos = float(raw_w)

    raw_mf = record.get("max_features")
    max_features: Any = raw_mf if isinstance(raw_mf, str) else float(raw_mf)

    return {
        "n_estimators": int(record["n_estimators"]),
        "max_depth": max_depth,
        "min_samples_split": int(record["min_samples_split"]),
        "min_samples_leaf": int(record["min_samples_leaf"]),
        "max_features": max_features,
        "class_weight_pos": class_weight_pos,
        "decision_threshold": float(record["decision_threshold"]),
    }


def run_baseline_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: dict[str, Any] = BASELINE_DEFAULT_CONFIG,
    method_name: str = "Baseline_Default",
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate a baseline RF configuration via 3-Fold Stratified CV and log runtime."""
    t0 = time.perf_counter()
    metrics = evaluate_cv(config, X_train, y_train, seed=seed, measure_latency=True)
    elapsed_pure = max(0.0, (time.perf_counter() - t0) - float(metrics["latency_bench_sec"]))
    metrics_clean = {k: v for k, v in metrics.items() if k != "latency_bench_sec"}
    return {
        "opt_seed": int(seed),
        "method": method_name,
        **config,
        **metrics_clean,
        "search_runtime_sec": float(elapsed_pure),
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
) -> tuple[pd.DataFrame, dict[str, Any], float]:
    """Run constrained HPO + threshold optimization with a deterministic objective."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records: list[dict[str, Any]] = []
    total_bench_sec = 0.0

    def objective(trial: optuna.Trial) -> float:
        nonlocal total_bench_sec
        params = _suggest_params(trial)
        metrics = evaluate_cv(params, X_train, y_train, seed=seed, measure_latency=True)
        total_bench_sec += float(metrics["latency_bench_sec"])
        metrics_clean = {k: v for k, v in metrics.items() if k != "latency_bench_sec"}
        record = {
            "opt_seed": int(seed),
            "trial_number": int(trial.number),
            "method": method_name,
            **params,
            **metrics_clean,
        }
        records.append(record)
        return float(metrics["penalized_obj"])

    study = optuna.create_study(direction="minimize", sampler=sampler)
    t_start = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    search_runtime_sec = max(0.0, (time.perf_counter() - t_start) - total_bench_sec)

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
    best_record["search_runtime_sec"] = float(search_runtime_sec)
    best_record["feasible_trials"] = int(df_trials["is_feasible"].sum())
    best_record["feasible_rate"] = float(df_trials["is_feasible"].mean())
    return df_trials, best_record, float(search_runtime_sec)


def run_random_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any], float]:
    """Run Random Search over Omega with deterministic constrained objective."""
    sampler = optuna.samplers.RandomSampler(seed=seed)
    return _run_optuna_study("Random Search", sampler, X_train, y_train, n_trials=n_trials, seed=seed)


def run_optuna_tpe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any], float]:
    """Run Optuna Multivariate TPE over Omega with deterministic constrained objective."""
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    return _run_optuna_study("Optuna TPE", sampler, X_train, y_train, n_trials=n_trials, seed=seed)


def run_multiseed_optimization(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seeds: list[int] = OPT_SEEDS,
    n_trials: int = N_TRIALS,
) -> dict[str, Any]:
    """Run Baseline_Default, Baseline_Balanced, Random Search, and Optuna TPE across OPT_SEEDS."""
    rs_dfs: list[pd.DataFrame] = []
    tpe_dfs: list[pd.DataFrame] = []
    best_by_method_seed: dict[str, dict[int, dict[str, Any]]] = {
        "Baseline_Default": {},
        "Baseline_Balanced": {},
        "Random Search": {},
        "Optuna TPE": {},
    }

    for seed in seeds:
        base_def = run_baseline_cv(
            X_train, y_train, config=BASELINE_DEFAULT_CONFIG, method_name="Baseline_Default", seed=seed
        )
        base_def["feasible_trials"] = int(base_def["is_feasible"])
        base_def["feasible_rate"] = float(base_def["is_feasible"])
        best_by_method_seed["Baseline_Default"][seed] = base_def

        base_bal = run_baseline_cv(
            X_train, y_train, config=BASELINE_BALANCED_CONFIG, method_name="Baseline_Balanced", seed=seed
        )
        base_bal["feasible_trials"] = int(base_bal["is_feasible"])
        base_bal["feasible_rate"] = float(base_bal["is_feasible"])
        best_by_method_seed["Baseline_Balanced"][seed] = base_bal

        df_rs, best_rs, _ = run_random_search(X_train, y_train, n_trials=n_trials, seed=seed)
        df_tpe, best_tpe, _ = run_optuna_tpe(X_train, y_train, n_trials=n_trials, seed=seed)

        rs_dfs.append(df_rs)
        tpe_dfs.append(df_tpe)
        best_by_method_seed["Random Search"][seed] = best_rs
        best_by_method_seed["Optuna TPE"][seed] = best_tpe

    return {
        "df_trials_rs": pd.concat(rs_dfs, ignore_index=True),
        "df_trials_tpe": pd.concat(tpe_dfs, ignore_index=True),
        "best_by_method_seed": best_by_method_seed,
    }


def verify_startup_trials_match(
    df_rs: pd.DataFrame,
    df_tpe: pd.DataFrame,
    seeds: list[int] = OPT_SEEDS,
    n_startup: int = 10,
) -> dict[str, Any]:
    """Verify 100% identical params, f2_cv, total_nodes, and is_feasible on startup trials 0..9."""
    details: list[dict[str, Any]] = []
    all_passed = True

    for seed in seeds:
        sub_rs = df_rs[(df_rs["opt_seed"] == seed) & (df_rs["trial_number"] < n_startup)].sort_values("trial_number").reset_index(drop=True)
        sub_tpe = df_tpe[(df_tpe["opt_seed"] == seed) & (df_tpe["trial_number"] < n_startup)].sort_values("trial_number").reset_index(drop=True)

        params_ok = all(np.allclose(sub_rs[p].to_numpy(dtype=float), sub_tpe[p].to_numpy(dtype=float), rtol=0, atol=1e-12) for p in PARAM_NAMES)
        f2_ok = bool(np.allclose(sub_rs["f2_cv"].to_numpy(dtype=float), sub_tpe["f2_cv"].to_numpy(dtype=float), rtol=0, atol=1e-12))
        nodes_ok = bool(np.allclose(sub_rs["total_nodes"].to_numpy(dtype=float), sub_tpe["total_nodes"].to_numpy(dtype=float), rtol=0, atol=1e-12))
        feas_ok = bool((sub_rs["is_feasible"].to_numpy(dtype=bool) == sub_tpe["is_feasible"].to_numpy(dtype=bool)).all())
        obj_ok = bool(np.allclose(sub_rs["penalized_obj"].to_numpy(dtype=float), sub_tpe["penalized_obj"].to_numpy(dtype=float), rtol=0, atol=1e-12))

        seed_passed = bool(len(sub_rs) == n_startup and len(sub_tpe) == n_startup and params_ok and f2_ok and nodes_ok and feas_ok and obj_ok)
        all_passed = all_passed and seed_passed
        details.append(
            {
                "opt_seed": int(seed),
                "n_checked": int(min(len(sub_rs), len(sub_tpe))),
                "params_exact_match": params_ok,
                "f2_cv_exact_match": f2_ok,
                "total_nodes_exact_match": nodes_ok,
                "is_feasible_exact_match": feas_ok,
                "penalized_obj_exact_match": obj_ok,
                "passed": seed_passed,
            }
        )

    return {"all_passed": all_passed, "per_seed": details}


if __name__ == "__main__":
    from src.data_loader import get_train_test_split

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, _, y_tr, _, _ = get_train_test_split()
    out = run_multiseed_optimization(X_tr, y_tr, seeds=OPT_SEEDS, n_trials=N_TRIALS)
    out["df_trials_rs"].to_csv(RESULTS_DIR / "trials_random_search.csv", index=False)
    out["df_trials_tpe"].to_csv(RESULTS_DIR / "trials_optuna_tpe.csv", index=False)
    check = verify_startup_trials_match(out["df_trials_rs"], out["df_trials_tpe"], seeds=OPT_SEEDS)
    print("Startup trials 0..9 verification:", check)
