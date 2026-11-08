"""End-to-end experiment runner: HPO, test evaluation, stability check, and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import optuna

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BASELINE_CONFIG,
    FIGURES_DIR,
    N_TRIALS,
    RESULTS_DIR,
    SEED,
    STABILITY_SEEDS,
)
from src.data_loader import get_train_test_split
from src.evaluate import (
    build_best_config_payload,
    build_summary_table,
    compute_threshold_sensitivity,
    evaluate_on_test,
    run_multiseed_stability,
)
from src.optimizers import (
    extract_params_from_record,
    run_baseline_cv,
    run_optuna_tpe,
    run_random_search,
)
from src.visualize import (
    plot_convergence,
    plot_pareto_f2_latency,
    plot_stability_boxplot,
    plot_threshold_cost_sensitivity,
)


def main() -> None:
    """Run complete optimization, evaluation, and visualization pipeline."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _ = get_train_test_split()

    # 1. Baseline & Constrained Optimization (3-Fold Stratified CV on Train)
    baseline_cv = run_baseline_cv(X_train, y_train, seed=SEED)
    df_trials_rs, best_rs = run_random_search(X_train, y_train, n_trials=N_TRIALS, seed=SEED)
    df_trials_tpe, best_tpe = run_optuna_tpe(X_train, y_train, n_trials=N_TRIALS, seed=SEED)

    df_trials_rs.to_csv(RESULTS_DIR / "trials_random_search.csv", index=False)
    df_trials_tpe.to_csv(RESULTS_DIR / "trials_optuna_tpe.csv", index=False)

    # 2. Independent Test Evaluation & 5-Seed Stability Analysis
    configs_by_method = {
        "Baseline": BASELINE_CONFIG,
        "Random Search": extract_params_from_record(best_rs),
        "Optuna TPE": extract_params_from_record(best_tpe),
    }
    cv_records = {
        "Baseline": baseline_cv,
        "Random Search": best_rs,
        "Optuna TPE": best_tpe,
    }
    test_records = {
        method: evaluate_on_test(cfg, X_train, y_train, X_test, y_test, seed=SEED)
        for method, cfg in configs_by_method.items()
    }

    df_stability = run_multiseed_stability(
        configs_by_method,
        X_train,
        y_train,
        X_test,
        y_test,
        seeds=STABILITY_SEEDS,
    )
    df_stability.to_csv(RESULTS_DIR / "stability_multiseed.csv", index=False)

    # 3. Summary CSV & Best Config JSON
    df_summary = build_summary_table(cv_records, test_records, df_stability)
    summary_path = RESULTS_DIR / "summary_comparison.csv"
    df_summary.to_csv(summary_path, index=False)

    best_payload = build_best_config_payload(
        cv_records,
        test_records,
        df_trials_rs,
        df_trials_tpe,
        df_stability,
    )
    best_config_path = RESULTS_DIR / "best_config.json"
    with open(best_config_path, "w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2, ensure_ascii=False)

    # 4. Generate 4 High-Resolution Figures (300 DPI)
    df_sensitivity = compute_threshold_sensitivity(
        configs_by_method["Optuna TPE"],
        X_train,
        y_train,
        X_test,
        y_test,
        seed=SEED,
    )
    plot_convergence(df_trials_rs, df_trials_tpe, baseline_cv, output_dir=FIGURES_DIR)
    plot_pareto_f2_latency(df_trials_rs, df_trials_tpe, baseline_cv, best_tpe, output_dir=FIGURES_DIR)
    plot_threshold_cost_sensitivity(
        df_sensitivity,
        optimal_threshold=float(configs_by_method["Optuna TPE"]["decision_threshold"]),
        output_dir=FIGURES_DIR,
    )
    plot_stability_boxplot(df_stability, output_dir=FIGURES_DIR)

    # 5. Print ONLY final summary results (no 40-trial table dumps)
    print("=== summary_comparison.csv ===")
    print(df_summary.to_string(index=False))
    print("\n=== best_config.json ===")
    print(json.dumps(best_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
