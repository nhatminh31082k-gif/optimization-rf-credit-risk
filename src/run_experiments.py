"""End-to-end deterministic multi-seed experiment runner: HPO, evaluation, stability, verification, and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import optuna

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BASELINE_BALANCED_CONFIG,
    BASELINE_DEFAULT_CONFIG,
    FIGURES_DIR,
    N_TRIALS,
    OPT_SEEDS,
    RESULTS_DIR,
    SEED,
    STABILITY_SEEDS,
)
from src.data_loader import get_train_test_split
from src.evaluate import (
    METHOD_ORDER,
    build_best_config_payload,
    build_opt_runs_table,
    build_summary_table,
    compute_threshold_sensitivity,
    evaluate_on_test_cached,
    run_multiseed_stability,
    select_winning_method,
)
from src.optimizers import (
    extract_params_from_record,
    run_multiseed_optimization,
    verify_startup_trials_match,
)
from src.visualize import (
    plot_convergence,
    plot_pareto_f2_latency,
    plot_stability_boxplot,
    plot_threshold_cost_sensitivity,
)


def main() -> None:
    """Run complete deterministic optimization, multi-seed evaluation, verification, and plotting pipeline."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _ = get_train_test_split()

    # 1. Multi-seed Optimization (3 optimization seeds: [42, 100, 2024], 40 trials each)
    opt_out = run_multiseed_optimization(X_train, y_train, seeds=OPT_SEEDS, n_trials=N_TRIALS)
    df_trials_rs = opt_out["df_trials_rs"]
    df_trials_tpe = opt_out["df_trials_tpe"]
    best_by_method_seed = opt_out["best_by_method_seed"]

    df_trials_rs.to_csv(RESULTS_DIR / "trials_random_search.csv", index=False)
    df_trials_tpe.to_csv(RESULTS_DIR / "trials_optuna_tpe.csv", index=False)

    # 2. Mandatory Cross-Check: Startup trials 0..9 must match 100% across all seeds
    startup_verification = verify_startup_trials_match(df_trials_rs, df_trials_tpe, seeds=OPT_SEEDS, n_startup=10)
    if not startup_verification["all_passed"]:
        raise RuntimeError(f"Startup trials 0..9 mismatch detected: {startup_verification}")

    # 3. Single-source-of-truth Independent Test Evaluation (cached per (config, seed))
    test_cache: dict[tuple[tuple[Any, ...], int], dict[str, Any]] = {}
    test_by_method_seed: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in METHOD_ORDER}
    for method in METHOD_ORDER:
        for seed in OPT_SEEDS:
            cfg = extract_params_from_record(best_by_method_seed[method][seed])
            test_by_method_seed[method][seed] = evaluate_on_test_cached(
                cfg, X_train, y_train, X_test, y_test, seed=seed, cache=test_cache
            )

    df_opt_runs = build_opt_runs_table(best_by_method_seed, test_by_method_seed, seeds=OPT_SEEDS)
    df_opt_runs.to_csv(RESULTS_DIR / "opt_multiseed_runs.csv", index=False)

    # 4. Dynamic Winning Method Selection (NO hardcoding)
    winning_method = select_winning_method(df_opt_runs)

    # 5. 5-Seed RF Stability on Representative (seed=42) Configs (reusing cached seed=42 Test eval!)
    rep_configs = {
        "Baseline_Default": BASELINE_DEFAULT_CONFIG,
        "Baseline_Balanced": BASELINE_BALANCED_CONFIG,
        "Random Search": extract_params_from_record(best_by_method_seed["Random Search"][SEED]),
        "Optuna TPE": extract_params_from_record(best_by_method_seed["Optuna TPE"][SEED]),
    }
    df_stability = run_multiseed_stability(
        rep_configs,
        X_train,
        y_train,
        X_test,
        y_test,
        seeds=STABILITY_SEEDS,
        cache=test_cache,
    )
    df_stability.to_csv(RESULTS_DIR / "stability_multiseed.csv", index=False)

    # 6. Unified Summary CSV & Best Config JSON
    df_summary = build_summary_table(df_opt_runs, df_stability, rep_seed=SEED)
    df_summary.to_csv(RESULTS_DIR / "summary_comparison.csv", index=False)

    best_payload = build_best_config_payload(
        winning_method=winning_method,
        df_opt_runs=df_opt_runs,
        best_by_method_seed=best_by_method_seed,
        test_by_method_seed=test_by_method_seed,
        df_stability=df_stability,
        startup_verification=startup_verification,
        rep_seed=SEED,
    )
    with open(RESULTS_DIR / "best_config.json", "w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2, ensure_ascii=False)

    # 7. OOF Train Threshold Sensitivity (ZERO test leakage!) & 4 Figures (300 DPI)
    df_sensitivity = compute_threshold_sensitivity(
        rep_configs[winning_method],
        X_train,
        y_train,
        seed=SEED,
    )
    df_sensitivity.to_csv(RESULTS_DIR / "threshold_sensitivity_oof.csv", index=False)

    plot_convergence(
        df_trials_rs,
        df_trials_tpe,
        baseline_def_cv=best_by_method_seed["Baseline_Default"][SEED],
        baseline_bal_cv=best_by_method_seed["Baseline_Balanced"][SEED],
        output_dir=FIGURES_DIR,
    )
    plot_pareto_f2_latency(
        df_trials_rs[df_trials_rs["opt_seed"] == SEED],
        df_trials_tpe[df_trials_tpe["opt_seed"] == SEED],
        baseline_def_cv=best_by_method_seed["Baseline_Default"][SEED],
        baseline_bal_cv=best_by_method_seed["Baseline_Balanced"][SEED],
        best_winner_cv=best_by_method_seed[winning_method][SEED],
        winning_method=winning_method,
        output_dir=FIGURES_DIR,
    )
    plot_threshold_cost_sensitivity(
        df_sensitivity,
        optimal_threshold=float(rep_configs[winning_method]["decision_threshold"]),
        winning_method=winning_method,
        output_dir=FIGURES_DIR,
    )
    plot_stability_boxplot(df_stability, output_dir=FIGURES_DIR)

    # 8. Print Verification & Final Summary
    print("=== STARTUP TRIALS 0..9 VERIFICATION (ALL 3 SEEDS) ===")
    print(json.dumps(startup_verification, indent=2, ensure_ascii=False))
    print("\n=== opt_multiseed_runs.csv (Per-Seed Breakdown) ===")
    cols_runs = [
        "method", "opt_seed", "feasible_trials", "feasible_rate", "f2_cv",
        "total_nodes_cv", "f2_test", "fpr_test", "roc_auc_test", "pr_auc_test",
        "total_nodes_test", "latency_ms_test", "is_feasible_test", "search_runtime_sec",
    ]
    print(df_opt_runs[cols_runs].to_string(index=False))
    print("\n=== summary_comparison.csv (3-Seed Mean ± Std) ===")
    cols_summ = [
        "method", "best_f2_cv_mean", "best_f2_cv_std", "feasible_rate_mean", "feasible_rate_std",
        "f2_test_mean", "f2_test_std", "roc_auc_test_mean", "pr_auc_test_mean",
        "total_nodes_test_mean", "latency_ms_test_mean", "search_runtime_sec_mean",
    ]
    print(df_summary[cols_summ].to_string(index=False))
    print("\n=== best_config.json ===")
    print(json.dumps(best_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
