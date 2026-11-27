"""Global configuration, deterministic optimization bounds, constraints, and paths."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "credit_risk_uci.csv"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

# Reproducibility and data split
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
OPT_SEEDS = [42, 100, 2024]
STABILITY_SEEDS = [42, 100, 2024, 777, 999]

# Optimization budget per seed per method
N_TRIALS = 40

# 100% deterministic structural & business constraints: g1(x) <= 0 and g2(x) <= 0
# Surveyed over 60 random samples in Omega:
#   - Baseline_Default ~ 463k nodes, Baseline_Balanced ~ 519k nodes (infeasible)
#   - MAX_TOTAL_NODES = 100,000 yields ~58.3% node-feasible and ~38.3% jointly feasible
MAX_TOTAL_NODES = 100_000
MAX_FPR = 0.22

# Quadratic exterior penalty coefficients for F_penalized(x)
LAMBDA_NODES = 5.0
LAMBDA_FPR = 10.0

# Asymmetric financial loss weights: Cost = (5 * FN + 1 * FP) / N
COST_FN = 5.0
COST_FP = 1.0

# Single-thread inference latency benchmarking (for reporting only; NOT in objective)
LATENCY_N_WARMUP = 3
N_LATENCY_RUNS = 20
LATENCY_BATCH_SIZE = 6000
LATENCY_N_JOBS = 1
N_JOBS = -1  # Used only for deterministic parallel RF fitting

# Decision variable bounds Omega (7 decision variables)
SEARCH_SPACE = {
    "n_estimators": {"type": "int", "low": 50, "high": 250},
    "max_depth": {"type": "int", "low": 4, "high": 25},
    "min_samples_split": {"type": "int", "low": 2, "high": 30},
    "min_samples_leaf": {"type": "int", "low": 1, "high": 20},
    "max_features": {"type": "float", "low": 0.2, "high": 1.0},
    "class_weight_pos": {"type": "float", "low": 1.0, "high": 6.0},
    "decision_threshold": {"type": "float", "low": 0.20, "high": 0.80},
}

# Baseline 1: Default Random Forest (unweighted, threshold 0.50)
BASELINE_DEFAULT_CONFIG = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight_pos": None,
    "decision_threshold": 0.50,
}

# Baseline 2: Default Random Forest with simple class-imbalance weighting (threshold 0.50)
BASELINE_BALANCED_CONFIG = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "class_weight_pos": "balanced",
    "decision_threshold": 0.50,
}

# Backwards-compatible alias
BASELINE_CONFIG = BASELINE_DEFAULT_CONFIG
