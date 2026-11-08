"""Data loading, target standardization, and stratified train/test splitting."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PATH, SEED, TEST_SIZE


def load_dataset(data_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load credit risk dataset, drop ID column if present, standardize target."""
    df = pd.read_csv(data_path)

    # Drop any explicit ID / index columns if present
    id_candidates = [col for col in df.columns if col.strip().lower() in {"id", "unnamed: 0", "customer_id"}]
    if id_candidates:
        df = df.drop(columns=id_candidates)

    # Standardize the last column as integer binary 'target' (0/1)
    target_col = df.columns[-1]
    if target_col != "target":
        df = df.rename(columns={target_col: "target"})
    df["target"] = df["target"].astype(int)

    return df


def get_train_test_split(
    data_path: Path | str = DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return stratified Train/Test numpy arrays (float32 features, int64 labels)."""
    df = load_dataset(data_path)
    feature_names = [col for col in df.columns if col != "target"]

    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, cols = get_train_test_split()
    print(
        f"Loaded {len(cols)} features | Train: {X_tr.shape} (default={y_tr.mean():.4f}) | "
        f"Test: {X_te.shape} (default={y_te.mean():.4f})"
    )
