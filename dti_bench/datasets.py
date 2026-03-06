"""
datasets.py
───────────
Load Drug-Target Interaction datasets from the Therapeutic Data Commons (TDC)
and return clean train / val / test DataFrames.

Each row in the returned DataFrames contains:
  - Drug        : SMILES string
  - Target      : amino acid sequence
  - Y           : binding label/score (binary 0/1 or continuous Kd/Ki)
  - Drug_ID     : unique drug identifier
  - Target_ID   : unique target identifier

Supported datasets:
  - DAVIS       binary labels  (Kd threshold = 30 nM)
  - KIBA        binary labels  (KIBA score threshold = 12.1)
  - BindingDB_Kd continuous Kd values
"""

from __future__ import annotations

import pandas as pd
from tdc.multi_pred import DTI


# Threshold used to binarize continuous binding scores
BINARIZE_THRESHOLDS = {
    "DAVIS":        30.0,    # Kd (nM): < 30 → active
    "KIBA":         12.1,    # KIBA score: > 12.1 → active
    "BindingDB_Kd": 1000.0,  # Kd (nM): < 1000 → active
}

# Datasets where lower score = stronger binding (needs inversion)
LOWER_IS_BETTER = {"DAVIS", "BindingDB_Kd"}


def load_dataset(
    name: str,
    split_method: str = "random",
    frac_train: float = 0.7,
    frac_val:   float = 0.1,
    frac_test:  float = 0.2,
    seed: int = 42,
    binarize: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Download (or load from cache) a TDC DTI dataset and return splits.

    Args:
        name:         Dataset name — "DAVIS", "KIBA", or "BindingDB_Kd".
        split_method: "random", "cold_drug", or "cold_target".
        frac_*:       Fraction of data for each split.
        seed:         Random seed for reproducibility.
        binarize:     Convert continuous scores to binary labels.

    Returns:
        (train_df, val_df, test_df)  each with columns:
        Drug, Target, Y, Drug_ID, Target_ID
    """
    print(f"\nLoading {name} …")
    data = DTI(name=name, path="data/tdc_cache")

    split = data.get_split(
        method=split_method,
        seed=seed,
        frac=[frac_train, frac_val, frac_test],
    )

    train_df = split["train"].copy()
    val_df   = split["valid"].copy()
    test_df  = split["test"].copy()

    if binarize:
        threshold = BINARIZE_THRESHOLDS.get(name, 0.5)
        lower_is_better = name in LOWER_IS_BETTER

        for df in (train_df, val_df, test_df):
            if lower_is_better:
                df["Y"] = (df["Y"] < threshold).astype(int)
            else:
                df["Y"] = (df["Y"] > threshold).astype(int)

    # Drop rows with missing SMILES or sequences
    for df in (train_df, val_df, test_df):
        df.dropna(subset=["Drug", "Target"], inplace=True)
        df.reset_index(drop=True, inplace=True)

    pos_rate = train_df["Y"].mean()
    print(
        f"  Train={len(train_df)}  Val={len(val_df)}  Test={len(test_df)}  "
        f"Positive rate={pos_rate:.2%}"
    )
    return train_df, val_df, test_df


def dataset_summary(name: str) -> dict:
    """Return basic statistics for a dataset without splitting."""
    data = DTI(name=name, path="data/tdc_cache")
    df   = data.get_data()
    return {
        "name":          name,
        "n_samples":     len(df),
        "n_drugs":       df["Drug_ID"].nunique(),
        "n_targets":     df["Target_ID"].nunique(),
        "y_mean":        round(float(df["Y"].mean()), 4),
        "y_std":         round(float(df["Y"].std()), 4),
    }
