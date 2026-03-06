"""
metrics.py
──────────
Evaluation metrics for binary DTI classification.

Metrics:
  - AUROC          : Area Under ROC Curve    (primary, higher = better)
  - AUPRC          : Area Under PR Curve     (better for imbalanced data)
  - Accuracy        : at 0.5 threshold
  - F1              : harmonic mean precision/recall at 0.5 threshold
  - Concordance Index (CI) : classic DTI regression-style ranking metric
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
)
from scipy.stats import kendalltau


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute all DTI evaluation metrics.

    Args:
        y_true:    Ground truth binary labels (0/1).
        y_prob:    Predicted probabilities for class 1.
        threshold: Decision boundary for accuracy and F1.

    Returns:
        Dict with keys: auroc, auprc, accuracy, f1, ci
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    # Handle edge cases (all same class in small test sets)
    try:
        auroc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auroc = float("nan")

    try:
        auprc = average_precision_score(y_true, y_prob)
    except ValueError:
        auprc = float("nan")

    return {
        "auroc":    round(float(auroc), 4),
        "auprc":    round(float(auprc), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1":       round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ci":       round(float(concordance_index(y_true, y_prob)), 4),
    }


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Concordance Index (CI) — fraction of pairs correctly ranked.
    CI = 0.5 (random), CI = 1.0 (perfect).

    Uses Kendall's tau for efficiency on large arrays.
    """
    tau, _ = kendalltau(y_true, y_pred)
    return (tau + 1.0) / 2.0   # rescale from [-1,1] to [0,1]


def format_metrics_table(results: list[dict]) -> str:
    """
    Pretty-print a leaderboard table from a list of result dicts.
    Each dict must have: dataset, model, auroc, auprc, accuracy, f1, ci.
    """
    header = (
        f"{'Dataset':<14} {'Model':<18} "
        f"{'AUROC':>7} {'AUPRC':>7} {'Acc':>7} {'F1':>7} {'CI':>7}"
    )
    sep    = "─" * len(header)
    rows   = [header, sep]

    for r in sorted(results, key=lambda x: (-x.get("auroc", 0), x["model"])):
        rows.append(
            f"{r['dataset']:<14} {r['model']:<18} "
            f"{r.get('auroc', 0):>7.4f} {r.get('auprc', 0):>7.4f} "
            f"{r.get('accuracy', 0):>7.4f} {r.get('f1', 0):>7.4f} "
            f"{r.get('ci', 0):>7.4f}"
        )
    return "\n".join(rows)
