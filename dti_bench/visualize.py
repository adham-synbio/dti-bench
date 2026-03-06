"""
visualize.py
────────────
Plotting utilities for DTI-Bench results.

Functions:
  plot_roc_curves      : Overlaid ROC curves for all models on one dataset
  plot_pr_curves       : Overlaid Precision-Recall curves
  plot_leaderboard     : Grouped bar chart of AUROC across datasets × models
  plot_metric_heatmap  : Heatmap of all metrics
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve


PALETTE = [
    "#1F6FEB", "#E8560A", "#2DA44E", "#A371F7",
    "#D29922", "#EA6045", "#238636", "#58A6FF",
]


# ── ROC curves ────────────────────────────────────────────────────────────────

def plot_roc_curves(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    dataset_name: str,
    output_dir: str,
) -> None:
    """
    Plot overlaid ROC curves.

    Args:
        predictions: {model_name: (y_true, y_prob)}
        dataset_name: Used in title and filename.
        output_dir: Where to save the PNG.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    for i, (model_name, (y_true, y_prob)) in enumerate(predictions.items()):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = np.trapz(tpr, fpr)
        ax.plot(
            fpr, tpr,
            color=PALETTE[i % len(PALETTE)],
            linewidth=2,
            label=f"{model_name}  (AUC={auc_val:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(f"ROC Curves — {dataset_name}", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{dataset_name}_roc.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  ROC plot saved → {path}")


# ── PR curves ─────────────────────────────────────────────────────────────────

def plot_pr_curves(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    dataset_name: str,
    output_dir: str,
) -> None:
    """Overlaid Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for i, (model_name, (y_true, y_prob)) in enumerate(predictions.items()):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = np.trapz(prec[::-1], rec[::-1])
        ax.plot(
            rec, prec,
            color=PALETTE[i % len(PALETTE)],
            linewidth=2,
            label=f"{model_name}  (AP={ap:.3f})",
        )

    baseline = np.mean(list(predictions.values())[0][0])
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1,
               alpha=0.5, label=f"Baseline (pos rate={baseline:.2f})")

    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"PR Curves — {dataset_name}", fontsize=13)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, f"{dataset_name}_pr.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  PR plot saved → {path}")


# ── Leaderboard bar chart ─────────────────────────────────────────────────────

def plot_leaderboard(results_df: pd.DataFrame, output_dir: str) -> None:
    """
    Grouped bar chart: x-axis = model, groups = dataset, y-axis = AUROC.

    Args:
        results_df: DataFrame with columns [dataset, model, auroc, auprc, ...]
        output_dir: Save location.
    """
    pivot   = results_df.pivot(index="model", columns="dataset", values="auroc")
    n_models  = len(pivot)
    n_datasets = len(pivot.columns)

    fig, ax = plt.subplots(figsize=(max(8, n_models * 1.5), 5))
    x       = np.arange(n_models)
    width   = 0.8 / n_datasets

    for i, dataset in enumerate(pivot.columns):
        offset = (i - n_datasets / 2 + 0.5) * width
        bars   = ax.bar(
            x + offset, pivot[dataset],
            width=width * 0.9,
            label=dataset,
            color=PALETTE[i % len(PALETTE)],
            alpha=0.85,
        )
        # Value labels on bars
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.005,
                    f"{h:.3f}",
                    ha="center", va="bottom", fontsize=8,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=15, ha="right", fontsize=11)
    ax.set_ylabel("AUROC", fontsize=12)
    ax.set_title("DTI-Bench Leaderboard — AUROC by Model and Dataset", fontsize=13)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(0.5, color="k", linestyle="--", linewidth=1, alpha=0.4)
    fig.tight_layout()

    path = os.path.join(output_dir, "leaderboard.png")
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Leaderboard chart saved → {path}")


# ── Metric heatmap ────────────────────────────────────────────────────────────

def plot_metric_heatmap(results_df: pd.DataFrame, output_dir: str) -> None:
    """
    Heatmap of all metrics for a quick full-picture view.
    Rows = model × dataset combinations, columns = metrics.
    """
    metric_cols = ["auroc", "auprc", "accuracy", "f1", "ci"]
    available   = [c for c in metric_cols if c in results_df.columns]

    df = results_df.copy()
    df["run"] = df["model"] + " / " + df["dataset"]
    df = df.set_index("run")[available]

    fig, ax = plt.subplots(figsize=(len(available) * 1.4, max(4, len(df) * 0.55)))
    sns.heatmap(
        df,
        annot=True,
        fmt=".3f",
        cmap="YlGn",
        vmin=0.5, vmax=1.0,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_title("DTI-Bench — All Metrics", fontsize=13)
    ax.set_xlabel("")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()

    path = os.path.join(output_dir, "metrics_heatmap.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Heatmap saved → {path}")
