"""
run_benchmark.py
────────────────
Run the full DTI benchmark: train all models on all datasets,
evaluate on test sets, and save a results table + plots.

Usage:
    # Run everything from config
    python scripts/run_benchmark.py --config configs/benchmark.yaml

    # Quick single run
    python scripts/run_benchmark.py --config configs/benchmark.yaml \
        --datasets DAVIS --models morgan_mlp rf

    # Dry run (load data + featurize, skip training)
    python scripts/run_benchmark.py --config configs/benchmark.yaml --dry_run
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dti_bench.datasets   import load_dataset
from dti_bench.models     import build_model, is_sklearn_model
from dti_bench.trainer    import (
    train_deep_model, eval_deep_model,
    train_sklearn_model, eval_sklearn_model,
    _build_tensors,
)
from dti_bench.metrics    import compute_metrics, format_metrics_table
from dti_bench.visualize  import (
    plot_roc_curves, plot_pr_curves,
    plot_leaderboard, plot_metric_heatmap,
)
from dti_bench.features   import build_feature_matrix


def run_benchmark(cfg: dict, datasets: list[str], models: list[str], dry_run: bool = False) -> None:
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = cfg["output"]["results_dir"]
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nDevice   : {device}")
    print(f"Datasets : {datasets}")
    print(f"Models   : {models}")
    print(f"Output   : {out_dir}\n")
    print("=" * 65)

    all_results  = []     # list of metric dicts for leaderboard
    # predictions[dataset][model] = (y_true, y_prob) for ROC/PR curves
    predictions: dict[str, dict] = {}

    for dataset_name in datasets:
        print(f"\n{'─'*65}")
        print(f"DATASET: {dataset_name}")
        print(f"{'─'*65}")

        sc = cfg["split"]
        train_df, val_df, test_df = load_dataset(
            name         = dataset_name,
            split_method = sc["method"],
            frac_train   = sc["frac_train"],
            frac_val     = sc["frac_val"],
            frac_test    = sc["frac_test"],
            seed         = sc["seed"],
        )

        if dry_run:
            print("  [DRY RUN] Data loaded successfully. Skipping training.")
            continue

        predictions[dataset_name] = {}

        for model_name in models:
            print(f"\n  MODEL: {model_name}")
            t0 = time.time()

            fc         = cfg["features"]
            drug_dim   = fc["morgan_bits"]
            target_enc = fc["target_encoder"]
            # Determine target feature dim from encoder
            target_dim = 20 if target_enc == "aac" else 147

            model = build_model(model_name, drug_dim=drug_dim, target_dim=target_dim)

            # ── Train ────────────────────────────────────────────────
            save_dir = cfg["output"].get("models_dir") if cfg["output"]["save_models"] else None

            if is_sklearn_model(model_name):
                train_result = train_sklearn_model(
                    model, train_df, val_df, cfg,
                    model_name=f"{dataset_name}_{model_name}",
                    save_dir=save_dir,
                )
            else:
                train_result = train_deep_model(
                    model, train_df, val_df, cfg,
                    device=device,
                    model_name=f"{dataset_name}_{model_name}",
                    save_dir=save_dir,
                )

            trained_model = train_result["model"]

            # ── Test evaluation ──────────────────────────────────────
            if is_sklearn_model(model_name):
                test_metrics = eval_sklearn_model(trained_model, test_df, cfg)
                # Collect probabilities for ROC/PR curves
                X_test = build_feature_matrix(
                    drug_smiles    = test_df["Drug"].tolist(),
                    target_seqs    = test_df["Target"].tolist(),
                    drug_encoder   = fc["drug_encoder"],
                    target_encoder = fc["target_encoder"],
                    morgan_radius  = fc["morgan_radius"],
                    morgan_bits    = fc["morgan_bits"],
                )
                test_probs = trained_model.predict_proba(X_test)
            else:
                test_metrics = eval_deep_model(trained_model, test_df, cfg, device)
                # Get raw probabilities
                trained_model.eval()
                with torch.no_grad():
                    X_drug, X_tgt, _ = _build_tensors(test_df, cfg)
                    logits = trained_model(
                        X_drug.to(device), X_tgt.to(device)
                    ).cpu().numpy()
                test_probs = 1 / (1 + np.exp(-logits))

            elapsed = time.time() - t0
            record  = {
                "dataset": dataset_name,
                "model":   model_name,
                **test_metrics,
                "train_time_s": round(elapsed, 1),
            }
            all_results.append(record)
            predictions[dataset_name][model_name] = (
                test_df["Y"].values,
                test_probs,
            )

            print(
                f"  TEST → auroc={test_metrics['auroc']:.4f}  "
                f"auprc={test_metrics['auprc']:.4f}  "
                f"f1={test_metrics['f1']:.4f}  "
                f"ci={test_metrics['ci']:.4f}  "
                f"[{elapsed:.0f}s]"
            )

        # ── Per-dataset plots ─────────────────────────────────────────
        if predictions.get(dataset_name):
            plot_out = os.path.join(out_dir, "plots")
            plot_roc_curves(predictions[dataset_name], dataset_name, plot_out)
            plot_pr_curves( predictions[dataset_name], dataset_name, plot_out)

    # ── Global summary ────────────────────────────────────────────────────────
    if not all_results:
        print("\nNo results generated (dry run or no data).")
        return

    results_df = pd.DataFrame(all_results)

    # Save CSV
    csv_path = os.path.join(out_dir, "benchmark_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved → {csv_path}")

    # Print leaderboard table
    print(f"\n{'='*65}")
    print("LEADERBOARD (sorted by AUROC)")
    print(f"{'='*65}")
    print(format_metrics_table(all_results))

    # Global plots
    plot_out = os.path.join(out_dir, "plots")
    plot_leaderboard(results_df, plot_out)
    plot_metric_heatmap(results_df, plot_out)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DTI-Bench: Drug-Target Interaction Benchmark")
    parser.add_argument("--config",   type=str, default="configs/benchmark.yaml")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Override datasets (e.g. --datasets DAVIS KIBA)")
    parser.add_argument("--models",   nargs="+", default=None,
                        help="Override models  (e.g. --models morgan_mlp rf)")
    parser.add_argument("--dry_run",  action="store_true",
                        help="Load data only, skip training")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    datasets = args.datasets or cfg["datasets"]
    models   = args.models   or cfg["models"]

    run_benchmark(cfg, datasets, models, dry_run=args.dry_run)
