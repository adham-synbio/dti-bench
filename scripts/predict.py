"""
predict.py
──────────
Predict binding probability for a single drug-target pair
(or a batch from a CSV) using a trained DTI model.

Usage:
    # Single pair
    python scripts/predict.py \
        --config     configs/benchmark.yaml \
        --checkpoint results/models/DAVIS_morgan_mlp.pth \
        --model      morgan_mlp \
        --smiles     "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(N)(=O)=O)C(F)(F)F" \
        --sequence   "MKKFFDSRREQGGSGLGSGSSGGGGSTSGLGSGYIGRVFGIGRQQVTVDEVLAEGGFAIVFLVRETSGNL..."

    # Batch from CSV (columns: smiles, sequence)
    python scripts/predict.py \
        --config     configs/benchmark.yaml \
        --checkpoint results/models/DAVIS_morgan_mlp.pth \
        --model      morgan_mlp \
        --input_csv  my_pairs.csv \
        --output_csv predictions.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dti_bench.models   import build_model, is_sklearn_model
from dti_bench.features import build_feature_matrix


def load_deep_model(
    model_name: str,
    checkpoint_path: str,
    drug_dim: int,
    target_dim: int,
    device: torch.device,
) -> torch.nn.Module:
    model = build_model(model_name, drug_dim=drug_dim, target_dim=target_dim)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def predict_pairs(
    smiles_list:  list[str],
    seq_list:     list[str],
    model_name:   str,
    checkpoint:   str,
    cfg:          dict,
) -> np.ndarray:
    """
    Return predicted binding probabilities for a list of (SMILES, sequence) pairs.
    """
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fc      = cfg["features"]
    drug_dim   = fc["morgan_bits"]
    target_dim = 20 if fc["target_encoder"] == "aac" else 147

    X = build_feature_matrix(
        drug_smiles    = smiles_list,
        target_seqs    = seq_list,
        drug_encoder   = fc["drug_encoder"],
        target_encoder = fc["target_encoder"],
        morgan_radius  = fc["morgan_radius"],
        morgan_bits    = fc["morgan_bits"],
    )

    if is_sklearn_model(model_name):
        import joblib
        sk_model = joblib.load(checkpoint)
        return sk_model.predict_proba(X)

    model = load_deep_model(model_name, checkpoint, drug_dim, target_dim, device)
    X_drug   = torch.tensor(X[:, :drug_dim],  dtype=torch.float32).to(device)
    X_target = torch.tensor(X[:, drug_dim:],  dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(X_drug, X_target).cpu().numpy()

    return 1 / (1 + np.exp(-logits))   # sigmoid → probability


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      type=str, required=True)
    parser.add_argument("--checkpoint",  type=str, required=True)
    parser.add_argument("--model",       type=str, required=True)
    parser.add_argument("--smiles",      type=str, default=None)
    parser.add_argument("--sequence",    type=str, default=None)
    parser.add_argument("--input_csv",   type=str, default=None)
    parser.add_argument("--output_csv",  type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        assert "smiles"   in df.columns, "CSV must have 'smiles' column"
        assert "sequence" in df.columns, "CSV must have 'sequence' column"
        smiles_list = df["smiles"].tolist()
        seq_list    = df["sequence"].tolist()
    elif args.smiles and args.sequence:
        smiles_list = [args.smiles]
        seq_list    = [args.sequence]
    else:
        print("Provide --smiles + --sequence OR --input_csv")
        sys.exit(1)

    probs = predict_pairs(smiles_list, seq_list, args.model, args.checkpoint, cfg)

    if args.input_csv and args.output_csv:
        df["binding_prob"] = probs
        df["prediction"]   = (probs >= 0.5).astype(int)
        df.to_csv(args.output_csv, index=False)
        print(f"Predictions saved → {args.output_csv}")
    else:
        for i, (smi, p) in enumerate(zip(smiles_list, probs)):
            label = "ACTIVE" if p >= 0.5 else "INACTIVE"
            print(f"Pair {i+1}: prob={p:.4f}  [{label}]")
            print(f"  SMILES: {smi[:60]}…")
