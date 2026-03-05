"""
trainer.py
──────────
Training and evaluation logic for both deep learning and sklearn DTI models.

Deep models:
  - Binary cross-entropy loss + AdamW optimizer
  - Early stopping on validation AUROC
  - Returns best-checkpoint predictions on test set

Sklearn models (RF, XGBoost):
  - Fit on concatenated train features
  - Evaluate directly on val and test
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from sklearn.base import BaseEstimator

from .features  import build_feature_matrix
from .metrics   import compute_metrics
from .models    import is_sklearn_model


# ── Dataset builder ───────────────────────────────────────────────────────────

def _build_tensors(
    df: pd.DataFrame,
    cfg: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Featurize a DataFrame and return (drug_feat, target_feat, labels) tensors.
    """
    fc  = cfg["features"]
    X_d = build_feature_matrix(
        drug_smiles    = df["Drug"].tolist(),
        target_seqs    = df["Target"].tolist(),
        drug_encoder   = fc["drug_encoder"],
        target_encoder = fc["target_encoder"],
        morgan_radius  = fc["morgan_radius"],
        morgan_bits    = fc["morgan_bits"],
    )
    # Split back into drug and target parts for dual-input models
    drug_dim   = fc["morgan_bits"]
    X_drug     = torch.tensor(X_d[:, :drug_dim],  dtype=torch.float32)
    X_target   = torch.tensor(X_d[:, drug_dim:],  dtype=torch.float32)
    y          = torch.tensor(df["Y"].values,      dtype=torch.float32)
    return X_drug, X_target, y


# ── Deep model trainer ────────────────────────────────────────────────────────

def train_deep_model(
    model:      nn.Module,
    train_df:   pd.DataFrame,
    val_df:     pd.DataFrame,
    cfg:        dict,
    device:     torch.device,
    model_name: str = "model",
    save_dir:   str | None = None,
) -> dict:
    """
    Train a PyTorch DTI model and return val + test metrics.

    Returns:
        dict with val_auroc, best_epoch, and the trained model.
    """
    tc = cfg["training"]

    # ── Featurize ──────────────────────────────────────────────────
    print(f"  Featurizing train ({len(train_df)}) and val ({len(val_df)}) …")
    X_drug_tr, X_tgt_tr, y_tr = _build_tensors(train_df, cfg)
    X_drug_va, X_tgt_va, y_va = _build_tensors(val_df,   cfg)

    train_loader = DataLoader(
        TensorDataset(X_drug_tr, X_tgt_tr, y_tr),
        batch_size=tc["batch_size"],
        shuffle=True,
        num_workers=tc["num_workers"],
    )

    model     = model.to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=tc["learning_rate"],
        weight_decay=tc["weight_decay"],
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_auroc   = 0.0
    best_state   = None
    best_epoch   = 0
    no_improve   = 0

    # ── Epoch loop ──────────────────────────────────────────────────
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        epoch_loss = 0.0

        for drug_b, tgt_b, y_b in train_loader:
            drug_b = drug_b.to(device)
            tgt_b  = tgt_b.to(device)
            y_b    = y_b.to(device)

            optimizer.zero_grad()
            logits = model(drug_b, tgt_b)
            loss   = loss_fn(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        # ── Validation ──────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_logits = model(
                X_drug_va.to(device),
                X_tgt_va.to(device),
            ).cpu().numpy()
        val_probs = 1 / (1 + np.exp(-val_logits))   # sigmoid
        val_metrics = compute_metrics(y_va.numpy(), val_probs)
        val_auroc   = val_metrics["auroc"]

        avg_loss = epoch_loss / len(train_loader)
        print(
            f"    Epoch [{epoch:03d}/{tc['epochs']}]  "
            f"loss={avg_loss:.4f}  val_auroc={val_auroc:.4f}",
            end="",
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
            print("  ✓ best", end="")
        else:
            no_improve += 1

        print()

        if no_improve >= tc["early_stopping_patience"]:
            print(f"    Early stopping at epoch {epoch}.")
            break

    # ── Restore best weights ────────────────────────────────────────
    if best_state:
        model.load_state_dict(best_state)

    # ── Save model ──────────────────────────────────────────────────
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{model_name}.pth")
        torch.save(model.state_dict(), save_path)

    return {
        "model":      model,
        "best_epoch": best_epoch,
        "val_auroc":  round(best_auroc, 4),
    }


@torch.no_grad()
def eval_deep_model(
    model:    nn.Module,
    df:       pd.DataFrame,
    cfg:      dict,
    device:   torch.device,
) -> dict:
    """Run inference on df and return metrics dict."""
    model.eval()
    X_drug, X_tgt, y = _build_tensors(df, cfg)

    logits = model(X_drug.to(device), X_tgt.to(device)).cpu().numpy()
    probs  = 1 / (1 + np.exp(-logits))
    return compute_metrics(y.numpy(), probs)


# ── Sklearn model trainer ─────────────────────────────────────────────────────

def train_sklearn_model(
    model,
    train_df:   pd.DataFrame,
    val_df:     pd.DataFrame,
    cfg:        dict,
    model_name: str = "model",
    save_dir:   str | None = None,
) -> dict:
    """
    Fit an sklearn model (RF / XGBoost) and return val metrics.
    """
    fc = cfg["features"]

    print(f"  Featurizing train ({len(train_df)}) …")
    X_tr = build_feature_matrix(
        drug_smiles    = train_df["Drug"].tolist(),
        target_seqs    = train_df["Target"].tolist(),
        drug_encoder   = fc["drug_encoder"],
        target_encoder = fc["target_encoder"],
        morgan_radius  = fc["morgan_radius"],
        morgan_bits    = fc["morgan_bits"],
    )
    y_tr = train_df["Y"].values

    print(f"  Featurizing val ({len(val_df)}) …")
    X_va = build_feature_matrix(
        drug_smiles    = val_df["Drug"].tolist(),
        target_seqs    = val_df["Target"].tolist(),
        drug_encoder   = fc["drug_encoder"],
        target_encoder = fc["target_encoder"],
        morgan_radius  = fc["morgan_radius"],
        morgan_bits    = fc["morgan_bits"],
    )
    y_va = val_df["Y"].values

    print("  Fitting …")
    model.fit(X_tr, y_tr)

    val_probs   = model.predict_proba(X_va)
    val_metrics = compute_metrics(y_va, val_probs)

    return {
        "model":     model,
        "val_auroc": val_metrics["auroc"],
        "X_cache":   None,   # sklearn models don't cache tensors
    }


def eval_sklearn_model(
    model,
    df:  pd.DataFrame,
    cfg: dict,
) -> dict:
    """Run inference on df with an sklearn model."""
    fc = cfg["features"]
    X  = build_feature_matrix(
        drug_smiles    = df["Drug"].tolist(),
        target_seqs    = df["Target"].tolist(),
        drug_encoder   = fc["drug_encoder"],
        target_encoder = fc["target_encoder"],
        morgan_radius  = fc["morgan_radius"],
        morgan_bits    = fc["morgan_bits"],
    )
    y_true = df["Y"].values
    probs  = model.predict_proba(X)
    return compute_metrics(y_true, probs)
