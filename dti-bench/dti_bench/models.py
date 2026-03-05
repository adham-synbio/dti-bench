"""
models.py
─────────
All DTI model architectures in one place.

Models:
  morgan_mlp       : Morgan FP + MLP (fast baseline)
  cnn              : 1-D CNN over SMILES/sequence embeddings
  transformer_cnn  : Transformer encoder (drug) + CNN (target) — DeepPurpose-style
  rf               : Random Forest (sklearn, no GPU needed)
  xgb              : XGBoost (sklearn API)

Each deep model exposes a consistent interface:
  model = MorganMLP(drug_dim=1024, target_dim=20)
  pred  = model(drug_feat, target_feat)   # tensors
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mlp_block(in_dim: int, out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
    )


# ── 1. Morgan MLP ─────────────────────────────────────────────────────────────

class MorganMLP(nn.Module):
    """
    Simple MLP that takes concatenated Morgan FP + AAC features.
    Fast to train; good baseline.

    Architecture:
        [drug_dim + target_dim] → 512 → 256 → 128 → 1
    """

    def __init__(
        self,
        drug_dim:   int = 1024,
        target_dim: int = 20,
        hidden:     list[int] = None,
        dropout:    float = 0.1,
    ):
        super().__init__()
        hidden     = hidden or [512, 256, 128]
        in_dim     = drug_dim + target_dim
        layers     = []
        for out_dim in hidden:
            layers.append(_mlp_block(in_dim, out_dim, dropout))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        drug_feat:   torch.Tensor,    # (B, drug_dim)
        target_feat: torch.Tensor,    # (B, target_dim)
    ) -> torch.Tensor:                # (B,)
        x = torch.cat([drug_feat, target_feat], dim=1)
        return self.net(x).squeeze(1)


# ── 2. 1-D CNN ────────────────────────────────────────────────────────────────

class DTI_CNN(nn.Module):
    """
    Two parallel 1-D CNNs — one for drug fingerprint, one for target features.
    Outputs are pooled and concatenated before an MLP head.

    Inspired by DeepDTA (Öztürk et al., 2018).
    """

    def __init__(
        self,
        drug_dim:   int = 1024,
        target_dim: int = 20,
        n_filters:  int = 32,
        kernel_sizes: list[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        kernel_sizes = kernel_sizes or [4, 6, 8]

        self.drug_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, n_filters, kernel_size=k, padding=k // 2),
                nn.ReLU(),
            )
            for k in kernel_sizes
        ])
        self.target_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, n_filters, kernel_size=k, padding=k // 2),
                nn.ReLU(),
            )
            for k in kernel_sizes
        ])

        # After global max-pool: n_filters * n_kernels per branch
        branch_dim = n_filters * len(kernel_sizes)
        self.fc = nn.Sequential(
            _mlp_block(branch_dim * 2, 256, dropout),
            _mlp_block(256, 128, dropout),
            nn.Linear(128, 1),
        )

    def _apply_convs(
        self,
        x: torch.Tensor,                  # (B, dim)
        convs: nn.ModuleList,
    ) -> torch.Tensor:
        x = x.unsqueeze(1)                # (B, 1, dim)
        pooled = [c(x).max(dim=2).values for c in convs]
        return torch.cat(pooled, dim=1)   # (B, n_filters * n_kernels)

    def forward(
        self,
        drug_feat:   torch.Tensor,
        target_feat: torch.Tensor,
    ) -> torch.Tensor:
        d = self._apply_convs(drug_feat,   self.drug_convs)
        t = self._apply_convs(target_feat, self.target_convs)
        return self.fc(torch.cat([d, t], dim=1)).squeeze(1)


# ── 3. Transformer-CNN ────────────────────────────────────────────────────────

class TransformerCNN(nn.Module):
    """
    Transformer encoder for drug (Morgan FP treated as a sequence of bits),
    CNN branch for target sequence features.
    Loosely inspired by Molecular Transformer + DeepDTA hybrid.

    Drug branch:   Linear projection → Transformer encoder → mean pool
    Target branch: CNN (same as DTI_CNN) → global max pool
    Head:          MLP
    """

    def __init__(
        self,
        drug_dim:    int = 1024,
        target_dim:  int = 20,
        d_model:     int = 128,
        n_heads:     int = 4,
        n_layers:    int = 2,
        n_filters:   int = 32,
        dropout:     float = 0.1,
    ):
        super().__init__()

        # Drug: project bits → d_model, then Transformer
        self.drug_proj = nn.Linear(drug_dim, d_model)
        encoder_layer  = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True,
        )
        self.drug_transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Target: 1-D CNN
        kernel_sizes = [4, 6, 8]
        self.target_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(1, n_filters, kernel_size=k, padding=k // 2),
                nn.ReLU(),
            )
            for k in kernel_sizes
        ])
        target_out_dim = n_filters * len(kernel_sizes)

        # Joint head
        self.fc = nn.Sequential(
            _mlp_block(d_model + target_out_dim, 256, dropout),
            _mlp_block(256, 128, dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        drug_feat:   torch.Tensor,    # (B, drug_dim)
        target_feat: torch.Tensor,    # (B, target_dim)
    ) -> torch.Tensor:
        # Drug branch: treat each bit as a token
        d = self.drug_proj(drug_feat).unsqueeze(1)           # (B, 1, d_model)
        d = self.drug_transformer(d).squeeze(1)              # (B, d_model)

        # Target branch: CNN
        t = target_feat.unsqueeze(1)                         # (B, 1, target_dim)
        t = torch.cat(
            [conv(t).max(dim=2).values for conv in self.target_convs],
            dim=1,
        )                                                    # (B, target_out)

        return self.fc(torch.cat([d, t], dim=1)).squeeze(1)


# ── 4. Random Forest (sklearn) ────────────────────────────────────────────────

class RandomForestDTI:
    """
    Scikit-learn Random Forest wrapper with the same interface as deep models.
    Operates on concatenated numpy arrays (no GPU needed).
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = None, seed: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=-1,
            random_state=seed,
            class_weight="balanced",
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)
        self.is_fitted = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


# ── Model factory ─────────────────────────────────────────────────────────────

DEEP_MODELS = {
    "morgan_mlp":     MorganMLP,
    "cnn":            DTI_CNN,
    "transformer_cnn": TransformerCNN,
}

SKLEARN_MODELS = {
    "rf":  RandomForestDTI,
}


def is_sklearn_model(name: str) -> bool:
    return name in SKLEARN_MODELS


def build_model(
    name:       str,
    drug_dim:   int = 1024,
    target_dim: int = 20,
) -> nn.Module | RandomForestDTI:
    """
    Instantiate a model by name.

    Args:
        name:       One of morgan_mlp, cnn, transformer_cnn, rf, xgb.
        drug_dim:   Drug feature vector dimension.
        target_dim: Target feature vector dimension.
    """
    name = name.lower()

    if name in DEEP_MODELS:
        return DEEP_MODELS[name](drug_dim=drug_dim, target_dim=target_dim)

    if name == "rf":
        return RandomForestDTI()

    if name == "xgb":
        if not HAS_XGB:
            raise ImportError("xgboost not installed. Run: pip install xgboost")
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=300, max_depth=6,
            learning_rate=0.05, use_label_encoder=False,
            eval_metric="logloss", n_jobs=-1, random_state=42,
        )

    raise ValueError(
        f"Unknown model '{name}'. "
        "Choose from: morgan_mlp, cnn, transformer_cnn, rf, xgb."
    )
