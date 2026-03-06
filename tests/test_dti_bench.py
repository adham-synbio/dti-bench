"""
tests/test_dti_bench.py
───────────────────────
Unit tests — no internet connection or GPU required.
Run with:  pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

DRUG_SMILES = [
    "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(N)(=O)=O)C(F)(F)F",  # Celecoxib
    "CC(=O)Oc1ccccc1C(=O)O",    # Aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
]
TARGET_SEQS = [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLQLPHIGQVQAGVWPAAVRESVPSLL",
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY",
    "MGSSHHHHHHSSGLVPRGSHMRGPVVNLKEREEFDQKIAQFRTLGGTTNQFVTHLQEKASIQK",
]
LABELS = [1, 0, 1]


@pytest.fixture
def cfg():
    return {
        "features": {
            "drug_encoder":   "morgan",
            "morgan_radius":  2,
            "morgan_bits":    1024,
            "target_encoder": "aac",
        },
        "training": {
            "epochs":                  3,
            "batch_size":              2,
            "learning_rate":           1e-3,
            "weight_decay":            1e-5,
            "early_stopping_patience": 5,
            "num_workers":             0,
        },
    }


# ── Feature tests ─────────────────────────────────────────────────────────────

class TestFeatures:

    def test_morgan_shape(self):
        from dti_bench.features import encode_drugs
        X = encode_drugs(DRUG_SMILES, encoder="morgan", n_bits=1024)
        assert X.shape == (3, 1024)
        assert X.dtype == np.float32

    def test_morgan_binary(self):
        from dti_bench.features import encode_drugs
        X = encode_drugs(DRUG_SMILES, encoder="morgan")
        assert set(np.unique(X)).issubset({0.0, 1.0})

    def test_invalid_smiles_returns_zeros(self):
        from dti_bench.features import smiles_to_morgan
        vec = smiles_to_morgan("NOT_A_SMILES!!!")
        assert vec.sum() == 0.0

    def test_aac_shape_and_sum(self):
        from dti_bench.features import encode_targets
        X = encode_targets(TARGET_SEQS, encoder="aac")
        assert X.shape == (3, 20)
        # Each row should sum close to 1.0 (it's a composition)
        np.testing.assert_allclose(X.sum(axis=1), 1.0, atol=0.01)

    def test_ctd_shape(self):
        from dti_bench.features import encode_targets
        X = encode_targets(TARGET_SEQS, encoder="ctd")
        assert X.shape[0] == 3
        assert X.shape[1] > 20   # CTD is larger than AAC

    def test_build_feature_matrix_shape(self):
        from dti_bench.features import build_feature_matrix
        X = build_feature_matrix(DRUG_SMILES, TARGET_SEQS)
        assert X.shape == (3, 1024 + 20)


# ── Model tests ───────────────────────────────────────────────────────────────

class TestModels:

    @pytest.mark.parametrize("arch", ["morgan_mlp", "cnn", "transformer_cnn"])
    def test_forward_shape(self, arch):
        from dti_bench.models import build_model
        model  = build_model(arch, drug_dim=1024, target_dim=20)
        drug   = torch.randn(4, 1024)
        target = torch.randn(4, 20)
        out    = model(drug, target)
        assert out.shape == (4,), f"{arch}: expected (4,), got {out.shape}"

    def test_unknown_model_raises(self):
        from dti_bench.models import build_model
        with pytest.raises(ValueError):
            build_model("not_a_model")

    def test_rf_fit_predict(self):
        from dti_bench.models import build_model
        from dti_bench.features import build_feature_matrix
        X = build_feature_matrix(DRUG_SMILES, TARGET_SEQS)
        y = np.array(LABELS)
        rf = build_model("rf")
        rf.fit(X, y)
        probs = rf.predict_proba(X)
        assert len(probs) == 3
        assert 0.0 <= probs.min() <= probs.max() <= 1.0


# ── Metrics tests ─────────────────────────────────────────────────────────────

class TestMetrics:

    def test_perfect_auroc(self):
        from dti_bench.metrics import compute_metrics
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])
        m = compute_metrics(y_true, y_prob)
        assert m["auroc"] == 1.0

    def test_metric_keys(self):
        from dti_bench.metrics import compute_metrics
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.3, 0.7, 0.4, 0.6])
        m = compute_metrics(y_true, y_prob)
        for key in ["auroc", "auprc", "accuracy", "f1", "ci"]:
            assert key in m, f"Missing metric: {key}"

    def test_ci_range(self):
        from dti_bench.metrics import concordance_index
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        ci = concordance_index(y, p)
        assert 0.0 <= ci <= 1.0

    def test_random_auroc_near_half(self):
        from dti_bench.metrics import compute_metrics
        rng    = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.random(200)
        m = compute_metrics(y_true, y_prob)
        assert 0.3 < m["auroc"] < 0.7   # close to 0.5 for random


# ── Training integration test ─────────────────────────────────────────────────

class TestTrainer:

    def test_deep_model_trains(self, cfg, tmp_path):
        """Smoke test: check that training runs without errors."""
        import pandas as pd
        from dti_bench.models  import build_model
        from dti_bench.trainer import train_deep_model, eval_deep_model

        # Build a tiny fake dataset
        n = 12
        df = pd.DataFrame({
            "Drug":   DRUG_SMILES * (n // 3 + 1),
            "Target": TARGET_SEQS * (n // 3 + 1),
            "Y":      ([0, 1] * (n // 2 + 1))[:n],
        }).head(n)

        model = build_model("morgan_mlp", drug_dim=1024, target_dim=20)
        result = train_deep_model(
            model,
            train_df   = df.head(8),
            val_df     = df.tail(4),
            cfg        = cfg,
            device     = torch.device("cpu"),
            save_dir   = str(tmp_path),
        )
        assert "val_auroc" in result
        assert 0.0 <= result["val_auroc"] <= 1.0

    def test_rf_trains(self, cfg):
        import pandas as pd
        from dti_bench.models  import build_model
        from dti_bench.trainer import train_sklearn_model

        n = 12
        df = pd.DataFrame({
            "Drug":   DRUG_SMILES * (n // 3 + 1),
            "Target": TARGET_SEQS * (n // 3 + 1),
            "Y":      ([0, 1] * (n // 2 + 1))[:n],
        }).head(n)

        rf = build_model("rf")
        result = train_sklearn_model(rf, df.head(8), df.tail(4), cfg)
        assert "val_auroc" in result
