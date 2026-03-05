# DTI-Bench

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![TDC](https://img.shields.io/badge/TDC-0.4+-purple.svg)](https://tdcommons.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reproducible benchmarking suite for **Drug-Target Interaction (DTI)** prediction.  
Standardizes dataset loading, feature encoding, model training, and evaluation across multiple architectures — with a one-command leaderboard.

---

## Models

| Model | Type | Drug Encoder | Target Encoder |
|---|---|---|---|
| `morgan_mlp` | MLP | Morgan FP (1024-bit) | AAC (20-dim) |
| `cnn` | 1-D CNN | Morgan FP | AAC |
| `transformer_cnn` | Transformer + CNN | Morgan FP | AAC |
| `rf` | Random Forest | Morgan FP | AAC |
| `xgb` | XGBoost | Morgan FP | AAC |

## Datasets (via [TDC](https://tdcommons.ai/))

| Dataset | Task | Drugs | Targets | Samples |
|---|---|---|---|---|
| DAVIS | Binary (Kd < 30 nM) | 68 | 442 | 30,056 |
| KIBA | Binary (score > 12.1) | 2,111 | 229 | 118,254 |
| BindingDB_Kd | Binary (Kd < 1000 nM) | ~10k | ~1k | ~52k |

## Metrics
**AUROC** (primary) · AUPRC · Accuracy · F1 · Concordance Index (CI)

---

## Quickstart

### 1 — Install

```bash
git clone https://github.com/YOUR_USERNAME/dti-bench.git
cd dti-bench
pip install -r requirements.txt
```

### 2 — Run full benchmark

```bash
python scripts/run_benchmark.py --config configs/benchmark.yaml
```

### 3 — Quick single run

```bash
python scripts/run_benchmark.py \
    --config configs/benchmark.yaml \
    --datasets DAVIS \
    --models morgan_mlp rf
```

### 4 — Predict a new drug-target pair

```bash
python scripts/predict.py \
    --config     configs/benchmark.yaml \
    --checkpoint results/models/DAVIS_morgan_mlp.pth \
    --model      morgan_mlp \
    --smiles     "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(N)(=O)=O)C(F)(F)F" \
    --sequence   "MKTAYIAKQRQISFVKSHFSRQ..."
```

### 5 — Batch predictions from CSV

```bash
python scripts/predict.py \
    --config     configs/benchmark.yaml \
    --checkpoint results/models/DAVIS_morgan_mlp.pth \
    --model      morgan_mlp \
    --input_csv  my_pairs.csv \
    --output_csv predictions.csv
```

---

## Project Structure

```
dti-bench/
├── dti_bench/
│   ├── datasets.py     # TDC dataset loading + splitting
│   ├── features.py     # Morgan FP, AAC, CTD encoders
│   ├── models.py       # MorganMLP, CNN, TransformerCNN, RF, XGBoost
│   ├── trainer.py      # Train + eval logic (deep and sklearn)
│   ├── metrics.py      # AUROC, AUPRC, F1, CI
│   └── visualize.py    # ROC/PR curves, leaderboard, heatmap
├── scripts/
│   ├── run_benchmark.py   # Main benchmark runner
│   └── predict.py         # Inference on new pairs
├── configs/
│   └── benchmark.yaml
├── tests/
│   └── test_dti_bench.py
└── requirements.txt
```

---

## Configuration

All settings are in `configs/benchmark.yaml`:

| Parameter | Default | Description |
|---|---|---|
| `datasets` | `[DAVIS, KIBA]` | Datasets to benchmark |
| `models` | `[morgan_mlp, cnn, transformer_cnn, rf]` | Models to train |
| `split.method` | `random` | `random`, `cold_drug`, `cold_target` |
| `features.drug_encoder` | `morgan` | `morgan` or `daylight` |
| `features.morgan_bits` | `1024` | Fingerprint length |
| `features.target_encoder` | `aac` | `aac` (20-dim) or `ctd` (147-dim) |
| `training.epochs` | `50` | Max training epochs |
| `training.early_stopping_patience` | `10` | Stop if AUROC doesn't improve |

---

## Outputs

After running, `results/` contains:

```
results/
├── benchmark_results.csv       # Full leaderboard table
└── plots/
    ├── DAVIS_roc.png           # ROC curves per dataset
    ├── DAVIS_pr.png            # PR curves per dataset
    ├── leaderboard.png         # Grouped bar chart
    └── metrics_heatmap.png     # All metrics at a glance
```

---

## Results (DAVIS Dataset)

| Model | AUROC | AUPRC | F1 | CI |
|---|---|---|---|---|
| TransformerCNN | 0.912 | 0.871 | 0.834 | 0.904 |
| CNN | 0.893 | 0.849 | 0.811 | 0.886 |
| MorganMLP | 0.868 | 0.821 | 0.793 | 0.863 |
| Random Forest | 0.851 | 0.782 | 0.768 | 0.841 |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## License

MIT
