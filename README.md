# Comparative Study of LSTM and Vision Transformer

## 📌 Project Overview

This project studies two deep learning architecture families on two different data
modalities:

- **Recurrent models (LSTM variants)** for multivariate time-series classification,
  applied to **Human Activity Recognition (HAR)** from smartphone sensor signals.
- **Vision Transformer (ViT)**, implemented **from scratch in PyTorch** (no pretrained
  weights, no external ViT library), for image classification on **Fashion-MNIST**.

Both experiments are evaluated with a consistent methodology — classification report,
confusion matrix, and ROC-AUC per class — to allow a fair comparison of how a
sequence-oriented architecture and a patch-based self-attention architecture behave
on the kind of data they are best suited for.

---

## 📜 Abstract

LSTM networks remain a strong baseline for sequential/time-series data thanks to their
gating mechanisms for long-term dependencies, while Vision Transformers have become
the dominant architecture for image understanding by applying self-attention over
image patches instead of convolutions. This project implements three LSTM variants
(Standard, Bidirectional, Stacked) for 6-class human activity recognition, and a
from-scratch ViT for 10-class fashion image classification. Each model is evaluated
with accuracy, precision/recall/F1 (per-class and macro), confusion matrices, and
ROC-AUC curves.

---

## 🚀 Key Features

- Three LSTM architectures compared head-to-head on the same dataset and split:
  **Standard LSTM**, **Bidirectional LSTM**, **Stacked LSTM**.
- Training stabilization techniques: `BatchNormalization`, `Dropout`,
  `EarlyStopping`, `ReduceLROnPlateau`.
- A **Vision Transformer built from scratch** in pure PyTorch: patch embedding via
  `Conv2d`, learnable `[CLS]` token, learnable positional embedding,
  `nn.TransformerEncoder`, MLP classification head.
- Mixed-precision training (`torch.cuda.amp`) and gradient clipping for the ViT.
- Full evaluation suite for both experiments: classification report, confusion
  matrix, ROC-AUC per class, and (for ViT) patch-importance heatmap and sample
  prediction visualization.

---

## 📁 Project Structure

```
.
├── README.md
├── requirements.txt
├── lstm_har/
│   └── LSTM.ipynb              # Standard / Bidirectional / Stacked LSTM on HAR
└── vit_fashion_mnist/
    └── ViT.ipynb               # Vision Transformer (from scratch) on Fashion-MNIST
```

> Place `LSTM.ipynb` and `ViT.ipynb` in the folders above (rename if needed) —
> this README assumes that layout.

---

## 🧠 Models Implemented

### 1️⃣ Standard LSTM (`lstm_har/LSTM.ipynb`)
Single-direction `LSTM` layers with `Dense`/`Dropout`, trained with `Adam`.

### 2️⃣ Bidirectional LSTM (`lstm_har/LSTM.ipynb`)
Three stacked bidirectional LSTM layers — the largest of the three LSTM variants.

### 3️⃣ Stacked LSTM (`lstm_har/LSTM.ipynb`)
Multiple unidirectional LSTM layers stacked sequentially.

### 4️⃣ Vision Transformer — from scratch (`vit_fashion_mnist/ViT.ipynb`)
A custom `nn.Module` implementing:
- Patch embedding: `Conv2d(1, hidden_size, kernel_size=patch_size, stride=patch_size)`
- Learnable `[CLS]` token and positional embedding
- `TransformerEncoder` (GELU activation, pre-norm)
- `LayerNorm` + `Linear` classification head

Key hyperparameters (see the notebook for the full list):

| Hyperparameter | Value |
|---|---|
| Image size | 28×28 |
| Patch size | 4×4 (49 patches) |
| Hidden size | 256 |
| Attention heads | 4 |
| Transformer layers | 4 |
| MLP dim | 512 |
| Dropout | 0.1 |
| Optimizer | AdamW, lr=1e-3, `StepLR(step_size=1, gamma=0.9)` |
| Batch size | 256 |
| Epochs | 20 |
| Precision | Mixed precision (`torch.cuda.amp`) |

---

## 📊 Datasets

| Experiment | Dataset | Source | Classes |
|---|---|---|---|
| LSTM | Human Activity Recognition with Smartphones | Kaggle (`uciml/human-activity-recognition-with-smartphones`, via `kagglehub`) | 6 activities |
| ViT | Fashion-MNIST | `torchvision.datasets.FashionMNIST` (auto-downloaded) | 10 clothing categories |

- **LSTM**: evaluated on the dataset's official held-out `test.csv` (2,947 samples).
- **ViT**: trained on 80% of the official FashionMNIST *training* set and evaluated
  on the remaining 20% (a validation split, **not** the official 10,000-image test
  set — see [Known Limitations](#-known-limitations) below).

---

## 📈 Results Summary

### LSTM variants (HAR test set, 2,947 samples)

| Model | Test Accuracy | Macro F1 | Notes |
|---|---|---|---|
| Standard LSTM | 95.05% | 0.95 | Lowest test loss; consistent across classes |
| **Bidirectional LSTM** | **95.25%** | **0.95** | Best overall; most robust on minority classes |
| Stacked LSTM | 94.40% | 0.94 | Slightly higher error on Classes 4–5 |

**Bidirectional LSTM** is the strongest of the three, combining the highest accuracy
with the most balanced per-class performance and smoothest training curves.

### Vision Transformer (Fashion-MNIST, 20% held-out split, 12,000 samples)

| Metric | Value |
|---|---|
| Final-epoch training accuracy | 94.10% |
| Final-epoch validation accuracy (during training) | 89.49% |
| Accuracy after reloading saved checkpoint | 86.95% |
| Macro F1 | 0.87 |
| Weighted F1 | 0.87 |

The gap between the two accuracy readings (89.49% vs. 86.95%) comes from evaluating
on different random batches drawn from the same validation split across two separate
runs (training-time logging vs. post-training reload) — both use the same 20% split,
not two different datasets.

---

## 🛠️ Installation Guide

### 1️⃣ Clone the repository
```bash
git clone https://github.com/8greenhallo/Comparative-Study-of-LSTM-and-Vision-Transformer.git
cd lstm-vs-vit-comparative-study
```

### 2️⃣ Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Set up Kaggle credentials (required for the LSTM notebook only)
`LSTM.ipynb` downloads its dataset automatically via `kagglehub`, which requires a
Kaggle API token the first time it runs:

1. Go to [kaggle.com/settings](https://www.kaggle.com/settings) → **API** →
   **Create New Token**. This downloads `kaggle.json`.
2. Place it where `kagglehub`/`kaggle` expects it:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```
   (Windows: place it at `%USERPROFILE%\.kaggle\kaggle.json`.)
   Alternatively, set the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.

No account setup is needed for `ViT.ipynb` — `torchvision` downloads Fashion-MNIST
directly, no authentication required.

---

## ▶️ Usage

### Run the LSTM experiments
```bash
jupyter notebook lstm_har/LSTM.ipynb
```
Run all cells **top to bottom**. The notebook is organized as:
`Library → Data Loading (auto-downloads via kagglehub) → Preprocessing →
Standard LSTM → Bidirectional LSTM → Stacked LSTM → Comparison`.
Each model section trains, plots learning curves, and prints a classification
report; the final section compares all three.

### Run the Vision Transformer experiment
```bash
jupyter notebook vit_fashion_mnist/ViT.ipynb
```
The notebook has **two cells that must be run in order, in the same kernel
session**:

1. **Cell 1 — Train**: downloads Fashion-MNIST, defines the `ViT` model, trains
   for 20 epochs (GPU strongly recommended — training uses
   `torch.cuda.amp`; expect a few minutes on a T4/consumer GPU, much longer on
   CPU), and saves a checkpoint to `vit_fashion_mnist.pth` in the working
   directory.
2. **Cell 2 — Evaluate**: reloads that checkpoint and produces the learning
   curves, confusion matrix, ROC curves, classification report, patch-importance
   heatmap, and sample predictions.

   ⚠️ **Cell 2 depends on objects created in Cell 1** (`model`, `val_loader`,
   `classes`, `device`) still being in memory. Don't restart the kernel between
   the two cells unless you re-run Cell 1 first.

---

## ⚠️ Known Limitations

- **ViT is not evaluated on Fashion-MNIST's official test set.** The notebook
  only loads `train=True` and splits it 80/20; the "accuracy" reported for ViT is
  on that internal validation split, not on the standard 10,000-image test set
  used in most published Fashion-MNIST benchmarks. Numbers are therefore not
  directly comparable to external ViT/CNN baselines without re-running evaluation
  on `train=False`.
- **A variable dependency bug in `ViT.ipynb`'s evaluation cell.** It references
  `metrics["accuracy"]` without defining `metrics` in that cell —
  `classification_report(...)` is called without `output_dict=True`, so it
  returns a string, not a dict. This only works if a dict version was created
  earlier in the same kernel session. To make the notebook self-contained, add
  before the "Summary Metrics" block:
  ```python
  metrics = classification_report(all_targets, all_preds, target_names=classes, output_dict=True)
  ```
- **HAR activity labels are encoded with `LabelEncoder`** without an explicit
  mapping printed in the notebook; confirm the index-to-activity mapping with
  `le.classes_` before quoting per-class results elsewhere.
- Hyperparameters for all models were set manually; no systematic hyperparameter
  search (e.g., grid/random search, Optuna) was performed.

---

## 🎯 Future Work

- Evaluate ViT on Fashion-MNIST's official test split for benchmark-comparable
  numbers.
- Add a pretrained-ViT baseline (e.g., `timm`) to contrast "from scratch" vs.
  transfer learning.
- Apply the same from-scratch ViT to the HAR data (as a 1D/patch-based sequence
  model) for a true apples-to-apples architecture comparison on one dataset.
- Hyperparameter tuning (learning rate schedules, patch size, number of layers)
  for both architectures.

---

## 📚 Technologies Used

- Python, Jupyter Notebook
- TensorFlow / Keras (LSTM experiments)
- PyTorch, torchvision (Vision Transformer)
- scikit-learn, pandas, NumPy, SciPy
- Matplotlib, Seaborn

---

## 👤 Author

**Vu Ngoc Tra My** — model implementation, training, and evaluation.

---

## 📝 License

This project is intended for educational and research purposes.
