# Plates Classifier (Few-Shot CV)

Production-style solution template for binary image classification (`cleaned` vs `dirty`) with only 40 labeled train images.

## Project Structure

```text
plates_classifier/
├── data/
│   ├── train/cleaned/
│   ├── train/dirty/
│   └── test/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   └── 03_final_solution.ipynb
├── src/
│   ├── augmentations.py
│   ├── dataset.py
│   ├── inference.py
│   ├── models.py
│   └── train.py
├── configs/
│   └── config.yaml
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Layout

- Place train images in:
  - `data/train/cleaned`
  - `data/train/dirty`
- Place test images in:
  - `data/test`

Supported image suffixes: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

## Quick Data Check

Run this from project root:

```python
from pathlib import Path

data_dir = Path("data")
print("Train cleaned:", len(list((data_dir / "train/cleaned").glob("*.jpg"))))
print("Train dirty:", len(list((data_dir / "train/dirty").glob("*.jpg"))))
print("Test images:", len(list((data_dir / "test").glob("*.jpg"))))
```

## Baseline

Open `notebooks/02_baseline.ipynb` and run:
- EfficientNet-B0
- Classifier-head only training
- 5 epochs

Expected sanity baseline: `~75-85%` (depends on split and domain gap).

## Final Training (K-Fold + 3-Stage Fine-Tuning)

`src/train.py` provides:
- stratified K-fold cross-validation
- 3-stage training:
  - Stage 1: frozen backbone
  - Stage 2: partially unfrozen
  - Stage 3: full fine-tuning
- mixed precision (`torch.cuda.amp`)
- early stopping + checkpointing
- metrics: accuracy, F1, ROC-AUC

## Inference

`src/inference.py` provides:
- TTA prediction
- weighted model ensembling
- CSV submission generation (`id,label`)

## Recommended Competition Strategy

1. Verify pipeline with baseline notebook.
2. Train 5 architectures with 5-fold CV.
3. Keep all best fold checkpoints.
4. Tune ensemble weights using OOF predictions.
5. Enable TTA with 8-10 variants.
6. Generate final submission.

## Reproducibility

- Fixed seeds for Python, NumPy, and PyTorch.
- Deterministic CuDNN configuration enabled where possible.
- Config-driven hyperparameters in `configs/config.yaml`.
