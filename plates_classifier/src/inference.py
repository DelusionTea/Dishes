"""Inference, TTA, ensembling, and submission utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from augmentations import get_tta_transforms, get_val_transforms
from dataset import ID_TO_LABEL, PlatesDataset, Sample, build_loader, collect_test_samples
from models import PlatesClassifier

LOGGER = logging.getLogger(__name__)


def load_checkpoint(model_name: str, checkpoint_path: str | Path, device: torch.device) -> PlatesClassifier:
    """Load model checkpoint and return eval-ready model."""
    model = PlatesClassifier(model_name=model_name, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def _predict_once(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, List[str]]:
    probs_all: List[np.ndarray] = []
    ids_all: List[str] = []
    with torch.no_grad():
        for images, image_ids in tqdm(loader, desc="infer", leave=False):
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            probs_all.append(probs.cpu().numpy())
            ids_all.extend(image_ids)
    return np.concatenate(probs_all), ids_all


def predict_single_model(
    model: torch.nn.Module,
    test_samples: Sequence[Sample],
    batch_size: int = 16,
    num_workers: int = 2,
    img_size: int = 384,
    tta: bool = True,
    tta_variants: int = 8,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Predict probabilities for one model with optional TTA."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transforms_list = get_tta_transforms(img_size, tta_variants) if tta else [get_val_transforms(img_size)]
    tta_probs: List[np.ndarray] = []
    final_ids: Optional[List[str]] = None

    for tfm in transforms_list:
        test_ds = PlatesDataset(test_samples, transforms=tfm, mode="test")
        test_loader = build_loader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        probs, ids = _predict_once(model, test_loader, device)
        tta_probs.append(probs)
        if final_ids is None:
            final_ids = ids

    if final_ids is None:
        raise ValueError("No test ids generated during prediction.")
    mean_probs = np.mean(np.stack(tta_probs, axis=0), axis=0)
    return mean_probs, final_ids


def ensemble_predict(
    model_objects: Iterable[torch.nn.Module],
    test_samples: Sequence[Sample],
    weights: Optional[Sequence[float]] = None,
    batch_size: int = 16,
    num_workers: int = 2,
    img_size: int = 384,
    tta: bool = True,
    tta_variants: int = 8,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Perform weighted ensembling of multiple models."""
    models = list(model_objects)
    if len(models) == 0:
        raise ValueError("No models provided for ensemble.")

    if weights is None:
        weights = [1.0 / len(models)] * len(models)
    if len(weights) != len(models):
        raise ValueError("Weights length must match number of models.")

    weight_sum = float(np.sum(weights))
    norm_weights = np.array(weights, dtype=np.float32) / max(weight_sum, 1e-12)

    all_probs: List[np.ndarray] = []
    ids_ref: Optional[List[str]] = None
    for model in models:
        probs, ids = predict_single_model(
            model=model,
            test_samples=test_samples,
            batch_size=batch_size,
            num_workers=num_workers,
            img_size=img_size,
            tta=tta,
            tta_variants=tta_variants,
            device=device,
        )
        all_probs.append(probs)
        if ids_ref is None:
            ids_ref = ids

    if ids_ref is None:
        raise ValueError("Failed to collect test IDs from ensemble prediction.")
    stacked = np.stack(all_probs, axis=0)
    blended = np.average(stacked, axis=0, weights=norm_weights)
    return blended, ids_ref


def create_submission(predictions: np.ndarray, test_ids: Sequence[str], output_path: str | Path) -> pd.DataFrame:
    """Create CSV submission with columns id,label."""
    labels = [ID_TO_LABEL[int(p >= 0.5)] for p in predictions]
    submission = pd.DataFrame({"id": list(test_ids), "label": labels})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    LOGGER.info("Submission saved to %s", output_path)
    return submission


def run_inference_from_checkpoints(
    model_names: Sequence[str],
    checkpoint_paths: Sequence[str | Path],
    test_dir: str | Path,
    output_csv: str | Path = "outputs/submission.csv",
    weights: Optional[Sequence[float]] = None,
    img_size: int = 384,
    batch_size: int = 16,
    tta: bool = True,
    tta_variants: int = 8,
) -> pd.DataFrame:
    """Load checkpoints, run ensemble prediction, and save submission."""
    if len(model_names) != len(checkpoint_paths):
        raise ValueError("model_names and checkpoint_paths must have equal length")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        load_checkpoint(model_name=name, checkpoint_path=ckpt, device=device)
        for name, ckpt in zip(model_names, checkpoint_paths)
    ]
    test_samples = collect_test_samples(Path(test_dir))
    probs, test_ids = ensemble_predict(
        model_objects=models,
        test_samples=test_samples,
        weights=weights,
        batch_size=batch_size,
        img_size=img_size,
        tta=tta,
        tta_variants=tta_variants,
        device=device,
    )
    return create_submission(probs, test_ids, output_csv)
