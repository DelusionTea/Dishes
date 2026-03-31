"""Dataset and data-loading helpers for plate classification."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger(__name__)
VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_TO_ID = {"cleaned": 0, "dirty": 1}
ID_TO_LABEL = {0: "cleaned", 1: "dirty"}


@dataclass
class Sample:
    """Single image sample metadata."""

    image_path: Path
    label: Optional[int]
    image_id: str


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _read_rgb(path: Path) -> np.ndarray:
    """Read image with OpenCV and convert BGR->RGB."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def collect_train_samples(train_dir: Path) -> List[Sample]:
    """Collect labeled train samples from cleaned/dirty directories."""
    samples: List[Sample] = []
    for class_name, label in LABEL_TO_ID.items():
        class_dir = train_dir / class_name
        if not class_dir.exists():
            LOGGER.warning("Class directory not found: %s", class_dir)
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in VALID_SUFFIXES:
                samples.append(Sample(path, label, path.stem))
    return samples


def collect_test_samples(test_dir: Path) -> List[Sample]:
    """Collect unlabeled test samples."""
    samples: List[Sample] = []
    if not test_dir.exists():
        LOGGER.warning("Test directory not found: %s", test_dir)
        return samples
    for path in sorted(test_dir.iterdir()):
        if path.suffix.lower() in VALID_SUFFIXES:
            samples.append(Sample(path, None, path.stem))
    return samples


class PlatesDataset(Dataset):
    """PyTorch dataset for train/val/test modes."""

    def __init__(self, samples: Sequence[Sample], transforms=None, mode: str = "train") -> None:
        self.samples = list(samples)
        self.transforms = transforms
        self.mode = mode

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = _read_rgb(sample.image_path)
        if self.transforms is not None:
            image = self.transforms(image=image)["image"]

        if self.mode == "test":
            return image, sample.image_id
        if sample.label is None:
            raise ValueError(f"Label is required in mode={self.mode} for sample {sample.image_path}")
        return image, torch.tensor(sample.label, dtype=torch.long), sample.image_id


def create_kfold_indices(samples: Sequence[Sample], n_splits: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create stratified KFold indices."""
    labels = np.array([s.label for s in samples], dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), labels))


def build_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """Build dataloader with robust defaults."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
