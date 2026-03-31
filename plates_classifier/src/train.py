"""Training pipeline with K-Fold CV and 3-stage fine-tuning."""

from __future__ import annotations

import copy
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from tqdm.auto import tqdm

from augmentations import get_train_transforms, get_val_transforms
from dataset import (
    PlatesDataset,
    build_loader,
    collect_train_samples,
    create_kfold_indices,
)
from models import PlatesClassifier, freeze_backbone, unfreeze_all, unfreeze_layers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
LOGGER = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str | Path) -> Dict:
    """Load YAML config as dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Trainer:
    """Trainer implementing staged fine-tuning and validation."""

    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        train_loader,
        val_loader,
        fold: int,
        model_name: str,
    ) -> None:
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.fold = fold
        self.model_name = model_name

        device_name = config.get("device", "cuda")
        if device_name == "cuda" and not torch.cuda.is_available():
            device_name = "cpu"
        self.device = torch.device(device_name)
        self.model.to(self.device)

        self.weight_decay = float(config["training"]["weight_decay"])
        self.label_smoothing = float(config["training"]["label_smoothing"])
        self.grad_clip = float(config["training"].get("grad_clip", 1.0))
        self.use_onecycle = bool(config["training"].get("use_onecycle", False))
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))
        self.criterion = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing)

        self.best_score = -np.inf
        self.best_state = None
        self.no_improve_epochs = 0
        self.patience = int(config["training"]["early_stopping_patience"])

        ckpt_root = Path(config["paths"]["checkpoints_dir"])
        ckpt_root.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = ckpt_root / f"{model_name}_fold{fold}.pt"

    def _build_optimizer(self, lr: float) -> torch.optim.Optimizer:
        return AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=self.weight_decay,
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer, total_epochs: int):
        if self.use_onecycle:
            return OneCycleLR(
                optimizer,
                max_lr=optimizer.param_groups[0]["lr"],
                epochs=total_epochs,
                steps_per_epoch=max(1, len(self.train_loader)),
            )
        return CosineAnnealingLR(optimizer, T_max=max(1, total_epochs))

    def train_epoch(self, optimizer, scheduler) -> float:
        """Run one training epoch."""
        self.model.train()
        losses: List[float] = []
        pbar = tqdm(self.train_loader, desc="train", leave=False)
        for images, labels, _ in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(optimizer)
            self.scaler.update()

            if self.use_onecycle:
                scheduler.step()

            losses.append(loss.item())
            pbar.set_postfix(loss=np.mean(losses))

        if not self.use_onecycle:
            scheduler.step()
        return float(np.mean(losses)) if losses else 0.0

    def validate(self) -> Dict[str, float]:
        """Run validation and compute metrics."""
        self.model.eval()
        losses: List[float] = []
        all_probs: List[np.ndarray] = []
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        with torch.no_grad():
            for images, labels, _ in tqdm(self.val_loader, desc="val", leave=False):
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                probs = torch.softmax(logits, dim=1)[:, 1]
                preds = torch.argmax(logits, dim=1)

                losses.append(loss.item())
                all_probs.append(probs.cpu().numpy())
                all_preds.append(preds.cpu().numpy())
                all_targets.append(labels.cpu().numpy())

        targets = np.concatenate(all_targets)
        preds = np.concatenate(all_preds)
        probs = np.concatenate(all_probs)

        metrics = {
            "val_loss": float(np.mean(losses)) if losses else 0.0,
            "accuracy": float(accuracy_score(targets, preds)),
            "f1": float(f1_score(targets, preds, average="binary")),
        }
        try:
            metrics["auc"] = float(roc_auc_score(targets, probs))
        except ValueError:
            metrics["auc"] = 0.5
        return metrics

    def _run_stage(self, epochs: int, lr: float, stage_name: str) -> None:
        optimizer = self._build_optimizer(lr=lr)
        scheduler = self._build_scheduler(optimizer, total_epochs=epochs)
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(optimizer, scheduler)
            val_metrics = self.validate()
            score = (val_metrics["accuracy"] + val_metrics["f1"] + val_metrics["auc"]) / 3.0

            LOGGER.info(
                "[%s][fold=%d][%s] epoch=%d/%d train_loss=%.4f val_loss=%.4f acc=%.4f f1=%.4f auc=%.4f",
                self.model_name,
                self.fold,
                stage_name,
                epoch,
                epochs,
                train_loss,
                val_metrics["val_loss"],
                val_metrics["accuracy"],
                val_metrics["f1"],
                val_metrics["auc"],
            )

            if score > self.best_score:
                self.best_score = score
                self.best_state = copy.deepcopy(self.model.state_dict())
                self.no_improve_epochs = 0
                torch.save(
                    {
                        "state_dict": self.best_state,
                        "score": self.best_score,
                        "model_name": self.model_name,
                        "fold": self.fold,
                    },
                    self.ckpt_path,
                )
            else:
                self.no_improve_epochs += 1
                if self.no_improve_epochs >= self.patience:
                    LOGGER.info("Early stopping triggered on stage %s", stage_name)
                    break

    def fit(self) -> Tuple[float, Path]:
        """Run 3-stage training with progressive unfreezing."""
        tr = self.config["training"]
        freeze_backbone(self.model)
        self._run_stage(int(tr["epochs_stage1"]), float(tr["lr_stage1"]), "stage1_frozen")

        unfreeze_layers(self.model, n_layers=120)
        self._run_stage(int(tr["epochs_stage2"]), float(tr["lr_stage2"]), "stage2_partial")

        unfreeze_all(self.model)
        self._run_stage(int(tr["epochs_stage3"]), float(tr["lr_stage3"]), "stage3_full")

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        return self.best_score, self.ckpt_path


def train_with_kfold(config_path: str = "configs/config.yaml", model_name: str = "efficientnet_b3") -> List[Path]:
    """Train one model architecture with stratified K-fold CV."""
    config = load_config(config_path)
    set_seed(int(config.get("seed", 42)))

    train_dir = Path(config["data"]["train_dir"])
    samples = collect_train_samples(train_dir)
    if len(samples) == 0:
        raise ValueError(f"No training samples were found in {train_dir}")

    kfold = create_kfold_indices(samples, n_splits=int(config["training"]["n_folds"]), seed=int(config.get("seed", 42)))
    ckpts: List[Path] = []

    for fold, (tr_idx, va_idx) in enumerate(kfold, start=1):
        LOGGER.info("Starting fold %d/%d for %s", fold, len(kfold), model_name)
        train_samples = [samples[i] for i in tr_idx]
        val_samples = [samples[i] for i in va_idx]

        train_ds = PlatesDataset(
            train_samples,
            transforms=get_train_transforms(int(config["data"]["img_size"])),
            mode="train",
        )
        val_ds = PlatesDataset(
            val_samples,
            transforms=get_val_transforms(int(config["data"]["img_size"])),
            mode="val",
        )
        train_loader = build_loader(
            train_ds,
            batch_size=int(config["data"]["batch_size"]),
            shuffle=True,
            num_workers=int(config["data"]["num_workers"]),
        )
        val_loader = build_loader(
            val_ds,
            batch_size=int(config["data"]["batch_size"]),
            shuffle=False,
            num_workers=int(config["data"]["num_workers"]),
        )

        model = PlatesClassifier(model_name=model_name, pretrained=bool(config["models"]["pretrained"]))
        trainer = Trainer(model, config, train_loader, val_loader, fold=fold, model_name=model_name)
        best_score, ckpt_path = trainer.fit()
        LOGGER.info("Fold %d finished: best_score=%.4f checkpoint=%s", fold, best_score, ckpt_path)
        ckpts.append(ckpt_path)

    return ckpts


if __name__ == "__main__":
    cfg_path = "configs/config.yaml"
    cfg = load_config(cfg_path)
    model_names = cfg["models"]["architectures"]
    for m in model_names:
        try:
            train_with_kfold(config_path=cfg_path, model_name=m)
        except Exception as exc:
            LOGGER.exception("Training failed for model=%s. Error=%s", m, exc)
