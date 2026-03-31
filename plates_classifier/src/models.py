"""Model definitions and backbone freezing helpers."""

from __future__ import annotations

from typing import Iterable

import timm
import torch
from torch import nn

SUPPORTED_MODELS = {
    "efficientnet_b0",
    "efficientnet_b1",
    "efficientnet_b2",
    "efficientnet_b3",
    "efficientnet_b4",
    "efficientnet_b5",
    "efficientnet_b6",
    "efficientnet_b7",
    "vit_base_patch16_224",
    "convnext_base",
    "swin_base_patch4_window7_224",
}


class PlatesClassifier(nn.Module):
    """Binary classifier wrapper around timm backbones."""

    def __init__(self, model_name: str = "efficientnet_b3", pretrained: bool = True, num_classes: int = 2) -> None:
        super().__init__()
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model_name}'. Add it to SUPPORTED_MODELS if needed.")

        self.model_name = model_name
        self.backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        in_features = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


def _iter_backbone_parameters(model: PlatesClassifier) -> Iterable[nn.Parameter]:
    return model.backbone.parameters()


def freeze_backbone(model: PlatesClassifier) -> None:
    """Freeze all backbone layers, keep classifier trainable."""
    for param in _iter_backbone_parameters(model):
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_layers(model: PlatesClassifier, n_layers: int = 2) -> None:
    """Unfreeze last N parameter tensors in the backbone."""
    params = list(_iter_backbone_parameters(model))
    if n_layers <= 0:
        return
    for param in params[-n_layers:]:
        param.requires_grad = True


def unfreeze_all(model: PlatesClassifier) -> None:
    """Unfreeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = True
