"""Albumentations pipelines for train/val/test-time augmentation."""

from __future__ import annotations

from typing import List

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(img_size: int = 384) -> A.Compose:
    """Return aggressive train-time augmentations for few-shot setting."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.08,
                scale_limit=0.12,
                rotate_limit=25,
                border_mode=0,
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.25,
                contrast_limit=0.25,
                p=0.7,
            ),
            A.HueSaturationValue(
                hue_shift_limit=12,
                sat_shift_limit=20,
                val_shift_limit=15,
                p=0.5,
            ),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.02, 0.08), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                ],
                p=0.5,
            ),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=7, p=1.0),
                    A.MedianBlur(blur_limit=5, p=1.0),
                    A.Blur(blur_limit=5, p=1.0),
                ],
                p=0.3,
            ),
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(0.05, 0.2),
                hole_width_range=(0.05, 0.2),
                fill=0,
                p=0.5,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size: int = 384) -> A.Compose:
    """Return deterministic validation transforms."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_tta_transforms(img_size: int = 384, n_variants: int = 8) -> List[A.Compose]:
    """Return a list of TTA transforms (5-10 variants recommended)."""
    variants: List[A.Compose] = [
        A.Compose([A.Resize(img_size, img_size), A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]),
        A.Compose(
            [A.Resize(img_size, img_size), A.HorizontalFlip(p=1.0), A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]
        ),
        A.Compose(
            [A.Resize(img_size, img_size), A.VerticalFlip(p=1.0), A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]
        ),
        A.Compose(
            [A.Resize(img_size, img_size), A.RandomRotate90(p=1.0), A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]
        ),
        A.Compose(
            [
                A.Resize(img_size, img_size),
                A.RandomBrightnessContrast(0.1, 0.1, p=1.0),
                A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ToTensorV2(),
            ]
        ),
        A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HueSaturationValue(8, 10, 8, p=1.0),
                A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ToTensorV2(),
            ]
        ),
        A.Compose(
            [
                A.Resize(img_size, img_size),
                A.ShiftScaleRotate(0.03, 0.05, 10, border_mode=0, p=1.0),
                A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ToTensorV2(),
            ]
        ),
        A.Compose(
            [
                A.Resize(img_size, img_size),
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ToTensorV2(),
            ]
        ),
    ]
    return variants[: max(1, min(n_variants, len(variants)))]
