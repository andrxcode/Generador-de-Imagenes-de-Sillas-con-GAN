"""Image loading.

The thesis trained on pixel values in [0, 1] (``transforms.ToTensor`` without normalisation),
which matches the sigmoid output of the generators. The dataset images are 100x100, so
``Resize(64)`` already gives 64x64; ``CenterCrop`` only matters for non-square images.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .models import IMAGE_SIZE


def image_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),  # [0, 255] -> [0, 1]
        ]
    )


def make_dataloader(
    root: str | Path,
    batch_size: int = 32,
    image_size: int = IMAGE_SIZE,
    seed: int | None = None,
    num_workers: int = 0,
) -> DataLoader:
    """Shuffled loader over an ``ImageFolder`` tree (``root/<any_subfolder>/*.jpg``).

    With the Kaggle dataset, ``root`` is the folder that contains ``antic_chairs/``.
    """
    dataset = datasets.ImageFolder(str(root), transform=image_transform(image_size))
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
