"""Memorisation check: are the generated chairs new, or copies of training images?

For each generated image we look for the most similar image in the training set (and in its
horizontal mirror, since flips are a common augmentation) and measure the pixel distance
between them. A copied chair would sit at a distance close to zero, much closer than two
different real chairs usually are. So the reference is the same distance measured between
each real chair and its closest *other* real chair.

Distance: root-mean-square difference of RGB values in [0, 1] after resizing both images to
``size`` x ``size``. It is a deliberately simple, transparent measure; it detects copies and
near-copies, not "same style" or "same idea".
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

FEATURE_SIZE = 32


def load_features(
    images: Iterable[Image.Image | str | Path], size: int = FEATURE_SIZE
) -> np.ndarray:
    """Array of shape (N, size*size*3) with RGB values in [0, 1]."""
    feats = []
    for item in images:
        img = item if isinstance(item, Image.Image) else Image.open(item)
        img = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        feats.append(np.asarray(img, dtype=np.float32).reshape(-1) / 255.0)
    return np.stack(feats)


def mirror(features: np.ndarray, size: int = FEATURE_SIZE) -> np.ndarray:
    """Horizontally flipped copy of a feature array."""
    return features.reshape(-1, size, size, 3)[:, :, ::-1, :].reshape(len(features), -1)


def rms_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix (len(a), len(b)) of RMS distances between rows."""
    sq = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2.0 * a @ b.T
    return np.sqrt(np.clip(sq, 0.0, None) / a.shape[1])


@dataclass
class NearestResult:
    index: np.ndarray  # index of the closest training image for each query
    distance: np.ndarray  # RMS distance to it
    mirrored: np.ndarray  # True if the closest match was the flipped training image


def nearest_training_image(
    queries: np.ndarray, train: np.ndarray, include_mirror: bool = True
) -> NearestResult:
    d = rms_distances(queries, train)
    mirrored = np.zeros(len(queries), dtype=bool)
    if include_mirror:
        d_flip = rms_distances(queries, mirror(train))
        mirrored = d_flip.min(1) < d.min(1)
        d = np.minimum(d, d_flip)
    idx = d.argmin(1)
    return NearestResult(idx, d[np.arange(len(queries)), idx], mirrored)


def real_to_real_distances(train: np.ndarray, include_mirror: bool = True) -> np.ndarray:
    """For each training image, the distance to its closest *other* training image.

    Uses the same rule as ``nearest_training_image`` (mirrors included), and never matches an
    image with itself or its own mirror.
    """
    d = rms_distances(train, train)
    if include_mirror:
        d = np.minimum(d, rms_distances(train, mirror(train)))
    np.fill_diagonal(d, np.inf)
    return d.min(1)
