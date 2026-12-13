"""The memorisation check must catch a planted copy, including a mirrored one."""

import numpy as np
from PIL import Image

from chairgan.memorization import (
    load_features,
    mirror,
    nearest_training_image,
    real_to_real_distances,
)


def random_images(n, seed):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (100, 100, 3), dtype=np.uint8)) for _ in range(n)]


def test_planted_copy_is_found_at_distance_zero():
    train = load_features(random_images(50, seed=0))
    queries = np.vstack([load_features(random_images(5, seed=1)), train[17:18]])
    res = nearest_training_image(queries, train)
    assert res.index[-1] == 17
    assert res.distance[-1] < 1e-3
    assert res.distance[:-1].min() > 0.05  # the genuinely new images are far away


def test_mirrored_copy_is_found():
    train = load_features(random_images(30, seed=2))
    res = nearest_training_image(mirror(train[4:5]), train)
    assert res.index[0] == 4 and res.mirrored[0] and res.distance[0] < 1e-3


def test_real_to_real_never_matches_an_image_with_itself():
    train = load_features(random_images(20, seed=3))
    assert (real_to_real_distances(train) > 0.05).all()
