"""Check whether generated chairs are copies of training images.

Compares every image in ``--generated`` with all training images (and their mirrors) and
writes:

* ``results/tables/memorization.csv``: closest training image and distance for each sample;
* ``results/figures/memorization_check.png``: the closest pairs and the distance histogram.

Usage::

    python scripts/memorization_check.py --data path/to/antic_chairs
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from chairgan.memorization import load_features, nearest_training_image, real_to_real_distances

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK2, GRID = "#2A78D6", "#EB6834", "#52514E", "#E1E0D9"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="folder with the training .jpg files")
    parser.add_argument("--generated", default=str(ROOT / "results" / "samples"))
    parser.add_argument("--n-pairs", type=int, default=8)
    args = parser.parse_args()

    train_files = sorted(Path(args.data).rglob("*.jpg"))
    gen_files = sorted(p for p in Path(args.generated).glob("*.png") if p.name != "grid.png")
    train = load_features(train_files)
    gen = load_features(gen_files)

    res = nearest_training_image(gen, train)
    ref = real_to_real_distances(train)

    tables = ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    with open(tables / "memorization.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "sample",
                "closest_training_image",
                "mirrored",
                "rms_distance",
                "share_of_real_pairs_closer",
            ]
        )
        for i, g in enumerate(gen_files):
            share = (ref < res.distance[i]).mean()
            w.writerow(
                [
                    g.name,
                    train_files[res.index[i]].name,
                    bool(res.mirrored[i]),
                    f"{res.distance[i]:.4f}",
                    f"{share:.3f}",
                ]
            )

    lo = float(np.percentile(ref, 5))
    print(f"{len(gen_files)} samples vs {len(train_files)} training images")
    print(
        f"sample -> closest training image: min {res.distance.min():.3f}, median {np.median(res.distance):.3f}"
    )
    print(f"real -> closest other real image: 5th pct {lo:.3f}, median {np.median(ref):.3f}")
    print(f"samples closer than the 5th percentile of real pairs: {(res.distance < lo).sum()}")

    # Figure: the closest pairs (the most copy-like samples) and the distance histogram
    order = np.argsort(res.distance)[: args.n_pairs]
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(3, args.n_pairs, height_ratios=[1, 1, 1.5], hspace=0.35)
    for col, i in enumerate(order):
        top = fig.add_subplot(gs[0, col])
        top.imshow(Image.open(gen_files[i]).convert("RGB"))
        top.set_title(f"{res.distance[i]:.3f}", fontsize=10, color=INK2)
        bottom = fig.add_subplot(gs[1, col])
        real = Image.open(train_files[res.index[i]]).convert("RGB")
        if res.mirrored[i]:
            real = real.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        bottom.imshow(real)
        for ax in (top, bottom):
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
        if col == 0:
            top.set_ylabel("Generated", fontsize=10, color=INK2)
            bottom.set_ylabel("Closest real", fontsize=10, color=INK2)

    ax = fig.add_subplot(gs[2, :])
    bins = np.linspace(0, max(ref.max(), res.distance.max()) * 1.02, 45)
    ax.hist(
        ref,
        bins=bins,
        color=BLUE,
        alpha=0.55,
        density=True,
        label="Real chair → closest other real chair",
    )
    ax.hist(
        res.distance,
        bins=bins,
        color=ORANGE,
        alpha=0.8,
        density=True,
        label="Generated chair → closest real chair",
    )
    ax.set_xlabel("RMS pixel distance (32×32 RGB, mirrors included)", color=INK2)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=10)
    fig.suptitle(
        f"The {args.n_pairs} generated chairs closest to a training image (distance above each)",
        fontsize=12,
        y=0.99,
    )
    out = ROOT / "results" / "figures" / "memorization_check.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor="white")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
