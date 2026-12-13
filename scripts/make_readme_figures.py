"""Draw the README figures from the images in results/samples and results/thesis.

Usage:  python scripts/make_readme_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "results" / "samples"
THESIS = ROOT / "results" / "thesis"
FIGURES = ROOT / "results" / "figures"

INK, INK2, GRID = "#0B0B0B", "#52514E", "#E1E0D9"
plt.rcParams.update({"font.size": 11, "text.color": INK, "figure.dpi": 100})


def _clean(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GRID)


def samples_grid() -> None:
    """The 32 samples of the final model, 4 rows x 8 columns."""
    files = sorted(SAMPLES.glob("*.png"))
    fig, axes = plt.subplots(4, 8, figsize=(12, 6.2))
    for ax, f in zip(axes.flat, files, strict=False):
        ax.imshow(Image.open(f).convert("RGB"))
        _clean(ax)
    fig.subplots_adjust(wspace=0.06, hspace=0.06, left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(FIGURES / "samples.png", dpi=110, facecolor="white")
    plt.close(fig)


def gan_to_3d() -> None:
    """Selected GAN sample -> 3D chair designed from it in Blender."""
    fig = plt.figure(figsize=(13, 4.4))
    ax_gan = fig.add_axes([0.0, 0.08, 0.22, 0.80])
    ax_3d = fig.add_axes([0.27, 0.0, 0.36, 0.98])
    ax_var = fig.add_axes([0.64, 0.0, 0.36, 0.98])

    ax_gan.imshow(Image.open(THESIS / "selected_sample.png").convert("RGB"))
    ax_gan.set_title("1 · GAN sample (64×64)", fontsize=12, color=INK2, pad=8)
    ax_3d.imshow(Image.open(THESIS / "render_single.jpg"))
    ax_3d.set_title("2 · 3D design in Blender", fontsize=12, color=INK2, pad=8)
    ax_var.imshow(Image.open(THESIS / "render_three_finishes.jpg"))
    ax_var.set_title("3 · Finishes", fontsize=12, color=INK2, pad=8)
    for ax in (ax_gan, ax_3d, ax_var):
        _clean(ax)
    for ax in (ax_3d, ax_var):
        for s in ax.spines.values():
            s.set_visible(False)

    arrow = FancyArrowPatch(
        (0.225, 0.48), (0.268, 0.48), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=18, color=INK2, lw=1.6,
    )  # fmt: skip
    fig.patches.append(arrow)
    fig.savefig(FIGURES / "gan_to_3d.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    samples_grid()
    gan_to_3d()
    print("Saved samples.png and gan_to_3d.png")
