"""Generate chair images from saved generator weights.

Usage::

    python -m chairgan.sample --weights runs/latest/checkpoints/generator_0600.pth \
        --generator v3 --n 64 --out samples/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from .models import GENERATORS, LATENT_DIM


@torch.no_grad()
def generate(net_g: torch.nn.Module, n: int, seed: int | None = None) -> torch.Tensor:
    """``n`` images of shape (3, 64, 64) in [0, 1]."""
    device = next(net_g.parameters()).device
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    net_g.eval()
    z = torch.randn(n, LATENT_DIM, 1, 1, device=device, generator=gen)
    return net_g(z).cpu()


def load_generator(weights: str | Path, variant: str) -> torch.nn.Module:
    net_g = GENERATORS[variant]()
    net_g.load_state_dict(torch.load(weights, map_location="cpu"))
    return net_g


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sample chairs from a trained generator.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--generator", default="v3", choices=sorted(GENERATORS))
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="samples")
    args = parser.parse_args(argv)

    images = generate(load_generator(args.weights, args.generator), args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_image(images, out / "grid.png", nrow=8)
    for i, img in enumerate(images):
        save_image(img, out / f"chair_{i:04d}.png")
    print(f"Saved {len(images)} chairs to {out}/")


if __name__ == "__main__":
    main()
