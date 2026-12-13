"""Adversarial training, with the two update schemes compared in the thesis.

* ``g_steps=1`` (notebook "trainer 1"): one generator update per discriminator update, using
  the same fake batch the discriminator has just seen.
* ``g_steps=2`` (notebook "trainer 2"): two generator updates per discriminator update, each
  with a fresh noise batch. It was used to stop the discriminator from overpowering the
  generator.

Both use binary cross-entropy and Adam with ``betas=(0.5, 0.999)``.

Usage::

    python -m chairgan.train --config configs/train.yaml --data /kaggle/input/antic-chairs
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn, optim
from torchvision.utils import save_image

from .data import make_dataloader
from .models import LATENT_DIM, build_discriminator, build_generator


@dataclass
class TrainConfig:
    generator: str = "v3"
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    epochs: int = 600
    batch_size: int = 32
    g_steps: int = 2
    seed: int = 42
    sample_every: int = 10  # epochs between sample grids (fixed noise)
    checkpoint_every: int = 50  # epochs between saved weights; the last epoch is always saved

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
        return cls(**raw)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (seeds libraries that still use the legacy global RNG)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_step(
    net_g: nn.Module,
    net_d: nn.Module,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
    real: Tensor,
    g_steps: int = 1,
    criterion: nn.Module | None = None,
) -> tuple[float, float]:
    """One discriminator update followed by ``g_steps`` generator updates.

    Returns the discriminator loss and the last generator loss.
    """
    if g_steps not in (1, 2):
        raise ValueError("g_steps must be 1 (scheme 1:1) or 2 (scheme 2:1)")
    criterion = criterion or nn.BCELoss()
    n, device = real.size(0), real.device
    ones = torch.ones(n, device=device)
    zeros = torch.zeros(n, device=device)

    # Discriminator: real chairs -> 1, generated chairs -> 0
    net_d.zero_grad()
    err_d_real = criterion(net_d(real), ones)
    fake = net_g(torch.randn(n, LATENT_DIM, 1, 1, device=device))
    err_d_fake = criterion(net_d(fake.detach()), zeros)
    err_d = err_d_real + err_d_fake
    err_d.backward()
    opt_d.step()

    # Generator: make the discriminator answer 1 for generated chairs
    for k in range(g_steps):
        if g_steps == 2 or k > 0:
            fake = net_g(torch.randn(n, LATENT_DIM, 1, 1, device=device))
        net_g.zero_grad()
        err_g = criterion(net_d(fake), ones)
        err_g.backward()
        opt_g.step()

    return err_d.item(), err_g.item()


def train(cfg: TrainConfig, data_root: str | Path, out_dir: str | Path) -> list[dict]:
    """Full training run. Writes sample grids, checkpoints and ``losses.csv`` to ``out_dir``."""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    loader = make_dataloader(data_root, batch_size=cfg.batch_size, seed=cfg.seed)
    net_g = build_generator(cfg.generator).to(device)
    net_d = build_discriminator().to(device)
    betas = (cfg.beta1, cfg.beta2)
    opt_g = optim.Adam(net_g.parameters(), lr=cfg.lr_g, betas=betas)
    opt_d = optim.Adam(net_d.parameters(), lr=cfg.lr_d, betas=betas)
    criterion = nn.BCELoss()
    fixed_noise = torch.randn(32, LATENT_DIM, 1, 1, device=device)

    history: list[dict] = []
    for epoch in range(1, cfg.epochs + 1):
        net_g.train()
        net_d.train()
        sum_d = sum_g = 0.0
        for real, _ in loader:
            loss_d, loss_g = train_step(
                net_g, net_d, opt_g, opt_d, real.to(device), cfg.g_steps, criterion
            )
            sum_d += loss_d
            sum_g += loss_g
        row = {"epoch": epoch, "loss_d": sum_d / len(loader), "loss_g": sum_g / len(loader)}
        history.append(row)
        print(f"[{epoch}/{cfg.epochs}] loss_D {row['loss_d']:.4f}  loss_G {row['loss_g']:.4f}")

        if epoch % cfg.sample_every == 0 or epoch == cfg.epochs:
            net_g.eval()
            with torch.no_grad():
                grid = net_g(fixed_noise).cpu()
            save_image(grid, out / "samples" / f"epoch_{epoch:04d}.png", nrow=8)
        if epoch % cfg.checkpoint_every == 0 or epoch == cfg.epochs:
            torch.save(net_g.state_dict(), out / "checkpoints" / f"generator_{epoch:04d}.pth")
            torch.save(net_d.state_dict(), out / "checkpoints" / f"discriminator_{epoch:04d}.pth")

    with open(out / "losses.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss_d", "loss_g"])
        writer.writeheader()
        writer.writerows(history)
    (out / "config.yaml").write_text(
        "\n".join(f"{k}: {v}" for k, v in asdict(cfg).items()) + "\n", encoding="utf-8"
    )
    return history


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the chair GAN.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data", required=True, help="folder that contains antic_chairs/")
    parser.add_argument("--out", default="runs/latest")
    args = parser.parse_args(argv)
    train(TrainConfig.from_yaml(args.config), args.data, args.out)


if __name__ == "__main__":
    main()
