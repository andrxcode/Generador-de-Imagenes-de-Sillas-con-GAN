"""Training runs end to end on the CPU, with both update schemes, and is reproducible."""

import csv
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import optim

from chairgan.models import build_discriminator, build_generator
from chairgan.train import TrainConfig, set_seed, train, train_step


def make_pair(seed=0):
    set_seed(seed)
    net_g, net_d = build_generator("v1"), build_discriminator()
    opt_g = optim.Adam(net_g.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = optim.Adam(net_d.parameters(), lr=2e-4, betas=(0.5, 0.999))
    return net_g, net_d, opt_g, opt_d


@pytest.mark.parametrize("g_steps", [1, 2])
def test_step_updates_both_networks(g_steps):
    net_g, net_d, opt_g, opt_d = make_pair()
    g_before = [p.clone() for p in net_g.parameters()]
    d_before = [p.clone() for p in net_d.parameters()]
    loss_d, loss_g = train_step(net_g, net_d, opt_g, opt_d, torch.rand(8, 3, 64, 64), g_steps)
    assert torch.isfinite(torch.tensor([loss_d, loss_g])).all()
    assert any(not torch.equal(a, b) for a, b in zip(g_before, net_g.parameters(), strict=True))
    assert any(not torch.equal(a, b) for a, b in zip(d_before, net_d.parameters(), strict=True))


@pytest.mark.parametrize("g_steps", [1, 2])
def test_generator_is_updated_g_steps_times(g_steps):
    net_g, net_d, opt_g, opt_d = make_pair()
    calls = {"g": 0, "d": 0}
    step_g, step_d = opt_g.step, opt_d.step
    opt_g.step = lambda *a, **k: (calls.__setitem__("g", calls["g"] + 1), step_g(*a, **k))
    opt_d.step = lambda *a, **k: (calls.__setitem__("d", calls["d"] + 1), step_d(*a, **k))
    train_step(net_g, net_d, opt_g, opt_d, torch.rand(4, 3, 64, 64), g_steps)
    assert calls == {"g": g_steps, "d": 1}


def test_invalid_scheme_is_rejected():
    net_g, net_d, opt_g, opt_d = make_pair()
    with pytest.raises(ValueError):
        train_step(net_g, net_d, opt_g, opt_d, torch.rand(2, 3, 64, 64), g_steps=3)


@pytest.fixture
def tiny_dataset(tmp_path):
    folder = tmp_path / "data" / "chairs"
    folder.mkdir(parents=True)
    g = torch.Generator().manual_seed(0)
    for i in range(8):
        pixels = (torch.rand(100, 100, 3, generator=g) * 255).to(torch.uint8).numpy()
        Image.fromarray(pixels).save(folder / f"chair_{i}.jpg")
    return tmp_path / "data"


def test_full_run_writes_outputs_and_is_reproducible(tiny_dataset, tmp_path):
    cfg = TrainConfig(generator="v1", epochs=2, batch_size=4, sample_every=1, checkpoint_every=1)
    first = train(cfg, tiny_dataset, tmp_path / "run1")
    second = train(cfg, tiny_dataset, tmp_path / "run2")
    assert first == second  # same seed, same losses
    run = tmp_path / "run1"
    assert (run / "samples" / "epoch_0002.png").exists()
    assert (run / "checkpoints" / "generator_0002.pth").exists()
    with open(run / "losses.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2


def test_config_file_is_valid():
    cfg = TrainConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "train.yaml")
    assert cfg.generator in {"v1", "v2", "v3"} and cfg.g_steps in {1, 2}
