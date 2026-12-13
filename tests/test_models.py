import pytest
import torch

from chairgan.models import GENERATORS, LATENT_DIM, build_discriminator, build_generator


@pytest.mark.parametrize("variant", sorted(GENERATORS))
def test_generator_output_is_a_64x64_rgb_image_in_0_1(variant):
    net = build_generator(variant).eval()
    with torch.no_grad():
        out = net(torch.randn(4, LATENT_DIM, 1, 1))
    assert out.shape == (4, 3, 64, 64)
    assert out.min() >= 0 and out.max() <= 1


def test_discriminator_returns_one_probability_per_image():
    net = build_discriminator().eval()
    with torch.no_grad():
        p = net(torch.rand(5, 3, 64, 64))
    assert p.shape == (5,)
    assert ((p > 0) & (p < 1)).all()


def test_unknown_generator_is_rejected():
    with pytest.raises(ValueError, match="unknown generator"):
        build_generator("v9")


def test_initialisation_follows_dcgan():
    torch.manual_seed(0)
    net = build_generator("v1")
    conv = net.main[0].weight
    bn = net.main[1]
    assert abs(conv.std().item() - 0.02) < 0.002
    assert abs(bn.weight.mean().item() - 1.0) < 0.01
    assert torch.all(bn.bias == 0)
