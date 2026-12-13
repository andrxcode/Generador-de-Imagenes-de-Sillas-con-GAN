"""Generator and discriminator architectures from the thesis notebook.

The layers are kept in the same order as in ``notebooks/chair_gan_thesis.ipynb`` and stored
in an ``nn.Sequential`` called ``main``, so a ``state_dict`` saved by the notebook loads
directly into these classes. ``tests/test_architectures_match_thesis.py`` checks that every
layer name and weight shape matches the notebook.

Generators take a noise vector of shape ``(N, 100, 1, 1)`` and return RGB images of shape
``(N, 3, 64, 64)`` with values in [0, 1] (sigmoid output). The discriminator returns, for each
image, the probability that it is a real chair.
"""

from __future__ import annotations

from torch import Tensor, nn

LATENT_DIM = 100
IMAGE_SIZE = 64


def weights_init(m: nn.Module) -> None:
    """DCGAN initialisation: conv weights ~ N(0, 0.02), BatchNorm weights ~ N(1, 0.02)."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def _up(
    c_in: int, c_out: int, kernel: int = 4, stride: int = 2, padding: int = 1
) -> list[nn.Module]:
    """Transposed convolution + BatchNorm + ReLU: one upsampling block."""
    return [
        nn.ConvTranspose2d(c_in, c_out, kernel, stride=stride, padding=padding, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(True),
    ]


class _Generator(nn.Module):
    main: nn.Sequential

    def forward(self, z: Tensor) -> Tensor:
        return self.main(z)


class GeneratorV1(_Generator):
    """Initial generator: 5 transposed-convolution blocks, fixed widths 512-256-128-64-3."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.main = nn.Sequential(
            *_up(latent_dim, 512, stride=2, padding=0),  # 1x1   -> 4x4
            *_up(512, 256),  # 4x4   -> 8x8
            *_up(256, 128),  # 8x8   -> 16x16
            *_up(128, 64),  # 16x16 -> 32x32
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1, bias=False),  # 32x32 -> 64x64
            nn.Sigmoid(),
        )


class GeneratorV2(_Generator):
    """5 transposed-convolution blocks with a configurable width ``ngf`` (128 in the thesis)."""

    def __init__(self, latent_dim: int = LATENT_DIM, ngf: int = 128) -> None:
        super().__init__()
        self.main = nn.Sequential(
            *_up(latent_dim, ngf * 8, stride=1, padding=0),  # 1x1   -> 4x4
            *_up(ngf * 8, ngf * 4),  # 4x4   -> 8x8
            *_up(ngf * 4, ngf * 2),  # 8x8   -> 16x16
            *_up(ngf * 2, ngf),  # 16x16 -> 32x32
            nn.ConvTranspose2d(ngf, 3, 4, stride=2, padding=1, bias=False),  # 32x32 -> 64x64
            nn.Sigmoid(),
        )


class GeneratorV3(_Generator):
    """6 blocks: the fifth reaches 64x64 and a final 1x1 transposed convolution maps to RGB.

    ``ngf`` is 64 in the thesis, so the first block has 1024 filters.
    """

    def __init__(self, latent_dim: int = LATENT_DIM, ngf: int = 64) -> None:
        super().__init__()
        self.main = nn.Sequential(
            *_up(latent_dim, ngf * 16, stride=1, padding=0),  # 1x1   -> 4x4
            *_up(ngf * 16, ngf * 8),  # 4x4   -> 8x8
            *_up(ngf * 8, ngf * 4),  # 8x8   -> 16x16
            *_up(ngf * 4, ngf * 2),  # 16x16 -> 32x32
            *_up(ngf * 2, ngf),  # 32x32 -> 64x64
            nn.ConvTranspose2d(ngf, 3, 1, stride=1, padding=0, bias=False),  # channels -> RGB
            nn.Sigmoid(),
        )


class Discriminator(nn.Module):
    """4 convolution blocks (Conv + MaxPool + BatchNorm + LeakyReLU + Dropout) and a dense head.

    The first block has no BatchNorm. Spatial size: 64 -> 31 -> 15 -> 7 -> 3, so the flattened
    feature vector has 512 * 3 * 3 = 4608 values.
    """

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()

        def block(c_in: int, c_out: int, batchnorm: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.Conv2d(c_in, c_out, 4, stride=1, padding=1, bias=False),
                nn.MaxPool2d(2, 2),
            ]
            if batchnorm:
                layers.append(nn.BatchNorm2d(c_out))
            layers += [nn.LeakyReLU(negative_slope=0.2, inplace=True), nn.Dropout(dropout)]
            return layers

        self.main = nn.Sequential(
            *block(3, 64, batchnorm=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.Flatten(),
            nn.Linear(512 * 3 * 3, 100),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(100, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x).view(-1)


GENERATORS: dict[str, type[_Generator]] = {
    "v1": GeneratorV1,
    "v2": GeneratorV2,
    "v3": GeneratorV3,
}


def build_generator(variant: str, **kwargs) -> _Generator:
    """Create one of the three thesis generators (``"v1"``, ``"v2"`` or ``"v3"``), initialised."""
    try:
        net = GENERATORS[variant](**kwargs)
    except KeyError:
        raise ValueError(
            f"unknown generator {variant!r}; choose from {sorted(GENERATORS)}"
        ) from None
    net.apply(weights_init)
    return net


def build_discriminator(**kwargs) -> Discriminator:
    """Create the thesis discriminator, initialised."""
    net = Discriminator(**kwargs)
    net.apply(weights_init)
    return net
