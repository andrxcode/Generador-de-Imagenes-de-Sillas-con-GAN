"""The package must contain exactly the networks used in the thesis.

The notebook defines each network in its own cell (three generators and one discriminator).
This test runs those cells on the CPU, builds the networks and compares every layer name and
weight shape with the classes in ``src/chairgan/models.py``. If the two ever drift apart, the
weights saved by the notebook would no longer load into the package.
"""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from chairgan.models import Discriminator, GeneratorV1, GeneratorV2, GeneratorV3

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "chair_gan_thesis.ipynb"

# First line of the notebook cell that defines each network
CELL_MARKERS = {
    "v1": "# GENERADOR 1",
    "v2": "# GENERADOR 2",
    "v3": "# GENERADOR 3",
    "d": "class D(nn.Module)",
}
PACKAGE = {"v1": GeneratorV1, "v2": GeneratorV2, "v3": GeneratorV3, "d": Discriminator}


def notebook_cell(marker: str) -> str:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    matches = [
        "".join(c["source"])
        for c in cells
        if c["cell_type"] == "code" and "".join(c["source"]).lstrip().startswith(marker)
    ]
    assert len(matches) == 1, f"expected one cell starting with {marker!r}, found {len(matches)}"
    return matches[0]


def build_from_notebook(key: str) -> nn.Module:
    """Run the notebook cell and return the network it creates (netG or netD)."""
    namespace = {
        "torch": torch,
        "nn": nn,
        "device": torch.device("cpu"),
        "latent_dim": 100,
        "weights_init": lambda m: None,
    }
    exec(notebook_cell(CELL_MARKERS[key]), namespace)
    return namespace["netD" if key == "d" else "netG"]


def shapes(net: nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(t.shape) for name, t in net.state_dict().items()}


@pytest.mark.parametrize("key", sorted(CELL_MARKERS))
def test_same_layers_and_shapes_as_notebook(key):
    assert shapes(PACKAGE[key]()) == shapes(build_from_notebook(key))


@pytest.mark.parametrize("key", sorted(CELL_MARKERS))
def test_notebook_weights_load_into_package(key):
    thesis_net = build_from_notebook(key)
    package_net = PACKAGE[key]()
    package_net.load_state_dict(thesis_net.state_dict())  # raises if anything differs
