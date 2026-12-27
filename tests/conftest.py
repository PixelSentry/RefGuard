import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.set_num_threads(2)
    torch.manual_seed(901)


@pytest.fixture
def images():
    rng = np.random.default_rng(42)
    return [
        Image.fromarray(rng.integers(0, 256, (35, 37, 3), dtype=np.uint8)) for _ in range(6)
    ]
