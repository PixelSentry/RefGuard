"""Offline CPU check. Random weights and synthetic images do not measure accuracy."""

import json

import numpy as np
import torch
from PIL import Image

from refguard.apis import fit_reference, inference_detector, init_detector


def main():
    torch.set_num_threads(2)
    torch.manual_seed(3)
    rng = np.random.default_rng(112)
    images = [
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in range(5)
    ]
    model = init_detector("configs/refguard/refguard_tiny_smoke.py", device="cpu")
    fit_reference(model, images[:4])
    out = inference_detector(model, images[-1])
    assert out.heatmap.shape == (32, 32) and np.isfinite(out.heatmap).all()
    assert np.isfinite(out.score) and len(set(out.indices)) == 8
    print(
        json.dumps(
            {"heatmap": list(out.heatmap.shape), "sites": len(out.indices), "finite": True}
        )
    )


if __name__ == "__main__":
    main()
