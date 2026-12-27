"""Normal-only displacement probes and quadratic localization energy."""

import numpy as np
import torch
from torch import nn

from refguard.registry import MODELS


def paired_views(rgb, field, patch_size, axis):
    """Apply opposite one-pixel shifts with reflecting image boundaries."""
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    if axis == 0:
        plus, minus = padded[2:, 1:-1], padded[:-2, 1:-1]
    else:
        plus, minus = padded[1:-1, 2:], padded[1:-1, :-2]
    signs = field.repeat(patch_size, 0).repeat(patch_size, 1)[..., None].astype(bool)
    return np.stack((np.where(signs, plus, minus), np.where(signs, minus, plus)))


def quadratic_metric(total, aligned, projection):
    """Project first, then combine repeatability with unaligned variation."""
    p = projection.double()
    t = p.T @ total @ p
    a = p.T @ aligned @ p
    unit = t.diagonal().mean()
    if unit <= 0:
        raise ValueError("No displacement response. Check reference images and features")
    eye = torch.eye(len(t), device=t.device, dtype=t.dtype)
    eig, axes = torch.linalg.eigh((a + a.T) * 0.5)
    signal = (axes * eig.clamp_min(0)) @ axes.T / unit
    noise = eye + (t - a) / unit

    def inverse(matrix):
        return torch.cholesky_inverse(torch.linalg.cholesky((matrix + matrix.T) / 2))

    weight = 2 * (inverse(noise) - inverse(noise + eye + signal))
    return weight.float() / unit.float()


@MODELS.register_module()
class DisplacementProbes(nn.Module):
    def __init__(self, repeats=8, seed=195017):
        super().__init__()
        if repeats < 2:
            raise ValueError("At least two sign fields are required")
        self.repeats, self.seed = repeats, seed

    def forward(self, encoder, images):
        rng = np.random.default_rng(self.seed)
        dim = encoder.dim
        totals = torch.zeros((2, dim, dim), dtype=torch.float64, device=encoder.device)
        aligned = torch.zeros_like(totals)
        for image in images:
            total = torch.zeros_like(totals)
            cross = torch.zeros_like(totals)
            for axis in (0, 1):
                signed_sum = 0
                for _ in range(self.repeats):
                    field = rng.integers(0, 2, size=(encoder.side, encoder.side), dtype=np.int8)
                    pair = paired_views(image, field, encoder.patch_size, axis)
                    (first, second), _ = encoder(torch.from_numpy(pair).permute(0, 3, 1, 2))
                    delta = ((first - second) * 0.5).double().transpose(0, 1).contiguous()
                    total += delta.transpose(1, 2) @ delta
                    sign = torch.as_tensor(2 * field - 1, device=encoder.device).reshape(
                        1, -1, 1
                    )
                    signed_sum = signed_sum + sign * delta
                cross += signed_sum.transpose(1, 2) @ signed_sum
            totals += total
            aligned += (cross - total) / (self.repeats - 1)
        return totals, aligned
