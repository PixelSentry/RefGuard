"""Selective sampling and coverage-normalized fusion of two square grids."""

import torch
from torch import nn
from torch.nn import functional as F

from refguard.registry import MODELS


def ring(x):
    """Sum the eight neighbors, excluding the central response."""
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1))
    return sum(
        padded[..., r : r + h, c : c + w]
        for r in range(3)
        for c in range(3)
        if (r, c) != (1, 1)
    )


def upscale(x, shifted=False):
    y = F.interpolate(x[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]
    return F.pad(y, (1, 1, 1, 1), mode="replicate") if shifted else y


def intersections(grid):
    return 0.25 * (grid[:, :-1, :-1] + grid[:, :-1, 1:] + grid[:, 1:, :-1] + grid[:, 1:, 1:])


@MODELS.register_module()
class PatchFusionHead(nn.Module):
    def __init__(self, sites=288):
        super().__init__()
        if sites <= 0:
            raise ValueError("At least one intersection is required")
        self.sites = sites

    def select(self, grid):
        values = intersections(grid).flatten(1)
        if self.sites > values.shape[1]:
            raise ValueError("More sites requested than available intersections")
        return values.topk(self.sites).indices

    def forward(self, grid, indices, responses):
        amplitude = grid.sqrt()
        native = upscale(amplitude * (ring(amplitude) / ring(torch.ones_like(grid))))
        seed = intersections(grid)
        shifted = seed.flatten(1).scatter(1, indices, responses).view_as(seed).sqrt()
        mask = torch.zeros_like(seed).flatten(1).scatter_(1, indices, 1.0).view_as(seed)
        count = ring(torch.ones_like(seed))
        coverage = torch.where(mask.bool(), 1.0, ring(mask) / count)
        pairs = torch.where(mask.bool(), ring(shifted), ring(mask * shifted)) * shifted / count
        fused = (native + upscale(pairs, True)) / (1 + upscale(coverage, True))
        den = fused.mean((-2, -1), keepdim=True).clamp_min(torch.finfo(fused.dtype).tiny)
        return fused * (native.mean((-2, -1), keepdim=True) / den)
