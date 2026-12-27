"""Cross-reference statistics, held-out calibration and compact patch search."""

from dataclasses import dataclass
from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F

from refguard.registry import MODELS


def cross_reference(originals):
    """Fit a feature transform from different donor images per anchor patch."""
    shots, length, dim = originals.shape
    if shots < 3:
        raise ValueError("At least two donors per image are required")
    bank = originals.flatten(0, 1)
    bias = -bank.square().sum(1)
    total = bank.new_zeros(dim, dim)
    diagonal = torch.zeros_like(total)
    offsets = torch.arange(shots, device=bank.device)
    for i, anchors in enumerate(originals):
        sim = torch.addmm(bias[None], anchors, bank.T, alpha=2)
        matches = sim.view(length, shots, length).argmax(-1)
        del sim
        indices = (matches + offsets * length)[:, offsets != i]
        residuals = anchors[:, None] - bank[indices]
        signed = residuals.sum(1)
        rows = residuals.flatten(0, 1)
        total += signed.T @ signed
        diagonal += rows.T @ rows
    donors = shots - 1
    cross = (total - diagonal) / (donors * (donors - 1))
    eig, basis = torch.linalg.eigh(cross)
    positive = eig.clamp_min(0)
    factors = (1 + positive / positive.mean().clamp_min(1e-9)).rsqrt()
    return (basis * factors) @ basis.T


def log_prefix(distances, max_prefix, border):
    """Log top-k means after pooling the native grid and trimming its edges."""
    size = isqrt(distances.numel())
    pooled = F.avg_pool2d(distances.view(1, 1, size, size), 2, stride=1)
    if border:
        pooled = pooled[..., border:-border, border:-border]
    if not 1 <= max_prefix <= pooled.numel():
        raise ValueError("Invalid prefix count for pooled grid")
    peaks = pooled.flatten().topk(max_prefix).values.double()
    counts = torch.arange(1, max_prefix + 1, device=peaks.device)
    return (peaks.cumsum(0) / counts).clamp_min(1e-30).log()


def calibration(deep, max_prefix, border):
    """Refit the transform on three original images for each held-out curve."""
    curves = []
    for i, held_out in enumerate(deep):
        rest = torch.cat((deep[:i], deep[i + 1 :]))
        projection = cross_reference(rest)
        bank = rest.flatten(0, 1) @ projection
        query = held_out @ projection
        sim = torch.addmm(-bank.square().sum(1)[None], query, bank.T, alpha=2)
        d = (query.square().sum(1) - sim.amax(1)).clamp_min(1e-30)
        curves.append(log_prefix(d, max_prefix, border))
    return torch.stack(curves).mean(0)


def quantize(rows):
    step = (rows.abs().amax(1) / 127).clamp_min(1e-12)
    code = (rows / step[:, None]).round().clamp(-127, 127).to(torch.int8)
    return code.contiguous(), step


@dataclass
class Int8Bank:
    codes: torch.Tensor
    steps: torch.Tensor
    bias: torch.Tensor
    mean: torch.Tensor
    scale: torch.Tensor


def integer_product(query, bank):
    """Accumulate signed bytes into int32, including partial CUDA tiles."""
    if query.is_cuda and hasattr(torch, "_int_mm") and query.size(1) % 8 == 0:
        q = F.pad(query, (0, 0, 0, (-len(query)) % 16))
        b = F.pad(bank, (0, 0, 0, (-len(bank)) % 16))
        return torch._int_mm(q, b.T)[: len(query), : len(bank)]
    if query.is_cuda:
        # Codes in [-127, 127] are exactly representable in float64.
        return (query.double() @ bank.double().T).int()
    return query.int() @ bank.int().T


@MODELS.register_module()
class Int8Retriever(nn.Module):
    """Exhaustive search in tiles. An exact tie selects the first reference row."""

    def __init__(self, query_chunk=768, bank_chunk=4096):
        super().__init__()
        if min(query_chunk, bank_chunk) < 1:
            raise ValueError("Chunk sizes must be positive")
        self.query_chunk, self.bank_chunk = query_chunk, bank_chunk

    def build(self, bank):
        mean = bank.mean(0)
        scale = bank.std(0).clamp_min(1e-5).sqrt()
        codes, steps, bias = [], [], []
        for chunk in bank.split(8192):
            code, step = quantize((chunk - mean) / scale)
            centered = code.float() * step[:, None] * scale
            codes.append(code)
            steps.append(step)
            bias.append(-centered.square().sum(1))
        return Int8Bank(torch.cat(codes), torch.cat(steps), torch.cat(bias), mean, scale)

    def forward(self, query, bank):
        encoded, steps = quantize((query - bank.mean) * bank.scale)
        matches = []
        for start in range(0, len(query), self.query_chunk):
            tile = encoded[start : start + self.query_chunk]
            best = steps.new_full((len(tile),), -torch.inf)
            ids = torch.zeros_like(best, dtype=torch.long)
            for off in range(0, len(bank.codes), self.bank_chunk):
                end = off + self.bank_chunk
                dots = integer_product(tile, bank.codes[off:end])
                multiplier = (
                    2 * steps[start : start + len(tile), None] * bank.steps[None, off:end]
                )
                scores = torch.addcmul(bank.bias[None, off:end], dots.float(), multiplier)
                value, row = scores.max(1)
                ids = torch.where(value > best, row + off, ids)
                best = torch.maximum(best, value)
            matches.append(ids)
        index = torch.cat(matches)
        neighbor = bank.codes[index].float() * bank.steps[index, None] * bank.scale + bank.mean
        return query - neighbor
