"""Four-shot detector. Reference fitting has no gradient updates."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn

from refguard.registry import MODELS

from ..task_modules import calibration, cross_reference, log_prefix, quadratic_metric
from ..task_modules.retrieval import Int8Bank


@dataclass
class FeatureGroup:
    projection: torch.Tensor
    metric: torch.Tensor
    bank: Int8Bank


@dataclass
class Prediction:
    score: float
    heatmap: np.ndarray
    indices: np.ndarray
    grid: np.ndarray


def resize(image, size):
    return np.array(image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC))


def image_batch(arrays):
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)


def angles(count, num_previous, seed):
    """Reproduce the original CPU rotation stream in isolation.

    Earlier augmented classes consumed two passes. For the current class the
    first pass was skipped before generating the stored views.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draw = torch.empty(1, device="cpu")
    for _ in range(count * (2 * num_previous + 1)):
        draw.uniform_(0, 345, generator=generator)
    for _ in range(count):
        yield draw.uniform_(0, 345, generator=generator).item()


@MODELS.register_module()
class RefGuard(nn.Module):
    """Build per-category state from four normal RGB images; infer one image at a time."""

    def __init__(
        self,
        backbone,
        probes,
        retriever,
        head,
        rotations=30,
        rotation_seed=42,
        max_prefix=23,
        border=2,
        mixed_precision=True,
    ):
        super().__init__()
        self.backbone = MODELS.build(backbone)
        self.probes = MODELS.build(probes)
        self.retriever = MODELS.build(retriever)
        self.head = MODELS.build(head)
        if rotations < 0 or max_prefix < 1 or border < 0:
            raise ValueError("Invalid reference or scoring configuration")
        self.rotations = rotations
        self.rotation_seed = rotation_seed
        self.max_prefix = max_prefix
        self.border = border
        self.mixed_precision = mixed_precision
        self.groups = []
        self.anchor = None

    def _views(self, images, originals, category, previous):
        count = 0 if category == "transistor" else self.rotations
        encoder = self.backbone
        bank = torch.empty(
            (4, 1 + count, encoder.side**2, 2, encoder.dim), device=encoder.device
        )
        stream = angles(count * 4, previous, self.rotation_seed)
        for index, (image, original) in enumerate(zip(images, originals)):
            bank[index, 0] = encoder(image_batch([original]))[0][0]
            for start in range(0, count, 2):
                rotated = [
                    resize(
                        image.rotate(next(stream), resample=Image.Resampling.NEAREST),
                        encoder.image_size,
                    )
                    for _ in range(min(2, count - start))
                ]
                bank[index, 1 + start : 1 + start + len(rotated)] = encoder(
                    image_batch(rotated)
                )[0]
        return bank

    @torch.inference_mode()
    def fit(self, images, category="", previous=0):
        """Fit a single category; previous counts preceding rotated categories."""
        if len(images) != 4:
            raise ValueError("RefGuard requires four normal support images")
        if previous < 0:
            raise ValueError("previous must be nonnegative")
        encoder = self.backbone
        images = [image.convert("RGB") for image in images]
        originals = [resize(im, encoder.image_size) for im in images]
        if len({im.tobytes() for im in originals}) != 4:
            raise ValueError("Support images must be distinct after resizing")
        self.groups = []
        self.anchor = None
        encoder.set_query_precision(False)
        views = self._views(images, originals, category, previous)
        total, aligned = self.probes(encoder, originals)
        baseline = calibration(views[:, 0, :, 0].contiguous(), self.max_prefix, self.border)
        groups = []
        for i in range(2):
            projection = cross_reference(views[:, 0, :, i].contiguous())
            metric = quadratic_metric(total[i], aligned[i], projection)
            rows = views[:, :, :, i].reshape(-1, encoder.dim)
            packed = self.retriever.build(rows @ projection)
            groups.append(FeatureGroup(projection, metric, packed))
            del rows
        del views
        encoder.set_query_precision(self.mixed_precision)
        self.groups, self.anchor = groups, baseline
        return self

    def _response(self, tokens, screen):
        energies = []
        score = None
        for i, params in enumerate(self.groups):
            query = tokens[0, :, i].contiguous() @ params.projection
            residual = self.retriever(query, params.bank)
            if i == 0 and screen:
                curve = log_prefix(residual.square().sum(1), self.max_prefix, self.border)
                score = (curve - self.anchor).max()
            energies.append(((residual @ params.metric) * residual).sum(1).clamp_min(0))
        return (energies[0] * energies[1]).sqrt()[None], score

    @torch.inference_mode()
    def forward(self, image):
        if self.anchor is None:
            raise RuntimeError("Call fit with four normal images before prediction")
        encoder = self.backbone
        if encoder.device != self.anchor.device:
            raise RuntimeError("Refit the category after changing device")
        rgb = image_batch([resize(image, encoder.image_size)])
        native, cache = encoder(rgb, save=True)
        values, score = self._response(native, True)
        grid = values.view(1, encoder.side, encoder.side)
        sites = self.head.select(grid)
        shifted = encoder.shifted(rgb, sites, cache)
        extra, _ = self._response(shifted, False)
        dense = self.head(grid, sites, extra)[0]
        if not torch.isfinite(dense).all() or not torch.isfinite(score):
            raise FloatingPointError("Non-finite output")
        coarse = dense.cpu().numpy()
        # Reproduce the floating-point Pillow readout used in the paper's evaluation.
        heatmap = Image.fromarray(coarse).resize(
            (encoder.image_size,) * 2, Image.Resampling.BILINEAR
        )
        return Prediction(score.item(), np.array(heatmap), sites[0].cpu().numpy(), coarse)
