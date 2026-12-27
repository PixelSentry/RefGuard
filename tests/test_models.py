from itertools import permutations

import numpy as np
import pytest
import torch
from mmengine.config import Config

from refguard.apis import fit_reference, inference_detector, init_detector
from refguard.models.backbones.dinov2 import area_bias
from refguard.models.dense_heads import PatchFusionHead
from refguard.models.task_modules.probes import paired_views
from refguard.models.task_modules.retrieval import (
    Int8Retriever,
    cross_reference,
    log_prefix,
    quantize,
)

TINY = "configs/refguard/refguard_tiny_smoke.py"
FULL = "configs/refguard/refguard_g14_4shot.py"


def test_precision_switch_restores_original_weights():
    encoder = init_detector(TINY, device="cpu").backbone
    original = {k: p.detach().clone() for k, p in encoder.named_parameters()}
    encoder._set_linear_dtype(torch.float16)
    assert encoder.blocks[0].attn.qkv.weight.dtype == torch.float16
    assert encoder.blocks[0].mlp.w12.weight.dtype == torch.float16
    encoder.set_query_precision(False)
    for key, param in encoder.named_parameters():
        assert torch.equal(param, original[key]) and not param.requires_grad


def test_paper_configuration():
    cfg = Config.fromfile(FULL).model
    assert cfg.head.sites == 288 and cfg.backbone.image_size == 672
    assert cfg.probes.repeats == 8 and cfg.max_prefix == 23
    with pytest.raises(ValueError, match="checkpoint"):
        init_detector(FULL, device="cpu")


def test_cross_reference_matches_explicit_pairs():
    x = torch.randn(4, 5, 6, dtype=torch.float64)
    expected = torch.zeros(6, 6, dtype=x.dtype)
    for i, patches in enumerate(x):
        residuals = []
        for j, donor in enumerate(x):
            if i != j:
                residuals.append(patches - donor[torch.cdist(patches, donor).argmin(1)])
        for left, right in permutations(residuals, 2):
            expected += left.T @ right / 6
    eigen, basis = torch.linalg.eigh(expected)
    vals = eigen.clamp_min(0)
    projection = basis @ torch.diag((1 + vals / vals.mean()).rsqrt()) @ basis.T
    torch.testing.assert_close(cross_reference(x), projection)
    torch.testing.assert_close(cross_reference(x.flip(0)), projection)


def test_int8_search_matches_full_scores():
    x = torch.randn(15, 16)
    y = torch.randn(43, 16)
    engine = Int8Retriever(4, 9)
    bank = engine.build(y)
    query, step = quantize((x - bank.mean) * bank.scale)
    dot = query.int() @ bank.codes.int().T
    scores = 2 * step[:, None] * bank.steps[None] * dot + bank.bias[None]
    nearest = scores.argmax(1)
    decoded = bank.codes.float() * bank.steps[:, None] * bank.scale + bank.mean
    torch.testing.assert_close(engine(x, bank), x - decoded[nearest])


def test_zero_variation_and_flat_map():
    retriever = Int8Retriever(3, 4)
    x = torch.ones(12, 8)
    torch.testing.assert_close(retriever(x, retriever.build(x)), torch.zeros_like(x))
    head = PatchFusionHead(4)
    grid = torch.zeros(1, 8, 8)
    decoded = head(grid, head.select(grid), torch.zeros(1, 4))
    torch.testing.assert_close(decoded, torch.zeros(1, 16, 16))


def test_attention_mass_and_overlap():
    indices = torch.tensor([[0, 1, 3, 4]])
    mass = area_bias(indices, 4, 5, torch.float32).exp().flatten()
    assert mass[5 + 5] == 0
    assert mass.sum() == 21
    torch.testing.assert_close(mass[:5], torch.ones(5))
    torch.testing.assert_close(mass[-4:], torch.ones(4))


def test_decode_preserves_uniform_maps():
    head = PatchFusionHead(sites=7)
    grid = torch.ones(2, 8, 8) * torch.tensor([3.0, 5.0])[:, None, None]
    vals = grid[:, 0, :7]
    out = head(grid, head.select(grid), vals)
    torch.testing.assert_close(out, grid[:, 0, 0, None, None].expand(2, 16, 16))


def test_prefix_ignores_boundary():
    d = torch.ones(48, 48)
    d[0, :] = 1000
    torch.testing.assert_close(log_prefix(d, 23, 2), torch.zeros(23, dtype=torch.float64))


def test_probe_sign_swap():
    img = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    mask = np.array([[1, 0], [0, 1]], dtype=np.int8)
    np.testing.assert_array_equal(
        paired_views(img, mask, 4, 0), paired_views(img, 1 - mask, 4, 0)[::-1]
    )


def test_checkpoint_load_and_refit(tmp_path, images):
    net = init_detector(TINY, device="cpu")
    with pytest.raises(RuntimeError, match="fit"):
        inference_detector(net, images[4])
    with pytest.raises(ValueError, match="four"):
        fit_reference(net, images[:3])
    with pytest.raises(ValueError, match="distinct"):
        fit_reference(net, [images[0]] * 4)
    ckpt = tmp_path / "tiny.pth"
    torch.save(net.backbone.state_dict(), ckpt)
    restored = init_detector(TINY, ckpt, "cpu", {"model.head.sites": 5})
    a = inference_detector(fit_reference(net, images[:4]), images[4])
    b = inference_detector(fit_reference(restored, images[:4]), images[4])
    assert len(a.indices) == 8 and len(b.indices) == 5
    assert a.score == b.score
    assert a.heatmap.shape == (32, 32) and np.isfinite(a.heatmap).all()
    assert not np.allclose(a.heatmap, b.heatmap)
    c = inference_detector(fit_reference(net, images[:4]), images[4])
    np.testing.assert_array_equal(a.heatmap, c.heatmap)


def test_rotation_exception(images):
    net = init_detector(TINY, device="cpu", cfg_options={"model.rotations": 2})
    fit_reference(net, images[:4], "bottle")
    assert len(net.groups[0].bank.codes) == 4 * 3 * 64
    fit_reference(net, images[:4], "transistor")
    assert len(net.groups[0].bank.codes) == 4 * 64
