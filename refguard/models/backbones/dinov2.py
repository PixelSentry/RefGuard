"""A frozen DINOv2 prefix with a second pass for selected intersections."""

from math import isqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from refguard.registry import MODELS


def area_bias(indices, side, prefix, dtype):
    """Redistribute one quarter of each overlapping native patch to a new token."""
    top_left = (indices // (side - 1)) * side + indices % (side - 1)
    batch, count = indices.shape
    mass = torch.ones(batch, prefix + side**2 + count, device=indices.device)
    share = mass.new_full(indices.shape, -0.25)
    for offset in (0, 1, side, side + 1):
        mass.scatter_add_(1, prefix + top_left + offset, share)
    # A fully covered native key has zero mass and a log bias of -infinity.
    return mass.log().to(dtype)[:, None, None, :]


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x):
        left, right = self.w12(x.to(self.w12.weight.dtype)).chunk(2, dim=-1)
        return self.w3(F.silu(left) * right)


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context=None, bias=None):
        batch, length, dim = x.shape
        packed = self.qkv(x.to(self.qkv.weight.dtype))
        q, k, v = packed.reshape(batch, length, 3, self.heads, dim // self.heads).permute(
            2, 0, 3, 1, 4
        )
        if context is not None:
            k = torch.cat((context[0], k), dim=2)
            v = torch.cat((context[1], v), dim=2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(y.transpose(1, 2).reshape_as(x)), (k, v)


class Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = SwiGLU(dim, hidden)
        self.ls2 = LayerScale(dim)

    def forward(self, tokens, context, bias):
        update, kv = self.attn(self.norm1(tokens), context, bias)
        tokens = tokens + self.ls1.gamma * update
        return tokens + self.ls2.gamma * self.mlp(self.norm2(tokens)), kv


@MODELS.register_module()
class DINOv2Prefix(nn.Module):
    """Load only required blocks from a flat DINOv2 ViT-g/14 register checkpoint.

    Layers in the configuration are one-based. Outputs are raw residual streams
    in deep, intermediate order. No class or register token enters the bank.
    """

    def __init__(
        self,
        checkpoint=None,
        image_size=672,
        patch_size=14,
        dim=1536,
        heads=24,
        hidden=4096,
        pos_side=37,
        registers=4,
        mid_layers=(16, 20),
        deep_layers=(23, 24, 25, 26, 27, 28, 29),
        allow_random_init=False,
    ):
        super().__init__()
        if image_size % patch_size or patch_size % 2 or dim % heads:
            raise ValueError("Use an even patch size, a square grid and a valid head width")
        if not mid_layers or not deep_layers or min(*mid_layers, *deep_layers) < 1:
            raise ValueError("Expected nonempty one-based layer lists")
        if not checkpoint and not allow_random_init:
            raise ValueError("Supply the local DINOv2 ViT-g/14 register checkpoint")
        self.image_size, self.patch_size, self.dim = image_size, patch_size, dim
        self.side, self.prefix = image_size // patch_size, 1 + registers
        self.mid, self.deep = tuple(mid_layers), tuple(deep_layers)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )
        # Construct on meta for pretrained models to avoid a random multi-GB allocation.
        with torch.device("meta" if checkpoint else "cpu"):
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv2d(3, dim, patch_size, stride=patch_size)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.register_tokens = nn.Parameter(torch.zeros(1, registers, dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + pos_side**2, dim))
            self.blocks = nn.ModuleList(
                Block(dim, heads, hidden) for _ in range(max(*self.mid, *self.deep))
            )
        if checkpoint:
            state = torch.load(
                Path(checkpoint), map_location="cpu", weights_only=True, mmap=True
            )
            required = self.state_dict()
            missing = required.keys() - state.keys()
            if missing:
                raise ValueError(f"Invalid register checkpoint, missing {sorted(missing)[:5]}")
            self.load_state_dict(
                {k: state[k].float() for k in required}, strict=True, assign=True
            )
        self.requires_grad_(False).eval()
        # Keep the original CPU tensors (mmap-backed for a real checkpoint).
        # Casting a half-precision query model back to float loses the low
        # bits needed when building the next category's bank.
        self._linear_master = [
            (block.attn.state_dict(), block.mlp.state_dict()) for block in self.blocks
        ]

    @property
    def device(self):
        return self.mean.device

    def set_query_precision(self, mixed):
        dtype = torch.float16 if mixed and self.device.type == "cuda" else torch.float32
        self._set_linear_dtype(dtype)

    def _set_linear_dtype(self, dtype):
        for block, master in zip(self.blocks, self._linear_master):
            for layer, state in zip((block.attn, block.mlp), master):
                if next(layer.parameters()).dtype != dtype:
                    layer.load_state_dict(
                        {k: v.to(device=self.device, dtype=dtype) for k, v in state.items()},
                        assign=True,
                    )

    def _position(self):
        size = isqrt(self.pos_embed.shape[1] - 1)
        pos = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, self.dim, size, size)
        return F.interpolate(pos, size=(self.side, self.side), mode="bicubic", antialias=True)

    def _encode(self, tokens, context=None, bias=None, save=False):
        shallow, deep, cache = [], [], []
        for i, block in enumerate(self.blocks, 1):
            tokens, kv = block(tokens, None if context is None else context[i - 1], bias)
            if save:
                cache.append(tuple(t.contiguous() for t in kv))
            patch = tokens[:, self.prefix :] if context is None else tokens
            if i in self.mid:
                shallow.append(patch)
            if i in self.deep:
                deep.append(patch)
        features = torch.stack(
            (torch.stack(deep[::-1]).mean(0), torch.stack(shallow).mean(0)), dim=2
        )
        return features, cache

    def _normalize(self, images):
        if (
            images.shape[1:] != (3, self.image_size, self.image_size)
            or images.dtype != torch.uint8
        ):
            raise ValueError("Expected uint8 RGB images in BCHW at the configured resolution")
        return (images.to(self.device, dtype=torch.float32) / 255 - self.mean) / self.std

    def forward(self, images, save=False):
        patch = self.patch_embed.proj(self._normalize(images)) + self._position()
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(len(images), -1, -1)
        regs = self.register_tokens.expand(len(images), -1, -1)
        tokens = torch.cat((cls, regs, patch.flatten(2).transpose(1, 2)), dim=1)
        return self._encode(tokens, save=save)

    def shifted(self, images, indices, cache):
        """Project selected half-stride crops and attend to the frozen native keys."""
        p = self.patch_size
        offset = p // 2
        rows, cols = indices // (self.side - 1), indices % (self.side - 1)
        x = self._normalize(images)[:, :, offset:-offset, offset:-offset]
        tiles = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5)
        patches = tiles[torch.arange(len(images), device=self.device)[:, None], rows, cols]
        proj = self.patch_embed.proj
        emb = F.linear(patches.flatten(2), proj.weight.flatten(1), proj.bias)
        top_left = rows * self.side + cols
        tokens = emb + self._position().flatten(2).transpose(1, 2)[0][top_left]
        bias = area_bias(indices, self.side, self.prefix, cache[0][0].dtype)
        return self._encode(tokens, context=cache, bias=bias)[0]
