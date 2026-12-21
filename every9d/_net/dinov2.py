"""DINOv2 ViT-S/14, as facebookresearch/dinov2 builds it for torch.hub (no registers).

The module names match the official state dict, so Meta's released
``dinov2_vits14_pretrain.pth`` loads as it is. The baseline keeps DINOv2 frozen, so
its checkpoints do not repeat those weights. Network code after the DINOv2
repository (Apache 2.0).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_VITS14_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class _Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.h = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class _Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x):
        return x * self.gamma


class _Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, num_heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = _LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DINOv2(nn.Module):
    """``forward(x)`` returns the tokens *before* the final norm, (B, 1 + h * w, dim),
    which is what the baseline reads (cls token first)."""

    def __init__(self, dim=384, depth=12, num_heads=6, mlp_ratio=4, patch_size=14, img_size=518):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = dim
        n = (img_size // patch_size) ** 2
        self.patch_embed = _PatchEmbed(patch_size, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))     # unused, kept so the official weights load
        self.blocks = nn.ModuleList([_Block(dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)                   # unused, kept so the official weights load
        self._pos_cache = {}

    def _pos(self, h, w, dtype):
        """The position embedding bicubically resized to h x w patches, as DINOv2 does
        it (scale factor with its 0.1 offset), cached per size."""
        key = (h, w, dtype, self.pos_embed.device, self.pos_embed._version)
        if key not in self._pos_cache:
            pe = self.pos_embed.float()
            M = int(math.sqrt(pe.shape[1] - 1))
            patch = pe[:, 1:].reshape(1, M, M, -1).permute(0, 3, 1, 2)
            if (h, w) != (M, M):
                patch = F.interpolate(patch, mode="bicubic", antialias=False,
                                      scale_factor=((h + 0.1) / M, (w + 0.1) / M))
                assert patch.shape[-2:] == (h, w)
            patch = patch.permute(0, 2, 3, 1).reshape(1, h * w, -1)
            self._pos_cache.clear()
            self._pos_cache[key] = torch.cat([pe[:, :1], patch], dim=1).to(dtype)
        return self._pos_cache[key]

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.patch_embed(x)
        t = torch.cat([self.cls_token.expand(B, -1, -1), t], dim=1)
        t = t + self._pos(H // self.patch_size, W // self.patch_size, t.dtype)
        for blk in self.blocks:
            t = blk(t)
        return t
