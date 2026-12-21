"""Submanifold sparse 3-D convolution in plain torch.

Replaces spconv's ``SubMConv3d`` (same weight layout, (C_out, k, k, k, C_in)): an
output exists exactly at every input voxel, and gathers the input voxels at
offsets -k//2 .. k//2 around it. The baseline runs it on 1,024 points per frame, so
a gather and a matmul per kernel offset is fast enough and needs no compiled
extension.
"""
import itertools

import torch
import torch.nn as nn


def neighbour_map(indices: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """For voxels ``indices`` (N, 4) = (batch, x, y, z), the row of each voxel's
    neighbour at every kernel offset, (k^3, N), -1 where the neighbour is empty."""
    idx = indices.long()
    c = kernel_size // 2
    xyz = idx[:, 1:] + c                                          # >= 0 after any offset
    side = int(xyz.max()) + c + 1
    key = ((idx[:, 0] * side + xyz[:, 0]) * side + xyz[:, 1]) * side + xyz[:, 2]
    sorted_key, perm = key.sort()
    out = []
    for d in itertools.product(range(-c, c + 1), repeat=3):
        n = xyz + torch.tensor(d, device=idx.device)
        nkey = ((idx[:, 0] * side + n[:, 0]) * side + n[:, 1]) * side + n[:, 2]
        pos = torch.searchsorted(sorted_key, nkey).clamp(max=len(key) - 1)
        hit = sorted_key[pos] == nkey
        out.append(torch.where(hit, perm[pos], torch.full_like(pos, -1)))
    return torch.stack(out)


class SubMConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super().__init__()
        self.kernel_size = kernel_size
        k = kernel_size
        self.weight = nn.Parameter(torch.zeros(out_channels, k, k, k, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, feat: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        """feat (N, C_in); nbr from ``neighbour_map`` with this kernel size."""
        w = self.weight.flatten(1, 3)                             # (C_out, k^3, C_in)
        out = feat.new_zeros(feat.shape[0], w.shape[0])
        for o in range(w.shape[1]):
            rows = (nbr[o] >= 0).nonzero(as_tuple=True)[0]
            if len(rows):
                out.index_add_(0, rows, feat[nbr[o, rows]] @ w[:, o].T)
        return out if self.bias is None else out + self.bias
