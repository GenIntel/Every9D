"""LitePT encoder (5 stages, encoder only), as the baseline configures it, in plain torch.

Follows LitePT / Pointcept's implementation step for step. Three compiled pieces are
replaced by torch with the same arithmetic: spconv's submanifold convolution
(``sparse.py``), torch_scatter's segment reductions, and flash-attention plus the
PointROPE CUDA kernel in the attention stages.

Stages 0-2 are convolution blocks, stages 3-4 attention blocks over patches of points
in a space-filling-curve order (z-order / Hilbert, one of four orders per block).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import rope3d
from .serialization import encode
from .sparse import SubMConv3d, neighbour_map

ORDERS = ("z", "z-trans", "hilbert", "hilbert-trans")
DEPTHS = (2, 2, 2, 6, 2)
CHANNELS = (36, 72, 144, 252, 504)
HEADS = (2, 4, 8, 14, 28)
CONV = (True, True, True, False, False)
PATCH = 1024
ROPE_FREQ = 100.0
DROP_PATH = 0.3           # stochastic depth, rising linearly over the 14 blocks; training only


def _bn(c):
    return nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)


class _Points:
    """One stage's points: feat (N, C), coord (N, 3), grid (N, 3) int, batch (N,)."""

    def __init__(self, feat, coord, grid, batch):
        self.feat, self.coord, self.grid, self.batch = feat, coord, grid, batch
        self.offset = torch.cumsum(batch.bincount(), 0)
        self._nbr = {}
        self.order = self.inverse = None

    def nbr(self, k):
        if k not in self._nbr:
            idx = torch.cat([self.batch[:, None].int(), self.grid.int()], dim=1)
            self._nbr[k] = neighbour_map(idx, k)
        return self._nbr[k]

    def serialize(self, generator):
        depth = int(self.grid.max() + 1).bit_length()
        assert depth <= 16
        code = torch.stack([encode(self.grid, self.batch, depth, o) for o in ORDERS])
        order = torch.argsort(code)
        inverse = torch.zeros_like(order).scatter_(
            1, order, torch.arange(code.shape[1], device=order.device).repeat(code.shape[0], 1))
        perm = torch.randperm(code.shape[0], generator=generator)  # LitePT shuffles the orders
        self.order, self.inverse = order[perm], inverse[perm]

    def padding(self, patch):
        """LitePT's patch padding: (pad, unpad, cu_seqlens)."""
        offset = self.offset
        count = torch.diff(offset, prepend=offset.new_zeros(1))
        count_pad = torch.div(count + patch - 1, patch, rounding_mode="trunc") * patch
        big = count > patch
        count_pad = ~big * count + big * count_pad
        _off = F.pad(offset, (1, 0))
        _off_pad = F.pad(torch.cumsum(count_pad, 0), (1, 0))
        pad = torch.arange(_off_pad[-1], device=offset.device)
        unpad = torch.arange(_off[-1], device=offset.device)
        cu = []
        for i in range(len(offset)):
            unpad[_off[i]:_off[i + 1]] += _off_pad[i] - _off[i]
            if count[i] != count_pad[i]:
                pad[_off_pad[i + 1] - patch + (count[i] % patch):_off_pad[i + 1]] = \
                    pad[_off_pad[i + 1] - 2 * patch + (count[i] % patch):_off_pad[i + 1] - patch]
            pad[_off_pad[i]:_off_pad[i + 1]] -= _off_pad[i] - _off[i]
            cu.append(torch.arange(_off_pad[i], _off_pad[i + 1], step=patch, dtype=torch.int64,
                                   device=offset.device))
        return pad, unpad, F.pad(torch.cat(cu), (0, 1), value=int(_off_pad[-1]))


def _segment(x, ptr, reduce):
    seg = torch.diff(ptr)
    return torch.segment_reduce(x, reduce, lengths=seg, axis=0)


class _Stem(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = SubMConv3d(cin, cout, 5, bias=False)
        self.norm = _bn(cout)
        self.act = nn.GELU()

    def forward(self, p):
        p.feat = self.act(self.norm(self.conv(p.feat, p.nbr(5))))
        return p


class _Down(nn.Module):
    """Grid pooling by 2: max over each new cell's points, mean coordinate."""

    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Linear(cin, cout)
        self.norm = _bn(cout)
        self.act = nn.GELU()

    def forward(self, p):
        g = torch.div(p.grid, 2, rounding_mode="trunc").long() | p.batch.long().view(-1, 1) << 48
        g, cluster, counts = torch.unique(g, sorted=True, return_inverse=True, return_counts=True, dim=0)
        g = g & ((1 << 48) - 1)
        _, idx = torch.sort(cluster)
        ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
        feat = _segment(self.proj(p.feat)[idx], ptr, "max")
        coord = _segment(p.coord[idx], ptr, "mean")
        q = _Points(feat, coord, g.int(), p.batch[idx[ptr[:-1]]])
        q.feat = self.act(self.norm(q.feat))
        return q


class _Attention(nn.Module):
    def __init__(self, c, heads, order_index):
        super().__init__()
        self.h, self.order_index = heads, order_index
        self.scale = (c // heads) ** -0.5
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)

    def forward(self, p):
        H, C = self.h, p.feat.shape[1]
        pad, unpad, cu = p.padding(PATCH)
        order = p.order[self.order_index][pad]
        inverse = unpad[p.inverse[self.order_index]]
        qkv = self.qkv(p.feat)[order]
        # LitePT runs flash-attention in fp16, with the rotation applied in fp32; on the
        # CPU fp32 throughout
        dt = torch.float16 if qkv.is_cuda else torch.float32
        q, k, v = (t.to(dt).reshape(-1, H, C // H).transpose(0, 1)[None] for t in qkv.chunk(3, -1))
        pos = p.grid[order].float()[None]
        q, k = rope3d(q.float(), pos, ROPE_FREQ).to(dt), rope3d(k.float(), pos, ROPE_FREQ).to(dt)
        q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))           # (N, H, D)
        out = torch.empty_like(v)
        starts, ends = cu[:-1], cu[1:]
        lens = ends - starts
        for n in lens.unique().tolist():
            s = starts[lens == n]
            idx = s[:, None] + torch.arange(n, device=s.device)[None]  # (S, n)
            Q, K, V = (x[idx].transpose(1, 2) for x in (q, k, v))      # (S, H, n, D)
            out[idx] = F.scaled_dot_product_attention(Q, K, V, scale=self.scale).transpose(1, 2)
        p.feat = self.proj(out.reshape(-1, C).to(qkv.dtype)[inverse])
        return p


class _Mlp(nn.Module):
    def __init__(self, c, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(c, hidden), nn.GELU(), nn.Linear(hidden, c)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def _drop_path(x, p, training):
    """timm's DropPath on point features (N, C): each point's branch is dropped with
    probability p and the rest rescaled, as LitePT applies it."""
    if not training or p == 0.0:
        return x
    keep = x.new_empty(x.shape[0], 1).bernoulli_(1.0 - p)
    return x * keep / (1.0 - p)


class _Block(nn.Module):
    def __init__(self, c, heads, conv, order_index, drop_path=0.0):
        super().__init__()
        self.conv = conv
        self.drop_path = drop_path
        if conv:     # conv blocks: x + LN(Linear(SubMConv(x)))
            self.cpe_conv = SubMConv3d(c, c, 3, bias=True)
            self.cpe_linear = nn.Linear(c, c)
            self.cpe_norm = nn.LayerNorm(c)
        else:        # attention blocks: LN, then pre-norm attention + MLP
            self.norm0 = nn.LayerNorm(c)
            self.norm1 = nn.LayerNorm(c)
            self.attn = _Attention(c, heads, order_index)
            self.norm2 = nn.LayerNorm(c)
            self.mlp = _Mlp(c, 4 * c)

    def forward(self, p):
        if self.conv:
            p.feat = p.feat + self.cpe_norm(self.cpe_linear(self.cpe_conv(p.feat, p.nbr(3))))
            return p
        p.feat = self.norm0(p.feat)
        shortcut = p.feat
        p.feat = self.norm1(p.feat)
        p.feat = shortcut + _drop_path(self.attn(p).feat, self.drop_path, self.training)
        p.feat = p.feat + _drop_path(self.mlp(self.norm2(p.feat)), self.drop_path, self.training)
        return p


class _Stage(nn.Module):
    def __init__(self, s, drop_path):
        super().__init__()
        self.down = _Down(CHANNELS[s - 1], CHANNELS[s]) if s else None
        rates = torch.linspace(0, drop_path, sum(DEPTHS))[sum(DEPTHS[:s]):sum(DEPTHS[:s + 1])].tolist()
        self.blocks = nn.ModuleList([_Block(CHANNELS[s], HEADS[s], CONV[s], i % len(ORDERS), rates[i])
                                     for i in range(DEPTHS[s])])
        self.serialize = not CONV[s]


class LitePT(nn.Module):
    """``forward(feat, coord, batch)`` -> last-stage tokens (M, 504), their mean
    coordinates (M, 3) and batch index (M,), sorted by batch."""

    def __init__(self, in_channels=384, grid_size=0.005, drop_path=DROP_PATH):
        super().__init__()
        self.grid_size = grid_size
        self.stem = _Stem(in_channels, CHANNELS[0])
        self.stages = nn.ModuleList([_Stage(s, drop_path) for s in range(len(DEPTHS))])

    def forward(self, feat, coord, batch, generator=None):
        grid = torch.div(coord - coord.min(0)[0], self.grid_size, rounding_mode="trunc").int()
        p = self.stem(_Points(feat, coord, grid, batch))
        for st in self.stages:
            if st.down is not None:
                p = st.down(p)
            if st.serialize:
                p.serialize(generator)
            for blk in st.blocks:
                p = blk(p)
        return p.feat, p.coord, p.batch
