import torch


def rope3d(x: torch.Tensor, pos: torch.Tensor, base: float) -> torch.Tensor:
    """PointROPE: x (B, H, N, D), pos (B, N, 3).

    The head dim is split into x / y / z thirds; in each, the first and second half
    are rotated as (u, v) pairs by pos[axis] * base^(-i / (D/6)), the layout of
    LitePT's PointROPE kernel.
    """
    Q = x.shape[-1] // 6
    inv = base ** (-torch.arange(Q, device=x.device, dtype=torch.float32) / Q)
    out = []
    for a in range(3):
        seg = x[..., a * 2 * Q:(a + 1) * 2 * Q]
        u, v = seg[..., :Q], seg[..., Q:]
        f = (pos[..., a, None].float() * inv)[:, None]
        cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
        out += [u * cos - v * sin, v * cos + u * sin]
    return torch.cat(out, dim=-1)
