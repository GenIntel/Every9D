"""Space-filling-curve codes of LitePT's point serialization (z-order and Hilbert).

``z_order.py`` and ``hilbert.py`` are adapted from LitePT / Pointcept.
"""
import torch

from .hilbert import encode as _hilbert_encode
from .z_order import xyz2key as _z_order_encode


@torch.no_grad()
def encode(grid_coord: torch.Tensor, batch: torch.Tensor, depth: int, order: str) -> torch.Tensor:
    if order in ("z-trans", "hilbert-trans"):
        grid_coord = grid_coord[:, [1, 0, 2]]
    if order.startswith("z"):
        g = grid_coord.long()
        code = _z_order_encode(g[:, 0], g[:, 1], g[:, 2], b=None, depth=depth)
    elif order.startswith("hilbert"):
        code = _hilbert_encode(grid_coord, num_dims=3, num_bits=depth)
    else:
        raise ValueError(f"unknown serialization order {order}")
    return batch.long() << depth * 3 | code
