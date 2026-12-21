"""The evaluation protocol of Every9D: rotation error with and without the object's
symmetries, and the IoU of the oriented 3D boxes.

A symmetry code ``syms`` (3,) says, per object axis (X right, Y top, Z back), which
rotations about that axis leave the object's canonical pose undefined:

     1   none
     2   a half turn (180 degrees)
    -1   any rotation (continuous)

The codes follow from the category's orientation labels: an axis that no label pins down
is free. They come with every sample of the dataset (``obj_syms``).
"""
from __future__ import annotations

import math

import numpy as np
import torch

_GROUPS: dict = {}


def _axis_rot(axis: int, angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R = torch.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def symmetry_group(code) -> torch.Tensor:
    """(S, 3, 3): the discrete rotations of a symmetry code, i.e. the products of the
    turns by 2 pi / n about every axis with n > 1. Continuous axes add none here; the
    rotation error below removes them directly."""
    code = tuple(int(c) for c in code)
    if code not in _GROUPS:
        per_axis = [[_axis_rot(a, 2 * math.pi * k / abs(n)) for k in range(abs(n))] if n > 1 else [torch.eye(3)]
                    for a, n in enumerate(code)]
        mats = []
        for X in per_axis[0]:
            for Y in per_axis[1]:
                for Z in per_axis[2]:
                    M = X @ Y @ Z
                    if not any(torch.allclose(M, m, atol=1e-5) for m in mats):
                        mats.append(M)
        _GROUPS[code] = torch.stack(mats)
    return _GROUPS[code]


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (..., 3, 3) -> rotation vectors (..., 3), angle in [0, pi].
    Differentiable, with finite gradients at the identity."""
    cos = (R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    sq = (v * v).sum(-1) / 4                                             # sin^2
    pos = sq > 1e-16
    sin = torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))
    angle = torch.atan2(sin, cos)
    small = sin < 1e-4
    scale = torch.where(small, 0.5 + angle ** 2 / 12, angle / (2 * torch.where(small, torch.ones_like(sin), sin)))
    out = v * scale[..., None]
    near_pi = (cos < 0) & (sin < 1e-3)
    if near_pi.any():      # the antisymmetric part vanishes at pi: read the axis off R + I
        A = (R[near_pi] + torch.eye(3, dtype=R.dtype, device=R.device)) / 2
        k = A.diagonal(dim1=-2, dim2=-1).argmax(-1)
        axis = A[torch.arange(len(k), device=R.device), :, k]
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        sign = torch.sign((axis * v[near_pi]).sum(-1, keepdim=True))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        fixed = axis * sign * angle[near_pi][..., None]
        out = out.masked_scatter(near_pi[..., None].expand_as(out), fixed)
    return out


def _norm(x):
    """Euclidean norm over the last dim, with a zero (not NaN) gradient at 0."""
    sq = (x * x).sum(-1)
    pos = sq > 1e-16
    return torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))


def rotation_error(R_pred: torch.Tensor, R_gt: torch.Tensor, syms: torch.Tensor | None = None) -> torch.Tensor:
    """Rotation error in radians, (B,). R_pred, R_gt: (B, 3, 3), object -> camera.

    Without ``syms`` the geodesic angle between the two. With ``syms`` (B, 3) the
    symmetry-aware error of the paper: the relative rotation ``R_gt^T R_pred`` is
    composed with every discrete symmetry of the object, the rotation vector's
    components along continuous axes are set to zero, and the smallest remaining angle
    is taken.
    """
    D = R_gt.transpose(-1, -2) @ R_pred
    if syms is None:
        return _norm(so3_log(D))
    errs = []
    codes, inverse = torch.unique(syms.long().cpu(), dim=0, return_inverse=True)
    inverse = inverse.to(D.device)
    for i, code in enumerate(codes.tolist()):
        sel = inverse == i
        G = symmetry_group(code).to(D)                                   # (S, 3, 3)
        log = so3_log(D[sel][:, None] @ G[None])                         # (n, S, 3)
        log = log * (torch.tensor(code, device=D.device) > 0).to(D.dtype)
        errs.append((_norm(log).min(dim=-1).values, sel))
    out = torch.zeros(D.shape[0], dtype=D.dtype, device=D.device)
    for e, sel in errs:
        out = out.masked_scatter(sel, e)
    return out


def box_corners(cam_tform_obj: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """(B, 8, 3) camera-space corners of boxes of side lengths ``size`` (B, 3), centred at
    the pose's origin and aligned with its axes."""
    signs = torch.tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)],
                         dtype=torch.float32, device=size.device)
    half = size.float()[..., None, :] / 2 * signs
    return half @ cam_tform_obj[..., :3, :3].float().transpose(-1, -2) + cam_tform_obj[..., None, :3, 3].float()


def _hull(points):
    from scipy.spatial import ConvexHull, QhullError
    try:
        return ConvexHull(points)
    except (QhullError, ValueError):
        return None


def _interior_point(halfspaces):
    """A point strictly inside all halfspaces (Chebyshev centre), or None if they do not
    intersect in a volume."""
    from scipy.optimize import linprog
    A, b = halfspaces[:, :-1], halfspaces[:, -1]
    norm = np.linalg.norm(A, axis=1, keepdims=True)
    c = np.zeros(A.shape[1] + 1)
    c[-1] = -1
    res = linprog(c, A_ub=np.hstack([A, norm]), b_ub=-b, bounds=[(None, None)] * A.shape[1] + [(0, None)])
    if not res.success or res.x[-1] <= 1e-9:
        return None
    return res.x[:-1]


def box_iou_pair(corners_a: np.ndarray, corners_b: np.ndarray) -> float:
    """IoU of two boxes given by their (8, 3) corners. A box without volume scores 0."""
    from scipy.spatial import HalfspaceIntersection, QhullError
    ha, hb = _hull(corners_a), _hull(corners_b)
    if ha is None or hb is None or ha.volume <= 0 or hb.volume <= 0:
        return 0.0
    halfspaces = np.vstack([ha.equations, hb.equations])
    inner = _interior_point(halfspaces)
    if inner is None:
        return 0.0
    try:
        hi = _hull(HalfspaceIntersection(halfspaces, inner).intersections)
    except QhullError:
        return 0.0
    inter = 0.0 if hi is None else float(hi.volume)
    union = ha.volume + hb.volume - inter
    return inter / union if union > 0 else 0.0


def box_iou(corners_a: torch.Tensor, corners_b: torch.Tensor) -> torch.Tensor:
    """IoU of oriented boxes, (B, 8, 3) x (B, 8, 3) -> (B,)."""
    a = corners_a.detach().double().cpu().numpy()
    b = corners_b.detach().double().cpu().numpy()
    out = [box_iou_pair(x, y) if np.isfinite(x).all() and np.isfinite(y).all() else 0.0 for x, y in zip(a, b)]
    return torch.tensor(out, dtype=torch.float32, device=corners_a.device)


ROT_ACC_DEG = (30, 10, 5)


def pose_metrics(pred_tform, pred_size, gt_tform, gt_size, syms, gt_box=None) -> dict:
    """Per-sample metrics, each (B,): ``rot_err_deg``, ``rot_err_deg_sym``,
    ``rot_acc_{30,10,5}deg`` and their ``_sym`` versions, ``transl_err`` (distance of the
    box centres, in the unit of the poses), ``size_err`` (mean absolute side-length error)
    and ``iou3d`` (predicted box against ``gt_box``, or against the box of the GT pose and
    size when that is None)."""
    R_pred, R_gt = pred_tform[..., :3, :3].float(), gt_tform[..., :3, :3].float()
    err = torch.rad2deg(rotation_error(R_pred, R_gt))
    err_sym = torch.rad2deg(rotation_error(R_pred, R_gt, syms))
    out = {"rot_err_deg": err, "rot_err_deg_sym": err_sym}
    for deg in ROT_ACC_DEG:
        out[f"rot_acc_{deg}deg"] = (err < deg).float()
        out[f"rot_acc_{deg}deg_sym"] = (err_sym < deg).float()
    out["transl_err"] = (pred_tform[..., :3, 3] - gt_tform[..., :3, 3]).float().norm(dim=-1)
    out["size_err"] = (pred_size - gt_size).float().abs().mean(dim=-1)
    gt_box = box_corners(gt_tform, gt_size) if gt_box is None else gt_box.float()
    out["iou3d"] = box_iou(box_corners(pred_tform, pred_size), gt_box)
    return out
