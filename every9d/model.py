"""The Every9D baseline: category-level 9D pose (rotation, translation, box size) of an
object from one RGB-D crop and the object's mask.

DINOv2-S patch features are lifted through the depth map into a point cloud of 1,024
masked points, encoded by LitePT, mean-pooled, joined with DINOv2's class token and
mapped by a two-layer MLP to translation, a 6D rotation and the three box side lengths.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._net.dinov2 import DINOV2_VITS14_URL, DINOv2
from ._net.litept import LitePT

HF_REPO = "GenIntelLab/Every9D-Pose"
CHECKPOINTS = {                       # name -> file in HF_REPO
    "every9d": "every9d_pose_every9d.pth",
    "every9d_imagenet3d": "every9d_pose_every9d_imagenet3d.pth",
}
CROP = 256            # input crop side, pixels
CROP_MARGIN = 1.3     # crop side = longer side of the mask's bounding box x this
PTS_COUNT = 1024      # masked depth points the encoder sees per object
_GL = torch.tensor([1.0, -1.0, -1.0])       # OpenCV <-> OpenGL camera axes


def _resize_nearest(x, H_out, W_out):
    """Nearest-neighbour resize that samples at the centres of the output cells."""
    B, C, H_in, W_in = x.shape
    sx, sy = W_in / W_out, H_in / H_out
    gy, gx = torch.meshgrid(
        torch.arange(sy / 2.0 - 0.5, sy / 2.0 - 0.5 + (H_out - 1) * sy + 1e-10, sy, dtype=x.dtype, device=x.device),
        torch.arange(sx / 2.0 - 0.5, sx / 2.0 - 0.5 + (W_out - 1) * sx + 1e-10, sx, dtype=x.dtype, device=x.device),
        indexing="ij")
    gx = (gx - (W_in - 1) / 2.0) / (W_in - 1) * 2.0
    gy = (gy - (H_in - 1) / 2.0) / (H_in - 1) * 2.0
    grid = torch.stack((gx, gy), dim=-1)[None].repeat(B, 1, 1, 1)
    return F.grid_sample(x, grid, padding_mode="border", mode="nearest", align_corners=True)


def _sample_pts(x, pxl2d):
    """Bilinear features of x (B, C, H, W) at pixels pxl2d (B, N, 2) -> (B, N, C)."""
    H, W = x.shape[-2:]
    g = torch.stack([pxl2d[..., 0] / (W - 1.0) * 2.0 - 1.0, pxl2d[..., 1] / (H - 1.0) * 2.0 - 1.0], dim=-1)
    return F.grid_sample(x, g[:, None], mode="bilinear", padding_mode="zeros", align_corners=True)[:, :, 0].permute(0, 2, 1)


def rot6d_to_matrix(d6):
    """6D rotation (Zhou et al., 2019) to a matrix: Gram-Schmidt, then the column order
    and sign the checkpoints were trained with."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    r = torch.stack((b1, b2, b3), dim=-2)[..., [0, 2, 1]]
    return r * r.new_tensor([1.0, 1.0, -1.0])


class Every9DPoseNet(nn.Module):
    """The network on 256 x 256 crops, in the OpenGL camera frame (+X right, +Y up,
    -Z forward).

    ``forward(rgb, depth, mask, K)``: rgb (B, 3, 256, 256) in [0, 1]; depth (B, 1, 256,
    256), 0 where missing; mask (B, 1, 256, 256); K (B, 4, 4) the crop's pinhole
    intrinsics. The point cloud is normalised before it is encoded, so the depth's unit
    is free as long as the object's extent stays between about 0.01 and 100 of it
    (metres are fine, millimetres are not); the outputs are in that unit.

    Returns ``cam_tform_obj`` (B, 4, 4), a rigid transform from the object's box-centred
    canonical frame to the camera, and ``size`` (B, 3), the box side lengths along the
    object's X, Y, Z.
    """

    def __init__(self):
        super().__init__()
        self.dino = DINOv2()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.litept = LitePT(in_channels=384, grid_size=0.005)
        self.mlp = nn.Linear(504 + 384, 1024)
        self.transl = nn.Linear(1024, 3)
        self.rot = nn.Linear(1024, 6)
        self.size = nn.Linear(1024, 3)
        self.softplus = nn.Softplus(beta=2 * float(np.log(2)))
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()                      # frozen
        return self

    def trainable_state_dict(self):
        """The weights without DINOv2's, which stay Meta's released ones."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("dino.")}

    def _cloud(self, featmap, depth, mask, K, generator):
        """1,024 masked depth points per object with their DINOv2 features, normalised by
        the cloud's median and the 0.9-quantile of its absolute deviations."""
        B, _, H, W = depth.shape
        featmap = F.normalize(featmap, p=2, dim=1)
        depth = depth.clone()
        valid = ((mask > 0.999) & (depth > 1e-5)).float()
        empty = valid.flatten(1).sum(-1) == 0
        depth[empty] = 1.0
        valid[empty] = 1.0
        v, u = torch.meshgrid(torch.arange(H, device=depth.device, dtype=depth.dtype),
                              torch.arange(W, device=depth.device, dtype=depth.dtype), indexing="ij")
        pxl = torch.stack([u, v], -1)[None].expand(B, H, W, 2)
        Kinv = torch.linalg.inv(K)
        hom = torch.cat([pxl, torch.ones_like(pxl)], -1)                         # (B, H, W, 4)
        pts = (Kinv[:, None, None] @ hom[..., None])[..., :3, 0] * depth[:, 0, ..., None]
        pts = pts * _GL.to(pts)

        fm = F.interpolate(featmap, size=(featmap.shape[-2] * 2, featmap.shape[-1] * 2), mode="bilinear",
                           align_corners=False)
        h, w = fm.shape[-2:]
        valid = _resize_nearest(valid, h, w)
        empty = valid.flatten(1).sum(-1) == 0      # a mask too thin to survive the resize
        pts = pts.clone()
        pts[empty] = 1.0
        valid[empty] = 1.0
        pts = _resize_nearest(pts.permute(0, 3, 1, 2), h, w).permute(0, 2, 3, 1)
        pxl = _resize_nearest(pxl.permute(0, 3, 1, 2).contiguous(), h, w).permute(0, 2, 3, 1)
        sel_pts, sel_pxl = [], []
        for b in range(B):
            m = valid[b, 0].bool()
            p, q = pts[b, m], pxl[b, m]
            ids = torch.randperm(p.shape[0], generator=generator)
            if ids.shape[0] < PTS_COUNT:
                ids = ids.repeat(PTS_COUNT // ids.shape[0] + 1)
            ids = ids[:PTS_COUNT].to(p.device)
            sel_pts.append(p[ids])
            sel_pxl.append(q[ids])
        pts, pxl = torch.stack(sel_pts), torch.stack(sel_pxl)
        feats = _sample_pts(fm, pxl / ((W // featmap.shape[-1]) / 2))

        center = pts.median(dim=1).values                                       # (B, 3)
        dev = (pts - center[:, None]).abs().flatten(1).quantile(0.9, dim=-1)
        scale = (1.0 / (2 * dev + 1e-5)).clamp(1e-2, 1e2)                       # (B,)
        pts = ((pts - center[:, None]) * scale[:, None, None]).clamp(-10, 10)
        return pts, feats, center, scale

    def forward(self, rgb, depth, mask, K, generator=None):
        B = rgb.shape[0]
        x = (rgb - self.rgb_mean) / self.rgb_std
        x = F.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False)
        with torch.no_grad():
            t = self.dino(x)                                                     # (B, 1 + 32 * 32, 384)
        cls = F.normalize(t[:, 0], p=2, dim=1)
        featmap = t[:, 1:].reshape(B, 32, 32, -1).permute(0, 3, 1, 2)

        pts, feats, center, scale = self._cloud(featmap, depth, mask, K, generator)
        batch = torch.arange(B, device=pts.device).repeat_interleave(pts.shape[1])
        tok, _, tok_batch = self.litept(feats.reshape(-1, feats.shape[-1]), pts.reshape(-1, 3), batch,
                                        generator=generator)
        tok = tok.float()
        pooled = torch.zeros(B, tok.shape[1], device=tok.device, dtype=tok.dtype).index_add_(0, tok_batch, tok)
        pooled = pooled / torch.bincount(tok_batch, minlength=B).clamp(min=1)[:, None]

        feat = torch.relu(self.mlp(torch.cat([pooled, cls], dim=1)))
        transl = self.transl(feat) / scale[:, None] + center
        size = self.softplus(self.size(feat)) / scale[:, None]
        T = torch.eye(4, device=feat.device, dtype=feat.dtype).repeat(B, 1, 1)
        T = torch.cat([torch.cat([rot6d_to_matrix(self.rot(feat)), transl[:, :, None]], dim=2), T[:, 3:]], dim=1)
        return dict(cam_tform_obj=T, size=size)


def _crop_params(mask):
    """Square crop around a mask: the longer side of its bounding box x 1.3, centred on
    the box. Returns (left, top, side) in pixels."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    x0, x1, y0, y1 = xs.min().item(), xs.max().item(), ys.min().item(), ys.max().item()
    side = max(x1 - x0 + 1, y1 - y0 + 1) * CROP_MARGIN
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy - side / 2, side


def _crop(img, left, top, side, mode):
    """img (C, H, W) -> (C, CROP, CROP): output pixel j samples source pixel
    left + (j + 0.5) * side / CROP (pixel centres at integers), zeros outside."""
    C, H, W = img.shape
    j = (torch.arange(CROP, dtype=torch.float32, device=img.device) + 0.5) * side / CROP
    gx = (left + j) / (W - 1) * 2 - 1
    gy = (top + j) / (H - 1) * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1)[None]
    return F.grid_sample(img[None].float(), grid, mode=mode, padding_mode="zeros", align_corners=True)[0]


def _as_tensor(x, dtype=None):
    t = x if torch.is_tensor(x) else torch.from_numpy(np.array(x))
    t = t.detach().cpu()
    return t if dtype is None else t.to(dtype)


def load_dinov2_state(path=None):
    """Meta's ``dinov2_vits14_pretrain.pth``: from ``path``, from the file the
    ``EVERY9D_DINOV2`` environment variable names, or downloaded once into torch's hub
    cache."""
    path = path or os.environ.get("EVERY9D_DINOV2")
    if path:
        return torch.load(path, map_location="cpu", weights_only=True)
    return torch.hub.load_state_dict_from_url(DINOV2_VITS14_URL, map_location="cpu", weights_only=True)


def resolve_checkpoint(name_or_path):
    """A released checkpoint's name (``every9d``, ``every9d_imagenet3d``; downloaded from
    the Hugging Face Hub) or the path of a local ``.pth`` file."""
    if str(name_or_path) in CHECKPOINTS:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(HF_REPO, CHECKPOINTS[str(name_or_path)])
    if not Path(name_or_path).is_file():
        raise FileNotFoundError(f"{name_or_path} is neither a file nor one of {sorted(CHECKPOINTS)}")
    return str(name_or_path)


def build_net(checkpoint=None, dinov2_path=None):
    """``Every9DPoseNet`` with DINOv2's weights and, when ``checkpoint`` is given (a name
    or a path, see ``resolve_checkpoint``), the trained ones."""
    net = Every9DPoseNet()
    net.dino.load_state_dict(load_dinov2_state(dinov2_path))
    if checkpoint is not None:
        state = torch.load(resolve_checkpoint(checkpoint), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        missing, unexpected = net.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("dino.")]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint does not fit: missing {missing}, unexpected {unexpected}")
    return net


class Every9DPose(nn.Module):
    """``model(rgb, depth, mask, K)``: the 9D pose of the object(s) the mask(s) select in
    a full image.

    Args:
        checkpoint: ``"every9d"`` (trained on Every9D), ``"every9d_imagenet3d"`` (trained
            on Every9D + ImageNet3D), or the path of a ``.pth`` file.
        dinov2_path: DINOv2-S weights; see ``load_dinov2_state``.
        device: defaults to CUDA when available.
        seed: seeds the random draw of the 1,024 points (and LitePT's order shuffle), so
            the same input gives the same output. None draws anew each call.
    """

    def __init__(self, checkpoint: str | Path = "every9d", dinov2_path: str | Path | None = None,
                 device: str | torch.device | None = None, seed: int | None = 0):
        super().__init__()
        self.seed = seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = build_net(checkpoint, dinov2_path).eval().to(self.device)

    @torch.no_grad()
    def forward(self, rgb, depth, mask, K, camera: str = "opencv") -> dict:
        """
        Args:
            rgb: (H, W, 3) uint8, or float in [0, 1].
            depth: (H, W), aligned with rgb; 0 where missing. Sensor, rendered or
                estimated depth, in metres or any unit in which the object measures
                between about 0.01 and 100.
            mask: (H, W) bool for one object, or (N, H, W) for N objects in the image
                (run as one batch).
            K: (3, 3) pinhole intrinsics of the image, in pixels.
            camera: "opencv" (x right, y down, z forward) or "opengl" (x right, y up,
                z backward) for the camera frame of the output.

        Returns:
            A dict of CPU float tensors, with a leading N when ``mask`` is (N, H, W):
            ``cam_tform_obj`` (4, 4), the rigid transform from the object's canonical
            frame (X right, Y top, Z back, origin at the box centre) to the camera, and
            ``size`` (3,), the box side lengths along the object's X, Y, Z. Translation
            and size are in the unit of ``depth``.
        """
        if camera not in ("opencv", "opengl"):
            raise ValueError(f"camera must be opencv or opengl, got {camera}")
        rgb = _as_tensor(rgb)
        rgb = rgb.float() / 255.0 if rgb.dtype == torch.uint8 else rgb.float()
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"rgb must be (H, W, 3), got {tuple(rgb.shape)}")
        depth = _as_tensor(depth, torch.float32)
        masks = _as_tensor(mask).bool()
        single = masks.ndim == 2
        masks = masks[None] if single else masks
        H, W = rgb.shape[:2]
        if depth.shape != (H, W) or masks.shape[1:] != (H, W):
            raise ValueError(f"rgb {tuple(rgb.shape)}, depth {tuple(depth.shape)} and mask "
                             f"{tuple(masks.shape)} must share H x W")
        K = _as_tensor(K, torch.float32)
        if K.shape != (3, 3):
            raise ValueError(f"K must be (3, 3), got {tuple(K.shape)}")

        crops = []
        for i, m in enumerate(masks):
            if not m.any():
                raise ValueError(f"mask {i} is empty")
            left, top, side = _crop_params(m)
            a = CROP / side
            Kc = torch.eye(4)
            Kc[:2, :2], Kc[:2, 2] = K[:2, :2] * a, (K[:2, 2] - torch.tensor([left, top])) * a - 0.5
            crops.append((_crop(rgb.permute(2, 0, 1), left, top, side, "bilinear"),
                          _crop(depth[None], left, top, side, "nearest"),
                          _crop(m[None].float(), left, top, side, "nearest"), Kc))
        r, d, mk, Kc = (torch.stack(x).to(self.device) for x in zip(*crops))
        if not ((mk > 0.5) & (d > 1e-5)).flatten(1).any(1).all():
            raise ValueError("an object has no valid depth inside its mask")

        gen = torch.Generator().manual_seed(int(self.seed)) if self.seed is not None else None
        out = {k: v.float().cpu() for k, v in self.net(r, d, mk, Kc, generator=gen).items()}
        if camera == "opencv":
            out["cam_tform_obj"] = torch.diag(torch.cat([_GL, torch.ones(1)])) @ out["cam_tform_obj"]
        return {k: v[0] for k, v in out.items()} if single else out


def box_corners(cam_tform_obj, size) -> torch.Tensor:
    """The 8 corners (..., 8, 3) of the box in the camera frame."""
    T, size = _as_tensor(cam_tform_obj).float(), _as_tensor(size).float()
    signs = torch.tensor([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    return (signs * size[..., None, :]) @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]
