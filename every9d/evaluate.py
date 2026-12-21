"""Evaluate a checkpoint on the Every9D test split.

    python -m every9d eval --checkpoint every9d
    python -m every9d eval --checkpoint every9d_imagenet3d --fraction 0.1

Reports rotation accuracy at 30 / 10 / 5 degrees, without and with the object's
symmetries, the median symmetry-aware rotation error and the 3D box IoU, as means over
all test frames and as means over the per-category means.
"""
from __future__ import annotations

import json
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from .data import Every9DFrames, collate
from .metrics import pose_metrics
from .model import build_net

REPORT = ("rot_acc_30deg", "rot_acc_10deg", "rot_acc_5deg", "rot_acc_30deg_sym", "rot_acc_10deg_sym",
          "rot_acc_5deg_sym", "iou3d")


@torch.no_grad()
def evaluate(net, loader, device, seed: int = 0, log_every: int = 100) -> dict:
    net.eval()
    gen = torch.Generator().manual_seed(seed)
    per_sample, cats = defaultdict(list), []
    for i, b in enumerate(loader):
        out = net(b["rgb"].to(device), b["depth"][:, None].to(device), b["mask"][:, None].float().to(device),
                  b["K"].to(device), generator=gen)
        m = pose_metrics(out["cam_tform_obj"].float().cpu(), out["size"].float().cpu(), b["cam_tform_obj"],
                         b["size"], b["syms"], b["box"])
        for k, v in m.items():
            per_sample[k].append(v)
        cats += b["category"]
        if log_every and (i + 1) % log_every == 0:
            n = len(cats)
            print(f"  {n} frames, 30 deg sym {torch.cat(per_sample['rot_acc_30deg_sym']).mean() * 100:.1f}", flush=True)
    per_sample = {k: torch.cat(v) for k, v in per_sample.items()}
    names = sorted(set(cats))
    index = torch.tensor([names.index(c) for c in cats])
    res = {"frames": len(cats), "categories": len(names)}
    for k in REPORT:
        v = per_sample[k]
        res[k] = 100 * v.mean().item()
        res[k + "_category_mean"] = 100 * torch.stack([v[index == c].mean() for c in range(len(names))]).mean().item()
    res["rot_err_deg_sym_median"] = per_sample["rot_err_deg_sym"].median().item()
    res["rot_err_deg_median"] = per_sample["rot_err_deg"].median().item()
    return res


def print_table(res: dict) -> None:
    print(f"\n{res['frames']} frames, {res['categories']} categories")
    print(f"{'':30s}{'frame mean':>12s}{'category mean':>15s}")
    for k in REPORT:
        print(f"{k:30s}{res[k]:12.1f}{res[k + '_category_mean']:15.1f}")
    print(f"{'rot_err_deg_median':30s}{res['rot_err_deg_median']:12.1f}")
    print(f"{'rot_err_deg_sym_median':30s}{res['rot_err_deg_sym_median']:12.1f}")


def main(args) -> None:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = build_net(args.checkpoint, args.dinov2).to(device)
    data = Every9DFrames(args.split, data_dir=args.data_dir, fraction=args.fraction)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    res = evaluate(net, loader, device, seed=args.seed)
    print_table(res)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"checkpoint": str(args.checkpoint), "split": args.split, "fraction": args.fraction, **res},
                      f, indent=2)
        print(f"wrote {args.out}")
