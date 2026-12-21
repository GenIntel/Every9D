"""Train the baseline on Every9D's training split.

    python -m every9d train --out runs/every9d                     # one GPU
    torchrun --nproc_per_node 4 -m every9d train --out runs/every9d --batch-size 32

The paper's schedule: 100,000 optimizer steps at 128 samples per step (4 GPUs x 32),
AdamW (lr 1e-4, weight decay 5e-4), a linear warm-up over the first 100 steps, the
learning rate times 0.98 every 2,000 steps with a floor of 1e-5, loss = translation L1 +
0.1 x rotation angle + size L1. ``--batch-size`` is per process, so on one GPU pass
``--batch-size 128`` (or fewer and ``--accumulate``) for the same number of samples per step.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Every9DFrames, collate
from .metrics import rotation_error
from .model import build_net

LOSS_WEIGHTS = dict(transl=1.0, rot=0.1, size=1.0)
EPOCH_STEPS = 2000          # the learning rate decays once per this many optimizer steps


def pose_loss(out, batch, sym_loss: bool = False):
    """Translation L1 (summed over x, y, z) + 0.1 x rotation angle in radians + size L1
    (summed over the three sides), each a mean over the batch. Returns (loss, parts)."""
    T, gt = out["cam_tform_obj"].float(), batch["cam_tform_obj"]
    parts = dict(
        transl=(T[:, :3, 3] - gt[:, :3, 3]).abs().sum(-1).mean(),
        rot=rotation_error(T[:, :3, :3], gt[:, :3, :3], batch["syms"] if sym_loss else None).mean(),
        size=(out["size"].float() - batch["size"]).abs().sum(-1).mean(),
    )
    return sum(LOSS_WEIGHTS[k] * v for k, v in parts.items()), parts


def _augment():
    import torchvision.transforms as T
    return T.Compose([
        T.RandomSolarize(threshold=0.5, p=0.2),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8),
    ])


def main(args) -> None:
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    distributed = world > 1
    if distributed:
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = out_dir / "last.pth"

    net = build_net(None, args.dinov2).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=5e-4, betas=(0.9, 0.999), eps=1e-8)
    step = 0
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"], strict=False)
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        if rank == 0:
            print(f"resumed {last} at step {step}")
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index]) if distributed else net

    data = Every9DFrames(args.split, data_dir=args.data_dir, shuffle=True, repeat=True, seed=args.seed + step,
                         shard_index=rank, shard_count=world)
    loader = iter(DataLoader(data, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate,
                             drop_last=True, persistent_workers=args.workers > 0))
    augment = _augment()
    if rank == 0:
        n = sum(p.numel() for p in params)
        print(f"{n / 1e6:.1f}M trainable parameters, {world} process(es) x batch {args.batch_size} "
              f"x {args.accumulate} accumulated = {world * args.batch_size * args.accumulate} samples per step")

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        return max(args.lr * 0.98 ** (s // EPOCH_STEPS), args.lr_min)

    net.train()
    t0, seen = time.time(), 0
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accumulate):
            b = next(loader)
            b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}
            rgb = torch.stack([augment(x) for x in b["rgb"]])
            out = model(rgb, b["depth"][:, None], b["mask"][:, None].float(), b["K"])
            loss, parts = pose_loss(out, b, sym_loss=args.sym_loss)
            (loss / args.accumulate).backward()
            seen += len(rgb)
        opt.step()
        step += 1
        if rank == 0 and step % args.log_every == 0:
            dt = time.time() - t0
            print(f"step {step:6d}  loss {loss.item():.4f}  " + "  ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                  + f"  lr {lr_at(step - 1):.2e}  {seen * world / dt:.0f} samples/s", flush=True)
            t0, seen = time.time(), 0
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            tmp = last.with_suffix(".tmp")
            torch.save({"model": net.trainable_state_dict(), "optimizer": opt.state_dict(), "step": step}, tmp)
            tmp.replace(last)
            if step == args.steps:
                torch.save(net.trainable_state_dict(), out_dir / "every9d_pose.pth")
                print(f"wrote {out_dir / 'every9d_pose.pth'}")
