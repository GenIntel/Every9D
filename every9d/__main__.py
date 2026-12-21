"""Command line: ``python -m every9d {predict,eval,train} ...`` (or ``every9d ...``)."""
from __future__ import annotations

import argparse
import json


def _predict(args) -> None:
    import numpy as np
    from PIL import Image

    from .model import Every9DPose, box_corners
    rgb = np.array(Image.open(args.rgb).convert("RGB"))
    depth = np.load(args.depth) if args.depth.endswith(".npy") else np.array(Image.open(args.depth))
    depth = depth.astype(np.float32) * args.depth_scale
    mask = np.array(Image.open(args.mask))
    mask = (mask[..., 0] if mask.ndim == 3 else mask) > 0
    fx, fy, cx, cy = args.K
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
    out = Every9DPose(args.checkpoint, dinov2_path=args.dinov2, device=args.device)(rgb, depth, mask, K, camera=args.camera)
    res = {"cam_tform_obj": out["cam_tform_obj"].tolist(), "size": out["size"].tolist(),
           "box_corners": box_corners(out["cam_tform_obj"], out["size"]).tolist(), "camera": args.camera}
    text = json.dumps(res, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="every9d", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s, checkpoint=True):
        if checkpoint:
            s.add_argument("--checkpoint", default="every9d",
                           help="every9d, every9d_imagenet3d, or the path of a .pth file")
        s.add_argument("--dinov2", default=None, help="path of dinov2_vits14_pretrain.pth (default: downloaded once)")
        s.add_argument("--device", default=None)

    s = sub.add_parser("predict", help="9D pose of one object in an RGB-D image")
    common(s)
    s.add_argument("--rgb", required=True)
    s.add_argument("--depth", required=True, help=".npy, or a 16-bit image (see --depth-scale)")
    s.add_argument("--depth-scale", type=float, default=1.0, help="multiplied onto the depth, e.g. 0.001 for mm")
    s.add_argument("--mask", required=True, help="image, object = non-zero")
    s.add_argument("--K", type=float, nargs=4, required=True, metavar=("FX", "FY", "CX", "CY"))
    s.add_argument("--camera", default="opencv", choices=("opencv", "opengl"))
    s.add_argument("--out", default=None, help="write the result as JSON")
    s.set_defaults(fn=_predict)

    s = sub.add_parser("eval", help="evaluate a checkpoint on Every9D")
    common(s)
    s.add_argument("--split", default="test")
    s.add_argument("--data-dir", default=None, help="local copy of the dataset (default: the Hugging Face Hub)")
    s.add_argument("--fraction", type=float, default=1.0, help="evaluate on this share of the split")
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=None, help="write the result as JSON")
    s.set_defaults(fn=lambda a: __import__("every9d.evaluate", fromlist=["main"]).main(a))

    s = sub.add_parser("train", help="train the baseline on Every9D")
    common(s, checkpoint=False)
    s.add_argument("--out", required=True, help="run directory; an existing last.pth is resumed")
    s.add_argument("--data-dir", default=None, help="local copy of the dataset (default: the Hugging Face Hub)")
    s.add_argument("--split", default="train")
    s.add_argument("--steps", type=int, default=100_000)
    s.add_argument("--batch-size", type=int, default=32, help="per process")
    s.add_argument("--accumulate", type=int, default=1, help="batches per optimizer step")
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--lr-min", type=float, default=1e-5)
    s.add_argument("--warmup", type=int, default=100)
    s.add_argument("--sym-loss", action="store_true",
                   help="symmetry-aware rotation loss (not used for the released checkpoints)")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--log-every", type=int, default=50)
    s.add_argument("--save-every", type=int, default=2000)
    s.set_defaults(fn=lambda a: __import__("every9d.train", fromlist=["main"]).main(a))

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
