"""Reads the ``frames`` config of the Every9D dataset on the Hugging Face Hub
(https://huggingface.co/datasets/GenIntelLab/Every9D): ready-made 256 x 256 RGB-D crops
with their 9D pose labels, stored as parquet shards.

The shards are read with pyarrow, one row group at a time, so nothing but the columns in
``FIELDS`` is decoded. Shards are fetched from the Hub on first use and kept in its cache;
the test split is 8.5 GB, the train split 261 GB.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

HF_DATASET = "GenIntelLab/Every9D"
TENSOR_FIELDS = ("rgb", "depth", "depth_mask", "fo_mask", "cam_intr4x4", "cam_tform4x4_obj",
                 "cam_tform4x4_obj_ncds", "obj_size3d", "obj_syms", "cam_bbox3d")
TEXT_FIELDS = ("frame_id", "object_id", "category")
FIELDS = TENSOR_FIELDS + TEXT_FIELDS


def decode(t: dict) -> np.ndarray:
    """One stored tensor -> numpy array (see the dataset card)."""
    import pyarrow as pa
    raw = t["data"]
    if t["z"] == "zstd":
        raw = pa.Codec("zstd").decompress(raw, decompressed_size=t["nbytes"], asbytes=True)
    if t["pack"] == "bits":
        n = int(np.prod(t["shape"]))
        return np.unpackbits(np.frombuffer(raw, np.uint8), count=n).astype(bool).reshape(t["shape"])
    if t["q"]:
        a = np.frombuffer(raw, np.uint8 if t["q"] == "u8" else np.uint16).astype(np.float32)
        return (a / np.float32(t["scale"])).reshape(t["shape"])
    return np.frombuffer(raw, np.dtype(t["dtype"])).reshape(t["shape"])


def decode_row(row: dict) -> dict:
    """One parquet row -> the sample the model and the metrics read.

    rgb (3, 256, 256) float in [0, 1]; depth (256, 256) in the sequence's own unit, 0
    where invalid; mask (256, 256) bool, the visible object; K (4, 4) the crop's
    intrinsics; cam_tform_obj (4, 4), rigid, from the object's box-centred canonical
    frame to the OpenGL camera; size (3,) the box side lengths; syms (3,) the symmetry
    code per object axis (1 none, 2 half turn, -1 continuous); box (8, 3) the box
    corners in the camera frame.
    """
    t = {k: torch.from_numpy(decode(row[k]).copy()) for k in TENSOR_FIELDS if row.get(k) is not None}
    ncds = t["cam_tform4x4_obj_ncds"].float()          # normalised object -> camera: rotation x scale
    rigid = ncds.clone()
    rigid[:3, :3] = ncds[:3, :3] / ncds[:3, :3].norm(dim=0, keepdim=True).clamp(min=1e-8)
    return dict(
        rgb=t["rgb"].float(),
        depth=t["depth"].float() * t["depth_mask"].float(),
        mask=t["fo_mask"].bool(),
        K=t["cam_intr4x4"].float(),
        cam_tform_obj=rigid,
        size=t["obj_size3d"].float(),
        syms=t["obj_syms"].long(),
        box=t["cam_bbox3d"].float(),
        frame_id=row["frame_id"], object_id=row["object_id"], category=row["category"],
    )


def list_shards(split: str, data_dir: str | Path | None = None) -> list[str]:
    """The split's parquet shards: paths below ``data_dir`` (a local copy of the dataset
    repository, or of its ``frames`` folder), or file names in the Hub repository."""
    if data_dir is not None:
        root = Path(data_dir)
        root = root / "frames" if (root / "frames").is_dir() else root
        files = sorted(str(p) for p in root.glob(f"{split}-*.parquet"))
    else:
        from huggingface_hub import list_repo_files
        files = sorted(f for f in list_repo_files(HF_DATASET, repo_type="dataset")
                       if f.startswith(f"frames/{split}-") and f.endswith(".parquet"))
    if not files:
        raise FileNotFoundError(f"no {split} shards in {data_dir or HF_DATASET}")
    return files


def _local(shard: str) -> str:
    if Path(shard).is_file():
        return shard
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_DATASET, shard, repo_type="dataset")


class Every9DFrames(IterableDataset):
    """Samples of one split, as ``decode_row`` returns them.

    Args:
        split: "train" or "test".
        data_dir: a local copy of the dataset; None reads from the Hub (cached).
        shuffle: shuffle the shards, the row groups within a shard and the rows within a
            row group, anew on every pass.
        repeat: start over when the split is exhausted, forever (for training).
        seed: seeds that shuffling (together with the worker id and the pass).
        fraction: keep every k-th row group only, k = round(1 / fraction); for quick runs.
        shard_index, shard_count: keep the shards ``shard_index::shard_count``, for
            several processes (one per GPU) that share one split.

    With DataLoader workers each worker reads its own share of the shards.
    """

    def __init__(self, split: str = "test", data_dir: str | Path | None = None, shuffle: bool = False,
                 repeat: bool = False, seed: int = 0, fraction: float = 1.0, shard_index: int = 0, shard_count: int = 1):
        super().__init__()
        self.shards = list_shards(split, data_dir)[shard_index::shard_count]
        self.shuffle, self.repeat, self.seed = shuffle, repeat, seed
        self.every = max(1, round(1.0 / fraction))

    def __iter__(self):
        info = get_worker_info()
        wid, n = (info.id, info.num_workers) if info is not None else (0, 1)
        epoch = 0
        while True:
            yield from self._one_pass(wid, n, epoch)
            epoch += 1
            if not self.repeat:
                return

    def _one_pass(self, wid, n, epoch):
        import pyarrow.parquet as pq
        rng = random.Random(f"{self.seed}-{wid}-{epoch}")
        shards = list(self.shards)
        if self.shuffle:
            random.Random(f"{self.seed}-{epoch}").shuffle(shards)           # same order in every worker
        g = 0
        for shard in shards[wid::n]:
            f = pq.ParquetFile(_local(shard))
            groups = list(range(f.metadata.num_row_groups))
            if self.shuffle:
                rng.shuffle(groups)
            for gi in groups:
                g += 1
                if (g - 1) % self.every:
                    continue
                rows = f.read_row_group(gi, columns=list(FIELDS)).to_pylist()
                if self.shuffle:
                    rng.shuffle(rows)
                for row in rows:
                    yield decode_row(row)


def collate(samples: list[dict]) -> dict:
    out = {}
    for k in samples[0]:
        v = [s[k] for s in samples]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else v
    return out
