# Every9D-22M: Large-Scale Real-World 9D Canonicalization of Everyday Objects

[Paper](https://arxiv.org/abs/2605.28270) · [Project page](https://genintel.github.io/_Every9D/) · [Dataset](https://huggingface.co/datasets/GenIntelLab/Every9D) · [Checkpoints](https://huggingface.co/GenIntelLab/Every9D-Pose)

Leonhard Sommer\*, Emil Akopyan\*, Adam Kortylewski (\* equal contribution). ICLR 2027.

Every9D gives the videos of [uCO3D](https://github.com/facebookresearch/uco3d) category-level
9D object poses: rotation, translation and 3D box size, in one canonical frame per category.
This repository holds

- the **baseline pose estimator** of the paper, with two trained checkpoints,
- a reader for the **dataset** on the Hugging Face Hub,
- the **evaluation protocol**: rotation accuracy with and without object symmetries, and 3D box IoU,
- a training script for the baseline.

Everything is plain PyTorch. No compiled extension is needed, and inference also runs on a CPU.

## Install

```bash
git clone https://github.com/GenIntel/Every9D.git
cd Every9D
pip install .              # torch, numpy, pillow, pyarrow, huggingface_hub, scipy
pip install ".[train]"     # adds torchvision, for the training augmentations
```

The image backbone is Meta's DINOv2 ViT-S/14, kept frozen. Its released weights (88 MB) are
downloaded once into torch's hub cache. Offline, download
[`dinov2_vits14_pretrain.pth`](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)
yourself and set `EVERY9D_DINOV2=/path/to/it`.

## Checkpoints

Both are on the Hub at [`GenIntelLab/Every9D-Pose`](https://huggingface.co/GenIntelLab/Every9D-Pose)
(60 MB each) and are downloaded by name.

| Name | Trained on | File |
|------|------------|------|
| `every9d` | Every9D train | `every9d_pose_every9d.pth` |
| `every9d_imagenet3d` | Every9D train + ImageNet3D train, half of every batch each | `every9d_pose_every9d_imagenet3d.pth` |

Both were trained for 100,000 steps at 128 samples per step. A checkpoint holds the 15M trained
parameters; DINOv2's 22M stay Meta's.

## Predict a pose

```python
import numpy as np
from every9d import Every9DPose, box_corners

model = Every9DPose("every9d")            # or "every9d_imagenet3d", or a path

# rgb (H, W, 3) uint8, depth (H, W) in metres with 0 where missing,
# mask (H, W) bool for the object, K (3, 3) pinhole intrinsics in pixels
out = model(rgb, depth, mask, K)

out["cam_tform_obj"]    # (4, 4) rigid transform, object -> camera (OpenCV: x right, y down, z forward)
out["size"]             # (3,) box side lengths along the object's X, Y, Z
box_corners(out["cam_tform_obj"], out["size"])     # (8, 3) box corners in the camera frame
```

- **Object frame.** X = right, Y = top, Z = back of the category's canonical orientation, with
  the origin at the centre of the box.
- **Several objects.** Pass `mask` as (N, H, W); the outputs get a leading N.
- **Depth.** Sensor, rendered or estimated depth all work, because the point cloud is normalised
  by its own median and spread before it is encoded. Translation and size come out in the depth's
  unit. Use metres or a similar unit: the normalisation is clamped, so an object should measure
  between about 0.01 and 100 units (millimetres do not work).
- **Camera.** `model(..., camera="opengl")` returns the pose in the OpenGL camera frame
  (x right, y up, z backward), which is the frame the dataset uses.
- **Randomness.** The model draws 1,024 of the masked depth points at random. The draw is seeded
  (`Every9DPose(seed=0)`), so the same input gives the same output.

From the command line:

```bash
every9d predict --rgb rgb.png --depth depth.png --depth-scale 0.001 --mask mask.png --K FX FY CX CY
```

## Dataset

The dataset is at [`GenIntelLab/Every9D`](https://huggingface.co/datasets/GenIntelLab/Every9D);
its card describes every field and how to get a pose for every frame of a uCO3D video. This
repository reads its `frames` config, RGB-D crops at 256 × 256 with their labels:

```python
from every9d.data import Every9DFrames

for sample in Every9DFrames("test"):       # shards are downloaded on first use (test: 8.5 GB)
    sample["rgb"]              # (3, 256, 256) float in [0, 1]
    sample["depth"]            # (256, 256), 0 where invalid, in the sequence's own unit
    sample["mask"]             # (256, 256) bool, the visible object
    sample["K"]                # (4, 4) intrinsics of the crop
    sample["cam_tform_obj"]    # (4, 4) rigid, box-centred object frame -> OpenGL camera
    sample["size"]             # (3,) box side lengths
    sample["syms"]             # (3,) symmetry code per object axis
    sample["box"]              # (8, 3) box corners in the camera frame
    break
```

The train split is 261 GB. Pass `data_dir=` to read a local copy instead of the Hub cache.
Depth, translation and size are in the unit of each sequence's reconstruction, not in metres.

## Evaluate

```bash
every9d eval --checkpoint every9d
every9d eval --checkpoint every9d_imagenet3d --fraction 0.1     # a tenth of the test split
```

Results of the two checkpoints on the Every9D test split (58,382 frames of 3,651 objects in 898
categories), computed with this code, as means over all frames:

| Checkpoint | 30° | 10° | 5° | 30° sym | 10° sym | 5° sym | 3D IoU |
|------------|-----|-----|----|---------|---------|--------|--------|
| `every9d` | 37.3 | 11.5 | 2.6 | 62.6 | 28.3 | 10.8 | 50.3 |
| `every9d_imagenet3d` | 34.6 | 9.8 | 2.0 | 59.4 | 24.6 | 9.4 | 49.2 |

The first three columns are the share of frames with a rotation error below the threshold. The
`sym` columns do not count a rotation that the object's symmetry leaves open, which is what the
paper reports. The numbers differ slightly from the paper's table, which was computed with the
research code and an earlier training run; see the paper for the comparison with other methods
and other test sets.

### Symmetry

Every sample carries a code per object axis: `1` no symmetry, `2` a half turn about this axis
changes nothing, `-1` any rotation about it changes nothing. The codes follow from the text
labels that define a category's axes: an axis that no label pins down is free.
`every9d.metrics.rotation_error(R_pred, R_gt, syms)` composes the relative rotation with every
discrete symmetry, removes the rotation about continuous axes, and returns the smallest angle
left.

## Train

```bash
torchrun --nproc_per_node 4 -m every9d train --out runs/every9d --batch-size 32    # the paper's setting
every9d train --out runs/every9d --batch-size 32 --accumulate 4                    # one GPU, same samples per step
```

This is the paper's recipe: 100,000 steps at 128 samples per step, AdamW with learning rate
1e-4 and weight decay 5e-4, 100 warm-up steps, the learning rate times 0.98 every 2,000 steps,
and the loss translation L1 + 0.1 × rotation angle + size L1. A run resumes from `last.pth` in
its directory.

Three things to know:

- The released checkpoints were trained with our research code, which runs LitePT on its
  compiled back-ends (spconv, flash-attention). The network here is a plain PyTorch port of it.
  With the released weights the two agree to 0.04° in rotation, but training from scratch with
  this script has only been tested for a few steps, not for a full run, and it is slower than
  the compiled version.
- Training on Every9D + ImageNet3D needs masks and depth for ImageNet3D (the paper uses SAM
  and Depth Anything V3), which this repository does not prepare. ImageNet3D samples train the
  rotation term only.
- `--sym-loss` minimises the rotation loss over the object's symmetries. The released
  checkpoints were trained without it.

## Model

DINOv2 ViT-S/14 patch features of the 256 × 256 crop are lifted through the depth map: 1,024
masked pixels become 3D points carrying their feature. The cloud is centred at its median,
scaled by the 0.9-quantile of its absolute deviations, and encoded by LitePT. The mean of
LitePT's tokens, joined with DINOv2's class token, goes through a two-layer MLP that predicts
translation, a 6D rotation and the three box side lengths; translation and size are mapped back
out of the normalised frame. 37M parameters, 15M of them trained.

## Tests

```bash
pip install ".[test]" && pytest tests      # no download needed
```

## Citation

```bibtex
@misc{sommer2026every9d,
  title         = {Every9D-22M: Large-Scale Real-World 9D Canonicalization of Everyday Objects},
  author        = {Sommer, Leonhard and Akopyan, Emil and Kortylewski, Adam},
  year          = {2026},
  eprint        = {2605.28270},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2605.28270},
}
```

Every9D annotates the videos of uCO3D (Liu et al., CVPR 2025); please cite it as well.

## License

This project is licensed under the [LICENSE](LICENSE) (CC BY 4.0). Parts of the network code derive
from other projects under the MIT and Apache 2.0 licenses; they are listed in [NOTICE.md](NOTICE.md),
with the license texts in [third_party_licenses/](third_party_licenses/). The `every9d_imagenet3d`
checkpoint is for non-commercial use (CC BY-NC 4.0), because ImageNet3D is.
