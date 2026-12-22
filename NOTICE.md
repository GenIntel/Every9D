# Third-party code

Parts of `every9d/_net/` are re-implementations or copies of code from other projects. Their
licenses apply to those parts; the texts are in [third_party_licenses/](third_party_licenses/).
Checked against the upstream repositories on 2026-12-21.

| Files | From | License | What was done |
|-------|------|---------|---------------|
| `_net/dinov2.py` | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | Apache 2.0 (code and model weights) | ViT-S/14 rewritten so that Meta's released weights load unchanged. The weights are downloaded from Meta, not redistributed here. |
| `_net/litept.py`, `_net/rope.py`, `_net/sparse.py` | [prs-eth/LitePT](https://github.com/prs-eth/LitePT), which builds on [Pointcept](https://github.com/Pointcept/Pointcept) | MIT (both) | The LitePT encoder rewritten in plain PyTorch. spconv's submanifold convolution, torch_scatter's reductions, flash-attention and the PointROPE CUDA kernel are replaced by PyTorch code with the same arithmetic; none of their code is included. |
| `_net/serialization/hilbert.py` | LitePT / Pointcept, modified there from [PrincetonLIPS/numpy-hilbert-curve](https://github.com/PrincetonLIPS/numpy-hilbert-curve) | MIT (all three) | Copied. A table-driven `encode` was added, which returns the same codes as the original (`encode_bitwise`). |
| `_net/serialization/z_order.py` | LitePT / Pointcept, from [octree-nn/ocnn-pytorch](https://github.com/octree-nn/ocnn-pytorch) | MIT (all three) | Copied. |

# Data and weights

| What | License |
|------|---------|
| [uCO3D](https://github.com/facebookresearch/uco3d), whose videos Every9D annotates | CC BY 4.0 |
| The [Every9D dataset](https://huggingface.co/datasets/GenIntelLab/Every9D) | CC BY 4.0 |
| DINOv2 ViT-S/14 weights (downloaded from Meta at first use) | Apache 2.0 |
| [ImageNet3D](https://huggingface.co/datasets/ccvl/ImageNet3D), used to train the `every9d_imagenet3d` checkpoint | CC BY-NC 4.0, on ImageNet images |

The `every9d_imagenet3d` checkpoint was trained on non-commercial data and is released for
non-commercial use (CC BY-NC 4.0); the `every9d` checkpoint is CC BY 4.0.

The project page in `docs/` ships a subset of the Inter typeface (The Inter Project Authors, SIL Open Font
License 1.1; see `docs/assets/fonts/LICENSE.txt`).
