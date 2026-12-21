"""Runs without any download: the network with random weights, the metrics, the losses."""
import math

import torch

from every9d._net.serialization import hilbert
from every9d.metrics import box_corners, box_iou, pose_metrics, rotation_error, so3_log, symmetry_group
from every9d.model import Every9DPoseNet, rot6d_to_matrix
from every9d.train import pose_loss


def _rot(axis, deg):
    v = torch.zeros(3)
    v[axis] = math.radians(deg)
    K = torch.tensor([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return torch.linalg.matrix_exp(K)


def _batch(B=2):
    g = torch.Generator().manual_seed(0)
    K = torch.eye(4).repeat(B, 1, 1)
    K[:, 0, 0] = K[:, 1, 1] = 300.0
    K[:, 0, 2] = K[:, 1, 2] = 128.0
    mask = torch.zeros(B, 1, 256, 256)
    mask[:, :, 64:192, 64:192] = 1
    return torch.rand(B, 3, 256, 256, generator=g), 1.0 + 0.2 * torch.rand(B, 1, 256, 256, generator=g), mask, K


def test_forward_shapes_and_rigid_pose():
    net = Every9DPoseNet().eval()
    with torch.no_grad():
        out = net(*_batch(), generator=torch.Generator().manual_seed(0))
    T = out["cam_tform_obj"]
    assert T.shape == (2, 4, 4) and out["size"].shape == (2, 3)
    assert torch.allclose(T[:, :3, :3] @ T[:, :3, :3].transpose(1, 2), torch.eye(3).expand(2, 3, 3), atol=1e-4)
    assert torch.allclose(torch.linalg.det(T[:, :3, :3]), torch.ones(2), atol=1e-4)
    assert (out["size"] > 0).all()


def test_depth_unit_does_not_change_the_rotation():
    net = Every9DPoseNet().eval()
    rgb, depth, mask, K = _batch()
    with torch.no_grad():
        a = net(rgb, depth, mask, K, generator=torch.Generator().manual_seed(0))
        b = net(rgb, depth * 10, mask, K, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(a["cam_tform_obj"][:, :3, :3], b["cam_tform_obj"][:, :3, :3], atol=1e-3)
    assert torch.allclose(a["size"] * 10, b["size"], rtol=1e-2)


def test_training_step_has_gradients_only_outside_dinov2():
    net = Every9DPoseNet().train()
    rgb, depth, mask, K = _batch()
    out = net(rgb, depth, mask, K)
    batch = dict(cam_tform_obj=torch.eye(4).repeat(2, 1, 1), size=torch.ones(2, 3), syms=torch.tensor([[1, 1, 1], [1, -1, 1]]))
    for sym in (False, True):
        loss, _ = pose_loss(out, batch, sym_loss=sym)
        assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in net.dino.parameters())
    grads = [p.grad for n, p in net.named_parameters() if not n.startswith("dino.")]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert not any(k.startswith("dino.") for k in net.trainable_state_dict())


def test_rotation_error_and_symmetries():
    I = torch.eye(3)[None]
    for deg in (0.0, 1.0, 37.0, 179.0, 180.0):
        err = torch.rad2deg(rotation_error(_rot(1, deg)[None], I))
        assert abs(err.item() - deg) < 1e-2, (deg, err)
    half_y = _rot(1, 180)[None]
    assert rotation_error(half_y, I, torch.tensor([[1, 2, 1]])).item() < 1e-3      # half turn about Y is free
    assert rotation_error(half_y, I, torch.tensor([[1, 1, 1]])).item() > 3.1
    any_y = _rot(1, 73)[None]
    assert rotation_error(any_y, I, torch.tensor([[1, -1, 1]])).item() < 1e-3      # any turn about Y is free
    tilt = (_rot(0, 20) @ _rot(1, 73))[None]
    assert abs(math.degrees(rotation_error(tilt, I, torch.tensor([[1, -1, 1]])).item()) - 20) < 1.5
    assert symmetry_group((2, 2, 1)).shape[0] == 4 and symmetry_group((1, -1, 1)).shape[0] == 1


def test_so3_log_gradient_is_finite_at_identity():
    R = torch.eye(3)[None].clone().requires_grad_(True)
    so3_log(R).sum().backward()
    assert torch.isfinite(R.grad).all()


def test_rot6d_is_a_rotation():
    R = rot6d_to_matrix(torch.randn(8, 6))
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3).expand(8, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(8), atol=1e-5)


def test_box_iou():
    T = torch.eye(4)[None]
    size = torch.tensor([[1.0, 2.0, 3.0]])
    a = box_corners(T, size)
    assert abs(box_iou(a, a).item() - 1) < 1e-5
    shifted = T.clone()
    shifted[0, 0, 3] = 0.5
    assert abs(box_iou(a, box_corners(shifted, size)).item() - 1 / 3) < 1e-4
    m = pose_metrics(T, size, T, size, torch.tensor([[1, 1, 1]]))
    assert m["rot_acc_5deg_sym"].item() == 1 and abs(m["iou3d"].item() - 1) < 1e-5


def test_hilbert_table_matches_bitwise():
    g = torch.randint(0, 2 ** 10, (4096, 3))
    assert torch.equal(hilbert.encode(g, num_dims=3, num_bits=10), hilbert.encode_bitwise(g, num_dims=3, num_bits=10))
