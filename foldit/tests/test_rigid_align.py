"""Proper-rotation rigid alignment properties."""

from __future__ import annotations

import torch

from foldit.config import Config
from foldit.flow import (
    build_multicopy_batch, kabsch_align_proper, kabsch_proper_rotation,
    random_proper_rotation, training_step, velocity_mse_loss, zero_com,
)
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for


def _cloud(B, L, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return zero_com(torch.randn(B, L, 3, generator=g).to(device),
                    torch.ones(B, L, device=device))


def _rmsd(a, b):
    return float((a - b).pow(2).sum(-1).mean().sqrt())


def test_kabsch_recovers_exact_proper_rotation():
    x = _cloud(4, 64, seed=1)
    R = random_proper_rotation(4, x.device)
    x_rot = torch.einsum("bij,blj->bli", R, x)
    aligned = kabsch_align_proper(x, x_rot)
    assert _rmsd(aligned, x_rot) < 1e-4
    assert torch.allclose(torch.linalg.det(kabsch_proper_rotation(x, aligned)),
                          torch.ones(4), atol=1e-5)


def test_rigid_align_zero_fm_loss_for_rotated_prediction():
    B, L = 3, 48
    valid = torch.ones(B, L)
    x1 = _cloud(B, L, seed=2)
    eps = zero_com(torch.randn(B, L, 3), valid)
    x1_rot = torch.einsum("bij,blj->bli", random_proper_rotation(B, x1.device), x1)
    x1_aligned = kabsch_align_proper(x1, x1_rot.detach(), valid)
    assert velocity_mse_loss((x1_rot - eps).float(),
                             x1_aligned - eps, valid).max() < 1e-6
    assert velocity_mse_loss((x1_rot - eps).float(),
                             x1 - eps, valid).min() > 1e-2


def test_kabsch_refuses_reflection():
    x = _cloud(4, 64, seed=3)
    mirror = -x
    R = kabsch_proper_rotation(x, mirror)
    assert torch.allclose(torch.linalg.det(R), torch.ones(4), atol=1e-5)
    aligned = kabsch_align_proper(x, mirror)
    assert _rmsd(aligned, mirror) > 0.5 * _rmsd(x, mirror)
    eps = zero_com(torch.randn_like(x), torch.ones_like(x[:, :, 0]))
    assert velocity_mse_loss((mirror - eps).float(),
                             kabsch_align_proper(x, mirror) - eps,
                             torch.ones(x.shape[:2])).min() > 1e-2


def test_kabsch_no_grad_and_padding_invariance():
    x = _cloud(2, 32, seed=4).requires_grad_(True)
    aligned = kabsch_align_proper(x, _cloud(2, 32, seed=5))
    assert aligned.requires_grad is False
    B, L, P = 3, 40, 24
    x, dst = _cloud(B, L, seed=6), _cloud(B, L, seed=7)
    valid = torch.ones(B, L)
    ref = kabsch_align_proper(x, dst, valid)
    x_pad = torch.cat([x, torch.zeros(B, P, 3)], dim=1)
    dst_pad = torch.cat([dst, torch.randn(B, P, 3)], dim=1)
    valid_pad = torch.cat([valid, torch.zeros(B, P)], dim=1)
    out = kabsch_align_proper(x_pad, dst_pad, valid_pad)
    assert torch.allclose(out[:, :L], ref, atol=1e-5)
    assert out[:, L:].abs().max() == 0.0


def test_kabsch_arbitrary_atom_layout():
    B, L = 2, 30
    ca = _cloud(B, L, seed=8)
    offsets = torch.randn(5, 3).cumsum(0) * 0.1
    atoms = (ca[:, :, None, :] + offsets[None, None]).reshape(B, 5 * L, 3)
    R = random_proper_rotation(B, atoms.device)
    atoms_rot = torch.einsum("bij,bnj->bni", R, atoms)
    aligned = kabsch_align_proper(atoms, atoms_rot)
    target = zero_com(atoms_rot, torch.ones_like(atoms[:, :, 0]))
    assert _rmsd(aligned, target) < 1e-4


def test_training_step_rigid_align_finite_grads():
    torch.manual_seed(0)
    cfg = Config()
    cfg.flow.use_rigid_align = True
    cfg.flow.lambda_chiral = 0.5
    cfg.model.use_pair_bias = False
    cfg.model.use_chiral_1d = False
    cfg.model.d_model = 64
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.training.num_copies = 2
    model = MiniSimpleFoldDiT(cfg)
    B_p, L = 2, 40
    coords = _cloud(B_p, L, seed=9) * 10.0
    valid = torch.ones(B_p, L)
    esm = torch.randn(B_p, L, esm_dim_for(cfg))
    mc = build_multicopy_batch(model, coords, valid, esm, cfg)
    seg = torch.zeros(B_p, L, dtype=torch.long)
    out = training_step(model, mc, coords, seg, cfg)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["loss_vel"])
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
