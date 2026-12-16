"""Signed triple-product chirality: parity, invariance, masking, grads."""

from __future__ import annotations

import torch

from foldit.flow import (
    apply_rotation, build_multicopy_batch, chirality_loss,
    random_proper_rotation, training_step,
)
from foldit.model import MiniSimpleFoldDiT, stride_chirality

from conftest import esm_dim_for, make_cfg, make_protein


def _batch(L=40, B=3, seed=0):
    coords, masks = [], []
    for b in range(B):
        c, m = make_protein(L, seed=seed + b)
        coords.append(torch.tensor(c))
        masks.append(torch.tensor(m))
    return torch.stack(coords), torch.stack(masks)


def test_chirality_antisymmetric_and_bounded():
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    c_pos, mask = stride_chirality(x, valid, seg, 1)
    c_neg, mask_neg = stride_chirality(-x, valid, seg, 1)
    assert torch.allclose(c_pos, -c_neg, atol=1e-6)
    assert torch.equal(mask, mask_neg)
    assert c_pos.abs().max() <= 1.0 + 1e-5
    assert c_pos.abs().mean() > 0.1


def test_chirality_proper_rotation_invariance():
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    c, _ = stride_chirality(x, valid, seg, 1)
    R = random_proper_rotation(x.shape[0], x.device)
    c_rot, _ = stride_chirality(apply_rotation(x, R), valid, seg, 1)
    assert torch.allclose(c, c_rot, atol=1e-5)


def test_chirality_loss_zero_on_identity_positive_on_mirror():
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    assert float(chirality_loss(x, x, valid, seg).max()) < 1e-10
    assert float(chirality_loss(-x, x, valid, seg).min()) > 0.1


def test_chirality_gap_tuples_masked():
    B, L = 1, 40
    coords, mask = make_protein(L, seed=3, gap=20)
    x, valid = torch.tensor(coords)[None], torch.tensor(mask)[None]
    seg = torch.zeros(B, L, dtype=torch.long)
    seg[0, 21:] = 1
    _, m = stride_chirality(x, valid, seg, 1)
    assert m[0, 18] == 0 and m[0, 19] == 0 and m[0, 20] == 0
    assert m[0, 0] == 1 and m[0, 25] == 1
    loss = chirality_loss(-x, x, valid, seg)
    manual = []
    for k in (1, 2, 4):
        c_pred, m_k = stride_chirality(-x, valid, seg, k)
        c_true, _ = stride_chirality(x, valid, seg, k)
        manual.append((((c_pred - c_true) ** 2) * m_k).sum() / m_k.sum())
    assert torch.allclose(loss, torch.stack(manual).mean()[None], atol=1e-6)


def test_chirality_loss_finite_grads():
    torch.manual_seed(0)
    x, valid = _batch()
    seg = torch.zeros_like(x[:, :, 0]).long()
    x_pred = (x + 0.1 * torch.randn_like(x)).requires_grad_(True)
    chirality_loss(x_pred, x, valid, seg).mean().backward()
    assert x_pred.grad is not None
    assert torch.isfinite(x_pred.grad).all()


def test_training_step_includes_chiral_loss():
    cfg = make_cfg(use_pair_bias=True, lambda_chiral=2.0)
    model = MiniSimpleFoldDiT(cfg)
    B, L = 2, 24
    coords = torch.rand(B, L, 3) * 10
    valid = torch.ones(B, L)
    esm = torch.randn(B, L, esm_dim_for(cfg))
    seg = torch.zeros(B, L, dtype=torch.long)
    mc = build_multicopy_batch(model, coords, valid, esm, cfg)
    out = training_step(model, mc, coords, seg, cfg)
    assert "loss_chiral" in out and torch.isfinite(out["loss_chiral"]).all()
    cfg0 = make_cfg(use_pair_bias=True, lambda_chiral=0.0)
    mc0 = build_multicopy_batch(model, coords, valid, esm, cfg0)
    assert "loss_chiral" not in training_step(model, mc0, coords, seg, cfg0)
