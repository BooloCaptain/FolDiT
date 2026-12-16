"""Multi-copy SO(3) batching invariants."""

from __future__ import annotations

import torch

from foldit.flow import build_multicopy_batch
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for, make_batch, make_cfg


def _run(cfg):
    torch.manual_seed(0)
    B_p, L = 3, 32
    batch = make_batch([L] * B_p, pad_multiple=16)
    model = MiniSimpleFoldDiT(cfg).eval()
    esm = torch.randn(B_p, L, esm_dim_for(cfg)).to(torch.bfloat16)
    mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"], esm,
                               cfg, generator=torch.Generator())
    return mc, B_p, L


def test_expansion_shapes():
    cfg = make_cfg()
    mc, B_p, L = _run(cfg)
    B_c = cfg.training.num_copies
    assert mc["x_t"].shape == (B_p * B_c, L, 3)
    assert mc["v_target"].shape == (B_p * B_c, L, 3)
    assert mc["t"].shape == (B_p * B_c,)
    assert mc["esm_tokens"].shape == (B_p * B_c, L, cfg.model.d_model)


def test_copies_share_esm_bitwise():
    cfg = make_cfg()
    mc, B_p, _ = _run(cfg)
    B_c = cfg.training.num_copies
    for p in range(B_p):
        block = mc["esm_tokens"][p * B_c: (p + 1) * B_c]
        assert torch.equal(block, block[0].expand_as(block))


def test_rotations_preserve_radius_of_gyration():
    cfg = make_cfg()
    torch.manual_seed(1)
    B_p, L, B_c = 2, 16, 8
    cfg.training.num_copies = B_c
    coords = torch.randn(B_p, L, 3)
    coords = coords - coords.mean(dim=1, keepdim=True)
    model = MiniSimpleFoldDiT(cfg).eval()
    esm = torch.randn(B_p, L, esm_dim_for(cfg)).to(torch.bfloat16)
    mc = build_multicopy_batch(model, coords, torch.ones(B_p, L), esm, cfg,
                               generator=torch.Generator())
    x1 = mc["x1"]
    for p in range(B_p):
        rg = x1[p * B_c: (p + 1) * B_c].pow(2).sum(-1).mean(-1)
        assert torch.allclose(rg, rg[0].expand_as(rg), atol=1e-4)


def test_noise_independent_and_zero_com():
    cfg = make_cfg()
    mc, _, _ = _run(cfg)
    eps, valid = mc["eps"], mc["valid"]
    com = (eps * valid[..., None]).sum(1) / valid.sum(1)[:, None]
    assert com.abs().max() < 1e-5
    flats = [tuple(e.flatten().tolist()) for e in eps]
    assert len(set(flats)) == len(flats)


def test_timesteps_and_interpolant():
    cfg = make_cfg()
    mc, _, _ = _run(cfg)
    t = mc["t"]
    assert (t >= cfg.flow.t_eps).all() and (t <= 1 - cfg.flow.t_eps).all()
    tt = t[:, None, None]
    assert torch.allclose(mc["x_t"], tt * mc["x1"] + (1 - tt) * mc["eps"],
                          atol=1e-5)
    assert torch.allclose(mc["v_target"], mc["x1"] - mc["eps"], atol=1e-5)
