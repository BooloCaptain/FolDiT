"""Architecture toggles and NaN safety."""

from __future__ import annotations

import pytest
import torch

from foldit.flow import build_multicopy_batch, training_step
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for, make_cfg


@pytest.mark.parametrize("pair_bias", [False, True])
def test_no_nan_and_gradient_cascade(pair_bias, mixed_batch):
    cfg = make_cfg(use_pair_bias=pair_bias)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = mixed_batch
    B, L = batch["coords"].shape[:2]
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16).to(device)
    coords = batch["coords"].to(device)
    valid = batch["mask_1d"].to(device)
    seg = batch["segment_ids"].to(device)
    for step in range(4):
        mc = build_multicopy_batch(model, coords, valid, esm, cfg)
        out = training_step(model, mc, coords, seg, cfg)
        assert torch.isfinite(out["loss"]).all()
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        for name, p in model.named_parameters():
            assert p.grad is None or torch.isfinite(p.grad).all(), name
        opt.step()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("pair_bias", [False, True])
def test_padded_rows_exactly_zero(pair_bias, mixed_batch):
    cfg = make_cfg(use_pair_bias=pair_bias)
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    B, L = mixed_batch["coords"].shape[:2]
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    tokens = model.project_esm(esm)
    out = model(tokens, torch.randn(B, L, 3), torch.rand(B) * 0.9 + 0.05,
                mixed_batch["mask_1d"])
    pad = mixed_batch["mask_1d"] <= 0
    assert (out["velocity"][pad] == 0).all()
    assert (out["latents"][pad] == 0).all()


def test_pair_bias_param_delta():
    m_off = MiniSimpleFoldDiT(make_cfg(use_pair_bias=False))
    m_on = MiniSimpleFoldDiT(make_cfg(use_pair_bias=True))
    n_off = sum(p.numel() for p in m_off.parameters())
    n_on = sum(p.numel() for p in m_on.parameters())
    assert n_on - n_off == sum(p.numel() for p in m_on.pair_bias.parameters())
