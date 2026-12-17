"""Architecture toggles and NaN safety."""

from __future__ import annotations

import torch

from foldit.flow import build_multicopy_batch, training_step
from foldit.model import DiTBlock, MiniSimpleFoldDiT, QKNorm, SeqEncoderBlock

from conftest import esm_dim_for, make_cfg


def test_no_nan_and_gradient_cascade(mixed_batch):
    cfg = make_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = mixed_batch
    B, L = batch["coords"].shape[:2]
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16).to(device)
    coords = batch["coords"].to(device)
    valid = batch["mask_1d"].to(device)
    for step in range(4):
        mc = build_multicopy_batch(model, coords, valid, esm, cfg)
        out = training_step(model, mc, cfg)
        assert torch.isfinite(out["loss"]).all()
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        for name, p in model.named_parameters():
            assert p.grad is None or torch.isfinite(p.grad).all(), name
        opt.step()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_padded_rows_exactly_zero(mixed_batch):
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    B, L = mixed_batch["coords"].shape[:2]
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    tokens = model.encode_sequence(esm, mixed_batch["mask_1d"])
    out = model(tokens, torch.randn(B, L, 3), torch.rand(B) * 0.9 + 0.05,
                mixed_batch["mask_1d"])
    pad = mixed_batch["mask_1d"] <= 0
    assert (out["velocity"][pad] == 0).all()
    assert (out["latents"][pad] == 0).all()


def test_always_encoder_decoder_with_qk_norm():
    cfg = make_cfg()
    model = MiniSimpleFoldDiT(cfg)
    assert len(model.enc_blocks) == cfg.model.n_enc_layers
    assert len(model.blocks) == cfg.model.n_dec_layers
    assert all(isinstance(b, SeqEncoderBlock) for b in model.enc_blocks)
    assert all(isinstance(b, DiTBlock) for b in model.blocks)
    blocks = list(model.enc_blocks) + list(model.blocks)
    assert all(isinstance(b.qk_norm, QKNorm) for b in blocks)
    assert model.in_proj.in_features == 2 * cfg.model.d_model
