"""Tests for the SimpleFold2 upgrades (time weighting, enc-dec, Muon)."""

from __future__ import annotations

import pytest
import torch

from foldit.flow import (build_multicopy_batch, kabsch_align_proper,
                         training_step, velocity_mse_loss)
from foldit.model import MiniSimpleFoldDiT, SeqEncoderBlock
from foldit.train import (
    MuonAdamW, _CombinedScheduler, build_lr_scheduler, build_optimizer,
)

from conftest import esm_dim_for, make_batch, make_cfg


def _encdec_cfg(dropout: float = 0.0):
    cfg = make_cfg()
    cfg.model.dropout = dropout
    return cfg


# 1. Velocity-MSE time weighting -------------------------------------------
def test_velocity_time_weight_changes_velocity_loss():
    batch = make_batch([16, 24], pad_multiple=16)
    B, L = batch["coords"].shape[:2]
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                               esm, cfg)
    with torch.no_grad():
        out = training_step(model, mc, cfg)
        v_pred = model(mc["esm_tokens"], mc["x_t"], mc["t"],
                       mc["valid"])["velocity"].float()
        t = mc["t"]
        x1_hat = mc["x_t"] + (1.0 - t[:, None, None]) * v_pred
        v_target = kabsch_align_proper(
            mc["x1"], x1_hat.detach(), mc["valid"]) - mc["eps"].float()
        l_unweighted = velocity_mse_loss(v_pred, v_target, mc["valid"])
        l_weighted = l_unweighted * (t ** 2 + (1.0 - t) ** 2)
    assert torch.allclose(out["loss_vel"], l_weighted.mean(), atol=1e-5)
    assert float((l_weighted - l_unweighted).abs().max()) > 0.0


# 2. Encoder-decoder split + MC-dropout readiness --------------------------
def test_encoder_decoder_encode_sequence_and_forward():
    cfg = _encdec_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    B, L = 2, 16
    valid = torch.ones(B, L)
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    enc = model.encode_sequence(esm, valid)
    assert enc.shape == (B, L, cfg.model.d_model)
    assert isinstance(model.enc_blocks[0], SeqEncoderBlock)
    assert len(model.enc_blocks) == cfg.model.n_enc_layers
    assert len(model.blocks) == cfg.model.n_dec_layers
    x_t = torch.randn(B, L, 3)
    t = torch.rand(B)
    out = model(enc, x_t, t, valid)
    assert out["velocity"].shape == (B, L, 3)
    assert torch.isfinite(out["velocity"]).all()
    # Padding is still exactly zero.
    valid[0, 8:] = 0.0
    enc = model.encode_sequence(esm, valid)
    out = model(enc, x_t, t, valid)
    assert (out["velocity"][0, 8:] == 0).all()


def test_encoder_dropout_active_in_train_mode_and_off_in_eval():
    cfg = _encdec_cfg(dropout=0.5)
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg)
    B, L = 2, 24
    valid = torch.ones(B, L)
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    model.train()
    a = model.encode_sequence(esm, valid)
    b = model.encode_sequence(esm, valid)
    assert not torch.allclose(a, b)
    model.eval()
    c = model.encode_sequence(esm, valid)
    d = model.encode_sequence(esm, valid)
    assert torch.allclose(c, d)


def test_encdec_multicopy_batch_and_training_step():
    cfg = _encdec_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).train()
    batch = make_batch([16, 24], pad_multiple=16)
    B, L = batch["coords"].shape[:2]
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"], esm,
                               cfg)
    assert mc["esm_tokens"].shape == (
        B * cfg.training.num_copies, L, cfg.model.d_model)
    out = training_step(model, mc, cfg)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert any(p.grad is not None for p in model.parameters())


# 3. Muon + AdamW hybrid optimizer -----------------------------------------
def test_muon_param_split_lr_and_step():
    cfg = make_cfg()
    cfg.training.muon_lr = 4e-4
    cfg.training.adamw_lr = 2e-4
    cfg.training.weight_decay = 0.05
    model = MiniSimpleFoldDiT(cfg)
    opt = build_optimizer(model, cfg)
    assert isinstance(opt, MuonAdamW)
    assert len(opt.muon.param_groups) == 1
    assert len(opt.adamw.param_groups) == 2
    assert opt.muon.param_groups[0]["lr"] == pytest.approx(4e-4)
    assert all(g["lr"] == pytest.approx(2e-4)
               for g in opt.adamw.param_groups)
    assert opt.adamw.param_groups[1]["weight_decay"] == 0.0

    muon_ids = {id(p) for p in opt.muon.param_groups[0]["params"]}
    assert muon_ids
    for p in opt.muon.param_groups[0]["params"]:
        assert p.ndim == 2
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        in_block = (name.startswith("blocks.")
                    or name.startswith("enc_blocks."))
        if in_block and p.ndim == 2:
            assert id(p) in muon_ids, name
        else:
            assert id(p) not in muon_ids, name
    # Excluded input projections and heads stay in AdamW.
    for excluded in ("esm_proj", "coord_enc", "time_embed", "ada_out",
                     "vel_head"):
        for name, p in model.named_parameters():
            if excluded in name and p.ndim == 2:
                assert id(p) not in muon_ids, name

    loss = sum((p ** 2).sum() for p in model.parameters() if p.requires_grad)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())

    sched = build_lr_scheduler(opt, cfg)
    assert isinstance(sched, _CombinedScheduler)
    sched.step()
    sd = sched.state_dict()
    sched.load_state_dict(sd)
    # Optimizer state round-trip.
    state = opt.state_dict()
    opt.load_state_dict(state)
    with pytest.raises(ValueError):
        opt.load_state_dict({"not": "a muon checkpoint"})


def test_muon_with_encoder_decoder():
    cfg = _encdec_cfg()
    model = MiniSimpleFoldDiT(cfg)
    opt = build_optimizer(model, cfg)
    muon_ids = {id(p) for p in opt.muon.param_groups[0]["params"]}
    for name, p in model.named_parameters():
        if not p.requires_grad or p.ndim != 2:
            continue
        if name.startswith("enc_blocks.") or name.startswith("blocks."):
            assert id(p) in muon_ids, name
        else:
            assert id(p) not in muon_ids, name
