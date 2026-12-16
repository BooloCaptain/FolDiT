"""Schedule, EMA, resume, and deterministic-sampling invariants."""

from __future__ import annotations

import torch

from foldit.flow import build_multicopy_batch, sample, training_step
from foldit.model import MiniSimpleFoldDiT
from foldit.train import (
    EMA, build_lr_scheduler, load_resume_checkpoint, lr_multiplier_at,
    save_resume_checkpoint,
)

from conftest import esm_dim_for, make_batch, make_cfg


def test_lr_schedule_warmup_and_cosine():
    assert abs(lr_multiplier_at(0, 100, 1000, 0.05) - 0.01) < 1e-9
    assert abs(lr_multiplier_at(49, 100, 1000, 0.05) - 0.5) < 1e-9
    assert abs(lr_multiplier_at(99, 100, 1000, 0.05) - 1.0) < 1e-9
    assert abs(lr_multiplier_at(100, 100, 1000, 0.05) - 1.0) < 1e-9
    assert abs(lr_multiplier_at(550, 100, 1000, 0.05)
               - (0.05 + 0.95 * 0.5)) < 1e-9
    assert lr_multiplier_at(5000, 100, 1000, 0.05) == 0.05
    assert lr_multiplier_at(700, 100, 1000, 1.0) == 1.0


def test_ema_karras_warmup():
    model = torch.nn.Linear(4, 4)
    ema = EMA(model, decay=0.999)
    with torch.no_grad():
        model.weight += 1.0
    ema.update(model, step=0)
    moved = (ema.shadow["weight"]
             - (model.weight.detach() - 1.0)).abs().max()
    assert 0.85 < float(moved) < 0.95
    ema.update(model, step=100000)
    before = ema.shadow["weight"].clone()
    with torch.no_grad():
        model.weight += 1.0
    ema.update(model, step=100001)
    delta = (ema.shadow["weight"] - before).abs().max()
    assert 0.0005 < float(delta) < 0.0015


def test_full_resume_roundtrip(tmp_path):
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = build_lr_scheduler(opt, cfg)
    ema = EMA(model, decay=0.99)
    batch = make_batch([16, 24], pad_multiple=16)
    B, L = batch["coords"].shape[:2]
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    for _ in range(2):
        mc = build_multicopy_batch(model, batch["coords"], batch["mask_1d"],
                                   esm, cfg)
        out = training_step(model, mc, batch["coords"], batch["segment_ids"],
                            cfg)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        sched.step()
        ema.update(model, step=2)
    path = tmp_path / "last.pt"
    save_resume_checkpoint(path, model, ema, opt, sched, 2, 1234, 0.5)

    model2 = MiniSimpleFoldDiT(cfg)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    sched2 = build_lr_scheduler(opt2, cfg)
    ema2 = EMA(model2, decay=0.99)
    state = load_resume_checkpoint(path, model2, ema2, opt2, sched2)
    assert state["step"] == 2 and state["tokens_seen"] == 1234
    assert abs(state["best_val_tm"] - 0.5) < 1e-9
    for (n1, p1), (n2, p2) in zip(model.named_parameters(),
                                  model2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
    for k in ema.shadow:
        assert torch.equal(ema.shadow[k], ema2.shadow[k])


def test_deterministic_validation_rng():
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    B, L = 2, 24
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    valid = torch.ones(B, L)
    tokens = model.project_esm(esm)
    state_before = torch.get_rng_state()
    g1 = torch.Generator()
    g1.manual_seed(1234)
    out1 = sample(model, tokens, valid, cfg, num_samples=2, sampler="sde",
                  steps=8, generator=g1)
    state_mid = torch.get_rng_state()
    g2 = torch.Generator()
    g2.manual_seed(1234)
    out2 = sample(model, tokens, valid, cfg, num_samples=2, sampler="sde",
                  steps=8, generator=g2)
    assert torch.equal(out1, out2)
    assert torch.equal(state_before, state_mid)
    assert torch.equal(state_mid, torch.get_rng_state())
