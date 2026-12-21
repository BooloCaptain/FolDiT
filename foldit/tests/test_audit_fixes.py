"""Targeted unit/functional tests for the codebase audit fixes."""

from __future__ import annotations

import math

import pytest
import torch

from foldit.flow import (
    build_multicopy_batch, pairwise_distances, random_proper_rotation,
    sample_timesteps, training_step,
)
from foldit.model import DiTBlock, MiniSimpleFoldDiT, QKNorm, rope_cos_sin
from foldit.train import (
    EMA, MuonAdamW, NonFiniteSkipGuard, TokenMeter, build_lr_scheduler,
    build_optimizer, check_step_finite, load_existing_snapshots,
    lr_multiplier_at, save_resume_checkpoint, save_step_snapshot,
)

from conftest import esm_dim_for, make_batch, make_cfg


def _dummy_model_ema():
    model = MiniSimpleFoldDiT(make_cfg())
    return model, EMA(model, decay=0.9)


# 1. SDPA boolean keep-mask semantics -------------------------------------
def test_sdpa_boolean_mask_keep_semantics():
    torch.manual_seed(0)
    B, L, d_model, n_heads = 1, 4, 16, 4
    block = DiTBlock(d_model, n_heads, 32, dropout=0.0).eval()
    # AdaLN-Zero gates start at zero; give them signal so attention matters.
    with torch.no_grad():
        block.ada.weight.normal_(0.0, 0.2)
        block.ada.bias.normal_(0.0, 0.2)
    h = torch.randn(B, L, d_model)
    t_emb = torch.randn(B, d_model)
    valid = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    cos, sin = rope_cos_sin(L, d_model // n_heads, 10000.0, h.device)
    cos, sin = cos[None, None], sin[None, None]

    with torch.no_grad():
        out = block(h, t_emb, valid, cos, sin)
        assert torch.isfinite(out).all()

        h_valid = h.clone()
        h_valid[0, 1, 0] += 0.5
        out_valid = block(h_valid, t_emb, valid, cos, sin)
        assert (out_valid[0, 0] - out[0, 0]).abs().max() > 1e-4

        h_pad = h.clone()
        h_pad[0, 3, 0] += 0.5
        out_pad = block(h_pad, t_emb, valid, cos, sin)
        assert (out_pad[0, :2] - out[0, :2]).abs().max() < 1e-6

        # Fully unpadded sequence (zero padding tokens) remains finite.
        full_valid = torch.ones(B, L)
        out_full = block(h, t_emb, full_valid, cos, sin)
        assert torch.isfinite(out_full).all()


# 2. Velocity fp32 readout and zero-CoM under bf16 autocast ----------------
def test_velocity_fp32_and_zero_com_under_bf16_autocast():
    cfg = make_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    with torch.no_grad():
        model.vel_head.weight.normal_(0.0, 1.0)
        model.vel_head.bias.normal_(0.0, 1.0)

    B, L = 2, 20
    valid = torch.ones(B, L, device=device)
    valid[0, 14:] = 0.0
    tokens = torch.randn(B, L, cfg.model.d_model, device=device)
    x = torch.randn(B, L, 3, device=device)
    t = torch.rand(B, device=device) * 0.8 + 0.1
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=True):
        out = model(tokens, x, t, valid)
    v = out["velocity"]
    assert v.dtype == torch.float32
    com = (v * valid[..., None]).sum(1) / valid.sum(1)[:, None].clamp(min=1.0)
    assert com.abs().max() < 1e-5
    assert (v[valid <= 0] == 0.0).all()


# 3. sample_timesteps true mixture distribution ----------------------------
def test_sample_timesteps_true_mixture_tails():
    cfg = make_cfg()
    cfg.flow.t_unif_mix = 0.02
    cfg.flow.t_logit_mu = 0.2
    cfg.flow.t_logit_sigma = 1.4
    cfg.flow.t_eps = 1e-4
    N = 200_000
    g = torch.Generator().manual_seed(0)
    t = sample_timesteps(N, torch.device("cpu"), cfg, generator=g)

    eps = cfg.flow.t_eps
    low_mass = ((t >= eps) & (t < 0.01)).float().mean().item()
    high_mass = ((t > 0.99) & (t <= 1.0 - eps)).float().mean().item()

    def logit(x):
        return math.log(x / (1.0 - x))

    def ln_cdf(x):
        z = (logit(x) - cfg.flow.t_logit_mu) / cfg.flow.t_logit_sigma
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    p = cfg.flow.t_unif_mix
    low_analytic = p * (0.01 - eps) + (1.0 - p) * ln_cdf(0.01)
    high_analytic = p * (0.01 - eps) + (1.0 - p) * (1.0 - ln_cdf(0.99))

    # Uniform component alone puts ~p*0.0099 = 1.98e-4 in each tail.
    assert low_mass > 0.00018
    assert high_mass > 0.00018
    assert abs(low_mass - low_analytic) < 2.5e-4
    assert abs(high_mass - high_analytic) < 2.5e-4


# 4. training_step NaN resilience on invalid residues ---------------------
def test_training_step_nan_resilience_on_invalid_residues():
    torch.manual_seed(0)
    cfg = make_cfg()
    device = torch.device("cpu")
    model = MiniSimpleFoldDiT(cfg).to(device).train()
    batch = make_batch([16, 24], pad_multiple=16)
    coords = batch["coords"].clone()
    valid = batch["mask_1d"]
    assert (valid == 0).any()
    coords[valid == 0] = float("nan")
    B, L, _ = coords.shape
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)

    mc = build_multicopy_batch(model, coords, valid, esm, cfg)
    out = training_step(model, mc, cfg)
    assert torch.isfinite(out["loss"]).all()
    out["loss"].backward()
    for name, p in model.named_parameters():
        assert p.grad is None or torch.isfinite(p.grad).all(), name
    assert any(p.grad is not None for p in model.parameters())


# 5. pairwise_distances precision on close bonds ---------------------------
def test_pairwise_distances_precision_close_pairs():
    torch.manual_seed(0)
    L = 128
    steps = torch.randn(L - 1, 3)
    steps = steps / steps.norm(dim=-1, keepdim=True) * 3.8
    coords = torch.cat([torch.zeros(1, 3), steps.cumsum(0)], dim=0)
    coords = coords - coords.mean(dim=0, keepdim=True)
    x = coords[None]

    D = pairwise_distances(x)[0]
    x64 = x[0].double()
    ref = (x64[None, :, :] - x64[:, None, :]).norm(dim=-1)
    off_diag = ~torch.eye(L, dtype=torch.bool)
    err = (D.double() - ref).abs()[off_diag].max().item()
    assert err < 1e-3
    bond_d = torch.diagonal(D.double(), offset=1).mean().item()
    assert abs(bond_d - 3.8) < 1e-3


# 6. random_proper_rotation distribution and zero-diagonal guard -----------
def test_random_proper_rotation_and_zero_diagonal_guard(monkeypatch):
    g = torch.Generator().manual_seed(0)
    R = random_proper_rotation(64, torch.device("cpu"), generator=g)
    eye = torch.eye(3).expand(64, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(64), atol=1e-5)

    q = random_proper_rotation(
        1, torch.device("cpu"),
        generator=torch.Generator().manual_seed(1)).clone()
    r = torch.eye(3, dtype=q.dtype).unsqueeze(0).clone()
    r[0, 0, 0] = 0.0

    def fake_qr(_g, *args, **kwargs):
        return q, r

    monkeypatch.setattr(torch.linalg, "qr", fake_qr)
    out = random_proper_rotation(1, torch.device("cpu"))
    # Old .sign() returned 0.0 on an exact zero diagonal and zeroed a column.
    assert (out[0].norm(dim=0) > 0.5).all()
    assert torch.allclose(out[0] @ out[0].T, torch.eye(3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(out[0]), torch.tensor(1.0),
                          atol=1e-5)


# 7. keep_checkpoints snapshot behavior ------------------------------------
def test_keep_checkpoints_zero_and_pruning(tmp_path):
    model, ema = _dummy_model_ema()
    cfg = make_cfg()
    opt = build_optimizer(model, cfg)
    sched = build_lr_scheduler(opt, cfg)

    # keep == 0: last.pt only, zero step_*.pt snapshots.
    d0 = tmp_path / "keep0"
    d0.mkdir()
    snaps: list = []
    save_resume_checkpoint(d0 / "last.pt", model, ema, opt, sched,
                           1000, 123, 0.5)
    for step in (1000, 2000, 3000, 4000):
        assert save_step_snapshot(d0, step, model, ema, 0.5, snaps, 0) is None
    assert (d0 / "last.pt").exists()
    assert list(d0.glob("step_*.pt")) == []

    # keep == 2 across 4 intervals retains only the most recent two.
    d2 = tmp_path / "keep2"
    d2.mkdir()
    snaps = load_existing_snapshots(d2, False)
    for step in (1000, 2000, 3000, 4000):
        save_step_snapshot(d2, step, model, ema, step / 10000, snaps, 2)
    names = sorted(p.name for p in d2.glob("step_*.pt"))
    assert names == ["step_0003000.pt", "step_0004000.pt"]

    # Resume hydration prunes pre-resume snapshots too.
    dres = tmp_path / "resume"
    dres.mkdir()
    for step in (1000, 2000, 3000, 4000):
        (dres / f"step_{step:07d}.pt").write_bytes(b"old")
    snaps = load_existing_snapshots(dres, True)
    assert [p.name for p in snaps] == [
        "step_0001000.pt", "step_0002000.pt",
        "step_0003000.pt", "step_0004000.pt"]
    save_step_snapshot(dres, 5000, model, ema, 0.5, snaps, 2)
    names = sorted(p.name for p in dres.glob("step_*.pt"))
    assert names == ["step_0004000.pt", "step_0005000.pt"]

    # keep < 0 retains all periodic snapshots.
    dall = tmp_path / "keepall"
    dall.mkdir()
    snaps = []
    for step in (1000, 2000, 3000):
        save_step_snapshot(dall, step, model, ema, 0.5, snaps, -1)
    assert len(list(dall.glob("step_*.pt"))) == 3


# 8. token accounting decoupled from checkpoint intervals ------------------
def test_token_meter_decoupled_from_checkpoint(tmp_path):
    model, ema = _dummy_model_ema()
    cfg = make_cfg()
    opt = build_optimizer(model, cfg)
    sched = build_lr_scheduler(opt, cfg)
    meter = TokenMeter(torch.device("cpu"))
    per_step = [10, 20, 30, 40, 50]
    ckpt_path = tmp_path / "last.pt"
    log_tokens = None

    for step, n in enumerate(per_step, start=1):
        meter.add(torch.tensor(float(n)))
        if step % 3 == 0:  # checkpoint_interval = 3
            save_resume_checkpoint(ckpt_path, model, ema, opt, sched,
                                   step, meter.peek_total(), 0.1)
            loaded = torch.load(ckpt_path, map_location="cpu",
                                weights_only=False)
            assert loaded["tokens_seen"] == sum(per_step[:step])
        if step % 5 == 0:  # log_interval = 5
            log_tokens = meter.drain()

    assert log_tokens == sum(per_step)
    # tok_s is derived from the undrained interval token count.
    time_acc = 2.0
    tok_s = round(log_tokens / max(time_acc, 1e-6), 1)
    assert tok_s == 75.0

    save_resume_checkpoint(ckpt_path, model, ema, opt, sched, 5,
                           meter.peek_total(), 0.1)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert loaded["tokens_seen"] == sum(per_step)


# 9. Optimizer decay exclusion for 1D parameters ---------------------------
def test_adamw_param_groups_split_decay():
    cfg = make_cfg()
    cfg.training.weight_decay = 0.05
    model = MiniSimpleFoldDiT(cfg)
    opt = build_optimizer(model, cfg)
    assert isinstance(opt, MuonAdamW)
    muon_g = opt.muon.param_groups[0]
    decay_g, no_decay_g = opt.adamw.param_groups
    assert decay_g["weight_decay"] == pytest.approx(0.05)
    assert no_decay_g["weight_decay"] == 0.0

    muon_ids = {id(p) for p in muon_g["params"]}
    decay_ids = {id(p) for p in decay_g["params"]}
    nodecay_ids = {id(p) for p in no_decay_g["params"]}
    assert not (decay_ids & nodecay_ids)
    assert not (muon_ids & decay_ids)
    assert not (muon_ids & nodecay_ids)
    all_ids = {id(p) for p in model.parameters()}
    assert (muon_ids | decay_ids | nodecay_ids) == all_ids

    for p in muon_g["params"]:
        assert p.ndim >= 2
    for p in decay_g["params"]:
        assert p.ndim >= 2
    for p in no_decay_g["params"]:
        assert p.ndim < 2
    qk_scales = [m.scale for m in model.modules() if isinstance(m, QKNorm)]
    assert qk_scales
    for s in qk_scales:
        assert id(s) in nodecay_ids
    for name, p in model.named_parameters():
        if p.ndim < 2:
            assert id(p) in nodecay_ids, name
        elif name.startswith("blocks.") or name.startswith("enc_blocks."):
            assert id(p) in muon_ids, name
        else:
            assert id(p) in decay_ids, name


# 10. LR warmup step-0 and boundaries --------------------------------------
def test_lr_warmup_step_zero_and_boundaries():
    assert lr_multiplier_at(0, 1000, 10000, 0.1) == pytest.approx(1 / 1000)
    assert lr_multiplier_at(0, 1000, 10000, 0.1) > 0.0
    assert lr_multiplier_at(999, 1000, 10000, 0.1) == pytest.approx(1.0)
    assert lr_multiplier_at(1000, 1000, 10000, 0.1) == pytest.approx(1.0)
    assert lr_multiplier_at(10000, 1000, 10000, 0.1) == pytest.approx(0.1)


# 11. non-finite step guard (skip instead of poisoning weights) ------------
def test_check_step_finite_flags_inf_and_nan():
    loss = torch.tensor(1.0)
    g_ok = torch.tensor([3.0, 4.0])
    norm, ok = check_step_finite(loss, [g_ok])
    assert ok and norm.item() == pytest.approx(5.0)
    for bad in (torch.tensor([float("inf"), 1.0]),
                torch.tensor([float("nan"), 1.0]),
                torch.tensor([1e20, 1.0])):
        norm, ok = check_step_finite(loss, [bad])
        assert not ok
        assert not torch.isfinite(norm)
    norm, ok = check_step_finite(torch.tensor(float("nan")), [g_ok])
    assert not ok
    # No gradients at all (e.g., unused params): still finite and zero norm.
    norm, ok = check_step_finite(loss, [])
    assert ok and norm.item() == 0.0

    # The old clip path turns an inf grad into NaN weights; the guard lets
    # the caller skip the update instead.
    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.tensor([float("inf"), float("inf")])
    _, ok = check_step_finite(loss, [p.grad])
    assert not ok
    before = p.detach().clone()
    p.grad = None
    assert torch.equal(p, before)

    # Finite step: pre-computed total norm + clip_grads_with_norm_ clips grads.
    q = torch.nn.Parameter(torch.ones(2))
    q.grad = torch.tensor([3.0, 4.0])
    total_norm, ok = check_step_finite(loss, [q.grad])
    assert ok
    torch.nn.utils.clip_grads_with_norm_([q], 1.0, total_norm)
    assert q.grad.tolist() == pytest.approx([0.6, 0.8])


def test_nonfinite_skip_guard_skips_inf_step_without_poisoning():
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.fill_(0.0)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    step_calls = []
    orig_step = opt.step

    def spy_step(*args, **kwargs):
        step_calls.append(1)
        return orig_step(*args, **kwargs)

    opt.step = spy_step

    class _Counter:
        def __init__(self):
            self.calls = 0

        def step(self):
            self.calls += 1

        def update(self, m, step):
            self.calls += 1

    scheduler, ema = _Counter(), _Counter()
    guard = NonFiniteSkipGuard()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    loss = model(torch.ones(1, 2)).sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    model.weight.grad = torch.tensor([[float("inf"), 1.0],
                                      [1.0, 1.0]])
    skipped, _, bad = guard.apply(
        model, opt, scheduler, ema, loss,
        [p.grad for p in model.parameters() if p.grad is not None],
        grad_clip=1.0, step=1)
    assert skipped and bad == "weight"
    assert step_calls == []
    assert scheduler.calls == 0 and ema.calls == 0
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), n
        assert torch.equal(p, before[n]), n
    assert guard.consecutive_skips == 1 and guard.total_skips == 1

    # A following finite step updates normally and resets the streak.
    loss2 = model(torch.ones(1, 2)).sum()
    opt.zero_grad(set_to_none=True)
    loss2.backward()
    skipped, _, _ = guard.apply(
        model, opt, scheduler, ema, loss2,
        [p.grad for p in model.parameters() if p.grad is not None],
        grad_clip=1.0, step=2)
    assert not skipped
    assert len(step_calls) == 1
    assert scheduler.calls == 1 and ema.calls == 1
    assert guard.consecutive_skips == 0 and guard.total_skips == 1


def test_nonfinite_skip_guard_aborts_after_five_consecutive_skips():
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)

    class _Noop:
        def step(self):
            pass

        def update(self, m, step):
            pass

    guard = NonFiniteSkipGuard()
    for i in range(4):
        grad = torch.tensor([[float("inf"), 1.0], [1.0, 1.0]])
        if model.weight.grad is None:
            model.weight.grad = grad.clone()
        else:
            model.weight.grad.copy_(grad)
        skipped, _, _ = guard.apply(
            model, opt, _Noop(), _Noop(), torch.tensor(1.0),
            [model.weight.grad], grad_clip=1.0, step=i + 1)
        assert skipped
    assert guard.consecutive_skips == 4

    with pytest.raises(RuntimeError, match="skipped step"):
        guard.apply(model, opt, _Noop(), _Noop(),
                    torch.tensor(float("nan")),
                    [torch.tensor([float("inf"), 1.0])],
                    grad_clip=1.0, step=5)
    assert guard.total_skips == 5
