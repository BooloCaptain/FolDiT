"""SDE/ODE sampler algebra and grid properties."""

from __future__ import annotations

import math

import torch

import foldit.flow as flow
from foldit.flow import (
    apply_rotation, random_proper_rotation, sample, sampler_grid, sde_drift,
    stable_sde_coeffs, zero_com,
)

from conftest import make_cfg


class _OracleModel(torch.nn.Module):
    """v* = (x1 - x_t)/(1 - t): Euler-exact on any grid from any x0."""

    def __init__(self, x1):
        super().__init__()
        self.x1 = x1
        self.use_pair_bias = False

    def forward(self, esm_tokens, x_t, t, valid, segment_ids=None):
        return {"velocity": (self.x1 - x_t) / (1.0 - t[:, None, None]).clamp(1e-6),
                "latents": None}


def test_sde_drift_matches_half_w_times_score():
    torch.manual_seed(0)
    B, L = 4, 12
    x_t, v = torch.randn(B, L, 3), torch.randn(B, L, 3)
    eta, w_scale, dt = 0.05, 1.0, 1e-3
    for t_val in [0.05, 0.2, 0.5, 0.8, 0.95]:
        t = torch.full((B,), t_val)
        c_eff, w_eff = stable_sde_coeffs(t_val, dt, eta, w_scale)
        assert c_eff == w_scale / (2.0 * (t_val + eta))
        score_term = sde_drift(x_t, v, t, c_eff) - v
        s = (t[:, None, None] * v - x_t) / (1.0 - t_val)
        assert torch.allclose(score_term, 0.5 * w_eff * s, atol=1e-5)


def test_zero_com_preserved_across_sde_steps():
    torch.manual_seed(1)
    B, L = 3, 16
    valid = torch.ones(B, L)
    valid[0, :5] = 0
    x = zero_com(torch.randn(B, L, 3), valid)
    cfg = make_cfg()
    model = _OracleModel(torch.randn(B, L, 3))
    for k in range(5):
        t_val = 0.1 + 0.15 * k
        t = torch.full((B,), t_val)
        v = model(None, x, t, valid)["velocity"]
        c_eff, _ = stable_sde_coeffs(t_val, 0.15, cfg.flow.sde_eta)
        x = x + 0.15 * sde_drift(x, v, t, c_eff) \
            + 0.05 * math.sqrt(0.15) * zero_com(torch.randn(B, L, 3), valid)
        x = zero_com(x, valid)
        com = (x * valid[..., None]).sum(1) / valid.sum(1)[:, None]
        assert com.abs().max() < 1e-5


def test_oracle_ode_converges_exactly():
    torch.manual_seed(2)
    B, L = 2, 24
    valid = torch.ones(B, L)
    x1 = zero_com(torch.randn(B, L, 3), valid)
    cfg = make_cfg()
    out = sample(_OracleModel(x1), torch.zeros(B, L, 4), valid, cfg,
                 num_samples=1, sampler="ode", steps=25)
    assert torch.allclose(out[:, 0], x1 * cfg.data.coord_scale, atol=1e-3)


def test_oracle_final_step_clean_estimate():
    torch.manual_seed(3)
    for t_val in [0.3, 0.7, 0.99]:
        x1, eps = torch.randn(5, 3), torch.randn(5, 3)
        x_t = t_val * x1 + (1 - t_val) * eps
        assert torch.allclose(x_t + (1 - t_val) * (x1 - eps), x1, atol=1e-6)


def test_log_grid_two_decade_active_plus_landing():
    t_eps = 1e-4
    for S in (50, 100, 200):
        g = sampler_grid(S, t_eps).tolist()
        assert len(g) == S + 1
        assert abs(g[0] - t_eps) < 1e-9
        assert abs(g[S - 1] - 0.99) < 1e-6
        assert g[S] == 1.0
        assert all(b > a for a, b in zip(g, g[1:]))
        assert all(t < 0.99 for t in g[:S - 1])
    g = sampler_grid(200, t_eps).tolist()
    assert g[1] - g[0] < 0.025


def test_sde_stability_cap_every_step():
    for S in (50, 100, 200):
        g = sampler_grid(S, 1e-4).tolist()
        for k in range(S):
            t_val, dt = g[k], g[k + 1] - g[k]
            c_eff, _ = stable_sde_coeffs(t_val, dt, 0.05, 1.0)
            if t_val >= 0.99:
                assert c_eff == 0.0
                continue
            assert 1.0 - dt * c_eff >= 0.5 - 1e-12


def test_sde_w_zero_above_099(monkeypatch):
    calls = []
    orig = flow.sde_drift

    def spy(x_t, v, t, c_eff):
        calls.append(float(t[0]))
        return orig(x_t, v, t, c_eff)

    monkeypatch.setattr(flow, "sde_drift", spy)
    torch.manual_seed(0)
    B, L = 2, 16
    valid = torch.ones(B, L)
    cfg = make_cfg()
    sample(_OracleModel(torch.randn(B, L, 3)), torch.zeros(B, L, 4), valid,
           cfg, num_samples=1, sampler="sde", steps=100)
    assert calls and max(calls) < 0.99


def test_sde_recenters_com_after_every_step():
    class _ComAssertModel(_OracleModel):
        def forward(self, esm_tokens, x_t, t, valid, segment_ids=None):
            com = (x_t * valid[..., None]).sum(1) / valid.sum(1)[:, None]
            assert com.abs().max() < 1e-4
            return {"velocity": torch.full_like(x_t, 3.0), "latents": None}

    torch.manual_seed(1)
    B, L = 2, 16
    valid = torch.ones(B, L)
    valid[0, :5] = 0
    cfg = make_cfg()
    out = sample(_ComAssertModel(torch.randn(B, L, 3)), torch.zeros(B, L, 4),
                 valid, cfg, num_samples=1, sampler="sde", steps=30)
    com = (out[:, 0] * valid[..., None]).sum(1) / valid.sum(1)[:, None]
    assert com.abs().max() < 1e-4


def test_oracle_sde_converges_low_tau():
    torch.manual_seed(3)
    B, L = 2, 24
    valid = torch.ones(B, L)
    x1 = zero_com(torch.randn(B, L, 3), valid)
    cfg = make_cfg()
    out = sample(_OracleModel(x1), torch.zeros(B, L, 4), valid, cfg,
                 num_samples=1, sampler="sde", tau=0.01, steps=200)
    err = (out[:, 0] - x1 * cfg.data.coord_scale).norm(dim=-1).mean()
    assert float(err) < 0.5


def test_karras_sigmas_ladder():
    sig = flow.karras_sigmas(200)
    assert len(sig) == 201
    assert abs(float(sig[0]) - 160.0) < 1e-2
    assert float(sig[-1]) == 0.0
    assert bool((sig[:-1] > sig[1:]).all())
    # The penultimate level is close to sigma_min (4e-4).
    assert 1e-5 < float(sig[-2]) < 1e-2


def test_af3_finite_zero_com_and_padding():
    torch.manual_seed(1)
    B, L = 2, 24
    valid = torch.ones(B, L)
    valid[0, :5] = 0
    cfg = make_cfg()
    cfg.flow.sampler = "af3"

    class _RandModel(torch.nn.Module):
        use_pair_bias = False

        def forward(self, esm_tokens, x_t, t, valid, segment_ids=None):
            v = torch.randn_like(x_t) * valid[..., None]
            return {"velocity": v, "latents": None}

    out = sample(_RandModel(), torch.zeros(B, L, 4), valid, cfg,
                 num_samples=2, sampler="af3", steps=20)
    assert torch.isfinite(out).all()
    assert (out[0, :, :5] == 0).all()
    for b in range(B):
        v = valid[b].bool()
        com = out[b, :, v].mean(dim=1)
        assert com.abs().max() < 1e-4


def test_af3_constant_velocity_recovers_x1():
    torch.manual_seed(0)
    B, L = 2, 16
    valid = torch.ones(B, L)
    raw_eps = torch.randn(B, L, 3)
    eps = zero_com(raw_eps, valid)
    x1 = zero_com(torch.randn(B, L, 3), valid)
    cfg = make_cfg()
    cfg.flow.af3_gamma_0 = 0.0  # disable churn
    cfg.flow.af3_step_scale = 1.0  # exact eta=1 Euler for the oracle test
    v_const = zero_com(x1 - eps, valid)

    class _ConstModel(torch.nn.Module):
        use_pair_bias = False

        def forward(self, esm_tokens, x_t, t, valid, segment_ids=None):
            return {"velocity": v_const.expand_as(x_t), "latents": None}

    # Reset the RNG so sample()'s initial noise is raw_eps (-> eps).
    torch.manual_seed(0)
    out = sample(_ConstModel(), torch.zeros(B, L, 4), valid, cfg,
                 num_samples=1, sampler="af3", steps=50)
    # The ladder starts at sigma_0 = 160 so the residual from dropping the
    # initial x1 term is x1 * (1 - sigma_0/(1+sigma_0)) ~ 0.006 * x1.
    err = (out[:, 0] - x1 * cfg.data.coord_scale).abs().mean()
    assert float(err) < 0.2


def test_random_proper_rotation_and_centering():
    R = random_proper_rotation(64, torch.device("cpu"))
    assert torch.allclose(torch.linalg.det(R), torch.ones(64), atol=1e-5)
    eye = torch.eye(3).expand(64, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    x = zero_com(torch.randn(4, 10, 3), torch.ones(4, 10))
    assert apply_rotation(x, random_proper_rotation(4, x.device)) \
        .sum(dim=1).abs().max() < 1e-5
