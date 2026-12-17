"""Evaluation math: batched K sampling, spread, per-protein metrics."""

from __future__ import annotations

import numpy as np
import torch

from foldit.evaluate import _aleatoric_spread, _protein_metrics
from foldit.flow import sample
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for, make_cfg, make_protein


def test_batched_k_sampling_finite():
    cfg = make_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).to(device).eval()
    B, L = 3, 32
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16).to(device)
    valid = torch.ones(B, L, device=device)
    valid[0, -4:] = 0
    tokens = model.encode_sequence(esm, valid)
    for sampler in ("ode", "sde"):
        out = sample(model, tokens, valid, cfg, num_samples=4,
                     sampler=sampler, steps=10)
        assert out.shape == (B, 4, L, 3)
        assert torch.isfinite(out).all()
        assert (out[0, :, valid[0] <= 0] == 0).all()


def test_aleatoric_spread_metrics():
    rng = np.random.RandomState(0)
    base = rng.randn(40, 3)
    same = [base.copy() for _ in range(4)]
    m = _aleatoric_spread(same)
    assert m["sigma_bar_d"] < 1e-8 and m["rmsf"] < 1e-8
    noisy = [base + 0.1 * k * rng.randn(40, 3) for k in range(4)]
    m2 = _aleatoric_spread(noisy)
    assert m2["sigma_bar_d"] > m["sigma_bar_d"] and m2["rmsf"] > m["rmsf"]
    assert np.isnan(_aleatoric_spread([base])["sigma_bar_d"])


def test_protein_metrics_finite():
    coords, _ = make_protein(60, seed=2)
    valid = np.ones(60, dtype=np.float32)
    rng = np.random.RandomState(1)
    samples = [coords + 0.2 * rng.randn(60, 3) for _ in range(3)]
    m, extras = _protein_metrics(samples, coords, valid)
    for key in ("tm_mean", "tm_medoid", "tm_oracle", "gdt_ts", "rmsd",
                "bond_len_err", "clash", "sigma_bar_d", "rmsf", "lddt_ca"):
        assert np.isfinite(m[key]), key
    assert 0.0 <= m["tm_mean"] <= 1.0
    assert extras["lddt"].shape == (3, 60)
    assert extras["rmsf"].shape == (60,)
    assert 0 <= extras["medoid"] < 3
    assert np.isfinite(extras["lddt"]).all()
    assert np.isfinite(extras["rmsf"]).all()
