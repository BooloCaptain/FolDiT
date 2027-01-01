"""Evaluation math: batched K sampling, spread, per-protein metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from foldit.cache import (
    DedupESMCacheWriter,
    cache_pool_name,
    cache_signature_hash,
    sequence_checksum,
)
from foldit.evaluate import _aleatoric_spread, _protein_metrics, evaluate
from foldit.flow import (
    DEFAULT_MAX_SAMPLING_SEQUENCES,
    make_protein_generators,
    protein_generator_seed,
    resolve_sampling_batch,
    sample,
)
import foldit.evaluate as evaluate_module
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for, make_cfg, make_protein, write_sidecar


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
    std_key = "pairwise_dist_std_mean_angstrom"
    rmsf_key = "rmsf_mean_angstrom"
    assert m[std_key] < 1e-8 and m[rmsf_key] < 1e-8
    noisy = [base + 0.1 * k * rng.randn(40, 3) for k in range(4)]
    m2 = _aleatoric_spread(noisy)
    assert m2[std_key] > m[std_key] and m2[rmsf_key] > m[rmsf_key]
    assert np.isnan(_aleatoric_spread([base])[std_key])


def test_protein_metrics_finite():
    coords, _ = make_protein(60, seed=2)
    valid = np.ones(60, dtype=np.float32)
    rng = np.random.RandomState(1)
    samples = [coords + 0.2 * rng.randn(60, 3) for _ in range(3)]
    m, extras = _protein_metrics(samples, coords, valid)
    for key in ("tm_mean", "tm_medoid", "tm_oracle", "gdt_ts",
                "rmsd_medoid_angstrom", "bond_len_err_angstrom",
                "clash_excess_per_res_angstrom",
                "pairwise_dist_std_mean_angstrom", "rmsf_mean_angstrom",
                "lddt_ca_smooth_medoid", "lddt_ca_hard_medoid",
                "lddt_ca_hard_mean", "tm_mirror_inv_mean"):
        assert np.isfinite(m[key]), key
    assert 0.0 <= m["tm_mean"] <= 1.0
    assert 0.0 <= m["lddt_ca_hard_mean"] <= 1.0
    assert 0.0 <= m["lddt_ca_hard_medoid"] <= 1.0
    assert extras["lddt_smooth"].shape == (3, 60)
    assert extras["lddt_hard"].shape == (3, 60)
    assert extras["rmsf"].shape == (60,)
    assert 0 <= extras["medoid"] < 3
    assert np.isfinite(extras["lddt_smooth"]).all()
    assert np.isfinite(extras["lddt_hard"]).all()
    assert np.isfinite(extras["rmsf"]).all()





def _eval_fixture(tmp_path: Path, lengths: tuple[int, ...] = (32, 36)):
    cfg = make_cfg()
    cfg.device = "cpu"
    cfg.data.parsed_dir = str(
        write_sidecar(tmp_path, "valid", list(lengths)))
    cfg.data.min_len = 10
    cfg.data.max_len = 48
    cfg.data.val_max_len = 48
    cfg.data.pad_multiple = 16
    cfg.cache.embedder = "esmc_300m"
    cfg.cache.dir = str(tmp_path / "cache")
    cfg.cache.drop_pages = False
    cfg.evaluation.max_proteins = len(lengths)
    cfg.evaluation.save_samples = True
    cfg.training.output_dir = str(tmp_path / "runs")
    parsed = Path(cfg.data.parsed_dir)
    records = json.loads((parsed / "valid_meta.json").read_text())["records"]
    pool = cache_pool_name(cfg, "valid")
    dim = int(esm_dim_for(cfg))
    writer = DedupESMCacheWriter(str(cfg.cache.dir), pool, embed_dim=dim)
    torch.manual_seed(0)
    for rec in records:
        hidden = torch.randn(int(rec["length"]), dim)
        writer.append(sequence_checksum(str(rec["seq"])), hidden)
    writer.finalize(extra_meta={"signature": cache_signature_hash(cfg, "valid")})
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg)
    checkpoint = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict()}, checkpoint)
    return cfg, checkpoint


def test_evaluate_seed_is_bit_identical_and_default_dir_has_split(
    tmp_path: Path,
) -> None:
    cfg, checkpoint = _eval_fixture(tmp_path)
    out_a = tmp_path / "a"
    kwargs = dict(
        checkpoint_path=str(checkpoint),
        num_samples=2,
        sampler="sde",
        tau=1.0,
        sample_steps=3,
        eta=0.05,
        device=torch.device("cpu"),
        max_proteins=2,
        save_samples=True,
        split="valid",
        batch_size=2,
        seed=123,
    )
    evaluate(cfg, output_dir=str(out_a), **kwargs)
    evaluate(cfg, **kwargs)
    default_out = (
        Path(cfg.training.output_dir)
        / "eval_valid_sde_tau1_S3_M2"
    )
    with np.load(out_a / "samples.npz", allow_pickle=False) as a:
        with np.load(default_out / "samples.npz", allow_pickle=False) as b:
            assert np.array_equal(a["coords"], b["coords"])


def test_sampling_batch_cap_defaults() -> None:
    assert DEFAULT_MAX_SAMPLING_SEQUENCES == 500
    assert resolve_sampling_batch(134, 250, batch_size=8) == 2
    assert resolve_sampling_batch(134, 25, batch_size=8) == 8
    assert resolve_sampling_batch(134, 125, batch_size=8) == 4
    assert resolve_sampling_batch(134, 500, batch_size=8) == 1
    assert resolve_sampling_batch(134, 1000, batch_size=8) == 1
    assert resolve_sampling_batch(1, 250, batch_size=8) == 1
    assert resolve_sampling_batch(134, 250, batch_size=2) == 2
    assert resolve_sampling_batch(134, 250, batch_size=1) == 1
    assert resolve_sampling_batch(
        134, 250, batch_size=8, max_batch_sequences=0) == 8


def test_protein_generators_seeded_and_batch_invariant() -> None:
    device = torch.device("cpu")
    cfg = make_cfg()
    cfg.device = "cpu"
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()

    assert protein_generator_seed(123, 7) == protein_generator_seed(123, 7)
    assert protein_generator_seed(123, 7) != protein_generator_seed(123, 8)
    assert protein_generator_seed(123, 7) != protein_generator_seed(124, 7)
    gens_a = make_protein_generators(123, [5, 9], device)
    gens_b = make_protein_generators(123, [5, 9], device)
    assert torch.equal(gens_a[0].get_state(), gens_b[0].get_state())
    assert not torch.equal(gens_a[0].get_state(), gens_a[1].get_state())

    class _ZeroVelocity(torch.nn.Module):
        def forward(self, tokens, x, t, valid):
            return {"velocity": torch.zeros_like(x)}

    B, L, K = 4, 12, 2
    tokens = torch.zeros(B, L, cfg.model.d_model)
    valid = torch.ones(B, L)
    zero_model = _ZeroVelocity()
    indices = [11, 12, 13, 14]

    def _run(idxs, sl) -> torch.Tensor:
        gens = make_protein_generators(123, idxs, device)
        return sample(
            zero_model, tokens[sl], valid[sl], cfg, num_samples=K,
            sampler="sde", tau=1.0, eta=0.05, steps=4,
            protein_generators=gens)

    full = _run(indices, slice(0, B))
    repeated = _run(indices, slice(0, B))
    assert torch.equal(full, repeated)
    parts = torch.cat([
        _run(indices[:2], slice(0, 2)),
        _run(indices[2:], slice(2, 4)),
    ], dim=0)
    assert torch.equal(full, parts)
    assert not torch.equal(full[0], full[1])
    with pytest.raises(ValueError):
        sample(
            zero_model, tokens, valid, cfg, num_samples=K, steps=2,
            protein_generators=make_protein_generators(123, [0], device))

    # Fixed noise width keeps per-protein draws invariant to padded length.
    short_tok = torch.zeros(1, 8, cfg.model.d_model)
    short_valid = torch.ones(1, 8)
    long_tok = torch.zeros(1, 12, cfg.model.d_model)
    long_valid = torch.zeros(1, 12)
    long_valid[0, :8] = 1

    def _one(tokens_t, valid_t) -> torch.Tensor:
        gens = make_protein_generators(123, [11], device)
        return sample(
            zero_model, tokens_t, valid_t, cfg, num_samples=K,
            sampler="sde", tau=1.0, eta=0.05, steps=4,
            protein_generators=gens, noise_length=16)

    out_short = _one(short_tok, short_valid)
    out_long = _one(long_tok, long_valid)
    assert torch.equal(out_short[:, :, :8], out_long[:, :, :8])


def test_evaluate_caps_sampling_batch_by_sequences(
    tmp_path: Path, monkeypatch
) -> None:
    cfg, checkpoint = _eval_fixture(
        tmp_path, lengths=(32, 34, 36, 38))
    calls: list[tuple[int, int, int]] = []
    first_states = []

    def fake_sample(model, tokens, valid, cfg_arg, *, num_samples, sampler,
                    tau, eta, steps, protein_generators=None, **kwargs):
        calls.append((
            int(tokens.shape[0]), int(num_samples),
            len(protein_generators or [])))
        if protein_generators:
            first_states.append(protein_generators[0].get_state())
        gen = torch.Generator(device="cpu").manual_seed(0)
        return torch.randn(
            int(tokens.shape[0]), int(num_samples), int(tokens.shape[1]),
            3, generator=gen)

    monkeypatch.setattr(evaluate_module, "sample", fake_sample)
    summary = evaluate(
        cfg,
        checkpoint_path=str(checkpoint),
        num_samples=2,
        sampler="sde",
        tau=1.0,
        sample_steps=2,
        eta=0.05,
        device=torch.device("cpu"),
        max_proteins=4,
        save_samples=False,
        split="valid",
        batch_size=8,
        max_batch_sequences=4,
        seed=123,
        output_dir=str(tmp_path / "out_cap"),
    )
    assert summary["batch_size"] == 2
    assert summary["max_batch_sequences"] == 4
    assert calls == [(2, 2, 2), (2, 2, 2)]
    expected = make_protein_generators(
        123, [0, 1], torch.device("cpu"))
    assert torch.equal(first_states[0], expected[0].get_state())
