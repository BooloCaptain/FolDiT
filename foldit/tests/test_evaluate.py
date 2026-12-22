"""Evaluation math: batched K sampling, spread, per-protein metrics."""

from __future__ import annotations

import json
import re

import numpy as np
import torch

from foldit.evaluate import _aleatoric_spread, _protein_metrics
from foldit.flow import sample
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for, make_cfg, make_protein
from report_helpers import (
    find_glossary,
    glossary_groups_nonempty,
    glossary_summary_count,
    table_row_counts,
    unused_glossary_terms,
)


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


def test_run_report_from_dir_offline(tmp_path, monkeypatch):
    from foldit.evaluate import run_report_from_dir

    coords, _ = make_protein(24, seed=4)
    rng = np.random.RandomState(4)
    draws = np.stack([coords + 0.1 * rng.randn(24, 3) for _ in range(2)])
    eval_dir = tmp_path / "eval_model"
    eval_dir.mkdir()
    np.savez_compressed(
        eval_dir / "samples.npz",
        coords=draws[None].astype(np.float32),
        valid=np.ones((1, 24), dtype=np.float32),
        true=coords[None].astype(np.float32),
        lddt=np.zeros((1, 2, 24), dtype=np.float32),
        rmsf=np.zeros((1, 24), dtype=np.float32),
        tm=np.full((1, 2), 0.9, dtype=np.float32),
        medoid=np.zeros(1, dtype=np.int32),
        ids=np.array(["protX-1.pickle"]),
        chains=np.array(["A"]),
        lengths=np.array([24]),
        checkpoint="/nonexistent/best.pt",
    )
    (eval_dir / "summary.json").write_text(json.dumps({
        "split": "valid", "sampler": "sde", "tau": 0.01, "K": 2,
        "steps": 10, "lddt_ca": 0.5, "n_proteins": 1}))
    (eval_dir / "per_protein.json").write_text(json.dumps([{
        "id": "protX-1.pickle", "chain": "A", "length": 24,
        "medoid": 0, "tm_mean": 0.9, "tm_medoid": 0.9,
        "tm_oracle": 0.9, "tm_std": 0.0, "tm_mirror_inv": 0.9,
        "mirror_flip_pct": 0.0, "gdt_ts": 0.9, "rmsd": 0.1,
        "bond_len_err": 0.01, "clash": 0.0,
        "chirality_right_pct": 100.0, "sigma_bar_d": 0.01,
        "rmsf": 0.01, "lddt_ca": 0.5}]))

    def _no_gpu(*args, **kwargs):
        raise AssertionError("GPU path must not run in from-dir mode")

    monkeypatch.setattr(torch, "load", _no_gpu)
    snapshot = {p.name: p.read_bytes() for p in eval_dir.iterdir()}
    out = tmp_path / "report"
    report = run_report_from_dir(
        eval_dir, out, cfg=make_cfg(), viz_proteins=1,
        plotly_js="directory")
    assert report.exists()
    pages = list((out / "proteins").glob("*.html"))
    assert len(pages) == 1
    text = pages[0].read_text(errors="ignore")
    plain = re.sub(r"<[^>]+>", "", text)
    assert "<table" in text
    assert "Hard lDDT-Cα" in plain
    assert "max-width: 1240px" in text
    assert '<details class="aux"' in text
    assert "Headline Summary" in plain
    assert "Additional Metrics (not shown above)" in plain
    assert "Full Metric Table" not in plain
    assert '<p class="sub">Evaluation · split=valid' in text
    assert "<h1>protX-1 · Chain A (L = 24)</h1>" in text
    assert 'class="tip"' in text
    assert 'id="glossary"' not in text
    assert 'href="../evaluation_report.html#glossary"' in text
    csv_path = out / "evaluation_per_protein.csv"
    assert csv_path.exists()
    assert len(csv_path.read_text().splitlines()) == 2
    report_text = report.read_text(errors="ignore")
    report_plain = re.sub(r"<[^>]+>", "", report_text)
    assert "Hard lDDT-Cα (mean over K draws)" in report_plain
    assert "lddt_ca_smooth_medoid" not in report_text
    assert "max-width: 1240px" in report_text
    assert '<details class="aux"' in report_text
    assert "Curated Examples" in report_text
    assert 'href="evaluation_per_protein.csv"' in report_text
    assert "evaluation_per_protein.csv" in report_plain
    assert "Raw Data Files" in report_plain
    assert "Full Per-Protein Table" not in report_plain
    assert max(table_row_counts(report_text)) < 174
    glossary = find_glossary(report_text)
    count = glossary_summary_count(glossary)
    assert count is not None and 0 < count < 146
    assert glossary_groups_nonempty(glossary)
    assert not unused_glossary_terms(report_text)
    assert report_text.count("Plotly.newPlot") >= 4
    assert {p.name: p.read_bytes() for p in eval_dir.iterdir()} == snapshot
    full_dir = tmp_path / "report_full"
    full_report = run_report_from_dir(
        eval_dir, full_dir, cfg=make_cfg(), viz_proteins=1,
        plotly_js="directory", include_full_tables=True)
    full_text = full_report.read_text(errors="ignore")
    assert "Full Per-Protein Table (1 proteins)" in re.sub(
        r"<[^>]+>", "", full_text)
    assert {p.name: p.read_bytes() for p in eval_dir.iterdir()} == snapshot


def test_select_report_indices_covers_best_median_worst():
    from foldit.evaluate import select_report_indices

    records = [{"tm_mean": i / 99.0} for i in range(100)]
    chosen = select_report_indices(records, 9)
    assert len(chosen) == 9
    assert len(set(chosen)) == 9
    assert {0, 1, 2} & set(chosen)
    assert {97, 98, 99} & set(chosen)
    assert select_report_indices(records, 0) == []
    assert len(select_report_indices(records, 3)) == 3
