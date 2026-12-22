"""Tests for the calibration module and the fast M-scaling ablation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from foldit.calibration import (
    CalibrationDataset,
    ProteinCalibrationRecord,
    _make_subsets,
    run_calibration,
)
from foldit.uncertainty import decompose_uncertainty
from report_helpers import (
    find_aux_details,
    find_glossary,
    glossary_groups_nonempty,
    glossary_summary_count,
    headline_aux_labels,
    table_first_column,
    table_row_counts,
    tables_with_titles,
    unused_glossary_terms,
)


def _make_archives(
    tmp_path: Path, m: int = 4, k: int = 3, n: int = 6, length: int = 12,
    seed: int = 0,
) -> list[Path]:
    rng = np.random.default_rng(seed)
    ids = [f"prot{i}-1.pickle" for i in range(n)]
    chains = ["A"] * n
    lengths = np.array([length] * n, dtype=np.int64)
    true = np.zeros((n, length, 3), dtype=np.float32)
    t = np.arange(length, dtype=np.float64)
    for i in range(n):
        true[i] = np.stack(
            [3.0 * t, 0.5 * np.sin(t + i), 12.0 * np.cos(0.3 * t)],
            axis=-1).astype(np.float32)
    sigmas = np.linspace(0.05, 4.0, n)
    archives = []
    for model in range(m):
        coords = np.zeros((n, k, length, 3), dtype=np.float32)
        for i in range(n):
            model_offset = rng.normal(scale=sigmas[i], size=(length, 3))
            draw_noise = rng.normal(scale=0.15, size=(k, length, 3))
            coords[i] = (true[i][None] + model_offset[None]
                         + draw_noise).astype(np.float32)
        path = tmp_path / f"model_{model:02d}.npz"
        np.savez(
            path,
            ids=np.array(ids),
            chains=np.array(chains),
            lengths=lengths,
            coords=coords,
            valid=np.ones((n, length), dtype=np.float32),
            true=true,
            medoid=np.zeros(n, dtype=np.int32),
        )
        archives.append(path)
    return archives


def test_fast_anova_matches_decompose_uncertainty() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 3, 8, 3))
    scores = decompose_uncertainty(x)
    distances = np.linalg.norm(
        x[:, :, :, None] - x[:, :, None, :], axis=-1)
    mu = distances.mean(axis=1)
    var = distances.var(axis=1, ddof=1)
    within = var.mean(axis=0)
    between = np.maximum(
        0.0, mu.var(axis=0, ddof=1) - within / x.shape[1])
    np.testing.assert_allclose(within, scores["within_unbiased"], atol=1e-10)
    np.testing.assert_allclose(between, scores["between_unbiased"], atol=1e-10)


def test_make_subsets_contract() -> None:
    subsets = _make_subsets(5, [1, 2, 5, 9], repeats=4, seed=3)
    assert 1 not in subsets and 9 not in subsets
    assert subsets[5] == [(0, 1, 2, 3, 4)]
    assert len(subsets[2]) == 4
    assert len(set(subsets[2])) == 4
    assert all(len(combo) == 2 for combo in subsets[2])


def test_calibration_intermediate_schema_types() -> None:
    record = ProteinCalibrationRecord(
        index=0,
        protein_id="p",
        chain="A",
        length=4,
        scalars={"tm_mean": 0.5},
        residue_indices=np.arange(4),
        residue_errors={"res_err_lddt_hard": np.zeros(4)},
        residue_predictors={"local_epistemic": np.zeros(4)},
        xyz=np.zeros((4, 3)),
    )
    dataset = CalibrationDataset(
        records=[record], M=2, K=2, cutoff=15.0, estimator="unbiased",
        thresholds=(0.5, 1.0, 2.0, 4.0))
    assert dataset.records[0].protein_id == "p"
    assert dataset.records[0].residue_errors["res_err_lddt_hard"].shape == (4,)


def test_calibration_end_to_end(tmp_path: Path) -> None:
    archives = _make_archives(tmp_path)
    out = tmp_path / "cal"
    report = run_calibration(
        archives,
        out,
        cutoff=15.0,
        m_ablation=[2, 4],
        m_repeats=2,
        n_boot=20,
        seed=0,
        examples=4,
        plotly_js="directory",
    )
    assert report.exists()
    summary = json.loads((out / "calibration_summary.json").read_text())
    assert summary["M"] == 4 and summary["K"] == 3
    assert summary["N"] == 6
    assert summary["n_residues"] == 72
    assert summary["estimator"] == "unbiased"
    pooled = summary["pooled_residue"]["local_epistemic"]["res_err_lddt_hard"]
    assert pooled["spearman"] > 0.0
    assert len(pooled["spearman_ci"]) == 2
    assert "prot_err_tm_mean" in summary["protein_corr"]["global_epistemic"]
    assert "within_protein" in summary and summary["within_protein"]
    assert summary["selective_protein"]
    assert "global_epistemic" in summary["selective_protein"][
        "1 - tm_mean"]
    curve = summary["selective_protein"]["1 - tm_mean"][
        "global_epistemic"]["curve"]
    assert len(curve["coverage"]) == len(curve["risk"]) > 1
    assert (
        "tm_mean < 0.50"
        in summary["auroc_protein"]["global_epistemic"]
    )
    assert summary["reliability"]
    assert len(summary["ablation"]) == 2
    assert {row["M_s"] for row in summary["ablation"]} == {2, 4}
    assert (out / "calibration_per_protein.csv").exists()
    assert (out / "m_ablation.csv").exists()
    examples = list((out / "examples").glob("*.html"))
    assert examples and len(examples) <= 4
    for path in examples:
        text = path.read_text(errors="ignore")
        plain = re.sub(r"<[^>]+>", "", text)
        assert "<table" in text
        assert "Unbiased" in plain
        assert "Headline Diagnostic Summary" in plain
        assert "max-width: 1240px" in text
        assert '<details class="aux"' in text
        assert "3D Error vs. Uncertainty Comparison" in plain
        assert "Ensemble Structure Spread" in plain
        assert "Residue Index" in plain
        assert "Synchronized 2-Row 1D Residue Track" in plain
        assert "Per-Residue Calibration Scatter" in plain
        assert "Ground truth is the solid light-gray ghost" in plain
        assert 'class="tip"' in text and 'data-tip=' in text
        assert 'id="glossary"' not in text
        assert 'href="../calibration_report.html#glossary"' in text
        assert "Additional Metrics (not shown above)" in plain
        assert "Full Metric Dump" not in plain
        headline_labels, aux_labels = headline_aux_labels(text)
        assert headline_labels and aux_labels
        assert not (set(headline_labels) & set(aux_labels))
        assert text.count("Plotly.newPlot") == 4
        assert "<h1>" in text and '<p class="sub">Archetype:' in text
    report_text = (out / "calibration_report.html").read_text(
        errors="ignore")
    report_plain = re.sub(r"<[^>]+>", "", report_text)
    assert "<table" in report_text
    assert "Unbiased" in report_plain
    assert "Ensemble Size (M) Scaling" in report_plain
    assert report_text.count("Plotly.newPlot") >= 6
    assert "max-width: 1240px" in report_text
    assert '<details class="aux"' in report_text
    assert "tm_ens_medoid_mean" not in report_text
    assert "prot_spearman_epistemic_tm_err_mean" not in report_text
    assert "Headline Calibration Metrics" in report_plain
    assert "Binned Error vs. Uncertainty (Deciles)" in report_plain
    assert (
        "Within-chain ρ (local epistemic vs 1 − Hard lDDT-Cα / Cα error)"
        in report_plain
    )
    assert "Within-chain median ρ [IQR]" in report_plain
    assert "n pos / n neg" in report_plain
    residue_sel = next(
        table
        for title, table in tables_with_titles(report_text)
        if title.startswith(
            "Selective Prediction & AUROC — Residue 1 − Hard lDDT-Cα")
    )
    residue_labels = table_first_column(residue_sel)
    assert "Random" in residue_labels and "Oracle" in residue_labels
    assert "Secondary Error Targets" in report_plain
    assert "Additional AUROC Thresholds" in report_plain
    assert "Raw Data Files" in report_plain
    assert 'href="calibration_per_protein.csv"' in report_text
    assert 'href="calibration_summary.json"' in report_text
    assert 'href="m_ablation.csv"' in report_text
    assert "Full Per-Protein Calibration Table" not in report_plain
    assert "Pooled Residue Correlations (Full)" not in report_plain
    assert "Residue Selective Prediction (All Risk Blocks)" not in report_plain
    assert "Binned Error vs. Uncertainty (Deciles) — Raw Table" not in report_plain
    aux = find_aux_details(report_text)
    assert aux.count("<table") == 3
    assert max(table_row_counts(report_text)) < 174
    glossary = find_glossary(report_text)
    count = glossary_summary_count(glossary)
    assert count is not None and 0 < count < 146
    assert glossary_groups_nonempty(glossary)
    assert not unused_glossary_terms(report_text)
    assert 'class="tip"' in report_text and "glossary-group" in report_text
    assert (out / "plotly.min.js").exists()


def test_calibration_separates_epistemic_and_aleatoric(tmp_path: Path) -> None:
    archives = _make_archives(tmp_path, m=4, k=3, n=6, seed=5)
    out = tmp_path / "cal"
    run_calibration(
        archives, out, m_ablation=[2, 4], m_repeats=1, n_boot=10, seed=1,
        examples=2, plotly_js="directory")
    summary = json.loads((out / "calibration_summary.json").read_text())
    block = summary["pooled_residue"]
    epi = block["local_epistemic"]["res_err_ca_angstrom"]["spearman"]
    ale = block["local_aleatoric"]["res_err_ca_angstrom"]["spearman"]
    assert np.isfinite(epi) and np.isfinite(ale)
    assert epi > ale
    for row in summary["ablation"]:
        for key, value in row.items():
            if key == "M_s":
                continue
            assert value is None or np.isfinite(value), key
