"""Tests for the calibration module and the fast M-scaling ablation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from foldit.calibration import (
    CalibrationDataset,
    ProteinCalibrationRecord,
    _make_subsets,
    run_calibration,
)
from foldit.metrics import (
    cv_scale_calibrated_nll,
    pairwise_distance_gaussian_nll,
)
from foldit.reporting import _scatter_figure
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


def test_pairwise_distance_gaussian_nll_formula_and_floor() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 3))
    true = np.linalg.norm(x[:, None] - x[None], axis=-1)
    mu = true + 0.2
    var = np.full((8, 8), 0.5)
    mask = np.triu(np.ones((8, 8), dtype=bool), k=1)
    out = pairwise_distance_gaussian_nll(
        mu, var, true, mask, var_floor=1e-2)
    err = true[mask] - mu[mask]
    scaled = 0.5 + 1e-2
    expected = 0.5 * float(np.mean(
        np.log(2.0 * np.pi * scaled) + err**2 / scaled))
    assert np.isclose(out["nll"], expected)
    assert out["n_pairs"] == int(mask.sum())
    assert np.isclose(out["rmse_dist_angstrom"], 0.2)
    assert 0.0 <= out["pi95_coverage"] <= 1.0
    cover = float(np.mean(np.abs(err) <= 1.959964 * np.sqrt(scaled)))
    assert np.isclose(out["pi95_coverage"], cover)
    assert np.isclose(out["rms_z"], np.sqrt(np.mean(err**2 / scaled)))
    zero = pairwise_distance_gaussian_nll(
        mu, np.zeros_like(var), true, mask, var_floor=1e-2)
    assert np.isfinite(zero["nll"]) and np.isfinite(zero["rms_z"])
    empty = pairwise_distance_gaussian_nll(
        mu, var, true, np.zeros_like(mask), var_floor=1e-2)
    assert empty["n_pairs"] == 0 and np.isnan(empty["nll"])


def test_cv_scale_calibrated_nll_recovers_underdispersion() -> None:
    rng = np.random.default_rng(11)
    per_sq = []
    per_var = []
    for _ in range(12):
        var = rng.uniform(0.05, 1.0, size=400)
        per_sq.append(4.0 * var * rng.chisquare(1, size=400))
        per_var.append(var)
    out = cv_scale_calibrated_nll(
        per_sq, per_var, var_floor=1e-2, n_folds=5, seed=3)
    assert 3.0 < out["alpha_mean"] < 5.0
    assert out["alpha_std"] >= 0.0
    assert 0.85 < out["cal_pi95_coverage"] < 1.0
    assert 0.7 < out["cal_rms_z"] < 1.3
    repeat = cv_scale_calibrated_nll(
        per_sq, per_var, var_floor=1e-2, n_folds=5, seed=3)
    assert repeat == out
    single = cv_scale_calibrated_nll(
        [np.ones(4)], [np.ones(4)], n_folds=5, seed=0)
    assert single["n_proteins"] == 1.0 and np.isfinite(single["cal_nll"])
    with pytest.raises(ValueError):
        cv_scale_calibrated_nll([np.ones(3)], [np.ones(4)])


def test_calibration_report_nll_and_baseline_section(
    tmp_path: Path,
) -> None:
    archives = _make_archives(tmp_path, m=3, k=3, n=6, seed=4)
    out = tmp_path / "cal_nll"
    report = run_calibration(
        archives, out, cutoff=15.0, m_ablation=[2, 3], m_repeats=1,
        n_boot=10, seed=0, examples=2, plotly_js="directory")
    summary = json.loads((out / "calibration_summary.json").read_text())
    nll = summary["pairwise_nll"]
    assert nll["var_floor"] == 1e-2
    assert set(nll["regions"]) == {"global", "local"}
    for region in ("global", "local"):
        block = nll["regions"][region]
        for model_name in (
            "single_model_aleatoric",
            "single_model_aleatoric_model_00",
            "ensemble_aleatoric_only",
            "ensemble_total_unbiased",
            "ensemble_total_plugin",
            "homoscedastic_baseline",
        ):
            item = block[model_name]
            for key in (
                "nll", "nll_ci", "median_nll", "rms_z",
                "pi95_coverage", "cal_nll", "alpha_mean", "alpha_std",
            ):
                assert key in item
            assert np.isfinite(item["nll"])
            assert len(item["nll_ci"]) == 2
        assert set(block["floor_sensitivity"]) == {
            "0.0001", "0.01", "0.1"}
    baseline = summary["single_model_baseline"]
    assert baseline["n_models"] == 3
    assert len(baseline["per_model"]) == 3
    assert baseline["model_00"]["model"] == "model_00"
    for predictor in baseline["predictors"]:
        agg = baseline["aggregate"]["proteins"][predictor]
        for key in (
            "spearman_vs_tm_err", "spearman_vs_lddt_err", "aurc_tm",
            "e_aurc_tm", "retained_tm_80", "auroc_tm50",
            "auroc_lddt60",
        ):
            assert key in agg
    for predictor in baseline["residue_predictors"]:
        agg = baseline["aggregate"]["residues"][predictor]
        assert "spearman_lddt" in agg and "auroc_lddt60" in agg
    assert "nll_global" in baseline["aggregate"]
    assert "nll_local" in baseline["aggregate"]
    text = report.read_text(errors="ignore")
    plain = re.sub(r"<[^>]+>", "", text)
    assert "Probabilistic Calibration (NLL)" in plain
    assert "Single-Model Baseline" in plain
    assert "Pairwise-Distance Gaussian NLL" in plain
    assert "Variance-Floor Sensitivity" in plain
    assert "Single-Model Spread Baseline (Baseline 1)" in plain
    assert "Single-Model NLL" in plain
    assert "PI Coverage (Baseline 1)" in plain
    assert max(table_row_counts(text)) < 174
    assert not unused_glossary_terms(text)


def test_scatter_log_axis_zero_guard() -> None:
    fig = _scatter_figure(
        [0.0, 0.0, 1.0], [0.0, 1.0, 2.0],
        xaxis_title="x", yaxis_title="y", log_x=True, diagonal=True)
    assert fig.layout.xaxis.type == "log"
    fig_zero = _scatter_figure(
        [0.0, 0.0], [0.0, 0.0],
        xaxis_title="x", yaxis_title="y", log_x=True, log_y=True,
        diagonal=True)
    assert fig_zero.layout.annotations
