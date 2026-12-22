"""Tests for uncertainty decomposition, ensemble analysis, and plotting."""

from __future__ import annotations

import argparse
import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from foldit.ensemble import analyze, run_checkpoints
from foldit.uncertainty import decompose_uncertainty
from foldit.visualize import (
    uncertainty_backbone_figure,
    uncertainty_matrix_figure,
    uncertainty_profile_figure,
    write_uncertainty_html,
)
from report_helpers import (
    find_glossary,
    glossary_groups_nonempty,
    glossary_summary_count,
    headline_aux_labels,
    table_row_counts,
    unused_glossary_terms,
)


def _random_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    matrix *= np.sign(np.diag(upper))
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] *= -1
    return matrix


def test_components_and_self_pair_exclusion() -> None:
    x = np.zeros((2, 2, 3, 3))
    x[:, :, 1, 0] = [[1, 3], [3, 5]]
    x[:, :, 2, 0] = 100.0
    scores = decompose_uncertainty(x)
    assert scores["within"][0, 1] == 1
    assert scores["between"][0, 1] == 1
    assert scores["local_total"][0] == 2
    assert scores["neighbor_count"].tolist() == [1, 1, 0]
    assert np.isnan(scores["local_total"][2])
    np.testing.assert_array_equal(
        scores["total"], scores["within"] + scores["between"]
    )


def test_isolated_residue_nan_and_large_cutoff() -> None:
    x = np.zeros((2, 2, 3, 3))
    x[:, :, 1, 0] = [[1, 3], [3, 5]]
    x[:, :, 2, 0] = 100.0
    scores = decompose_uncertainty(x, cutoff=15.0)
    assert scores["neighbor_count"].tolist() == [1, 1, 0]
    assert np.isfinite(scores["local_total"][:2]).all()
    assert np.isnan(scores["local_total"][2])
    assert np.isnan(scores["local_within_unbiased"][2])
    all_near = decompose_uncertainty(x, cutoff=1000.0)
    assert all_near["neighbor_count"].tolist() == [2, 2, 2]
    assert np.isfinite(all_near["local_total"]).all()


def test_total_variance_and_se3_invariance() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(3, 5, 6, 3))
    d = np.linalg.norm(x[:, :, :, None] - x[:, :, None, :], axis=-1)
    scores = decompose_uncertainty(x)
    np.testing.assert_allclose(scores["total"], d.var(axis=(0, 1)))
    np.testing.assert_array_equal(
        scores["total"], scores["within"] + scores["between"]
    )
    moved = x.copy()
    for model in range(x.shape[0]):
        rotation = _random_rotation(100 + model)
        translation = rng.normal(size=3) * 10.0
        moved[model] = x[model] @ rotation.T + translation
    moved_scores = decompose_uncertainty(moved)
    for key, value in scores.items():
        np.testing.assert_allclose(moved_scores[key], value, atol=1e-8)


def test_finite_k_unbiased_removes_aleatoric_leakage() -> None:
    rng = np.random.default_rng(0)
    models, samples, residues = 300, 5, 8
    base = rng.normal(scale=4.0, size=(residues, 3))
    base[:, 0] = np.linspace(-10.0, 10.0, residues)
    x = base[None, None] + rng.normal(
        scale=0.8, size=(models, samples, residues, 3)
    )
    scores = decompose_uncertainty(x)
    off_diagonal = ~np.eye(residues, dtype=bool)
    within = scores["within"][off_diagonal].mean()
    between = scores["between"][off_diagonal].mean()
    within_unbiased = scores["within_unbiased"][off_diagonal].mean()
    between_unbiased = scores["between_unbiased"][off_diagonal].mean()
    assert within > 0.0
    assert between > 0.0
    assert 0.5 * within / samples < between < 2.0 * within / samples
    assert between_unbiased < 0.25 * between
    assert abs(between_unbiased) < 0.25 * within_unbiased / samples


def test_finite_k_unbiased_recovers_ground_truth_variances() -> None:
    rng = np.random.default_rng(1)
    models, samples = 4000, 5
    sigma_a, sigma_b, separation = 1.0, 2.0, 100.0
    offsets = rng.normal(scale=sigma_b, size=(models, 1, 1))
    noise = rng.normal(scale=sigma_a, size=(models, samples, 1))
    x = np.zeros((models, samples, 2, 3))
    x[:, :, 1, 0] = separation + offsets[:, :, 0] + noise[:, :, 0]
    scores = decompose_uncertainty(x)
    assert scores["within_unbiased"][0, 1] == pytest.approx(
        sigma_a**2, rel=0.15
    )
    assert scores["between_unbiased"][0, 1] == pytest.approx(
        sigma_b**2, rel=0.2
    )
    np.testing.assert_allclose(
        scores["total_unbiased"][0, 1],
        scores["within_unbiased"][0, 1]
        + scores["between_unbiased"][0, 1],
    )


@pytest.mark.parametrize("shape", [(1, 5, 4, 3), (5, 1, 4, 3)])
def test_small_m_or_k_returns_nan_unbiased_fields(shape: tuple[int, ...]) -> None:
    x = np.random.default_rng(2).normal(size=shape)
    scores = decompose_uncertainty(x)
    for key in (
        "within",
        "between",
        "total",
        "local_within",
        "local_between",
        "local_total",
    ):
        assert np.isfinite(scores[key]).all()
    for key in ("within_unbiased", "between_unbiased", "total_unbiased"):
        assert scores[key].shape == (4, 4)
        assert np.isnan(scores[key]).all()
    for key in (
        "local_within_unbiased",
        "local_between_unbiased",
        "local_total_unbiased",
    ):
        assert scores[key].shape == (4,)
        assert np.isnan(scores[key]).all()


def test_uncertainty_backbone_prefers_unbiased_and_falls_back() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 2, 4, 3))
    scores = decompose_uncertainty(x)
    xyz = x[0, 0]
    indices = np.arange(4)
    fig = uncertainty_backbone_figure(
        xyz, indices, scores, title="uncertainty")
    assert fig.layout.height == 520
    texts = [a.text for a in fig.layout.annotations]
    assert any("Unbiased" in text for text in texts)
    markers = [
        trace
        for trace in fig.data
        if trace.type == "scatter3d" and trace.mode == "markers"
    ]
    assert len(markers) == 2
    np.testing.assert_allclose(
        markers[0].marker.color, scores["local_within_unbiased"]
    )
    np.testing.assert_allclose(
        markers[1].marker.color, scores["local_between_unbiased"]
    )
    assert "Unbiased" in markers[1].marker.colorbar.title.text
    assert markers[0].marker.showscale is False
    assert markers[1].marker.showscale is True
    assert len(set(np.round(markers[1].marker.size, 4))) > 1
    assert np.isclose(
        markers[0].marker.cmax, markers[1].marker.cmax)
    plugin = {
        key: value
        for key, value in scores.items()
        if not key.endswith("_unbiased")
    }
    fallback = uncertainty_backbone_figure(xyz, indices, plugin)
    fallback_markers = [
        trace
        for trace in fallback.data
        if trace.type == "scatter3d" and trace.mode == "markers"
    ]
    np.testing.assert_allclose(
        fallback_markers[0].marker.color, scores["local_within"]
    )
    assert "Plug-in" in fallback_markers[1].marker.colorbar.title.text


def test_uncertainty_matrix_and_profile_figures() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(2, 2, 5, 3))
    scores = decompose_uncertainty(x)
    indices = np.arange(5)
    matrix_fig = uncertainty_matrix_figure(scores, indices)
    assert matrix_fig.layout.height == 470
    heatmaps = [t for t in matrix_fig.data if t.type == "heatmap"]
    assert len(heatmaps) == 2
    assert all(t.showlegend is False for t in heatmaps)
    assert heatmaps[0].showscale is False
    assert heatmaps[1].showscale is True
    assert not any(t.type == "scatter3d" for t in matrix_fig.data)
    profile_fig = uncertainty_profile_figure(indices, scores)
    assert profile_fig.layout.height == 350
    scatter = [t for t in profile_fig.data if t.type == "scatter"]
    assert len(scatter) == 3
    assert all("Unbiased" in str(t.name) for t in scatter)
    assert profile_fig.layout.legend.y == 1.02


def test_write_uncertainty_html_split_cards(tmp_path) -> None:
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2, 2, 4, 3))
    scores = decompose_uncertainty(x)
    path = write_uncertainty_html(
        tmp_path / "u.html", x[0, 0], np.arange(4), scores,
        title="3i35-1 · Chain A (L = 4)",
        subtitle="Ensemble UQ · M=2, K=2 · Unbiased estimator",
        metrics={"id": "3i35-1.pickle", "chain": "A", "length": 4},
        member_medoids=x[:, 0], all_draws=x.reshape(-1, 4, 3),
        ens_medoid_index=0, plotly_js="directory")
    text = path.read_text(errors="ignore")
    plain = re.sub(r"<[^>]+>", "", text)
    assert "max-width: 1240px" in text
    assert '<details class="aux"' in text
    assert "Ensemble Structure Spread" in plain
    assert "Residue Index" in plain
    assert "3D Local Variance Backbones" in plain
    assert "Pairwise Distance Variance Matrices" in plain
    assert "Per-Residue Uncertainty Profile" in plain
    assert "Headline Summary" in plain
    assert "Additional Metrics (not shown above)" in plain
    assert 'class="tip"' in text
    assert 'id="glossary"' not in text
    assert 'href="../ensemble_report.html#glossary"' in text
    headline_labels, aux_labels = headline_aux_labels(text)
    assert headline_labels and aux_labels
    assert not (set(headline_labels) & set(aux_labels))
    assert text.count("Plotly.newPlot") == 4
    assert '<h1>3i35-1 · Chain A (L = 4)</h1>' in text
    assert '<p class="sub">Ensemble UQ' in text
    assert "plotly.min.js" in text


def test_uncertainty_backbone_handles_offsets_and_nonfinite() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2, 2, 5, 3))
    scores = decompose_uncertainty(x)
    xyz = x[0, 0]
    offset = uncertainty_backbone_figure(
        xyz, np.arange(1, 6), scores)
    lines = [
        trace for trace in offset.data
        if trace.type == "scatter3d" and trace.mode == "lines"
    ]
    assert lines
    for trace in lines:
        np.testing.assert_allclose(trace.x, xyz[:, 0])
    z = np.zeros((2, 2, 3, 3))
    z[:, :, 1, 0] = [[1, 3], [3, 5]]
    z[:, :, 2, 0] = 100.0
    z_scores = decompose_uncertainty(z)
    assert np.isnan(z_scores["local_within_unbiased"][2])
    fig = uncertainty_backbone_figure(z[0, 0], np.arange(3), z_scores)
    markers = [
        trace for trace in fig.data
        if trace.type == "scatter3d" and trace.mode == "markers"
    ]
    assert len(markers) == 2
    for marker_trace in markers:
        assert list(marker_trace.x) == [0.0, 1.0]
        assert np.isfinite(
            np.asarray(marker_trace.marker.color, dtype=float)
        ).all()
    all_isolated = decompose_uncertainty(z, cutoff=0.5)
    empty = uncertainty_backbone_figure(
        z[0, 0], np.arange(3), all_isolated)
    empty_markers = [
        trace for trace in empty.data
        if trace.type == "scatter3d" and trace.mode == "markers"
    ]
    assert len(empty_markers) == 2
    assert list(empty_markers[0].x) == []


def test_analyze_archives(tmp_path) -> None:
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    x = np.zeros((2, 2, 3, 3))
    x[:, :, 1, 0] = [[2, 4], [6, 8]]
    x[:, :, 2] = np.nan
    mask = np.array([[1, 1, 0]] * 2)
    np.savez(
        paths[0],
        ids=["p", "p"],
        chains=["A", "B"],
        coords=x,
        valid=mask,
        true=x[:, 0],
    )
    np.savez(
        paths[1],
        ids=["p", "p"],
        chains=["B", "A"],
        coords=x[::-1],
        valid=mask,
        true=x[::-1, 0],
    )
    analyze(paths, tmp_path, plots=1)
    with np.load(tmp_path / "protein_0000.npz") as result:
        np.testing.assert_allclose(result["between"], 0)
        assert result["within"].shape == (2, 2)
        assert "within_unbiased" in result
        assert "between_unbiased" in result
    html_files = list((tmp_path / "proteins").glob("*.html"))
    assert len(html_files) == 1
    page_text = html_files[0].read_text(errors="ignore")
    assert "Unbiased" in page_text
    assert "<table" in page_text
    assert "Additional Metrics (not shown above)" in re.sub(
        r"<[^>]+>", "", page_text)
    assert 'id="glossary"' not in page_text
    assert 'href="../ensemble_report.html#glossary"' in page_text
    headline_labels, aux_labels = headline_aux_labels(page_text)
    assert headline_labels and aux_labels
    assert not (set(headline_labels) & set(aux_labels))
    assert (tmp_path / "ensemble_report.html").exists()
    assert (tmp_path / "ensemble_summary.json").exists()
    assert (tmp_path / "ensemble_per_protein.csv").exists()
    report_text = (tmp_path / "ensemble_report.html").read_text(
        errors="ignore")
    report_plain = re.sub(r"<[^>]+>", "", report_text)
    assert "Raw Data Files" in report_plain
    assert "Full Per-Protein UQ Table" not in report_plain
    assert 'href="ensemble_per_protein.csv"' in report_text
    assert 'href="ensemble_summary.json"' in report_text
    assert max(table_row_counts(report_text)) < 174
    glossary = find_glossary(report_text)
    count = glossary_summary_count(glossary)
    assert count is not None and 0 < count < 146
    assert glossary_groups_nonempty(glossary)
    assert not unused_glossary_terms(report_text)
    np.savez(
        paths[1],
        ids=["p", "p"],
        chains=["A", "C"],
        coords=x,
        valid=mask,
        true=x[:, 0],
    )
    with pytest.raises(ValueError, match="Chain IDs"):
        analyze(paths, tmp_path, plots=1)


def test_analyze_rejects_mismatched_k(tmp_path) -> None:
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    mask = np.ones((1, 3), dtype=np.uint8)
    true = np.zeros((1, 3, 3))
    coords_a = np.zeros((1, 2, 3, 3))
    coords_b = np.zeros((1, 3, 3, 3))
    np.savez(
        paths[0],
        ids=["p"],
        chains=["A"],
        coords=coords_a,
        valid=mask,
        true=true,
    )
    np.savez(
        paths[1],
        ids=["p"],
        chains=["A"],
        coords=coords_b,
        valid=mask,
        true=true,
    )
    with pytest.raises(ValueError) as info:
        analyze(paths, tmp_path)
    message = str(info.value)
    assert "Shape mismatch" in message
    assert str(paths[1]) in message
    assert "chain 'A'" in message


def test_run_checkpoints_restores_rng_states(tmp_path, monkeypatch) -> None:
    import torch

    from foldit import config as config_module
    from foldit import evaluate as evaluate_module

    cfg = SimpleNamespace(data=SimpleNamespace(val_split="valid"))
    monkeypatch.setattr(config_module, "load_config", lambda _: cfg)
    calls = []

    def fake_evaluate(*args, **kwargs) -> None:
        calls.append(kwargs["checkpoint_path"])
        np.random.random(4)
        torch.rand(4)

    monkeypatch.setattr(evaluate_module, "evaluate", fake_evaluate)
    np.random.seed(123)
    torch.manual_seed(456)
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    args = argparse.Namespace(
        config=None,
        checkpoints=[tmp_path / "a.pt", tmp_path / "b.pt"],
        out=tmp_path / "out",
        seed=7,
        num_samples=2,
        max_proteins=1,
    )
    paths = run_checkpoints(args)
    assert [path.name for path in paths] == ["samples.npz", "samples.npz"]
    assert len(calls) == 2
    restored_np = np.random.get_state()
    assert restored_np[0] == np_state[0]
    assert np.array_equal(restored_np[1], np_state[1])
    assert restored_np[2:] == np_state[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_analyze_writes_unbiased_npz_and_plotly_only(
    tmp_path, monkeypatch
) -> None:
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    rng = np.random.default_rng(3)
    coords = rng.normal(size=(1, 3, 4, 3))
    mask = np.ones((1, 4), dtype=np.uint8)
    true = coords[:, 0]
    for path in paths:
        np.savez(
            path,
            ids=["p"],
            chains=["A"],
            coords=coords,
            valid=mask,
            true=true,
        )

    blocked_backend = "mat" + "plotlib"

    class _BlockBackend:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == blocked_backend or fullname.startswith(
                blocked_backend + "."
            ):
                raise AssertionError("blocked plotting backend was imported")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BlockBackend(), *sys.meta_path])
    analyze(paths, tmp_path, plots=1)
    npz_path = tmp_path / "protein_0000.npz"
    html_files = sorted((tmp_path / "proteins").glob("*.html"))
    assert npz_path.exists()
    assert html_files
    html_text = html_files[0].read_text(errors="ignore").lower()
    assert "plotly" in html_text
    assert "<table" in html_text
    with np.load(npz_path) as result:
        for key in (
            "within_unbiased",
            "between_unbiased",
            "total_unbiased",
            "local_within_unbiased",
            "local_between_unbiased",
            "local_total_unbiased",
        ):
            assert key in result.files
            assert result[key].shape in ((4, 4), (4,))
    assert not (tmp_path / "protein_0000.png").exists()
    assert list((tmp_path / "proteins").glob("*.html"))
    report = (tmp_path / "ensemble_report.html").read_text(errors="ignore")
    assert "Unbiased" in report
    assert "Plug-in" in report


@pytest.mark.parametrize("mode", ["missing", "all_nan"])
def test_analyze_ground_truth_free(tmp_path, mode) -> None:
    paths = [tmp_path / "a.npz", tmp_path / "b.npz"]
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(2, 3, 4, 3))
    mask = np.ones((2, 4), dtype=np.uint8)
    for path in paths:
        payload = {
            "ids": ["p", "q"],
            "chains": ["A", "B"],
            "lengths": np.array([4, 4]),
            "coords": coords,
            "valid": mask,
        }
        if mode == "all_nan":
            payload["true"] = np.full((2, 4, 3), np.nan)
        np.savez(path, **payload)
    out = tmp_path / "out"
    analyze(paths, out, plots=2)
    assert (out / "ensemble_summary.json").exists()
    assert (out / "ensemble_per_protein.csv").exists()
    assert (out / "ensemble_report.html").exists()
    html = list((out / "proteins").glob("*.html"))
    assert html
    for path in html:
        text = path.read_text(errors="ignore")
        assert "<table" in text
        assert "Unbiased" in text
        assert 'id="glossary"' not in text
        assert 'href="../ensemble_report.html#glossary"' in text
    summary = json.loads((out / "ensemble_summary.json").read_text())
    assert summary["has_ground_truth"] is False
    assert summary["consensus"] is None
    assert summary["M"] == 2 and summary["K"] == 3 and summary["N"] == 2
    report_text = (out / "ensemble_report.html").read_text(errors="ignore")
    assert "max-width: 1240px" in report_text
    assert '<details class="aux"' in report_text
    assert "Raw Data Files" in re.sub(r"<[^>]+>", "", report_text)
    assert 'href="ensemble_per_protein.csv"' in report_text
    assert 'href="ensemble_summary.json"' in report_text


def test_analyze_report_only_reuses_source_npz(tmp_path) -> None:
    source = tmp_path / "run"
    base_rng = np.random.default_rng(0)
    true = base_rng.normal(size=(1, 4, 3))
    for model in range(2):
        folder = source / f"model_{model:02d}"
        folder.mkdir(parents=True)
        rng = np.random.default_rng(model + 1)
        coords = true[:, None] + 0.1 * rng.normal(size=(1, 3, 4, 3))
        mask = np.ones((1, 4), dtype=np.uint8)
        np.savez(
            folder / "samples.npz",
            ids=["p"],
            chains=["A"],
            coords=coords,
            valid=mask,
            true=true,
        )
    rng = np.random.default_rng(9)
    coords = rng.normal(size=(3, 4, 3))
    scores = decompose_uncertainty(coords[None])
    np.savez(
        source / "protein_0000.npz",
        file_id="p",
        chain="A",
        residue_index=np.arange(4),
        cutoff=15.0,
        example=coords[0],
        **scores,
    )
    out = tmp_path / "ensemble_report"
    analyze(
        [source / "model_00" / "samples.npz",
         source / "model_01" / "samples.npz"],
        out, plots=1, report_only=True)
    assert (source / "protein_0000.npz").exists()
    assert not (out / "protein_0000.npz").exists()
    assert (out / "ensemble_report.html").exists()
    pages = list((out / "proteins").glob("*.html"))
    assert pages
    text = pages[0].read_text(errors="ignore")
    assert "Unbiased" in text
    assert "<details" in text
