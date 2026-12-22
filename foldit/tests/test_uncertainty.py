"""Tests for uncertainty decomposition, ensemble analysis, and plotting."""

from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from foldit.ensemble import analyze, run_checkpoints
from foldit.uncertainty import decompose_uncertainty
from foldit.visualize import uncertainty_figure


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


def test_uncertainty_figure_prefers_unbiased_and_falls_back() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 2, 4, 3))
    scores = decompose_uncertainty(x)
    xyz = x[0, 0]
    indices = np.arange(4)
    fig = uncertainty_figure(xyz, indices, scores, title="uncertainty")
    assert "Unbiased" in fig.layout.title.text
    assert "uncertainty" in fig.layout.title.text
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
    assert "Unbiased" in markers[0].marker.colorbar.title.text
    plugin = {
        key: value
        for key, value in scores.items()
        if not key.endswith("_unbiased")
    }
    fallback = uncertainty_figure(xyz, indices, plugin)
    assert "Plug-in" in fallback.layout.title.text
    fallback_markers = [
        trace
        for trace in fallback.data
        if trace.type == "scatter3d" and trace.mode == "markers"
    ]
    np.testing.assert_allclose(
        fallback_markers[0].marker.color, scores["local_within"]
    )
    profile = [
        trace for trace in fig.data
        if trace.type == "scatter" and "Local" in str(trace.name)
    ]
    assert len(profile) == 3
    assert "Unbiased" in profile[0].name


def test_uncertainty_figure_handles_offset_and_gapped_indices() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(2, 2, 5, 3))
    scores = decompose_uncertainty(x)
    xyz = x[0, 0]
    offset = uncertainty_figure(xyz, np.arange(1, 6), scores)
    offset_lines = [
        trace for trace in offset.data
        if trace.type == "scatter3d" and trace.mode == "lines"
    ]
    assert len(offset_lines) == 2
    for trace in offset_lines:
        np.testing.assert_allclose(trace.x, xyz[:, 0])
    gapped = uncertainty_figure(xyz, np.array([1, 2, 3, 5, 6]), scores)
    gapped_lines = [
        trace for trace in gapped.data
        if trace.type == "scatter3d" and trace.mode == "lines"
    ]
    assert len(gapped_lines) == 4
    for trace in gapped_lines[0::2]:
        np.testing.assert_allclose(trace.x, xyz[:3, 0])
    for trace in gapped_lines[1::2]:
        np.testing.assert_allclose(trace.x, xyz[3:, 0])


def test_uncertainty_figure_skips_nonfinite_local_scores() -> None:
    x = np.zeros((2, 2, 3, 3))
    x[:, :, 1, 0] = [[1, 3], [3, 5]]
    x[:, :, 2, 0] = 100.0
    scores = decompose_uncertainty(x)
    assert np.isnan(scores["local_within_unbiased"][2])
    fig = uncertainty_figure(x[0, 0], np.arange(3), scores)
    markers = [
        trace
        for trace in fig.data
        if trace.type == "scatter3d" and trace.mode == "markers"
    ]
    assert len(markers) == 2
    for marker_trace in markers:
        assert list(marker_trace.x) == [0.0, 1.0]
        assert np.isfinite(
            np.asarray(marker_trace.marker.color, dtype=float)
        ).all()
    np.testing.assert_allclose(
        markers[0].marker.color,
        scores["local_within_unbiased"][:2],
    )
    all_isolated = decompose_uncertainty(x, cutoff=0.5)
    empty_fig = uncertainty_figure(x[0, 0], np.arange(3), all_isolated)
    empty_markers = [
        trace
        for trace in empty_fig.data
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
    assert "Unbiased" in html_files[0].read_text(errors="ignore")
    assert "<table" in html_files[0].read_text(errors="ignore")
    assert (tmp_path / "ensemble_report.html").exists()
    assert (tmp_path / "ensemble_summary.json").exists()
    assert (tmp_path / "ensemble_per_protein.csv").exists()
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
    summary = json.loads((out / "ensemble_summary.json").read_text())
    assert summary["has_ground_truth"] is False
    assert summary["consensus"] is None
    assert summary["M"] == 2 and summary["K"] == 3 and summary["N"] == 2
