"""Tests for hard lDDT, AUROC, risk-coverage, bootstrap and schema helpers."""

from __future__ import annotations

import numpy as np
import pytest

from foldit.metrics import (
    aligned_residue_errors,
    auroc,
    bootstrap_ci,
    per_residue_lddt_hard,
    risk_coverage_curve,
)
from foldit.schema import load_samples_archive, normalize_metrics


def _line_protein(length: int) -> np.ndarray:
    coords = np.zeros((length, 3), dtype=np.float64)
    coords[:, 0] = 3.0 * np.arange(length)
    return coords


def test_per_residue_lddt_hard_exact_values() -> None:
    true = _line_protein(3)
    pred = true.copy()
    pred[0] = np.array([0.0, 0.0, 3.0])
    scores = per_residue_lddt_hard(pred, true, np.ones(3))
    # pair (0,1): d_pred sqrt(18) -> delta 1.243 -> 2/4 thresholds -> 0.5
    # pair (0,2): d_pred sqrt(45) -> delta 0.708 -> 3/4 thresholds -> 0.75
    np.testing.assert_allclose(scores[0], 0.625, atol=1e-9)
    np.testing.assert_allclose(scores[1], 0.75, atol=1e-9)
    np.testing.assert_allclose(scores[2], 0.875, atol=1e-9)
    exact = per_residue_lddt_hard(true, true, np.ones(3))
    np.testing.assert_allclose(exact, 1.0)


def test_per_residue_lddt_hard_strict_threshold_boundary() -> None:
    true = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    pred = np.array([[0.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    scores = per_residue_lddt_hard(pred, true, np.ones(2))
    np.testing.assert_allclose(scores, 0.75)


def test_per_residue_lddt_hard_strict_cutoff_and_isolation() -> None:
    true = np.array([[0.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
    scores = per_residue_lddt_hard(true, true, np.ones(2))
    assert np.isnan(scores).all()
    wider = per_residue_lddt_hard(
        true, true, np.ones(2), cutoff=15.0001)
    np.testing.assert_allclose(wider, 1.0)
    single = per_residue_lddt_hard(true[:1], true[:1], np.ones(1))
    assert np.isnan(single).all()


def test_per_residue_lddt_hard_invalid_and_self_pairs() -> None:
    true = _line_protein(3)
    valid = np.array([1.0, 0.0, 1.0])
    scores = per_residue_lddt_hard(true, true, valid)
    np.testing.assert_allclose(scores[[0, 2]], 1.0)
    assert np.isnan(scores[1])


def test_per_residue_lddt_hard_symmetries_and_vectorisation() -> None:
    rng = np.random.default_rng(0)
    true = _line_protein(6) + rng.normal(scale=0.2, size=(6, 3))
    batch = true[None, None] + rng.normal(scale=0.1, size=(2, 3, 6, 3))
    valid = np.ones(6)
    base = per_residue_lddt_hard(batch, true, valid)
    assert base.shape == (2, 3, 6)
    looped = np.stack([
        np.stack([
            per_residue_lddt_hard(batch[m, k], true, valid)
            for k in range(3)
        ])
        for m in range(2)
    ])
    np.testing.assert_allclose(base, looped, atol=1e-12)

    matrix, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    matrix *= np.sign(np.diag(upper))
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] *= -1
    rotation = matrix
    shift = rng.normal(size=3) * 10.0
    moved_batch = batch @ rotation.T + shift
    moved_true = true @ rotation.T + shift
    np.testing.assert_allclose(
        per_residue_lddt_hard(moved_batch, moved_true, valid), base,
        atol=1e-9)
    mirror_batch = batch * np.array([-1.0, 1.0, 1.0])
    mirror_true = true * np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        per_residue_lddt_hard(mirror_batch, mirror_true, valid), base,
        atol=1e-9)


def test_per_residue_lddt_hard_shape_errors() -> None:
    true = _line_protein(3)
    with pytest.raises(ValueError):
        per_residue_lddt_hard(np.zeros((4, 2)), true, np.ones(3))
    with pytest.raises(ValueError):
        per_residue_lddt_hard(true, np.zeros((2, 3)), np.ones(3))
    with pytest.raises(ValueError):
        per_residue_lddt_hard(true, true, np.ones(4))


def test_auroc_perfect_inverted_ties_and_nan() -> None:
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), [0, 0, 1, 1]) == 1.0
    assert auroc(np.array([0.1, 0.2, 0.9, 0.8]), [1, 1, 0, 0]) == 0.0
    assert auroc(np.array([1.0, 1.0, 1.0, 1.0]), [0, 0, 1, 1]) == 0.5
    tied = auroc(np.array([0.5, 0.5, 0.9, 0.1]), [0, 1, 1, 0])
    assert tied == pytest.approx(0.875)
    with_nan = auroc(np.array([np.nan, 0.1, 0.9]), [1, 0, 1])
    assert with_nan == 1.0
    assert np.isnan(auroc(np.array([0.1, 0.2]), [1, 1]))
    with pytest.raises(ValueError):
        auroc(np.array([0.1, 0.2]), [1])


def test_risk_coverage_curve_exact_values() -> None:
    curve = risk_coverage_curve(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.1, 0.2, 0.3, 0.4]))
    np.testing.assert_allclose(
        curve["selective_risk"], [0.1, 0.15, 0.2, 0.25])
    np.testing.assert_allclose(curve["oracle_risk"],
                               [0.1, 0.15, 0.2, 0.25])
    assert curve["aurc"] == pytest.approx(0.175)
    assert curve["e_aurc"] == pytest.approx(0.0)
    assert curve["random_aurc"] == pytest.approx(0.25)
    assert curve["risk_at_coverage"]["50%"] == pytest.approx(0.15)
    assert curve["risk_at_coverage"]["100%"] == pytest.approx(0.25)
    np.testing.assert_allclose(curve["coverage"], [0.25, 0.5, 0.75, 1.0])


def test_risk_coverage_curve_ties_inverted_and_nan() -> None:
    tied = risk_coverage_curve(
        np.array([1.0, 1.0, 2.0, 2.0]), np.array([0.0, 1.0, 0.5, 0.5]))
    np.testing.assert_allclose(tied["selective_risk"], [0.5, 0.5, 0.5, 0.5])
    inverted = risk_coverage_curve(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.4, 0.3, 0.2, 0.1]))
    assert inverted["e_aurc"] > 0.0
    assert inverted["aurc"] > inverted["oracle_aurc"]
    filtered = risk_coverage_curve(
        np.array([1.0, np.nan, 3.0]), np.array([0.2, 0.5, np.nan]))
    np.testing.assert_allclose(filtered["selective_risk"], [0.2])
    empty = risk_coverage_curve(np.array([np.nan]), np.array([0.1]))
    assert np.isnan(empty["aurc"])
    assert empty["coverage"].size == 0


def test_bootstrap_ci_deterministic_and_degenerate() -> None:
    values = np.arange(40, dtype=np.float64)

    def stat(idx):
        return float(values[idx].mean())

    first = bootstrap_ci(stat, 40, n_boot=200, seed=7)
    second = bootstrap_ci(stat, 40, n_boot=200, seed=7)
    assert first == second
    assert first[0] < 19.5 < first[1]
    assert first[0] < first[1]
    always_nan = bootstrap_ci(lambda idx: float("nan"), 5, n_boot=50, seed=0)
    assert np.isnan(always_nan[0]) and np.isnan(always_nan[1])
    assert np.isnan(bootstrap_ci(stat, 0, n_boot=10)[0])


def test_aligned_residue_errors_rigid_invariance() -> None:
    rng = np.random.default_rng(1)
    true = _line_protein(8) + rng.normal(scale=0.3, size=(8, 3))
    matrix, upper = np.linalg.qr(rng.normal(size=(3, 3)))
    matrix *= np.sign(np.diag(upper))
    if np.linalg.det(matrix) < 0:
        matrix[:, 0] *= -1
    rotation = matrix
    shift = rng.normal(size=3) * 5.0
    pred = true @ rotation.T + shift
    valid = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.float64)
    errors = aligned_residue_errors(pred, true, valid)
    assert errors.shape == (8,)
    np.testing.assert_allclose(errors[valid > 0], 0.0, atol=1e-3)
    assert np.isnan(errors[7])
    batch = np.stack([pred, pred + np.array([1.0, 0.0, 0.0])])
    batch_errors = aligned_residue_errors(batch, true, valid)
    assert batch_errors.shape == (2, 8)
    assert np.nanmax(batch_errors[0]) < 1e-3
    assert np.nanmax(batch_errors[1]) < 1e-3


def test_schema_legacy_aliases_and_archive_keys(tmp_path) -> None:
    legacy = {
        "lddt_ca": 0.7,
        "tm_mirror_inv": 0.8,
        "rmsd": 3.0,
        "bond_len_err": 0.04,
        "clash": 0.002,
        "sigma_bar_d": 0.2,
        "rmsf": 0.4,
    }
    out = normalize_metrics(legacy)
    assert out["lddt_ca_smooth_medoid"] == 0.7
    assert out["tm_mirror_inv_mean"] == 0.8
    assert out["rmsd_medoid_angstrom"] == 3.0
    assert out["bond_len_err_angstrom"] == 0.04
    assert out["clash_excess_per_res_angstrom"] == 0.002
    assert out["pairwise_dist_std_mean_angstrom"] == 0.2
    assert out["rmsf_mean_angstrom"] == 0.4
    assert "lddt_ca" not in out

    rng = np.random.default_rng(0)
    path = tmp_path / "samples.npz"
    coords = rng.normal(size=(1, 2, 5, 3)).astype(np.float32)
    np.savez(
        path,
        ids=np.array(["p"]),
        chains=np.array(["A"]),
        coords=coords,
        valid=np.ones((1, 5), dtype=np.float32),
        true=np.zeros((1, 5, 3), dtype=np.float32),
        lddt=np.ones((1, 2, 5), dtype=np.float32),
        tm=np.ones((1, 2), dtype=np.float32),
    )
    archive = load_samples_archive(path)
    assert archive["lddt_smooth"].shape == (1, 2, 5)
    assert archive["tm_vs_true"].shape == (1, 2)
    assert archive["lddt_hard"] is None
    assert archive["lengths"].tolist() == [5]
    computed = load_samples_archive(path, compute_lddt_hard=True)
    assert computed["lddt_hard"].shape == (1, 2, 5)
