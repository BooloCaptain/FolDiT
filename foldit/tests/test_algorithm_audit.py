"""Invariant and cross-implementation tests written during the algorithm audit.

These tests encode mathematical invariants (definitions, symmetries, analytic
values) for the computational primitives in ``foldit`` and check parity
between the canonical implementations and reference/library implementations
(``scipy``, ``biopython``, ``sklearn`` when installed).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from foldit import flow, metrics, utils
from foldit.compare_methods import _roc_curve
from foldit.plddt import RMSNorm, plddt_bin_centers, lddt_to_bin
from foldit.shift_cohorts import (
    allocate_quotas,
    local_alignment_identity,
    shuffle_sequence,
)
from foldit.uncertainty import decompose_uncertainty


# ---------------------------------------------------------------------------
# Rank statistics / AUROC / selective prediction
# ---------------------------------------------------------------------------


def test_spearman_no_ties_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(7)
    a = rng.normal(size=64)
    b = rng.normal(size=64)
    assert metrics.spearman(a, b) == pytest.approx(
        scipy_stats.spearmanr(a, b).statistic, abs=1e-12)


def test_spearman_ties_match_scipy_average_ranks():
    scipy_stats = pytest.importorskip("scipy.stats")
    a = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0])
    b = np.array([1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0])
    assert metrics.spearman(a, b) == pytest.approx(
        scipy_stats.spearmanr(a, b).statistic, abs=1e-12)
    rng = np.random.default_rng(8)
    tied_a = np.round(rng.normal(size=200))
    tied_b = np.round(rng.normal(size=200))
    assert metrics.spearman(tied_a, tied_b) == pytest.approx(
        scipy_stats.spearmanr(tied_a, tied_b).statistic, abs=1e-12)
    # Constant inputs are degenerate and must return nan (not a spurious
    # finite correlation from arbitrary tie ordering).
    assert np.isnan(metrics.spearman(np.ones(10), np.arange(10.0)))
    assert np.isnan(metrics.spearman(np.arange(10.0), np.ones(10)))


def test_average_ranks_matches_scipy_rankdata():
    scipy_stats = pytest.importorskip("scipy.stats")
    values = np.array([1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 9.0])
    np.testing.assert_allclose(
        metrics._average_ranks(values), scipy_stats.rankdata(values))


def test_auroc_matches_sklearn_and_symmetry():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(11)
    scores = rng.normal(size=200)
    labels = (scores + rng.normal(size=200) > 0).astype(int)
    ours = metrics.auroc(scores, labels)
    assert ours == pytest.approx(
        sklearn_metrics.roc_auc_score(labels, scores), abs=1e-12)
    # Inverting scores mirrors AUROC around 0.5.
    assert metrics.auroc(-scores, labels) == pytest.approx(1.0 - ours, abs=1e-12)
    # Constant scores -> 0.5 by tie convention.
    assert metrics.auroc(np.zeros(10), np.array([0, 1] * 5)) == 0.5
    # Degenerate class balance -> nan.
    assert np.isnan(metrics.auroc(np.array([0.1, 0.2]), np.array([1, 1])))


def test_auroc_matches_pairwise_mann_whitney_definition():
    rng = np.random.default_rng(12)
    for _ in range(5):
        n = int(rng.integers(20, 80))
        scores = np.round(rng.normal(size=n), 1)  # force ties
        labels = rng.integers(0, 2, size=n)
        if labels.sum() in (0, n):
            labels[0] = 0
            labels[-1] = 1
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        # Tie-aware pairwise definition: 1 for win, 0.5 for tie, 0 for loss.
        pair = (pos[:, None] > neg[None, :]).astype(float)
        pair += 0.5 * (pos[:, None] == neg[None, :])
        assert metrics.auroc(scores, labels) == pytest.approx(
            float(pair.mean()), abs=1e-12)


def test_e_aurc_matches_canonical_risk_coverage():
    rng = np.random.default_rng(13)
    for _ in range(5):
        n = int(rng.integers(20, 200))
        unc = np.round(rng.normal(size=n), 1)  # force ties
        risk = rng.random(n)
        curve = metrics.risk_coverage_curve(unc, risk)
        assert metrics.e_aurc(unc, risk) == pytest.approx(
            curve["e_aurc"], abs=1e-12)
    assert np.isnan(metrics.e_aurc([], []))


def test_risk_coverage_curve_invariants():
    rng = np.random.default_rng(14)
    unc = rng.normal(size=80)
    risk = rng.random(80)
    curve = metrics.risk_coverage_curve(unc, risk)
    assert curve["e_aurc"] >= 0.0
    assert curve["oracle_aurc"] <= curve["aurc"]
    # Order invariance under ties.
    perm = rng.permutation(80)
    tied = np.round(unc, 1)
    np.testing.assert_allclose(
        metrics.risk_coverage_curve(tied, risk)["aurc"],
        metrics.risk_coverage_curve(tied[perm], risk[perm])["aurc"])
    # Perfect uncertainty ordering recovers the oracle curve.
    perfect = metrics.risk_coverage_curve(risk, risk)
    assert perfect["e_aurc"] == pytest.approx(0.0, abs=1e-12)


def test_roc_curve_full_area_matches_auc_even_with_ties():
    rng = np.random.default_rng(15)
    scores = np.round(rng.normal(size=120), 1)
    labels = scores > 0.0
    exact = _roc_curve(scores, labels, max_points=10 ** 6)
    reference_auc = metrics.auroc(scores, labels.astype(int))
    assert exact["auc"] == pytest.approx(reference_auc, abs=1e-12)
    # The full tie-grouped polyline integrates to the reported AUC.
    assert np.trapezoid(exact["tpr"], exact["fpr"]) == pytest.approx(
        reference_auc, abs=1e-12)
    assert exact["fpr"][0] == 0.0 and exact["fpr"][-1] == 1.0
    # Downsampling only shortens the plotted points, never changes the AUC.
    display = _roc_curve(scores, labels)
    assert display["auc"] == exact["auc"]
    assert len(display["fpr"]) <= 100
    assert display["fpr"][0] == 0.0 and display["fpr"][-1] == 1.0


def test_bootstrap_auroc_ci_point_estimate_is_canonical_auroc():
    rng = np.random.default_rng(16)
    ref = rng.normal(size=40)
    other = rng.normal(loc=0.7, size=40)
    block = metrics.bootstrap_auroc_ci(ref, other, n_boot=50, seed=3)
    expected = metrics.auroc(
        np.concatenate([ref, other]),
        np.concatenate([np.zeros(40), np.ones(40)]))
    assert block["auroc"] == pytest.approx(expected, abs=1e-12)
    lo, hi = block["ci"]
    assert lo <= hi


# ---------------------------------------------------------------------------
# Geometry: Kabsch, TM, GDT, clashes, bond lengths, dihedrals
# ---------------------------------------------------------------------------


def _random_points(rng, n=30, scale=5.0):
    return rng.normal(size=(n, 3)) * scale


def test_kabsch_fit_and_align_float64_parity():
    rng = np.random.default_rng(21)
    ref = _random_points(rng, 40)
    cand = _random_points(rng, 40) + np.array([3.0, -2.0, 1.0])
    rot, trans = metrics.kabsch_fit(cand, ref)
    fit_aligned = cand @ rot + trans
    np_aligned = metrics.kabsch_align(ref, cand)
    np.testing.assert_allclose(np_aligned, fit_aligned, atol=1e-12)
    # float64 output (no float32 down-cast of the aligned coordinates).
    assert np_aligned.dtype == np.float64

    torch_aligned = flow.kabsch_align_proper(
        torch.tensor(cand, dtype=torch.float32)[None],
        torch.tensor(ref, dtype=torch.float32)[None])[0].numpy()
    np.testing.assert_allclose(
        np_aligned - ref.mean(axis=0), torch_aligned, atol=1e-4)

    # scipy reference parity when available.
    rotation = pytest.importorskip("scipy.spatial.transform")
    rotation_cls = rotation.Rotation
    fitted, _ = rotation_cls.align_vectors(
        ref - ref.mean(axis=0), cand - cand.mean(axis=0))
    scipy_aligned = fitted.apply(cand - cand.mean(axis=0)) + ref.mean(axis=0)
    np.testing.assert_allclose(np_aligned, scipy_aligned, atol=1e-10)


def test_kabsch_fit_proper_rotation_and_se3_invariance():
    rng = np.random.default_rng(22)
    ref = _random_points(rng, 25)
    cand = _random_points(rng, 25)
    R, _ = np.linalg.qr(_random_points(rng, 3, 1.0))
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1.0
    t = rng.normal(size=3) * 10.0
    moved = cand @ R.T + t
    a = metrics.kabsch_align(ref, cand)
    b = metrics.kabsch_align(ref, moved)
    assert metrics.rmsd_after_alignment(a, ref) == pytest.approx(
        metrics.rmsd_after_alignment(b, ref), abs=1e-10)
    rot, trans = metrics.kabsch_fit(cand, ref)
    assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(cand @ rot + trans, a, atol=1e-12)
    # A reflected copy is fitted by a proper rotation, never a reflection.
    mirrored = cand.copy()
    mirrored[:, 0] *= -1.0
    mirror_rot, _ = metrics.kabsch_fit(mirrored, ref)
    assert np.linalg.det(mirror_rot) == pytest.approx(1.0, abs=1e-12)


def test_medoid_index_and_pairwise_rmsd_helpers():
    matrix = np.array([
        [0.0, 0.5, 0.2],
        [0.5, 0.0, 0.4],
        [0.2, 0.4, 0.0],
    ])
    assert metrics.medoid_index(matrix) == 1
    assert metrics.medoid_index(matrix, mode="min") == 2
    with pytest.raises(ValueError):
        metrics.medoid_index(matrix, mode="median")

    rng = np.random.default_rng(27)
    base = _random_points(rng, 12)
    coords = np.stack([base, base + 1e-3, base + 2.0], axis=0)
    rmsd = metrics.pairwise_rmsd(coords)
    assert rmsd.shape == (3, 3)
    np.testing.assert_allclose(rmsd, rmsd.T)
    np.testing.assert_allclose(np.diag(rmsd), 0.0)
    assert rmsd[0, 1] == pytest.approx(0.0, abs=1e-3)
    assert rmsd[0, 2] > rmsd[0, 1]

    # Shared-mask handling: insufficient overlap yields inf.
    mask = np.ones((3, 12), dtype=bool)
    mask[0, :10] = False
    mask[1, 1:] = False
    masked = metrics.pairwise_rmsd(coords, mask)
    assert np.isinf(masked[0, 1])
    np.testing.assert_allclose(masked[2, 2], 0.0)


def test_best_mirror_tm_invariants():
    rng = np.random.default_rng(28)
    target = _random_points(rng, 30)
    closer = target + rng.normal(scale=0.2, size=target.shape)
    direct, best, flipped = metrics.best_mirror_tm(closer, target)
    assert direct == pytest.approx(
        metrics.calculate_tm_score(
            metrics.kabsch_align(target, closer), target), abs=1e-12)
    assert best == pytest.approx(max(direct, best))
    assert flipped is False
    # A mirrored copy is detected as mirrored with higher best TM.
    mirrored = closer.copy()
    mirrored[:, 0] *= -1.0
    direct_m, best_m, flipped_m = metrics.best_mirror_tm(mirrored, target)
    assert flipped_m is True
    assert best_m > direct_m
    # Supplied tm_direct is reused without recomputation.
    used = metrics.best_mirror_tm(closer, target, tm_direct=0.99)
    assert used[0] == 0.99
    assert used[1] >= 0.99


def test_tm_score_analytic_and_invariance():
    rng = np.random.default_rng(23)
    L = 40
    target = _random_points(rng, L)
    d0 = max(1.24 * np.cbrt(L - 15) - 1.8, 0.5)
    delta = 3.0
    shifted = target + np.array([delta, 0.0, 0.0])
    assert metrics.calculate_tm_score(shifted, target) == pytest.approx(
        1.0 / (1.0 + (delta / d0) ** 2), abs=1e-12)
    assert metrics.calculate_tm_score(target, target) == pytest.approx(1.0)
    # Boundary: length <= 15 is defined to score 0.
    assert metrics.calculate_tm_score(target[:15], target[:15]) == 0.0

    # pairwise_tm is SE(3) invariant and symmetric with zero diagonal.  Use a
    # chain long enough that d0 is not clamped to 0.5 (float32 Kabsch noise is
    # amplified when d0 = 0.5).
    samples = [_random_points(rng, 40) for _ in range(4)]
    R, _ = np.linalg.qr(_random_points(rng, 3, 1.0))
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1.0
    rotated = [s @ R.T + rng.normal(size=3) * 25.0 for s in samples]
    tm = metrics.pairwise_tm(samples)
    assert np.allclose(tm, tm.T)
    assert np.allclose(np.diag(tm), 0.0)
    np.testing.assert_allclose(tm, metrics.pairwise_tm(rotated), atol=1e-4)


def test_gdt_ts_analytic():
    rng = np.random.default_rng(24)
    target = _random_points(rng, 20)
    delta = 3.0
    pred = target + np.array([delta, 0.0, 0.0])
    # Thresholds 1, 2, 4, 8: only 4 and 8 are satisfied -> 0.5.
    assert metrics.calculate_gdt_ts(pred, target) == pytest.approx(0.5)
    assert metrics.calculate_gdt_ts(target, target) == 1.0


def test_steric_clash_and_bond_error_analytic():
    coords = np.zeros((6, 3), dtype=np.float64)
    coords[:, 0] = np.arange(6) * 1.0
    # Pairs with |i-j| >= 3: (0,3), (1,4), (2,5) each at 3.0 A -> excess 0.8.
    assert metrics.calculate_steric_clashes(coords, seq_sep=3,
                                            clash_threshold=3.8
                                            ) == pytest.approx(3 * 0.8 / 6)

    chain = np.zeros((5, 3), dtype=np.float64)
    chain[:, 0] = np.arange(5) * 3.0
    valid = np.ones(5)
    assert metrics.bond_len_err(chain, valid) == pytest.approx(0.8)
    assert math.isnan(metrics.bond_len_err(chain[:1], valid[:1]))


def test_dihedral_matches_biopython_and_helix_sign():
    bio_pdb = pytest.importorskip("Bio.PDB.vectors")
    rng = np.random.default_rng(25)
    pts = _random_points(rng, 4, 3.0)
    ours = math.degrees(metrics.dihedral(*pts))
    ref = math.degrees(bio_pdb.calc_dihedral(
        *[bio_pdb.Vector(*p) for p in pts]))
    assert ours == pytest.approx(ref, abs=1e-7)

    # Ideal CA helix: dihedral ~ +50 deg, classifies as right-handed.
    angle = np.deg2rad(100.0 * np.arange(10))
    helix = np.stack(
        [2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * np.arange(10)],
        axis=1)
    labels = metrics.helix_labels_from_ca(helix, np.ones(10))
    assert (labels == 0).sum() == 7
    assert metrics.chirality_right_pct(helix, np.ones(10), labels) == 100.0
    mirror = helix.copy()
    mirror[:, 0] *= -1.0
    assert metrics.chirality_right_pct(mirror, np.ones(10), labels) == 0.0


def test_utils_pairwise_distances_matches_torch_and_direct():
    rng = np.random.default_rng(26)
    x = rng.normal(size=(4, 9, 3))
    d_np = utils.pairwise_distances(x)
    d_torch = flow.pairwise_distances(torch.tensor(x)).numpy()
    np.testing.assert_allclose(d_np, d_torch, atol=1e-6)
    direct = np.sqrt(((x[:, :, None] - x[:, None, :]) ** 2).sum(-1))
    np.testing.assert_allclose(d_np, direct, atol=1e-12)


# ---------------------------------------------------------------------------
# Uncertainty local averages / nan helpers
# ---------------------------------------------------------------------------


def test_local_neighbor_mean_parity_with_decompose_uncertainty():
    rng = np.random.default_rng(31)
    samples = rng.normal(size=(3, 4, 12, 3)) * 4.0
    scores = decompose_uncertainty(samples, cutoff=6.0)
    matrix = scores["within"]
    mean_distance = scores["mean_distance"]
    local = utils.local_neighbor_mean(matrix, mean_distance, 6.0)
    np.testing.assert_allclose(
        local, scores["local_within"], equal_nan=True)
    # Neighbour mask excludes self pairs and uses <= cutoff.
    length = matrix.shape[0]
    counts = scores["neighbor_count"]
    assert int(counts.max()) <= length - 1


def test_finite_value_contract_excludes_nan_and_inf():
    values = [1.0, np.nan, 3.0, np.inf, -np.inf]
    np.testing.assert_array_equal(utils.finite_values(values), [1.0, 3.0])
    assert utils.nanmean(values) == pytest.approx(2.0)
    assert utils.nanmedian(values) == pytest.approx(2.0)
    assert utils.finite_std(values) == pytest.approx(np.sqrt(2.0))
    assert utils.finite_std([4.0]) == 0.0
    for helper in (utils.nanmean, utils.nanmedian, utils.finite_std):
        assert np.isnan(helper([np.nan, np.inf, -np.inf]))
        assert np.isnan(helper([]))
    # numpy's nan-ignoring mean keeps +-inf, so the finite contract differs.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.isnan(np.nanmean(values))


# ---------------------------------------------------------------------------
# Sequence identity / alignment / quota / shuffle
# ---------------------------------------------------------------------------


_LEGACY_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _legacy_sw_reference(a: str, b: str) -> tuple[float, int]:
    """Pre-refactor Gotoh affine-gap local alignment (identity, score).

    Uses BLOSUM62 for the standard 20 residues and ``-1`` for every other
    symbol, with the legacy traceback preference.  Serves as the parity
    reference for the Biopython alignment swap.
    """
    bio_align = pytest.importorskip("Bio.Align")
    source = bio_align.substitution_matrices.load("BLOSUM62")
    allowed = set(_LEGACY_ALPHABET)
    lut = {
        x: {y: int(source[x, y]) for y in _LEGACY_ALPHABET}
        for x in _LEGACY_ALPHABET
    }

    def score(x: str, y: str) -> int:
        if x in allowed and y in allowed:
            return lut[x][y]
        return -1

    sa, sb = str(a).upper(), str(b).upper()
    if not sa or not sb:
        return 0.0, 0
    if len(sa) > len(sb):
        sa, sb = sb, sa
    n, m = len(sa), len(sb)
    neg = -10 ** 7
    mat = [[0] * (m + 1) for _ in range(n + 1)]
    gap_a = [[neg] * (m + 1) for _ in range(n + 1)]
    gap_b = [[neg] * (m + 1) for _ in range(n + 1)]
    tm = [bytearray(m + 1) for _ in range(n + 1)]
    tx = [bytearray(m + 1) for _ in range(n + 1)]
    ty = [bytearray(m + 1) for _ in range(n + 1)]
    best, state, best_i, best_j = 0, 0, 0, 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = score(sa[i - 1], sb[j - 1])
            bm, src = mat[i - 1][j - 1], 1
            if gap_a[i - 1][j - 1] > bm:
                bm, src = gap_a[i - 1][j - 1], 2
            if gap_b[i - 1][j - 1] > bm:
                bm, src = gap_b[i - 1][j - 1], 3
            vm = bm + s
            if vm > 0:
                mat[i][j], tm[i][j] = vm, src
                if vm > best:
                    best, state, best_i, best_j = vm, 1, i, j
            bx, src = mat[i - 1][j] - 11, 1
            if gap_a[i - 1][j] - 1 > bx:
                bx, src = gap_a[i - 1][j] - 1, 2
            if gap_b[i - 1][j] - 11 > bx:
                bx, src = gap_b[i - 1][j] - 11, 3
            if bx > 0:
                gap_a[i][j], tx[i][j] = bx, src
                if bx > best:
                    best, state, best_i, best_j = bx, 2, i, j
            by, src = mat[i][j - 1] - 11, 1
            if gap_b[i][j - 1] - 1 > by:
                by, src = gap_b[i][j - 1] - 1, 2
            if gap_a[i][j - 1] - 11 > by:
                by, src = gap_a[i][j - 1] - 11, 3
            if by > 0:
                gap_b[i][j], ty[i][j] = by, src
                if by > best:
                    best, state, best_i, best_j = by, 3, i, j
    if best <= 0:
        return 0.0, 0
    i, j, st = best_i, best_j, state
    matches = 0
    while st:
        if st == 1:
            if i <= 0 or j <= 0 or mat[i][j] <= 0:
                break
            matches += int(sa[i - 1] == sb[j - 1])
            src = tm[i][j]
            i, j, st = i - 1, j - 1, int(src)
        elif st == 2:
            if i <= 0 or gap_a[i][j] <= 0:
                break
            src = tx[i][j]
            i, st = i - 1, int(src)
        else:
            if j <= 0 or gap_b[i][j] <= 0:
                break
            src = ty[i][j]
            j, st = j - 1, int(src)
    return float(matches) / float(n), best


def test_local_alignment_identity_matches_legacy_dp():
    bio_align = pytest.importorskip("Bio.Align")
    from foldit import shift_cohorts as sc

    def bio_score(a: str, b: str) -> float:
        if len(a) > len(b):
            a, b = b, a
        alignments = sc._local_aligner(11, 1).align(
            sc._clean_sequence(a), sc._clean_sequence(b))
        return 0.0 if len(alignments) == 0 else float(alignments[0].score)

    rng = np.random.default_rng(41)
    standard = list(_LEGACY_ALPHABET)
    nonstandard = standard + list("XBZJUO")
    for pool, lengths in ((standard, (20, 45)), (nonstandard, (5, 30))):
        for _ in range(40):
            a = "".join(rng.choice(pool, size=int(rng.integers(*lengths))))
            b = "".join(rng.choice(pool, size=int(rng.integers(*lengths))))
            legacy_identity, legacy_score = _legacy_sw_reference(a, b)
            assert local_alignment_identity(a, b) == pytest.approx(
                legacy_identity, abs=1e-12)
            assert bio_score(a, b) == legacy_score
    # Edge cases: empty inputs, all-unknown, trailing unknown residue.
    assert local_alignment_identity("", "ACDE") == 0.0
    assert local_alignment_identity("ACDE", "") == 0.0
    assert local_alignment_identity("XXXX", "XXXX") == 0.0
    assert local_alignment_identity("X", "U") == 0.0
    assert local_alignment_identity("ACDEFX", "ACDEFX") == pytest.approx(
        _legacy_sw_reference("ACDEFX", "ACDEFX")[0], abs=1e-12)
    assert local_alignment_identity("acde", "ACDE") == 1.0


def test_local_alignment_identity_tie_break_is_score_optimal():
    # Two distinct optimal alignments (score 18) with different exact-match
    # counts: Biopython picks a different traceback than the legacy DP, so
    # identity can differ while the optimal score is identical.
    bio_align = pytest.importorskip("Bio.Align")
    from foldit import shift_cohorts as sc

    a = "HIIHRMHCVIFTEEYECDRD"
    b = "DEENVQVWCASRPKQSRGNCCSQAPYLFLEEGATKYPCMC"
    legacy_identity, legacy_score = _legacy_sw_reference(a, b)
    alignments = sc._local_aligner(11, 1).align(
        sc._clean_sequence(a), sc._clean_sequence(b))
    assert float(alignments[0].score) == legacy_score
    identity = local_alignment_identity(a, b)
    assert 0.0 <= legacy_identity <= 1.0
    assert 0.0 <= identity <= 1.0
    assert identity * len(a) == pytest.approx(round(identity * len(a)))


def test_decompose_uncertainty_parity_with_broadcast_reference():
    rng = np.random.default_rng(71)
    samples = rng.normal(size=(3, 4, 10, 3)) * 4.0
    scores = decompose_uncertainty(samples, cutoff=6.0)
    distances = np.linalg.norm(
        samples[:, :, :, None, :] - samples[:, :, None, :, :], axis=-1)
    model_means = distances.mean(axis=1)
    np.testing.assert_array_equal(
        scores["within"], distances.var(axis=1).mean(axis=0))
    np.testing.assert_array_equal(
        scores["between"], model_means.var(axis=0))
    np.testing.assert_array_equal(
        scores["total"], scores["within"] + scores["between"])
    np.testing.assert_array_equal(
        scores["within_unbiased"],
        distances.var(axis=1, ddof=1).mean(axis=0))
    np.testing.assert_array_equal(
        scores["mean_distance"], model_means.mean(axis=0))


def test_decompose_uncertainty_bounded_temporaries():
    import tracemalloc

    samples = np.random.default_rng(72).normal(size=(4, 10, 256, 3)) * 4.0
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    scores = decompose_uncertainty(samples, cutoff=15.0)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert np.isfinite(scores["within"]).all()
    # The legacy broadcast implementation peaks above 80 MB for this shape
    # ((M, K, L, L, 3) temporary plus the (M, K, L, L) distances array);
    # the slice-wise cdist path peaks well under 50 MB.
    assert peak - base < 50_000_000


def test_per_residue_lddt_hard_matches_broadcast_reference():
    rng = np.random.default_rng(73)
    pred = rng.normal(size=(3, 15, 3)) * 5.0
    true = rng.normal(size=(15, 3)) * 5.0
    valid = np.ones(15)
    cutoff = 8.0
    thresholds = (0.5, 1.0, 2.0, 4.0)
    out = metrics.per_residue_lddt_hard(
        pred, true, valid, cutoff=cutoff, thresholds=thresholds)
    d_true = np.linalg.norm(true[:, None] - true[None], axis=-1)
    neighbours = (d_true < cutoff) & ~np.eye(15, dtype=bool)
    d_pred = np.linalg.norm(pred[:, :, None] - pred[:, None], axis=-1)
    delta = np.abs(d_pred - d_true)
    score = sum(delta < c for c in thresholds) / float(len(thresholds))
    expected = (score * neighbours).sum(-1) / neighbours.sum(1)
    np.testing.assert_allclose(out, expected, atol=1e-12, equal_nan=True)


def test_per_residue_lddt_hard_bounded_temporaries():
    import tracemalloc

    rng = np.random.default_rng(74)
    pred = rng.normal(size=(5, 512, 3)) * 5.0
    true = rng.normal(size=(512, 3)) * 5.0
    valid = np.ones(512)
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    out = metrics.per_residue_lddt_hard(pred, true, valid, cutoff=15.0)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out.shape == (5, 512)
    # Legacy broadcast peak at this shape is > 60 MB ((K, L, L, 3) temp plus
    # the (K, L, L) score/delta arrays); slice-wise cdist stays under 50 MB.
    assert peak - base < 50_000_000


def test_kfold_indices_partition_and_determinism():
    folds_a = metrics.kfold_indices(17, 5, seed=42)
    folds_b = metrics.kfold_indices(17, 5, seed=42)
    assert len(folds_a) == 5
    assert all(np.array_equal(a, b) for a, b in zip(folds_a, folds_b))
    combined = np.sort(np.concatenate(folds_a))
    np.testing.assert_array_equal(combined, np.arange(17))
    assert metrics.kfold_indices(0, 5, seed=42) == []
    small = metrics.kfold_indices(3, 5, seed=42)
    assert len(small) == 3


def test_allocate_quotas_largest_remainder_invariants():
    rng = np.random.default_rng(42)
    for _ in range(10):
        counts = {k: int(rng.integers(1, 90)) for k in range(6)}
        total = int(rng.integers(1, 80))
        quotas = allocate_quotas(counts, total)
        assert sum(quotas.values()) == total
        grand = sum(counts.values())
        for key, count in counts.items():
            exact = total * count / grand
            assert quotas[key] in (math.floor(exact), math.ceil(exact))
            assert quotas[key] >= 0
    assert allocate_quotas({0: 0, 1: 0}, 5) == {0: 0, 1: 0}


def test_shuffle_sequence_composition_and_identity_bound():
    seq = "ACDEFGHIKLMNPQRSTVWY" * 2
    rng = np.random.default_rng(43)
    shuffled = shuffle_sequence(seq, rng, max_identity=0.25)
    assert sorted(shuffled) == sorted(seq)
    assert len(shuffled) == len(seq)
    identity = sum(x == y for x, y in zip(seq, shuffled)) / len(seq)
    assert identity < 0.25


# ---------------------------------------------------------------------------
# Gaussian NLL scale fit
# ---------------------------------------------------------------------------


def test_fit_scale_alpha_stationary_point():
    from foldit.metrics import _fit_scale_alpha

    rng = np.random.default_rng(51)
    var = rng.gamma(2.0, 2.0, size=1000)
    sq_err = var * rng.gamma(5.0, 0.2, size=1000)
    eps = 1e-2
    alpha = _fit_scale_alpha(sq_err, var, eps)
    assert alpha > 0.0
    scaled = alpha * var + eps
    grad = np.mean(var / scaled - sq_err * var / scaled ** 2)
    assert abs(grad) < 1e-6
    # All-zero variance returns the documented neutral scale 1.0.
    assert _fit_scale_alpha(np.ones(4), np.zeros(4), eps) == 1.0


# ---------------------------------------------------------------------------
# Smooth lDDT surrogate
# ---------------------------------------------------------------------------


def test_smooth_lddt_floor_and_monotonicity():
    rng = np.random.default_rng(61)
    target = torch.tensor(rng.normal(size=(1, 12, 3)), dtype=torch.float32)
    valid = torch.ones(1, 12)
    perfect = flow.smooth_lddt_loss(target, target, valid)
    floor = 1.0 - (
        torch.sigmoid(torch.tensor(0.5))
        + torch.sigmoid(torch.tensor(1.0))
        + torch.sigmoid(torch.tensor(2.0))
        + torch.sigmoid(torch.tensor(4.0))
    ).item() / 4.0
    assert perfect.mean().item() == pytest.approx(floor, abs=1e-6)
    assert flow.smooth_lddt_loss(target, target, valid).shape == (1,)
    noisy = target + 2.0 * torch.randn_like(target)
    assert flow.smooth_lddt_loss(noisy, target, valid).mean().item() > floor


# ---------------------------------------------------------------------------
# pLDDT math / normalisation
# ---------------------------------------------------------------------------


def test_lddt_to_bin_boundaries_and_centers():
    bins = lddt_to_bin(torch.tensor([0.0, 0.0199, 0.02, 0.5, 1.0]))
    assert bins.tolist() == [0, 0, 1, 25, 49]
    centers = plddt_bin_centers(50)
    assert centers[0] == pytest.approx(0.01)
    assert centers[-1] == pytest.approx(0.99)


def test_rmsnorm_matches_torch_rmsnorm():
    torch.manual_seed(0)
    norm = RMSNorm(64)
    reference = torch.nn.RMSNorm(64, eps=1e-8)
    x = torch.randn(4, 17, 64)
    assert (norm(x) - reference(x)).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# SDE sampler helpers
# ---------------------------------------------------------------------------


def test_stable_sde_coeffs_and_grid_invariants():
    c_eff, w_eff = flow.stable_sde_coeffs(0.5, 0.01, eta=0.0, w_scale=1.0)
    assert c_eff <= 0.5 / 0.01 + 1e-12
    assert w_eff == pytest.approx(2.0 * (1.0 - 0.5) * c_eff)
    assert flow.stable_sde_coeffs(0.995, 0.01, 0.0) == (0.0, 0.0)

    grid = flow.sampler_grid(8, t_eps=1e-4)
    assert torch.all(grid[1:] > grid[:-1])
    assert grid[0].item() == pytest.approx(1e-4, rel=1e-3)
    assert grid[-1].item() == 1.0
    assert grid.shape == (9,)


def test_compact_curve_keeps_endpoints():
    coverage = np.linspace(0.01, 1.0, 500)
    risk = np.linspace(1.0, 0.1, 500)
    compact = utils.compact_curve(coverage, risk, max_points=16)
    assert compact["coverage"][0] == pytest.approx(0.01)
    assert compact["coverage"][-1] == pytest.approx(1.0)
    assert len(compact["coverage"]) <= 16
