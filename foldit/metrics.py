"""Structure metrics and small numpy helpers.

The module is part of the pure compute layer: it depends only on NumPy and
SciPy and never imports ``torch`` or any presentation helper.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal, Optional, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

BOND_LEN = 3.80
PI95_Z = 1.959964


def _safe_norm(v: np.ndarray):
    n = np.linalg.norm(v)
    if n < 1e-8:
        return np.zeros_like(v), 1e-8
    return v / n, n


def dihedral(a, b, c, d) -> float:
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1n, _ = _safe_norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    v, _ = _safe_norm(v)
    w, _ = _safe_norm(w)
    return float(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w)))


def kabsch_fit(
    mobile: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Proper-rotation Kabsch fit mapping ``mobile`` onto ``target``.

    Returns ``(R, t)`` in float64 minimising ``||mobile @ R + t - target||``
    with ``det(R) == +1`` (reflections are rejected by flipping the last
    singular vector).  ``mobile`` and ``target`` must share shape ``(L, 3)``.
    """
    m = np.asarray(mobile, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if m.shape != tgt.shape or m.ndim != 2 or m.shape[1] != 3:
        raise ValueError("mobile and target must share shape (L, 3)")
    m_mean = m.mean(axis=0)
    t_mean = tgt.mean(axis=0)
    u, _, vh = np.linalg.svd((m - m_mean).T @ (tgt - t_mean))
    if np.linalg.det(u @ vh) < 0:
        vh = vh.copy()
        vh[-1, :] *= -1.0
    rot = u @ vh
    return rot, t_mean - m_mean @ rot


def kabsch_align(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Rigid-body align candidate onto reference (proper rotation, float64)."""
    rot, trans = kabsch_fit(candidate, reference)
    return np.asarray(candidate, dtype=np.float64) @ rot + trans


def rmsd_after_alignment(aligned: np.ndarray,
                         reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((aligned - reference) ** 2).sum(-1))))


def calculate_tm_score(pred: np.ndarray, target: np.ndarray) -> float:
    L = len(target)
    if L <= 15:
        return 0.0
    d0 = max(1.24 * np.cbrt(L - 15) - 1.8, 0.5)
    dists = np.linalg.norm(pred - target, axis=-1)
    return float(np.mean(1.0 / (1.0 + (dists / d0) ** 2)))


def calculate_gdt_ts(pred: np.ndarray, target: np.ndarray) -> float:
    dists = np.linalg.norm(pred - target, axis=-1)
    return float(np.mean([np.mean(dists <= c) for c in (1.0, 2.0, 4.0, 8.0)]))


def calculate_steric_clashes(pred_coords: np.ndarray, seq_sep: int = 3,
                             clash_threshold: float = 3.8) -> float:
    L = len(pred_coords)
    if L < seq_sep:
        return 0.0
    dists = cdist(pred_coords, pred_coords)
    i, j = np.triu_indices(L, k=seq_sep)
    return float(np.maximum(0.0, clash_threshold - dists[i, j]).sum() / L)


def bond_len_err(pred: np.ndarray, valid: np.ndarray) -> float:
    if len(pred) < 2:
        return float("nan")
    d = np.linalg.norm(pred[1:] - pred[:-1], axis=-1)
    m = (valid[1:] * valid[:-1]) > 0
    return float(np.mean(np.abs(d[m] - BOND_LEN))) if m.any() else float("nan")


def helix_labels_from_ca(true_coords: np.ndarray,
                         valid: np.ndarray) -> np.ndarray:
    """0 = right-handed alpha-helix CA trace, 2 = other."""
    L = len(true_coords)
    labels = np.full(L, 2, dtype=np.int64)
    for i in range(3, L):
        if valid[i - 3:i + 1].all():
            tau = np.degrees(dihedral(true_coords[i - 3], true_coords[i - 2],
                                      true_coords[i - 1], true_coords[i]))
            if 30.0 <= tau <= 80.0:
                labels[i] = 0
    return labels


def chirality_right_pct(pred: np.ndarray, valid: np.ndarray,
                        helix_labels: Optional[np.ndarray]) -> float:
    if helix_labels is None or len(pred) < 4:
        return float("nan")
    blocks, cur = [], []
    for i, label in enumerate(helix_labels):
        if label == 0 and valid[i] > 0:
            cur.append(i)
        else:
            if len(cur) >= 4:
                blocks.append(cur)
            cur = []
    if len(cur) >= 4:
        blocks.append(cur)
    if not blocks:
        return float("nan")
    right = 0
    for block in blocks:
        taus = [dihedral(pred[block[i - 3]], pred[block[i - 2]],
                         pred[block[i - 1]], pred[block[i]])
                for i in range(3, len(block))]
        right += int(np.mean(taus) > 0)
    return 100.0 * right / len(blocks)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation with tie-averaged ranks.

    Matches ``scipy.stats.spearmanr`` on the shared finite entries; returns
    ``nan`` when fewer than three pairs are finite or either input is
    constant.
    """
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra = _average_ranks(np.asarray(a)[m])
    rb = _average_ranks(np.asarray(b)[m])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pairwise_tm(samples) -> np.ndarray:
    """K x K TM matrix between samples (proper Kabsch alignment)."""
    k = len(samples)
    tm = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            aligned = kabsch_align(samples[j], samples[i])
            tm[i, j] = tm[j, i] = calculate_tm_score(aligned, samples[j])
    return tm


def medoid_index(
    matrix: np.ndarray, *, mode: Literal["max", "min"] = "max"
) -> int:
    """Index of the row with the extremal summed pairwise score.

    ``mode="max"`` selects the medoid of a similarity matrix (TM score),
    ``mode="min"`` the medoid of a cost matrix (RMSD).
    """
    if mode not in ("max", "min"):
        raise ValueError("mode must be 'max' or 'min'")
    scores = np.asarray(matrix, dtype=np.float64).sum(axis=1)
    if mode == "max":
        return int(np.argmax(scores))
    return int(np.argmin(scores))


def pairwise_rmsd(
    coords: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """K x K C-alpha RMSD matrix after proper Kabsch alignment.

    ``coords`` has shape ``(K, L, 3)``; the optional boolean ``mask`` has
    shape ``(K, L)`` or ``(L,)`` and marks valid residues.  Each pair is
    scored on the shared valid mask; the diagonal is ``0.0`` and pairs with
    fewer than three shared valid residues are ``inf``.
    """
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("coords must have shape (K, L, 3)")
    k, length = arr.shape[:2]
    if mask is None:
        masks = np.ones((k, length), dtype=bool)
    else:
        masks = np.asarray(mask, dtype=bool)
        if masks.ndim == 1:
            masks = np.broadcast_to(masks, (k, length)).copy()
        elif masks.shape != (k, length):
            raise ValueError("mask must have shape (K, L) or (L,)")
    out = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            shared = masks[i] & masks[j]
            if int(shared.sum()) < 3:
                value = float("inf")
            else:
                ref = arr[i][shared]
                value = rmsd_after_alignment(
                    kabsch_align(ref, arr[j][shared]), ref)
            out[i, j] = out[j, i] = value
    return out


def best_mirror_tm(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    tm_direct: float | None = None,
) -> tuple[float, float, bool]:
    """TM-score of ``pred`` against ``target`` allowing a mirror flip.

    Returns ``(tm_direct, tm_best, is_mirrored)`` where ``tm_direct`` is the
    proper-rotation TM score (recomputed unless supplied), ``tm_best`` is
    ``max(tm_direct, tm_mirrored)`` and ``is_mirrored`` reports whether the
    inverted structure scored strictly higher.
    """
    t = np.asarray(target, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    direct = (
        float(tm_direct) if tm_direct is not None
        else calculate_tm_score(kabsch_align(t, p), t)
    )
    mirrored = calculate_tm_score(kabsch_align(t, -p), t)
    return direct, max(direct, mirrored), mirrored > direct


def per_residue_lddt_hard(
    pred: np.ndarray,
    true: np.ndarray,
    valid: np.ndarray,
    *,
    cutoff: float = 15.0,
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> np.ndarray:
    """Canonical hard-threshold per-residue lDDT-Cα against ``true``.

    ``pred`` has shape ``(L, 3)`` or ``(..., L, 3)`` (Ångström); ``true`` has
    shape ``(L, 3)``; ``valid`` has shape ``(L,)`` with positive entries for
    real residues.  Neighbours are valid residues with
    ``0 < d_true_ij < cutoff`` (strict), self-pairs excluded.  Each valid
    residue with at least one neighbour scores the mean over those neighbours
    and over ``thresholds`` of ``1(|d_pred - d_true| < c)``.  Invalid residues
    and valid residues without neighbours are ``nan``.
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    v = np.asarray(valid).reshape(-1) > 0
    if p.ndim < 2 or p.shape[-1] != 3:
        raise ValueError("pred must have shape (L, 3) or (..., L, 3)")
    length = p.shape[-2]
    if t.shape != (length, 3):
        raise ValueError(
            f"true must have shape ({length}, 3), got {t.shape}"
        )
    if v.shape != (length,):
        raise ValueError(
            f"valid must have shape ({length},), got {v.shape}"
        )
    out = np.full(p.shape[:-1], np.nan, dtype=np.float64)
    if length == 0 or not v.any() or not thresholds:
        return out
    d_true = cdist(t, t)
    neighbours = (
        (v[:, None] & v[None, :])
        & ~np.eye(length, dtype=bool)
        & (d_true < float(cutoff))
    )
    counts = neighbours.sum(axis=1)
    if counts.max() <= 0:
        return out
    flat_pred = p.reshape(-1, length, 3)
    d_pred = np.empty(p.shape[:-1] + (length,), dtype=np.float64)
    flat_out = d_pred.reshape(-1, length, length)
    for k in range(flat_pred.shape[0]):
        flat_out[k] = cdist(flat_pred[k], flat_pred[k])
    delta = np.abs(d_pred - d_true)
    score = np.zeros(d_pred.shape, dtype=np.float64)
    for c in thresholds:
        score += delta < float(c)
    score /= float(len(thresholds))
    total = np.einsum(
        "...ij,ij->...i", score, neighbours.astype(np.float64)
    )
    ok = v & (counts > 0)
    out[..., ok] = total[..., ok] / counts[ok]
    return out


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return 1-based ranks with ties averaged (``scipy.stats.rankdata``)."""
    return rankdata(np.asarray(values, dtype=np.float64), method="average")


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney U AUROC; higher scores predict ``label == 1``."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if s.shape != y.shape:
        raise ValueError("scores and labels must have the same size")
    yf = y.astype(np.float64)
    keep = np.isfinite(s) & np.isfinite(yf)
    s, pos = s[keep], yf[keep] > 0
    n_pos = int(pos.sum())
    n_neg = int(len(pos) - n_pos)
    if len(pos) < 2 or n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def bootstrap_auroc_ci(
    reference_scores: Sequence[float],
    other_scores: Sequence[float],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """AUROC for separating ``other`` (label 1) from ``reference`` (label 0).

    Higher scores are interpreted as more likely to be ``other`` (OOD).
    """
    ref = np.asarray(reference_scores, dtype=np.float64).reshape(-1)
    ref = ref[np.isfinite(ref)]
    oth = np.asarray(other_scores, dtype=np.float64).reshape(-1)
    oth = oth[np.isfinite(oth)]
    if not ref.size or not oth.size:
        return {
            "auroc": float("nan"), "ci": [float("nan"), float("nan")],
            "n_reference": int(ref.size), "n_other": int(oth.size),
        }
    scores = np.concatenate([ref, oth])
    labels = np.concatenate([
        np.zeros(ref.size, dtype=np.float64),
        np.ones(oth.size, dtype=np.float64),
    ])
    point = float(auroc(scores, labels))
    rng = np.random.default_rng(int(seed))
    boots: list[float] = []
    for _ in range(int(n_boot)):
        sample_ref = rng.choice(ref, size=ref.size, replace=True)
        sample_oth = rng.choice(oth, size=oth.size, replace=True)
        val = auroc(
            np.concatenate([sample_ref, sample_oth]),
            np.concatenate([
                np.zeros(sample_ref.size, dtype=np.float64),
                np.ones(sample_oth.size, dtype=np.float64),
            ]),
        )
        if math.isfinite(float(val)):
            boots.append(float(val))
    if boots:
        lo, hi = np.quantile(np.asarray(boots), [0.025, 0.975])
        ci = [float(lo), float(hi)]
    else:
        ci = [float("nan"), float("nan")]
    return {
        "auroc": point,
        "ci": ci,
        "n_reference": int(ref.size),
        "n_other": int(oth.size),
    }


def _tie_averaged_risks(
    sorted_uncertainties: np.ndarray, sorted_risks: np.ndarray
) -> np.ndarray:
    """Replace each risk by the mean risk of its exact uncertainty group.

    ``sorted_uncertainties`` must be non-decreasing (ties contiguous); the
    vectorised group reduction matches the reference group-mean semantics
    exactly.
    """
    u = np.asarray(sorted_uncertainties, dtype=np.float64)
    r = np.asarray(sorted_risks, dtype=np.float64)
    if u.size == 0:
        return np.zeros(0, dtype=np.float64)
    starts = np.concatenate(([0], np.flatnonzero(np.diff(u) != 0) + 1))
    counts = np.diff(np.append(starts, u.size))
    group_means = np.add.reduceat(r, starts) / counts
    return np.repeat(group_means, counts)


def _selective_risk_arrays(
    uncertainties: Any, risks: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Selective and oracle risk prefixes over the finite items.

    Ties in uncertainty share their group-mean risk so the result is
    independent of input order.  Returns two empty arrays when no item is
    finite.
    """
    u = np.asarray(uncertainties, dtype=np.float64).reshape(-1)
    r = np.asarray(risks, dtype=np.float64).reshape(-1)
    if u.shape != r.shape:
        raise ValueError("uncertainties and risks must have the same size")
    keep = np.isfinite(u) & np.isfinite(r)
    u, r = u[keep], r[keep]
    if u.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty
    order = np.argsort(u, kind="mergesort")
    tie_risks = _tie_averaged_risks(u[order], r[order])
    prefix = np.arange(1, u.size + 1, dtype=np.float64)
    selective = np.cumsum(tie_risks) / prefix
    oracle = np.cumsum(np.sort(r)) / prefix
    return selective, oracle


def e_aurc(uncertainties: Any, risks: Any) -> float:
    """Excess AURC ``aurc - oracle_aurc`` over finite items.

    Scalar convenience wrapper on the same canonical implementation used by
    :func:`risk_coverage_curve`; returns ``nan`` when no item is finite.
    """
    selective, oracle = _selective_risk_arrays(uncertainties, risks)
    if selective.size == 0:
        return float("nan")
    return float(selective.mean() - oracle.mean())


def risk_coverage_curve(
    uncertainties: np.ndarray,
    risks: np.ndarray,
    *,
    coverages: tuple[float, ...] = (0.5, 0.7, 0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Selective-prediction risk-coverage curve and AURC summary.

    Items are ranked by ascending ``uncertainties``; exact uncertainty ties
    share the group mean risk so results are order-independent.  ``aurc`` is
    the discrete mean over ordered prefixes ``k = 1..N`` of the cumulative
    selective risk; ``e_aurc = aurc - oracle_aurc``; ``random_aurc`` is the
    mean risk of all finite items.
    """
    u = np.asarray(uncertainties, dtype=np.float64).reshape(-1)
    r = np.asarray(risks, dtype=np.float64).reshape(-1)
    if u.shape != r.shape:
        raise ValueError("uncertainties and risks must have the same size")
    keep = np.isfinite(u) & np.isfinite(r)
    u, r = u[keep], r[keep]
    n = len(u)
    keys = [f"{int(round(c * 100))}%" for c in coverages]
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "coverage": empty,
            "selective_risk": empty,
            "oracle_risk": empty,
            "aurc": float("nan"),
            "oracle_aurc": float("nan"),
            "e_aurc": float("nan"),
            "random_aurc": float("nan"),
            "risk_at_coverage": {key: float("nan") for key in keys},
        }
    selective, oracle = _selective_risk_arrays(u, r)
    prefix = np.arange(1, n + 1, dtype=np.float64)
    coverage = prefix / n
    aurc = float(np.mean(selective))
    oracle_aurc = float(np.mean(oracle))
    at: dict[str, float] = {}
    for c, key in zip(coverages, keys, strict=True):
        k = int(np.clip(round(float(c) * n), 1, n))
        at[key] = float(selective[k - 1])
    return {
        "coverage": coverage,
        "selective_risk": selective,
        "oracle_risk": oracle,
        "aurc": aurc,
        "oracle_aurc": oracle_aurc,
        "e_aurc": aurc - oracle_aurc,
        "random_aurc": float(np.mean(r)),
        "risk_at_coverage": at,
    }


def bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    n_groups: int,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI over groups resampled with replacement."""
    if n_groups < 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    values: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, int(n_groups), int(n_groups))
        value = stat_fn(idx)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    if len(values) < 10:
        return float("nan"), float("nan")
    low = float(np.percentile(values, 100.0 * alpha / 2.0))
    high = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def aligned_residue_errors(
    pred: np.ndarray, true: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Per-residue Cα error (Å) after proper Kabsch alignment onto truth.

    ``pred`` has shape ``(L, 3)`` or ``(..., L, 3)``; ``true`` is ``(L, 3)``
    and ``valid`` is ``(L,)``.  Invalid residues are ``nan``.
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    v = np.asarray(valid).reshape(-1) > 0
    if p.ndim < 2 or p.shape[-1] != 3:
        raise ValueError("pred must have shape (L, 3) or (..., L, 3)")
    length = p.shape[-2]
    if t.shape != (length, 3):
        raise ValueError(
            f"true must have shape ({length}, 3), got {t.shape}"
        )
    if v.shape != (length,):
        raise ValueError(
            f"valid must have shape ({length},), got {v.shape}"
        )
    out = np.full(p.shape[:-1], np.nan, dtype=np.float64)
    if length == 0 or not v.any():
        return out
    true_valid = t[v]
    flat = p.reshape(-1, length, 3)
    res = out.reshape(-1, length)
    for k in range(flat.shape[0]):
        aligned = kabsch_align(true_valid, flat[k, v])
        res[k, v] = np.linalg.norm(aligned - true_valid, axis=-1)
    return out


def pairwise_distance_gaussian_nll(
    pred_mean: np.ndarray,
    pred_var: np.ndarray,
    true_dist: np.ndarray,
    pair_mask: np.ndarray,
    *,
    var_floor: float = 1e-2,
) -> dict[str, float]:
    """Mean Gaussian NLL of true pairwise distances under predictions.

    ``pred_mean`` (Å), ``pred_var`` (Å²) and ``true_dist`` (Å) share shape
    ``(..., L, L)``; only entries selected by the boolean ``pair_mask``
    with finite values contribute.  The variance is floored by
    ``var_floor`` (Å²) before scoring, keeping the NLL finite when a
    variance model collapses to zero (e.g. ODE / tau = 0 samples).

    Returns the mean negative log-likelihood in nats, the distance RMSE,
    the RMS z-score, the 95% prediction-interval coverage and the number
    of scored pairs.
    """
    if not np.isfinite(var_floor) or var_floor < 0:
        raise ValueError("var_floor must be finite and non-negative")
    mean = np.asarray(pred_mean, dtype=np.float64)
    var = np.asarray(pred_var, dtype=np.float64)
    true = np.asarray(true_dist, dtype=np.float64)
    mask = np.asarray(pair_mask, dtype=bool)
    mean, var, true, mask = np.broadcast_arrays(mean, var, true, mask)
    mask = (
        mask
        & np.isfinite(mean)
        & np.isfinite(var)
        & np.isfinite(true)
    )
    n_pairs = int(mask.sum())
    if n_pairs == 0:
        nan = float("nan")
        return {
            "nll": nan,
            "rmse_dist_angstrom": nan,
            "rms_z": nan,
            "pi95_coverage": nan,
            "n_pairs": 0,
        }
    scaled = np.maximum(var[mask], 0.0) + float(var_floor)
    err = true[mask] - mean[mask]
    nll_terms = 0.5 * (np.log(2.0 * np.pi * scaled) + err**2 / scaled)
    z = err / np.sqrt(scaled)
    return {
        "nll": float(nll_terms.mean()),
        "rmse_dist_angstrom": float(np.sqrt(np.mean(err**2))),
        "rms_z": float(np.sqrt(np.mean(z**2))),
        "pi95_coverage": float(np.mean(np.abs(z) <= PI95_Z)),
        "n_pairs": n_pairs,
    }


def kfold_indices(n_items: int, n_folds: int, seed: int) -> list[np.ndarray]:
    """Deterministic protein-level K-fold test index splits.

    Permutes ``0..n_items-1`` with ``seed`` and splits the permutation into
    ``min(n_folds, n_items)`` contiguous folds, omitting empty folds.
    """
    n = int(n_items)
    if n <= 0:
        return []
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n)
    effective = max(1, min(int(n_folds), n))
    return [arr for arr in np.array_split(order, effective) if len(arr) > 0]


def _fit_scale_alpha(
    sq_err: np.ndarray,
    var: np.ndarray,
    var_floor: float,
) -> float:
    """Fit one scalar ``alpha > 0`` minimising Gaussian NLL of a*var+eps.

    The objective is 1-D and smooth; a safeguarded Newton iteration on the
    gradient (with a bracket fallback) converges in a handful of passes
    over the flattened pair vectors.
    """
    e = np.asarray(sq_err, dtype=np.float64).ravel()
    v = np.maximum(np.asarray(var, dtype=np.float64).ravel(), 0.0)
    keep = np.isfinite(e) & np.isfinite(v)
    e, v = e[keep], v[keep]
    if e.size == 0:
        return float("nan")
    if not np.any(v > 0.0):
        return 1.0
    eps = float(var_floor)
    v_mean = float(v.mean())
    e_mean = float(e.mean())
    alpha = (
        max((e_mean - eps) / v_mean, 1e-8) if v_mean > 0.0 else 1.0
    )
    lo, hi = 0.0, math.inf
    for _ in range(100):
        scaled = alpha * v + eps
        inv = 1.0 / scaled
        grad = float(np.mean(v * inv - e * v * inv * inv))
        if grad == 0.0:
            break
        if grad < 0.0:
            lo = max(lo, alpha)
        else:
            hi = min(hi, alpha)
        hess = float(
            np.mean(v * v * (2.0 * e - scaled) * inv * inv * inv)
        )
        candidate = alpha - grad / hess if hess > 0.0 else math.nan
        if (
            not np.isfinite(candidate)
            or candidate <= 0.0
            or candidate <= lo
            or candidate >= hi
        ):
            if np.isfinite(hi):
                candidate = (
                    0.5 * (lo + hi) if lo > 0.0 else 0.5 * hi)
            else:
                candidate = alpha * 2.0 if grad < 0.0 else alpha * 0.5
        if abs(candidate - alpha) <= 1e-12 * max(alpha, 1e-12):
            alpha = candidate
            break
        alpha = candidate
    return float(alpha)


def cv_scale_calibrated_nll(
    per_protein_sq_err: Any,
    per_protein_var: Any,
    *,
    var_floor: float = 1e-2,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Protein-level K-fold CV for one global variance scale ``alpha``.

    ``per_protein_sq_err`` and ``per_protein_var`` are equal-length
    sequences whose ``i``-th entries hold the squared distance residuals
    (Å²) and predicted variances (Å²) for protein ``i``.  Each fold fits a
    single scalar ``alpha > 0`` by minimising the train-fold Gaussian NLL
    of ``alpha * var + var_floor``, then scores held-out proteins with
    that fold's alpha.  Returned ``cal_nll``, ``cal_rms_z`` and
    ``cal_pi95_coverage`` are out-of-fold protein-averaged means.
    """
    sq_list = [
        np.asarray(item, dtype=np.float64).ravel()
        for item in per_protein_sq_err
    ]
    var_list = [
        np.asarray(item, dtype=np.float64).ravel()
        for item in per_protein_var
    ]
    if len(sq_list) != len(var_list):
        raise ValueError("sq_err and var must have the same protein count")
    for sq, var in zip(sq_list, var_list, strict=True):
        if sq.shape != var.shape:
            raise ValueError("sq_err and var arrays must match per protein")
    n_proteins = len(sq_list)
    nan = float("nan")
    if n_proteins == 0:
        return {
            "cal_nll": nan,
            "cal_rms_z": nan,
            "cal_pi95_coverage": nan,
            "alpha_mean": nan,
            "alpha_std": nan,
            "n_proteins": 0.0,
            "n_folds": 0.0,
        }
    folds = kfold_indices(n_proteins, n_folds, seed)
    effective_folds = len(folds)
    eps = float(var_floor)
    per_protein_nll = np.full(n_proteins, np.nan, dtype=np.float64)
    per_protein_rms_z = np.full(n_proteins, np.nan, dtype=np.float64)
    per_protein_cov = np.full(n_proteins, np.nan, dtype=np.float64)
    alphas: list[float] = []
    all_idx = np.arange(n_proteins)
    for fold in folds:
        test_idx = np.asarray(fold, dtype=np.int64)
        train_mask = np.ones(n_proteins, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]
        if train_idx.size == 0 or effective_folds == 1:
            train_idx = test_idx
            test_idx = np.asarray(all_idx, dtype=np.int64)
        train_sq = np.concatenate([sq_list[i] for i in train_idx])
        train_var = np.concatenate([var_list[i] for i in train_idx])
        alpha = _fit_scale_alpha(train_sq, train_var, eps)
        alphas.append(alpha)
        for i in test_idx:
            scaled = alpha * np.maximum(var_list[i], 0.0) + eps
            keep = np.isfinite(sq_list[i]) & np.isfinite(scaled)
            if not keep.any():
                continue
            sq = sq_list[i][keep]
            sc = scaled[keep]
            per_protein_nll[i] = 0.5 * float(
                np.mean(np.log(2.0 * np.pi * sc) + sq / sc))
            per_protein_rms_z[i] = float(
                np.sqrt(np.mean(sq / sc)))
            per_protein_cov[i] = float(
                np.mean(np.sqrt(sq) <= PI95_Z * np.sqrt(sc)))
    alpha_arr = np.asarray(
        [a for a in alphas if np.isfinite(a)], dtype=np.float64)
    return {
        "cal_nll": float(np.nanmean(per_protein_nll)),
        "cal_rms_z": float(np.nanmean(per_protein_rms_z)),
        "cal_pi95_coverage": float(np.nanmean(per_protein_cov)),
        "alpha_mean": (
            float(alpha_arr.mean()) if alpha_arr.size else nan),
        "alpha_std": (
            float(alpha_arr.std(ddof=1))
            if alpha_arr.size > 1
            else (0.0 if alpha_arr.size else nan)),
        "n_proteins": float(n_proteins),
        "n_folds": float(len(folds)),
    }
