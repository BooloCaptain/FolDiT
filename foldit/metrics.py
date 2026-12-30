"""Structure metrics and small numpy helpers."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np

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


def kabsch_align(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Rigid-body align candidate onto reference (proper rotation)."""
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    ref_c = reference - reference.mean(axis=0)
    cand_c = candidate - candidate.mean(axis=0)
    u, _, vh = np.linalg.svd(cand_c.T @ ref_c)
    rot = u @ vh
    if np.linalg.det(rot) < 0:
        vh[-1, :] *= -1
        rot = u @ vh
    return cand_c @ rot + reference.mean(axis=0)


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
    dists = np.linalg.norm(pred_coords[:, None] - pred_coords[None], axis=-1)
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
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    a, b = a[m], b[m]
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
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


def mean_ignore_nan(values) -> float:
    vals = [v for v in values if v == v]
    return float(np.mean(vals)) if vals else float("nan")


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
    d_true = np.linalg.norm(t[:, None, :] - t[None, :, :], axis=-1)
    neighbours = (
        (v[:, None] & v[None, :])
        & ~np.eye(length, dtype=bool)
        & (d_true < float(cutoff))
    )
    counts = neighbours.sum(axis=1)
    if counts.max() <= 0:
        return out
    d_pred = np.linalg.norm(
        p[..., :, None, :] - p[..., None, :, :], axis=-1
    )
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
    """Return 1-based ranks with ties averaged."""
    ordered = np.asarray(values, dtype=np.float64)
    n = len(ordered)
    order = np.argsort(ordered, kind="mergesort")
    sorted_values = ordered[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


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
    """Replace each risk by the mean risk of its exact uncertainty group."""
    out = np.empty_like(sorted_risks, dtype=np.float64)
    n = len(sorted_uncertainties)
    i = 0
    while i < n:
        j = i + 1
        while (
            j < n
            and sorted_uncertainties[j] == sorted_uncertainties[i]
        ):
            j += 1
        out[i:j] = float(np.mean(sorted_risks[i:j]))
        i = j
    return out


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
    order = np.argsort(u, kind="mergesort")
    tie_risks = _tie_averaged_risks(u[order], r[order])
    prefix = np.arange(1, n + 1, dtype=np.float64)
    selective = np.cumsum(tie_risks) / prefix
    oracle = np.cumsum(np.sort(r)) / prefix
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
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n_proteins)
    effective_folds = max(1, min(int(n_folds), n_proteins))
    folds = [
        arr for arr in np.array_split(order, effective_folds)
        if len(arr) > 0
    ]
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
