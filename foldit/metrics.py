"""Structure metrics and small numpy helpers."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

BOND_LEN = 3.80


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
