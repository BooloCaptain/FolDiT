"""Structure metrics and small numpy helpers."""

from __future__ import annotations

from typing import Optional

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
