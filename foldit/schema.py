"""Canonical metric identifiers and legacy-archive compatibility helpers.

Every ambiguous metric/archive identifier has one canonical name.  Legacy
``evaluate.py`` outputs (``summary.json``, ``per_protein.json``,
``samples.npz``) are read through :func:`normalize_metrics` and
:func:`load_samples_archive`, which map legacy keys to canonical ones in
memory without ever mutating files on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import (
    calculate_tm_score,
    kabsch_align,
    per_residue_lddt_hard,
)

#: Legacy scalar JSON keys mapped to canonical scalar names.
SCALAR_ALIASES: dict[str, str] = {
    "lddt_ca": "lddt_ca_smooth_medoid",
    "tm_mirror_inv": "tm_mirror_inv_mean",
    "rmsd": "rmsd_medoid_angstrom",
    "bond_len_err": "bond_len_err_angstrom",
    "clash": "clash_excess_per_res_angstrom",
    "sigma_bar_d": "pairwise_dist_std_mean_angstrom",
    "rmsf": "rmsf_mean_angstrom",
}

#: Canonical scalar per-protein keys produced by :mod:`foldit.evaluate`.
CANONICAL_SCALAR_KEYS: tuple[str, ...] = (
    "tm_mean",
    "tm_medoid",
    "tm_oracle",
    "tm_std",
    "tm_mirror_inv_mean",
    "mirror_flip_pct",
    "gdt_ts",
    "rmsd_medoid_angstrom",
    "bond_len_err_angstrom",
    "clash_excess_per_res_angstrom",
    "chirality_right_pct",
    "pairwise_dist_std_mean_angstrom",
    "rmsf_mean_angstrom",
    "lddt_ca_smooth_medoid",
    "lddt_ca_hard_medoid",
    "lddt_ca_hard_mean",
)


def read_manifest_members(
    manifest_path: Path | str,
) -> list[dict[str, Any]]:
    """Read manifest member entries with the manifest directory attached."""
    manifest_path = Path(manifest_path)
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    members = manifest.get("members") or []
    out: list[dict[str, Any]] = []
    for member in members:
        entry = dict(member)
        entry.setdefault("root", str(manifest_path.parent))
        out.append(entry)
    return out


def normalize_metrics(values: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``values`` with legacy scalar keys mapped to canonical names."""
    out = dict(values)
    for legacy, canonical in SCALAR_ALIASES.items():
        if legacy in out:
            value = out.pop(legacy)
            out.setdefault(canonical, value)
    return out


def normalize_per_protein(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize a per-protein record list into canonical scalar keys."""
    return [normalize_metrics(record) for record in records]


def read_summary_json(path: Path | str) -> dict[str, Any]:
    """Read and normalize an evaluation ``summary.json``."""
    with open(Path(path)) as fh:
        return normalize_metrics(json.load(fh))


def read_per_protein_json(path: Path | str) -> list[dict[str, Any]]:
    """Read and normalize an evaluation ``per_protein.json``."""
    with open(Path(path)) as fh:
        return normalize_per_protein(json.load(fh))


def off_diagonal_upper_mean(matrix: np.ndarray) -> float:
    """Mean of finite strict-upper-triangle entries (self-pairs excluded)."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] < 2:
        return float("nan")
    rows, cols = np.triu_indices(m.shape[0], k=1)
    vals = m[rows, cols]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def _compute_lddt_hard(
    coords: np.ndarray,
    true: np.ndarray,
    valid: np.ndarray,
    cutoff: float,
    thresholds: tuple[float, ...],
) -> np.ndarray:
    """Compute canonical hard per-residue lDDT for every (protein, draw)."""
    n, k, lmax = coords.shape[:3]
    out = np.full((n, k, lmax), np.nan, dtype=np.float32)
    for i in range(n):
        values = per_residue_lddt_hard(
            coords[i],
            true[i],
            valid[i],
            cutoff=cutoff,
            thresholds=thresholds,
        )
        out[i] = values.astype(np.float32)
    return out


def _compute_tm_vs_true(
    coords: np.ndarray, true: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Compute per-draw TM-score (SO(3) Kabsch) against ``true``."""
    n, k = coords.shape[:2]
    out = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        mask = valid[i]
        target = true[i][mask]
        for j in range(k):
            aligned = kabsch_align(target, coords[i, j][mask])
            out[i, j] = calculate_tm_score(aligned, target)
    return out


def load_samples_archive(
    path: Path | str,
    *,
    cutoff: float = 15.0,
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    compute_lddt_hard: bool = False,
    compute_tm: bool = False,
) -> dict[str, Any]:
    """Load ``samples.npz`` into canonical keys (legacy names accepted).

    The returned dictionary always has ``coords`` (``float32``), ``valid``
    (bool), ``true`` (``float32`` masked to zero on invalid residues, or
    ``None`` when absent), ``lddt_smooth``, ``lddt_hard``, ``rmsf``,
    ``tm_vs_true``, ``medoid``, ``ids``, ``chains``, ``lengths``,
    ``checkpoint`` and ``seed``.  Legacy ``lddt`` / ``tm`` arrays are accepted
    as ``lddt_smooth`` / ``tm_vs_true``.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid = np.asarray(data["valid"]) > 0
        true = None
        if "true" in files:
            candidate = np.asarray(data["true"], dtype=np.float32)
            masked = np.where(valid[..., None], candidate, 0.0)
            if np.isfinite(masked).any():
                true = masked.astype(np.float32)
        lddt_smooth = None
        if "lddt_smooth" in files:
            lddt_smooth = np.asarray(data["lddt_smooth"], dtype=np.float32)
        elif "lddt" in files:
            lddt_smooth = np.asarray(data["lddt"], dtype=np.float32)
        lddt_hard = None
        if "lddt_hard" in files:
            lddt_hard = np.asarray(data["lddt_hard"], dtype=np.float32)
        rmsf = None
        if "rmsf" in files:
            rmsf = np.asarray(data["rmsf"], dtype=np.float32)
        tm = None
        if "tm_vs_true" in files:
            tm = np.asarray(data["tm_vs_true"], dtype=np.float32)
        elif "tm" in files:
            tm = np.asarray(data["tm"], dtype=np.float32)
        medoid = None
        if "medoid" in files:
            medoid = np.asarray(data["medoid"], dtype=np.int32)
        ids = [str(x) for x in data["ids"]]
        chains = [str(x) for x in data["chains"]]
        if "lengths" in files:
            lengths = np.asarray(data["lengths"], dtype=np.int64)
        else:
            lengths = valid.sum(axis=1).astype(np.int64)
        checkpoint = str(data["checkpoint"]) if "checkpoint" in files else ""
        seed = int(data["seed"]) if "seed" in files else None
    if compute_lddt_hard and lddt_hard is None and true is not None:
        lddt_hard = _compute_lddt_hard(
            coords, true, valid, cutoff, thresholds
        )
    if compute_tm and tm is None and true is not None:
        tm = _compute_tm_vs_true(coords, true, valid)
    if medoid is None:
        medoid = np.zeros(len(ids), dtype=np.int32)
    return {
        "path": path,
        "coords": coords,
        "valid": valid,
        "true": true,
        "lddt_smooth": lddt_smooth,
        "lddt_hard": lddt_hard,
        "rmsf": rmsf,
        "tm_vs_true": tm,
        "medoid": medoid,
        "ids": ids,
        "chains": chains,
        "lengths": lengths,
        "checkpoint": checkpoint,
        "seed": seed,
        "cutoff": float(cutoff),
        "thresholds": tuple(float(c) for c in thresholds),
    }
