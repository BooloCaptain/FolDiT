"""Reusable four/five-way UQ baseline comparison engine.

Consumes the completed ``valid`` split (``tau = 1.0``) artifacts:

* Deep Ensemble ``M=10 x K=25`` archives (read-only reference)
* Matched-budget Single-Model Spread ``model_00`` ``K=250`` archive
* Locked-Mask MC Dropout ``M=10 x K=25`` archives
* Frozen-Trunk pLDDT heads ``SF1`` and ``SF2`` (K=1 and K=25 mean) outputs

Computes standardized per-method metrics, selective-prediction / ROC curves,
paired protein-level bootstrap differences and extended-chain failure rows,
writing ``comparison_summary.json`` and ``comparison_summary.csv``.  The
module is split-independent: pass the ``test`` split directories in Step 4.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .metrics import (
    auroc,
    pairwise_distance_gaussian_nll,
    pairwise_tm,
    cv_scale_calibrated_nll,
    risk_coverage_curve,
    spearman,
)
from .plddt import calibration_stats
from .schema import (
    load_samples_archive,
    off_diagonal_upper_mean,
    read_summary_json,
)
from .uncertainty import decompose_uncertainty

METHOD_KEYS: tuple[str, ...] = (
    "deep_ensemble",
    "single_model",
    "mc_dropout",
    "plddt_sf1_k1",
    "plddt_sf1_k25",
    "plddt_sf2_k1",
    "plddt_sf2_k25",
)

BOOTSTRAP_METRICS: tuple[str, ...] = (
    "across_protein_rho",
    "pooled_residue_rho",
    "within_chain_median_rho",
    "protein_e_aurc",
    "residue_e_aurc",
    "auroc_tm50",
    "auroc_res_lddt60",
    "local_nll",
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class MethodEval:
    key: str
    label: str
    short_label: str
    family: str
    n_draws: int
    ids: list[str]
    chains: list[str]
    lengths: np.ndarray
    valid: np.ndarray
    protein_unc: np.ndarray
    protein_tm: np.ndarray
    protein_tm_selected: np.ndarray
    protein_hard_lddt: np.ndarray
    residue_unc: np.ndarray
    residue_hard_lddt: np.ndarray
    nll_summary: dict[str, Any] | None = None
    local_nll_protein: np.ndarray | None = None
    calibration: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Archive discovery and loading
# ---------------------------------------------------------------------------


def _discover_archives(directory: Path) -> list[Path]:
    directory = Path(directory)
    found = sorted(
        directory.glob("model_*/samples.npz"),
        key=lambda p: p.parent.name)
    if found:
        return found
    single = directory / "samples.npz"
    return [single] if single.is_file() else []


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    sq = np.einsum("...i,...i->...", x, x)
    d2 = sq[..., :, None] + sq[..., None, :] - 2.0 * np.einsum(
        "...ij,...kj->...ik", x, x)
    d2 = np.maximum(d2, 0.0)
    d = np.sqrt(d2)
    return d


def _local_neighbor_mean(
    matrix: np.ndarray, mean_distance: np.ndarray, cutoff: float
) -> np.ndarray:
    length = matrix.shape[0]
    neighbours = (mean_distance <= float(cutoff)) & ~np.eye(
        length, dtype=bool)
    counts = neighbours.sum(axis=1)
    sums = (matrix * neighbours).sum(axis=1)
    return np.divide(
        sums,
        counts,
        out=np.full(length, np.nan, dtype=np.float64),
        where=counts > 0,
    )


def _load_archive_set(
    paths: Sequence[Path],
    *,
    cutoff: float,
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    if not paths:
        raise FileNotFoundError("No sample archives found")
    loaded = [
        load_samples_archive(
            path, cutoff=cutoff, thresholds=thresholds,
            compute_lddt_hard=True, compute_tm=True)
        for path in paths
    ]
    ref = loaded[0]
    for arch in loaded[1:]:
        if (
            arch["ids"] != ref["ids"]
            or arch["chains"] != ref["chains"]
            or not np.array_equal(arch["valid"], ref["valid"])
            or not np.array_equal(arch["lengths"], ref["lengths"])
        ):
            raise ValueError("Archives do not share the same protein list")
    if ref["true"] is None or ref["lddt_hard"] is None:
        raise ValueError("Archives require ground truth and lddt_hard")
    coords = np.stack([a["coords"] for a in loaded], axis=0)
    lddt = np.stack(
        [np.asarray(a["lddt_hard"], dtype=np.float32) for a in loaded],
        axis=0)
    tm = np.stack(
        [np.asarray(a["tm_vs_true"], dtype=np.float32) for a in loaded],
        axis=0)
    medoids = np.stack(
        [np.asarray(a["medoid"], dtype=np.int64) for a in loaded],
        axis=0)
    rmsf = None
    if all(a["rmsf"] is not None for a in loaded):
        rmsf = np.stack(
            [np.asarray(a["rmsf"], dtype=np.float32) for a in loaded],
            axis=0)
    return {
        "loaded": loaded,
        "M": len(loaded),
        "K": int(ref["coords"].shape[1]),
        "N": len(ref["ids"]),
        "lmax": int(ref["coords"].shape[2]),
        "ids": [str(x) for x in ref["ids"]],
        "chains": [str(x) for x in ref["chains"]],
        "lengths": np.asarray(ref["lengths"], dtype=np.int64),
        "valid": np.asarray(ref["valid"], dtype=bool),
        "true": np.asarray(ref["true"], dtype=np.float32),
        "coords": coords,
        "lddt": lddt,
        "tm": tm,
        "medoids": medoids,
        "rmsf": rmsf,
    }


def load_distance_method(
    paths: Sequence[Path],
    *,
    key: str,
    label: str,
    short_label: str,
    cutoff: float,
    thresholds: tuple[float, ...],
    var_floor: float = 1e-2,
    n_folds: int = 5,
    seed: int = 42,
) -> MethodEval:
    data = _load_archive_set(
        paths, cutoff=cutoff, thresholds=thresholds)
    M, K, N, lmax = data["M"], data["K"], data["N"], data["lmax"]
    total_draws = M * K
    valid = data["valid"]
    coords_stack = data["coords"]
    lddt_stack = data["lddt"]
    tm_stack = data["tm"]
    medoid_stack = data["medoids"]
    true_all = data["true"]
    protein_unc = np.full(N, np.nan, dtype=np.float64)
    protein_tm = np.full(N, np.nan, dtype=np.float64)
    protein_tm_selected = np.full(N, np.nan, dtype=np.float64)
    protein_hard_lddt = np.full(N, np.nan, dtype=np.float64)
    residue_unc = np.full((N, lmax), np.nan, dtype=np.float64)
    residue_lddt = np.full((N, lmax), np.nan, dtype=np.float64)
    extra_arrays = {
        "tm_oracle": np.full(N, np.nan, dtype=np.float64),
        "global_epistemic": np.full(N, np.nan, dtype=np.float64),
        "global_aleatoric": np.full(N, np.nan, dtype=np.float64),
        "local_epistemic": np.full(N, np.nan, dtype=np.float64),
        "local_aleatoric": np.full(N, np.nan, dtype=np.float64),
        "rmsf": np.full(N, np.nan, dtype=np.float64),
    }
    nll_vals: dict[str, dict[str, list[float]]] = {
        "global": {"nll": [], "rms_z": [], "pi95": [], "rmse": [],
                   "n_pairs": []},
        "local": {"nll": [], "rms_z": [], "pi95": [], "rmse": [],
                  "n_pairs": []},
    }
    sq_pairs: dict[str, list[np.ndarray]] = {"global": [], "local": []}
    var_pairs: dict[str, list[np.ndarray]] = {"global": [], "local": []}
    local_nll_protein = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        mask = valid[i]
        idx = np.flatnonzero(mask)
        lv = len(idx)
        if lv < 2:
            continue
        coords_i = coords_stack[:, i].reshape(
            total_draws, lmax, 3)[:, idx, :].astype(np.float64)
        true_i = true_all[i][idx].astype(np.float64)
        d_true = _pairwise_distances(true_i)[0]
        if M >= 2:
            x = coords_i.reshape(M, K, lv, 3)
            scores = decompose_uncertainty(x, cutoff=cutoff)
            var_total = np.asarray(
                scores["total_unbiased"], dtype=np.float64)
            mu = np.asarray(scores["mean_distance"], dtype=np.float64)
            global_unc = off_diagonal_upper_mean(
                scores["between_unbiased"])
            local_vec = np.asarray(
                scores["local_between_unbiased"], dtype=np.float64)
            extra_arrays["global_epistemic"][i] = global_unc
            extra_arrays["global_aleatoric"][i] = off_diagonal_upper_mean(
                scores["within_unbiased"])
            extra_arrays["local_epistemic"][i] = float(
                np.nanmean(local_vec))
            extra_arrays["local_aleatoric"][i] = float(np.nanmean(
                scores["local_within_unbiased"]))
        else:
            distances = _pairwise_distances(coords_i)
            mu = distances.mean(axis=0)
            var_total = (
                distances.var(axis=0, ddof=1)
                if distances.shape[0] > 1
                else np.zeros((lv, lv), dtype=np.float64))
            global_unc = off_diagonal_upper_mean(var_total)
            local_vec = _local_neighbor_mean(var_total, mu, cutoff)
            extra_arrays["global_epistemic"][i] = global_unc
            extra_arrays["global_aleatoric"][i] = global_unc
            extra_arrays["local_epistemic"][i] = float(
                np.nanmean(local_vec))
            extra_arrays["local_aleatoric"][i] = float(
                np.nanmean(local_vec))
        protein_unc[i] = float(global_unc)
        residue_unc[i, idx] = np.asarray(local_vec, dtype=np.float64)

        tm_draws = tm_stack[:, i].reshape(total_draws).astype(np.float64)
        protein_tm[i] = float(np.nanmean(tm_draws))
        extra_arrays["tm_oracle"][i] = float(np.nanmax(tm_draws))
        if M >= 2:
            candidates = np.stack([
                coords_stack[m, i, int(medoid_stack[m, i]), idx, :]
                for m in range(M)
            ], axis=0)
            pair_mat = pairwise_tm(candidates)
            best_m = int(np.argmax(pair_mat.sum(axis=1)))
            sel_idx = best_m * K + int(medoid_stack[best_m, i])
            protein_tm_selected[i] = float(tm_draws[sel_idx])
        else:
            sel_idx = int(medoid_stack[0, i])
            protein_tm_selected[i] = float(tm_draws[sel_idx])
        lddt_draws = lddt_stack[:, i].reshape(
            total_draws, lmax)[:, idx].astype(np.float64)
        protein_hard_lddt[i] = float(np.nanmean(lddt_draws))
        residue_lddt[i, idx] = np.nanmean(lddt_draws, axis=0)
        if data["rmsf"] is not None:
            rmsf_i = data["rmsf"][:, i, :][:, idx]
            extra_arrays["rmsf"][i] = float(np.nanmean(rmsf_i))

        upper = np.triu(np.ones((lv, lv), dtype=bool), k=1)
        region_masks = {
            "global": upper,
            "local": upper & (d_true < float(cutoff)),
        }
        for region, pair_mask in region_masks.items():
            if not pair_mask.any():
                continue
            stats = pairwise_distance_gaussian_nll(
                mu, var_total, d_true, pair_mask, var_floor=var_floor)
            nll_vals[region]["nll"].append(float(stats["nll"]))
            nll_vals[region]["rms_z"].append(float(stats["rms_z"]))
            nll_vals[region]["pi95"].append(
                float(stats["pi95_coverage"]))
            nll_vals[region]["rmse"].append(
                float(stats["rmse_dist_angstrom"]))
            nll_vals[region]["n_pairs"].append(int(stats["n_pairs"]))
            sq = (d_true - mu) ** 2
            sq_pairs[region].append(
                np.asarray(sq[pair_mask], dtype=np.float64))
            var_pairs[region].append(
                np.asarray(var_total[pair_mask], dtype=np.float64))
            if region == "local":
                local_nll_protein[i] = float(stats["nll"])
    nll_regions: dict[str, Any] = {}
    for region in ("global", "local"):
        block_vals = nll_vals[region]
        raw_nll = np.asarray(block_vals["nll"], dtype=np.float64)
        entry = {
            "nll": float(np.nanmean(raw_nll)) if raw_nll.size else np.nan,
            "median_nll": (
                float(np.nanmedian(raw_nll)) if raw_nll.size else np.nan),
            "rms_z": float(np.nanmean(block_vals["rms_z"]))
            if block_vals["rms_z"] else np.nan,
            "pi95_coverage": float(np.nanmean(block_vals["pi95"]))
            if block_vals["pi95"] else np.nan,
            "rmse_dist_angstrom": float(np.nanmean(block_vals["rmse"]))
            if block_vals["rmse"] else np.nan,
            "n_pairs_mean": float(np.nanmean(block_vals["n_pairs"]))
            if block_vals["n_pairs"] else np.nan,
            "n_proteins": int(raw_nll.size),
        }
        if sq_pairs[region]:
            cv = cv_scale_calibrated_nll(
                sq_pairs[region], var_pairs[region],
                var_floor=var_floor, n_folds=n_folds, seed=seed)
            entry.update({
                "cal_nll": float(cv["cal_nll"]),
                "cal_rms_z": float(cv["cal_rms_z"]),
                "cal_pi95_coverage": float(cv["cal_pi95_coverage"]),
                "alpha_mean": float(cv["alpha_mean"]),
                "alpha_std": float(cv["alpha_std"]),
            })
        nll_regions[region] = entry
    nll_summary = {
        "var_floor": float(var_floor),
        "floors": [float(var_floor)],
        "regions": nll_regions,
    }
    return MethodEval(
        key=key,
        label=label,
        short_label=short_label,
        family="distance",
        n_draws=int(total_draws),
        ids=list(data["ids"]),
        chains=list(data["chains"]),
        lengths=data["lengths"],
        valid=valid,
        protein_unc=protein_unc,
        protein_tm=protein_tm,
        protein_tm_selected=protein_tm_selected,
        protein_hard_lddt=protein_hard_lddt,
        residue_unc=residue_unc,
        residue_hard_lddt=residue_lddt,
        nll_summary=nll_summary,
        local_nll_protein=local_nll_protein,
        calibration=None,
        extra={"arrays": extra_arrays},
    )


def _find_plddt_npz(plddt_dir: Path) -> tuple[Path, Path | None]:
    plddt_dir = Path(plddt_dir)
    candidates = (
        plddt_dir / "eval_valid" / "plddt_valid.npz",
        plddt_dir / "plddt_valid.npz",
    )
    for path in candidates:
        if path.is_file():
            summary = path.parent / "plddt_eval_summary.json"
            return path, summary if summary.is_file() else None
    raise FileNotFoundError(
        f"No plddt_valid.npz found under {plddt_dir}")


def load_plddt_methods(
    plddt_dir: Path | str,
    *,
    ref_ids: Sequence[str],
    ref_chains: Sequence[str],
    ref_lengths: Sequence[int],
    ref_valid: np.ndarray,
) -> dict[str, MethodEval]:
    plddt_dir = Path(plddt_dir)
    npz_path, summary_path = _find_plddt_npz(plddt_dir)
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    ids = [str(x) for x in arrays["ids"]]
    chains = [str(x) for x in arrays["chains"]]
    lengths = np.asarray(arrays["lengths"], dtype=np.int64)
    valid = np.asarray(arrays["valid"], dtype=bool)
    if ids != list(ref_ids) or chains != list(ref_chains):
        raise ValueError("pLDDT eval proteins do not match reference ids")
    if not np.array_equal(lengths, np.asarray(ref_lengths)):
        raise ValueError("pLDDT eval lengths do not match reference")
    if valid.shape != ref_valid.shape:
        raise ValueError("pLDDT eval valid mask shape mismatch")
    summary_doc: dict[str, Any] = {}
    if summary_path is not None:
        with open(summary_path) as fh:
            summary_doc = json.load(fh)
    out: dict[str, MethodEval] = {}
    specs = (
        ("sf1", "k1", "plddt_sf1_k1",
         "Frozen-Trunk pLDDT SF1 (seq, K=1)", "pLDDT SF1 K=1", 1),
        ("sf1", "k25", "plddt_sf1_k25",
         "Frozen-Trunk pLDDT SF1 (seq, K=25 mean)",
         "pLDDT SF1 K=25", 25),
        ("sf2", "k1", "plddt_sf2_k1",
         "Frozen-Trunk pLDDT SF2 (pair+tri, K=1)", "pLDDT SF2 K=1", 1),
        ("sf2", "k25", "plddt_sf2_k25",
         "Frozen-Trunk pLDDT SF2 (pair+tri, K=25 mean)",
         "pLDDT SF2 K=25", 25),
    )
    for head, variant, key, label, short_label, n_draws in specs:
        plddt_prot = np.asarray(
            arrays[f"{head}_plddt_prot_{variant}"],
            dtype=np.float64)
        plddt_res = np.asarray(
            arrays[f"{head}_plddt_res_{variant}"], dtype=np.float64)
        hard_lddt_prot = np.asarray(
            arrays[f"hard_lddt_prot_{variant}"], dtype=np.float64)
        hard_lddt_res = np.asarray(
            arrays[f"hard_lddt_res_{variant}"], dtype=np.float64)
        tm = np.asarray(arrays[f"tm_{variant}"], dtype=np.float64)
        if variant == "k25" and f"{head}_k25_selected_tm" in arrays:
            selected_tm = np.asarray(
                arrays[f"{head}_k25_selected_tm"], dtype=np.float64)
        else:
            selected_tm = tm.copy()
        residue_unc = np.where(valid, 1.0 - plddt_res, np.nan)
        residue_lddt = np.where(valid, hard_lddt_res, np.nan)
        calibration: dict[str, Any] = {}
        cal_from_summary = (
            ((summary_doc.get("calibration") or {}).get(head) or {})
            .get(variant))
        if isinstance(cal_from_summary, Mapping):
            calibration = dict(cal_from_summary)
        else:
            res_stats = calibration_stats(
                plddt_res, hard_lddt_res, valid, n_bins=10)
            prot_stats = calibration_stats(
                plddt_prot, hard_lddt_prot, None, n_bins=10)
            ce_key = f"{head}_ce50_{variant}"
            ce_arr = (
                np.asarray(arrays[ce_key], dtype=np.float64)
                if ce_key in arrays else np.array([np.nan]))
            finite_ce = ce_arr[np.isfinite(ce_arr)]
            calibration = {
                "residue": res_stats,
                "protein": prot_stats,
                "ce50_nats_mean": (
                    float(finite_ce.mean()) if finite_ce.size
                    else float("nan")),
                "ce50_nats_median": (
                    float(np.median(finite_ce)) if finite_ce.size
                    else float("nan")),
            }
        extra_arrays = {
            "plddt_protein": plddt_prot,
            "hard_lddt_protein": hard_lddt_prot,
        }
        out[key] = MethodEval(
            key=key,
            label=label,
            short_label=short_label,
            family="plddt",
            n_draws=int(n_draws),
            ids=ids,
            chains=chains,
            lengths=lengths,
            valid=valid,
            protein_unc=1.0 - plddt_prot,
            protein_tm=tm.copy(),
            protein_tm_selected=selected_tm,
            protein_hard_lddt=hard_lddt_prot,
            residue_unc=residue_unc,
            residue_hard_lddt=residue_lddt,
            nll_summary=None,
            local_nll_protein=None,
            calibration=calibration,
            extra={"arrays": extra_arrays},
        )
    return out


# ---------------------------------------------------------------------------
# Summary metrics, curves, ROC
# ---------------------------------------------------------------------------


def _compact_curve(
    coverage: np.ndarray, risk: np.ndarray, *, max_points: int = 80
) -> dict[str, list[float]]:
    cov = np.asarray(coverage, dtype=np.float64)
    val = np.asarray(risk, dtype=np.float64)
    if cov.size == 0 or val.size == 0:
        return {"coverage": [], "risk": []}
    count = min(int(cov.size), int(max_points), 2)
    idx = np.unique(np.linspace(0, cov.size - 1, count).astype(int))
    return {
        "coverage": cov[idx].tolist(),
        "risk": val[idx].tolist(),
    }


def _roc_curve(
    scores: Any, labels: Any, *, max_points: int = 100
) -> dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1).astype(bool)
    keep = np.isfinite(s)
    s = s[keep]
    y = y[keep]
    auc = auroc(s, y)
    if not np.isfinite(auc) or len(s) == 0:
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": float("nan")}
    order = np.argsort(-s, kind="mergesort")
    ys = y[order].astype(np.float64)
    pos = float(ys.sum())
    neg = float(len(ys) - pos)
    if pos <= 0 or neg <= 0:
        return {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": float("nan")}
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    fpr = np.concatenate([[0.0], fp / neg])
    tpr = np.concatenate([[0.0], tp / pos])
    points = np.column_stack([fpr, tpr])
    # Keep only points where the curve changes.
    changed = np.ones(len(points), dtype=bool)
    if len(points) > 2:
        changed[1:-1] = (
            (points[1:-1] != points[:-2]).any(axis=1)
            | (points[1:-1] != points[2:]).any(axis=1))
    points = points[changed]
    if len(points) > int(max_points):
        idx = np.unique(np.linspace(
            0, len(points) - 1, int(max_points)).astype(int))
        points = points[idx]
    return {
        "fpr": points[:, 0].tolist(),
        "tpr": points[:, 1].tolist(),
        "auc": float(auc),
    }


def _fast_auroc(scores: Any, labels: Any) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    yb = np.asarray(labels).ravel().astype(bool)
    keep = np.isfinite(s)
    s = s[keep]
    yb = yb[keep]
    n = s.size
    n_pos = int(yb.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inv, counts = np.unique(
        s, return_inverse=True, return_counts=True)
    avg = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = avg[inv]
    ustat = float(ranks[yb].sum()) - n_pos * (n_pos + 1) / 2.0
    return float(ustat / (n_pos * n_neg))


def _fast_e_aurc(unc: Any, risk: Any) -> float:
    u = np.asarray(unc, dtype=np.float64).ravel()
    r = np.asarray(risk, dtype=np.float64).ravel()
    keep = np.isfinite(u) & np.isfinite(r)
    u = u[keep]
    r = r[keep]
    n = u.size
    if n == 0:
        return float("nan")
    order = np.argsort(u, kind="mergesort")
    us = u[order]
    rs = r[order]
    boundaries = np.flatnonzero(np.diff(us) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    counts = np.diff(np.append(starts, n))
    group_means = np.add.reduceat(rs, starts) / counts
    tie_risks = np.repeat(group_means, counts)
    prefix = np.arange(1, n + 1, dtype=np.float64)
    selective = np.cumsum(tie_risks) / prefix
    oracle = np.cumsum(np.sort(r)) / prefix
    return float(selective.mean() - oracle.mean())


def _within_chain_rhos(method: MethodEval) -> np.ndarray:
    N = len(method.ids)
    rhos = np.full(N, np.nan, dtype=np.float64)
    for i in range(N):
        idx = np.flatnonzero(method.valid[i])
        if len(idx) < 3:
            continue
        u = method.residue_unc[i, idx]
        err = 1.0 - method.residue_hard_lddt[i, idx]
        keep = np.isfinite(u) & np.isfinite(err)
        if int(keep.sum()) < 3:
            continue
        rhos[i] = spearman(u[keep], err[keep])
    return rhos


def summarize_method(method: MethodEval, *, seed: int = 42) -> dict[str, Any]:
    valid = method.valid
    N = len(method.ids)
    unc_flat = np.asarray(method.residue_unc[valid], dtype=np.float64)
    lddt_flat = np.asarray(
        method.residue_hard_lddt[valid], dtype=np.float64)
    keep = np.isfinite(unc_flat) & np.isfinite(lddt_flat)
    unc_flat_f = unc_flat[keep]
    risk_flat = 1.0 - lddt_flat[keep]
    protein_risk = 1.0 - np.asarray(method.protein_tm, dtype=np.float64)
    prot_curve = risk_coverage_curve(
        np.asarray(method.protein_unc, dtype=np.float64), protein_risk)
    res_curve = risk_coverage_curve(unc_flat_f, risk_flat)
    rhos = _within_chain_rhos(method)
    finite_rhos = rhos[np.isfinite(rhos)]
    summary: dict[str, Any] = {
        "n_proteins": int(N),
        "n_residues": int(keep.sum()),
        "tm_mean": float(np.nanmean(method.protein_tm)),
        "tm_selected": float(np.nanmean(method.protein_tm_selected)),
        "hard_lddt_mean": float(np.nanmean(method.protein_hard_lddt)),
        "across_protein_rho": float(spearman(
            np.asarray(method.protein_unc, dtype=np.float64),
            protein_risk)),
        "pooled_residue_rho": float(spearman(unc_flat_f, risk_flat)),
        "within_chain_median_rho": (
            float(np.median(finite_rhos)) if finite_rhos.size
            else float("nan")),
        "within_chain_mean_rho": (
            float(finite_rhos.mean()) if finite_rhos.size
            else float("nan")),
        "within_chain_fraction_positive": (
            float((finite_rhos > 0).mean()) if finite_rhos.size
            else float("nan")),
        "retained_tm_80": float(
            1.0 - prot_curve["risk_at_coverage"].get("80%", np.nan)),
        "protein_aurc": float(prot_curve["aurc"]),
        "protein_oracle_aurc": float(prot_curve["oracle_aurc"]),
        "protein_e_aurc": float(prot_curve["e_aurc"]),
        "protein_random_aurc": float(prot_curve["random_aurc"]),
        "residue_aurc": float(res_curve["aurc"]),
        "residue_oracle_aurc": float(res_curve["oracle_aurc"]),
        "residue_e_aurc": float(res_curve["e_aurc"]),
        "residue_random_aurc": float(res_curve["random_aurc"]),
        "auroc_tm50": float(auroc(
            method.protein_unc,
            np.asarray(method.protein_tm, dtype=np.float64) < 0.50)),
        "auroc_res_lddt60": float(auroc(
            unc_flat_f, lddt_flat[keep] < 0.60)),
        "n_tm50_pos": int(
            (np.asarray(method.protein_tm) < 0.50).sum()),
        "n_res_lddt60_pos": int((lddt_flat[keep] < 0.60).sum()),
    }
    if method.nll_summary is not None:
        regions = method.nll_summary.get("regions") or {}
        for region in ("global", "local"):
            block = regions.get(region) or {}
            summary[f"{region}_nll"] = block.get("nll")
            summary[f"{region}_nll_pi95"] = block.get("pi95_coverage")
            summary[f"{region}_nll_cal"] = block.get("cal_nll")
            summary[f"{region}_nll_rms_z"] = block.get("rms_z")
            summary[f"{region}_nll_alpha"] = block.get("alpha_mean")
    else:
        for region in ("global", "local"):
            summary[f"{region}_nll"] = float("nan")
            summary[f"{region}_nll_pi95"] = float("nan")
            summary[f"{region}_nll_cal"] = float("nan")
            summary[f"{region}_nll_rms_z"] = float("nan")
            summary[f"{region}_nll_alpha"] = float("nan")
    if method.calibration is not None:
        res_cal = method.calibration.get("residue") or {}
        prot_cal = method.calibration.get("protein") or {}
        summary.update({
            "plddt_residue_mae": res_cal.get("mae"),
            "plddt_residue_rmse": res_cal.get("rmse"),
            "plddt_residue_ece": res_cal.get("ece"),
            "plddt_protein_mae": prot_cal.get("mae"),
            "plddt_protein_rmse": prot_cal.get("rmse"),
            "plddt_protein_ece": prot_cal.get("ece"),
            "plddt_ce50_nats_mean": method.calibration.get(
                "ce50_nats_mean"),
            "plddt_ce50_nats_median": method.calibration.get(
                "ce50_nats_median"),
        })
    roc_prot = _roc_curve(
        method.protein_unc,
        np.asarray(method.protein_tm, dtype=np.float64) < 0.50)
    roc_res = _roc_curve(unc_flat_f, lddt_flat[keep] < 0.60)
    return {
        "summary": summary,
        "curves": {
            "protein": _compact_curve(
                prot_curve["coverage"], prot_curve["selective_risk"]),
            "residue": _compact_curve(
                res_curve["coverage"], res_curve["selective_risk"]),
        },
        "roc": {"tm50": roc_prot, "res_lddt60": roc_res},
        "nll": method.nll_summary,
        "calibration": method.calibration,
    }


def _random_oracle_curves(
    deep: MethodEval, *, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    protein_risk = 1.0 - np.asarray(deep.protein_tm, dtype=np.float64)
    rand_prot = rng.random(len(deep.ids))
    prot_random = risk_coverage_curve(rand_prot, protein_risk)
    prot_oracle = risk_coverage_curve(protein_risk, protein_risk)
    lddt_flat = np.asarray(
        deep.residue_hard_lddt[deep.valid], dtype=np.float64)
    finite = np.isfinite(lddt_flat)
    risk_res = 1.0 - lddt_flat[finite]
    rand_res = rng.random(risk_res.size)
    res_random = risk_coverage_curve(rand_res, risk_res)
    res_oracle = risk_coverage_curve(risk_res, risk_res)
    return {
        "protein": {
            "random": _compact_curve(
                prot_random["coverage"], prot_random["selective_risk"]),
            "oracle": _compact_curve(
                prot_oracle["coverage"], prot_oracle["selective_risk"]),
            "random_aurc": float(prot_random["aurc"]),
            "oracle_aurc": float(prot_oracle["aurc"]),
        },
        "residue": {
            "random": _compact_curve(
                res_random["coverage"], res_random["selective_risk"]),
            "oracle": _compact_curve(
                res_oracle["coverage"], res_oracle["selective_risk"]),
            "random_aurc": float(res_random["aurc"]),
            "oracle_aurc": float(res_oracle["aurc"]),
        },
    }


# ---------------------------------------------------------------------------
# Paired protein-level bootstrap
# ---------------------------------------------------------------------------


def _prepare_bootstrap_cache(
    methods: Mapping[str, MethodEval]
) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for key, method in methods.items():
        cache[key] = {
            "protein_unc": np.asarray(method.protein_unc, dtype=np.float64),
            "protein_tm": np.asarray(method.protein_tm, dtype=np.float64),
            "residue_unc": np.asarray(method.residue_unc, dtype=np.float64),
            "residue_lddt": np.asarray(
                method.residue_hard_lddt, dtype=np.float64),
            "valid": np.asarray(method.valid, dtype=bool),
            "within_rhos": _within_chain_rhos(method),
            "local_nll": (
                None if method.local_nll_protein is None
                else np.asarray(method.local_nll_protein, dtype=np.float64)),
        }
    return cache


def paired_bootstrap(
    methods: Mapping[str, MethodEval],
    summaries: Mapping[str, Mapping[str, Any]],
    *,
    comparisons: Sequence[tuple[str, str, str]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    cache = _prepare_bootstrap_cache(methods)
    first = next(iter(methods.values()))
    N = len(first.ids)
    boot_vals: dict[str, dict[str, np.ndarray]] = {
        key: {
            metric: np.full(n_boot, np.nan, dtype=np.float64)
            for metric in BOOTSTRAP_METRICS
        }
        for key in methods
    }
    rng = np.random.default_rng(int(seed))
    for b in range(int(n_boot)):
        idx = rng.integers(0, N, N)
        for key, item in cache.items():
            pu = item["protein_unc"][idx]
            pt = item["protein_tm"][idx]
            risk = 1.0 - pt
            boot_vals[key]["across_protein_rho"][b] = spearman(pu, risk)
            rhos = item["within_rhos"][idx]
            finite_rhos = rhos[np.isfinite(rhos)]
            boot_vals[key]["within_chain_median_rho"][b] = (
                float(np.median(finite_rhos)) if finite_rhos.size
                else np.nan)
            boot_vals[key]["protein_e_aurc"][b] = _fast_e_aurc(pu, risk)
            boot_vals[key]["auroc_tm50"][b] = _fast_auroc(
                pu, pt < 0.50)
            if item["local_nll"] is not None:
                nll = item["local_nll"][idx]
                finite_nll = nll[np.isfinite(nll)]
                boot_vals[key]["local_nll"][b] = (
                    float(finite_nll.mean()) if finite_nll.size else np.nan)
            valid_sub = item["valid"][idx]
            ru = item["residue_unc"][idx][valid_sub]
            rl = item["residue_lddt"][idx][valid_sub]
            keep = np.isfinite(ru) & np.isfinite(rl)
            if int(keep.sum()) >= 3:
                ru = ru[keep]
                rl = rl[keep]
                boot_vals[key]["pooled_residue_rho"][b] = spearman(
                    ru, 1.0 - rl)
                boot_vals[key]["residue_e_aurc"][b] = _fast_e_aurc(
                    ru, 1.0 - rl)
                boot_vals[key]["auroc_res_lddt60"][b] = _fast_auroc(
                    ru, rl < 0.60)
    higher_better = {
        "across_protein_rho": True,
        "pooled_residue_rho": True,
        "within_chain_median_rho": True,
        "protein_e_aurc": False,
        "residue_e_aurc": False,
        "auroc_tm50": True,
        "auroc_res_lddt60": True,
        "local_nll": False,
    }
    out: dict[str, Any] = {}
    for name, ref_key, other_key in comparisons:
        if ref_key not in boot_vals or other_key not in boot_vals:
            continue
        block: dict[str, Any] = {
            "reference": ref_key,
            "other": other_key,
            "metrics": {},
        }
        for metric in BOOTSTRAP_METRICS:
            if metric == "local_nll" and (
                cache[ref_key]["local_nll"] is None
                or cache[other_key]["local_nll"] is None
            ):
                continue
            a = boot_vals[ref_key][metric]
            b = boot_vals[other_key][metric]
            keep = np.isfinite(a) & np.isfinite(b)
            va = float(summaries[ref_key].get(metric, np.nan))
            vb = float(summaries[other_key].get(metric, np.nan))
            if higher_better[metric]:
                point = va - vb
            else:
                point = vb - va
            if int(keep.sum()) < 10:
                entry = {
                    "delta": point,
                    "ci": [float("nan"), float("nan")],
                    "frac_positive": float("nan"),
                    "n_boot": int(keep.sum()),
                    "reference_value": va,
                    "other_value": vb,
                }
            else:
                deltas = (
                    a[keep] - b[keep]
                    if higher_better[metric] else b[keep] - a[keep])
                entry = {
                    "delta": point,
                    "ci": [
                        float(np.percentile(deltas, 2.5)),
                        float(np.percentile(deltas, 97.5)),
                    ],
                    "frac_positive": float((deltas > 0).mean()),
                    "n_boot": int(keep.sum()),
                    "reference_value": va,
                    "other_value": vb,
                }
            block["metrics"][metric] = entry
        out[name] = block
    return out


# ---------------------------------------------------------------------------
# Extended-chain failure rows
# ---------------------------------------------------------------------------


def _rank_ascending(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    ranks = np.full(arr.shape, np.nan, dtype=np.float64)
    if finite.any():
        order = np.argsort(arr[finite], kind="mergesort")
        r = np.empty(int(finite.sum()), dtype=np.float64)
        r[order] = np.arange(int(finite.sum()), dtype=np.float64)
        ranks[finite] = r
    return ranks


def build_failure_rows(
    methods: Mapping[str, MethodEval],
    *,
    target_ids: Sequence[str] = ("3g2b-1", "7vz2-1"),
    n_rows: int = 5,
) -> list[dict[str, Any]]:
    deep = methods["deep_ensemble"]
    N = len(deep.ids)
    gap = _rank_ascending(1.0 - deep.protein_tm) - _rank_ascending(
        deep.protein_unc)
    order = sorted(
        range(N),
        key=lambda i: (
            -gap[i] if np.isfinite(gap[i]) else 0.0, deep.ids[i]))
    selected: list[int] = []
    for target in target_ids:
        t = str(target).lower()
        for i, pid in enumerate(deep.ids):
            stem = Path(str(pid)).stem.lower()
            if t in stem or t in str(pid).lower():
                if i not in selected:
                    selected.append(i)
                break
    for i in order:
        if len(selected) >= int(n_rows):
            break
        if i not in selected:
            selected.append(i)
    rows: list[dict[str, Any]] = []
    for i in selected[:int(n_rows)]:
        row: dict[str, Any] = {
            "id": deep.ids[i],
            "chain": deep.chains[i],
            "length": int(deep.valid[i].sum()),
            "tm_mean": float(deep.protein_tm[i]),
            "hard_lddt": float(deep.protein_hard_lddt[i]),
            "rank_gap": (
                float(gap[i]) if np.isfinite(gap[i]) else None),
            "methods": {},
        }
        for key, method in methods.items():
            unc = float(method.protein_unc[i])
            rank_pct = (
                float((method.protein_unc <= unc).mean())
                if np.isfinite(unc) else float("nan"))
            entry: dict[str, Any] = {
                "uncertainty": unc,
                "uncertainty_percentile": rank_pct,
                "flagged": bool(np.isfinite(rank_pct) and rank_pct >= 0.75),
                "tm_mean": float(method.protein_tm[i]),
                "hard_lddt": float(method.protein_hard_lddt[i]),
            }
            arrays = (method.extra or {}).get("arrays") or {}
            for comp in (
                "global_epistemic", "global_aleatoric",
                "local_epistemic", "local_aleatoric", "plddt_protein",
            ):
                arr = arrays.get(comp)
                if isinstance(arr, np.ndarray) and arr.shape == (N,):
                    val = float(arr[i])
                    entry[comp] = val if np.isfinite(val) else None
            row["methods"][key] = entry
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Single-model standardized metrics persistence
# ---------------------------------------------------------------------------


def write_single_model_standardized(
    single: MethodEval,
    summary: Mapping[str, Any],
    out_json: Path,
    archive_parent: Path,
) -> dict[str, Any]:
    raw_summary: dict[str, Any] = {}
    summary_path = Path(archive_parent) / "summary.json"
    if summary_path.is_file():
        try:
            raw_summary = read_summary_json(summary_path)
        except (OSError, ValueError, json.JSONDecodeError):
            raw_summary = {}
    arrays = (single.extra or {}).get("arrays") or {}

    def _mean_arr(name: str) -> float:
        arr = arrays.get(name)
        if not isinstance(arr, np.ndarray):
            return float("nan")
        finite = arr[np.isfinite(arr)]
        return float(finite.mean()) if finite.size else float("nan")

    payload: dict[str, Any] = {
        "format": "foldit-single-model-standardized-v1",
        "created_at": _utcnow(),
        "n_draws": int(single.n_draws),
        "n_proteins": int(len(single.ids)),
        "tm_mean": float(np.nanmean(single.protein_tm)),
        "tm_medoid": float(np.nanmean(single.protein_tm_selected)),
        "tm_oracle_250": _mean_arr("tm_oracle"),
        "hard_lddt_ca_mean": float(
            np.nanmean(single.protein_hard_lddt)),
        "bond_len_err_angstrom": raw_summary.get(
            "bond_len_err_angstrom"),
        "clash_excess_per_res_angstrom": raw_summary.get(
            "clash_excess_per_res_angstrom"),
        "within_distance_variance_global_unbiased": _mean_arr(
            "global_aleatoric"),
        "within_distance_variance_local_unbiased": _mean_arr(
            "local_aleatoric"),
        "rmsf_mean_angstrom": _mean_arr("rmsf"),
        "across_protein_rho": summary.get("across_protein_rho"),
        "pooled_residue_rho": summary.get("pooled_residue_rho"),
        "within_chain_median_rho": summary.get(
            "within_chain_median_rho"),
        "protein_aurc": summary.get("protein_aurc"),
        "protein_e_aurc": summary.get("protein_e_aurc"),
        "residue_aurc": summary.get("residue_aurc"),
        "residue_e_aurc": summary.get("residue_e_aurc"),
        "retained_tm_80": summary.get("retained_tm_80"),
        "auroc_tm50": summary.get("auroc_tm50"),
        "auroc_res_lddt60": summary.get("auroc_res_lddt60"),
        "nll": single.nll_summary,
        "var_floor": (
            single.nll_summary.get("var_floor")
            if single.nll_summary else None),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Comparison assembly
# ---------------------------------------------------------------------------


def _write_comparison_csv(
    out_path: Path,
    methods: Mapping[str, MethodEval],
    entries: Mapping[str, Mapping[str, Any]],
    paired: Mapping[str, Any],
) -> None:
    fieldnames = [
        "method", "label", "family", "n_draws", "tm_mean",
        "tm_selected", "hard_lddt_mean", "across_protein_rho",
        "pooled_residue_rho", "within_chain_median_rho", "retained_tm_80",
        "protein_aurc", "protein_e_aurc", "residue_aurc",
        "residue_e_aurc", "auroc_tm50", "auroc_res_lddt60",
        "local_nll", "local_nll_pi95", "local_nll_cal",
        "local_nll_alpha", "global_nll", "global_nll_cal",
        "plddt_residue_mae", "plddt_residue_rmse",
        "plddt_residue_ece", "plddt_protein_mae",
        "plddt_protein_rmse", "plddt_protein_ece",
        "plddt_ce50_nats_mean", "delta_vs_deep", "delta_sf2_vs_sf1",
    ]
    rows: list[dict[str, Any]] = []
    for key in METHOD_KEYS:
        if key not in entries:
            continue
        method = methods[key]
        summary = entries[key]["summary"]
        row: dict[str, Any] = {
            "method": key,
            "label": method.label,
            "family": method.family,
            "n_draws": method.n_draws,
        }
        for field_name in fieldnames:
            if field_name in row:
                continue
            if field_name in summary:
                row[field_name] = summary[field_name]
        deltas = []
        for comp_name, comp in paired.items():
            if comp.get("other") == key:
                for metric, item in (comp.get("metrics") or {}).items():
                    ci = item.get("ci") or [float("nan"), float("nan")]
                    deltas.append(
                        f"{metric}={item.get('delta', float('nan')):+.3f}"
                        f"[{ci[0]:+.3f},{ci[1]:+.3f}]")
        row["delta_vs_deep"] = "; ".join(deltas)
        sf_delta = paired.get("plddt_sf2_vs_sf1_k25") or {}
        if key == "plddt_sf2_k25":
            row["delta_sf2_vs_sf1"] = "; ".join(
                f"{metric}={item.get('delta', float('nan')):+.3f}"
                for metric, item in (sf_delta.get("metrics") or {}).items())
        else:
            row["delta_sf2_vs_sf1"] = ""
        rows.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compare_methods(
    deep_ensemble_dir: Path | str,
    single_model_dir: Path | str,
    mc_dropout_dir: Path | str,
    plddt_dir: Path | str,
    out_dir: Path | str,
    *,
    cutoff: float = 15.0,
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    var_floor: float = 1e-2,
    n_boot: int = 1000,
    seed: int = 42,
    tau: float = 1.0,
) -> dict[str, Any]:
    deep_paths = _discover_archives(Path(deep_ensemble_dir))
    single_paths = _discover_archives(Path(single_model_dir))
    mc_paths = _discover_archives(Path(mc_dropout_dir))
    if len(deep_paths) < 2:
        raise ValueError("Deep Ensemble needs multiple model archives")
    if len(single_paths) != 1:
        raise ValueError("Single-model baseline expects one archive")
    if len(mc_paths) < 2:
        raise ValueError("MC Dropout needs multiple virtual member archives")
    methods: dict[str, MethodEval] = {}
    methods["deep_ensemble"] = load_distance_method(
        deep_paths, key="deep_ensemble",
        label="Deep Ensemble (M=10×K=25)",
        short_label="Deep Ensemble", cutoff=cutoff,
        thresholds=thresholds, var_floor=var_floor, seed=seed)
    methods["single_model"] = load_distance_method(
        single_paths, key="single_model",
        label="Single-Model Spread (K=250)",
        short_label="Single-Model Spread", cutoff=cutoff,
        thresholds=thresholds, var_floor=var_floor, seed=seed)
    methods["mc_dropout"] = load_distance_method(
        mc_paths, key="mc_dropout",
        label="Locked-Mask MC Dropout (M=10×K=25)",
        short_label="Locked-Mask MC Dropout", cutoff=cutoff,
        thresholds=thresholds, var_floor=var_floor, seed=seed)
    ref = methods["deep_ensemble"]
    methods.update(load_plddt_methods(
        plddt_dir, ref_ids=ref.ids, ref_chains=ref.chains,
        ref_lengths=ref.lengths, ref_valid=ref.valid))
    entries: dict[str, Any] = {}
    for key in METHOD_KEYS:
        if key in methods:
            entries[key] = summarize_method(methods[key], seed=seed)
    paired = paired_bootstrap(
        methods,
        {key: entries[key]["summary"] for key in entries},
        comparisons=(
            ("deep_vs_single_model", "deep_ensemble", "single_model"),
            ("deep_vs_mc_dropout", "deep_ensemble", "mc_dropout"),
            ("deep_vs_plddt_sf1_k1", "deep_ensemble", "plddt_sf1_k1"),
            ("deep_vs_plddt_sf1_k25", "deep_ensemble", "plddt_sf1_k25"),
            ("deep_vs_plddt_sf2_k1", "deep_ensemble", "plddt_sf2_k1"),
            ("deep_vs_plddt_sf2_k25", "deep_ensemble", "plddt_sf2_k25"),
            ("plddt_sf2_vs_sf1_k1", "plddt_sf2_k1", "plddt_sf1_k1"),
            ("plddt_sf2_vs_sf1_k25", "plddt_sf2_k25", "plddt_sf1_k25"),
        ),
        n_boot=int(n_boot), seed=int(seed))
    failures = build_failure_rows(methods)
    single_std = write_single_model_standardized(
        methods["single_model"], entries["single_model"]["summary"],
        Path(out_dir) / "single_model_standardized_metrics.json",
        single_paths[0].parent)
    plddt_summary_path = None
    try:
        _, plddt_summary_path = _find_plddt_npz(Path(plddt_dir))
    except FileNotFoundError:
        plddt_summary_path = None
    plddt_summary: dict[str, Any] = {}
    if plddt_summary_path is not None and plddt_summary_path.is_file():
        with open(plddt_summary_path) as fh:
            plddt_summary = json.load(fh)
    method_entries: dict[str, Any] = {}
    for key in METHOD_KEYS:
        if key not in entries:
            continue
        method = methods[key]
        entry = dict(entries[key])
        entry.update({
            "key": key,
            "label": method.label,
            "short_label": method.short_label,
            "family": method.family,
            "n_draws": method.n_draws,
        })
        method_entries[key] = entry
    random_oracle = _random_oracle_curves(ref, seed=seed)
    summary_doc: dict[str, Any] = {
        "format": "foldit-compare-methods-v2",
        "created_at": _utcnow(),
        "params": {
            "tau": float(tau), "cutoff": float(cutoff),
            "var_floor": float(var_floor), "n_boot": int(n_boot),
            "seed": int(seed),
            "thresholds": [float(c) for c in thresholds],
        },
        "scope": {
            "N": int(len(ref.ids)), "split": "valid",
            "n_residues": int(
                entries["deep_ensemble"]["summary"]["n_residues"]),
        },
        "source_dirs": {
            "deep_ensemble": str(deep_ensemble_dir),
            "single_model": str(single_model_dir),
            "mc_dropout": str(mc_dropout_dir),
            "plddt": str(plddt_dir),
        },
        "methods": method_entries,
        "random_oracle_curves": random_oracle,
        "paired_bootstrap": paired,
        "failures": {
            "rows": failures,
            "targets": ["3g2b-1", "7vz2-1"],
        },
        "plddt": {
            "summary": plddt_summary,
            "reranking": plddt_summary.get("reranking"),
            "calibration": plddt_summary.get("calibration"),
            "heads": plddt_summary.get("heads"),
        },
        "single_model_standardized": single_std,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "comparison_summary.json"
    json_path.write_text(
        json.dumps(_json_safe(summary_doc), indent=2), encoding="utf-8")
    _write_comparison_csv(
        out_dir / "comparison_summary.csv", methods, method_entries, paired)
    single_dir = Path(single_model_dir)
    if single_dir.is_dir():
        (single_dir / "standardized_metrics.json").write_text(
            json.dumps(_json_safe(single_std), indent=2), encoding="utf-8")
    print(f"[COMPARE] wrote {json_path} and comparison_summary.csv")
    return summary_doc


# ---------------------------------------------------------------------------
# pLDDT diagnostics summary packaging (Steps 3 follow-up -> study report)
# ---------------------------------------------------------------------------

PLDDT_DIAGNOSTICS_NAMES = (
    "summary.json", "plddt_diagnostics_summary.json")


def plddt_diagnostics_summary_path(
    baselines_dir: Path | str,
) -> Path | None:
    """Return the first existing diagnostics summary under ``baselines_dir``."""
    root = Path(baselines_dir) / "plddt_diagnostics"
    for name in PLDDT_DIAGNOSTICS_NAMES:
        path = root / name
        if path.is_file():
            return path
    direct = Path(baselines_dir) / "plddt_diagnostics_summary.json"
    return direct if direct.is_file() else None


def load_plddt_diagnostics_summary(
    baselines_dir: Path | str,
) -> dict[str, Any] | None:
    path = plddt_diagnostics_summary_path(baselines_dir)
    if path is None:
        return None
    with open(path) as fh:
        return json.load(fh)


def build_plddt_diagnostics_summary(
    diagnostics_dir: Path | str,
    *,
    out_path: Path | str | None = None,
    write_alias: bool = True,
) -> dict[str, Any]:
    """Assemble the schema-stable pLDDT diagnostics summary JSON.

    Reads the Inquiry 1-3 JSONs produced under ``diagnostics_dir`` and writes
    ``summary.json`` (plus the identical ``plddt_diagnostics_summary.json``
    alias) so the study report can consume a single stable artifact for
    ``valid`` or ``test``.
    """
    diag = Path(diagnostics_dir)

    def _load(name: str) -> dict[str, Any]:
        path = diag / name
        if not path.is_file():
            return {}
        with open(path) as fh:
            payload = json.load(fh)
        return payload if isinstance(payload, dict) else {}

    inquiry1 = _load("inquiry1_shift_ladder_plddt.json")
    if not inquiry1:
        raise FileNotFoundError(
            f"Missing inquiry1_shift_ladder_plddt.json under {diag}")
    inquiry2 = _load("inquiry2_same_vs_cross_reranking.json")
    inquiry3 = _load("inquiry3_sf2_ablations.json")
    audit = _load("inquiry3_sf2_audit.json")
    summary: dict[str, Any] = {
        "format": "foldit-plddt-diagnostics-summary-v1",
        "created_at": _utcnow(),
        "shift_ladder": {
            "rungs": inquiry1.get("rungs") or {},
            "id_overlap_with_4000_cache": inquiry1.get(
                "id_overlap_with_4000_cache") or {},
            "near_ood_solved_n": inquiry1.get("near_ood_solved_n"),
            "near_ood_failed_n": inquiry1.get("near_ood_failed_n"),
            "ood_auroc": inquiry1.get("ood_auroc") or {},
            "ood_auroc_full": inquiry1.get("ood_auroc_full") or {},
        },
        "reranking": {
            "deep_breakdown_model00_vs_others": inquiry2.get(
                "deep_breakdown_model00_vs_others") or {},
            "within_protein_rank_correlations": inquiry2.get(
                "within_protein_rank_correlations") or {},
            "single_model_reranking": inquiry2.get(
                "single_model_reranking") or {},
        },
        "sf2_ablations": {
            "audit": {
                "best_epoch": audit.get("sf2_pair_best_epoch"),
                "best_row": audit.get("sf2_pair_best_row"),
                "epoch_30": audit.get("sf2_pair_epoch_30"),
                "numerical_audit": audit.get("numerical_audit") or {},
            },
            "valid_k25_metrics": inquiry3.get(
                "valid_k25_metrics") or {},
            "history_summary": inquiry3.get(
                "ablation_history_summary") or {},
        },
    }
    target = Path(out_path) if out_path is not None else \
        diag / "summary.json"
    target.write_text(
        json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    if write_alias and out_path is None:
        alias = diag / "plddt_diagnostics_summary.json"
        alias.write_text(
            json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Single-model baseline runner (Phase 1, GPU)
# ---------------------------------------------------------------------------


def run_single_model_baseline(
    cfg: Any,
    checkpoint_path: Path | str,
    out_dir: Path | str,
    *,
    num_samples: int = 250,
    sampler: str = "sde",
    tau: float = 1.0,
    eta: float = 0.05,
    sample_steps: int = 200,
    split: str = "valid",
    max_proteins: int | None = 174,
    seed: int = 42,
    batch_size: int = 8,
) -> Path:
    """Seeded single-model K=250 evaluate run into ``out_dir``."""
    from .evaluate import evaluate

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None)
    try:
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        evaluate(
            cfg, checkpoint_path=str(checkpoint_path), split=split,
            num_samples=int(num_samples), sampler=sampler, tau=float(tau),
            eta=float(eta), sample_steps=int(sample_steps),
            max_proteins=max_proteins, output_dir=str(out_dir),
            save_samples=True, visualize_proteins=0, seed=int(seed),
            report=False, batch_size=int(batch_size))
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return out_dir / "samples.npz"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep-ensemble", type=Path, required=True)
    parser.add_argument("--single-model", type=Path, required=True)
    parser.add_argument("--mc-dropout", type=Path, required=True)
    parser.add_argument("--plddt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--var-floor", type=float, default=1e-2)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=1.0)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(
        list(argv) if argv is not None else None)
    compare_methods(
        args.deep_ensemble, args.single_model, args.mc_dropout, args.plddt,
        args.out, cutoff=args.cutoff, var_floor=args.var_floor,
        n_boot=args.n_boot, seed=args.seed, tau=args.tau)


if __name__ == "__main__":
    main()
