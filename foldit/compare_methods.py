"""Reusable four-way UQ baseline comparison engine.

Consumes completed evaluation archives for the requested split and tau:

* Deep Ensemble ``M x K`` distance archives (read-only reference)
* Matched-budget Single-Model Spread ``K`` archive
* Locked-Mask MC Dropout ``M x K`` archives
* Frozen-Trunk pLDDT ``SF1`` head outputs

Computes standardized per-method metrics, selective-prediction / ROC curves,
and paired protein-level bootstrap differences, writing
``comparison_summary.json`` and ``comparison_summary.csv``.  The
module is split-independent: pass the ``test`` split directories in Step 4.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import (
    auroc,
    e_aurc,
    medoid_index,
    pairwise_distance_gaussian_nll,
    pairwise_tm,
    cv_scale_calibrated_nll,
    risk_coverage_curve,
    spearman,
)
from .schema import (
    load_samples_archive,
    off_diagonal_upper_mean,
    read_summary_json,
)
from .uncertainty import decompose_uncertainty
from .utils import compact_curve as _compact_curve
from .utils import discover_archives as _discover_archives
from .utils import json_safe as _json_safe
from .utils import local_neighbor_mean as _local_neighbor_mean
from .utils import pairwise_distances as _pairwise_distances
from .utils import utcnow as _utcnow

METHOD_KEYS: tuple[str, ...] = (
    "deep_ensemble",
    "single_model",
    "mc_dropout",
    "plddt_sf1_k1",
    "plddt_sf1_k25",
)

_SOLVED_TM = 0.50

BOOTSTRAP_METRICS: tuple[str, ...] = (
    "tm_selected",
    "protein_rho",
    "across_protein_rho",
    "within_res_rho_all",
    "res_spearman_within_mean",
    "within_chain_median_rho",
    "within_res_rho_solved",
    "within_res_rho_unsolved",
    "all_res_rho",
    "pooled_residue_rho",
    "retained_tm_at_80",
    "failure_rate_at_80",
    "protein_e_aurc",
    "residue_e_aurc",
    "auroc_tm50",
    "auroc_res_lddt60",
    "local_nll",
)

_PLDDT_SELECTION_RULE = "Argmax mean pLDDT"
_PLDDT_UNCERTAINTY_RULE = (
    "1 \u2212 mean pLDDT averaged across the K draws")
_SELECTION_LABELS: dict[str, str] = {
    "deep_ensemble": "Ens-Medoid",
    "single_model": "Medoid",
    "mc_dropout": "Ens-Medoid",
    "plddt_sf1_k1": "Argmax mean pLDDT",
    "plddt_sf1_k25": "Argmax mean pLDDT",
}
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
    M: int | None = None
    K: int | None = None
    n_samples: int | None = None


# ---------------------------------------------------------------------------
# Archive discovery and loading
# ---------------------------------------------------------------------------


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
        d_true = _pairwise_distances(true_i)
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
            best_m = medoid_index(pair_mat)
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
        M=int(M),
        K=int(K),
        n_samples=int(total_draws),
    )


def _find_plddt_npz(
    plddt_dir: Path, split: str = "valid"
) -> tuple[Path, Path | None]:
    plddt_dir = Path(plddt_dir)
    filename = f"plddt_{split}.npz"
    candidates = [
        plddt_dir / filename,
        plddt_dir / f"eval_{split}" / filename,
    ]
    if split == "valid":
        candidates.append(plddt_dir / "plddt_valid.npz")
    for path in candidates:
        if path.is_file():
            summary = path.parent / "plddt_eval_summary.json"
            return path, summary if summary.is_file() else None
    raise FileNotFoundError(f"No {filename} found under {plddt_dir}")


def _plddt_array_mean(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def _plddt_array_median(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.median(finite)) if finite.size else float("nan")


def load_plddt_methods(
    plddt_dir: Path | str,
    *,
    ref_ids: Sequence[str],
    ref_chains: Sequence[str],
    ref_lengths: Sequence[int],
    ref_valid: np.ndarray,
    split: str = "valid",
) -> dict[str, MethodEval]:
    plddt_dir = Path(plddt_dir)
    npz_path, summary_path = _find_plddt_npz(plddt_dir, split=split)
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
    head = "sf1"
    plddt_m = int(summary_doc.get("M") or 0) or 1
    summary_k = int(summary_doc.get("K") or 0)
    if "sf1_plddt250" in arrays:
        total_draws = int(np.asarray(arrays["sf1_plddt250"]).shape[1])
    elif summary_doc.get("total_draws"):
        total_draws = int(summary_doc["total_draws"])
    else:
        total_draws = int(summary_k) or 25
    plddt_k = int(summary_k) or int(total_draws)
    valid_mask = np.asarray(valid, dtype=bool)

    def _residue_variant(k_value: int) -> str:
        for candidate in (f"k{int(k_value)}", "k25", "k1"):
            if (
                f"{head}_plddt_res_{candidate}" in arrays
                and f"hard_lddt_res_{candidate}" in arrays
            ):
                return candidate
        raise KeyError("pLDDT archive has no residue-level arrays")

    def _build(
        *,
        key: str,
        label: str,
        short_label: str,
        k_meta: int,
        n_draws: int,
        plddt_prot: np.ndarray,
        plddt_res: np.ndarray,
        hard_prot: np.ndarray,
        hard_res: np.ndarray,
        tm_mean_arr: np.ndarray,
        tm_selected_arr: np.ndarray,
        tm_oracle_arr: np.ndarray,
        residue_variant: str,
        selection_rule: str,
        uncertainty_rule: str,
        cal_variant: str,
    ) -> None:
        res_stats = _calibration_stats_block(
            plddt_res, hard_res, valid_mask, n_bins=10)
        prot_stats = _calibration_stats_block(
            plddt_prot, hard_prot, None, n_bins=10)
        cal_root = summary_doc.get("calibration")
        cal_head = (
            cal_root.get(head) if isinstance(cal_root, Mapping) else {})
        cal_from_summary = (
            cal_head.get(cal_variant)
            if isinstance(cal_head, Mapping) else {})
        if not isinstance(cal_from_summary, Mapping):
            cal_from_summary = {}
        ce_arr = arrays.get(f"{head}_ce50_{cal_variant}")
        if ce_arr is None:
            ce_arr = arrays.get(f"{head}_ce50_k25")
        ce_mean = (
            _plddt_array_mean(ce_arr)
            if ce_arr is not None else float("nan"))
        ce_median = (
            _plddt_array_median(ce_arr)
            if ce_arr is not None else float("nan"))
        if not np.isfinite(ce_mean):
            try:
                ce_mean = float(cal_from_summary.get("ce50_nats_mean"))
            except (TypeError, ValueError):
                ce_mean = float("nan")
        if not np.isfinite(ce_median):
            try:
                ce_median = float(
                    cal_from_summary.get("ce50_nats_median"))
            except (TypeError, ValueError):
                ce_median = float("nan")
        calibration = {
            "residue": res_stats,
            "protein": prot_stats,
            "ce50_nats_mean": ce_mean,
            "ce50_nats_median": ce_median,
            "residue_arrays": residue_variant,
            "selection_rule": selection_rule,
            "uncertainty_rule": uncertainty_rule,
        }
        extra_arrays = {
            "plddt_protein": np.asarray(plddt_prot, dtype=np.float64),
            "hard_lddt_protein": np.asarray(hard_prot, dtype=np.float64),
            "tm_oracle": np.asarray(tm_oracle_arr, dtype=np.float64),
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
            protein_unc=1.0 - np.asarray(plddt_prot, dtype=np.float64),
            protein_tm=np.asarray(tm_mean_arr, dtype=np.float64),
            protein_tm_selected=np.asarray(
                tm_selected_arr, dtype=np.float64),
            protein_hard_lddt=np.asarray(hard_prot, dtype=np.float64),
            residue_unc=np.where(
                valid, 1.0 - plddt_res, np.nan),
            residue_hard_lddt=np.where(valid, hard_res, np.nan),
            nll_summary=None,
            local_nll_protein=None,
            calibration=calibration,
            extra={
                "arrays": extra_arrays,
                "selection_rule": selection_rule,
                "uncertainty_rule": uncertainty_rule,
            },
            M=plddt_m,
            K=int(k_meta),
            n_samples=int(n_draws),
        )

    res_k1 = _residue_variant(1)
    _build(
        key="plddt_sf1_k1",
        label="Frozen-Trunk pLDDT SF1 (K = 1)",
        short_label="pLDDT SF1 (K = 1)",
        k_meta=1,
        n_draws=1,
        plddt_prot=np.asarray(
            arrays[f"{head}_plddt_prot_k1"], dtype=np.float64),
        plddt_res=np.asarray(
            arrays[f"{head}_plddt_res_{res_k1}"], dtype=np.float64),
        hard_prot=np.asarray(
            arrays["hard_lddt_prot_k1"], dtype=np.float64),
        hard_res=np.asarray(
            arrays[f"hard_lddt_res_{res_k1}"], dtype=np.float64),
        tm_mean_arr=np.asarray(arrays["tm_k1"], dtype=np.float64),
        tm_selected_arr=np.asarray(arrays["tm_k1"], dtype=np.float64),
        tm_oracle_arr=np.asarray(arrays["tm_k1"], dtype=np.float64),
        residue_variant=res_k1,
        selection_rule="Single draw (K = 1)",
        uncertainty_rule="1 \u2212 pLDDT of the single draw",
        cal_variant="k1",
    )
    if "sf1_plddt250" in arrays:
        prot_mean = np.nanmean(
            np.asarray(arrays["sf1_plddt250"], dtype=np.float64),
            axis=1)
    else:
        prot_mean = np.asarray(
            arrays[f"{head}_plddt_prot_k25"], dtype=np.float64)
    hard_prot_primary = np.asarray(
        arrays.get("hard_lddt_mean_250",
                   arrays.get("hard_lddt_prot_k25")),
        dtype=np.float64)
    tm_mean_primary = np.asarray(
        arrays.get("tm_mean_250", arrays.get("tm_k25")),
        dtype=np.float64)
    tm_selected_primary = np.asarray(
        arrays.get(
            f"{head}_rerank_tm",
            arrays.get(f"{head}_k25_selected_tm", tm_mean_primary)),
        dtype=np.float64)
    tm_oracle_primary = np.asarray(
        arrays.get("tm_oracle_250", tm_selected_primary),
        dtype=np.float64)
    res_primary = _residue_variant(plddt_k)
    plddt_res_primary = np.asarray(
        arrays[f"{head}_plddt_res_{res_primary}"], dtype=np.float64)
    hard_res_primary = np.asarray(
        arrays[f"hard_lddt_res_{res_primary}"], dtype=np.float64)
    _build(
        key="plddt_sf1_k25",
        label=f"Frozen-Trunk pLDDT SF1 (K = {plddt_k} mean)",
        short_label=f"pLDDT SF1 (K = {plddt_k})",
        k_meta=plddt_k,
        n_draws=total_draws,
        plddt_prot=np.asarray(prot_mean, dtype=np.float64),
        plddt_res=plddt_res_primary,
        hard_prot=hard_prot_primary,
        hard_res=hard_res_primary,
        tm_mean_arr=tm_mean_primary,
        tm_selected_arr=tm_selected_primary,
        tm_oracle_arr=tm_oracle_primary,
        residue_variant=res_primary,
        selection_rule=_PLDDT_SELECTION_RULE,
        uncertainty_rule=_PLDDT_UNCERTAINTY_RULE,
        cal_variant="k25",
    )
    return out


# ---------------------------------------------------------------------------
# Summary metrics, curves, ROC
# ---------------------------------------------------------------------------


def _roc_curve(
    scores: Any, labels: Any, *, max_points: int = 100
) -> dict[str, Any]:
    """Tie-grouped ROC curve with exact AUC and display downsampling.

    Equal scores are collapsed into one threshold point so the trapezoidal
    area of the full polyline equals :func:`foldit.metrics.auroc` exactly;
    ``max_points`` downsampling is applied to the returned curve points
    only, never before the AUC is computed.
    """
    empty = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": float("nan")}
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels).reshape(-1).astype(bool)
    keep = np.isfinite(s)
    s = s[keep]
    y = y[keep]
    auc = auroc(s, y)
    if not np.isfinite(auc) or len(s) == 0:
        return empty
    pos = float(y.sum())
    neg = float(len(y) - pos)
    if pos <= 0 or neg <= 0:
        return empty
    order = np.argsort(-s, kind="mergesort")
    ys = y[order].astype(np.float64)
    thresholds = s[order]
    ends = np.concatenate((
        np.flatnonzero(np.diff(thresholds) != 0), [len(ys) - 1]))
    tp = np.cumsum(ys)[ends]
    fp = (ends + 1) - tp
    fpr = np.concatenate(([0.0], fp / neg))
    tpr = np.concatenate(([0.0], tp / pos))
    if len(fpr) > int(max_points):
        idx = np.unique(np.linspace(
            0, len(fpr) - 1, int(max_points)).astype(int))
        fpr = fpr[idx]
        tpr = tpr[idx]
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "auc": float(auc),
    }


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


def _calibration_stats_block(
    pred: Any,
    target: Any,
    mask: Any = None,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """MAE, RMSE, 10-bin ECE and sign bias (matches plddt diagnostics)."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    if mask is not None:
        keep_mask = np.asarray(mask).reshape(-1) > 0
        p = p[keep_mask]
        t = t[keep_mask]
    keep = np.isfinite(p) & np.isfinite(t)
    p = np.clip(p[keep], 0.0, 1.0)
    t = t[keep]
    nan = float("nan")
    if p.size == 0:
        return {
            "n": 0, "mae": nan, "rmse": nan, "ece": nan,
            "signed_bias": nan, "bins": [],
        }
    err = p - t
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == int(n_bins) - 1:
            sel = (p >= lo) & (p <= hi)
        else:
            sel = (p >= lo) & (p < hi)
        count = int(sel.sum())
        if count == 0:
            bins.append({
                "bin": b + 1, "lower": lo, "upper": hi, "count": 0,
                "mean_pred": nan, "mean_true": nan,
            })
            continue
        mean_pred = float(p[sel].mean())
        mean_true = float(t[sel].mean())
        ece += (count / p.size) * abs(mean_pred - mean_true)
        bins.append({
            "bin": b + 1, "lower": lo, "upper": hi, "count": count,
            "mean_pred": mean_pred, "mean_true": mean_true,
        })
    return {
        "n": int(p.size),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "ece": float(ece),
        "signed_bias": float(p.mean() - t.mean()),
        "bins": bins,
    }


def _selective_risk_at(
    uncertainties: Any, risks: Any, coverage: float = 0.8
) -> float:
    curve = risk_coverage_curve(
        np.asarray(uncertainties, dtype=np.float64),
        np.asarray(risks, dtype=np.float64),
        coverages=(float(coverage),),
    )
    key = f"{int(round(float(coverage) * 100))}%"
    return float(curve["risk_at_coverage"].get(key, float("nan")))


def _mean_finite(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def _pooled_residue_rho(
    method: MethodEval, rows: np.ndarray
) -> float:
    keep_rows = np.asarray(rows, dtype=bool)
    if not keep_rows.any():
        return float("nan")
    valid = np.asarray(method.valid[keep_rows], dtype=bool)
    unc = np.asarray(
        method.residue_unc[keep_rows], dtype=np.float64)[valid]
    lddt = np.asarray(
        method.residue_hard_lddt[keep_rows], dtype=np.float64)[valid]
    keep = np.isfinite(unc) & np.isfinite(lddt)
    if int(keep.sum()) < 3:
        return float("nan")
    return float(spearman(unc[keep], 1.0 - lddt[keep]))


def summarize_method(
    method: MethodEval,
    *,
    seed: int = 42,
    solved_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    valid = method.valid
    N = len(method.ids)
    unc_flat = np.asarray(method.residue_unc[valid], dtype=np.float64)
    lddt_flat = np.asarray(
        method.residue_hard_lddt[valid], dtype=np.float64)
    keep = np.isfinite(unc_flat) & np.isfinite(lddt_flat)
    unc_flat_f = unc_flat[keep]
    risk_flat = 1.0 - lddt_flat[keep]
    protein_tm = np.asarray(method.protein_tm, dtype=np.float64)
    protein_risk = 1.0 - protein_tm
    protein_unc = np.asarray(method.protein_unc, dtype=np.float64)
    prot_curve = risk_coverage_curve(protein_unc, protein_risk)
    failure = np.where(
        np.isfinite(protein_tm), (protein_tm < _SOLVED_TM).astype(float),
        np.nan)
    fail_curve = risk_coverage_curve(protein_unc, failure)
    res_curve = risk_coverage_curve(unc_flat_f, risk_flat)
    rhos = _within_chain_rhos(method)
    finite_rhos = rhos[np.isfinite(rhos)]
    if solved_mask is None:
        tm_ref = np.asarray(method.protein_tm_selected, dtype=np.float64)
        solved = np.isfinite(tm_ref) & (tm_ref >= _SOLVED_TM)
    else:
        solved = np.asarray(solved_mask, dtype=bool)
        if solved.shape != (N,):
            raise ValueError("solved_mask must match protein count")
    unsolved = ~solved
    summary: dict[str, Any] = {
        "n_proteins": int(N),
        "n_solved": int(solved.sum()),
        "n_unsolved": int(unsolved.sum()),
        "res_spearman_within_mean": (
            float(finite_rhos.mean()) if finite_rhos.size
            else float("nan")),
        "within_res_rho_solved": (
            _mean_finite(rhos[solved]) if solved.any()
            else float("nan")),
        "within_res_rho_unsolved": (
            _mean_finite(rhos[unsolved]) if unsolved.any()
            else float("nan")),
        "pooled_res_rho_solved": _pooled_residue_rho(method, solved),
        "pooled_res_rho_unsolved": _pooled_residue_rho(method, unsolved),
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
        "retained_tm_at_80": float(
            1.0 - prot_curve["risk_at_coverage"].get("80%", np.nan)),
        "failure_rate_at_80": float(
            fail_curve["risk_at_coverage"].get("80%", np.nan)),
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
    summary["protein_rho"] = summary["across_protein_rho"]
    summary["within_res_rho_all"] = summary["res_spearman_within_mean"]
    summary["all_res_rho"] = summary["pooled_residue_rho"]
    arrays = (method.extra or {}).get("arrays") or {}
    oracle_arr = arrays.get("tm_oracle")
    if isinstance(oracle_arr, np.ndarray):
        oracle_finite = oracle_arr[np.isfinite(oracle_arr)]
        if oracle_finite.size:
            summary["tm_oracle"] = float(oracle_finite.mean())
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
            "plddt_residue_signed_bias": res_cal.get("signed_bias"),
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
            "retained_tm_curve": {
                "coverage": [
                    float(v) for v in prot_curve["coverage"]],
                "retained_tm": [
                    float(v)
                    for v in (1.0 - prot_curve["selective_risk"])],
            },
            "failure_rate_curve": {
                "coverage": [
                    float(v) for v in fail_curve["coverage"]],
                "failure_rate": [
                    float(v) for v in fail_curve["selective_risk"]],
            },
        },
        "roc": {"tm50": roc_prot, "res_lddt60": roc_res},
        "nll": method.nll_summary,
        "calibration": method.calibration,
    }


def _random_oracle_curves(
    deep: MethodEval, *, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    protein_tm = np.asarray(deep.protein_tm, dtype=np.float64)
    protein_risk = 1.0 - protein_tm
    failure = np.where(
        np.isfinite(protein_tm), (protein_tm < _SOLVED_TM).astype(float),
        np.nan)
    rand_prot = rng.random(len(deep.ids))
    prot_random = risk_coverage_curve(rand_prot, protein_risk)
    fail_random = risk_coverage_curve(rand_prot, failure)
    prot_oracle = risk_coverage_curve(protein_risk, protein_risk)
    fail_oracle = risk_coverage_curve(protein_risk, failure)
    lddt_flat = np.asarray(
        deep.residue_hard_lddt[deep.valid], dtype=np.float64)
    finite = np.isfinite(lddt_flat)
    risk_res = 1.0 - lddt_flat[finite]
    rand_res = rng.random(risk_res.size)
    res_random = risk_coverage_curve(rand_res, risk_res)
    res_oracle = risk_coverage_curve(risk_res, risk_res)

    def _protein_kind(
        retained: Mapping[str, Any],
        failed: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "curve": _compact_curve(
                retained["coverage"], retained["selective_risk"]),
            "retained_tm_curve": {
                "coverage": [float(v) for v in retained["coverage"]],
                "retained_tm": [
                    float(v)
                    for v in (1.0 - retained["selective_risk"])],
            },
            "failure_rate_curve": {
                "coverage": [float(v) for v in failed["coverage"]],
                "failure_rate": [
                    float(v) for v in failed["selective_risk"]],
            },
            "failure_rate_at_80": float(
                failed["risk_at_coverage"].get("80%", np.nan)),
            "aurc": float(retained["aurc"]),
        }

    random_block = _protein_kind(prot_random, fail_random)
    oracle_block = _protein_kind(prot_oracle, fail_oracle)
    return {
        "protein": {
            "random": random_block,
            "oracle": oracle_block,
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
        protein_tm = np.asarray(method.protein_tm, dtype=np.float64)
        cache[key] = {
            "protein_unc": np.asarray(method.protein_unc, dtype=np.float64),
            "protein_tm": protein_tm,
            "protein_tm_selected": np.asarray(
                method.protein_tm_selected, dtype=np.float64),
            "residue_unc": np.asarray(method.residue_unc, dtype=np.float64),
            "residue_lddt": np.asarray(
                method.residue_hard_lddt, dtype=np.float64),
            "valid": np.asarray(method.valid, dtype=bool),
            "within_rhos": _within_chain_rhos(method),
            "failure": np.where(
                np.isfinite(protein_tm),
                (protein_tm < _SOLVED_TM).astype(float), np.nan),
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
    partition = methods.get("deep_ensemble", first)
    partition_tm = np.asarray(
        partition.protein_tm_selected, dtype=np.float64)
    solved_mask = np.isfinite(partition_tm) & (partition_tm >= _SOLVED_TM)
    solved_idx = np.flatnonzero(solved_mask)
    unsolved_idx = np.flatnonzero(~solved_mask)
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
        if solved_idx.size:
            solved_sample = solved_idx[rng.integers(
                0, solved_idx.size, solved_idx.size)]
        else:
            solved_sample = solved_idx
        if unsolved_idx.size:
            unsolved_sample = unsolved_idx[rng.integers(
                0, unsolved_idx.size, unsolved_idx.size)]
        else:
            unsolved_sample = unsolved_idx
        for key, item in cache.items():
            pu = item["protein_unc"][idx]
            pt = item["protein_tm"][idx]
            risk = 1.0 - pt
            pt_sel = item["protein_tm_selected"][idx]
            finite_sel = pt_sel[np.isfinite(pt_sel)]
            boot_vals[key]["tm_selected"][b] = (
                float(finite_sel.mean()) if finite_sel.size else np.nan)
            rho_val = spearman(pu, risk)
            boot_vals[key]["across_protein_rho"][b] = rho_val
            boot_vals[key]["protein_rho"][b] = rho_val
            all_rhos = item["within_rhos"]
            rhos = all_rhos[idx]
            finite_rhos = rhos[np.isfinite(rhos)]
            boot_vals[key]["within_chain_median_rho"][b] = (
                float(np.median(finite_rhos)) if finite_rhos.size
                else np.nan)
            within_mean = (
                float(finite_rhos.mean()) if finite_rhos.size
                else np.nan)
            boot_vals[key]["res_spearman_within_mean"][b] = within_mean
            boot_vals[key]["within_res_rho_all"][b] = within_mean
            if solved_idx.size:
                s_rhos = all_rhos[solved_sample]
                s_finite = s_rhos[np.isfinite(s_rhos)]
                boot_vals[key]["within_res_rho_solved"][b] = (
                    float(s_finite.mean()) if s_finite.size else np.nan)
            if unsolved_idx.size:
                u_rhos = all_rhos[unsolved_sample]
                u_finite = u_rhos[np.isfinite(u_rhos)]
                boot_vals[key]["within_res_rho_unsolved"][b] = (
                    float(u_finite.mean()) if u_finite.size else np.nan)
            boot_vals[key]["protein_e_aurc"][b] = e_aurc(pu, risk)
            boot_vals[key]["auroc_tm50"][b] = auroc(
                pu, pt < 0.50)
            boot_vals[key]["retained_tm_at_80"][b] = float(
                1.0 - _selective_risk_at(pu, risk, 0.8))
            boot_vals[key]["failure_rate_at_80"][b] = (
                _selective_risk_at(pu, item["failure"][idx], 0.8))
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
                pooled_val = spearman(ru, 1.0 - rl)
                boot_vals[key]["pooled_residue_rho"][b] = pooled_val
                boot_vals[key]["all_res_rho"][b] = pooled_val
                boot_vals[key]["residue_e_aurc"][b] = e_aurc(
                    ru, 1.0 - rl)
                boot_vals[key]["auroc_res_lddt60"][b] = auroc(
                    ru, rl < 0.60)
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
                block["metrics"][metric] = None
                continue
            a = boot_vals[ref_key][metric]
            b = boot_vals[other_key][metric]
            keep = np.isfinite(a) & np.isfinite(b)
            va = float(summaries[ref_key].get(metric, np.nan))
            vb = float(summaries[other_key].get(metric, np.nan))
            point = va - vb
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
                deltas = a[keep] - b[keep]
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
        "M": 1,
        "K": int(single.K or single.n_draws),
        "n_samples": int(single.n_samples or single.n_draws),
        "tm_mean": float(np.nanmean(single.protein_tm)),
        "tm_medoid": float(np.nanmean(single.protein_tm_selected)),
        "tm_oracle": _mean_arr("tm_oracle"),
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
        "protein_rho": summary.get("across_protein_rho"),
        "pooled_residue_rho": summary.get("pooled_residue_rho"),
        "all_res_rho": summary.get("pooled_residue_rho"),
        "res_spearman_within_mean": summary.get(
            "res_spearman_within_mean"),
        "within_res_rho_all": summary.get("res_spearman_within_mean"),
        "within_chain_median_rho": summary.get(
            "within_chain_median_rho"),
        "within_res_rho_solved": summary.get("within_res_rho_solved"),
        "within_res_rho_unsolved": summary.get(
            "within_res_rho_unsolved"),
        "pooled_res_rho_solved": summary.get(
            "pooled_res_rho_solved"),
        "pooled_res_rho_unsolved": summary.get(
            "pooled_res_rho_unsolved"),
        "n_solved": summary.get("n_solved"),
        "n_unsolved": summary.get("n_unsolved"),
        "protein_aurc": summary.get("protein_aurc"),
        "protein_e_aurc": summary.get("protein_e_aurc"),
        "residue_aurc": summary.get("residue_aurc"),
        "residue_e_aurc": summary.get("residue_e_aurc"),
        "retained_tm_80": summary.get("retained_tm_80"),
        "retained_tm_at_80": summary.get("retained_tm_80"),
        "failure_rate_at_80": summary.get("failure_rate_at_80"),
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
        "protein_rho", "pooled_residue_rho", "all_res_rho",
        "res_spearman_within_mean", "within_res_rho_all",
        "within_chain_median_rho", "within_res_rho_solved",
        "within_res_rho_unsolved", "pooled_res_rho_solved",
        "pooled_res_rho_unsolved", "n_solved", "n_unsolved",
        "retained_tm_80", "retained_tm_at_80",
        "failure_rate_at_80", "protein_aurc", "protein_e_aurc",
        "residue_aurc",
        "residue_e_aurc", "auroc_tm50", "auroc_res_lddt60",
        "local_nll", "local_nll_pi95", "local_nll_cal",
        "local_nll_alpha", "global_nll", "global_nll_cal",
        "plddt_residue_mae", "plddt_residue_rmse",
        "plddt_residue_ece", "plddt_residue_signed_bias",
        "plddt_protein_mae",
        "plddt_protein_rmse", "plddt_protein_ece",
        "plddt_ce50_nats_mean", "delta_vs_deep",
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
                for metric, item in (
                    comp.get("metrics") or {}
                ).items():
                    if not isinstance(item, Mapping):
                        continue
                    ci = item.get("ci") or [float("nan"), float("nan")]
                    deltas.append(
                        f"{metric}="
                        f"{item.get('delta', float('nan')):+.3f}"
                        f"[{ci[0]:+.3f},{ci[1]:+.3f}]")
        row["delta_vs_deep"] = "; ".join(deltas)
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
    split: str = "valid",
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
    def _archive_draws(path: Path) -> int:
        with np.load(path, allow_pickle=False) as data:
            return int(np.asarray(data["coords"]).shape[1])

    deep_m, deep_k = len(deep_paths), _archive_draws(deep_paths[0])
    single_k = _archive_draws(single_paths[0])
    mc_m, mc_k = len(mc_paths), _archive_draws(mc_paths[0])
    methods: dict[str, MethodEval] = {}
    methods["deep_ensemble"] = load_distance_method(
        deep_paths, key="deep_ensemble",
        label=f"Deep Ensemble (M={deep_m}×K={deep_k})",
        short_label="Deep Ensemble", cutoff=cutoff,
        thresholds=thresholds, var_floor=var_floor, seed=seed)
    methods["single_model"] = load_distance_method(
        single_paths, key="single_model",
        label=f"Single-Model Spread (K={single_k})",
        short_label="Single-Model Spread", cutoff=cutoff,
        thresholds=thresholds, var_floor=var_floor, seed=seed)
    methods["mc_dropout"] = load_distance_method(
        mc_paths, key="mc_dropout",
        label=f"Locked-Mask MC Dropout (M={mc_m}×K={mc_k})",
        short_label="Locked-Mask MC Dropout", cutoff=cutoff,
        thresholds=thresholds, var_floor=var_floor, seed=seed)
    ref = methods["deep_ensemble"]
    methods.update(load_plddt_methods(
        plddt_dir, ref_ids=ref.ids, ref_chains=ref.chains,
        ref_lengths=ref.lengths, ref_valid=ref.valid, split=split))
    ref_tm = np.asarray(ref.protein_tm_selected, dtype=np.float64)
    solved_mask = np.isfinite(ref_tm) & (ref_tm >= _SOLVED_TM)
    entries: dict[str, Any] = {}
    for key in METHOD_KEYS:
        if key in methods:
            entries[key] = summarize_method(
                methods[key], seed=seed, solved_mask=solved_mask)
    paired = paired_bootstrap(
        methods,
        {key: entries[key]["summary"] for key in entries},
        comparisons=(
            ("deep_vs_single_model", "deep_ensemble", "single_model"),
            ("deep_vs_mc_dropout", "deep_ensemble", "mc_dropout"),
            ("deep_vs_plddt_sf1_k1", "deep_ensemble", "plddt_sf1_k1"),
            ("deep_vs_plddt_sf1_k25", "deep_ensemble", "plddt_sf1_k25"),
        ),
        n_boot=int(n_boot), seed=int(seed))
    single_std = write_single_model_standardized(
        methods["single_model"], entries["single_model"]["summary"],
        Path(out_dir) / "single_model_standardized_metrics.json",
        single_paths[0].parent)
    plddt_summary_path = None
    try:
        _, plddt_summary_path = _find_plddt_npz(
            Path(plddt_dir), split=split)
    except FileNotFoundError:
        plddt_summary_path = None
    plddt_summary: dict[str, Any] = {}
    if plddt_summary_path is not None and plddt_summary_path.is_file():
        with open(plddt_summary_path) as fh:
            plddt_summary = json.load(fh)
    source_dirs = {
        "deep_ensemble": str(deep_ensemble_dir),
        "single_model": str(single_model_dir),
        "mc_dropout": str(mc_dropout_dir),
        "plddt": str(plddt_dir),
    }
    method_entries: dict[str, Any] = {}
    for key in METHOD_KEYS:
        if key not in entries:
            continue
        method = methods[key]
        entry = dict(entries[key])
        summary = entry.get("summary") if isinstance(
            entry.get("summary"), Mapping) else {}
        entry.update({
            "key": key,
            "label": method.label,
            "short_label": method.short_label,
            "family": method.family,
            "n_draws": method.n_draws,
            "M": method.M,
            "K": method.K,
            "n_samples": method.n_samples,
            "selection": _SELECTION_LABELS.get(key),
            "source_dir": source_dirs.get(key),
        })
        extra_meta = method.extra or {}
        if extra_meta.get("selection_rule"):
            entry["selection_rule"] = extra_meta["selection_rule"]
        if extra_meta.get("uncertainty_rule"):
            entry["uncertainty_rule"] = extra_meta["uncertainty_rule"]
        if summary.get("tm_oracle") is not None:
            entry["tm_oracle"] = summary.get("tm_oracle")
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
            "N": int(len(ref.ids)), "split": str(split),
            "n_residues": int(
                entries["deep_ensemble"]["summary"]["n_residues"]),
        },
        "source_dirs": source_dirs,
        "methods": method_entries,
        "random_oracle_curves": random_oracle,
        "paired_bootstrap": paired,
        "plddt": {
            "summary": plddt_summary,
            "reranking": plddt_summary.get("reranking"),
            "calibration": plddt_summary.get("calibration"),
            "heads": plddt_summary.get("heads"),
            "selection_rule": _PLDDT_SELECTION_RULE,
            "uncertainty_rule": _PLDDT_UNCERTAINTY_RULE,
            "K": methods["plddt_sf1_k25"].K,
            "M": methods["plddt_sf1_k25"].M,
            "n_samples": methods["plddt_sf1_k25"].n_samples,
            "residue_arrays": (
                (methods["plddt_sf1_k25"].calibration or {}).get(
                    "residue_arrays")
            ),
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep-ensemble", type=Path, required=True)
    parser.add_argument("--single-model", type=Path, required=True)
    parser.add_argument("--mc-dropout", type=Path, required=True)
    parser.add_argument("--plddt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--var-floor", type=float, default=1e-2)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--split", default="valid")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(
        list(argv) if argv is not None else None)
    compare_methods(
        args.deep_ensemble, args.single_model, args.mc_dropout, args.plddt,
        args.out_dir, cutoff=args.cutoff, var_floor=args.var_floor,
        n_boot=args.n_boot, seed=args.seed, tau=args.tau,
        split=args.split)


if __name__ == "__main__":
    main()
