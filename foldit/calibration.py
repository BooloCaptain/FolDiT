"""Ground-truth-paired UQ calibration report and M-scaling ablation.

Method-agnostic by construction: it consumes ``model_XX/samples.npz``
archives (legacy or canonical keys, see :mod:`foldit.schema`), computes the
uncertainty decomposition with :func:`foldit.uncertainty.decompose_uncertainty`
and pairs it with ground-truth errors.  A method-agnostic intermediate
schema (:class:`CalibrationDataset` / :class:`ProteinCalibrationRecord`)
means future MC-Dropout, frozen-trunk pLDDT or tau-sweep archives plug in
without touching any statistic below.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .ensemble import read_manifest_members
from .metrics import (
    aligned_residue_errors,
    auroc,
    bootstrap_ci,
    calculate_tm_score,
    kabsch_align,
    pairwise_tm,
    pearson,
    per_residue_lddt_hard,
    risk_coverage_curve,
    spearman,
)
from .schema import load_samples_archive, off_diagonal_upper_mean, read_summary_json
from .uncertainty import decompose_uncertainty

PROTEIN_PREDICTORS = (
    "global_epistemic",
    "global_aleatoric",
    "global_total",
    "local_epistemic_mean",
    "local_aleatoric_mean",
    "local_total_mean",
)

PROTEIN_ERRORS = (
    "prot_err_tm_mean",
    "prot_err_tm_ens_medoid",
    "prot_err_tm_mirror_inv",
    "prot_err_lddt_hard_mean",
    "prot_err_rmsd_angstrom",
)

RESIDUE_PREDICTORS = (
    "local_epistemic",
    "local_aleatoric",
    "local_total",
    "ens_rmsf_angstrom",
)

RESIDUE_ERRORS = ("res_err_lddt_hard", "res_err_ca_angstrom")


@dataclass
class ProteinCalibrationRecord:
    """One protein's ground-truth errors paired with UQ predictors."""

    index: int
    protein_id: str
    chain: str
    length: int
    scalars: dict[str, float]
    residue_indices: np.ndarray
    residue_errors: dict[str, np.ndarray]
    residue_predictors: dict[str, np.ndarray]
    xyz: np.ndarray


@dataclass
class CalibrationDataset:
    """Method-agnostic calibration dataset over a completed ensemble."""

    records: list[ProteinCalibrationRecord]
    M: int
    K: int
    cutoff: float
    estimator: str
    thresholds: tuple[float, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


def _nanmean(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def _ci(values: Sequence[float], alpha: float = 0.05) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 10:
        return [float("nan"), float("nan")]
    return [
        float(np.percentile(arr, 100.0 * alpha / 2.0)),
        float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0))),
    ]


def _rank_fraction(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    keep = np.isfinite(arr)
    n = int(keep.sum())
    if n == 0:
        return out
    order = np.argsort(arr[keep], kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    out[keep] = ranks / max(n - 1, 1)
    return out


def _make_subsets(
    M: int, sizes: Sequence[int], repeats: int, seed: int
) -> dict[int, list[tuple[int, ...]]]:
    rng = np.random.default_rng(int(seed))
    subsets: dict[int, list[tuple[int, ...]]] = {}
    for size in sizes:
        m_s = int(size)
        if m_s < 2 or m_s > M:
            continue
        if m_s == M:
            subsets[m_s] = [tuple(range(M))]
            continue
        seen: set[tuple[int, ...]] = set()
        draws: list[tuple[int, ...]] = []
        attempts = 0
        limit = max(int(repeats) * 50, 100)
        while len(draws) < int(repeats) and attempts < limit:
            attempts += 1
            combo = tuple(sorted(
                rng.choice(M, size=m_s, replace=False).tolist()))
            if combo in seen:
                continue
            seen.add(combo)
            draws.append(combo)
        if draws:
            subsets[m_s] = draws
    return subsets


def load_calibration_dataset(
    archives: Sequence[Path | str],
    *,
    cutoff: float = 15.0,
    estimator: str = "unbiased",
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> CalibrationDataset:
    """Load archives into the intermediate calibration schema."""
    loaded = [
        load_samples_archive(
            path, cutoff=cutoff, thresholds=thresholds,
            compute_lddt_hard=True,
        )
        for path in archives
    ]
    if len(loaded) < 2:
        raise ValueError("Calibration needs at least two archives")
    M = len(loaded)
    K = int(loaded[0]["coords"].shape[1])
    if estimator not in ("unbiased", "plugin"):
        raise ValueError(f"Unknown estimator: {estimator!r}")
    records: list[ProteinCalibrationRecord] = []
    n = len(loaded[0]["ids"])
    for i in range(n):
        valid = loaded[0]["valid"][i]
        if not valid.any() or int(valid.sum()) < 2:
            continue
        length = int(valid.sum())
        indices = np.flatnonzero(valid)
        true = loaded[0]["true"][i]
        t_valid = true[valid]
        coords_stack = np.stack([
            loaded[m]["coords"][i][:, valid].astype(np.float64)
            for m in range(M)
        ])
        hard_stack = np.stack([
            np.asarray(loaded[m]["lddt_hard"][i], dtype=np.float64)[:, valid]
            for m in range(M)
        ])
        smooth_med: list[float] = []
        rmsf_models: list[np.ndarray] = []
        medoids: list[int] = []
        tm_draws: list[np.ndarray] = []
        for m, archive in enumerate(loaded):
            medoids.append(int(archive["medoid"][i]))
            if archive["lddt_smooth"] is not None:
                smooth = np.asarray(
                    archive["lddt_smooth"][i], dtype=np.float64)
                smooth_med.append(float(np.nanmean(
                    smooth[int(archive["medoid"][i])][valid])))
            if archive["rmsf"] is not None:
                rmsf_models.append(np.asarray(
                    archive["rmsf"][i], dtype=np.float64)[valid])
            tm_arr = archive["tm_vs_true"]
            if tm_arr is not None:
                tm_draws.append(np.asarray(tm_arr[i], dtype=np.float64))
            else:
                draws = coords_stack[m]
                tm_draws.append(np.array([
                    calculate_tm_score(
                        kabsch_align(t_valid, draws[k]), t_valid)
                    for k in range(K)
                ]))
        tm_stack = np.stack(tm_draws)
        scores = decompose_uncertainty(coords_stack, cutoff)

        aligned_errors = []
        rmsd_all = []
        tm_mirror_all = []
        flips = 0
        flips_margin = 0
        draws_count = 0
        for m, archive in enumerate(loaded):
            err = aligned_residue_errors(
                archive["coords"][i], true, valid)
            err_valid = err[:, valid]
            aligned_errors.append(err_valid)
            rmsd_all.append(np.sqrt(np.nanmean(err_valid ** 2, axis=1)))
            for k in range(K):
                draw = coords_stack[m][k]
                positive = float(tm_stack[m, k])
                negative = calculate_tm_score(
                    kabsch_align(t_valid, -draw), t_valid)
                tm_mirror_all.append(max(positive, negative))
                flips += int(negative > positive)
                flips_margin += int(negative > positive + 0.05)
                draws_count += 1
        res_err_lddt = 1.0 - hard_stack.mean(axis=(0, 1))
        res_err_ca = np.stack(aligned_errors).mean(axis=(0, 1))
        rmsd_mean = float(np.mean(np.stack(rmsd_all)))

        candidates = np.stack([
            coords_stack[m][medoids[m]] for m in range(M)
        ])
        pair_tm = pairwise_tm(candidates)
        best = int(np.argmax(pair_tm.sum(axis=1)))
        ens_draw = candidates[best]
        tm_ens = calculate_tm_score(
            kabsch_align(t_valid, ens_draw), t_valid)
        tm_ens_neg = calculate_tm_score(
            kabsch_align(t_valid, -ens_draw), t_valid)
        hard_ens = float(hard_stack[best, medoids[best]].mean())

        bias = "_unbiased" if estimator == "unbiased" else ""
        local_epi = np.asarray(scores[f"local_between{bias}"], dtype=np.float64)
        local_ale = np.asarray(scores[f"local_within{bias}"], dtype=np.float64)
        local_tot = np.asarray(scores[f"local_total{bias}"], dtype=np.float64)
        if len(rmsf_models) == M:
            ens_rmsf = np.mean(np.stack(rmsf_models), axis=0)
        else:
            per_model = []
            for m in range(M):
                draws = coords_stack[m]
                ref = draws[medoids[m]]
                aligned = np.stack([
                    kabsch_align(ref, draws[k]) for k in range(K)
                ])
                centered = aligned - aligned.mean(axis=0)
                per_model.append(np.sqrt(
                    np.mean(np.sum(centered ** 2, axis=-1), axis=0)))
            ens_rmsf = np.mean(np.stack(per_model), axis=0)

        plugin_fields = {
            "aleatoric": off_diagonal_upper_mean(scores["within"]),
            "epistemic": off_diagonal_upper_mean(scores["between"]),
            "total": off_diagonal_upper_mean(scores["total"]),
        }
        unbiased_fields = {
            "aleatoric": off_diagonal_upper_mean(scores["within_unbiased"]),
            "epistemic": off_diagonal_upper_mean(scores["between_unbiased"]),
            "total": off_diagonal_upper_mean(scores["total_unbiased"]),
        }
        local_plugin = {
            "aleatoric": _nanmean(scores["local_within"]),
            "epistemic": _nanmean(scores["local_between"]),
            "total": _nanmean(scores["local_total"]),
        }
        local_unbiased = {
            "aleatoric": _nanmean(scores["local_within_unbiased"]),
            "epistemic": _nanmean(scores["local_between_unbiased"]),
            "total": _nanmean(scores["local_total_unbiased"]),
        }
        if estimator == "unbiased":
            active_global = unbiased_fields
            active_local = local_unbiased
        else:
            active_global = plugin_fields
            active_local = local_plugin

        def fraction(epi: float, total: float) -> float:
            if np.isfinite(epi) and np.isfinite(total) and total > 0:
                return 100.0 * epi / total
            return float("nan")

        scalars: dict[str, float] = {
            "id": str(loaded[0]["ids"][i]),
            "chain": str(loaded[0]["chains"][i]),
            "length": float(length),
            "global_epistemic": active_global["epistemic"],
            "global_aleatoric": active_global["aleatoric"],
            "global_total": active_global["total"],
            "local_epistemic_mean": active_local["epistemic"],
            "local_aleatoric_mean": active_local["aleatoric"],
            "local_total_mean": active_local["total"],
            "global_epistemic_unbiased": unbiased_fields["epistemic"],
            "global_epistemic_plugin": plugin_fields["epistemic"],
            "global_aleatoric_unbiased": unbiased_fields["aleatoric"],
            "global_aleatoric_plugin": plugin_fields["aleatoric"],
            "global_total_unbiased": unbiased_fields["total"],
            "global_total_plugin": plugin_fields["total"],
            "local_epistemic_unbiased": local_unbiased["epistemic"],
            "local_epistemic_plugin": local_plugin["epistemic"],
            "local_aleatoric_unbiased": local_unbiased["aleatoric"],
            "local_aleatoric_plugin": local_plugin["aleatoric"],
            "local_total_unbiased": local_unbiased["total"],
            "local_total_plugin": local_plugin["total"],
            "epistemic_fraction_global_unbiased_pct": fraction(
                unbiased_fields["epistemic"], unbiased_fields["total"]),
            "epistemic_fraction_global_plugin_pct": fraction(
                plugin_fields["epistemic"], plugin_fields["total"]),
            "epistemic_fraction_global_active_pct": fraction(
                active_global["epistemic"], active_global["total"]),
            "ens_rmsf_mean_angstrom": _nanmean(ens_rmsf),
            "tm_mean": float(tm_stack.mean()),
            "tm_ens_medoid": float(tm_ens),
            "tm_mirror_inv_mean": float(np.mean(tm_mirror_all)),
            "lddt_ca_hard_mean": float(hard_stack.mean()),
            "lddt_ca_hard_medoid_ens": hard_ens,
            "lddt_ca_smooth_medoid": (
                float(np.mean(smooth_med)) if smooth_med
                else float("nan")),
            "rmsd_angstrom": rmsd_mean,
            "prot_mirror_flip_rate": flips / max(draws_count, 1),
            "prot_mirror_flip_rate_pct": (
                100.0 * flips / max(draws_count, 1)),
            "prot_mirror_flip_rate_margin05": (
                flips_margin / max(draws_count, 1)),
            "prot_err_tm_mean": 1.0 - float(tm_stack.mean()),
            "prot_err_tm_ens_medoid": 1.0 - float(tm_ens),
            "prot_err_tm_mirror_inv": 1.0 - float(
                np.mean(tm_mirror_all)),
            "prot_err_lddt_hard_mean": 1.0 - float(hard_stack.mean()),
            "prot_err_rmsd_angstrom": rmsd_mean,
            "within_spearman_epistemic_lddt": spearman(
                local_epi, res_err_lddt),
            "within_pearson_epistemic_lddt": pearson(
                local_epi, res_err_lddt),
            "within_spearman_epistemic_ca": spearman(local_epi, res_err_ca),
            "within_pearson_epistemic_ca": pearson(local_epi, res_err_ca),
        }
        records.append(ProteinCalibrationRecord(
            index=i,
            protein_id=scalars["id"],
            chain=scalars["chain"],
            length=length,
            scalars=scalars,
            residue_indices=indices,
            residue_errors={
                "res_err_lddt_hard": res_err_lddt,
                "res_err_ca_angstrom": res_err_ca,
            },
            residue_predictors={
                "local_epistemic": local_epi,
                "local_aleatoric": local_ale,
                "local_total": local_tot,
                "ens_rmsf_angstrom": ens_rmsf,
            },
            xyz=ens_draw,
        ))
    metadata: dict[str, Any] = {"n_archives": M}
    summary_path = Path(archives[0]).parent / "summary.json"
    if summary_path.exists():
        metadata["member_summary"] = read_summary_json(summary_path)
    return CalibrationDataset(
        records=records,
        M=M,
        K=K,
        cutoff=float(cutoff),
        estimator=estimator,
        thresholds=tuple(float(c) for c in thresholds),
        metadata=metadata,
    )


def _pooled_stats(
    records: Sequence[ProteinCalibrationRecord],
    predictors: Sequence[str],
    errors: Sequence[str],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for p_idx, predictor in enumerate(predictors):
        out[predictor] = {}
        values_by_group = [
            np.asarray(r.residue_predictors[predictor], dtype=np.float64)
            for r in records
        ]
        for e_idx, error in enumerate(errors):
            errors_by_group = [
                np.asarray(r.residue_errors[error], dtype=np.float64)
                for r in records
            ]
            x_all = np.concatenate(values_by_group)
            y_all = np.concatenate(errors_by_group)
            rho = spearman(x_all, y_all)
            r = pearson(x_all, y_all)
            n_groups = len(records)

            def make_stat(fn, xs_groups=values_by_group,
                          ys_groups=errors_by_group):
                def stat(idx):
                    xs = np.concatenate([xs_groups[g] for g in idx])
                    ys = np.concatenate([ys_groups[g] for g in idx])
                    return fn(xs, ys)
                return stat

            base_seed = seed + 17 * p_idx + 2 * e_idx
            rho_ci = bootstrap_ci(
                make_stat(spearman), n_groups, n_boot=n_boot,
                seed=base_seed)
            r_ci = bootstrap_ci(
                make_stat(pearson), n_groups, n_boot=n_boot,
                seed=base_seed + 1)
            out[predictor][error] = {
                "spearman": float(rho),
                "pearson": float(r),
                "spearman_ci": list(rho_ci),
                "pearson_ci": list(r_ci),
                "n_residues": int(len(x_all)),
            }
    return out


def _within_stats(
    records: Sequence[ProteinCalibrationRecord],
    predictors: Sequence[str],
    errors: Sequence[str],
) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for predictor in predictors:
        out[predictor] = {}
        for error in errors:
            rhos: list[float] = []
            for record in records:
                x = np.asarray(
                    record.residue_predictors[predictor], dtype=np.float64)
                y = np.asarray(
                    record.residue_errors[error], dtype=np.float64)
                keep = np.isfinite(x) & np.isfinite(y)
                if int(keep.sum()) < 3:
                    continue
                rho = spearman(x[keep], y[keep])
                if np.isfinite(rho):
                    rhos.append(float(rho))
            if not rhos:
                continue
            arr = np.asarray(rhos, dtype=np.float64)
            out[predictor][error] = {
                "median": float(np.median(arr)),
                "mean": float(arr.mean()),
                "iqr": [
                    float(np.percentile(arr, 25)),
                    float(np.percentile(arr, 75)),
                ],
                "fraction_positive": float((arr > 0).mean()),
                "n_proteins": int(arr.size),
            }
    return out


def _protein_corr_stats(
    records: Sequence[ProteinCalibrationRecord],
    predictors: Sequence[str],
    errors: Sequence[str],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    arrays = {
        key: np.array(
            [float(r.scalars.get(key, np.nan)) for r in records],
            dtype=np.float64)
        for key in {*predictors, *errors}
    }
    n = len(records)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for p_idx, predictor in enumerate(predictors):
        out[predictor] = {}
        x = arrays[predictor]
        for e_idx, error in enumerate(errors):
            y = arrays[error]
            base_seed = seed + 31 * p_idx + 2 * e_idx

            def stat_rho(idx, xs=x, ys=y):
                return spearman(xs[idx], ys[idx])

            def stat_r(idx, xs=x, ys=y):
                return pearson(xs[idx], ys[idx])

            rho_ci = bootstrap_ci(
                stat_rho, n, n_boot=n_boot, seed=base_seed)
            r_ci = bootstrap_ci(stat_r, n, n_boot=n_boot, seed=base_seed + 1)
            out[predictor][error] = {
                "spearman": float(spearman(x, y)),
                "pearson": float(pearson(x, y)),
                "spearman_ci": list(rho_ci),
                "pearson_ci": list(r_ci),
                "n_proteins": n,
            }
    return out


def _compact_curve(
    coverage: np.ndarray, risk: np.ndarray, *, max_points: int = 80
) -> dict[str, list[float]]:
    """Downsample a risk-coverage curve for compact JSON storage."""
    cov = np.asarray(coverage, dtype=np.float64)
    val = np.asarray(risk, dtype=np.float64)
    if cov.size == 0 or val.size == 0:
        return {"coverage": [], "risk": []}
    count = min(int(cov.size), max(int(max_points), 2))
    idx = np.unique(np.linspace(0, cov.size - 1, count).astype(int))
    return {
        "coverage": cov[idx].tolist(),
        "risk": val[idx].tolist(),
    }


def _selective_core(uncertainties: np.ndarray, risks: np.ndarray) -> dict[str, Any]:
    curve = risk_coverage_curve(uncertainties, risks)
    at = dict(curve["risk_at_coverage"])
    values = {}
    for key, value in at.items():
        values[key] = (
            float(1.0 - value) if np.isfinite(value) else float("nan"))
    return {
        "aurc": float(curve["aurc"]),
        "oracle_aurc": float(curve["oracle_aurc"]),
        "e_aurc": float(curve["e_aurc"]),
        "random_aurc": float(curve["random_aurc"]),
        "risk_at_coverage": at,
        "value_at_coverage": values,
        "curve": _compact_curve(
            curve["coverage"], curve["selective_risk"]),
    }


def _selective_bootstrap(
    uncertainties: np.ndarray,
    risks: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, list[float]]:
    n = len(uncertainties)
    rng = np.random.default_rng(int(seed))
    aurc: list[float] = []
    e_aurc: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        curve = risk_coverage_curve(uncertainties[idx], risks[idx])
        if np.isfinite(curve["aurc"]):
            aurc.append(float(curve["aurc"]))
            e_aurc.append(float(curve["e_aurc"]))
    return {"aurc_ci": _ci(aurc), "e_aurc_ci": _ci(e_aurc)}


def _selective_grouped_bootstrap(
    uncertainty_groups: Sequence[np.ndarray],
    risk_groups: Sequence[np.ndarray],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, list[float]]:
    n_groups = len(uncertainty_groups)
    rng = np.random.default_rng(int(seed))
    aurc: list[float] = []
    e_aurc: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_groups, n_groups)
        x = np.concatenate([uncertainty_groups[g] for g in idx])
        y = np.concatenate([risk_groups[g] for g in idx])
        curve = risk_coverage_curve(x, y)
        if np.isfinite(curve["aurc"]):
            aurc.append(float(curve["aurc"]))
            e_aurc.append(float(curve["e_aurc"]))
    return {"aurc_ci": _ci(aurc), "e_aurc_ci": _ci(e_aurc)}


def _decile_reliability(
    uncertainties: np.ndarray, errors: np.ndarray, n_bins: int = 10
) -> list[dict[str, float]]:
    u = np.asarray(uncertainties, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    keep = np.isfinite(u) & np.isfinite(e)
    u, e = u[keep], e[keep]
    n = len(u)
    if n == 0:
        return []
    order = np.argsort(u, kind="mergesort")
    u_sorted, e_sorted = u[order], e[order]
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    bins: list[dict[str, float]] = []
    for b in range(n_bins):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        bins.append({
            "bin": b + 1,
            "count": int(hi - lo),
            "mean_uncertainty": float(u_sorted[lo:hi].mean()),
            "mean_error": float(e_sorted[lo:hi].mean()),
            "std_error": (
                float(e_sorted[lo:hi].std(ddof=1))
                if hi - lo > 1 else 0.0),
        })
    return bins


def _auroc_block(
    predictors: Mapping[str, np.ndarray],
    flags: Mapping[str, np.ndarray],
    *,
    n_boot: int,
    seed: int,
    grouped: bool = False,
    group_ids: np.ndarray | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for p_name, scores in predictors.items():
        out[p_name] = {}
        for f_idx, (f_name, labels) in enumerate(flags.items()):
            labels_arr = np.asarray(labels, dtype=bool)
            value = auroc(scores, labels_arr)
            n_pos = int(labels_arr.sum())
            n_neg = int(labels_arr.size - n_pos)
            if grouped and group_ids is not None:
                groups = [np.flatnonzero(group_ids == g)
                          for g in np.unique(group_ids)]

                def stat(idx, sc=scores, lb=labels_arr, gs=groups):
                    sel = np.concatenate([gs[g] for g in idx])
                    return auroc(sc[sel], lb[sel])
            else:
                def stat(idx, sc=scores, lb=labels_arr):
                    return auroc(sc[idx], lb[idx])
            n_groups = (
                len(np.unique(group_ids)) if grouped and group_ids is not None
                else len(scores))
            ci = bootstrap_ci(
                stat, n_groups, n_boot=n_boot, seed=seed + 13 * f_idx)
            out[p_name][f_name] = {
                "auroc": float(value),
                "ci": list(ci),
                "n_pos": n_pos,
                "n_neg": n_neg,
            }
    return out


def _select_examples(
    records: Sequence[ProteinCalibrationRecord],
    examples: int,
    seed: int,
) -> list[tuple[str, int]]:
    if examples <= 0 or not records:
        return []
    n = len(records)
    tm = np.array([r.scalars["tm_mean"] for r in records])
    mir = np.array([r.scalars["tm_mirror_inv_mean"] for r in records])
    epi = np.array([r.scalars["global_epistemic"] for r in records])
    ale_local = np.array(
        [r.scalars["local_aleatoric_mean"] for r in records])
    flips = np.array(
        [r.scalars["prot_mirror_flip_rate"] for r in records])
    r_err = _rank_fraction(1.0 - tm)
    r_epi = _rank_fraction(epi)
    r_err_mir = _rank_fraction(1.0 - mir)
    r_ale = _rank_fraction(ale_local)
    r_flips = _rank_fraction(flips)

    def clean(values: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(values), values, 0.0)

    archetypes = (
        ("well_calibrated_confident", clean((1.0 - r_err) + (1.0 - r_epi))),
        ("well_calibrated_uncertain", clean(r_err + r_epi)),
        ("overconfident_failure",
         clean(r_err_mir + (1.0 - r_epi))),
        ("underconfident_conservative",
         clean((1.0 - r_err) + r_epi)),
        ("high_aleatoric_flexible", clean(r_ale)),
        ("mirror_flip_case", clean(r_flips)),
    )
    chosen: list[tuple[str, int]] = []
    used: set[int] = set()
    for archetype, score in archetypes:
        if len(chosen) >= examples:
            break
        order = np.argsort(-score)
        pick = None
        for idx in order:
            if int(idx) not in used:
                pick = int(idx)
                break
        if pick is None:
            pick = int(order[0])
        used.add(pick)
        chosen.append((archetype, pick))
    if len(chosen) < examples:
        from .visualize import select_indices

        for idx in select_indices(n, examples):
            if len(chosen) >= examples:
                break
            if int(idx) not in used:
                used.add(int(idx))
                chosen.append(("evenly_spaced", int(idx)))
    return chosen


def _json_default(value: Any):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON")


def run_calibration(
    archives: Sequence[Path | str],
    out_dir: Path | str,
    *,
    cutoff: float = 15.0,
    estimator: str = "unbiased",
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    m_ablation: Sequence[int] = (2, 3, 5, 8, 10),
    m_repeats: int = 20,
    n_boot: int = 1000,
    seed: int = 42,
    examples: int = 6,
    plotly_js: str = "directory",
    manifest_meta: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Run the full calibration analysis and write all report artifacts."""
    archives = [Path(path) for path in archives]
    loaded = [
        load_samples_archive(
            path, cutoff=cutoff, thresholds=thresholds,
            compute_lddt_hard=True)
        for path in archives
    ]
    if len(loaded) < 2:
        raise ValueError("Calibration needs at least two archives")
    for archive in loaded:
        if archive["true"] is None:
            raise ValueError(
                "Calibration requires reference coordinates (ground truth)")
    reference = loaded[0]
    for archive in loaded[1:]:
        if (
            archive["ids"] != reference["ids"]
            or archive["chains"] != reference["chains"]
            or not np.array_equal(archive["valid"], reference["valid"])
        ):
            raise ValueError("Archives do not share the same protein list")
    M = len(loaded)
    K = int(reference["coords"].shape[1])
    n = len(reference["ids"])
    sizes = sorted({int(size) for size in m_ablation if 2 <= int(size) <= M})
    subsets = _make_subsets(M, sizes, m_repeats, seed)
    ablation_keys = [
        (m_s, r)
        for m_s in sorted(subsets)
        for r in range(len(subsets[m_s]))
    ]
    global_epi_store: dict[tuple[int, int], np.ndarray] = {
        key: np.full(n, np.nan, dtype=np.float64) for key in ablation_keys
    }
    local_epi_store: dict[tuple[int, int], list[np.ndarray | None]] = {
        key: [None] * n for key in ablation_keys
    }
    member_tm_medoid = np.zeros((n, M), dtype=np.float64)
    member_tm_mean = np.zeros((n, M), dtype=np.float64)
    pairwise_medoid_tm = np.zeros((n, M, M), dtype=np.float64)
    records: list[ProteinCalibrationRecord] = []

    for i in range(n):
        valid = reference["valid"][i]
        if not valid.any() or int(valid.sum()) < 2:
            continue
        length = int(valid.sum())
        indices = np.flatnonzero(valid)
        true = reference["true"][i]
        t_valid = true[valid]
        coords_stack = np.stack([
            loaded[m]["coords"][i][:, valid].astype(np.float64)
            for m in range(M)
        ])
        hard_stack = np.stack([
            np.asarray(loaded[m]["lddt_hard"][i], dtype=np.float64)[
                :, valid]
            for m in range(M)
        ])
        smooth_med: list[float] = []
        rmsf_models: list[np.ndarray] = []
        medoids: list[int] = []
        tm_draws: list[np.ndarray] = []
        for m, archive in enumerate(loaded):
            medoid = int(archive["medoid"][i])
            medoids.append(medoid)
            if archive["lddt_smooth"] is not None:
                smooth = np.asarray(
                    archive["lddt_smooth"][i], dtype=np.float64)
                smooth_med.append(float(np.nanmean(smooth[medoid][valid])))
            if archive["rmsf"] is not None:
                rmsf_models.append(np.asarray(
                    archive["rmsf"][i], dtype=np.float64)[valid])
            tm_arr = archive["tm_vs_true"]
            if tm_arr is not None:
                tm_draws.append(np.asarray(tm_arr[i], dtype=np.float64))
            else:
                draws = coords_stack[m]
                tm_draws.append(np.array([
                    calculate_tm_score(
                        kabsch_align(t_valid, draws[k]), t_valid)
                    for k in range(K)
                ]))
        tm_stack = np.stack(tm_draws)
        scores = decompose_uncertainty(coords_stack, cutoff)

        aligned_errors = []
        rmsd_all = []
        tm_mirror_all = []
        flips = 0
        flips_margin = 0
        draws_count = 0
        for m, archive in enumerate(loaded):
            err = aligned_residue_errors(archive["coords"][i], true, valid)
            err_valid = err[:, valid]
            aligned_errors.append(err_valid)
            rmsd_all.append(np.sqrt(np.nanmean(err_valid ** 2, axis=1)))
            for k in range(K):
                draw = coords_stack[m][k]
                positive = float(tm_stack[m, k])
                negative = calculate_tm_score(
                    kabsch_align(t_valid, -draw), t_valid)
                tm_mirror_all.append(max(positive, negative))
                flips += int(negative > positive)
                flips_margin += int(negative > positive + 0.05)
                draws_count += 1
        res_err_lddt = 1.0 - hard_stack.mean(axis=(0, 1))
        res_err_ca = np.stack(aligned_errors).mean(axis=(0, 1))
        rmsd_mean = float(np.mean(np.stack(rmsd_all)))

        candidates = np.stack([
            coords_stack[m][medoids[m]] for m in range(M)
        ])
        pair_tm = pairwise_tm(candidates)
        best = int(np.argmax(pair_tm.sum(axis=1)))
        ens_draw = candidates[best]
        tm_ens = calculate_tm_score(
            kabsch_align(t_valid, ens_draw), t_valid)
        tm_ens_neg = calculate_tm_score(
            kabsch_align(t_valid, -ens_draw), t_valid)
        hard_ens = float(hard_stack[best, medoids[best]].mean())

        bias = "_unbiased" if estimator == "unbiased" else ""
        local_epi = np.asarray(
            scores[f"local_between{bias}"], dtype=np.float64)
        local_ale = np.asarray(
            scores[f"local_within{bias}"], dtype=np.float64)
        local_tot = np.asarray(
            scores[f"local_total{bias}"], dtype=np.float64)
        if len(rmsf_models) == M:
            ens_rmsf = np.mean(np.stack(rmsf_models), axis=0)
        else:
            per_model = []
            for m in range(M):
                draws = coords_stack[m]
                ref = draws[medoids[m]]
                aligned = np.stack([
                    kabsch_align(ref, draws[k]) for k in range(K)
                ])
                centered = aligned - aligned.mean(axis=0)
                per_model.append(np.sqrt(
                    np.mean(np.sum(centered ** 2, axis=-1), axis=0)))
            ens_rmsf = np.mean(np.stack(per_model), axis=0)

        plugin_fields = {
            "aleatoric": off_diagonal_upper_mean(scores["within"]),
            "epistemic": off_diagonal_upper_mean(scores["between"]),
            "total": off_diagonal_upper_mean(scores["total"]),
        }
        unbiased_fields = {
            "aleatoric": off_diagonal_upper_mean(scores["within_unbiased"]),
            "epistemic": off_diagonal_upper_mean(scores["between_unbiased"]),
            "total": off_diagonal_upper_mean(scores["total_unbiased"]),
        }
        local_plugin = {
            "aleatoric": _nanmean(scores["local_within"]),
            "epistemic": _nanmean(scores["local_between"]),
            "total": _nanmean(scores["local_total"]),
        }
        local_unbiased = {
            "aleatoric": _nanmean(scores["local_within_unbiased"]),
            "epistemic": _nanmean(scores["local_between_unbiased"]),
            "total": _nanmean(scores["local_total_unbiased"]),
        }
        if estimator == "unbiased":
            active_global = unbiased_fields
            active_local = local_unbiased
        else:
            active_global = plugin_fields
            active_local = local_plugin

        def fraction(epi: float, total: float) -> float:
            if np.isfinite(epi) and np.isfinite(total) and total > 0:
                return 100.0 * epi / total
            return float("nan")

        scalars = {
            "id": str(reference["ids"][i]),
            "chain": str(reference["chains"][i]),
            "length": float(length),
            "global_epistemic": active_global["epistemic"],
            "global_aleatoric": active_global["aleatoric"],
            "global_total": active_global["total"],
            "local_epistemic_mean": active_local["epistemic"],
            "local_aleatoric_mean": active_local["aleatoric"],
            "local_total_mean": active_local["total"],
            "global_epistemic_unbiased": unbiased_fields["epistemic"],
            "global_epistemic_plugin": plugin_fields["epistemic"],
            "global_aleatoric_unbiased": unbiased_fields["aleatoric"],
            "global_aleatoric_plugin": plugin_fields["aleatoric"],
            "global_total_unbiased": unbiased_fields["total"],
            "global_total_plugin": plugin_fields["total"],
            "local_epistemic_unbiased": local_unbiased["epistemic"],
            "local_epistemic_plugin": local_plugin["epistemic"],
            "local_aleatoric_unbiased": local_unbiased["aleatoric"],
            "local_aleatoric_plugin": local_plugin["aleatoric"],
            "local_total_unbiased": local_unbiased["total"],
            "local_total_plugin": local_plugin["total"],
            "epistemic_fraction_global_unbiased_pct": fraction(
                unbiased_fields["epistemic"], unbiased_fields["total"]),
            "epistemic_fraction_global_plugin_pct": fraction(
                plugin_fields["epistemic"], plugin_fields["total"]),
            "epistemic_fraction_global_active_pct": fraction(
                active_global["epistemic"], active_global["total"]),
            "ens_rmsf_mean_angstrom": _nanmean(ens_rmsf),
            "tm_mean": float(tm_stack.mean()),
            "tm_ens_medoid": float(tm_ens),
            "tm_mirror_inv_mean": float(np.mean(tm_mirror_all)),
            "lddt_ca_hard_mean": float(hard_stack.mean()),
            "lddt_ca_hard_medoid_ens": hard_ens,
            "lddt_ca_smooth_medoid": (
                float(np.mean(smooth_med)) if smooth_med
                else float("nan")),
            "rmsd_angstrom": rmsd_mean,
            "prot_mirror_flip_rate": flips / max(draws_count, 1),
            "prot_mirror_flip_rate_pct": (
                100.0 * flips / max(draws_count, 1)),
            "prot_mirror_flip_rate_margin05": (
                flips_margin / max(draws_count, 1)),
            "prot_err_tm_mean": 1.0 - float(tm_stack.mean()),
            "prot_err_tm_ens_medoid": 1.0 - float(tm_ens),
            "prot_err_tm_mirror_inv": 1.0 - float(
                np.mean(tm_mirror_all)),
            "prot_err_lddt_hard_mean": 1.0 - float(hard_stack.mean()),
            "prot_err_rmsd_angstrom": rmsd_mean,
            "within_spearman_epistemic_lddt": spearman(
                local_epi, res_err_lddt),
            "within_pearson_epistemic_lddt": pearson(
                local_epi, res_err_lddt),
            "within_spearman_epistemic_ca": spearman(local_epi, res_err_ca),
            "within_pearson_epistemic_ca": pearson(local_epi, res_err_ca),
        }
        record_pos = len(records)
        records.append(ProteinCalibrationRecord(
            index=i,
            protein_id=scalars["id"],
            chain=scalars["chain"],
            length=length,
            scalars=scalars,
            residue_indices=indices,
            residue_errors={
                "res_err_lddt_hard": res_err_lddt,
                "res_err_ca_angstrom": res_err_ca,
            },
            residue_predictors={
                "local_epistemic": local_epi,
                "local_aleatoric": local_ale,
                "local_total": local_tot,
                "ens_rmsf_angstrom": ens_rmsf,
            },
            xyz=ens_draw,
        ))
        member_tm_medoid[i] = tm_stack[np.arange(M), medoids]
        member_tm_mean[i] = tm_stack.mean(axis=1)
        pairwise_medoid_tm[i] = pair_tm

        if ablation_keys:
            diff = (
                coords_stack[:, :, :, None, :]
                - coords_stack[:, :, None, :, :])
            distances = np.linalg.norm(diff, axis=-1)
            mu = distances.mean(axis=1)
            var = distances.var(axis=1, ddof=1)
            eye = np.eye(length, dtype=bool)
            for m_s in sorted(subsets):
                for r, subset in enumerate(subsets[m_s]):
                    key = (m_s, r)
                    idx = list(subset)
                    mu_s = mu[idx]
                    var_s = var[idx]
                    within = var_s.mean(axis=0)
                    mean_dist = mu_s.mean(axis=0)
                    between = np.maximum(
                        0.0, mu_s.var(axis=0, ddof=1) - within / K)
                    neighbours = (mean_dist <= cutoff) & ~eye
                    counts = neighbours.sum(axis=1)
                    local_epi_s = np.divide(
                        (between * neighbours).sum(axis=1),
                        counts,
                        out=np.full(length, np.nan, dtype=np.float64),
                        where=counts > 0,
                    )
                    global_epi_store[key][record_pos] = (
                        off_diagonal_upper_mean(between))
                    local_epi_store[key][record_pos] = local_epi_s

    if not records:
        raise RuntimeError("No proteins with ground truth were loaded")

    pooled = _pooled_stats(
        records, RESIDUE_PREDICTORS, RESIDUE_ERRORS,
        n_boot=n_boot, seed=seed + 101)
    within = _within_stats(records, RESIDUE_PREDICTORS, RESIDUE_ERRORS)
    protein_corr = _protein_corr_stats(
        records, PROTEIN_PREDICTORS, PROTEIN_ERRORS,
        n_boot=n_boot, seed=seed + 202)

    def scalar_array(key: str) -> np.ndarray:
        return np.array(
            [float(r.scalars.get(key, np.nan)) for r in records],
            dtype=np.float64)

    tm_mean = scalar_array("tm_mean")
    tm_ens = scalar_array("tm_ens_medoid")
    tm_mirror = scalar_array("tm_mirror_inv_mean")
    lddt_hard = scalar_array("lddt_ca_hard_mean")
    protein_risks = {
        "1 - tm_mean": 1.0 - tm_mean,
        "1 - tm_mirror_inv_mean": 1.0 - tm_mirror,
        "1 - lddt_ca_hard_mean": 1.0 - lddt_hard,
    }
    protein_rankers = {
        "global_epistemic": scalar_array("global_epistemic"),
        "global_total": scalar_array("global_total"),
        "global_aleatoric": scalar_array("global_aleatoric"),
        "local_epistemic_mean": scalar_array("local_epistemic_mean"),
    }
    rng = np.random.default_rng(seed + 303)
    random_protein = rng.random(len(records))
    selective_protein: dict[str, dict[str, Any]] = {}
    for r_idx, (risk_name, risk) in enumerate(protein_risks.items()):
        block: dict[str, Any] = {}
        for k_idx, (ranker, uncertainty) in enumerate(
                protein_rankers.items()):
            core = _selective_core(uncertainty, risk)
            core.update(_selective_bootstrap(
                uncertainty, risk, n_boot=n_boot,
                seed=seed + 400 + 10 * r_idx + k_idx))
            block[ranker] = core
        core_random = _selective_core(random_protein, risk)
        core_random.update(_selective_bootstrap(
            random_protein, risk, n_boot=n_boot,
            seed=seed + 400 + 10 * r_idx + 7))
        block["random"] = core_random
        core_oracle = _selective_core(risk, risk)
        core_oracle.update(_selective_bootstrap(
            risk, risk, n_boot=n_boot,
            seed=seed + 400 + 10 * r_idx + 8))
        block["oracle"] = core_oracle
        selective_protein[risk_name] = block

    residue_risk_groups = [
        np.asarray(r.residue_errors["res_err_lddt_hard"], dtype=np.float64)
        for r in records
    ]
    residue_rankers_groups = {
        name: [
            np.asarray(r.residue_predictors[name], dtype=np.float64)
            for r in records
        ]
        for name in RESIDUE_PREDICTORS
    }
    rng_res = np.random.default_rng(seed + 404)
    residue_rankers_groups["random"] = [
        rng_res.random(len(g)) for g in residue_risk_groups
    ]
    residue_rankers_groups["oracle"] = residue_risk_groups
    selective_residue: dict[str, dict[str, Any]] = {}
    block_res: dict[str, Any] = {}
    for k_idx, (ranker, groups) in enumerate(
            residue_rankers_groups.items()):
        x_all = np.concatenate(groups)
        y_all = np.concatenate(residue_risk_groups)
        core = _selective_core(x_all, y_all)
        core.update(_selective_grouped_bootstrap(
            groups, residue_risk_groups, n_boot=n_boot,
            seed=seed + 500 + k_idx))
        block_res[ranker] = core
    selective_residue["1 - lddt_ca_hard"] = block_res

    residue_err_flat = np.concatenate(residue_risk_groups)
    residue_lddt_flat = 1.0 - residue_err_flat
    ca_err_groups = [
        np.asarray(r.residue_errors["res_err_ca_angstrom"], dtype=np.float64)
        for r in records
    ]
    residue_limit_labels = {
        "lddt_ca_hard < 0.60": residue_lddt_flat < 0.60,
        "ca_err_angstrom > 4.0": np.concatenate(ca_err_groups) > 4.0,
    }
    residue_predictor_flat = {
        name: np.concatenate([
            np.asarray(r.residue_predictors[name], dtype=np.float64)
            for r in records
        ])
        for name in RESIDUE_PREDICTORS
    }
    group_ids = np.concatenate([
        np.full(len(r.residue_errors["res_err_lddt_hard"]), pos)
        for pos, r in enumerate(records)
    ])
    auroc_protein = _auroc_block(
        {
            "global_epistemic": scalar_array("global_epistemic"),
            "global_total": scalar_array("global_total"),
            "global_aleatoric": scalar_array("global_aleatoric"),
            "local_epistemic_mean": scalar_array("local_epistemic_mean"),
            "local_total_mean": scalar_array("local_total_mean"),
        },
        {
            "tm_mean < 0.50": tm_mean < 0.50,
            "tm_mean < 0.70": tm_mean < 0.70,
            "tm_mirror_inv_mean < 0.50": tm_mirror < 0.50,
            "lddt_ca_hard_mean < 0.60": lddt_hard < 0.60,
        },
        n_boot=n_boot, seed=seed + 600,
    )
    auroc_residue = _auroc_block(
        residue_predictor_flat,
        residue_limit_labels,
        n_boot=n_boot, seed=seed + 700,
        grouped=True, group_ids=group_ids,
    )

    reliability = {
        "global_epistemic vs 1 - tm_mean": _decile_reliability(
            scalar_array("global_epistemic"), 1.0 - tm_mean),
        "global_epistemic vs 1 - tm_mirror_inv_mean": _decile_reliability(
            scalar_array("global_epistemic"), 1.0 - tm_mirror),
        "local_epistemic vs 1 - lddt_ca_hard": _decile_reliability(
            residue_predictor_flat["local_epistemic"], residue_err_flat),
    }

    ablation_rows: list[dict[str, Any]] = []
    if ablation_keys:
        tm_lddt_err = 1.0 - lddt_hard
        for m_s in sorted(subsets):
            n_subsets = len(subsets[m_s])
            collect: dict[str, list[float]] = {
                "tm_ens_medoid": [],
                "tm_ens_mean": [],
                "prot_spearman_epistemic_tm_err": [],
                "prot_spearman_epistemic_lddt_err": [],
                "res_spearman_local_epistemic_vs_lddt_err": [],
                "prot_aurc_tm": [],
                "prot_e_aurc_tm": [],
            }
            per_protein_global = np.full(
                (n_subsets, len(records)), np.nan, dtype=np.float64)
            for r, subset in enumerate(subsets[m_s]):
                key = (m_s, r)
                global_epi = global_epi_store[key]
                per_protein_global[r] = global_epi
                idx = list(subset)
                tm_ens_medoid = np.zeros(len(records), dtype=np.float64)
                for pi in range(len(records)):
                    sub = pairwise_medoid_tm[
                        records[pi].index][np.ix_(idx, idx)]
                    best_local = int(np.argmax(sub.sum(axis=1)))
                    tm_ens_medoid[pi] = member_tm_medoid[
                        records[pi].index, idx[best_local]]
                tm_ens_mean = member_tm_mean[
                    [rec.index for rec in records]][:, idx].mean(axis=1)
                tm_err = 1.0 - tm_ens_medoid
                collect["tm_ens_medoid"].append(
                    float(np.nanmean(tm_ens_medoid)))
                collect["tm_ens_mean"].append(float(np.nanmean(tm_ens_mean)))
                collect["prot_spearman_epistemic_tm_err"].append(
                    spearman(global_epi, tm_err))
                collect["prot_spearman_epistemic_lddt_err"].append(
                    spearman(global_epi, tm_lddt_err))
                xs, ys = [], []
                for pi, rec in enumerate(records):
                    local = local_epi_store[key][pi]
                    if local is None:
                        continue
                    xs.append(local)
                    ys.append(rec.residue_errors["res_err_lddt_hard"])
                if xs:
                    collect[
                        "res_spearman_local_epistemic_vs_lddt_err"
                    ].append(spearman(np.concatenate(xs), np.concatenate(ys)))
                curve = risk_coverage_curve(global_epi, tm_err)
                collect["prot_aurc_tm"].append(float(curve["aurc"]))
                collect["prot_e_aurc_tm"].append(float(curve["e_aurc"]))
            row: dict[str, Any] = {
                "M_s": int(m_s),
                "n_subsets": int(n_subsets),
            }
            for name, values in collect.items():
                arr = np.asarray(values, dtype=np.float64)
                finite = arr[np.isfinite(arr)]
                row[f"{name}_mean"] = (
                    float(finite.mean()) if finite.size else float("nan"))
                row[f"{name}_std"] = (
                    float(finite.std(ddof=1)) if finite.size > 1
                    else (0.0 if finite.size else float("nan")))
            row["mean_global_epistemic_unbiased"] = float(
                np.nanmean(per_protein_global))
            if n_subsets > 1:
                means = np.nanmean(per_protein_global, axis=0)
                stds = np.nanstd(per_protein_global, axis=0, ddof=1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cv = np.where(means > 0, stds / means, np.nan)
                row["epistemic_cross_subset_cv"] = float(np.nanmean(cv))
            else:
                row["epistemic_cross_subset_cv"] = 0.0
            ablation_rows.append(row)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = out_dir / "examples"
    selected = _select_examples(records, int(examples), seed)
    example_records: list[dict[str, Any]] = []
    links: dict[int, str] = {}
    from .visualize import write_calibration_protein_html
    from .reporting import archetype_label

    for e_idx, (archetype, pos) in enumerate(selected):
        record = records[pos]
        per_residue = {
            "indices": record.residue_indices,
            "xyz": record.xyz,
            "error_lddt": record.residue_errors["res_err_lddt_hard"],
            "error_ca": record.residue_errors["res_err_ca_angstrom"],
            "local_epistemic": record.residue_predictors["local_epistemic"],
            "local_aleatoric": record.residue_predictors["local_aleatoric"],
            "local_total": record.residue_predictors["local_total"],
        }
        protein_scalars = dict(record.scalars)
        protein_scalars.update({
            "archetype": archetype,
            "id": record.protein_id,
            "chain": record.chain,
            "length": float(record.length),
            "estimator": estimator,
        })
        stem = Path(record.protein_id).stem
        name = f"{e_idx:02d}_{archetype}_{stem}_{record.chain}.html"
        estimator_label = (
            "Unbiased" if estimator == "unbiased" else "Plug-in")
        write_calibration_protein_html(
            examples_dir / name,
            protein=protein_scalars,
            per_residue=per_residue,
            title=(f"{stem} · Chain {record.chain} "
                   f"(L = {int(record.length)})"),
            subtitle=(f"Archetype: {archetype_label(archetype)} · "
                      f"M={M}, K={K} · {estimator_label} estimator"),
            plotly_js=plotly_js,
            js_dir=out_dir,
            js_depth=1,
            back_link=(
                "../calibration_report.html", "Back to calibration report"),
        )
        links[pos] = f"examples/{name}"
        entry: dict[str, Any] = {
            "archetype": archetype,
            "index": int(record.index),
            "id": record.protein_id,
            "chain": record.chain,
            "length": int(record.length),
            "href": f"examples/{name}",
        }
        for key in (
            "tm_mean",
            "tm_ens_medoid",
            "tm_mirror_inv_mean",
            "lddt_ca_hard_mean",
            "lddt_ca_smooth_medoid",
            "rmsd_angstrom",
            "prot_mirror_flip_rate_pct",
            "global_epistemic_unbiased",
            "global_epistemic_plugin",
            "global_aleatoric_unbiased",
            "global_aleatoric_plugin",
            "global_total_unbiased",
            "global_total_plugin",
            "local_epistemic_unbiased",
            "local_epistemic_plugin",
            "local_aleatoric_unbiased",
            "local_aleatoric_plugin",
            "local_total_unbiased",
            "local_total_plugin",
            "epistemic_fraction_global_unbiased_pct",
            "within_spearman_epistemic_lddt",
            "within_pearson_epistemic_lddt",
            "within_spearman_epistemic_ca",
            "within_pearson_epistemic_ca",
        ):
            entry[key] = record.scalars.get(key)
        example_records.append(entry)

    per_protein_rows = []
    for pos, record in enumerate(records):
        row = dict(record.scalars)
        row["index"] = int(record.index)
        per_protein_rows.append(row)

    csv_path = out_dir / "calibration_per_protein.csv"
    if per_protein_rows:
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=list(per_protein_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_protein_rows)
    ablation_csv = out_dir / "m_ablation.csv"
    if ablation_rows:
        with open(ablation_csv, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=list(ablation_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ablation_rows)

    metadata_source: dict[str, Any] = {}
    summary_path = archives[0].parent / "summary.json"
    if summary_path.exists():
        metadata_source = read_summary_json(summary_path)
    summary = {
        "format": "foldit-calibration-report-v1",
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "M": M,
        "K": K,
        "N": len(records),
        "n_residues": int(sum(len(r.residue_indices) for r in records)),
        "cutoff": float(cutoff),
        "estimator": estimator,
        "seed": int(seed),
        "n_boot": int(n_boot),
        "predictors": list(PROTEIN_PREDICTORS),
        "protein_errors": list(PROTEIN_ERRORS),
        "residue_predictors": list(RESIDUE_PREDICTORS),
        "residue_errors": list(RESIDUE_ERRORS),
        "pooled_residue": pooled,
        "within_protein": within,
        "protein_corr": protein_corr,
        "selective_protein": selective_protein,
        "selective_residue": selective_residue,
        "auroc_protein": auroc_protein,
        "auroc_residue": auroc_residue,
        "reliability": reliability,
        "ablation": ablation_rows,
        "examples": example_records,
        "source_archives": [str(path) for path in archives],
        "metadata": {
            "member_summary": metadata_source,
            "manifest": list(manifest_meta) if manifest_meta else None,
        },
    }
    summary_path_out = out_dir / "calibration_summary.json"
    with open(summary_path_out, "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)

    from .visualize import write_calibration_report

    report_path = write_calibration_report(
        out_dir,
        summary=summary,
        per_protein=per_protein_rows,
        links=links,
        title="Calibration Report",
        plotly_js=plotly_js,
    )
    print(
        f"Saved calibration report for {len(records)} proteins "
        f"(M={M}, K={K}) to {out_dir}")
    return report_path


def _discover_archives(directory: Path) -> list[Path]:
    directory = Path(directory)
    candidates = []
    for model_dir in sorted(directory.glob("model_*")):
        path = model_dir / "samples.npz"
        if path.is_file():
            candidates.append(path)
    if not candidates:
        single = directory / "samples.npz"
        if single.is_file():
            candidates.append(single)
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ensemble-dir", type=Path, default=None,
        help="directory containing model_XX/samples.npz")
    parser.add_argument("--archives", nargs="+", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--estimator", default="unbiased",
                        choices=["unbiased", "plugin"])
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--m-ablation", type=int, nargs="+",
                        default=[2, 3, 5, 8, 10])
    parser.add_argument("--m-repeats", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--plotly-js", default="directory",
                        choices=["directory", "cdn", "inline"])
    args = parser.parse_args()
    archives = args.archives
    if archives is None:
        if args.ensemble_dir is None:
            parser.error("provide --ensemble-dir or --archives")
        archives = _discover_archives(args.ensemble_dir)
    if not archives:
        parser.error("no archives found")
    manifest_meta = None
    if args.manifest is not None:
        try:
            manifest_meta = read_manifest_members(args.manifest)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"Could not read manifest metadata: {exc}")
    run_calibration(
        archives,
        args.out,
        cutoff=args.cutoff,
        estimator=args.estimator,
        m_ablation=args.m_ablation,
        m_repeats=args.m_repeats,
        n_boot=args.n_boot,
        seed=args.seed,
        examples=args.examples,
        plotly_js=args.plotly_js,
        manifest_meta=manifest_meta,
    )


if __name__ == "__main__":
    main()
