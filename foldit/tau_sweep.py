"""Multi-tau sensitivity analysis, finite-K bias checks, and HTML report.

Consumes a directory of completed ``foldit.ensemble`` + ``foldit.calibration``
condition runs (same M, K and ``valid`` split, different sampling
temperatures) and writes ``tau_sweep_summary.json``, ``tau_sweep_summary.csv``
and ``tau_sweep_report.html``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import _make_subsets, _nanmean
from .metrics import spearman
from .reporting import (
    _ci_text,
    _decorate_text,
    _file_size_text,
    _fig_grid,
    _fmt,
    _log_positive_mask,
    _mean_std_text,
    render_details,
    render_figure_card,
    render_glossary,
    render_html_page,
    render_raw_data_card,
    render_section,
    render_summary_table,
    resolve_plotlyjs,
)
from .schema import load_samples_archive, read_per_protein_json

NLL_TABLE_MODELS = (
    "single_model_aleatoric",
    "single_model_aleatoric_model_00",
    "ensemble_aleatoric_only",
    "ensemble_total_unbiased",
    "ensemble_total_plugin",
    "homoscedastic_baseline",
)

NLL_MODEL_LABELS = {
    "single_model_aleatoric":
        "Single-Model Aleatoric (mean over M models)",
    "single_model_aleatoric_model_00":
        "Single-Model Aleatoric (model_00 alone)",
    "ensemble_aleatoric_only":
        "Ensemble Aleatoric Only (μ_ens + V_within, unbiased)",
    "ensemble_total_unbiased":
        "Ensemble Total Unbiased (μ_ens + V_total, unbiased)",
    "ensemble_total_plugin":
        "Ensemble Total Plug-in (μ_ens + V_total, plug-in)",
    "homoscedastic_baseline":
        "Homoscedastic Baseline (5-fold CV train MSE)",
}


# ---------------------------------------------------------------------------
# Discovery and loading
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _read_cal_rows(cal_dir: Path) -> list[dict[str, Any]]:
    path = cal_dir / "calibration_per_protein.csv"
    rows: list[dict[str, Any]] = []
    with open(path, newline="") as fh:
        for raw in csv.DictReader(fh):
            rec: dict[str, Any] = {}
            for key, value in raw.items():
                if key in ("id", "chain"):
                    rec[key] = value
                    continue
                try:
                    rec[key] = float(value)
                except (TypeError, ValueError):
                    rec[key] = value
            rows.append(rec)
    return rows


def _infer_sampler_tau(run_dir: Path) -> tuple[str, float]:
    name = run_dir.name.lower()
    sampler = "ode" if "ode" in name else "sde"
    tau = 0.0
    if "tau" in name:
        tail = name.split("tau", 1)[1]
        try:
            tau = float(tail)
        except ValueError:
            tau = 0.0
    return sampler, tau


def _ensemble_summary_path(run_dir: Path) -> Path | None:
    for candidate in (
        run_dir / "ensemble_summary.json",
        run_dir / "ensemble_report" / "ensemble_summary.json",
    ):
        if candidate.is_file():
            return candidate
    return None


def _is_condition_dir(path: Path) -> bool:
    if not path.is_dir() or _ensemble_summary_path(path) is None:
        return False
    return (
        path / "calibration_report" / "calibration_summary.json"
    ).is_file()


def discover_conditions(runs: Sequence[Path | str]) -> list[Path]:
    """Discover completed condition directories from a root or list."""
    dirs: list[Path] = []
    seen: set[Path] = set()
    for run in runs:
        run_path = Path(run)
        if not run_path.is_dir():
            raise ValueError(f"Missing run directory: {run_path}")
        if _is_condition_dir(run_path):
            candidates = [run_path]
        else:
            candidates = sorted(
                p for p in run_path.iterdir()
                if _is_condition_dir(p)
            )
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            dirs.append(cand)
    if not dirs:
        raise ValueError("No completed condition runs discovered")
    return dirs


def load_condition(run_dir: Path) -> dict[str, Any]:
    """Load condition metadata and validate required analysis artifacts."""
    run_dir = Path(run_dir)
    ens_path = _ensemble_summary_path(run_dir)
    if ens_path is None:
        raise ValueError(f"Missing ensemble_summary.json in {run_dir}")
    ens = _read_json(ens_path)
    cal_dir = run_dir / "calibration_report"
    cal_path = cal_dir / "calibration_summary.json"
    if not cal_path.is_file():
        raise ValueError(
            f"Missing calibration_summary.json in {run_dir}; run "
            f"foldit.calibration first")
    cal = _read_json(cal_path)
    sampler = ens.get("sampler")
    if sampler is None:
        sampler, inferred_tau = _infer_sampler_tau(run_dir)
        tau = _num(ens.get("tau"), inferred_tau)
    else:
        tau = _num(ens.get("tau"), 0.0)
    M = int(ens.get("M", cal.get("M", 0)))
    K = int(ens.get("K", cal.get("K", 0)))
    N = int(ens.get("N", cal.get("N", 0)))
    return {
        "run": run_dir.name,
        "path": str(run_dir),
        "sampler": str(sampler),
        "tau": float(tau),
        "M": M,
        "K": K,
        "N": N,
        "steps": ens.get("steps"),
        "eta": ens.get("eta"),
        "seed": ens.get("seed"),
        "cutoff": float(cal.get("cutoff", 15.0)),
    }


def _num(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out


def _condition_sort_key(cond: Mapping[str, Any]) -> tuple[int, float]:
    if str(cond.get("sampler", "")).lower() == "ode":
        return (0, 0.0)
    return (1, _num(cond.get("tau"), 0.0))


def _tau_label(cond: Mapping[str, Any]) -> str:
    if str(cond.get("sampler", "")).lower() == "ode":
        return "ODE"
    return f"{float(cond.get('tau', 0.0)):g}"


def _condition_title(cond: Mapping[str, Any]) -> str:
    if str(cond.get("sampler", "")).lower() == "ode":
        return "ODE (τ = 0)"
    return f"SDE τ = {float(cond.get('tau', 0.0)):g}"


def _condition_short(cond: Mapping[str, Any]) -> str:
    if str(cond.get("sampler", "")).lower() == "ode":
        return "ODE"
    return f"SDE\u00a0τ={_tau_label(cond)}"


# ---------------------------------------------------------------------------
# Metric extraction
# ---------------------------------------------------------------------------


def compute_quality(run_dir: Path, cond: Mapping[str, Any]) -> dict[str, float]:
    """Structural quality metrics averaged over the valid set."""
    run_dir = Path(run_dir)
    rows = _read_cal_rows(run_dir / "calibration_report")
    model_dirs = sorted(
        p for p in run_dir.glob("model_*")
        if p.is_dir() and (p / "samples.npz").is_file()
    )
    per_model_rows = []
    for mdir in model_dirs:
        pp = mdir / "per_protein.json"
        if pp.is_file():
            per_model_rows.append(read_per_protein_json(pp))

    def flat_mean(field: str) -> float:
        vals: list[float] = []
        for recs in per_model_rows:
            vals.extend(float(r.get(field, float("nan"))) for r in recs)
        return _nanmean(vals)

    tm_best: np.ndarray | None = None
    member_medoid_means: list[float] = []
    for mdir in model_dirs:
        with np.load(mdir / "samples.npz", allow_pickle=False) as data:
            key = "tm_vs_true" if "tm_vs_true" in data.files else "tm"
            arr = np.asarray(data[key], dtype=np.float64)
            if "medoid" in data.files and arr.ndim == 2:
                medoid = np.asarray(data["medoid"], dtype=np.int64)
                idx = np.clip(medoid, 0, arr.shape[1] - 1)
                vals = arr[np.arange(arr.shape[0]), idx]
                member_medoid_means.append(_nanmean(vals))
        tm_best = arr if tm_best is None else np.maximum(tm_best, arr)
    tm_oracle = (
        float(np.nanmean(np.nanmax(tm_best, axis=1)))
        if tm_best is not None and tm_best.size else float("nan")
    )
    return {
        "tm_mean": _nanmean([r.get("tm_mean") for r in rows]),
        "tm_ens_medoid": _nanmean([r.get("tm_ens_medoid") for r in rows]),
        "tm_member_medoid_mean": _nanmean(member_medoid_means),
        "tm_oracle": tm_oracle,
        "lddt_ca_hard_mean": _nanmean(
            [r.get("lddt_ca_hard_mean") for r in rows]),
        "rmsd": _nanmean([r.get("rmsd_angstrom") for r in rows]),
        "bond_err": flat_mean("bond_len_err_angstrom"),
        "clash": flat_mean("clash_excess_per_res_angstrom"),
        "chirality_pct": flat_mean("chirality_right_pct"),
        "mirror_flip_pct": _nanmean(
            [r.get("prot_mirror_flip_rate_pct") for r in rows]),
    }


def compute_anova(run_dir: Path, cond: Mapping[str, Any]) -> dict[str, Any]:
    """Global/local variance decomposition and boundary-clipping rates."""
    run_dir = Path(run_dir)
    rows = _read_cal_rows(run_dir / "calibration_report")
    cutoff = float(cond.get("cutoff", 15.0))
    out: dict[str, Any] = {}
    for region in ("global", "local"):
        epi_u_key = f"{region}_epistemic_unbiased"
        epi_p_key = f"{region}_epistemic_plugin"
        ale_u_key = f"{region}_aleatoric_unbiased"
        ale_p_key = f"{region}_aleatoric_plugin"
        tot_u_key = f"{region}_total_unbiased"
        tot_p_key = f"{region}_total_plugin"
        means = {
            "aleatoric_unbiased": _nanmean(
                [r.get(ale_u_key) for r in rows]),
            "aleatoric_plugin": _nanmean(
                [r.get(ale_p_key) for r in rows]),
            "epistemic_unbiased": _nanmean(
                [r.get(epi_u_key) for r in rows]),
            "epistemic_plugin": _nanmean(
                [r.get(epi_p_key) for r in rows]),
            "total_unbiased": _nanmean(
                [r.get(tot_u_key) for r in rows]),
            "total_plugin": _nanmean(
                [r.get(tot_p_key) for r in rows]),
        }
        ratios: list[float] = []
        for r in rows:
            epi = r.get(epi_u_key)
            tot = r.get(tot_u_key)
            if (
                isinstance(epi, float) and isinstance(tot, float)
                and np.isfinite(epi) and np.isfinite(tot) and tot > 0
            ):
                ratios.append(100.0 * epi / tot)
        mean_of_ratios = _nanmean(ratios)
        ratio_of_means = (
            100.0 * means["epistemic_unbiased"] / means["total_unbiased"]
            if means["total_unbiased"] > 0 else float("nan")
        )
        means["epistemic_share_mean_of_ratios_pct"] = mean_of_ratios
        means["epistemic_share_ratio_of_means_pct"] = ratio_of_means
        out[region] = means

    zero_counts = {
        "global": [0, 0],
        "local": [0, 0],
    }
    for i in range(len(rows)):
        path = run_dir / f"protein_{i:04d}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            if "between_unbiased" not in files:
                continue
            between = np.asarray(
                data["between_unbiased"], dtype=np.float64)
            length = between.shape[0]
            iu, ju = np.triu_indices(length, 1)
            vals = between[iu, ju]
            fin = np.isfinite(vals)
            zero_counts["global"][0] += int((vals[fin] == 0.0).sum())
            zero_counts["global"][1] += int(fin.sum())
            if "mean_distance" in files:
                mean_dist = np.asarray(
                    data["mean_distance"], dtype=np.float64)
                nb = fin & (mean_dist[iu, ju] <= cutoff)
                lvals = vals[nb]
                zero_counts["local"][0] += int((lvals == 0.0).sum())
                zero_counts["local"][1] += int(lvals.size)
    for region in ("global", "local"):
        num, den = zero_counts[region]
        out[region]["zero_clipped_pairs_pct"] = (
            100.0 * num / den if den > 0 else float("nan"))
        out[region]["n_clipped_pairs"] = int(num)
        out[region]["n_pairs"] = int(den)
    return out


def compute_collinearity(
    run_dir: Path, cond: Mapping[str, Any]
) -> dict[str, Any]:
    """Aleatoric-epistemic Spearman collinearity at protein/residue level."""
    run_dir = Path(run_dir)
    rows = _read_cal_rows(run_dir / "calibration_report")
    across_global = spearman(
        np.array([r.get("global_epistemic_unbiased", np.nan)
                  for r in rows], dtype=np.float64),
        np.array([r.get("global_aleatoric_unbiased", np.nan)
                  for r in rows], dtype=np.float64),
    )
    across_local = spearman(
        np.array([r.get("local_epistemic_unbiased", np.nan)
                  for r in rows], dtype=np.float64),
        np.array([r.get("local_aleatoric_unbiased", np.nan)
                  for r in rows], dtype=np.float64),
    )
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    rhos: list[float] = []
    for i in range(len(rows)):
        path = run_dir / f"protein_{i:04d}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            if (
                "local_between_unbiased" not in files
                or "local_within_unbiased" not in files
            ):
                continue
            epi = np.asarray(
                data["local_between_unbiased"], dtype=np.float64)
            ale = np.asarray(
                data["local_within_unbiased"], dtype=np.float64)
        keep = np.isfinite(epi) & np.isfinite(ale)
        if int(keep.sum()) < 3:
            continue
        xs.append(epi[keep])
        ys.append(ale[keep])
        rho = spearman(epi[keep], ale[keep])
        if np.isfinite(rho):
            rhos.append(float(rho))
    pooled = (
        spearman(np.concatenate(xs), np.concatenate(ys))
        if xs else float("nan")
    )
    rhos_arr = np.asarray(rhos, dtype=np.float64)
    return {
        "across_protein_global": float(across_global),
        "across_protein_local": float(across_local),
        "pooled_residue": float(pooled),
        "within_chain_median": (
            float(np.median(rhos_arr)) if rhos_arr.size
            else float("nan")),
        "within_chain_iqr": (
            [float(np.percentile(rhos_arr, 25)),
             float(np.percentile(rhos_arr, 75))]
            if rhos_arr.size else [float("nan"), float("nan")]),
        "n_chains": int(rhos_arr.size),
    }


def _get(mapping: Any, *keys: str, default: Any = None) -> Any:
    cur = mapping
    for key in keys:
        try:
            cur = cur[key]
        except (KeyError, TypeError, IndexError):
            return default
        if cur is None:
            return default
    return cur


def compute_single_model_baseline(run_dir: Path) -> dict[str, Any]:
    """Extract the Single-Model Spread Baseline (Baseline 1) aggregate."""
    run_dir = Path(run_dir)
    cal = _read_json(
        run_dir / "calibration_report" / "calibration_summary.json")
    base = cal.get("single_model_baseline") or {}
    agg = base.get("aggregate") or {}
    return {
        "n_models": base.get("n_models"),
        "predictors": base.get("predictors") or [],
        "residue_predictors": base.get("residue_predictors") or [],
        "aggregate": agg if isinstance(agg, dict) else {},
    }


def _baseline_mean(
    baseline: Mapping[str, Any] | None,
    section: str,
    predictor: str,
    field: str,
) -> float:
    value = _get(
        baseline, "aggregate", section, predictor, field, "mean")
    return _num(value)


def compute_ranking(run_dir: Path, cond: Mapping[str, Any]) -> dict[str, Any]:
    """Error ranking, selective prediction, AUROC and NLL blocks."""
    run_dir = Path(run_dir)
    cal = _read_json(run_dir / "calibration_report" /
                     "calibration_summary.json")
    prot_tm = _get(
        cal, "protein_corr", "global_epistemic", "prot_err_tm_mean") or {}
    prot_lddt = _get(
        cal, "protein_corr", "global_epistemic",
        "prot_err_lddt_hard_mean") or {}
    res_lddt = _get(
        cal, "pooled_residue", "local_epistemic",
        "res_err_lddt_hard") or {}
    within_lddt = _get(
        cal, "within_protein", "local_epistemic",
        "res_err_lddt_hard") or {}
    sel_prot = _get(
        cal, "selective_protein", "1 - tm_mean", "global_epistemic") or {}
    sel_res = _get(
        cal, "selective_residue", "1 - lddt_ca_hard",
        "local_epistemic") or {}
    auroc_p_tm = _get(
        cal, "auroc_protein", "global_epistemic",
        "tm_mean < 0.50") or {}
    auroc_p_lddt = _get(
        cal, "auroc_protein", "local_epistemic_mean",
        "lddt_ca_hard_mean < 0.60") or {}
    auroc_p_lddt_global = _get(
        cal, "auroc_protein", "global_epistemic",
        "lddt_ca_hard_mean < 0.60") or {}
    auroc_res = _get(
        cal, "auroc_residue", "local_epistemic",
        "lddt_ca_hard < 0.60") or {}
    nll_regions = _get(cal, "pairwise_nll", "regions") or {}
    nll_block: dict[str, dict[str, dict[str, Any]]] = {}
    for region in ("global", "local"):
        block = nll_regions.get(region) or {}
        region_out: dict[str, dict[str, Any]] = {}
        for model_name in NLL_TABLE_MODELS:
            item = block.get(model_name)
            if not item:
                continue
            region_out[model_name] = {
                key: item.get(key)
                for key in (
                    "nll", "nll_ci", "median_nll", "rms_z",
                    "pi95_coverage", "cal_nll", "cal_rms_z",
                    "cal_pi95_coverage", "alpha_mean", "alpha_std",
                    "n_proteins", "n_pairs_mean",
                )
                if key in item
            }
        nll_block[region] = region_out
    nll_floor: dict[str, dict[str, dict[str, float]]] = {}
    for region in ("global", "local"):
        block = nll_regions.get(region) or {}
        fs = block.get("floor_sensitivity")
        if isinstance(fs, dict):
            nll_floor[region] = {
                str(floor): {
                    str(model): float(value)
                    for model, value in models.items()
                    if isinstance(value, (int, float))
                    and math.isfinite(float(value))
                }
                for floor, models in fs.items()
                if isinstance(models, dict)
            }
    return {
        "protein_spearman_vs_tm": prot_tm.get("spearman"),
        "protein_spearman_vs_tm_ci": prot_tm.get("spearman_ci"),
        "protein_spearman_vs_lddt": prot_lddt.get("spearman"),
        "protein_spearman_vs_lddt_ci": prot_lddt.get("spearman_ci"),
        "residue_spearman_vs_lddt": res_lddt.get("spearman"),
        "residue_spearman_vs_lddt_ci": res_lddt.get("spearman_ci"),
        "within_chain_median_rho": within_lddt.get("median"),
        "within_chain_fraction_positive": within_lddt.get(
            "fraction_positive"),
        "protein_aurc_tm": sel_prot.get("aurc"),
        "protein_aurc_tm_ci": sel_prot.get("aurc_ci"),
        "protein_e_aurc_tm": sel_prot.get("e_aurc"),
        "protein_e_aurc_tm_ci": sel_prot.get("e_aurc_ci"),
        "retained_tm_80": _get(
            sel_prot, "value_at_coverage", "80%"),
        "protein_aurc_lddt": _get(
            cal, "selective_protein", "1 - lddt_ca_hard_mean",
            "global_epistemic", "aurc"),
        "protein_e_aurc_lddt": _get(
            cal, "selective_protein", "1 - lddt_ca_hard_mean",
            "global_epistemic", "e_aurc"),
        "residue_aurc_lddt": sel_res.get("aurc"),
        "residue_aurc_lddt_ci": sel_res.get("aurc_ci"),
        "residue_e_aurc_lddt": sel_res.get("e_aurc"),
        "residue_e_aurc_lddt_ci": sel_res.get("e_aurc_ci"),
        "auroc_protein_tm50": auroc_p_tm.get("auroc"),
        "auroc_protein_tm50_ci": auroc_p_tm.get("ci"),
        "auroc_protein_lddt60": auroc_p_lddt.get("auroc"),
        "auroc_protein_lddt60_global": auroc_p_lddt_global.get("auroc"),
        "auroc_residue_lddt60": auroc_res.get("auroc"),
        "nll": nll_block,
        "nll_floor_sensitivity": nll_floor,
    }


# ---------------------------------------------------------------------------
# Finite-K bias verification (CPU)
# ---------------------------------------------------------------------------


def _local_pair_weights(
    mean_distance: np.ndarray,
    iu: np.ndarray,
    ju: np.ndarray,
    length: int,
    cutoff: float,
) -> np.ndarray:
    """Weights turning pair values into a residue-averaged local mean."""
    neighbours = mean_distance <= float(cutoff)
    counts = np.zeros(length, dtype=np.int64)
    if bool(neighbours.any()):
        np.add.at(counts, iu[neighbours], 1)
        np.add.at(counts, ju[neighbours], 1)
    valid_res = int((counts > 0).sum())
    weights = np.zeros(mean_distance.shape[0], dtype=np.float64)
    if not bool(neighbours.any()) or valid_res == 0:
        return weights
    ci = counts[iu[neighbours]].astype(np.float64)
    cj = counts[ju[neighbours]].astype(np.float64)
    wi = np.divide(
        1.0, ci, out=np.zeros_like(ci), where=ci > 0)
    wj = np.divide(
        1.0, cj, out=np.zeros_like(cj), where=cj > 0)
    weights[neighbours] = (wi + wj) / float(valid_res)
    return weights


def compute_finite_k_bias(
    run_dir: Path,
    *,
    k_values: Sequence[int] = (2, 3, 5, 10, 25),
    repeats: int = 10,
    seed: int = 42,
    cutoff: float = 15.0,
) -> dict[str, Any]:
    """Finite-K subsampling curves for plug-in vs unbiased epistemic var.

    Distance matrices are computed once per model/protein; random draw
    subsets of each ``K_s`` then reuse those matrices to evaluate the ANOVA
    decomposition, exposing the plug-in ``within/K`` upward bias versus the
    unbiased estimator.
    """
    run_dir = Path(run_dir)
    model_dirs = sorted(
        p for p in run_dir.glob("model_*")
        if p.is_dir() and (p / "samples.npz").is_file()
    )
    if not model_dirs:
        raise ValueError(f"No model_* samples.npz in {run_dir}")
    coords_list: list[np.ndarray] = []
    valid_ref: np.ndarray | None = None
    for mdir in model_dirs:
        with np.load(mdir / "samples.npz", allow_pickle=False) as data:
            coords = np.asarray(data["coords"], dtype=np.float32)
            valid = np.asarray(data["valid"]) > 0
        if valid_ref is None:
            valid_ref = valid
        coords_list.append(coords)
    assert valid_ref is not None
    M = len(coords_list)
    K = int(coords_list[0].shape[1])
    N = int(coords_list[0].shape[0])
    k_list = [int(k) for k in k_values if 2 <= int(k) <= K]
    if not k_list:
        raise ValueError(f"Need 2 <= K_s <= K={K}")
    subsets = _make_subsets(K, k_list, int(repeats), int(seed))
    accum: dict[int, list[dict[str, list[float]]]] = {}
    for k_s in sorted(subsets):
        accum[k_s] = [
            {"g_p": [], "g_u": [], "l_p": [], "l_u": [],
             "within_p": [], "within_u": []}
            for _ in subsets[k_s]
        ]
    for i in range(N):
        valid = valid_ref[i]
        if not bool(valid.any()):
            continue
        length = int(valid.sum())
        if length < 2:
            continue
        iu, ju = np.triu_indices(length, 1)
        n_pairs = len(iu)
        dists_flat = np.empty((M, K, n_pairs), dtype=np.float64)
        for m in range(M):
            x = np.asarray(coords_list[m][i][:, valid], dtype=np.float64)
            sq = ((x[:, :, None, :] - x[:, None, :, :]) ** 2).sum(-1)
            dists = np.sqrt(np.maximum(sq, 0.0))
            dists_flat[m] = dists[:, iu, ju]
        for k_s, sub_list in subsets.items():
            kf = float(k_s)
            unbiasing = kf / (kf - 1.0) if k_s > 1 else 0.0
            for r, subset in enumerate(sub_list):
                idx = list(subset)
                sub = dists_flat[:, idx, :]
                mean_m = sub.mean(axis=1)
                meansq_m = (sub * sub).mean(axis=1)
                var_p_m = np.maximum(meansq_m - mean_m * mean_m, 0.0)
                var_u_m = var_p_m * unbiasing
                within_p = var_p_m.mean(axis=0)
                within_u = var_u_m.mean(axis=0)
                mean_of_means = mean_m.mean(axis=0)
                dev = mean_m - mean_of_means[None, :]
                sq_dev = dev * dev
                between_p = sq_dev.mean(axis=0)
                between_u = np.maximum(
                    sq_dev.sum(axis=0) / max(M - 1, 1)
                    - within_u / kf,
                    0.0,
                ) if M > 1 else np.zeros_like(between_p)
                weights = _local_pair_weights(
                    mean_of_means, iu, ju, length, cutoff)
                bucket = accum[k_s][r]
                bucket["g_p"].append(float(between_p.mean()))
                bucket["g_u"].append(float(between_u.mean()))
                bucket["l_p"].append(float(np.sum(between_p * weights)))
                bucket["l_u"].append(float(np.sum(between_u * weights)))
                bucket["within_p"].append(float(within_p.mean()))
                bucket["within_u"].append(float(within_u.mean()))

    regions: dict[str, dict[str, dict[str, float]]] = {
        "global": {}, "local": {},
    }
    for k_s in sorted(accum):
        n_subsets = len(accum[k_s])

        def summarize(prefix: str, mean_key: str) -> dict[str, float]:
            vals = [
                _nanmean(accum[k_s][r][mean_key])
                for r in range(n_subsets)
            ]
            arr = np.asarray(vals, dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            return {
                "mean": float(finite.mean()) if finite.size
                else float("nan"),
                "std": (
                    float(finite.std(ddof=1)) if finite.size > 1
                    else (0.0 if finite.size else float("nan"))),
            }

        for region, pfx in (("global", "g"), ("local", "l")):
            plug = summarize(pfx, f"{pfx}_p")
            unb = summarize(pfx, f"{pfx}_u")
            regions[region][str(k_s)] = {
                "epistemic_plugin_mean": plug["mean"],
                "epistemic_plugin_std": plug["std"],
                "epistemic_unbiased_mean": unb["mean"],
                "epistemic_unbiased_std": unb["std"],
                "n_subsets": int(n_subsets),
            }
    return {
        "k_values": sorted(int(k) for k in accum),
        "repeats": int(repeats),
        "seed": int(seed),
        "regions": regions,
    }


# ---------------------------------------------------------------------------
# Reproducible failure autopsy (CPU)
# ---------------------------------------------------------------------------

_AUTOPSY_CSV_FIELDS = (
    "id", "chain", "L", "tm_mean", "tm_mirror_inv", "hard_lddt",
    "rmsd", "global_epi", "global_ale", "mirror_flip_pct",
    "within_chain_rho_lddt", "rg", "d_nc", "rg_over_L13",
    "rank_gap", "res_hard_lddt_min", "res_hard_lddt_max",
    "res_hard_lddt_iqr",
)


def _rank_ascending(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    keep = np.isfinite(arr)
    if bool(keep.any()):
        order = np.argsort(arr[keep], kind="mergesort")
        ranks = np.empty(order.size, dtype=np.float64)
        ranks[order] = np.arange(order.size, dtype=np.float64)
        out[keep] = ranks
    return out


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(xv) & np.isfinite(yv)
    if int(keep.sum()) < 3:
        return float("nan")
    xv = xv[keep]
    yv = yv[keep]
    if xv.std() == 0.0 or yv.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def _nanmedian(values: Sequence[Any]) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.median(finite)) if finite.size else float("nan")


def _autopsy_inputs(
    run_dir: Path,
) -> tuple[dict[str, Any], list[np.ndarray | None]]:
    model_dirs = sorted(
        p for p in run_dir.glob("model_*")
        if p.is_dir() and (p / "samples.npz").is_file()
    )
    if not model_dirs:
        raise ValueError(f"No model_* samples.npz in {run_dir}")
    ref: dict[str, Any] | None = None
    lddt_arrays: list[np.ndarray | None] = []
    for mdir in model_dirs:
        path = mdir / "samples.npz"
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            if "true" not in files:
                raise ValueError(f"Missing ground truth 'true' in {path}")
            true = np.asarray(data["true"], dtype=np.float64)
            valid = np.asarray(data["valid"]) > 0
            ids = (
                [str(x) for x in data["ids"]] if "ids" in files else None
            )
            chains = (
                [str(x) for x in data["chains"]]
                if "chains" in files else None
            )
            lddt: np.ndarray | None = None
            if "lddt_hard" in files:
                lddt = np.asarray(data["lddt_hard"], dtype=np.float64)
        if lddt is None:
            loaded = load_samples_archive(path, compute_lddt_hard=True)
            lddt = np.asarray(loaded["lddt_hard"], dtype=np.float64)
        if ref is None:
            ref = {
                "true": true, "valid": valid, "ids": ids,
                "chains": chains,
            }
        lddt_arrays.append(lddt)
    assert ref is not None
    return ref, lddt_arrays


def _reference_key_map(ref: Mapping[str, Any]) -> dict[tuple[str, str], int]:
    ids = ref.get("ids")
    if ids is None:
        return {}
    chains = ref.get("chains")
    if chains is None:
        chains = [""] * len(ids)
    return {
        (str(pid), str(chain)): idx
        for idx, (pid, chain) in enumerate(zip(ids, chains, strict=True))
    }


def compute_failure_autopsy(run_dir: Path | str) -> dict[str, Any]:
    """Deterministic geometry and failure-mode autopsy for one run."""
    run_dir = Path(run_dir)
    rows = _read_cal_rows(run_dir / "calibration_report")
    if not rows:
        raise ValueError(f"No calibration rows in {run_dir}")
    ref, lddt_arrays = _autopsy_inputs(run_dir)
    true = np.asarray(ref["true"], dtype=np.float64)
    valid = np.asarray(ref["valid"], dtype=bool)
    key_map = _reference_key_map(ref)
    records: list[dict[str, Any]] = []
    for pos, row in enumerate(rows):
        key = (str(row.get("id", "")), str(row.get("chain", "")))
        idx = key_map.get(key, pos)
        if idx >= true.shape[0]:
            idx = pos
        mask = valid[idx] if idx < valid.shape[0] else np.zeros(0, bool)
        coords = true[idx][mask] if bool(mask.any()) else np.zeros((0, 3))
        if coords.shape[0] >= 1:
            centered = coords - coords.mean(axis=0, keepdims=True)
            rg = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
            d_nc = float(np.linalg.norm(coords[0] - coords[-1]))
        else:
            rg = float("nan")
            d_nc = float("nan")
        try:
            length = int(float(row.get("length", 0.0)))
        except (TypeError, ValueError):
            length = 0
        if length <= 0:
            length = int(mask.sum())
        rg_over = (
            rg / float(np.cbrt(length))
            if np.isfinite(rg) and length > 0 else float("nan")
        )
        parts: list[np.ndarray] = []
        for arr in lddt_arrays:
            if arr is None or idx >= arr.shape[0]:
                continue
            piece = np.asarray(arr[idx], dtype=np.float64)
            if mask.shape[0] == piece.shape[-1]:
                parts.append(piece[:, mask])
        if parts:
            per_res = np.stack(parts).mean(axis=(0, 1))
            finite = per_res[np.isfinite(per_res)]
        else:
            finite = np.zeros(0, dtype=np.float64)
        if finite.size:
            q25, q75 = np.percentile(finite, [25.0, 75.0])
            rmin = float(finite.min())
            rmax = float(finite.max())
            riqr = float(q75 - q25)
        else:
            rmin = rmax = riqr = float("nan")
        records.append({
            "id": str(row.get("id", "")),
            "chain": str(row.get("chain", "")),
            "L": int(length),
            "tm_mean": _num(row.get("tm_mean")),
            "tm_mirror_inv": _num(row.get("tm_mirror_inv_mean")),
            "hard_lddt": _num(row.get("lddt_ca_hard_mean")),
            "rmsd": _num(row.get("rmsd_angstrom")),
            "global_epi": _num(row.get("global_epistemic_unbiased")),
            "global_ale": _num(row.get("global_aleatoric_unbiased")),
            "mirror_flip_pct": _num(
                row.get("prot_mirror_flip_rate_pct")),
            "within_chain_rho_lddt": _num(
                row.get("within_spearman_epistemic_lddt")),
            "rg": float(rg),
            "d_nc": float(d_nc),
            "rg_over_L13": float(rg_over),
            "rank_gap": float("nan"),
            "res_hard_lddt_min": rmin,
            "res_hard_lddt_max": rmax,
            "res_hard_lddt_iqr": riqr,
        })
    n = len(records)
    tm = np.array([r["tm_mean"] for r in records], dtype=np.float64)
    epi = np.array([r["global_epi"] for r in records], dtype=np.float64)
    ale = np.array([r["global_ale"] for r in records], dtype=np.float64)
    hard = np.array([r["hard_lddt"] for r in records], dtype=np.float64)
    flip = np.array(
        [r["mirror_flip_pct"] for r in records], dtype=np.float64)
    rho = np.array(
        [r["within_chain_rho_lddt"] for r in records], dtype=np.float64)
    rg_norm = np.array(
        [r["rg_over_L13"] for r in records], dtype=np.float64)
    tm_err = 1.0 - tm
    gap = _rank_ascending(tm_err) - _rank_ascending(epi)
    for rec, gap_val in zip(records, gap, strict=True):
        rec["rank_gap"] = float(gap_val)
    medians = {
        "n": n,
        "median_rg": _nanmedian([r["rg"] for r in records]),
        "median_d_nc": _nanmedian([r["d_nc"] for r in records]),
        "median_rg_over_L13": _nanmedian(rg_norm),
        "median_epi": _nanmedian(epi),
        "median_tm": _nanmedian(tm),
        "median_hard_lddt": _nanmedian(hard),
    }
    med_epi = medians["median_epi"]
    med_tm = medians["median_tm"]
    over_idx = [
        i for i in range(n)
        if np.isfinite(tm[i]) and np.isfinite(epi[i])
        and epi[i] < med_epi and tm[i] < med_tm
    ]
    over_idx.sort(key=lambda i: (tm[i], records[i]["id"]))
    top_over = [dict(records[i]) for i in over_idx[:8]]
    gap_idx = [i for i in range(n) if np.isfinite(gap[i])]
    gap_idx.sort(key=lambda i: (-gap[i], records[i]["id"]))
    top_gap = [dict(records[i]) for i in gap_idx[:5]]
    under_idx = [
        i for i in range(n)
        if np.isfinite(tm[i]) and np.isfinite(epi[i]) and tm[i] >= 0.75
    ]
    under_idx.sort(key=lambda i: (-epi[i], records[i]["id"]))
    top_under = [dict(records[i]) for i in under_idx[:5]]
    ale_idx = [i for i in range(n) if np.isfinite(ale[i])]
    ale_idx.sort(key=lambda i: (-ale[i], records[i]["id"]))
    top_ale = [dict(records[i]) for i in ale_idx[:5]]
    flip_idx = [i for i in range(n) if np.isfinite(flip[i])]
    flip_idx.sort(key=lambda i: (-flip[i], records[i]["id"]))
    top_flip = [dict(records[i]) for i in flip_idx[:5]]
    rho_idx = [i for i in range(n) if np.isfinite(rho[i])]
    rho_idx.sort(key=lambda i: (rho[i], records[i]["id"]))
    bottom_rho = [dict(records[i]) for i in rho_idx[:5]]
    hard_mask = np.isfinite(hard) & (hard >= 0.75) & np.isfinite(rg_norm)
    n_sub = int(hard_mask.sum())
    compactness = {
        "threshold_hard_lddt": 0.75,
        "n_chains": n_sub,
        "median_rg_over_L13": medians["median_rg_over_L13"],
        "spearman_rg_vs_tm_err": (
            float(spearman(rg_norm[hard_mask], tm_err[hard_mask]))
            if n_sub >= 3 else float("nan")),
        "spearman_rg_vs_rank_gap": (
            float(spearman(rg_norm[hard_mask], gap[hard_mask]))
            if n_sub >= 3 else float("nan")),
        "pearson_rg_vs_tm_err": (
            _pearson(rg_norm[hard_mask], tm_err[hard_mask])
            if n_sub >= 3 else float("nan")),
        "pearson_rg_vs_rank_gap": (
            _pearson(rg_norm[hard_mask], gap[hard_mask])
            if n_sub >= 3 else float("nan")),
    }
    return {
        "source_run": run_dir.name,
        "n_proteins": n,
        "medians": medians,
        "top_overconfident_low_tm": top_over,
        "top_rank_gap": top_gap,
        "top_underconfident": top_under,
        "top_aleatoric": top_ale,
        "top_mirror_flip": top_flip,
        "bottom_within_chain_rho": bottom_rho,
        "compactness_diagnostic": compactness,
        "proteins": records,
    }


def write_failure_autopsy_files(
    out_dir: Path | str, autopsy: Mapping[str, Any]
) -> tuple[Path, Path]:
    """Write standalone ``failure_autopsy.json`` and ``failure_autopsy.csv``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "failure_autopsy.json"
    json_path.write_text(
        json.dumps(_json_safe(autopsy), indent=2), encoding="utf-8")
    csv_path = out_dir / "failure_autopsy.csv"
    proteins = list(autopsy.get("proteins") or [])
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(_AUTOPSY_CSV_FIELDS))
        writer.writeheader()
        for rec in proteins:
            row: dict[str, Any] = {}
            for field in _AUTOPSY_CSV_FIELDS:
                value = rec.get(field)
                if isinstance(value, float) and not math.isfinite(value):
                    row[field] = ""
                else:
                    row[field] = value
            writer.writerow(row)
    return json_path, csv_path


# ---------------------------------------------------------------------------
# Report figures
# ---------------------------------------------------------------------------


def _tau_labels(conditions: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_tau_label(cond) for cond in conditions]


def anova_decomposition_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    anova: Sequence[Mapping[str, Any]],
):
    """Global/local aleatoric and epistemic variance vs temperature."""
    import plotly.graph_objects as go

    labels = _tau_labels(conditions)
    fig = go.Figure()
    specs = (
        ("global", "aleatoric_unbiased", "Global Aleatoric (U)",
         "#27ae60", "solid", "circle"),
        ("global", "epistemic_unbiased", "Global Epistemic (U)",
         "#2b6cb0", "solid", "circle"),
        ("local", "aleatoric_unbiased", "Local Aleatoric (U)",
         "#e67e22", "dot", "diamond"),
        ("local", "epistemic_unbiased", "Local Epistemic (U)",
         "#8e44ad", "dot", "diamond"),
    )
    for region, key, name, color, dash, symbol in specs:
        y = np.array(
            [_num((it.get(region) or {}).get(key)) for it in anova],
            dtype=np.float64)
        y = np.where(_log_positive_mask(y), y, np.nan)
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=6, color=color, symbol=symbol),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>%{{y:.4g}} Å²"
                "<extra></extra>"
            ),
        ))
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(type="log", title_text="Variance (Å², log)")
    fig.update_layout(
        height=380, margin=dict(l=62, r=18, t=55, b=55),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def finite_k_bias_figure(
    conditions: Sequence[Mapping[str, Any]],
    finite_k: Sequence[Mapping[str, Any]],
    selected_indices: Sequence[int],
):
    """Plug-in vs unbiased global epistemic variance across K_s subsets."""
    import plotly.graph_objects as go

    fig = go.Figure()
    colors = ("#2b6cb0", "#e67e22", "#c0392b")
    tick_vals: list[float] = []
    for color, idx in zip(colors, selected_indices):
        cond = conditions[idx]
        fk = finite_k[idx]
        ks = np.asarray(fk["k_values"], dtype=np.float64)
        tick_vals.extend(ks.tolist())
        block = fk["regions"]["global"]
        plug = np.array(
            [_num(block[str(int(k))].get("epistemic_plugin_mean"))
             for k in ks], dtype=np.float64)
        unb = np.array(
            [_num(block[str(int(k))].get("epistemic_unbiased_mean"))
             for k in ks], dtype=np.float64)
        label = _tau_label(cond)
        fig.add_trace(go.Scatter(
            x=ks, y=plug, mode="lines+markers",
            name=f"Plug-in (τ={label})",
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color, symbol="circle"),
            hovertemplate=(
                f"Plug-in τ={label}<br>K_s=%{{x}}"
                "<br>Epistemic=%{y:.4g} Å²<extra></extra>"
            ),
        ))
        fig.add_trace(go.Scatter(
            x=ks, y=unb, mode="lines+markers",
            name=f"Unbiased (τ={label})",
            line=dict(color=color, width=2, dash="dash"),
            marker=dict(size=6, color=color, symbol="diamond"),
            hovertemplate=(
                f"Unbiased τ={label}<br>K_s=%{{x}}"
                "<br>Epistemic=%{y:.4g} Å²<extra></extra>"
            ),
        ))
    tick_vals = sorted(set(tick_vals))
    fig.update_xaxes(
        type="log", title_text="Subsample size K_s (log scale)",
        tickmode="array", tickvals=tick_vals,
        ticktext=[f"{v:g}" for v in tick_vals])
    fig.update_yaxes(type="log", title_text="Global Epistemic Var (Å²)")
    fig.update_layout(
        height=390, margin=dict(l=62, r=18, t=55, b=55),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def quality_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    quality: Sequence[Mapping[str, Any]],
):
    """TM and hard lDDT quality metrics vs sampling temperature."""
    import plotly.graph_objects as go

    labels = _tau_labels(conditions)
    fig = go.Figure()
    specs = (
        ("tm_mean", "TM Mean (SO(3))", "#2b6cb0"),
        ("tm_ens_medoid", "TM Ens-Medoid", "#27ae60"),
        ("tm_oracle", "TM Oracle-250 (best-of-MK)", "#8e44ad"),
        ("lddt_ca_hard_mean", "Hard lDDT-Cα (M×K mean)", "#e67e22"),
    )
    for key, name, color in specs:
        y = [_num(it.get(key)) for it in quality]
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>%{{y:.4f}}<extra></extra>"
            ),
        ))
    if len(labels) > 1:
        fig.add_vline(
            x=0.5, line=dict(color="#8b95a3", width=1, dash="dot"))
        fig.add_annotation(
            x=0.5, y=0.98, xref="x", yref="paper", xanchor="left",
            yanchor="top", text="SDE (τ noise + manifold drift)",
            showarrow=False, font=dict(size=10, color="#5b6675"))
        fig.add_annotation(
            x=0, y=0.04, xref="x", yref="paper", xanchor="left",
            yanchor="bottom", text="ODE", showarrow=False,
            font=dict(size=10, color="#5b6675"))
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(title_text="Score", range=[0.0, 1.02])
    fig.update_layout(
        height=380, margin=dict(l=58, r=18, t=55, b=55),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def nll_pi95_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
):
    """Global/local Gaussian NLL and 95% PI coverage vs tau."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = _tau_labels(conditions)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Gaussian NLL (nats, log)", "95% PI Coverage"),
    )
    specs = (
        ("global", "ensemble_total_unbiased",
         "Deep-Ensemble Total (Global)", "#2b6cb0"),
        ("local", "ensemble_total_unbiased",
         "Deep-Ensemble Total (Local)", "#27ae60"),
        ("global", "single_model_aleatoric",
         "Single-Model Aleatoric (Global)", "#c0392b"),
        ("local", "single_model_aleatoric",
         "Single-Model Aleatoric (Local)", "#e67e22"),
    )
    for region, model, name, color in specs:
        nll_vals = [
            _num(_get(r, "nll", region, model, "nll"))
            for r in rankings
        ]
        nll_arr = np.where(
            _log_positive_mask(nll_vals),
            np.asarray(nll_vals, dtype=np.float64), np.nan)
        fig.add_trace(go.Scatter(
            x=labels, y=nll_arr, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name} NLL<br>τ=%{{x}}<br>%{{y:.4g}} nats"
                "<extra></extra>"
            ),
        ), row=1, col=1)
        cov_vals = [
            _num(_get(r, "nll", region, model, "pi95_coverage"))
            for r in rankings
        ]
        fig.add_trace(go.Scatter(
            x=labels, y=cov_vals, mode="lines+markers", name=name,
            showlegend=False,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name} PI95<br>τ=%{{x}}<br>%{{y:.3f}}<extra></extra>"
            ),
        ), row=1, col=2)
    fig.add_hline(
        y=0.95, line=dict(color="#1c2430", dash="dash", width=1.5),
        row=1, col=2)
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)",
        tickfont=dict(size=10), tickangle=-30, row=1, col=1)
    fig.update_xaxes(
        type="category", tickfont=dict(size=10), tickangle=-30,
        row=1, col=2)
    fig.update_yaxes(type="log", title_text="NLL (nats)", row=1, col=1)
    fig.update_yaxes(
        title_text="95% PI coverage", range=[0.0, 1.02], row=1, col=2)
    fig.update_layout(
        height=450, margin=dict(l=62, r=18, t=105, b=82),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.13,
                    xanchor="left", x=0.0),
    )
    return fig


def disentanglement_ranking_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    collinearity: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
):
    """Collinearity, error-ranking rho and AUROC vs temperature."""
    import plotly.graph_objects as go

    labels = _tau_labels(conditions)
    fig = go.Figure()
    specs = (
        ("Aleatoric–Epistemic Collinearity ρ (pooled)",
         [_num(c.get("pooled_residue")) for c in collinearity],
         "#2b6cb0", "solid"),
        ("Residue ρ (1 − Hard lDDT)",
         [_num(r.get("residue_spearman_vs_lddt")) for r in rankings],
         "#27ae60", "solid"),
        ("Protein ρ (1 − TM Mean)",
         [_num(r.get("protein_spearman_vs_tm")) for r in rankings],
         "#e67e22", "solid"),
        ("AUROC (TM < 0.50)",
         [_num(r.get("auroc_protein_tm50")) for r in rankings],
         "#8e44ad", "dash"),
    )
    for name, y, color, dash in specs:
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>%{{y:.3f}}<extra></extra>"
            ),
        ))
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(title_text="Spearman ρ / AUROC", range=[0.0, 1.02])
    fig.update_layout(
        height=380, margin=dict(l=58, r=18, t=55, b=55),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def failure_autopsy_scatter_figure(autopsy: Mapping[str, Any]):
    """Compactness Rg/L^(1/3) vs 1 - TM Mean colored by Hard lDDT."""
    import plotly.graph_objects as go

    proteins = list(autopsy.get("proteins") or [])
    xs = np.array([_num(p.get("rg_over_L13")) for p in proteins])
    ys = np.array([1.0 - _num(p.get("tm_mean")) for p in proteins])
    colors = np.array([_num(p.get("hard_lddt")) for p in proteins])
    keep = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(colors)
    hover = []
    for p in proteins:
        stem = Path(str(p.get("id", ""))).stem
        hover.append(
            f"{stem} · Chain {p.get('chain', '')} · L={p.get('L', '')}"
            f"<br>TM Mean {_fmt(p.get('tm_mean'), 3)} · Hard lDDT "
            f"{_fmt(p.get('hard_lddt'), 3)}"
            f"<br>Global Epi {_fmt(p.get('global_epi'), 3)} Å² · "
            f"Within-chain ρ {_fmt(p.get('within_chain_rho_lddt'), 3)}"
            f"<br>Rg/L^(1/3) {_fmt(p.get('rg_over_L13'), 2)} Å"
            "<extra></extra>"
        )
    fig = go.Figure(go.Scatter(
        x=xs[keep], y=ys[keep], mode="markers",
        text=[hover[i] for i in range(len(proteins)) if keep[i]],
        hovertemplate="%{text}",
        marker=dict(
            size=7, color=colors[keep], colorscale="Viridis",
            cmin=0.0, cmax=1.0, showscale=True,
            colorbar=dict(title="Hard lDDT-Cα", len=0.75),
            line=dict(color="white", width=0.5), opacity=0.85),
    ))
    med = _num(_get(autopsy, "medians", "median_rg_over_L13"))
    if np.isfinite(med):
        fig.add_vline(
            x=med, line=dict(color="#8b95a3", dash="dash", width=1.5))
        fig.add_annotation(
            x=med, y=1.0, yref="paper", xanchor="left", yanchor="bottom",
            text=f"median {med:.2f} Å", showarrow=False,
            font=dict(size=10, color="#5b6675"))
    for i, p in enumerate(proteins):
        if not keep[i]:
            continue
        stem = Path(str(p.get("id", ""))).stem
        if stem in ("3g2b-1", "7vz2-1"):
            ax = 24 if stem == "3g2b-1" else 24
            ay = -22 if stem == "3g2b-1" else 22
            fig.add_annotation(
                x=xs[i], y=ys[i], text=stem, showarrow=True,
                arrowhead=2, arrowwidth=1, arrowcolor="#1c2430",
                ax=ax, ay=ay, font=dict(size=10, color="#1c2430"),
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor="#cbd5e1", borderwidth=1)
    fig.update_xaxes(title_text="Compactness Rg / L^(1/3) (Å)")
    fig.update_yaxes(title_text="1 − TM Mean", range=[-0.02, 1.02])
    fig.update_layout(
        height=390, margin=dict(l=62, r=18, t=40, b=55),
        paper_bgcolor="white", showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Tables and report assembly
# ---------------------------------------------------------------------------


def _nll_value(
    ranking: Mapping[str, Any] | None,
    region: str,
    model: str,
    key: str,
) -> float:
    return _num(_get(ranking, "nll", region, model, key))


def _pair_fmt(a: Any, b: Any, digits: int = 3) -> str:
    return f"{_fmt(a, digits)} / {_fmt(b, digits)}"


def _headline_summary_rows(
    conditions: Sequence[Mapping[str, Any]],
    quality: Sequence[Mapping[str, Any]],
    anova: Sequence[Mapping[str, Any]],
    collinearity: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        q = quality[idx]
        a = anova[idx]
        c = collinearity[idx]
        r = rankings[idx]
        g = a.get("global", {}) or {}
        tm_triplet = (
            f"{_fmt(q.get('tm_mean'), 3)} / "
            f"{_fmt(q.get('tm_ens_medoid'), 3)} / "
            f"{_fmt(q.get('tm_oracle'), 3)}"
        )
        rows.append([
            _condition_short(cond),
            tm_triplet,
            _fmt(q.get("lddt_ca_hard_mean"), 3),
            _fmt(q.get("bond_err"), 3),
            _pair_fmt(g.get("aleatoric_unbiased"),
                      g.get("epistemic_unbiased"), 3),
            _fmt(c.get("pooled_residue"), 3),
            _fmt(r.get("residue_spearman_vs_lddt"), 3),
            _fmt(r.get("auroc_protein_tm50"), 3),
            _pair_fmt(
                _nll_value(r, "local", "ensemble_total_unbiased", "nll"),
                _nll_value(
                    r, "local", "ensemble_total_unbiased",
                    "pi95_coverage"), 3),
            _pair_fmt(
                _nll_value(r, "global", "ensemble_total_unbiased", "nll"),
                _nll_value(
                    r, "global", "ensemble_total_unbiased",
                    "pi95_coverage"), 3),
        ])
    return rows


def _quality_rows(
    conditions: Sequence[Mapping[str, Any]],
    quality: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        q = quality[idx]
        rows.append([
            str(cond["run"]), str(cond["sampler"]),
            f"{float(cond['tau']):g}",
            _fmt(q.get("tm_mean"), 4),
            _fmt(q.get("tm_ens_medoid"), 4),
            _fmt(q.get("tm_oracle"), 4),
            _fmt(q.get("lddt_ca_hard_mean"), 4),
            _fmt(q.get("rmsd"), 3),
            _fmt(q.get("bond_err"), 4),
            _fmt(q.get("clash"), 5),
            _fmt(q.get("chirality_pct"), 2),
            _fmt(q.get("mirror_flip_pct"), 2),
        ])
    return rows


def _anova_rows(
    conditions: Sequence[Mapping[str, Any]],
    anova: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        for region in ("global", "local"):
            block = anova[idx][region]
            rows.append([
                str(cond["run"]),
                f"{float(cond['tau']):g}",
                region.capitalize(),
                _fmt(block.get("aleatoric_unbiased"), 4),
                _fmt(block.get("epistemic_unbiased"), 4),
                _fmt(block.get("epistemic_plugin"), 4),
                _fmt(block.get("total_unbiased"), 4),
                _fmt(block.get("epistemic_share_mean_of_ratios_pct"), 2),
                _fmt(block.get("epistemic_share_ratio_of_means_pct"), 2),
                _fmt(block.get("zero_clipped_pairs_pct"), 2),
            ])
    return rows


def _finite_k_rows(
    conditions: Sequence[Mapping[str, Any]],
    finite_k: Sequence[Mapping[str, Any]],
    selected_indices: Sequence[int] | None = None,
) -> list[list[str]]:
    indices = (
        list(selected_indices) if selected_indices
        else list(range(len(conditions)))
    )
    rows: list[list[str]] = []
    for idx in indices:
        if idx < 0 or idx >= len(conditions):
            continue
        cond = conditions[idx]
        fk = finite_k[idx] or {}
        for k_s in fk.get("k_values") or []:
            g_block = _get(fk, "regions", "global", str(k_s), default={})
            l_block = _get(fk, "regions", "local", str(k_s), default={})
            g_block = g_block or {}
            l_block = l_block or {}
            rows.append([
                str(cond["run"]),
                f"{float(cond['tau']):g}",
                str(k_s),
                str(g_block.get("n_subsets", "—")),
                _mean_std_text(
                    g_block.get("epistemic_plugin_mean"),
                    g_block.get("epistemic_plugin_std"), 4),
                _mean_std_text(
                    g_block.get("epistemic_unbiased_mean"),
                    g_block.get("epistemic_unbiased_std"), 4),
                _mean_std_text(
                    l_block.get("epistemic_plugin_mean"),
                    l_block.get("epistemic_plugin_std"), 5),
                _mean_std_text(
                    l_block.get("epistemic_unbiased_mean"),
                    l_block.get("epistemic_unbiased_std"), 5),
            ])
    return rows


def _collinearity_rows(
    conditions: Sequence[Mapping[str, Any]],
    collinearity: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        c = collinearity[idx]
        iqr = c.get("within_chain_iqr") or [float("nan")] * 2
        rows.append([
            str(cond["run"]),
            f"{float(cond['tau']):g}",
            _fmt(c.get("across_protein_global"), 4),
            _fmt(c.get("across_protein_local"), 4),
            _fmt(c.get("pooled_residue"), 4),
            f"{_fmt(c.get('within_chain_median'), 4)} "
            f"[{_fmt(iqr[0], 3)}, {_fmt(iqr[1], 3)}]",
            str(c.get("n_chains", "—")),
        ])
    return rows


def _ranking_rows(
    conditions: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        r = rankings[idx]
        rows.append([
            str(cond["run"]),
            f"{float(cond['tau']):g}",
            f"{_fmt(r.get('protein_spearman_vs_tm'), 3)} "
            f"{_ci_text(r.get('protein_spearman_vs_tm_ci'), 3)}",
            _fmt(r.get("protein_spearman_vs_lddt"), 3),
            f"{_fmt(r.get('residue_spearman_vs_lddt'), 3)} "
            f"{_ci_text(r.get('residue_spearman_vs_lddt_ci'), 3)}",
            _fmt(r.get("within_chain_median_rho"), 3),
            _fmt(r.get("protein_aurc_tm"), 4),
            _fmt(r.get("protein_e_aurc_tm"), 4),
            _fmt(r.get("retained_tm_80"), 4),
            _fmt(r.get("residue_aurc_lddt"), 4),
            _fmt(r.get("residue_e_aurc_lddt"), 4),
            _fmt(r.get("auroc_protein_tm50"), 4),
            _fmt(r.get("auroc_protein_lddt60"), 4),
            _fmt(r.get("auroc_residue_lddt60"), 4),
        ])
    return rows


def _nll_rows(
    conditions: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        r = rankings[idx]
        for region in ("global", "local"):
            region_block = r.get("nll", {}).get(region, {}) or {}
            for model_name in NLL_TABLE_MODELS:
                item = region_block.get(model_name)
                if not item:
                    continue
                rows.append([
                    str(cond["run"]),
                    f"{float(cond['tau']):g}",
                    region.capitalize(),
                    NLL_MODEL_LABELS.get(model_name, model_name),
                    f"{_fmt(item.get('nll'), 4)} "
                    f"{_ci_text(item.get('nll_ci'), 4)}",
                    _fmt(item.get("cal_nll"), 4),
                    _fmt(item.get("rms_z"), 3),
                    _fmt(item.get("pi95_coverage"), 3),
                    _fmt(item.get("cal_pi95_coverage"), 3),
                    _mean_std_text(
                        item.get("alpha_mean"), item.get("alpha_std"), 3),
                ])
    return rows


def _cold_sde_index(
    conditions: Sequence[Mapping[str, Any]],
) -> int | None:
    sde = [
        i for i, c in enumerate(conditions)
        if str(c.get("sampler", "")).lower() != "ode"
    ]
    if not sde:
        return 0 if conditions else None
    return min(sde, key=lambda i: _num(conditions[i].get("tau"), 0.0))


def _best_local_nll_index(
    rankings: Sequence[Mapping[str, Any]],
) -> int | None:
    cands = [
        i for i, r in enumerate(rankings)
        if np.isfinite(
            _nll_value(r, "local", "ensemble_total_unbiased", "nll"))
    ]
    if not cands:
        return None
    return min(
        cands,
        key=lambda i: _nll_value(
            rankings[i], "local", "ensemble_total_unbiased", "nll"))


def _best_warm_index(
    conditions: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
    cold_idx: int | None,
) -> int | None:
    if cold_idx is None:
        return None
    cold_tau = _num(conditions[cold_idx].get("tau"), 0.0)
    cands: list[int] = []
    for i, cond in enumerate(conditions):
        if str(cond.get("sampler", "")).lower() == "ode":
            continue
        tau = _num(cond.get("tau"), 0.0)
        nll = _nll_value(
            rankings[i], "local", "ensemble_total_unbiased", "nll")
        if tau > cold_tau + 1e-12 and np.isfinite(nll):
            cands.append(i)
    if not cands:
        return cold_idx
    return min(
        cands,
        key=lambda i: _nll_value(
            rankings[i], "local", "ensemble_total_unbiased", "nll"))


def _ens_nll_pi(ranking: Mapping[str, Any], region: str) -> str:
    return _pair_fmt(
        _nll_value(ranking, region, "ensemble_total_unbiased", "nll"),
        _nll_value(
            ranking, region, "ensemble_total_unbiased",
            "pi95_coverage"), 3)


def _baseline_nll_pi(
    baseline: Mapping[str, Any] | None, region: str
) -> str:
    nll = _num(_get(
        baseline, "aggregate", f"nll_{region}", "nll", "mean"))
    pi = _num(_get(
        baseline, "aggregate", f"nll_{region}", "pi95_coverage", "mean"))
    return _pair_fmt(nll, pi, 3)


def _baseline_comparison_rows(
    conditions: Sequence[Mapping[str, Any]],
    quality: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
    cold_idx: int | None,
    warm_idx: int | None,
) -> list[list[str]]:
    if cold_idx is None:
        return []
    warm = warm_idx if warm_idx is not None else cold_idx

    def ens_acc(i: int) -> str:
        return _fmt(quality[i].get("tm_ens_medoid"), 3)

    def base_acc(i: int) -> str:
        return _fmt(quality[i].get("tm_member_medoid_mean"), 3)

    def ens_res_rho(i: int) -> str:
        return _fmt(rankings[i].get("residue_spearman_vs_lddt"), 3)

    def base_res_rho(i: int) -> str:
        return _fmt(_baseline_mean(
            conditions[i].get("single_model_baseline"),
            "residues", "model_local_within_unbiased",
            "spearman_lddt"), 3)

    def ens_within(i: int) -> str:
        return _fmt(rankings[i].get("within_chain_median_rho"), 3)

    def base_within(i: int) -> str:
        return _fmt(_baseline_mean(
            conditions[i].get("single_model_baseline"),
            "residues", "model_local_within_unbiased",
            "within_chain_median_rho"), 3)

    def ens_prot_rho(i: int) -> str:
        return _fmt(rankings[i].get("protein_spearman_vs_tm"), 3)

    def base_prot_rho(i: int) -> str:
        return _fmt(_baseline_mean(
            conditions[i].get("single_model_baseline"),
            "proteins", "model_global_within_unbiased",
            "spearman_vs_tm_err"), 3)

    def ens_aurc(i: int) -> str:
        return _fmt(rankings[i].get("protein_aurc_tm"), 3)

    def base_aurc(i: int) -> str:
        return _fmt(_baseline_mean(
            conditions[i].get("single_model_baseline"),
            "proteins", "model_global_within_unbiased", "aurc_tm"), 3)

    def ens_eaurc(i: int) -> str:
        return _fmt(rankings[i].get("protein_e_aurc_tm"), 3)

    def base_eaurc(i: int) -> str:
        return _fmt(_baseline_mean(
            conditions[i].get("single_model_baseline"),
            "proteins", "model_global_within_unbiased", "e_aurc_tm"), 3)

    def ens_auroc(i: int) -> str:
        return _fmt(rankings[i].get("auroc_protein_tm50"), 3)

    def base_auroc(i: int) -> str:
        return _fmt(_baseline_mean(
            conditions[i].get("single_model_baseline"),
            "proteins", "model_global_within_unbiased",
            "auroc_tm50"), 3)

    def ens_nll_global(i: int) -> str:
        return _ens_nll_pi(rankings[i], "global")

    def base_nll_global(i: int) -> str:
        return _baseline_nll_pi(
            conditions[i].get("single_model_baseline"), "global")

    def ens_nll_local(i: int) -> str:
        return _ens_nll_pi(rankings[i], "local")

    def base_nll_local(i: int) -> str:
        return _baseline_nll_pi(
            conditions[i].get("single_model_baseline"), "local")

    metrics = (
        ("Accuracy — TM Ens-Medoid vs. member medoid",
         ens_acc, base_acc),
        ("Pooled residue ρ (1 − Hard lDDT)", ens_res_rho, base_res_rho),
        ("Within-chain ρ", ens_within, base_within),
        ("Protein ρ (1 − TM Mean)", ens_prot_rho, base_prot_rho),
        ("Protein AURC", ens_aurc, base_aurc),
        ("Protein E-AURC", ens_eaurc, base_eaurc),
        ("AUROC (TM < 0.50)", ens_auroc, base_auroc),
        ("Global NLL / 95% PI", ens_nll_global, base_nll_global),
        ("Local NLL / 95% PI", ens_nll_local, base_nll_local),
    )
    return [
        [label, ens_fn(cold_idx), base_fn(cold_idx),
         ens_fn(warm), base_fn(warm)]
        for label, ens_fn, base_fn in metrics
    ]


_FLOOR_ORDER = ("0.0001", "0.01", "0.1")


def _floor_sensitivity_rows(
    conditions: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        r = rankings[idx]
        block = r.get("nll_floor_sensitivity") or {}
        if not isinstance(block, dict):
            continue
        for region in ("global", "local"):
            region_block = block.get(region) or {}
            if not isinstance(region_block, dict):
                continue
            for model_name in NLL_TABLE_MODELS:
                if not any(
                    model_name in (region_block.get(f) or {})
                    for f in _FLOOR_ORDER
                ):
                    continue
                vals = [
                    _fmt(_num((region_block.get(f) or {}).get(model_name)),
                         4)
                    for f in _FLOOR_ORDER
                ]
                rows.append([
                    str(cond["run"]),
                    f"{float(cond['tau']):g}",
                    region.capitalize(),
                    NLL_MODEL_LABELS.get(model_name, model_name),
                    *vals,
                ])
    return rows


_AUTOPSY_MAIN_COLUMNS = (
    ("Protein", "id", "id"),
    ("Chain", "chain", None),
    ("L", "L", "int"),
    ("TM Mean", "tm_mean", 3),
    ("Hard lDDT-Cα", "hard_lddt", 3),
    ("Global Epi (Å²)", "global_epi", 3),
    ("Rg (Å)", "rg", 2),
    ("Rg/L^(1/3)", "rg_over_L13", 2),
    ("Within-chain ρ", "within_chain_rho_lddt", 3),
)
_AUTOPSY_UNDER_COLUMNS = (
    ("Protein", "id", "id"),
    ("Chain", "chain", None),
    ("L", "L", "int"),
    ("TM Mean", "tm_mean", 3),
    ("Hard lDDT-Cα", "hard_lddt", 3),
    ("Global Epi (Å²)", "global_epi", 3),
    ("Global Ale (Å²)", "global_ale", 3),
    ("Rg (Å)", "rg", 2),
    ("Rg/L^(1/3)", "rg_over_L13", 2),
    ("Within-chain ρ", "within_chain_rho_lddt", 3),
)
_AUTOPSY_BOTTOM_RHO_COLUMNS = (
    ("Protein", "id", "id"),
    ("Chain", "chain", None),
    ("L", "L", "int"),
    ("TM Mean", "tm_mean", 3),
    ("Hard lDDT-Cα", "hard_lddt", 3),
    ("Global Epi (Å²)", "global_epi", 3),
    ("Within-chain ρ", "within_chain_rho_lddt", 3),
    ("res lDDT min", "res_hard_lddt_min", 3),
    ("res lDDT max", "res_hard_lddt_max", 3),
    ("res lDDT IQR", "res_hard_lddt_iqr", 3),
)
_AUTOPSY_ALEATORIC_COLUMNS = (
    ("Protein", "id", "id"),
    ("Chain", "chain", None),
    ("L", "L", "int"),
    ("TM Mean", "tm_mean", 3),
    ("Hard lDDT-Cα", "hard_lddt", 3),
    ("Global Epi (Å²)", "global_epi", 3),
    ("Global Ale (Å²)", "global_ale", 3),
    ("Rg (Å)", "rg", 2),
    ("Rg/L^(1/3)", "rg_over_L13", 2),
    ("Within-chain ρ", "within_chain_rho_lddt", 3),
)
_AUTOPSY_FLIP_COLUMNS = (
    ("Protein", "id", "id"),
    ("Chain", "chain", None),
    ("L", "L", "int"),
    ("TM Mean", "tm_mean", 3),
    ("Hard lDDT-Cα", "hard_lddt", 3),
    ("Global Epi (Å²)", "global_epi", 3),
    ("Global Ale (Å²)", "global_ale", 3),
    ("Mirror Flip %", "mirror_flip_pct", 2),
    ("Within-chain ρ", "within_chain_rho_lddt", 3),
)
_AUTOPSY_RANK_GAP_COLUMNS = (
    ("Protein", "id", "id"),
    ("Chain", "chain", None),
    ("L", "L", "int"),
    ("TM Mean", "tm_mean", 3),
    ("Hard lDDT-Cα", "hard_lddt", 3),
    ("Global Epi (Å²)", "global_epi", 3),
    ("Within-chain ρ", "within_chain_rho_lddt", 3),
    ("Rank gap", "rank_gap", 1),
)


def _autopsy_cell(rec: Mapping[str, Any], key: str, digits: Any) -> str:
    if key == "id":
        return Path(str(rec.get("id", ""))).stem
    val = rec.get(key)
    if digits is None:
        return "" if val is None else str(val)
    if digits == "int":
        try:
            return str(int(val))
        except (TypeError, ValueError):
            return "" if val is None else str(val)
    return _fmt(val, digits)


def _autopsy_rows(
    records: Sequence[Mapping[str, Any]],
    columns: Sequence[tuple[str, str, Any]],
) -> list[list[str]]:
    return [
        [_autopsy_cell(rec, key, digits)
         for _label, key, digits in columns]
        for rec in records
    ]


def _autopsy_headers(
    columns: Sequence[tuple[str, str, Any]],
) -> list[str]:
    return [label for label, _key, _digits in columns]


def _autopsy_synthesis(autopsy: Mapping[str, Any]) -> str:
    top = list(autopsy.get("top_overconfident_low_tm") or [])[:5]
    bottom = list(autopsy.get("bottom_within_chain_rho") or [])
    med = _num(_get(autopsy, "medians", "median_rg_over_L13"))
    med_epi = _num(_get(autopsy, "medians", "median_epi"))
    n_ext = sum(
        1 for r in top
        if np.isfinite(_num(r.get("rg_over_L13")))
        and _num(r.get("rg_over_L13")) > med
    )
    neg = [
        r for r in bottom
        if np.isfinite(_num(r.get("within_chain_rho_lddt")))
        and _num(r.get("within_chain_rho_lddt")) < 0
    ]
    high_epi = bool(neg) and all(
        _num(r.get("global_epi")) >= med_epi for r in neg)
    if high_epi:
        rho_clause = (
            "negative within-chain ρ occurs only on high-epistemic "
            "collapsed folds")
    else:
        rho_clause = (
            "negative within-chain ρ is confined to high-epistemic "
            "failures where present")
    return (
        f"{n_ext}/{len(top)} top overconfident failures are extended "
        f"non-compact chains (Rg/L^(1/3) > {med:.2f} Å); {rho_clause}."
    )


def _raw_data_entries(
    out_dir: Path,
    n_conditions: int,
    n_proteins: int | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def add(
        name: str, href: str, description: str,
        rows: int | None, path: Path,
    ) -> None:
        entries.append({
            "name": name,
            "href": href,
            "description": description,
            "rows": rows,
            "size": _file_size_text(path) if path.is_file() else "—",
        })

    add(
        "tau_sweep_summary.json", "tau_sweep_summary.json",
        "Per-condition quality, ANOVA, collinearity, ranking, NLL and "
        "autopsy summary",
        None, out_dir / "tau_sweep_summary.json")
    add(
        "tau_sweep_summary.csv", "tau_sweep_summary.csv",
        "Flat per-condition headline metrics", n_conditions,
        out_dir / "tau_sweep_summary.csv")
    add(
        "failure_autopsy.json", "failure_autopsy.json",
        "Failure autopsy medians, top failure lists and all-protein "
        "geometry",
        None, out_dir / "failure_autopsy.json")
    add(
        "failure_autopsy.csv", "failure_autopsy.csv",
        "All-protein ground-truth compactness and failure-autopsy fields",
        n_proteins, out_dir / "failure_autopsy.csv")
    manifest_local = out_dir / "sweep_manifest.json"
    manifest_parent = out_dir.parent / "sweep_manifest.json"
    if manifest_local.is_file():
        add(
            "sweep_manifest.json", "sweep_manifest.json",
            "Run command parameters, timestamps, git commit and condition "
            "order",
            None, manifest_local)
    elif manifest_parent.is_file():
        add(
            "sweep_manifest.json", "../sweep_manifest.json",
            "Run command parameters, timestamps, git commit and condition "
            "order",
            None, manifest_parent)
    return entries


def write_tau_sweep_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    title: str = "Wide τ-Sensitivity Sweep Report",
    plotly_js: str = "directory",
) -> Path:
    """Write ``tau_sweep_report.html`` with pruned headline + auxiliary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    conditions = list(summary.get("conditions") or [])
    quality = [c.get("quality", {}) or {} for c in conditions]
    anova = [c.get("anova", {}) or {} for c in conditions]
    collinearity = [c.get("collinearity", {}) or {} for c in conditions]
    rankings = [c.get("ranking", {}) or {} for c in conditions]
    finite_k = [c.get("finite_k", {}) or {} for c in conditions]
    selected = list(summary.get("finite_k_selected") or [])
    autopsy = summary.get("failure_autopsy") or {}
    if not isinstance(autopsy, dict) or not autopsy:
        autopsy_path = out_dir / "failure_autopsy.json"
        autopsy = _read_json(autopsy_path) if autopsy_path.is_file() else {}
    if not isinstance(autopsy, dict):
        autopsy = {}

    fig_quality = quality_vs_tau_figure(conditions, quality)
    fig_anova = anova_decomposition_vs_tau_figure(conditions, anova)
    fig_nll = nll_pi95_vs_tau_figure(conditions, rankings)
    fig_dis = disentanglement_ranking_vs_tau_figure(
        conditions, collinearity, rankings)
    core_charts = _fig_grid([
        (fig_quality, "Structural Quality vs. τ",
         "TM Mean, TM Ens-Medoid, TM Oracle-250 (best of M×K) and Hard "
         "lDDT-Cα (M×K mean) vs sampling temperature; ODE ignores τ "
         "(deterministic flow) while SDE injects τ noise → manifold "
         "drift."),
        (fig_anova, "ANOVA Variance Decomposition vs. τ",
         "Global Aleatoric (U) vs. Global Epistemic (U), plus Local "
         "Aleatoric (U) and Local Epistemic (U), showing selective "
         "aleatoric scaling vs. epistemic invariance up to the knee."),
        (fig_nll, "Probabilistic Calibration vs. τ",
         "Global & Local Gaussian NLL (log y) for Deep-Ensemble Total vs "
         "Single-Model Aleatoric, with 95% PI Coverage and the 0.95 "
         "calibration target dashed line."),
        (fig_dis, "Disentanglement & Error Ranking vs. τ",
         "Aleatoric–Epistemic Collinearity ρ (pooled), Residue ρ "
         "(1 − Hard lDDT), Protein ρ (1 − TM Mean) and AUROC "
         "(TM < 0.50) vs sampling temperature; lower collinearity means "
         "the uncertainty components are more separable."),
    ])
    core_section = render_section(
        "core", "Core Temperature Dynamics", core_charts)

    summary_table = render_summary_table(
        "Multi-τ Headline Summary",
        ["Condition", "TM Mean / Ens-Medoid / Oracle", "Hard lDDT-Cα",
         "Bond Err", "Global Ale / Epi (U)",
         "Collinearity ρ (pooled)", "Residue ρ", "AUROC (TM<0.5)",
         "Local NLL / PI95", "Global NLL / PI95"],
        _headline_summary_rows(
            conditions, quality, anova, collinearity, rankings),
        raw_html=True,
        note="One compact row per condition; detailed diagnostics are in "
             "the collapsed Auxiliary section. NLL / PI95 columns use "
             "the Deep-Ensemble Total unbiased predictive variance; lower "
             "Gaussian NLL is better.")
    cold_idx = _cold_sde_index(conditions)
    warm_idx = _best_warm_index(conditions, rankings, cold_idx)
    cold_tau_label = (
        _tau_label(conditions[cold_idx]) if cold_idx is not None else "—")
    warm_tau_label = (
        _tau_label(conditions[warm_idx]) if warm_idx is not None else "—")
    baseline_table = render_summary_table(
        "Deep Ensemble vs. Single-Model Spread (Baseline 1)",
        ["Metric",
         f"Cold τ={cold_tau_label} — Deep Ensemble",
         f"Cold τ={cold_tau_label} — Single-Model (Baseline 1)",
         f"Warm τ={warm_tau_label} — Deep Ensemble",
         f"Warm τ={warm_tau_label} — Single-Model (Baseline 1)"],
        _baseline_comparison_rows(
            conditions, quality, rankings, cold_idx, warm_idx),
        raw_html=True,
        note="Single-Model Spread Baseline (Baseline 1) averages each "
             "model's own within-model spread over M models; cold is the "
             "τ=0.01 run and warm is the best-calibrated warm τ by local "
             "Gaussian NLL. Accuracy compares Ens-Medoid TM with the "
             "mean member-medoid TM.")
    headline_tables = render_section(
        "headline-tables", "Headline Tables",
        summary_table + baseline_table)

    fig_autopsy = failure_autopsy_scatter_figure(autopsy)
    scatter_card = render_figure_card(
        fig_autopsy,
        title="Compactness vs. 1 − TM Mean",
        note="Compactness Rg/L^(1/3) vs 1 − TM Mean; points colored by "
             "Hard lDDT-Cα; dashed line marks the dataset median "
             "Rg/L^(1/3). Labeled failures: 3g2b-1 and 7vz2-1.")
    top_over = list(autopsy.get("top_overconfident_low_tm") or [])[:5]
    autopsy_table = render_summary_table(
        "Top Overconfident Failures",
        _autopsy_headers(_AUTOPSY_MAIN_COLUMNS),
        _autopsy_rows(top_over, _AUTOPSY_MAIN_COLUMNS),
        raw_html=True,
        note="Lowest TM Mean among below-median global epistemic "
             "proteins; Rg and Rg/L^(1/3) use ground-truth coordinates.")
    synthesis_html = (
        f'<div class="note">{_decorate_text(_autopsy_synthesis(autopsy))}'
        "</div>")
    autopsy_section = render_section(
        "autopsy", "Overconfident Failure Autopsy",
        scatter_card + synthesis_html + autopsy_table)

    fig_fk = finite_k_bias_figure(conditions, finite_k, selected)
    finite_k_card = render_figure_card(
        fig_fk,
        title="Finite-K Estimator Sanity Check — Plug-in vs. Unbiased "
              "Epistemic",
        note="Methodological sanity check (not a headline result): global "
             "epistemic variance vs subsample size K_s (2, 3, 5, 10, 25) "
             "for cold / mid / hot τ; solid = Plug-in, dashed = Unbiased. "
             "Plug-in inflates by ≈ within/K; at hot τ ≥ 2.0 Jensen "
             "clipping bias compresses the plug-in curve.")
    finite_table = render_summary_table(
        "Finite-K Estimator Sanity Check (Methodological)",
        ["Run", "τ", "K_s", "R", "Global Epi Plug-in",
         "Global Epi Unbiased", "Local Epi Plug-in",
         "Local Epi Unbiased"],
        _finite_k_rows(conditions, finite_k, selected),
        raw_html=True,
        note="Mean ± std across R random subsets of K_s draws per model; "
             "methodological sanity check only. K_s = 25 uses the full "
             "sample set.")
    quality_table = render_summary_table(
        "Geometry & Mirror-Flip Diagnostics vs. τ",
        ["Run", "Sampler", "τ", "TM Mean", "TM Ens-Medoid",
         "TM Oracle-250", "Hard lDDT-Cα (M×K)", "RMSD (Å)",
         "Bond Err (Å)", "Clash (Å/res)", "Chirality %",
         "Mirror Flip %"],
        _quality_rows(conditions, quality), raw_html=True,
        note="Bond error, clash and chirality are averaged over model "
             "medoids; mirror flip is the M×K draw rate.")
    anova_table = render_summary_table(
        "Local & Global Plug-in vs. Unbiased + Zero-Clipped Pairs vs. τ",
        ["Run", "τ", "Region", "Aleatoric (Unbiased)",
         "Epistemic (Unbiased)", "Epistemic (Plug-in)",
         "Total (Unbiased)", "Epistemic Share mean-of-ratios (%)",
         "Epistemic Share ratio-of-means (%)",
         "Zero-clipped pairs (%)"],
        _anova_rows(conditions, anova), raw_html=True,
        note="Variances are protein-averaged (Å²). Epistemic share is ICC; "
             "zero-clipped pairs are upper-triangle pair entries where the "
             "unbiased between-model variance is clipped to 0.")
    floor_table = render_summary_table(
        "NLL Variance-Floor Sensitivity (ε ∈ {1e-4, 1e-2, 1e-1})",
        ["Run", "τ", "Region", "Variance model",
         "NLL ε=0.0001 Å²", "NLL ε=0.01 Å²", "NLL ε=0.1 Å²"],
        _floor_sensitivity_rows(conditions, rankings), raw_html=True,
        note="Mean NLL (nats) at each Variance floor ε; lower is better. "
             "Guards against near-zero predicted variance.")
    nll_table = render_summary_table(
        "Gaussian NLL, RMS z, 95% PI Coverage & CV-Calibrated α vs. τ",
        ["Run", "τ", "Region", "Variance model",
         "Mean NLL [95% CI]", "CV-calibrated NLL", "RMS z",
         "95% PI coverage", "Cal PI95 coverage", "alpha (mean ± std)"],
        _nll_rows(conditions, rankings), raw_html=True,
        note="Gaussian NLL of true Cα–Cα pairwise distances at "
             "var_floor = 0.01 Å²; lower is better; RMS z ≈ 1 and 95% PI "
             "≈ 0.95 indicate scale calibration. alpha is the global "
             "variance multiplier.")
    coll_table = render_summary_table(
        "Aleatoric–Epistemic Disentanglement vs. τ",
        ["Run", "τ", "Across-protein (global)",
         "Across-protein (local mean)", "Pooled residue (local)",
         "Within-chain median [IQR]", "Chains"],
        _collinearity_rows(conditions, collinearity), raw_html=True,
        note="Spearman ρ(epistemic, aleatoric); lower means the two "
             "variance components are more separable.")
    rank_table = render_summary_table(
        "Calibration, Selective Prediction & AUROC vs. τ",
        ["Run", "τ", "Protein ρ (1 − TM) [95% CI]",
         "Protein ρ (1 − lDDT)", "Residue ρ (1 − lDDT) [95% CI]",
         "Within-chain median ρ", "Protein AURC", "Protein E-AURC",
         "Retained TM @ 80%", "Residue AURC", "Residue E-AURC",
         "AUROC (TM < 0.50)", "AUROC (Hard lDDT < 0.60)",
         "AUROC (Residue lDDT < 0.60)"],
        _ranking_rows(conditions, rankings), raw_html=True,
        note="Protein ranker: global epistemic; residue ranker: local "
             "epistemic. AURC/E-AURC use risk 1 − TM Mean (protein) and "
             "1 − Hard lDDT-Cα (residue); lower is better.")
    under_table = render_summary_table(
        "Failure Autopsy — Underconfident Conservatives (TM ≥ 0.75)",
        _autopsy_headers(_AUTOPSY_UNDER_COLUMNS),
        _autopsy_rows(
            list(autopsy.get("top_underconfident") or []),
            _AUTOPSY_UNDER_COLUMNS),
        raw_html=True,
        note="Highest global epistemic among TM ≥ 0.75 folds.")
    rho_table = render_summary_table(
        "Failure Autopsy — Bottom Within-Chain Localization ρ",
        _autopsy_headers(_AUTOPSY_BOTTOM_RHO_COLUMNS),
        _autopsy_rows(
            list(autopsy.get("bottom_within_chain_rho") or []),
            _AUTOPSY_BOTTOM_RHO_COLUMNS),
        raw_html=True,
        note="Lowest within-chain Spearman ρ (local epistemic vs "
             "1 − Hard lDDT-Cα) with per-residue Hard lDDT-Cα min / max / "
             "IQR.")
    ale_table = render_summary_table(
        "Failure Autopsy — Highest Aleatoric",
        _autopsy_headers(_AUTOPSY_ALEATORIC_COLUMNS),
        _autopsy_rows(
            list(autopsy.get("top_aleatoric") or []),
            _AUTOPSY_ALEATORIC_COLUMNS),
        raw_html=True,
        note="Highest global aleatoric variance.")
    flip_table = render_summary_table(
        "Failure Autopsy — Highest Mirror-Flip Rate",
        _autopsy_headers(_AUTOPSY_FLIP_COLUMNS),
        _autopsy_rows(
            list(autopsy.get("top_mirror_flip") or []),
            _AUTOPSY_FLIP_COLUMNS),
        raw_html=True,
        note="Highest M×K mirror-flip rate.")
    gap_table = render_summary_table(
        "Failure Autopsy — Top Rank-Gap Overconfident",
        _autopsy_headers(_AUTOPSY_RANK_GAP_COLUMNS),
        _autopsy_rows(
            list(autopsy.get("top_rank_gap") or []),
            _AUTOPSY_RANK_GAP_COLUMNS),
        raw_html=True,
        note="Rank gap = rank(1 − TM Mean) − rank(Global Epistemic).")
    n_proteins = autopsy.get("n_proteins")
    raw_card = render_raw_data_card(
        _raw_data_entries(
            out_dir, len(conditions),
            int(n_proteins) if isinstance(n_proteins, (int, float))
            else None))
    aux_body = (
        finite_k_card + finite_table
        + quality_table + anova_table + floor_table + nll_table
        + coll_table + rank_table + under_table + rho_table
        + ale_table + flip_table + gap_table + raw_card
    )
    aux_details = render_details(
        "Auxiliary — Finite-K Sanity Check, Secondary Diagnostics, "
        "Failure Autopsy & Raw Data",
        aux_body, details_id="auxiliary")

    medoid_candidates = [
        i for i in range(len(conditions))
        if np.isfinite(_num(quality[i].get("tm_ens_medoid")))
    ]
    best_medoid = (
        max(medoid_candidates,
            key=lambda i: _num(quality[i].get("tm_ens_medoid")))
        if medoid_candidates else None)
    best_local = _best_local_nll_index(rankings)

    def tau_desc(idx: int | None) -> str:
        if idx is None:
            return "—"
        cond = conditions[idx]
        if str(cond.get("sampler", "")).lower() == "ode":
            return "ODE"
        return f"τ={_tau_label(cond)}"

    scope_value = (
        f"{len(conditions)} conditions · M={summary.get('M', '—')} · "
        f"K={summary.get('K', '—')} · N={summary.get('N', '—')}")
    scope_hint = (
        f"S={summary.get('steps', '—')} · "
        f"split={summary.get('split', 'valid')}")
    if best_medoid is not None:
        peak_value = (
            f"Ens-Medoid TM "
            f"{_fmt(quality[best_medoid].get('tm_ens_medoid'), 3)} "
            f"@ {tau_desc(best_medoid)}")
    else:
        peak_value = "—"
    if best_local is not None:
        nll_val = _nll_value(
            rankings[best_local], "local", "ensemble_total_unbiased",
            "nll")
        nll_rms = _nll_value(
            rankings[best_local], "local", "ensemble_total_unbiased",
            "rms_z")
        nll_pi = _nll_value(
            rankings[best_local], "local", "ensemble_total_unbiased",
            "pi95_coverage")
        local_nll_value = f"{_fmt(nll_val, 4)} nats"
        local_nll_hint = (
            f"RMS z {_fmt(nll_rms, 2)} · 95% PI {_fmt(nll_pi, 3)} · "
            f"{tau_desc(best_local)}")
    else:
        local_nll_value = "—"
        local_nll_hint = ""
    sde_indices = [
        i for i, c in enumerate(conditions)
        if str(c.get("sampler", "")).lower() != "ode"
    ]
    if not sde_indices:
        sde_indices = list(range(len(conditions)))
    coll_start_idx = (
        cold_idx if cold_idx is not None
        else (sde_indices[0] if sde_indices else None))
    coll_min_idx = (
        min(
            sde_indices,
            key=lambda i: _num(collinearity[i].get("pooled_residue")))
        if sde_indices else None)
    start_rho = (
        _num(collinearity[coll_start_idx].get("pooled_residue"))
        if coll_start_idx is not None else float("nan"))
    min_rho = (
        _num(collinearity[coll_min_idx].get("pooled_residue"))
        if coll_min_idx is not None else float("nan"))
    disentangle_value = (
        f"Pooled ρ(epi, ale): {_fmt(start_rho, 3)} → "
        f"{_fmt(min_rho, 3)}")
    disentangle_hint = (
        f"min @ {tau_desc(coll_min_idx)}"
        if coll_min_idx is not None else "")
    if cold_idx is not None:
        single_nll = _nll_value(
            rankings[cold_idx], "global", "single_model_aleatoric",
            "nll")
        ens_nll = _nll_value(
            rankings[cold_idx], "global", "ensemble_total_unbiased",
            "nll")
        ratio = (
            single_nll / ens_nll
            if np.isfinite(single_nll) and np.isfinite(ens_nll)
            and ens_nll > 0 else float("nan"))
        ens_within = _num(
            rankings[cold_idx].get("within_chain_median_rho"))
        single_within = _baseline_mean(
            conditions[cold_idx].get("single_model_baseline"),
            "residues", "model_local_within_unbiased",
            "within_chain_median_rho")
        within_diff = (
            ens_within - single_within
            if np.isfinite(ens_within) and np.isfinite(single_within)
            else float("nan"))
        if np.isfinite(ratio) and np.isfinite(within_diff):
            deep_value = (
                f"Global NLL {ratio:.1f}× lower · "
                f"Within-chain ρ {within_diff:+.2f}")
        else:
            deep_value = "—"
        deep_hint = (
            f"{tau_desc(cold_idx)} · Single-Model Aleatoric vs "
            "Deep-Ensemble Total")
        deep_label = (
            f"Deep Ensemble vs. Single-Model ({tau_desc(cold_idx)})")
    else:
        deep_value = "—"
        deep_hint = ""
        deep_label = "Deep Ensemble vs. Single-Model"
    kpi_rows = [
        ("Sweep Scope", scope_value, scope_hint),
        ("Peak Fold Quality", peak_value, "TM Ens-Medoid"),
        ("Best Local NLL Calibration", local_nll_value, local_nll_hint),
        ("Disentanglement Shift", disentangle_value, disentangle_hint),
        (deep_label, deep_value, deep_hint),
    ]
    subtitle = (
        f"M={summary.get('M', '—')} · K={summary.get('K', '—')} · "
        f"N={summary.get('N', '—')} · S={summary.get('steps', '—')} · "
        f"split={summary.get('split', 'valid')} · "
        f"conditions={len(conditions)}")
    nav = [
        ("core", "Core Temperature Dynamics"),
        ("headline-tables", "Headline Tables"),
        ("autopsy", "Overconfident Failure Autopsy"),
        ("auxiliary", "Auxiliary Diagnostics"),
        ("glossary", "Glossary"),
    ]
    body_sections = [
        core_section, headline_tables, autopsy_section, aux_details]
    glossary = render_glossary(reference_html="\n".join(body_sections))
    sections = (
        [*body_sections, glossary] if glossary else body_sections)
    page = render_html_page(
        title, subtitle, kpi_rows, sections,
        plotly_js_src=js_src, nav=nav)
    path = out_dir / "tau_sweep_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def _csv_rows(
    conditions: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cond in conditions:
        q = cond.get("quality", {}) or {}
        a = cond.get("anova", {}) or {}
        g = a.get("global", {}) or {}
        loc = a.get("local", {}) or {}
        c = cond.get("collinearity", {}) or {}
        r = cond.get("ranking", {}) or {}
        row: dict[str, Any] = {
            "run": cond.get("run"),
            "sampler": cond.get("sampler"),
            "tau": cond.get("tau"),
            "M": cond.get("M"), "K": cond.get("K"), "N": cond.get("N"),
            "steps": cond.get("steps"),
        }
        for key, value in q.items():
            row[f"quality_{key}"] = value
        for key, value in g.items():
            if isinstance(value, (int, float)):
                row[f"global_{key}"] = value
        for key, value in loc.items():
            if isinstance(value, (int, float)):
                row[f"local_{key}"] = value
        for key in (
            "across_protein_global", "across_protein_local",
            "pooled_residue", "within_chain_median",
        ):
            row[f"collinear_{key}"] = c.get(key)
        for key in (
            "protein_spearman_vs_tm", "protein_spearman_vs_lddt",
            "residue_spearman_vs_lddt", "within_chain_median_rho",
            "protein_aurc_tm", "protein_e_aurc_tm", "retained_tm_80",
            "protein_aurc_lddt", "protein_e_aurc_lddt",
            "residue_aurc_lddt", "residue_e_aurc_lddt",
            "auroc_protein_tm50", "auroc_protein_lddt60",
            "auroc_residue_lddt60",
        ):
            row[f"rank_{key}"] = r.get(key)
        for region in ("global", "local"):
            for model_name, item in (
                (r.get("nll", {}) or {}).get(region, {}) or {}
            ).items():
                if not isinstance(item, dict):
                    continue
                for field in (
                    "nll", "nll_ci", "cal_nll", "rms_z",
                    "pi95_coverage", "cal_pi95_coverage",
                    "alpha_mean", "alpha_std",
                ):
                    row[f"nll_{region}_{model_name}_{field}"] = (
                        item.get(field))
        rows.append(row)
    return rows


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_tau_sweep(
    runs: Sequence[Path | str],
    out_dir: Path | str,
    *,
    k_values: Sequence[int] = (2, 3, 5, 10, 25),
    k_repeats: int = 10,
    seed: int = 42,
    cutoff: float | None = None,
    plotly_js: str = "directory",
    skip_finite_k: bool = False,
    autopsy_run: Path | str | None = None,
) -> Path:
    """Analyze every condition, write JSON/CSV/HTML, return report path."""
    dirs = discover_conditions(runs)
    conditions = [load_condition(path) for path in dirs]
    order = sorted(range(len(conditions)),
                   key=lambda i: _condition_sort_key(conditions[i]))
    dirs = [dirs[i] for i in order]
    conditions = [conditions[i] for i in order]
    cutoff_value = (
        float(cutoff) if cutoff is not None
        else float(conditions[0].get("cutoff", 15.0))
    )
    for cond, path in zip(conditions, dirs):
        cond["quality"] = compute_quality(path, cond)
        cond["anova"] = compute_anova(path, cond)
        cond["collinearity"] = compute_collinearity(path, cond)
        cond["ranking"] = compute_ranking(path, cond)
        cond["single_model_baseline"] = compute_single_model_baseline(path)
        if skip_finite_k:
            cond["finite_k"] = {
                "k_values": [], "repeats": 0, "seed": seed,
                "regions": {"global": {}, "local": {}},
            }
        else:
            print(f"[TAU] finite-K bias for {cond['run']}...")
            cond["finite_k"] = compute_finite_k_bias(
                path, k_values=k_values, repeats=k_repeats,
                seed=seed, cutoff=cutoff_value)
    sde_indices = [
        i for i, c in enumerate(conditions)
        if str(c.get("sampler", "")).lower() != "ode"
    ]
    finite_k_selected: list[int] = []
    if sde_indices:
        cold = min(sde_indices, key=lambda i: float(conditions[i]["tau"]))
        hot = max(sde_indices, key=lambda i: float(conditions[i]["tau"]))
        remaining = [i for i in sde_indices if i not in (cold, hot)]
        if remaining:
            target = 1.5
            mid = min(
                remaining,
                key=lambda i: abs(
                    math.log(max(float(conditions[i]["tau"]), 1e-8))
                    - math.log(target)))
        else:
            mid = cold
        finite_k_selected = [cold, mid, hot]
    autopsy_payload: dict[str, Any] | None = None
    autopsy_dir: Path | None = None
    if autopsy_run is not None:
        autopsy_dir = Path(autopsy_run)
        autopsy_payload = compute_failure_autopsy(autopsy_dir)
    else:
        sde_dirs = [dirs[i] for i in sde_indices]
        if sde_dirs:
            cold_pair = min(
                zip(sde_indices, sde_dirs),
                key=lambda pair: float(conditions[pair[0]]["tau"]))
            autopsy_dir = cold_pair[1]
            try:
                autopsy_payload = compute_failure_autopsy(autopsy_dir)
            except (OSError, ValueError, KeyError) as exc:
                print(f"[TAU] failure autopsy skipped: {exc}")
                autopsy_payload = None
    summary: dict[str, Any] = {
        "format": "foldit-tau-sweep-v1",
        "created_at": _utcnow(),
        "M": conditions[0]["M"],
        "K": conditions[0]["K"],
        "N": conditions[0]["N"],
        "steps": conditions[0]["steps"],
        "split": "valid",
        "cutoff": cutoff_value,
        "finite_k_values": [int(k) for k in k_values],
        "finite_k_repeats": int(k_repeats),
        "finite_k_seed": int(seed),
        "finite_k_selected": finite_k_selected,
        "autopsy_run": str(autopsy_dir) if autopsy_dir is not None
        else None,
        "failure_autopsy": autopsy_payload or {},
        "conditions": conditions,
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "tau_sweep_summary.json"
    json_path.write_text(
        json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
    rows = _csv_rows(conditions)
    if rows:
        fieldnames = list(rows[0].keys())
        for row in rows[1:]:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        csv_path = out_path / "tau_sweep_summary.csv"
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    if autopsy_payload is not None:
        write_failure_autopsy_files(out_path, autopsy_payload)
    report = write_tau_sweep_report(
        out_path, summary=summary, plotly_js=plotly_js)
    print(f"[TAU] wrote {json_path}, {csv_path if rows else 'no csv'}, "
          f"{report}")
    return report


def parse_condition_spec(spec: str) -> tuple[str, str, float]:
    """Parse ``sampler:tau`` into ``(sampler, tau_text, tau)``."""
    if ":" not in spec:
        raise ValueError(
            f"Condition must be sampler:tau (e.g. sde:0.7), got {spec!r}")
    sampler, tau_text = spec.split(":", 1)
    sampler = sampler.strip().lower()
    tau_text = tau_text.strip()
    if sampler not in ("ode", "sde"):
        raise ValueError(f"Unknown sampler in condition {spec!r}")
    tau = float(tau_text)
    return sampler, tau_text, tau


def _git_commit_info() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    info: dict[str, Any] = {"commit": None, "branch": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root),
            capture_output=True, text=True, check=True).stdout.strip()
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo_root), capture_output=True, text=True,
            check=True).stdout.strip()
        info["commit"] = commit or None
        info["branch"] = branch or None
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def _execute_condition(
    manifest: Path | str | None,
    run_dir: Path,
    sampler: str,
    tau: float,
    params: Mapping[str, Any],
) -> None:
    """Run ``foldit.ensemble`` then ``foldit.calibration`` for one condition."""
    if manifest is None:
        raise ValueError("A manifest is required to execute conditions")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    ens_cmd = [
        sys.executable, "-m", "foldit.ensemble",
        "--manifest", str(manifest),
        "--num-samples", str(int(params.get("num_samples", 25))),
        "--max-proteins", str(int(params.get("max_proteins", 174))),
        "--plots", str(int(params.get("plots", 6))),
        "--seed", str(int(params.get("seed", 42))),
        "--plotly-js", str(params.get("plotly_js", "directory")),
        "--out", str(run_dir),
        "--sampler", sampler,
        "--tau", str(tau),
    ]
    steps = params.get("steps")
    if steps is not None:
        ens_cmd.extend(["--sample-steps", str(int(steps))])
    subprocess.run(ens_cmd, check=True, cwd=str(repo_root), env=env)
    cal_cmd = [
        sys.executable, "-m", "foldit.calibration",
        "--ensemble-dir", str(run_dir),
        "--out", str(run_dir / "calibration_report"),
        "--estimator", "unbiased",
        "--cutoff", str(float(params.get("cutoff", 15.0))),
        "--n-boot", str(int(params.get("n_boot", 500))),
        "--m-ablation", str(int(params.get("m_ablation", 10))),
        "--examples", str(int(params.get("examples", 6))),
        "--seed", str(int(params.get("seed", 42))),
        "--plotly-js", str(params.get("plotly_js", "directory")),
        "--manifest", str(manifest),
    ]
    subprocess.run(cal_cmd, check=True, cwd=str(repo_root), env=env)


def run_sweep_conditions(
    manifest: Path | str | None,
    out_root: Path | str,
    conditions: Sequence[str],
    *,
    num_samples: int = 25,
    max_proteins: int = 174,
    steps: int | None = 200,
    seed: int = 42,
    plots: int = 6,
    cutoff: float = 15.0,
    n_boot: int = 500,
    m_ablation: int = 10,
    examples: int = 6,
    plotly_js: str = "directory",
    force: bool = False,
    execute_condition: Callable[
        [Path | str | None, Path, str, float, Mapping[str, Any]], None
    ] | None = None,
    build_report: bool = True,
    report_dir: Path | str | None = None,
    autopsy_run: Path | str | None = None,
    k_values: Sequence[int] = (2, 3, 5, 10, 25),
    k_repeats: int = 10,
    skip_finite_k: bool = False,
) -> dict[str, Any]:
    """Execute or reuse sweep conditions and write ``sweep_manifest.json``."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    execute = execute_condition or _execute_condition
    params: dict[str, Any] = {
        "manifest": str(manifest) if manifest is not None else None,
        "num_samples": int(num_samples),
        "max_proteins": int(max_proteins),
        "steps": int(steps) if steps is not None else None,
        "seed": int(seed),
        "plots": int(plots),
        "cutoff": float(cutoff),
        "n_boot": int(n_boot),
        "m_ablation": int(m_ablation),
        "examples": int(examples),
        "plotly_js": str(plotly_js),
        "force": bool(force),
    }
    started_at = _utcnow()
    records: list[dict[str, Any]] = []
    for spec in conditions:
        sampler, tau_text, tau = parse_condition_spec(spec)
        run_name = f"{sampler}_tau{tau_text}"
        run_dir = out_root / run_name
        ready = (
            (run_dir / "ensemble_summary.json").is_file()
            and (run_dir / "calibration_report" /
                 "calibration_summary.json").is_file()
        )
        rec: dict[str, Any] = {
            "condition": spec,
            "run": run_name,
            "sampler": sampler,
            "tau": tau,
            "started_at": _utcnow(),
        }
        if ready and not force:
            rec["status"] = "skipped"
            rec["finished_at"] = _utcnow()
            print(f"[TAU:run] SKIP (reusing existing) {run_name}")
        else:
            print(
                f"[TAU:run] RUN {run_name} "
                f"(sampler={sampler}, tau={tau:g})")
            execute(manifest, run_dir, sampler, tau, params)
            if not (
                (run_dir / "ensemble_summary.json").is_file()
                and (run_dir / "calibration_report" /
                     "calibration_summary.json").is_file()
            ):
                raise RuntimeError(
                    f"Condition did not produce required artifacts: "
                    f"{run_dir}")
            rec["status"] = "ran"
            rec["finished_at"] = _utcnow()
            print(f"[TAU:run] DONE {run_name}")
        records.append(rec)
    git_info = _git_commit_info()
    manifest_doc: dict[str, Any] = {
        "format": "foldit-tau-sweep-run-manifest-v1",
        "created_at": started_at,
        "finished_at": _utcnow(),
        "git_commit": git_info.get("commit"),
        "git_branch": git_info.get("branch"),
        "python": sys.version.split()[0],
        "args": params,
        "conditions": records,
    }
    manifest_path = out_root / "sweep_manifest.json"
    manifest_path.write_text(
        json.dumps(_json_safe(manifest_doc), indent=2), encoding="utf-8")
    print(f"[TAU:run] wrote {manifest_path}")
    if build_report:
        report_out = (
            Path(report_dir) if report_dir is not None
            else out_root / "report")
        autopsy_path = (
            Path(autopsy_run) if autopsy_run is not None else None)
        if autopsy_path is None:
            sde_records = [
                r for r in records if r["sampler"].lower() != "ode"]
            if sde_records:
                cold_rec = min(
                    sde_records, key=lambda r: float(r["tau"]))
                autopsy_path = out_root / str(cold_rec["run"])
        run_tau_sweep(
            [out_root], report_out, k_values=k_values,
            k_repeats=k_repeats, seed=seed, cutoff=cutoff,
            plotly_js=plotly_js, skip_finite_k=skip_finite_k,
            autopsy_run=autopsy_path)
    return manifest_doc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run", help="Execute or reuse sweep conditions on the GPU")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--out-root", type=Path, required=True)
    run_p.add_argument("--conditions", nargs="+", required=True)
    run_p.add_argument("--num-samples", type=int, default=25)
    run_p.add_argument("--max-proteins", type=int, default=174)
    run_p.add_argument("--steps", type=int, default=200)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--plots", type=int, default=6)
    run_p.add_argument("--cutoff", type=float, default=15.0)
    run_p.add_argument("--n-boot", type=int, default=500)
    run_p.add_argument("--m-ablation", type=int, default=10)
    run_p.add_argument("--examples", type=int, default=6)
    run_p.add_argument("--plotly-js", default="directory",
                       choices=["directory", "cdn", "inline"])
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--report-dir", type=Path, default=None)
    run_p.add_argument("--autopsy-run", type=Path, default=None)
    run_p.add_argument("--k-values", nargs="+", type=int,
                       default=[2, 3, 5, 10, 25])
    run_p.add_argument("--k-repeats", type=int, default=10)
    run_p.add_argument("--skip-finite-k", action="store_true")

    report_p = sub.add_parser(
        "report", help="Aggregate completed conditions on CPU")
    report_p.add_argument("--runs", nargs="+", type=Path, required=True)
    report_p.add_argument("--out", type=Path, required=True)
    report_p.add_argument("--autopsy-run", type=Path, default=None)
    report_p.add_argument("--k-values", nargs="+", type=int,
                          default=[2, 3, 5, 10, 25])
    report_p.add_argument("--k-repeats", type=int, default=10)
    report_p.add_argument("--seed", type=int, default=42)
    report_p.add_argument("--cutoff", type=float, default=None)
    report_p.add_argument("--plotly-js", default="directory",
                          choices=["directory", "cdn", "inline"])
    report_p.add_argument("--skip-finite-k", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if not argv_list or argv_list[0] not in (
        "run", "report", "-h", "--help"
    ):
        argv_list = ["report", *argv_list]
    parser = _build_parser()
    args = parser.parse_args(argv_list)
    if args.command == "run":
        run_sweep_conditions(
            args.manifest, args.out_root, args.conditions,
            num_samples=args.num_samples,
            max_proteins=args.max_proteins,
            steps=args.steps,
            seed=args.seed,
            plots=args.plots,
            cutoff=args.cutoff,
            n_boot=args.n_boot,
            m_ablation=args.m_ablation,
            examples=args.examples,
            plotly_js=args.plotly_js,
            force=args.force,
            report_dir=args.report_dir,
            autopsy_run=args.autopsy_run,
            k_values=args.k_values,
            k_repeats=args.k_repeats,
            skip_finite_k=args.skip_finite_k,
        )
    elif args.command == "report":
        run_tau_sweep(
            args.runs,
            args.out,
            k_values=args.k_values,
            k_repeats=args.k_repeats,
            seed=args.seed,
            cutoff=args.cutoff,
            plotly_js=args.plotly_js,
            skip_finite_k=args.skip_finite_k,
            autopsy_run=args.autopsy_run,
        )


if __name__ == "__main__":
    main()
