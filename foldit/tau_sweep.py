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
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import _make_subsets, _nanmean
from .metrics import spearman
from .reporting import (
    _ci_text,
    _fig_grid,
    _fmt,
    _log_positive_mask,
    _mean_std_text,
    render_details,
    render_glossary,
    render_html_page,
    render_section,
    render_summary_table,
    resolve_plotlyjs,
)
from .schema import read_per_protein_json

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
    for mdir in model_dirs:
        with np.load(mdir / "samples.npz", allow_pickle=False) as data:
            key = "tm_vs_true" if "tm_vs_true" in data.files else "tm"
            arr = np.asarray(data[key], dtype=np.float64)
        tm_best = arr if tm_best is None else np.maximum(tm_best, arr)
    tm_oracle = (
        float(np.nanmean(np.nanmax(tm_best, axis=1)))
        if tm_best is not None and tm_best.size else float("nan")
    )
    return {
        "tm_mean": _nanmean([r.get("tm_mean") for r in rows]),
        "tm_ens_medoid": _nanmean([r.get("tm_ens_medoid") for r in rows]),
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
# Report figures
# ---------------------------------------------------------------------------


def _tau_labels(conditions: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_tau_label(cond) for cond in conditions]


def variance_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    anova: Sequence[Mapping[str, Any]],
):
    """Global and local variance components vs sampling temperature."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = _tau_labels(conditions)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Global Variance (Å², log)", "Local 15 Å Variance (Å², log)"),
    )
    series = (
        ("aleatoric_unbiased", "Aleatoric (Unbiased)", "#27ae60", "solid"),
        ("epistemic_unbiased", "Epistemic (Unbiased)", "#2b6cb0", "solid"),
        ("epistemic_plugin", "Epistemic (Plug-in)", "#e67e22", "dash"),
    )
    for col, region in ((1, "global"), (2, "local")):
        items = [block.get(region, {}) for block in anova]
        for key, name, color, dash in series:
            y = np.array(
                [_num(it.get(key)) for it in items],
                dtype=np.float64)
            y = np.where(_log_positive_mask(y), y, np.nan)
            fig.add_trace(go.Scatter(
                x=labels, y=y, mode="lines+markers",
                name=name, showlegend=(col == 1), legendgroup=key,
                line=dict(color=color, width=2, dash=dash),
                marker=dict(size=6, color=color),
                hovertemplate=(
                    f"{region.capitalize()} {name}"
                    "<br>τ=%{x}<br>%{y:.4g} Å²<extra></extra>"
                ),
            ), row=1, col=col)
    for col in (1, 2):
        fig.update_xaxes(
            type="category",
            title_text="Sampling temperature τ (ODE at left)",
            row=1, col=col)
        fig.update_yaxes(type="log", row=1, col=col)
    fig.update_layout(
        height=400, margin=dict(l=62, r=18, t=62, b=58),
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
         "Ensemble Total (Global)", "#2b6cb0"),
        ("local", "ensemble_total_unbiased",
         "Ensemble Total (Local)", "#27ae60"),
        ("global", "single_model_aleatoric",
         "Single-Model (Global)", "#c0392b"),
        ("local", "single_model_aleatoric",
         "Single-Model (Local)", "#e67e22"),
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
        row=1, col=1)
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)",
        row=1, col=2)
    fig.update_yaxes(type="log", title_text="NLL (nats)", row=1, col=1)
    fig.update_yaxes(
        title_text="95% PI coverage", range=[0.0, 1.02], row=1, col=2)
    fig.update_layout(
        height=400, margin=dict(l=62, r=18, t=62, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def collinearity_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    collinearity: Sequence[Mapping[str, Any]],
):
    """Aleatoric-epistemic Spearman collinearity vs tau."""
    import plotly.graph_objects as go

    labels = _tau_labels(conditions)
    fig = go.Figure()
    specs = (
        ("across_protein_global", "Across-protein (global)", "#2b6cb0"),
        ("across_protein_local", "Across-protein (local mean)", "#27ae60"),
        ("pooled_residue", "Pooled residue (local)", "#e67e22"),
        ("within_chain_median", "Within-chain median (local)", "#8e44ad"),
    )
    for key, name, color in specs:
        y = [_num(it.get(key)) for it in collinearity]
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>ρ=%{{y:.3f}}<extra></extra>"
            ),
        ))
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(
        title_text="Spearman ρ(epistemic, aleatoric)",
        range=[-1.0, 1.02])
    fig.update_layout(
        height=380, margin=dict(l=58, r=18, t=55, b=55),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def error_ranking_vs_tau_figure(
    conditions: Sequence[Mapping[str, Any]],
    rankings: Sequence[Mapping[str, Any]],
):
    """Error ranking (Spearman rho) and E-AURC vs tau."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = _tau_labels(conditions)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "Spearman ρ vs True Error", "Protein / Residue E-AURC"),
    )
    rho_specs = (
        ("protein_spearman_vs_tm",
         "Protein ρ (global epistemic vs 1 − TM)", "#2b6cb0"),
        ("residue_spearman_vs_lddt",
         "Residue ρ (local epistemic vs 1 − lDDT)", "#27ae60"),
        ("within_chain_median_rho",
         "Within-chain median ρ", "#8e44ad"),
    )
    for key, name, color in rho_specs:
        y = [_num(r.get(key)) for r in rankings]
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>ρ=%{{y:.3f}}<extra></extra>"
            ),
        ), row=1, col=1)
    eaurc_specs = (
        ("protein_e_aurc_tm",
         "Protein E-AURC (1 − TM)", "#c0392b"),
        ("residue_e_aurc_lddt",
         "Residue E-AURC (1 − lDDT)", "#e67e22"),
    )
    for key, name, color in eaurc_specs:
        y = [_num(r.get(key)) for r in rankings]
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>E-AURC=%{{y:.4f}}"
                "<extra></extra>"
            ),
        ), row=1, col=2)
    for col in (1, 2):
        fig.update_xaxes(
            type="category",
            title_text="Sampling temperature τ (ODE at left)",
            row=1, col=col)
    fig.update_yaxes(title_text="Spearman ρ", row=1, col=1)
    fig.update_yaxes(title_text="E-AURC (lower better)", row=1, col=2)
    fig.update_layout(
        height=400, margin=dict(l=58, r=18, t=62, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


# ---------------------------------------------------------------------------
# Tables and report assembly
# ---------------------------------------------------------------------------


def _overview_rows(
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
        rows.append([
            str(cond["run"]),
            str(cond["sampler"]),
            f"{float(cond['tau']):g}",
            _fmt(q.get("tm_mean"), 3),
            _fmt(q.get("tm_ens_medoid"), 3),
            _fmt(q.get("tm_oracle"), 3),
            _fmt(q.get("lddt_ca_hard_mean"), 3),
            _fmt(a["global"].get("epistemic_unbiased"), 4),
            _fmt(a["global"].get("epistemic_plugin"), 4),
            _fmt(a["global"].get("aleatoric_unbiased"), 4),
            _fmt(r.get("protein_spearman_vs_tm"), 3),
            _fmt(r.get("residue_spearman_vs_lddt"), 3),
            _fmt(r.get("protein_e_aurc_tm"), 3),
            _fmt(_get(r, "nll", "global",
                      "ensemble_total_unbiased", "nll"), 4),
            _fmt(_get(r, "nll", "global",
                      "ensemble_total_unbiased", "pi95_coverage"), 3),
            _fmt(c.get("pooled_residue"), 3),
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
) -> list[list[str]]:
    rows: list[list[str]] = []
    for idx, cond in enumerate(conditions):
        fk = finite_k[idx]
        for k_s in fk["k_values"]:
            g_block = fk["regions"]["global"][str(k_s)]
            l_block = fk["regions"]["local"][str(k_s)]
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


def write_tau_sweep_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    title: str = "Wide τ-Sensitivity Sweep Report",
    plotly_js: str = "directory",
) -> Path:
    """Write ``tau_sweep_report.html`` with headline charts + auxiliary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    conditions = list(summary.get("conditions") or [])
    quality = [c.get("quality", {}) for c in conditions]
    anova = [c.get("anova", {}) for c in conditions]
    collinearity = [c.get("collinearity", {}) for c in conditions]
    rankings = [c.get("ranking", {}) for c in conditions]
    finite_k = [c.get("finite_k", {}) for c in conditions]
    selected = list(summary.get("finite_k_selected") or [])

    fig_var = variance_vs_tau_figure(conditions, anova)
    fig_fk = finite_k_bias_figure(conditions, finite_k, selected)
    fig_quality = quality_vs_tau_figure(conditions, quality)
    fig_nll = nll_pi95_vs_tau_figure(conditions, rankings)
    fig_coll = collinearity_vs_tau_figure(conditions, collinearity)
    fig_rank = error_ranking_vs_tau_figure(conditions, rankings)

    charts = _fig_grid([
        (fig_var, "Global & Local Variance vs. τ",
         "Aleatoric (Unbiased), Epistemic (Unbiased) and Epistemic "
         "(Plug-in) variance vs sampling temperature on log y-axes; "
         "non-positive values are omitted by the log-axis zero guard."),
        (fig_fk, "Finite-K Bias — Plug-in vs. Unbiased Epistemic",
         "Global epistemic variance vs subsample size K_s (2, 3, 5, 10, "
         "25) for cold / mid / hot τ; solid = plug-in, dashed = unbiased. "
         "Plug-in inflates by ≈ within/K while the unbiased estimator is "
         "flat in K_s."),
        (fig_quality, "Structural Quality vs. τ",
         "TM Mean, TM Ens-Medoid, TM Oracle-250 (best of M×K) and Hard "
         "lDDT-Cα (M×K mean) vs sampling temperature."),
        (fig_nll, "Probabilistic Calibration vs. τ",
         "Global & Local Gaussian NLL (log y) for Deep-Ensemble Total vs "
         "Single-Model Aleatoric, plus 95% PI coverage with the 0.95 "
         "calibration target dashed line."),
        (fig_coll, "Aleatoric–Epistemic Collinearity vs. τ",
         "Spearman ρ(epistemic, aleatoric) across proteins, pooled "
         "residues and within-chain median; lower means the components "
         "are more separable."),
        (fig_rank, "Error Ranking (ρ & E-AURC) vs. τ",
         "Spearman ρ and excess AURC for protein-level (1 − TM Mean) and "
         "residue-level (1 − Hard lDDT-Cα) error ranking."),
    ])

    overview = render_summary_table(
        "Sweep Overview — One Row per Sampling Temperature",
        ["Run", "Sampler", "τ", "TM Mean", "TM Ens-Medoid",
         "TM Oracle-250", "Hard lDDT-Cα", "Global Epi (Unbiased)",
         "Global Epi (Plug-in)", "Global Aleatoric", "Protein ρ (1 − TM)",
         "Residue ρ (1 − lDDT)", "Protein E-AURC", "Global NLL (Ens)",
         "Global PI95 (Ens)", "Collinearity ρ (residue)"],
        _overview_rows(conditions, quality, anova, collinearity, rankings),
        raw_html=True,
        note="Headline sweep summary; detailed tables are in the "
             "collapsed Auxiliary tables below.")
    headline = render_section(
        "headline", "Headline Charts & Overview", overview + charts)

    quality_table = render_summary_table(
        "Structural Quality vs. τ",
        ["Run", "Sampler", "τ", "TM Mean", "TM Ens-Medoid",
         "TM Oracle-250", "Hard lDDT-Cα (M×K)", "RMSD (Å)",
         "Bond Err (Å)", "Clash (Å/res)", "Chirality %",
         "Mirror Flip %"],
        _quality_rows(conditions, quality), raw_html=True,
        note="Bond error, clash and chirality are averaged over model "
             "medoids; mirror flip is the M×K draw rate.")
    anova_table = render_summary_table(
        "ANOVA Scaling & Unbiased Invariance vs. τ",
        ["Run", "τ", "Region", "Aleatoric (Unbiased)",
         "Epistemic (Unbiased)", "Epistemic (Plug-in)",
         "Total (Unbiased)", "Epistemic Share mean-of-ratios (%)",
         "Epistemic Share ratio-of-means (%)",
         "Zero-clipped pairs (%)"],
        _anova_rows(conditions, anova), raw_html=True,
        note="Variances are protein-averaged (Å²). Epistemic share is ICC; "
             "zero-clipped pairs are upper-triangle pair entries where the "
             "unbiased between-model variance is clipped to 0.")
    finite_table = render_summary_table(
        "Finite-K Subsampling Bias — Plug-in vs. Unbiased Epistemic",
        ["Run", "τ", "K_s", "R", "Global Epi Plug-in",
         "Global Epi Unbiased", "Local Epi Plug-in",
         "Local Epi Unbiased"],
        _finite_k_rows(conditions, finite_k), raw_html=True,
        note="Mean ± std across R random subsets of K_s draws per model. "
             "K_s = 25 uses the full sample set (R = 1 unique subset).")
    coll_table = render_summary_table(
        "Aleatoric–Epistemic Disentanglement vs. τ",
        ["Run", "τ", "Across-protein (global)",
         "Across-protein (local mean)", "Pooled residue (local)",
         "Within-chain median [IQR]", "Chains"],
        _collinearity_rows(conditions, collinearity), raw_html=True,
        note="Spearman ρ(epistemic, aleatoric); lower means the two "
             "variance components are more separable.")
    rank_table = render_summary_table(
        "Calibration, Selective Prediction, AUROC & NLL",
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
    nll_table = render_summary_table(
        "Gaussian NLL, RMS z & 95% PI Coverage vs. τ",
        ["Run", "τ", "Region", "Variance model",
         "Mean NLL [95% CI]", "CV-calibrated NLL", "RMS z",
         "95% PI coverage", "Cal PI95 coverage", "alpha (mean ± std)"],
        _nll_rows(conditions, rankings), raw_html=True,
        note="Gaussian NLL of true Cα–Cα pairwise distances at "
             "var_floor = 0.01 Å²; lower is better; RMS z ≈ 1 and 95% PI "
             "≈ 0.95 indicate scale calibration.")
    aux_body = (
        quality_table + anova_table + finite_table + coll_table
        + rank_table + nll_table
    )
    aux_details = render_details(
        "Auxiliary Tables — Structural Quality, ANOVA Scaling, Finite-K "
        "Bias, Collinearity, Calibration/AUROC & NLL/PI95",
        aux_body, details_id="auxiliary")

    medoid_candidates = [
        i for i in range(len(conditions))
        if np.isfinite(_num(quality[i].get("tm_ens_medoid")))
    ]
    best_medoid = (
        max(medoid_candidates,
            key=lambda i: _num(quality[i].get("tm_ens_medoid")))
        if medoid_candidates else None)
    nll_candidates = [
        i for i in range(len(conditions))
        if np.isfinite(_num(_get(
            rankings[i], "nll", "global",
            "ensemble_total_unbiased", "cal_nll")))
    ]
    best_nll = (
        min(nll_candidates,
            key=lambda i: _num(_get(
                rankings[i], "nll", "global",
                "ensemble_total_unbiased", "cal_nll")))
        if nll_candidates else None)
    coll_vals = [
        _num(c.get("pooled_residue")) for c in collinearity
        if np.isfinite(_num(c.get("pooled_residue")))
    ]
    kpi_rows = [
        ("Sweep points", str(len(conditions)),
         f"M={summary.get('M')} · K={summary.get('K')} · "
         f"N={summary.get('N')} · S={summary.get('steps')}"),
        ("Best Ens-Medoid TM",
         _fmt(quality[best_medoid].get("tm_ens_medoid"), 3)
         if best_medoid is not None else "—",
         (f"at {conditions[best_medoid]['run']}"
          if best_medoid is not None else "")),
        ("Best CV-calibrated Global NLL",
         _fmt(_get(rankings[best_nll], "nll", "global",
                   "ensemble_total_unbiased", "cal_nll"), 4)
         if best_nll is not None else "—",
         (f"at {conditions[best_nll]['run']}"
          if best_nll is not None else "")),
        ("Collinearity ρ range",
         (f"{_fmt(min(coll_vals), 3)} → {_fmt(max(coll_vals), 3)}"
          if coll_vals else "—"),
         "pooled residue (local)"),
    ]
    subtitle = (
        f"M={summary.get('M', '—')} · K={summary.get('K', '—')} · "
        f"N={summary.get('N', '—')} · S={summary.get('steps', '—')} · "
        f"split={summary.get('split', 'valid')} · "
        f"conditions={len(conditions)}"
    )
    nav = [
        ("headline", "Headline Charts & Overview"),
        ("auxiliary", "Auxiliary Tables"),
        ("glossary", "Glossary"),
    ]
    body_sections = [headline, aux_details]
    glossary = render_glossary(reference_html="\n".join(body_sections))
    sections = [*body_sections, glossary] if glossary else body_sections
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
    summary: dict[str, Any] = {
        "format": "foldit-tau-sweep-v1",
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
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
    report = write_tau_sweep_report(
        out_path, summary=summary, plotly_js=plotly_js)
    print(f"[TAU] wrote {json_path}, {csv_path if rows else 'no csv'}, "
          f"{report}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", nargs="+", type=Path, required=True,
        help="sweep root directory containing condition subdirectories, or "
             "explicit condition directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k-values", nargs="+", type=int,
                        default=[2, 3, 5, 10, 25])
    parser.add_argument("--k-repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--plotly-js", default="directory",
                        choices=["directory", "cdn", "inline"])
    parser.add_argument("--skip-finite-k", action="store_true")
    args = parser.parse_args()
    run_tau_sweep(
        args.runs,
        args.out,
        k_values=args.k_values,
        k_repeats=args.k_repeats,
        seed=args.seed,
        cutoff=args.cutoff,
        plotly_js=args.plotly_js,
        skip_finite_k=args.skip_finite_k,
    )


if __name__ == "__main__":
    main()
