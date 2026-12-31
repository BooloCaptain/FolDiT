"""Pure-compute analysis and runner for the SDE temperature study.

This module belongs to the compute layer: it never imports Plotly or any
HTML helper.  It loads completed per-condition ``ensemble_summary.json``
and ``calibration_report/calibration_summary.json`` artifacts, derives the
metrics used by the paper tables/figures, and owns ``python -m
foldit.study_analysis run`` for resumable condition execution.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import kabsch_align, rmsd_after_alignment, spearman
from .schema import read_per_protein_json
from .utils import (
    get_path,
    nanmean,
    number,
    read_json,
    utcnow,
    write_json,
)

# ---------------------------------------------------------------------------
# Study definition
# ---------------------------------------------------------------------------

SDE_TEMPERATURES: tuple[float, ...] = (
    0.01, 0.1, 0.3, 0.7, 1.0, 1.25, 1.5, 2.0, 3.0,
)
STUDY_CONDITIONS: tuple[str, ...] = tuple(
    f"sde:{tau:g}" for tau in SDE_TEMPERATURES
)
LOCKED_TAU = 1.0

NLL_ENSEMBLE = "ensemble_total_unbiased"
NLL_SINGLE = "single_model_aleatoric"
NLL_HOMOSCEDASTIC = "homoscedastic_baseline"
NLL_TABLE_MODELS: tuple[str, ...] = (
    "single_model_aleatoric",
    "single_model_aleatoric_model_00",
    "ensemble_aleatoric_only",
    "ensemble_total_unbiased",
    "ensemble_total_plugin",
    "homoscedastic_baseline",
)


# ---------------------------------------------------------------------------
# Condition identity, discovery, and per-condition analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConditionRef:
    """A sampling condition identified by sampler and temperature."""

    sampler: str
    tau_text: str
    tau: float

    @property
    def condition(self) -> str:
        return f"{self.sampler}:{self.tau_text}"

    @property
    def run_name(self) -> str:
        return f"{self.sampler}_tau{self.tau_text}"

    @property
    def tau_label(self) -> str:
        return f"{self.tau:g}"

    @property
    def label(self) -> str:
        return f"SDE τ = {self.tau:g}"

    def key(self) -> tuple[str, float]:
        return (self.sampler, round(float(self.tau), 6))


def tau_dir_text(tau: float) -> str:
    """Format a temperature for canonical condition directory names."""
    value = float(tau)
    return f"{value:.1f}" if value.is_integer() else f"{value:g}"


def canonical_run_name(sampler: str, tau: float) -> str:
    """Canonical directory basename for a ``(sampler, tau)`` condition."""
    return f"{str(sampler).lower()}_tau{tau_dir_text(tau)}"


def _candidate_run_names(ref: ConditionRef) -> list[str]:
    names = [
        ref.run_name,
        canonical_run_name(ref.sampler, ref.tau),
        f"{ref.sampler}_tau{float(ref.tau):g}",
        f"{ref.sampler}_tau{float(ref.tau):.1f}",
    ]
    return list(dict.fromkeys(names))


def parse_condition_ref(text: str) -> ConditionRef:
    """Parse ``sampler:tau`` or ``sampler_tauX`` into a ConditionRef."""
    raw = str(text).strip()
    if ":" in raw:
        sampler, tau_text = raw.split(":", 1)
    elif "_tau" in raw:
        sampler, tau_text = raw.split("_tau", 1)
    else:
        raise ValueError(
            f"Condition must be 'sampler:tau' or 'sampler_tauX': {text!r}")
    sampler = sampler.strip().lower()
    tau_text = tau_text.strip()
    if sampler != "sde":
        raise ValueError(f"Unknown sampler in condition {text!r}")
    tau = float(tau_text)
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"Invalid temperature in condition {text!r}")
    return ConditionRef(sampler=sampler, tau_text=tau_text, tau=tau)


def _condition_sort_key(cond: Mapping[str, Any]) -> float:
    return number(cond.get("tau"), 0.0)


@dataclass(frozen=True)
class ConditionAnalysis:
    """Per-condition metrics derived from completed artifacts (CPU only)."""

    ref: ConditionRef
    path: Path
    meta: Mapping[str, Any]
    summary: Mapping[str, Any]
    quality: Mapping[str, Any]
    anova: Mapping[str, Any]
    collinearity: Mapping[str, Any]
    ranking: Mapping[str, Any]
    baseline: Mapping[str, Any]

    @property
    def M(self) -> int:
        return int(self.meta.get("M") or 0)

    @property
    def K(self) -> int:
        return int(self.meta.get("K") or 0)

    @property
    def N(self) -> int:
        return int(self.meta.get("N") or 0)

    @property
    def cutoff(self) -> float:
        return number(self.meta.get("cutoff"), 15.0)

    def nll(self, region: str, model: str, key: str) -> float:
        return number(get_path(self.ranking, "nll", region, model, key))

    def baseline_metric(
        self, section: str, predictor: str, field: str
    ) -> float:
        return number(get_path(
            self.baseline, "aggregate", section, predictor, field, "mean"))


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
    sampler = "ode" if name.startswith("ode") else "sde"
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


def discover_condition_dirs(study_root: Path) -> dict[tuple[str, float], Path]:
    """Map ``(sampler, tau)`` to completed condition directories."""
    found: dict[tuple[str, float], Path] = {}
    if not study_root.is_dir():
        return found
    for path in sorted(study_root.iterdir()):
        if not _is_condition_dir(path):
            continue
        ens_path = _ensemble_summary_path(path)
        ens = read_json(ens_path) if ens_path is not None else {}
        sampler = str(ens.get("sampler") or "").lower()
        tau_value = ens.get("tau")
        if sampler != "sde" or tau_value is None:
            sampler, tau_value = _infer_sampler_tau(path)
        if sampler != "sde":
            continue
        key = (sampler, round(float(tau_value), 6))
        found.setdefault(key, path)
    return found


def resolve_condition_dir(
    available: Mapping[tuple[str, float], Path], ref: ConditionRef
) -> Path:
    key = ref.key()
    if key in available:
        return available[key]
    candidates = set(_candidate_run_names(ref))
    for path in available.values():
        if path.name in candidates:
            return path
    raise FileNotFoundError(
        f"Missing completed condition directory for {ref.condition} "
        f"under one of {sorted(candidates)!r}")


def discover_condition_specs(study_root: Path | str) -> list[str]:
    """Auto-discover completed SDE condition specs sorted by temperature.

    Condition labels use compact ``:g`` text (``sde:1``) to match the
    canonical study-manifest schema, while directory lookup accepts both
    legacy ``sde_tau1`` and canonical ``sde_tau1.0`` names.
    """
    available = discover_condition_dirs(Path(study_root))
    refs = sorted(
        (
            ConditionRef("sde", f"{float(tau):g}", float(tau))
            for (sampler, tau) in available
            if sampler == "sde"
        ),
        key=lambda ref: ref.tau,
    )
    return [ref.condition for ref in refs]


def load_condition(run_dir: Path) -> dict[str, Any]:
    """Load condition metadata and validate required analysis artifacts."""
    run_dir = Path(run_dir)
    ens_path = _ensemble_summary_path(run_dir)
    if ens_path is None:
        raise ValueError(f"Missing ensemble_summary.json in {run_dir}")
    ens = read_json(ens_path)
    cal_dir = run_dir / "calibration_report"
    cal_path = cal_dir / "calibration_summary.json"
    if not cal_path.is_file():
        raise ValueError(
            f"Missing calibration_summary.json in {run_dir}; run "
            f"foldit.calibration first")
    cal = read_json(cal_path)
    sampler = ens.get("sampler")
    if sampler is None:
        sampler, inferred_tau = _infer_sampler_tau(run_dir)
        tau = number(ens.get("tau"), inferred_tau)
    else:
        tau = number(ens.get("tau"), 0.0)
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
        "split": str(ens.get("split") or ""),
        "cutoff": float(cal.get("cutoff", 15.0)),
    }


# ---------------------------------------------------------------------------
# Per-condition metric extraction
# ---------------------------------------------------------------------------


def compute_quality(run_dir: Path, cond: Mapping[str, Any]) -> dict[str, float]:
    """Structural quality metrics averaged over the evaluated proteins."""
    run_dir = Path(run_dir)
    rows = _read_cal_rows(run_dir / "calibration_report")
    model_dirs = sorted(
        path for path in run_dir.glob("model_*")
        if path.is_dir() and (path / "samples.npz").is_file()
    )
    per_model_rows = []
    for mdir in model_dirs:
        per_protein = mdir / "per_protein.json"
        if per_protein.is_file():
            per_model_rows.append(read_per_protein_json(per_protein))

    def flat_mean(field: str) -> float:
        vals: list[float] = []
        for recs in per_model_rows:
            vals.extend(float(r.get(field, float("nan"))) for r in recs)
        return nanmean(vals)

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
                member_medoid_means.append(nanmean(vals))
        tm_best = arr if tm_best is None else np.maximum(tm_best, arr)
    tm_oracle = (
        float(np.nanmean(np.nanmax(tm_best, axis=1)))
        if tm_best is not None and tm_best.size else float("nan")
    )
    return {
        "tm_mean": nanmean([r.get("tm_mean") for r in rows]),
        "tm_ens_medoid": nanmean([r.get("tm_ens_medoid") for r in rows]),
        "tm_member_medoid_mean": nanmean(member_medoid_means),
        "tm_oracle": tm_oracle,
        "lddt_ca_hard_mean": nanmean(
            [r.get("lddt_ca_hard_mean") for r in rows]),
        "rmsd": nanmean([r.get("rmsd_angstrom") for r in rows]),
        "bond_err": flat_mean("bond_len_err_angstrom"),
        "clash": flat_mean("clash_excess_per_res_angstrom"),
        "chirality_pct": flat_mean("chirality_right_pct"),
        "mirror_flip_pct": nanmean(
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
            "aleatoric_unbiased": nanmean([r.get(ale_u_key) for r in rows]),
            "aleatoric_plugin": nanmean([r.get(ale_p_key) for r in rows]),
            "epistemic_unbiased": nanmean([r.get(epi_u_key) for r in rows]),
            "epistemic_plugin": nanmean([r.get(epi_p_key) for r in rows]),
            "total_unbiased": nanmean([r.get(tot_u_key) for r in rows]),
            "total_plugin": nanmean([r.get(tot_p_key) for r in rows]),
        }
        ratios: list[float] = []
        for row in rows:
            epi = row.get(epi_u_key)
            tot = row.get(tot_u_key)
            if (
                isinstance(epi, float) and isinstance(tot, float)
                and np.isfinite(epi) and np.isfinite(tot) and tot > 0
            ):
                ratios.append(100.0 * epi / tot)
        means["epistemic_share_mean_of_ratios_pct"] = nanmean(ratios)
        ratio_of_means = (
            100.0 * means["epistemic_unbiased"] / means["total_unbiased"]
            if means["total_unbiased"] > 0 else float("nan")
        )
        means["epistemic_share_ratio_of_means_pct"] = ratio_of_means
        out[region] = means

    zero_counts = {"global": [0, 0], "local": [0, 0]}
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
    del cond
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
            float(np.median(rhos_arr)) if rhos_arr.size else float("nan")),
        "within_chain_iqr": (
            [float(np.percentile(rhos_arr, 25)),
             float(np.percentile(rhos_arr, 75))]
            if rhos_arr.size else [float("nan"), float("nan")]),
        "n_chains": int(rhos_arr.size),
    }


def compute_single_model_baseline(run_dir: Path) -> dict[str, Any]:
    """Extract the Single-Model Spread baseline aggregate."""
    run_dir = Path(run_dir)
    cal = read_json(
        run_dir / "calibration_report" / "calibration_summary.json")
    base = cal.get("single_model_baseline") or {}
    agg = base.get("aggregate") or {}
    return {
        "n_models": base.get("n_models"),
        "predictors": base.get("predictors") or [],
        "residue_predictors": base.get("residue_predictors") or [],
        "aggregate": agg if isinstance(agg, dict) else {},
    }


def compute_ranking(run_dir: Path, cond: Mapping[str, Any]) -> dict[str, Any]:
    """Error ranking, selective prediction, AUROC and NLL blocks."""
    del cond
    run_dir = Path(run_dir)
    cal = read_json(
        run_dir / "calibration_report" / "calibration_summary.json")
    prot_tm = get_path(
        cal, "protein_corr", "global_epistemic", "prot_err_tm_mean") or {}
    prot_lddt = get_path(
        cal, "protein_corr", "global_epistemic",
        "prot_err_lddt_hard_mean") or {}
    res_lddt = get_path(
        cal, "pooled_residue", "local_epistemic", "res_err_lddt_hard") or {}
    within_lddt = get_path(
        cal, "within_protein", "local_epistemic", "res_err_lddt_hard") or {}
    sel_prot = get_path(
        cal, "selective_protein", "1 - tm_mean", "global_epistemic") or {}
    sel_res = get_path(
        cal, "selective_residue", "1 - lddt_ca_hard",
        "local_epistemic") or {}
    auroc_p_tm = get_path(
        cal, "auroc_protein", "global_epistemic",
        "tm_mean < 0.50") or {}
    auroc_p_lddt = get_path(
        cal, "auroc_protein", "local_epistemic_mean",
        "lddt_ca_hard_mean < 0.60") or {}
    auroc_p_lddt_global = get_path(
        cal, "auroc_protein", "global_epistemic",
        "lddt_ca_hard_mean < 0.60") or {}
    auroc_res = get_path(
        cal, "auroc_residue", "local_epistemic",
        "lddt_ca_hard < 0.60") or {}
    nll_regions = get_path(cal, "pairwise_nll", "regions") or {}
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
        "retained_tm_80": get_path(
            sel_prot, "value_at_coverage", "80%"),
        "protein_aurc_lddt": get_path(
            cal, "selective_protein", "1 - lddt_ca_hard_mean",
            "global_epistemic", "aurc"),
        "protein_e_aurc_lddt": get_path(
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


def analyze_condition(ref: ConditionRef, path: Path) -> ConditionAnalysis:
    """Compute every per-condition headline metric from completed artifacts."""
    meta = dict(load_condition(path))
    summary = read_json(
        Path(path) / "calibration_report" / "calibration_summary.json")
    return ConditionAnalysis(
        ref=ref,
        path=path,
        meta=meta,
        summary=summary,
        quality=compute_quality(path, meta),
        anova=compute_anova(path, meta),
        collinearity=compute_collinearity(path, meta),
        ranking=compute_ranking(path, meta),
        baseline=compute_single_model_baseline(path),
    )


def _parallel_map(
    function: Callable[[Any], Any], items: Sequence[Any]
) -> list[Any]:
    """Map over independent items with bounded thread concurrency."""
    values = list(items)
    workers = min(int(os.cpu_count() or 1), len(values), 8)
    if workers < 2:
        return [function(item) for item in values]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, values))


def load_study_conditions(
    study_root: Path, refs: Sequence[ConditionRef]
) -> list[ConditionAnalysis]:
    """Analyze the requested conditions, ordered by sampler then ``tau``."""
    available = discover_condition_dirs(study_root)
    pairs = [
        (ref, resolve_condition_dir(available, ref)) for ref in refs
    ]
    analyses = _parallel_map(
        lambda pair: analyze_condition(pair[0], pair[1]), pairs)
    return sorted(
        analyses,
        key=lambda item: _condition_sort_key(
            {"sampler": item.ref.sampler, "tau": item.ref.tau}),
    )


# ---------------------------------------------------------------------------
# Resumable study-condition runner (compute orchestration)
# ---------------------------------------------------------------------------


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


def validate_prerequisites(manifest: Path | str | None) -> dict[str, Any]:
    """Validate the ensemble manifest and its trained member checkpoints."""
    if manifest is None:
        raise ValueError("run mode requires --manifest")
    manifest_path = Path(manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing ensemble manifest: {manifest_path}")
    from .ensemble import resolve_manifest_checkpoints

    checkpoints, snapshot, config_hash = resolve_manifest_checkpoints(
        manifest_path)
    return {
        "manifest": str(manifest_path),
        "n_members": len(checkpoints),
        "checkpoints": [str(path) for path in checkpoints],
        "config_snapshot": str(snapshot),
        "config_hash": str(config_hash),
    }


def condition_is_ready(
    run_dir: Path,
    ref: ConditionRef,
    *,
    M: int,
    K: int,
    N: int | None = None,
    steps: int | None,
    split: str | None = None,
) -> bool:
    """True when a completed condition matches the requested metadata."""
    ens_path = _ensemble_summary_path(run_dir)
    cal_path = run_dir / "calibration_report" / "calibration_summary.json"
    if ens_path is None or not cal_path.is_file():
        return False
    ens = read_json(ens_path)
    cal = read_json(cal_path)
    try:
        if int(ens.get("M", -1)) != int(M):
            return False
        if int(ens.get("K", -1)) != int(K):
            return False
        if N is not None and int(ens.get("N", -1)) != int(N):
            return False
        if str(ens.get("sampler", "")).lower() != ref.sampler:
            return False
        tau_value = float(ens.get("tau"))
        if not math.isclose(tau_value, ref.tau, abs_tol=1e-9):
            return False
        if steps is not None and int(ens.get("steps", -1)) != int(steps):
            return False
        if split is not None:
            if str(ens.get("split") or "").lower() != str(split).lower():
                return False
        if int(cal.get("M", -1)) != int(M):
            return False
        if int(cal.get("K", -1)) != int(K):
            return False
        if N is not None and int(cal.get("N", -1)) != int(N):
            return False
    except (TypeError, ValueError):
        return False
    return True


def execute_condition(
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
        "--seed", str(int(params.get("seed", 42))),
        "--out-dir", str(run_dir),
        "--sampler", sampler,
        "--tau", str(tau),
    ]
    max_proteins = params.get("max_proteins")
    if max_proteins is not None:
        ens_cmd.extend(["--max-proteins", str(int(max_proteins))])
    split = params.get("split")
    if split:
        ens_cmd.extend(["--split", str(split)])
    steps = params.get("steps")
    if steps is not None:
        ens_cmd.extend(["--steps", str(int(steps))])
    subprocess.run(ens_cmd, check=True, cwd=str(repo_root), env=env)
    cal_cmd = [
        sys.executable, "-m", "foldit.calibration",
        "--ensemble-dir", str(run_dir),
        "--out-dir", str(run_dir / "calibration_report"),
        "--estimator", "unbiased",
        "--cutoff", str(float(params.get("cutoff", 15.0))),
        "--n-boot", str(int(params.get("n_boot", 500))),
        "--m-ablation", str(int(params.get("m_ablation", 10))),
        "--seed", str(int(params.get("seed", 42))),
        "--manifest", str(manifest),
    ]
    subprocess.run(cal_cmd, check=True, cwd=str(repo_root), env=env)


def conditions_for_taus(taus: Sequence[float]) -> list[str]:
    """Build canonical ``sde:<tau>`` condition specs from temperatures."""
    cleaned: list[str] = []
    for tau in taus:
        value = float(tau)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Invalid SDE temperature: {tau}")
        cleaned.append(f"sde:{value:g}")
    if not cleaned:
        raise ValueError("Provide at least one SDE temperature")
    return cleaned


def run_study_conditions(
    *,
    manifest: Path | str | None,
    study_root: Path | str,
    out_dir: Path | str,
    conditions: Sequence[str] = STUDY_CONDITIONS,
    num_samples: int = 25,
    max_proteins: int | None = None,
    steps: int | None = 200,
    split: str | None = None,
    seed: int = 42,
    cutoff: float = 15.0,
    n_boot: int = 500,
    m_ablation: int = 10,
    force: bool = False,
    execute: Callable[
        [Path | str | None, Path, str, float, Mapping[str, Any]], None
    ] | None = None,
) -> dict[str, Any]:
    """Resumable ``run`` mode: reuse or execute conditions, write manifest."""
    study_root = Path(study_root)
    out_dir = Path(out_dir)
    study_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    prerequisites = validate_prerequisites(manifest)
    n_members = int(prerequisites["n_members"])
    executor = execute or execute_condition
    params: dict[str, Any] = {
        "manifest": str(manifest) if manifest is not None else None,
        "num_samples": int(num_samples),
        "max_proteins": (
            int(max_proteins) if max_proteins is not None else None),
        "steps": int(steps) if steps is not None else None,
        "split": str(split) if split is not None else None,
        "seed": int(seed),
        "cutoff": float(cutoff),
        "n_boot": int(n_boot),
        "m_ablation": int(m_ablation),
        "force": bool(force),
    }
    started_at = utcnow()
    refs = sorted(
        (parse_condition_ref(spec) for spec in conditions),
        key=lambda ref: _condition_sort_key(
            {"sampler": ref.sampler, "tau": ref.tau}),
    )
    records: list[dict[str, Any]] = []
    available = discover_condition_dirs(study_root)
    for ref in refs:
        existing = available.get(ref.key())
        run_dir = (
            existing
            if existing is not None
            else study_root / canonical_run_name(ref.sampler, ref.tau)
        )
        ready = condition_is_ready(
            run_dir, ref, M=n_members, K=num_samples, N=max_proteins,
            steps=steps, split=split)
        record: dict[str, Any] = {
            "condition": ref.condition,
            "run": ref.run_name,
            "sampler": ref.sampler,
            "tau": ref.tau,
            "run_dir": str(run_dir),
            "started_at": utcnow(),
        }
        if ready and not force:
            record["status"] = "reused"
            record["finished_at"] = utcnow()
            print(f"[STUDY:run] REUSE {ref.run_name} (completed artifacts)")
        else:
            print(
                f"[STUDY:run] RUN {ref.run_name} "
                f"(sampler={ref.sampler}, tau={ref.tau:g})")
            executor(manifest, run_dir, ref.sampler, ref.tau, params)
            if not condition_is_ready(
                run_dir, ref, M=n_members, K=num_samples, N=max_proteins,
                steps=steps, split=split,
            ):
                raise RuntimeError(
                    f"Condition did not produce matching artifacts: "
                    f"{run_dir}")
            record["status"] = "ran"
            record["finished_at"] = utcnow()
            print(f"[STUDY:run] DONE {ref.run_name}")
        records.append(record)
    git_info = _git_commit_info()
    manifest_doc: dict[str, Any] = {
        "format": "foldit-study-report-run-manifest-v1",
        "created_at": started_at,
        "finished_at": utcnow(),
        "git_commit": git_info.get("commit"),
        "git_branch": git_info.get("branch"),
        "python": sys.version.split()[0],
        "args": params,
        "prerequisites": prerequisites,
        "conditions": records,
    }
    manifest_path = out_dir / "study_manifest.json"
    write_json(manifest_path, manifest_doc)
    print(f"[STUDY:run] wrote {manifest_path}")
    return manifest_doc


# ---------------------------------------------------------------------------
# Length-extrapolation diagnostic (valid monomer length boundary)
# ---------------------------------------------------------------------------

LENGTH_EXTRAP_BINS: tuple[tuple[int, int], ...] = (
    (30, 128),
    (129, 192),
    (193, 256),
    (257, 384),
    (385, 512),
)
LENGTH_EXTRAP_OVERFLOW_BIN: tuple[int, int] = (513, 10**9)
LENGTH_EXTRAP_DEFAULT_MAX_LEN = 512
LENGTH_EXTRAP_DEFAULT_NUM_SAMPLES = 5
LENGTH_EXTRAP_DEFAULT_TAU = 1.0
LENGTH_EXTRAP_DEFAULT_ETA = 0.05
LENGTH_EXTRAP_DEFAULT_STEPS = 200
LENGTH_EXTRAP_DEFAULT_SEED = 42
LENGTH_EXTRAP_VIEWS: tuple[str, ...] = (
    "unique_sequences", "all_chains")
_LENGTH_EXTRAP_CSV_FIELDS: tuple[str, ...] = (
    "view", "bin", "n", "median_len", "solved_rate",
    "tm_medoid_mean", "tm_medoid_median", "tm_k1_mean",
    "tm_oracle_mean", "hard_lddt_mean", "hard_lddt_median",
    "rmsd_median", "pairwise_rmsd_mean", "rmsf_mean",
)


def length_extrap_bin_label(lo: int, hi: int) -> str:
    if hi >= 10**9:
        return f">{lo - 1}"
    return f"{lo}-{hi}"


def _finite_vector(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def _finite_mean(values: Any) -> float:
    arr = _finite_vector(values)
    return float(arr.mean()) if arr.size else float("nan")


def _finite_median(values: Any) -> float:
    arr = _finite_vector(values)
    return float(np.median(arr)) if arr.size else float("nan")


def _length_extrap_sidecar(
    parsed_dir: Path, split: str
) -> tuple[dict[tuple[str, str], Mapping[str, Any]], Mapping[str, Any]]:
    meta = read_json(parsed_dir / f"{split}_meta.json")
    lookup = {
        (str(rec["file"]), str(rec["chain"])): rec
        for rec in meta.get("records") or []
    }
    return lookup, meta


def _store_max_len_cap(meta: Mapping[str, Any]) -> int | None:
    value = meta.get("store_max_len")
    try:
        if value is not None:
            return int(value)
    except (TypeError, ValueError):
        pass
    usable = [
        int(rec["length"])
        for rec in meta.get("records") or []
        if rec.get("offset") is not None
    ]
    return max(usable) if usable else None


def _length_extrap_per_protein(
    *,
    coords: np.ndarray,
    valid: np.ndarray,
    true: np.ndarray,
    lddt_hard: np.ndarray,
    rmsf: np.ndarray,
    tm: np.ndarray,
    medoid: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, np.ndarray]:
    n_total, k_total = tm.shape
    out = {
        key: np.full(n_total, np.nan, dtype=np.float64)
        for key in (
            "tm_medoid", "tm_k1", "tm_oracle", "hard_lddt",
            "rmsd_medoid", "rmsf_mean", "pairwise_rmsd_mean",
        )
    }
    for idx in range(n_total):
        length = int(lengths[idx])
        mask = np.asarray(valid[idx, :length], dtype=bool)
        if not mask.any():
            continue
        truth = np.asarray(
            true[idx, :length][mask], dtype=np.float32)
        tm_row = np.asarray(tm[idx], dtype=np.float64)
        med = int(np.clip(medoid[idx], 0, k_total - 1))
        samples = np.asarray(
            coords[idx, :, :length][:, mask], dtype=np.float32)
        out["tm_medoid"][idx] = tm_row[med]
        out["tm_k1"][idx] = tm_row[0]
        out["tm_oracle"][idx] = float(np.nanmax(tm_row))
        hard = np.asarray(
            lddt_hard[idx, :, :length][:, mask], dtype=np.float64)
        out["hard_lddt"][idx] = _finite_mean(hard[med])
        aligned = kabsch_align(truth, samples[med])
        out["rmsd_medoid"][idx] = rmsd_after_alignment(aligned, truth)
        out["rmsf_mean"][idx] = _finite_mean(rmsf[idx, :length][mask])
        pair = []
        for i in range(k_total):
            for j in range(i + 1, k_total):
                aligned_pair = kabsch_align(samples[i], samples[j])
                pair.append(
                    rmsd_after_alignment(aligned_pair, samples[i]))
        out["pairwise_rmsd_mean"][idx] = (
            float(np.mean(pair)) if pair else float("nan"))
    return out


def _length_extrap_bin_summary(
    label: str,
    indices: np.ndarray,
    lengths: np.ndarray,
    metrics: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=np.int64)
    tm_med = metrics["tm_medoid"][idx]
    solved = (
        float(np.mean(tm_med >= 0.5)) if idx.size else float("nan"))
    return {
        "bin": label,
        "n": int(idx.size),
        "median_len": float(np.median(lengths[idx])),
        "solved_rate": solved,
        "tm_medoid_mean": _finite_mean(tm_med),
        "tm_medoid_median": _finite_median(tm_med),
        "tm_k1_mean": _finite_mean(metrics["tm_k1"][idx]),
        "tm_oracle_mean": _finite_mean(metrics["tm_oracle"][idx]),
        "hard_lddt_mean": _finite_mean(metrics["hard_lddt"][idx]),
        "hard_lddt_median": _finite_median(metrics["hard_lddt"][idx]),
        "rmsd_median": _finite_median(metrics["rmsd_medoid"][idx]),
        "pairwise_rmsd_mean": _finite_mean(
            metrics["pairwise_rmsd_mean"][idx]),
        "rmsf_mean": _finite_mean(metrics["rmsf_mean"][idx]),
    }


def _length_extrap_global(
    lengths: np.ndarray,
    metrics: Mapping[str, np.ndarray],
    indices: np.ndarray,
) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=np.int64)
    len_v = np.asarray(lengths[idx], dtype=np.float64)
    return {
        "n": int(idx.size),
        "tm_medoid_mean": _finite_mean(metrics["tm_medoid"][idx]),
        "hard_lddt_mean": _finite_mean(metrics["hard_lddt"][idx]),
        "rmsd_mean": _finite_mean(metrics["rmsd_medoid"][idx]),
        "rho_length_tm_medoid": float(
            spearman(len_v, metrics["tm_medoid"][idx])),
        "rho_length_hard_lddt": float(
            spearman(len_v, metrics["hard_lddt"][idx])),
        "rho_length_rmsd": float(
            spearman(len_v, metrics["rmsd_medoid"][idx])),
    }


def _length_extrap_view(
    *,
    view: str,
    indices: np.ndarray,
    lengths: np.ndarray,
    metrics: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    idx = np.asarray(indices, dtype=np.int64)
    bins: list[dict[str, Any]] = []
    for lo, hi in LENGTH_EXTRAP_BINS:
        mask = (lengths[idx] >= lo) & (lengths[idx] <= hi)
        if not mask.any():
            continue
        bins.append(_length_extrap_bin_summary(
            length_extrap_bin_label(lo, hi), idx[mask], lengths, metrics))
    lo_ov, hi_ov = LENGTH_EXTRAP_OVERFLOW_BIN
    overflow = idx[lengths[idx] >= lo_ov]
    if overflow.size:
        bins.append(_length_extrap_bin_summary(
            length_extrap_bin_label(lo_ov, hi_ov), overflow,
            lengths, metrics))
    return {
        "view": view,
        "n": int(idx.size),
        "bins": bins,
        "global": _length_extrap_global(lengths, metrics, idx),
    }


def _unique_sequence_groups(seqs: Sequence[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for idx, seq in enumerate(seqs):
        groups.setdefault(str(seq), []).append(idx)
    return groups


def _length_extrap_representatives(
    records: Sequence[Mapping[str, Any]],
    *,
    parsed_dir: Path,
    split: str,
    ids: np.ndarray,
    chains: np.ndarray,
) -> np.ndarray:
    """Evaluation indices of exact-sequence medoid representatives."""
    from .data import deduplicate_records_by_sequence

    selected = deduplicate_records_by_sequence(
        records, parsed_dir, split=split)
    index_by_key = {
        (str(pid), str(chain)): idx
        for idx, (pid, chain) in enumerate(zip(ids, chains, strict=True))
    }
    reps: list[int] = []
    for rec in selected:
        key = (str(rec["file"]), str(rec.get("chain", "")))
        idx = index_by_key.get(key)
        if idx is not None:
            reps.append(int(idx))
    return np.asarray(sorted(reps), dtype=np.int64)


def _length_extrap_per_sequence_mean(
    *,
    groups: Mapping[str, list[int]],
    lengths: np.ndarray,
    metrics: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    rows: list[dict[str, float]] = []
    for members in groups.values():
        idx = np.asarray(members, dtype=np.int64)
        tm_med = metrics["tm_medoid"][idx]
        rows.append({
            "length": float(lengths[idx[0]]),
            "tm_medoid": _finite_mean(tm_med),
            "hard_lddt": _finite_mean(metrics["hard_lddt"][idx]),
            "solved": (
                float(np.mean(tm_med >= 0.5))
                if idx.size else float("nan")),
        })
    bins: list[dict[str, Any]] = []
    specs = list(LENGTH_EXTRAP_BINS) + [LENGTH_EXTRAP_OVERFLOW_BIN]
    for lo, hi in specs:
        selected = [
            row for row in rows if lo <= row["length"] <= hi
        ]
        if not selected:
            continue
        bins.append({
            "bin": length_extrap_bin_label(lo, hi),
            "n_sequences": len(selected),
            "tm_medoid_mean": _finite_mean(
                [row["tm_medoid"] for row in selected]),
            "hard_lddt_mean": _finite_mean(
                [row["hard_lddt"] for row in selected]),
            "solved_rate": _finite_mean(
                [row["solved"] for row in selected]),
        })
    return {"bins": bins}


def _length_extrap_sequences(
    *,
    parsed_dir: Path,
    split: str,
    ids: np.ndarray,
    chains: np.ndarray,
) -> tuple[list[str], Mapping[str, Any], list[Mapping[str, Any]]]:
    lookup, meta = _length_extrap_sidecar(parsed_dir, split)
    seqs: list[str] = []
    records: list[Mapping[str, Any]] = []
    missing: list[tuple[str, str]] = []
    for pid, chain in zip(ids, chains, strict=True):
        rec = lookup.get((str(pid), str(chain)))
        if rec is None:
            missing.append((str(pid), str(chain)))
            continue
        seqs.append(str(rec.get("seq") or ""))
        records.append(rec)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} evaluated chains in "
            f"{parsed_dir}/{split}_meta.json: {missing[:3]!r}")
    return seqs, meta, records


def analyze_length_extrapolation(
    *,
    eval_dir: Path | str,
    parsed_dir: Path | str,
    split: str,
    out_dir: Path | str,
    max_len: int = LENGTH_EXTRAP_DEFAULT_MAX_LEN,
    num_samples: int | None = None,
    tau: float | None = None,
    eta: float | None = None,
    steps: int | None = None,
    seed: int | None = None,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    eval_path = Path(eval_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    samples_path = eval_path / "samples.npz"
    if not samples_path.is_file():
        raise FileNotFoundError(f"Missing samples archive: {samples_path}")
    summary_path = eval_path / "summary.json"
    eval_summary = (
        read_json(summary_path) if summary_path.is_file() else {})
    with np.load(samples_path, allow_pickle=False) as data:
        files = set(data.files)
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid = np.asarray(data["valid"], dtype=np.float32) > 0
        true = np.asarray(data["true"], dtype=np.float32)
        lddt_hard = np.asarray(data["lddt_hard"], dtype=np.float32)
        rmsf = np.asarray(data["rmsf"], dtype=np.float32)
        tm = np.asarray(data["tm_vs_true"], dtype=np.float64)
        medoid = np.asarray(data["medoid"], dtype=np.int64).reshape(-1)
        ids = np.asarray(data["ids"]).astype(str).reshape(-1)
        chains = np.asarray(data["chains"]).astype(str).reshape(-1)
        lengths = np.asarray(data["lengths"], dtype=np.int64).reshape(-1)
        sample_ckpt = (
            str(data["checkpoint"]) if "checkpoint" in files else "")
        sample_seed = int(data["seed"]) if "seed" in files else None
    if not (ids.size == chains.size == lengths.size == tm.shape[0]):
        raise ValueError("Inconsistent samples.npz metadata dimensions")
    parsed_root = Path(parsed_dir)
    seqs, meta, eval_records = _length_extrap_sequences(
        parsed_dir=parsed_root, split=split, ids=ids, chains=chains)
    metrics = _length_extrap_per_protein(
        coords=coords, valid=valid, true=true, lddt_hard=lddt_hard,
        rmsf=rmsf, tm=tm, medoid=medoid, lengths=lengths)
    groups = _unique_sequence_groups(seqs)
    all_idx = np.arange(lengths.size, dtype=np.int64)
    unique_idx = _length_extrap_representatives(
        eval_records, parsed_dir=parsed_root, split=split,
        ids=ids, chains=chains)
    views = {
        "unique_sequences": _length_extrap_view(
            view="unique_sequences", indices=unique_idx,
            lengths=lengths, metrics=metrics),
        "all_chains": _length_extrap_view(
            view="all_chains", indices=all_idx,
            lengths=lengths, metrics=metrics),
    }
    k_value = int(eval_summary.get("K") or num_samples or tm.shape[1])
    tau_value = float(eval_summary.get(
        "tau", tau if tau is not None else LENGTH_EXTRAP_DEFAULT_TAU))
    eta_value = float(eval_summary.get(
        "eta", eta if eta is not None else LENGTH_EXTRAP_DEFAULT_ETA))
    steps_value = int(eval_summary.get(
        "steps", steps if steps is not None
        else LENGTH_EXTRAP_DEFAULT_STEPS))
    seed_value = eval_summary.get(
        "seed", seed if seed is not None else sample_seed)
    seed_value = (
        int(seed_value) if seed_value is not None
        else LENGTH_EXTRAP_DEFAULT_SEED)
    checkpoint_value = str(
        eval_summary.get("checkpoint") or sample_ckpt or checkpoint or "")
    doc: dict[str, Any] = {
        "format": "foldit-length-extrapolation-v1",
        "created_at": utcnow(),
        "split": str(split),
        "checkpoint": checkpoint_value,
        "max_len": int(max_len),
        "store_max_len_cap": _store_max_len_cap(meta),
        "num_samples": k_value,
        "tau": tau_value,
        "eta": eta_value,
        "steps": steps_value,
        "seed": seed_value,
        "n_all_chains": int(lengths.size),
        "n_unique_sequences": int(unique_idx.size),
        "eval_dir": str(eval_path),
        "observed_max_len": int(lengths.max()) if lengths.size else None,
        "views": views,
        "per_sequence_mean": _length_extrap_per_sequence_mean(
            groups=groups, lengths=lengths, metrics=metrics),
    }
    write_json(out_path / "length_stratified_summary.json", doc)
    _write_length_extrap_csv(
        out_path / "length_stratified_summary.csv", views)
    return doc


def _write_length_extrap_csv(
    path: Path, views: Mapping[str, Mapping[str, Any]]
) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(_LENGTH_EXTRAP_CSV_FIELDS))
        writer.writeheader()
        for view_name in LENGTH_EXTRAP_VIEWS:
            view = views.get(view_name) or {}
            for row in view.get("bins") or []:
                out_row = {
                    "view": view_name,
                    **{
                        key: row.get(key)
                        for key in _LENGTH_EXTRAP_CSV_FIELDS
                        if key != "view"
                    },
                }
                writer.writerow(out_row)


def _run_subprocess(cmd: Sequence[str], repo_root: Path) -> None:
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("TMPDIR", "/dev/shm/foldit_tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, cwd=str(repo_root), env=env)


def run_length_extrapolation(
    *,
    config: Path | str,
    checkpoint: Path | str | None,
    out_dir: Path | str,
    split: str = "valid",
    max_len: int = LENGTH_EXTRAP_DEFAULT_MAX_LEN,
    num_samples: int = LENGTH_EXTRAP_DEFAULT_NUM_SAMPLES,
    tau: float = LENGTH_EXTRAP_DEFAULT_TAU,
    eta: float = LENGTH_EXTRAP_DEFAULT_ETA,
    steps: int = LENGTH_EXTRAP_DEFAULT_STEPS,
    seed: int = LENGTH_EXTRAP_DEFAULT_SEED,
    analyze_only: bool = False,
    eval_dir: Path | str | None = None,
) -> dict[str, Any]:
    from .config import load_config, save_config

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config)
    eval_path = (
        Path(eval_dir) if eval_dir is not None
        else out_path / f"eval_k{int(num_samples)}_tau{float(tau):g}"
    )
    if not analyze_only:
        if checkpoint is None:
            raise ValueError("--checkpoint is required for full mode")
        cfg.data.val_max_len = int(max_len)
        cfg.data.val_crop_len = 0
        cfg.evaluation.max_proteins = None
        cfg.evaluation.split = str(split)
        cfg.evaluation.save_samples = True
        cfg.evaluation.sampler = "sde"
        cfg.evaluation.num_samples = int(num_samples)
        cfg.evaluation.tau = float(tau)
        cfg.cache.dir = str(
            out_path / f"esm_cache_{split}_len{int(max_len)}")
        cfg_path = out_path / "eval_len_extrap.yaml"
        save_config(cfg, cfg_path)
        repo_root = Path(__file__).resolve().parent.parent
        _run_subprocess([
            sys.executable, "-m", "foldit.cache",
            "--config", str(cfg_path), "--split", str(split),
        ], repo_root)
        _run_subprocess([
            sys.executable, "-m", "foldit.evaluate",
            "--config", str(cfg_path),
            "--checkpoint", str(checkpoint),
            "--split", str(split),
            # Full mode evaluates every chain so the ``all_chains`` view is
            # complete; ``--analyze-only`` re-derives the medoid-deduplicated
            # ``unique_sequences`` view from the saved archive.
            "--no-deduplicate",
            "--num-samples", str(int(num_samples)),
            "--sampler", "sde",
            "--tau", str(float(tau)),
            "--eta", str(float(eta)),
            "--steps", str(int(steps)),
            "--seed", str(int(seed)),
            "--save-samples",
            "--out-dir", str(eval_path),
        ], repo_root)
    return analyze_length_extrapolation(
        eval_dir=eval_path,
        parsed_dir=Path(cfg.data.parsed_dir),
        split=str(split),
        out_dir=out_path,
        max_len=int(max_len),
        num_samples=int(num_samples),
        tau=float(tau),
        eta=float(eta),
        steps=int(steps),
        seed=int(seed),
        checkpoint=None if checkpoint is None else str(checkpoint),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser(
        "run", help="Execute or reuse SDE temperature conditions")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--study-root", type=Path, required=True)
    run_p.add_argument("--out-dir", type=Path, default=None)
    run_p.add_argument("--split", default="valid")
    run_p.add_argument(
        "--taus", type=float, nargs="+",
        default=list(SDE_TEMPERATURES))
    run_p.add_argument("--num-samples", type=int, default=25)
    run_p.add_argument("--max-proteins", type=int, default=None)
    run_p.add_argument("--steps", type=int, default=200)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--cutoff", type=float, default=15.0)
    run_p.add_argument("--n-boot", type=int, default=500)
    run_p.add_argument("--m-ablation", type=int, default=10)
    run_p.add_argument("--force", action="store_true")
    le_p = sub.add_parser(
        "length-extrap",
        help="Length-extrapolation diagnostic on valid monomers")
    le_p.add_argument("--config", type=Path, required=True)
    le_p.add_argument("--checkpoint", type=Path, required=True)
    le_p.add_argument("--out-dir", type=Path, required=True)
    le_p.add_argument("--split", default="valid")
    le_p.add_argument(
        "--max-len", type=int, default=LENGTH_EXTRAP_DEFAULT_MAX_LEN)
    le_p.add_argument(
        "--num-samples", type=int,
        default=LENGTH_EXTRAP_DEFAULT_NUM_SAMPLES)
    le_p.add_argument(
        "--tau", type=float, default=LENGTH_EXTRAP_DEFAULT_TAU)
    le_p.add_argument(
        "--eta", type=float, default=LENGTH_EXTRAP_DEFAULT_ETA)
    le_p.add_argument(
        "--steps", type=int, default=LENGTH_EXTRAP_DEFAULT_STEPS)
    le_p.add_argument(
        "--seed", type=int, default=LENGTH_EXTRAP_DEFAULT_SEED)
    le_p.add_argument("--analyze-only", action="store_true")
    le_p.add_argument("--eval-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(
        list(argv) if argv is not None else None)
    if args.command == "length-extrap":
        summary = run_length_extrapolation(
            config=args.config,
            checkpoint=args.checkpoint,
            out_dir=args.out_dir,
            split=args.split,
            max_len=args.max_len,
            num_samples=args.num_samples,
            tau=args.tau,
            eta=args.eta,
            steps=args.steps,
            seed=args.seed,
            analyze_only=args.analyze_only,
            eval_dir=args.eval_dir,
        )
        print(
            "[STUDY:length-extrap] wrote length_stratified_summary"
            f".{{json,csv}} to {args.out_dir} "
            f"({summary['n_all_chains']} chains / "
            f"{summary['n_unique_sequences']} unique sequences)")
        return
    conditions = conditions_for_taus(args.taus)
    out_dir = Path(args.out_dir) if args.out_dir is not None else args.study_root
    run_study_conditions(
        manifest=args.manifest,
        study_root=args.study_root,
        out_dir=out_dir,
        conditions=conditions,
        num_samples=args.num_samples,
        max_proteins=args.max_proteins,
        steps=args.steps,
        split=args.split,
        seed=args.seed,
        cutoff=args.cutoff,
        n_boot=args.n_boot,
        m_ablation=args.m_ablation,
        force=args.force,
    )


if __name__ == "__main__":
    main()
