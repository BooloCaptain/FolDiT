"""Pure-compute analysis for the SDE temperature study (JSON/CSV/NPZ only).

This module belongs to the compute layer: it never imports Plotly or any
HTML helper.  It loads completed per-condition ``ensemble_summary.json``
and ``calibration_report/calibration_summary.json`` artifacts, derives the
metrics used by the paper tables/figures, and optionally runs the
resumable condition-evaluation runner.
"""

from __future__ import annotations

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

from .calibration import _make_subsets
from .metrics import spearman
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
    0.01, 0.1, 0.3, 0.7, 1.0, 1.5, 2.0, 3.0,
)
STUDY_CONDITIONS: tuple[str, ...] = tuple(
    f"sde:{tau:g}" for tau in SDE_TEMPERATURES
)
DEFAULT_COLD_REF = "sde:0.01"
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
    def is_ode(self) -> bool:
        return self.sampler == "ode"

    @property
    def tau_label(self) -> str:
        return "ODE" if self.is_ode else f"{self.tau:g}"

    @property
    def label(self) -> str:
        return "ODE (τ = 0)" if self.is_ode else f"SDE τ = {self.tau:g}"

    def key(self) -> tuple[str, float]:
        return (self.sampler, round(float(self.tau), 6))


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
    if sampler not in ("ode", "sde"):
        raise ValueError(f"Unknown sampler in condition {text!r}")
    tau = float(tau_text)
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"Invalid temperature in condition {text!r}")
    return ConditionRef(sampler=sampler, tau_text=tau_text, tau=tau)


def parse_condition_spec(spec: str) -> tuple[str, str, float]:
    """Parse ``sampler:tau`` into ``(sampler, tau_text, tau)``."""
    ref = parse_condition_ref(spec)
    return ref.sampler, ref.tau_text, ref.tau


def _condition_sort_key(cond: Mapping[str, Any]) -> tuple[int, float]:
    if str(cond.get("sampler", "")).lower() == "ode":
        return (0, 0.0)
    return (1, number(cond.get("tau"), 0.0))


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
                path for path in run_path.iterdir()
                if _is_condition_dir(path)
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
        if sampler not in ("ode", "sde") or tau_value is None:
            sampler, tau_value = _infer_sampler_tau(path)
        key = (sampler, round(float(tau_value), 6))
        found.setdefault(key, path)
    return found


def resolve_condition_dir(
    available: Mapping[tuple[str, float], Path], ref: ConditionRef
) -> Path:
    key = ref.key()
    if key in available:
        return available[key]
    if ref.run_name in {path.name for path in available.values()}:
        return next(
            path for path in available.values() if path.name == ref.run_name)
    raise FileNotFoundError(
        f"Missing completed condition directory for {ref.condition} "
        f"under {ref.run_name!r}")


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
    ens_path = _ensemble_summary_path(Path(path))
    ens_meta = read_json(ens_path) if ens_path is not None else {}
    meta["split"] = str(ens_meta.get("split") or "valid")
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
    wi = np.divide(1.0, ci, out=np.zeros_like(ci), where=ci > 0)
    wj = np.divide(1.0, cj, out=np.zeros_like(cj), where=cj > 0)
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
    """Finite-K subsampling curves for plug-in vs unbiased epistemic var."""
    run_dir = Path(run_dir)
    model_dirs = sorted(
        path for path in run_dir.glob("model_*")
        if path.is_dir() and (path / "samples.npz").is_file()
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
                nanmean(accum[k_s][r][mean_key])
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
    N: int,
    steps: int | None,
) -> bool:
    """True when a completed condition matches ``(M, K, N, sampler, tau)``."""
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
        if int(ens.get("N", -1)) != int(N):
            return False
        if str(ens.get("sampler", "")).lower() != ref.sampler:
            return False
        tau_value = float(ens.get("tau"))
        if not math.isclose(tau_value, ref.tau, abs_tol=1e-9):
            return False
        if steps is not None and int(ens.get("steps", -1)) != int(steps):
            return False
        if int(cal.get("M", -1)) != int(M):
            return False
        if int(cal.get("K", -1)) != int(K):
            return False
        if int(cal.get("N", -1)) != int(N):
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
        "--max-proteins", str(int(params.get("max_proteins", 174))),
        "--seed", str(int(params.get("seed", 42))),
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
        "--seed", str(int(params.get("seed", 42))),
        "--manifest", str(manifest),
    ]
    subprocess.run(cal_cmd, check=True, cwd=str(repo_root), env=env)


def run_study_conditions(
    *,
    manifest: Path | str | None,
    study_root: Path | str,
    out_dir: Path | str,
    conditions: Sequence[str] = STUDY_CONDITIONS,
    num_samples: int = 25,
    max_proteins: int = 174,
    steps: int | None = 200,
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
        "max_proteins": int(max_proteins),
        "steps": int(steps) if steps is not None else None,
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
    for ref in refs:
        run_dir = study_root / ref.run_name
        ready = condition_is_ready(
            run_dir, ref, M=n_members, K=num_samples, N=max_proteins,
            steps=steps)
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
                steps=steps,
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
