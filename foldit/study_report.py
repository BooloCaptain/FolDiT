"""Reproducible SSY317 study report: headline findings and data bundle.

Two CLI modes share one report builder:

* ``run``    - prerequisite-checked, resumable execution of the
               sampling-temperature conditions on the GPU plus the CPU
               failure autopsy.  Reuses completed ``K=25`` condition
               directories untouched unless ``--force`` is passed, writes
               ``study_manifest.json`` and then builds the report.
* ``report`` - pure-CPU regeneration of ``study_report.html``,
               ``study_summary.json`` and ``study_summary.csv`` from the
               completed per-condition artifacts (zero GPU work).

Headline findings are rendered by self-contained :class:`ReportSection`
builders so upcoming analyses (distribution shift & flexibility, four-way UQ
baselines, held-out ``test`` evaluation) register their own section without
touching the page shell.  Only ``valid``-split artifacts are ever read; the
``test`` split is never touched.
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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import risk_coverage_curve, spearman
from .reporting import (
    _decorate_text,
    _file_size_text,
    _fmt,
    _log_positive_mask,
    _used_definition_groups,
    render_details,
    render_glossary,
    render_html_page,
    render_raw_data_card,
    render_section,
    render_summary_table,
    resolve_plotlyjs,
)
from .tau_sweep import (
    _condition_sort_key,
    _ensemble_summary_path,
    _execute_condition,
    _get,
    _infer_sampler_tau,
    _is_condition_dir,
    _num,
    _read_cal_rows,
    _read_json,
    compute_anova,
    compute_collinearity,
    compute_finite_k_bias,
    compute_quality,
    compute_ranking,
    compute_single_model_baseline,
    load_condition,
)

# ---------------------------------------------------------------------------
# Study definition
# ---------------------------------------------------------------------------

STUDY_CONDITIONS: tuple[str, ...] = (
    "ode:0.0",
    "sde:0.01",
    "sde:0.1",
    "sde:0.3",
    "sde:0.7",
    "sde:1.0",
    "sde:1.5",
    "sde:2.0",
    "sde:3.0",
)
DEFAULT_COLD_REF = "sde:0.01"

NLL_ENSEMBLE = "ensemble_total_unbiased"
NLL_SINGLE = "single_model_aleatoric"
NLL_HOMOSCEDASTIC = "homoscedastic_baseline"
NLL_MODELS: tuple[str, ...] = (
    NLL_ENSEMBLE,
    NLL_SINGLE,
    NLL_HOMOSCEDASTIC,
)
NLL_SHORT_LABELS = {
    NLL_ENSEMBLE: "Deep Ensemble",
    NLL_SINGLE: "Single-Model",
    NLL_HOMOSCEDASTIC: "Homoscedastic",
}
NLL_COLORS = {
    NLL_ENSEMBLE: "#2b6cb0",
    NLL_SINGLE: "#c0392b",
    NLL_HOMOSCEDASTIC: "#6b7684",
}

LENGTH_BINS: tuple[tuple[int, int], ...] = ((30, 59), (60, 89), (90, 128))
M_ABLATION_SIZES: tuple[int, ...] = (2, 3, 5, 8, 10)
FINITE_K_VALUES: tuple[int, ...] = (2, 5, 10, 25)
FINITE_K_REPEATS = 5

_AUTOPSY_CSV_FIELDS: tuple[str, ...] = (
    "id", "chain", "L", "tm_mean", "hard_lddt", "global_epi", "global_ale",
    "local_epi", "within_chain_rho", "rg", "d_nc", "rg_over_L13", "rank_gap",
)

_STUDY_CSS = (
    "<style>"
    ".study-wide td:first-child, .study-wide th:first-child "
    "{ min-width: 260px; }"
    ".baselines-wide table { font-size: 11.5px; }"
    ".baselines-wide th { white-space: normal; line-height: 1.25; }"
    ".baselines-wide td, .baselines-wide th { padding: 5px 6px; }"
    ".baselines-wide td:first-child { min-width: 118px; }"
    "</style>"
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

    @property
    def short_label(self) -> str:
        return "ODE" if self.is_ode else f"SDE\u00a0τ={self.tau:g}"

    def key(self) -> tuple[str, float]:
        return (self.sampler, round(float(self.tau), 6))


def parse_condition_ref(text: str) -> ConditionRef:
    """Parse ``sampler:tau`` or ``sampler_tauX`` into a :class:`ConditionRef`."""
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
        return _num(self.meta.get("cutoff"), 15.0)

    def nll(self, region: str, model: str, key: str) -> float:
        return _num(_get(self.ranking, "nll", region, model, key))

    def baseline_metric(
        self, section: str, predictor: str, field: str
    ) -> float:
        return _num(_get(
            self.baseline, "aggregate", section, predictor, field, "mean"))


def discover_condition_dirs(study_root: Path) -> dict[tuple[str, float], Path]:
    """Map ``(sampler, tau)`` to completed condition directories."""
    found: dict[tuple[str, float], Path] = {}
    if not study_root.is_dir():
        return found
    for path in sorted(study_root.iterdir()):
        if not _is_condition_dir(path):
            continue
        ens_path = _ensemble_summary_path(path)
        ens = _read_json(ens_path) if ens_path is not None else {}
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
    if ref.run_name in {p.name for p in available.values()}:
        return next(
            p for p in available.values() if p.name == ref.run_name)
    raise FileNotFoundError(
        f"Missing completed condition directory for {ref.condition} "
        f"under {ref.run_name!r}")


def analyze_condition(ref: ConditionRef, path: Path) -> ConditionAnalysis:
    """Compute every per-condition headline metric from completed artifacts."""
    meta = dict(load_condition(path))
    summary = _read_json(
        Path(path) / "calibration_report" / "calibration_summary.json")
    ens_path = _ensemble_summary_path(Path(path))
    ens_meta = _read_json(ens_path) if ens_path is not None else {}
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
    """Map ``function`` over ``items`` with bounded thread concurrency.

    Every item is independent and results are collected in input order, so
    the output is identical to a sequential loop while the artifact I/O
    (many small ``.npz`` reads) overlaps.
    """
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
        key=lambda a: _condition_sort_key(
            {"sampler": a.ref.sampler, "tau": a.ref.tau}),
    )


# ---------------------------------------------------------------------------
# Reproducible CPU failure autopsy
# ---------------------------------------------------------------------------


def _ground_truth(
    run_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str] | None,
           list[str] | None]:
    model_dirs = sorted(
        p for p in run_dir.glob("model_*")
        if p.is_dir() and (p / "samples.npz").is_file()
    )
    if not model_dirs:
        raise ValueError(f"No model_* samples.npz in {run_dir}")
    path = model_dirs[0] / "samples.npz"
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        if "true" not in files:
            raise ValueError(f"Missing ground truth 'true' in {path}")
        true = np.asarray(data["true"], dtype=np.float64)
        valid = np.asarray(data["valid"]) > 0
        ids = [str(x) for x in data["ids"]] if "ids" in files else None
        chains = (
            [str(x) for x in data["chains"]]
            if "chains" in files else None
        )
    return true, valid, ids, chains


def _reference_index(
    ids: Sequence[str] | None, chains: Sequence[str] | None
) -> dict[tuple[str, str], int]:
    if ids is None:
        return {}
    names = list(chains) if chains is not None else [""] * len(ids)
    return {
        (str(pid), str(chain)): idx
        for idx, (pid, chain) in enumerate(zip(ids, names, strict=True))
    }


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


def _nanmedian(values: Any) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.median(finite)) if finite.size else float("nan")


def _nanmean(values: Any) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def _chain_geometry(coords: np.ndarray) -> tuple[float, float]:
    if coords.shape[0] < 1:
        return float("nan"), float("nan")
    centered = coords - coords.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    d_nc = float(np.linalg.norm(coords[0] - coords[-1]))
    return rg, d_nc


def _length_stratification(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    lengths = np.array([r["L"] for r in records], dtype=np.float64)
    tm = np.array([r["tm_mean"] for r in records], dtype=np.float64)
    hard = np.array([r["hard_lddt"] for r in records], dtype=np.float64)
    epi = np.array([r["global_epi"] for r in records], dtype=np.float64)
    local_epi = np.array(
        [r["local_epi"] for r in records], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for lo, hi in LENGTH_BINS:
        mask = (lengths >= lo) & (lengths <= hi)
        n = int(mask.sum())
        rows.append({
            "label": f"{lo}–{hi}",
            "lo": lo,
            "hi": hi,
            "n": n,
            "tm_mean": _nanmean(tm[mask]),
            "hard_lddt_mean": _nanmean(hard[mask]),
            "spearman_epi_vs_tm_err": (
                float(spearman(epi[mask], 1.0 - tm[mask]))
                if n >= 3 else float("nan")),
            "spearman_local_epi_vs_hard_lddt_err": (
                float(spearman(local_epi[mask], 1.0 - hard[mask]))
                if n >= 3 else float("nan")),
        })
    return rows


def compute_failure_autopsy(run_dir: Path | str) -> dict[str, Any]:
    """Deterministic geometry and failure-mode autopsy for one run.

    Uses the calibration per-protein table for prediction/error pairs and
    the ground-truth coordinates for chain compactness (``Rg``, ``d_N–C``,
    ``Rg / L^(1/3)``).  Fully reproducible: no randomness anywhere.
    """
    run_dir = Path(run_dir)
    cal_rows = _read_cal_rows(run_dir / "calibration_report")
    if not cal_rows:
        raise ValueError(f"No calibration rows in {run_dir}")
    true, valid, ids, chains = _ground_truth(run_dir)
    index_map = _reference_index(ids, chains)
    records: list[dict[str, Any]] = []
    for pos, row in enumerate(cal_rows):
        key = (str(row.get("id", "")), str(row.get("chain", "")))
        idx = index_map.get(key, pos)
        if idx >= true.shape[0]:
            idx = pos
        mask = (
            valid[idx] if idx < valid.shape[0]
            else np.zeros(0, dtype=bool))
        coords = (
            true[idx][mask] if bool(mask.any())
            else np.zeros((0, 3), dtype=np.float64))
        rg, d_nc = _chain_geometry(coords)
        try:
            length = int(float(row.get("length", 0.0)))
        except (TypeError, ValueError):
            length = 0
        if length <= 0:
            length = int(mask.sum())
        rg_over = (
            rg / float(np.cbrt(length))
            if np.isfinite(rg) and length > 0 else float("nan"))
        records.append({
            "id": str(row.get("id", "")),
            "chain": str(row.get("chain", "")),
            "L": int(length),
            "tm_mean": _num(row.get("tm_mean")),
            "hard_lddt": _num(row.get("lddt_ca_hard_mean")),
            "global_epi": _num(row.get("global_epistemic_unbiased")),
            "global_ale": _num(row.get("global_aleatoric_unbiased")),
            "local_epi": _num(row.get("local_epistemic_unbiased")),
            "within_chain_rho": _num(
                row.get("within_spearman_epistemic_lddt")),
            "rg": float(rg),
            "d_nc": float(d_nc),
            "rg_over_L13": float(rg_over),
        })
    tm = np.array([r["tm_mean"] for r in records], dtype=np.float64)
    epi = np.array([r["global_epi"] for r in records], dtype=np.float64)
    gap = _rank_ascending(1.0 - tm) - _rank_ascending(epi)
    for rec, gap_value in zip(records, gap, strict=True):
        rec["rank_gap"] = float(gap_value)
    top_idx = sorted(
        range(len(records)),
        key=lambda i: (-gap[i] if np.isfinite(gap[i]) else 0.0,
                       records[i]["id"]),
    )
    top_overconfident = [
        dict(records[i]) for i in top_idx[:5] if np.isfinite(gap[i])]
    rg_norm = np.array(
        [r["rg_over_L13"] for r in records], dtype=np.float64)
    finite_rg = rg_norm[np.isfinite(rg_norm)]
    compactness = (
        float(spearman(rg_norm, 1.0 - tm))
        if int(np.isfinite(rg_norm).sum()) >= 3 else float("nan"))
    return {
        "source_run": run_dir.name,
        "n_proteins": len(records),
        "medians": {
            "n": len(records),
            "median_rg": _nanmedian([r["rg"] for r in records]),
            "median_d_nc": _nanmedian([r["d_nc"] for r in records]),
            "median_rg_over_L13": (
                float(np.median(finite_rg)) if finite_rg.size
                else float("nan")),
            "median_epi": _nanmedian(epi),
            "median_tm": _nanmedian(tm),
            "median_hard_lddt": _nanmedian(
                [r["hard_lddt"] for r in records]),
        },
        "compactness_diagnostic": {
            "spearman_rg_over_L13_vs_tm_err": compactness,
        },
        "length_stratification": _length_stratification(records),
        "top_overconfident_failures": top_overconfident,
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
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(_AUTOPSY_CSV_FIELDS))
        writer.writeheader()
        for rec in autopsy.get("proteins") or []:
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
# Single-model spread curves and M-ablation (CPU, one coords pass)
# ---------------------------------------------------------------------------


def _pairwise_distances(x: np.ndarray) -> np.ndarray:
    """Pairwise Cα distances for ``(K, L, 3)`` coordinates → ``(K, L, L)``."""
    diff = x[:, :, None, :] - x[:, None, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))


def compute_single_model_spread(
    run_dir: Path | str,
    *,
    cutoff: float = 15.0,
    seed: int = 42,
    m_repeats: int = 5,
) -> dict[str, Any]:
    """Single-model spread risk–coverage curves and M-scaling ablation.

    One coordinate pass over the per-model sample archives yields, per
    model and protein, the pairwise-distance mean and within-model
    unbiased variance matrices.  Those give the Single-Model Spread
    risk–coverage curves (protein and residue level) and the M-scaling
    ablation using the same unbiased ANOVA predictor as the calibration
    report.
    """
    run_dir = Path(run_dir)
    model_dirs = sorted(
        p for p in run_dir.glob("model_*")
        if p.is_dir() and (p / "samples.npz").is_file()
    )
    if not model_dirs:
        raise ValueError(f"No model_* samples.npz in {run_dir}")
    coords_list: list[np.ndarray] = []
    lddt_list: list[np.ndarray] = []
    tm_list: list[np.ndarray] = []
    valid_ref: np.ndarray | None = None
    for mdir in model_dirs:
        with np.load(mdir / "samples.npz", allow_pickle=False) as data:
            coords = np.asarray(data["coords"], dtype=np.float32)
            valid = np.asarray(data["valid"]) > 0
            lddt = np.asarray(data["lddt_hard"], dtype=np.float64)
            tm_arr = np.asarray(data["tm_vs_true"], dtype=np.float64)
        if valid_ref is None:
            valid_ref = valid
        coords_list.append(coords)
        lddt_list.append(lddt)
        tm_list.append(tm_arr)
    assert valid_ref is not None
    n_models = len(coords_list)
    n_prot = int(valid_ref.shape[0])
    k_samples = int(coords_list[0].shape[1])
    subsets = _subset_plan(
        n_models, M_ABLATION_SIZES, int(m_repeats), int(seed))
    ablation_epi: dict[tuple[int, int], np.ndarray] = {
        key: np.full(n_prot, np.nan, dtype=np.float64) for key in subsets
    }
    prot_pred = [np.full(n_prot, np.nan) for _ in range(n_models)]
    prot_err = [np.full(n_prot, np.nan) for _ in range(n_models)]
    res_pred: list[list[np.ndarray | None]] = [
        [None] * n_prot for _ in range(n_models)
    ]
    res_err: list[list[np.ndarray | None]] = [
        [None] * n_prot for _ in range(n_models)
    ]
    tm_mean = np.full(n_prot, np.nan, dtype=np.float64)

    def process_protein(i: int) -> None:
        mask = valid_ref[i]
        length = int(mask.sum())
        tm_i = [float(np.nanmean(tm_list[m][i])) for m in range(n_models)]
        tm_mean[i] = float(np.mean(tm_i))
        if length < 2:
            return
        iu, ju = np.triu_indices(length, 1)
        eye = np.eye(length, dtype=bool)
        mu_mats = np.empty((n_models, length, length), dtype=np.float64)
        var_mats = np.empty((n_models, length, length), dtype=np.float64)
        for m in range(n_models):
            x = np.asarray(coords_list[m][i][:, mask], dtype=np.float64)
            dist = _pairwise_distances(x)
            if dist.shape[0] > 1:
                mu_mats[m] = dist.mean(axis=0)
                var_mats[m] = dist.var(axis=0, ddof=1)
            else:
                mu_mats[m] = dist[0]
                var_mats[m] = 0.0
            prot_pred[m][i] = float(var_mats[m][iu, ju].mean())
            prot_err[m][i] = 1.0 - tm_i[m]
            neighbours = (mu_mats[m] <= float(cutoff)) & ~eye
            counts = neighbours.sum(axis=1)
            res_pred[m][i] = np.divide(
                (var_mats[m] * neighbours).sum(axis=1),
                counts,
                out=np.full(length, np.nan, dtype=np.float64),
                where=counts > 0,
            )
            res_err[m][i] = (
                1.0 - lddt_list[m][i].mean(axis=0)[mask])
        for (size, r), subset in subsets.items():
            idx = list(subset)
            mu_s = mu_mats[idx]
            within = var_mats[idx].mean(axis=0)
            between = (
                np.maximum(
                    0.0, mu_s.var(axis=0, ddof=1)
                    - within / float(k_samples))
                if len(idx) > 1 else np.zeros_like(within)
            )
            ablation_epi[(size, r)][i] = float(between[iu, ju].mean())

    _parallel_map(process_protein, range(n_prot))
    protein_curves: list[dict[str, Any]] = []
    residue_curves: list[dict[str, Any]] = []
    for m in range(n_models):
        keep = np.isfinite(prot_pred[m]) & np.isfinite(prot_err[m])
        if int(keep.sum()) >= 3:
            protein_curves.append(risk_coverage_curve(
                prot_pred[m][keep], prot_err[m][keep]))
        xs_list = [v for v in res_pred[m] if v is not None]
        ys_list = [v for v in res_err[m] if v is not None]
        if xs_list:
            xs = np.concatenate(xs_list)
            ys = np.concatenate(ys_list)
            finite = np.isfinite(xs) & np.isfinite(ys)
            if int(finite.sum()) >= 3:
                residue_curves.append(
                    risk_coverage_curve(xs[finite], ys[finite]))
    return {
        "n_models": n_models,
        "protein_curve": _mean_curve(protein_curves),
        "residue_curve": _mean_curve(residue_curves),
        "m_ablation": _m_ablation(
            ablation_epi, 1.0 - tm_mean),
    }


def _mean_curve(curves: Sequence[Mapping[str, Any]]) -> dict[str, list]:
    if not curves:
        return {"coverage": [], "risk": []}
    cov = np.asarray(curves[0]["coverage"], dtype=np.float64)
    risks = np.stack([
        np.asarray(c["selective_risk"], dtype=np.float64)
        for c in curves
    ])
    return {
        "coverage": cov.tolist(),
        "risk": np.nanmean(risks, axis=0).tolist(),
    }


def _subset_plan(
    n_models: int, sizes: Sequence[int], repeats: int, seed: int
) -> dict[tuple[int, int], tuple[int, ...]]:
    rng = np.random.default_rng(int(seed))
    plan: dict[tuple[int, int], tuple[int, ...]] = {}
    for size in sizes:
        size = int(size)
        if size > n_models or size < 2:
            continue
        if size == n_models:
            plan[(size, 0)] = tuple(range(n_models))
            continue
        for r in range(max(int(repeats), 1)):
            choice = rng.choice(n_models, size=size, replace=False)
            plan[(size, r)] = tuple(int(v) for v in choice)
    return plan


def _m_ablation(
    ablation_epi: Mapping[tuple[int, int], np.ndarray],
    tm_err: np.ndarray,
) -> list[dict[str, Any]]:
    """Protein ranking of subset-ensemble epistemic vs ``1 − TM Mean``."""
    by_size: dict[int, list[float]] = {}
    for (size, _repeat), epi in ablation_epi.items():
        keep = np.isfinite(epi) & np.isfinite(tm_err)
        if int(keep.sum()) < 3:
            continue
        rho = float(spearman(epi[keep], tm_err[keep]))
        if np.isfinite(rho):
            by_size.setdefault(int(size), []).append(rho)
    rows: list[dict[str, Any]] = []
    for size in sorted(by_size):
        arr = np.asarray(by_size[size], dtype=np.float64)
        rows.append({
            "M_s": int(size),
            "n_subsets": int(arr.size),
            "rho_mean": float(arr.mean()),
            "rho_std": (
                float(arr.std(ddof=1)) if arr.size > 1 else 0.0),
        })
    return rows


# ---------------------------------------------------------------------------
# Methodological sanity checks (appendix only)
# ---------------------------------------------------------------------------


def compute_method_sanity(
    analyses: Sequence[ConditionAnalysis],
    cold: ConditionAnalysis,
    *,
    spread: Mapping[str, Any],
    finite_k: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble the compact appendix sanity-check numbers."""
    rows = _read_cal_rows(cold.path / "calibration_report")
    flip = np.array(
        [r.get("prot_mirror_flip_rate_pct", np.nan) for r in rows],
        dtype=np.float64)
    tm = np.array([r.get("tm_mean", np.nan) for r in rows],
                  dtype=np.float64)
    epi = np.array(
        [r.get("global_epistemic_unbiased", np.nan) for r in rows],
        dtype=np.float64)
    rho = np.array(
        [r.get("within_spearman_epistemic_lddt", np.nan) for r in rows],
        dtype=np.float64)
    finite_flip = flip[np.isfinite(flip)]
    negative = np.isfinite(rho) & (rho < 0.0)
    zero_clipped = [
        {
            "run": a.ref.run_name,
            "sampler": a.ref.sampler,
            "tau": a.ref.tau,
            "global_pct": _num(_get(a.anova, "global",
                                    "zero_clipped_pairs_pct")),
            "local_pct": _num(_get(a.anova, "local",
                                   "zero_clipped_pairs_pct")),
        }
        for a in analyses
    ]
    floor = {}
    for region in ("global", "local"):
        block = _get(
            cold.ranking, "nll_floor_sensitivity", region) or {}
        floor[region] = {
            str(k): _num(_get(block, str(k), NLL_ENSEMBLE))
            for k in sorted(block, key=lambda s: float(s))
        } if isinstance(block, Mapping) else {}
    return {
        "finite_k": dict(finite_k),
        "zero_clipped": zero_clipped,
        "mirror_flip": {
            "n_chains": int(finite_flip.size),
            "chains_at_zero_pct": (
                100.0 * float(np.mean(finite_flip == 0.0))
                if finite_flip.size else float("nan")),
            "mean_flip_pct": (
                float(np.mean(finite_flip))
                if finite_flip.size else float("nan")),
        },
        "negative_within_chain_rho": {
            "n_chains": int(negative.sum()),
            "max_tm": (
                float(np.nanmax(tm[negative])) if negative.any()
                else float("nan")),
            "min_global_epi": (
                float(np.nanmin(epi[negative])) if negative.any()
                else float("nan")),
        },
        "m_ablation": list(spread.get("m_ablation") or []),
        "nll_floor_sensitivity": floor,
    }


def _finite_k_summary(finite_k: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        "k_values": [int(k) for k in finite_k.get("k_values") or []],
        "repeats": int(finite_k.get("repeats") or 0),
        "global": {
            str(k): {
                "plugin": _num(_get(
                    finite_k, "regions", "global", str(k),
                    "epistemic_plugin_mean")),
                "unbiased": _num(_get(
                    finite_k, "regions", "global", str(k),
                    "epistemic_unbiased_mean")),
            }
            for k in finite_k.get("k_values") or []
        },
    }


# ---------------------------------------------------------------------------
# Figures (exactly six headline charts)
# ---------------------------------------------------------------------------


def _tau_labels(analyses: Sequence[ConditionAnalysis]) -> list[str]:
    return [a.ref.tau_label for a in analyses]


def anova_variance_scaling_figure(analyses: Sequence[ConditionAnalysis]):
    """Chart 1 — global/local aleatoric and epistemic variance vs ``tau``."""
    import plotly.graph_objects as go

    labels = _tau_labels(analyses)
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
            [_num(_get(a.anova, region, key)) for a in analyses],
            dtype=np.float64)
        y = np.where(_log_positive_mask(y), y, np.nan)
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=6, color=color, symbol=symbol),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>%{{y:.4g}} Å²<extra></extra>"),
        ))
    ode_idx = next(
        (i for i, a in enumerate(analyses) if a.ref.is_ode), None)
    cold_idx = next(
        (i for i, a in enumerate(analyses) if not a.ref.is_ode), None)
    if ode_idx is not None and cold_idx is not None:
        ode_ale = _num(_get(analyses[ode_idx].anova, "global",
                            "aleatoric_unbiased"))
        cold_ale = _num(_get(analyses[cold_idx].anova, "global",
                             "aleatoric_unbiased"))
        ratio = (
            ode_ale / cold_ale
            if np.isfinite(ode_ale) and np.isfinite(cold_ale)
            and cold_ale > 0 else float("nan"))
        fig.add_annotation(
            x=0.0, y=0.98, xref="paper", yref="paper",
            xanchor="left", yanchor="top", showarrow=False,
            align="left",
            text=(
                f"ODE (τ=0) vs SDE (τ={analyses[cold_idx].ref.tau:g}): "
                f"global aleatoric {_fmt(ode_ale, 2)} vs "
                f"{_fmt(cold_ale, 2)} Å² ({_fmt(ratio, 1)}×)"
                "<br>pure ODE disables the Langevin score-corrective "
                "drift (c_eff)"
            ),
            font=dict(size=10, color="#5b6675"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cbd5e1", borderwidth=1,
        )
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(type="log", title_text="Variance (Å², log)")
    fig.update_layout(
        height=400, margin=dict(l=62, r=18, t=58, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def collinearity_vs_tau_figure(analyses: Sequence[ConditionAnalysis]):
    """Chart 2 — aleatoric–epistemic Spearman collinearity vs ``tau``."""
    import plotly.graph_objects as go

    labels = _tau_labels(analyses)
    fig = go.Figure()
    specs = (
        ("Across-protein (global)", "across_protein_global", "#2b6cb0"),
        ("Across-protein (local mean)", "across_protein_local", "#27ae60"),
        ("Pooled residue", "pooled_residue", "#e67e22"),
        ("Within-chain median", "within_chain_median", "#8e44ad"),
    )
    for name, key, color in specs:
        y = [_num(_get(a.collinearity, key)) for a in analyses]
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>ρ=%{{y:.3f}}<extra></extra>"),
        ))
    pooled = np.array(
        [_num(_get(a.collinearity, "pooled_residue")) for a in analyses])
    finite = [i for i in range(len(pooled)) if np.isfinite(pooled[i])]
    if finite:
        sde_finite = [i for i in finite if not analyses[i].ref.is_ode]
        start = sde_finite[0] if sde_finite else finite[0]
        best = min(finite, key=lambda i: pooled[i])
        fig.add_annotation(
            x=0.0, y=0.03, xref="paper", yref="paper",
            xanchor="left", yanchor="bottom", showarrow=False,
            text=(
                f"Pooled ρ(epi, ale): {_fmt(pooled[start], 3)} @ "
                f"τ={analyses[start].ref.tau_label} → "
                f"{_fmt(pooled[best], 3)} @ "
                f"τ={analyses[best].ref.tau_label}"
            ),
            font=dict(size=10, color="#5b6675"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cbd5e1", borderwidth=1,
        )
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(title_text="Spearman ρ(epistemic, aleatoric)",
                     range=[0.0, 1.02])
    fig.update_layout(
        height=400, margin=dict(l=58, r=18, t=58, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def quality_vs_tau_figure(analyses: Sequence[ConditionAnalysis]):
    """Chart 3 — structural quality metrics vs ``tau`` with knee annotations."""
    import plotly.graph_objects as go

    labels = _tau_labels(analyses)
    fig = go.Figure()
    specs = (
        ("tm_mean", "TM Mean (SO(3))", "#2b6cb0"),
        ("tm_ens_medoid", "TM Ens-Medoid", "#27ae60"),
        ("tm_oracle", "TM Oracle-250 (best-of-MK)", "#8e44ad"),
        ("lddt_ca_hard_mean", "Hard lDDT-Cα (M×K mean)", "#e67e22"),
    )
    for key, name, color in specs:
        y = [_num(_get(a.quality, key)) for a in analyses]
        fig.add_trace(go.Scatter(
            x=labels, y=y, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x}}<br>%{{y:.4f}}<extra></extra>"),
        ))
    ode_idx = next(
        (i for i, a in enumerate(analyses) if a.ref.is_ode), None)
    cold_idx = next(
        (i for i, a in enumerate(analyses) if not a.ref.is_ode), None)
    if ode_idx is not None and cold_idx is not None:
        ode_tm = _num(_get(analyses[ode_idx].quality, "tm_mean"))
        cold_tm = _num(_get(analyses[cold_idx].quality, "tm_mean"))
        ode_lddt = _num(
            _get(analyses[ode_idx].quality, "lddt_ca_hard_mean"))
        cold_lddt = _num(
            _get(analyses[cold_idx].quality, "lddt_ca_hard_mean"))
        fig.add_annotation(
            x=0.0, y=0.99, xref="paper", yref="paper",
            xanchor="left", yanchor="top", showarrow=False, align="left",
            text=(
                f"ODE (τ=0) dip vs SDE τ={analyses[cold_idx].ref.tau:g}: "
                f"TM {_fmt(ode_tm, 3)} vs {_fmt(cold_tm, 3)} (−"
                f"{_fmt(cold_tm - ode_tm, 3)})"
                f"<br>Hard lDDT {_fmt(ode_lddt, 3)} vs "
                f"{_fmt(cold_lddt, 3)}"
            ),
            font=dict(size=10, color="#5b6675"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cbd5e1", borderwidth=1,
        )
    if cold_idx is not None:
        headroom = _num(
            _get(analyses[cold_idx].quality, "tm_oracle")) - _num(
            _get(analyses[cold_idx].quality, "tm_mean"))
        fig.add_annotation(
            x=0.30, y=0.86, xref="paper", yref="paper",
            xanchor="center", yanchor="bottom", showarrow=False,
            text=f"+{_fmt(headroom, 3)} oracle headroom",
            font=dict(size=10, color="#8e44ad"),
        )
    knee_idx = _accuracy_knee_index(analyses)
    if knee_idx is not None:
        next_idx = min(knee_idx + 1, len(analyses) - 1)
        fig.add_vline(
            x=labels[knee_idx],
            line=dict(color="#8b95a3", width=1, dash="dot"))
        fig.add_annotation(
            x=labels[knee_idx], y=0.46, yref="y", xanchor="left",
            yanchor="bottom", showarrow=False,
            text=(
                f"accuracy knee past τ ≈ "
                f"{analyses[knee_idx].ref.tau:g}–"
                f"{analyses[next_idx].ref.tau:g}"),
            font=dict(size=10, color="#5b6675"),
        )
    fig.update_xaxes(
        type="category",
        title_text="Sampling temperature τ (ODE at left)")
    fig.update_yaxes(title_text="Score", range=[0.0, 1.02])
    fig.update_layout(
        height=400, margin=dict(l=58, r=18, t=58, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0),
    )
    return fig


def _accuracy_knee_index(
    analyses: Sequence[ConditionAnalysis],
) -> int | None:
    """First SDE condition after the peak whose TM Mean drops by ≥ 0.02."""
    sde = [i for i, a in enumerate(analyses) if not a.ref.is_ode]
    if not sde:
        return None
    best = max(sde, key=lambda i: _num(_get(
        analyses[i].quality, "tm_mean")))
    best_tm = _num(_get(analyses[best].quality, "tm_mean"))
    after = [
        i for i in sde
        if analyses[i].ref.tau > analyses[best].ref.tau + 1e-12
        and _num(_get(analyses[i].quality, "tm_mean"))
        < best_tm - 0.02
    ]
    return after[0] if after else None


def nll_calibration_vs_tau_figure(analyses: Sequence[ConditionAnalysis]):
    """Chart 4 — Gaussian NLL (raw / CV-calibrated) and 95% PI vs ``tau``."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = _tau_labels(analyses)
    fig = make_subplots(
        rows=2, cols=2,
        vertical_spacing=0.17, horizontal_spacing=0.10,
        subplot_titles=(
            "Local NLL (nats, log)", "Global NLL (nats, log)",
            "Local 95% PI coverage", "Global 95% PI coverage",
        ),
    )
    for row, region in ((1, "local"), (2, "global")):
        for col, panel in ((1, "nll"), (2, "pi")):
            _add_nll_traces(
                fig, analyses, labels, region, panel,
                row=row, col=col, legend=(row == 1 and col == 1))
    for col in (1, 2):
        fig.add_hline(
            y=0.95, line=dict(color="#1c2430", dash="dash", width=1.5),
            row=2, col=col)
    for row in (1, 2):
        for col in (1, 2):
            fig.update_xaxes(
                type="category", tickfont=dict(size=10), tickangle=-30,
                row=row, col=col)
            fig.update_yaxes(
                type="log" if row == 1 else "linear",
                range=None if row == 1 else [0.0, 1.02],
                title_text=(
                    ("NLL (nats)" if row == 1 else "95% PI coverage")
                    if col == 1 else ""),
                row=row, col=col)
    for col, region in ((1, "local"), (2, "global")):
        values = [
            a.nll(region, model, key)
            for a in analyses for model in NLL_MODELS
            for key in ("nll", "cal_nll")
        ]
        finite = np.asarray(
            [v for v in values if np.isfinite(v) and v > 0.0])
        if finite.size:
            ticks = _log_tick_values(float(finite.min()),
                                     float(finite.max()))
            if ticks:
                fig.update_yaxes(
                    tickmode="array", tickvals=ticks,
                    ticktext=[f"{t:g}" for t in ticks],
                    type="log", row=1, col=col)
    fig.update_xaxes(
        title_text="Sampling temperature τ (ODE at left)", row=2, col=1)
    fig.update_layout(
        height=690, margin=dict(l=68, r=18, t=46, b=118),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="top", y=-0.20,
                    xanchor="left", x=0.0),
    )
    return fig


def _log_tick_values(vmin: float, vmax: float) -> list[float]:
    ticks: list[float] = []
    for decade in range(-4, 7):
        for multiple in (1.0, 2.0, 5.0):
            value = multiple * (10.0 ** decade)
            if vmin * 0.95 <= value <= vmax * 1.05:
                ticks.append(round(value, 8))
    return ticks


def _add_nll_traces(
    fig: Any,
    analyses: Sequence[ConditionAnalysis],
    labels: Sequence[str],
    region: str,
    panel: str,
    *,
    row: int,
    col: int,
    legend: bool,
) -> None:
    import plotly.graph_objects as go

    for model in NLL_MODELS:
        color = NLL_COLORS[model]
        short = NLL_SHORT_LABELS[model]
        raw_key, cal_key = (
            ("pi95_coverage", "cal_pi95_coverage") if panel == "pi"
            else ("nll", "cal_nll"))
        variants: list[tuple[str, str, bool]] = [
            (raw_key, f"{short} raw", True)]
        if model != NLL_HOMOSCEDASTIC:
            variants.append(
                (cal_key, f"{short} CV-calibrated", True))
        for key, name, show in variants:
            values = np.array(
                [a.nll(region, model, key) for a in analyses],
                dtype=np.float64)
            if panel == "nll":
                values = np.where(
                    _log_positive_mask(values), values, np.nan)
            fig.add_trace(
                go.Scatter(
                    x=labels, y=values, mode="lines+markers", name=name,
                    showlegend=legend and show,
                    line=dict(
                        color=color, width=2,
                        dash="dash" if "CV-cal" in name else "solid"),
                    marker=dict(size=5, color=color),
                    legendgroup=name,
                    hovertemplate=(
                        f"{name}<br>τ=%{{x}}<br>%{{y:.4g}}"
                        "<extra></extra>"),
                ),
                row=row, col=col)


def _xy_from_item(
    item: Mapping[str, Any] | None,
) -> tuple[list[float], list[float]]:
    if not isinstance(item, Mapping):
        return [], []
    nested = item.get("curve")
    source = nested if isinstance(nested, Mapping) else item
    coverage = [float(v) for v in (source.get("coverage") or [])]
    risk = [float(v) for v in (source.get("risk") or [])]
    return coverage, risk


def selective_prediction_figure(
    cold: ConditionAnalysis, spread: Mapping[str, Any]
):
    """Chart 5 — protein and residue risk–coverage at the cold reference."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sel_prot = _get(cold.summary, "selective_protein", "1 - tm_mean") or {}
    sel_res = _get(
        cold.summary, "selective_residue", "1 - lddt_ca_hard") or {}
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.08,
        subplot_titles=(
            "Protein — selective risk (1 − TM Mean)",
            "Residue — selective risk (1 − Hard lDDT-Cα)",
        ),
    )
    protein_specs = (
        ("Global Epistemic", sel_prot.get("global_epistemic"),
         "#2b6cb0", "solid"),
        ("Local Epistemic", sel_prot.get("local_epistemic_mean"),
         "#27ae60", "solid"),
        ("Single-Model Spread", spread.get("protein_curve"),
         "#e67e22", "dot"),
        ("Random", sel_prot.get("random"), "#8b95a3", "dash"),
        ("Oracle", sel_prot.get("oracle"), "#1c2430", "dash"),
    )
    for name, item, color, dash in protein_specs:
        cov, risk = _xy_from_item(item)
        if not cov:
            continue
        fig.add_trace(go.Scatter(
            x=cov, y=risk, mode="lines", name=name,
            line=dict(color=color, width=2, dash=dash),
            hovertemplate=(
                f"{name}<br>coverage=%{{x:.2f}}"
                "<br>risk=%{y:.3f}<extra></extra>"),
        ), row=1, col=1)
    residue_specs = (
        ("Local Epistemic", sel_res.get("local_epistemic"),
         "#27ae60", "solid"),
        ("Single-Model Spread", spread.get("residue_curve"),
         "#e67e22", "dot"),
        ("Random", sel_res.get("random"), "#8b95a3", "dash"),
        ("Oracle", sel_res.get("oracle"), "#1c2430", "dash"),
    )
    for name, item, color, dash in residue_specs:
        cov, risk = _xy_from_item(item)
        if not cov:
            continue
        fig.add_trace(go.Scatter(
            x=cov, y=risk, mode="lines", name=name, showlegend=False,
            line=dict(color=color, width=2, dash=dash),
            hovertemplate=(
                f"{name}<br>coverage=%{{x:.2f}}"
                "<br>risk=%{y:.3f}<extra></extra>"),
        ), row=1, col=2)
    retained_80 = _num(_get(
        sel_prot, "global_epistemic", "value_at_coverage", "80%"))
    oracle_80 = _num(_get(sel_prot, "oracle", "value_at_coverage", "80%"))
    if np.isfinite(retained_80):
        fig.add_trace(go.Scatter(
            x=[0.80], y=[1.0 - retained_80], mode="markers",
            name="Retained TM @ 80%", showlegend=False,
            marker=dict(size=9, color="#1c2430", symbol="diamond"),
            hovertemplate=(
                f"Retained TM @ 80% = {retained_80:.3f}"
                "<extra></extra>"),
        ), row=1, col=1)
        fig.add_annotation(
            x=0.80, y=1.0 - retained_80, xref="x", yref="y",
            ax=48, ay=-46, showarrow=True, arrowhead=2,
            arrowwidth=1, arrowcolor="#1c2430",
            text=(
                f"Retained TM @ 80% {_fmt(retained_80, 3)}<br>"
                f"(raw {_fmt(_num(cold.quality.get('tm_mean')), 3)}, "
                f"oracle {_fmt(oracle_80, 3)})"),
            font=dict(size=10, color="#1c2430"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cbd5e1", borderwidth=1,
            row=1, col=1,
        )
    fig.update_xaxes(title_text="Coverage (retained fraction)",
                     range=[0.0, 1.02])
    fig.update_yaxes(title_text="Selective risk", range=[0.0, 1.02])
    fig.update_layout(
        height=430, margin=dict(l=62, r=18, t=92, b=58),
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.12,
                    xanchor="left", x=0.0),
    )
    return fig


def compactness_vs_fold_error_figure(autopsy: Mapping[str, Any]):
    """Chart 6 — chain compactness vs ``1 − TM Mean`` colored by Hard lDDT."""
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
            f"Within-chain ρ {_fmt(p.get('within_chain_rho'), 3)}"
            f"<br>Rg/L^(1/3) {_fmt(p.get('rg_over_L13'), 2)} Å"
            "<extra></extra>")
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
    median = _num(_get(autopsy, "medians", "median_rg_over_L13"))
    if np.isfinite(median):
        fig.add_vline(
            x=median, line=dict(color="#8b95a3", dash="dash", width=1.5))
        fig.add_annotation(
            x=median, y=1.0, yref="paper", xanchor="left",
            yanchor="bottom", text=f"median {median:.2f} Å",
            showarrow=False, font=dict(size=10, color="#5b6675"))
    for i, rec in enumerate(proteins):
        if not keep[i]:
            continue
        stem = Path(str(rec.get("id", ""))).stem
        if stem in ("3g2b-1", "7vz2-1"):
            ax = 26 if stem == "3g2b-1" else -58
            ay = -24 if stem == "3g2b-1" else 26
            fig.add_annotation(
                x=xs[i], y=ys[i], text=stem, showarrow=True,
                arrowhead=2, arrowwidth=1, arrowcolor="#1c2430",
                ax=ax, ay=ay, font=dict(size=10, color="#1c2430"),
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor="#cbd5e1", borderwidth=1)
    fig.update_xaxes(title_text="Compactness Rg / L^(1/3) (Å)")
    fig.update_yaxes(title_text="Global fold error (1 − TM Mean)",
                     range=[-0.02, 1.02])
    fig.update_layout(
        height=410, margin=dict(l=62, r=18, t=40, b=58),
        paper_bgcolor="white", showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Headline metrics and compact tables
# ---------------------------------------------------------------------------


def _safe_ratio(numerator: float, denominator: float) -> float:
    if (
        np.isfinite(numerator) and np.isfinite(denominator)
        and denominator > 0
    ):
        return float(numerator / denominator)
    return float("nan")


def _tau_text(value: Any) -> str:
    try:
        tau = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{tau:g}" if math.isfinite(tau) else "—"


def _signed(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:+.2f}"


def _cold_failure_split(cold: ConditionAnalysis) -> dict[str, Any]:
    """Failed-fold (TM < 0.50) variance inflation and epistemic share."""
    rows = _read_cal_rows(cold.path / "calibration_report")
    tm = np.array([r.get("tm_mean", np.nan) for r in rows],
                  dtype=np.float64)
    epi = np.array(
        [r.get("global_epistemic_unbiased", np.nan) for r in rows],
        dtype=np.float64)
    ale = np.array(
        [r.get("global_aleatoric_unbiased", np.nan) for r in rows],
        dtype=np.float64)
    total = epi + ale
    share = np.divide(
        epi, total, out=np.full_like(epi, np.nan),
        where=np.isfinite(total) & (total > 0.0))
    failed = np.isfinite(tm) & (tm < 0.50)
    good = np.isfinite(tm) & (tm >= 0.50)

    def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
        arr = values[mask]
        finite = arr[np.isfinite(arr)]
        return float(finite.mean()) if finite.size else float("nan")

    return {
        "n_failed": int(failed.sum()),
        "ale_ratio": _safe_ratio(
            masked_mean(ale, failed), masked_mean(ale, good)),
        "epi_ratio": _safe_ratio(
            masked_mean(epi, failed), masked_mean(epi, good)),
        "share_good_pct": 100.0 * masked_mean(share, good),
        "share_failed_pct": 100.0 * masked_mean(share, failed),
    }


def _best_local_nll_index(
    analyses: Sequence[ConditionAnalysis],
) -> int | None:
    candidates = [
        i for i, a in enumerate(analyses)
        if np.isfinite(a.nll("local", NLL_ENSEMBLE, "nll"))
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda i: analyses[i].nll("local", NLL_ENSEMBLE, "nll"))


def _best_warm_index(
    analyses: Sequence[ConditionAnalysis], cold: ConditionAnalysis
) -> int | None:
    candidates = [
        i for i, a in enumerate(analyses)
        if not a.ref.is_ode
        and a.ref.tau > cold.ref.tau + 1e-12
        and np.isfinite(a.nll("local", NLL_ENSEMBLE, "nll"))
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda i: analyses[i].nll("local", NLL_ENSEMBLE, "nll"))


def _collinearity_min_index(
    analyses: Sequence[ConditionAnalysis],
) -> int | None:
    sde = [
        i for i, a in enumerate(analyses)
        if not a.ref.is_ode
        and np.isfinite(_num(
            a.collinearity.get("pooled_residue")))
    ]
    if not sde:
        return None
    return min(
        sde,
        key=lambda i: _num(
            analyses[i].collinearity.get("pooled_residue")))


def _headline_numbers(
    analyses: Sequence[ConditionAnalysis],
    cold: ConditionAnalysis,
    spread: Mapping[str, Any],
) -> dict[str, Any]:
    sde = [a for a in analyses if not a.ref.is_ode]
    sel_prot = _get(cold.summary, "selective_protein", "1 - tm_mean") or {}
    sel_res = (
        _get(cold.summary, "selective_residue", "1 - lddt_ca_hard") or {})
    value_at = lambda item, key: _num(  # noqa: E731
        _get(item, "value_at_coverage", key))
    aurocs = [
        _num(a.ranking.get("auroc_protein_tm50")) for a in analyses]
    finite_aurocs = [v for v in aurocs if np.isfinite(v)]
    best_local_idx = _best_local_nll_index(analyses)
    warm_idx = _best_warm_index(analyses, cold)
    coll_min_idx = _collinearity_min_index(analyses)
    ensemble_vs_single: dict[str, float] = {}
    if cold.ref in [a.ref for a in analyses]:
        single_global = cold.nll("global", NLL_SINGLE, "nll")
        ens_global = cold.nll("global", NLL_ENSEMBLE, "nll")
        single_local = cold.nll("local", NLL_SINGLE, "nll")
        ens_local = cold.nll("local", NLL_ENSEMBLE, "nll")
        single_within = cold.baseline_metric(
            "residues", "model_local_within_unbiased",
            "within_chain_median_rho")
        ens_within = _num(cold.ranking.get("within_chain_median_rho"))
        ensemble_vs_single = {
            "global_nll_ratio": _safe_ratio(single_global, ens_global),
            "local_nll_ratio": _safe_ratio(single_local, ens_local),
            "global_nll_single": single_global,
            "global_nll_ensemble": ens_global,
            "local_nll_single": single_local,
            "local_nll_ensemble": ens_local,
            "within_chain_rho_diff": (
                ens_within - single_within
                if np.isfinite(ens_within) and np.isfinite(single_within)
                else float("nan")),
            "residue_rho_single": cold.baseline_metric(
                "residues", "model_local_within_unbiased",
                "spearman_lddt"),
            "residue_rho_ensemble": _num(
                cold.ranking.get("residue_spearman_vs_lddt")),
        }
    best_local = (
        {
            "run": analyses[best_local_idx].ref.run_name,
            "condition": analyses[best_local_idx].ref.condition,
            "tau": analyses[best_local_idx].ref.tau,
            "nll": analyses[best_local_idx].nll(
                "local", NLL_ENSEMBLE, "nll"),
            "rms_z": analyses[best_local_idx].nll(
                "local", NLL_ENSEMBLE, "rms_z"),
            "pi95_coverage": analyses[best_local_idx].nll(
                "local", NLL_ENSEMBLE, "pi95_coverage"),
            "alpha_mean": analyses[best_local_idx].nll(
                "local", NLL_ENSEMBLE, "alpha_mean"),
            "homoscedastic_nll": analyses[best_local_idx].nll(
                "local", NLL_HOMOSCEDASTIC, "nll"),
        }
        if best_local_idx is not None else {})
    return {
        "scope": {
            "M": cold.M,
            "K": cold.K,
            "N": cold.N,
            "steps": cold.meta.get("steps"),
            "split": str(cold.meta.get("split") or "valid"),
            "n_conditions": len(analyses),
            "n_sde_conditions": len(sde),
            "cold_ref": cold.ref.condition,
        },
        "selective_prediction": {
            "retained_tm_50": value_at(
                _get(sel_prot, "global_epistemic"), "50%"),
            "retained_tm_80": value_at(
                _get(sel_prot, "global_epistemic"), "80%"),
            "retained_tm_100": value_at(
                _get(sel_prot, "global_epistemic"), "100%"),
            "raw_tm": _num(cold.quality.get("tm_mean")),
            "oracle_tm_80": value_at(_get(sel_prot, "oracle"), "80%"),
            "retained_hard_lddt_80": value_at(
                _get(sel_res, "local_epistemic"), "80%"),
            "auroc_tm50_min": (
                min(finite_aurocs) if finite_aurocs
                else float("nan")),
            "auroc_tm50_max": (
                max(finite_aurocs) if finite_aurocs
                else float("nan")),
            "auroc_tm50_cold": _num(
                cold.ranking.get("auroc_protein_tm50")),
            "auroc_hard_lddt60": _num(
                cold.ranking.get("auroc_protein_lddt60")),
            "within_chain_fraction_positive": _num(
                cold.ranking.get("within_chain_fraction_positive")),
        },
        "ensemble_vs_single": ensemble_vs_single,
        "best_local_nll": best_local,
        "collinearity": {
            "cold_pooled": _num(cold.collinearity.get("pooled_residue")),
            "min_pooled": (
                _num(analyses[coll_min_idx].collinearity.get(
                    "pooled_residue"))
                if coll_min_idx is not None else float("nan")),
            "min_run": (
                analyses[coll_min_idx].ref.run_name
                if coll_min_idx is not None else None),
            "min_tau": (
                analyses[coll_min_idx].ref.tau
                if coll_min_idx is not None else float("nan")),
        },
        "cold_failure_split": _cold_failure_split(cold),
        "warm_ref": (
            analyses[warm_idx].ref.condition
            if warm_idx is not None else None),
        "best_local_ref": (
            analyses[best_local_idx].ref.condition
            if best_local_idx is not None else None),
        "single_model_spread_curves": {
            "protein_points": len(
                (spread.get("protein_curve") or {}).get("coverage") or []),
            "residue_points": len(
                (spread.get("residue_curve") or {}).get("coverage") or []),
        },
    }


def _headline_summary_table(
    analyses: Sequence[ConditionAnalysis],
) -> str:
    rows: list[list[str]] = []
    for a in analyses:
        g = _get(a.anova, "global") or {}
        rows.append([
            a.ref.short_label,
            f"{_fmt(a.quality.get('tm_mean'), 3)} / "
            f"{_fmt(a.quality.get('tm_ens_medoid'), 3)} / "
            f"{_fmt(a.quality.get('tm_oracle'), 3)}",
            _fmt(a.quality.get("lddt_ca_hard_mean"), 3),
            _fmt(a.quality.get("bond_err"), 3),
            f"{_fmt(g.get('aleatoric_unbiased'), 3)} / "
            f"{_fmt(g.get('epistemic_unbiased'), 3)}",
            _fmt(a.collinearity.get("pooled_residue"), 3),
            _fmt(a.ranking.get("residue_spearman_vs_lddt"), 3),
            _fmt(a.ranking.get("auroc_protein_tm50"), 3),
            f"{_fmt(a.nll('local', NLL_ENSEMBLE, 'nll'), 3)} "
            f"[{_fmt(a.nll('local', NLL_ENSEMBLE, 'pi95_coverage'), 3)}]",
            f"{_fmt(a.nll('global', NLL_ENSEMBLE, 'nll'), 3)} "
            f"[{_fmt(a.nll('global', NLL_ENSEMBLE, 'pi95_coverage'), 3)}]",
        ])
    return render_summary_table(
        "Multi-τ Headline Summary",
        ["Condition", "TM Mean / Medoid / Oracle", "Hard lDDT-Cα",
         "Bond Err", "Global Ale / Epi (U)", "Pooled ρ(epi, ale)",
         "Residue ρ", "AUROC (TM<0.5)", "Local NLL [PI95]",
         "Global NLL [PI95]"],
        rows,
        raw_html=True,
        note=(
            "One compact row per condition.  Local/Global NLL use the "
            "Deep-Ensemble Total unbiased predictive variance with the raw "
            "95% PI coverage in brackets; lower Gaussian NLL is better."),
    )


def _baseline_cells(
    analysis: ConditionAnalysis, region: str, model: str
) -> dict[str, str]:
    return {
        "nll": f"{_fmt(analysis.nll(region, model, 'nll'), 3)} / "
               f"{_fmt(analysis.nll(region, model, 'cal_nll'), 3)}",
        "calibration": (
            f"{_fmt(analysis.nll(region, model, 'rms_z'), 2)} · "
            f"{_fmt(analysis.nll(region, model, 'pi95_coverage'), 3)} · "
            f"{_fmt(analysis.nll(region, model, 'cal_pi95_coverage'), 3)}"
        ),
    }


def _baseline_comparison_table(
    analyses: Sequence[ConditionAnalysis],
    cold: ConditionAnalysis,
    warm: ConditionAnalysis,
) -> tuple[str, dict[str, Any]]:
    rows: list[list[str]] = []

    def simple_row(
        label: str,
        cold_vals: dict[str, str],
        warm_vals: dict[str, str],
    ) -> list[str]:
        return [
            label,
            cold_vals.get(NLL_ENSEMBLE, "—"),
            cold_vals.get(NLL_SINGLE, "—"),
            cold_vals.get(NLL_HOMOSCEDASTIC, "—"),
            warm_vals.get(NLL_ENSEMBLE, "—"),
            warm_vals.get(NLL_SINGLE, "—"),
            warm_vals.get(NLL_HOMOSCEDASTIC, "—"),
        ]

    def side(analysis: ConditionAnalysis) -> dict[str, str]:
        return {
            NLL_ENSEMBLE: _fmt(
                analysis.quality.get("tm_ens_medoid"), 3),
            NLL_SINGLE: _fmt(
                analysis.quality.get("tm_member_medoid_mean"), 3),
            NLL_HOMOSCEDASTIC: "—",
        }

    rows.append(simple_row(
        "Accuracy — TM Ens-Medoid / member medoid",
        side(cold), side(warm)))

    def metric_row(
        label: str,
        ens: Callable[[ConditionAnalysis], float],
        single: Callable[[ConditionAnalysis], float],
        digits: int = 3,
    ) -> list[str]:
        def cells(a: ConditionAnalysis) -> dict[str, str]:
            return {
                NLL_ENSEMBLE: _fmt(ens(a), digits),
                NLL_SINGLE: _fmt(single(a), digits),
                NLL_HOMOSCEDASTIC: "—",
            }

        return simple_row(label, cells(cold), cells(warm))

    rows.append(metric_row(
        "Pooled residue ρ (1 − Hard lDDT)",
        lambda a: _num(a.ranking.get("residue_spearman_vs_lddt")),
        lambda a: a.baseline_metric(
            "residues", "model_local_within_unbiased", "spearman_lddt")))
    rows.append(metric_row(
        "Within-chain ρ",
        lambda a: _num(a.ranking.get("within_chain_median_rho")),
        lambda a: a.baseline_metric(
            "residues", "model_local_within_unbiased",
            "within_chain_median_rho")))
    rows.append(metric_row(
        "Protein ρ (1 − TM Mean)",
        lambda a: _num(a.ranking.get("protein_spearman_vs_tm")),
        lambda a: a.baseline_metric(
            "proteins", "model_global_within_unbiased",
            "spearman_vs_tm_err")))
    rows.append(metric_row(
        "Protein E-AURC",
        lambda a: _num(a.ranking.get("protein_e_aurc_tm")),
        lambda a: a.baseline_metric(
            "proteins", "model_global_within_unbiased", "e_aurc_tm")))
    rows.append(metric_row(
        "AUROC (TM < 0.50)",
        lambda a: _num(a.ranking.get("auroc_protein_tm50")),
        lambda a: a.baseline_metric(
            "proteins", "model_global_within_unbiased", "auroc_tm50")))
    for region, name in (("local", "Local"), ("global", "Global")):
        nll_cells = lambda a, r=region: {  # noqa: E731
            m: _baseline_cells(a, r, m)["nll"] for m in NLL_MODELS}
        cal_cells = lambda a, r=region: {  # noqa: E731
            m: _baseline_cells(a, r, m)["calibration"] for m in NLL_MODELS}
        rows.append(simple_row(
            f"{name} NLL (nat) raw / CV-calibrated",
            nll_cells(cold), nll_cells(warm)))
        rows.append(simple_row(
            f"{name} NLL calibration — RMS z · 95% PI · Cal PI95",
            cal_cells(cold), cal_cells(warm)))

    cold_tau = cold.ref.tau_label
    warm_tau = warm.ref.tau_label
    title = (
        "Deep Ensemble vs. Single-Model Spread & Homoscedastic Baseline")
    headers = [
        "Metric",
        f"Cold τ={cold_tau} — Deep Ensemble",
        f"Cold τ={cold_tau} — Single-Model",
        f"Cold τ={cold_tau} — Homoscedastic",
        f"Warm τ={warm_tau} — Deep Ensemble",
        f"Warm τ={warm_tau} — Single-Model",
        f"Warm τ={warm_tau} — Homoscedastic",
    ]
    local_gap = (
        cold.nll("local", NLL_HOMOSCEDASTIC, "nll")
        - warm.nll("local", NLL_ENSEMBLE, "nll"))
    global_cal_pi = cold.nll("global", NLL_ENSEMBLE, "cal_pi95_coverage")
    note = (
        f"Cold = τ={cold_tau} and warm = best-calibrated warm τ={warm_tau} "
        f"(lowest local Gaussian NLL).  Local beats Homoscedastic by "
        f"{_fmt(local_gap, 2)} nats at the warm τ because residue-level "
        f"heteroscedasticity tracks local bond error; Global wins only "
        f"modestly (raw NLL still above Homoscedastic at cold) and its "
        f"CV-calibrated 95% PI is {_fmt(100.0 * global_cal_pi, 1)}%, "
        "inflated by extended-chain outliers where one global variance "
        "cannot follow chain-scale error.  Homoscedastic equates raw and "
        "CV-calibrated because the 5-fold CV variance is a single scalar."
    )
    return render_summary_table(
        title, headers, rows, raw_html=True, note=note), {
            "local_homoscedastic_minus_warm_ensemble_nats": local_gap,
            "cold_global_cal_pi95_pct": 100.0 * global_cal_pi,
        }


def _length_stratification_table(autopsy: Mapping[str, Any],
                                 cold: ConditionAnalysis) -> str:
    rows: list[list[str]] = []
    for block in autopsy.get("length_stratification") or []:
        rows.append([
            str(block.get("label", "")),
            str(block.get("n", "")),
            _fmt(block.get("tm_mean"), 3),
            _fmt(block.get("hard_lddt_mean"), 3),
            _fmt(block.get("spearman_epi_vs_tm_err"), 3),
            _fmt(
                block.get("spearman_local_epi_vs_hard_lddt_err"), 3),
        ])
    return render_summary_table(
        f"Table 3a — Chain-Length Stratification (τ={cold.ref.tau:g})",
        ["Length bin", "N", "Mean TM", "Mean Hard lDDT",
         "Across-protein ρ(epi, 1−TM)",
         "Across-protein ρ(local_epi, 1−Hard lDDT)"],
        rows, raw_html=True,
        note=(
            "Global epistemic ranking collapses on short chains while the "
            "residue-level predictor stays near 0.85–0.91 in every bin."),
    )


def _top_failures_table(autopsy: Mapping[str, Any],
                        cold: ConditionAnalysis) -> str:
    rows: list[list[str]] = []
    for rec in autopsy.get("top_overconfident_failures") or []:
        rows.append([
            Path(str(rec.get("id", ""))).stem,
            str(rec.get("L", "")),
            _fmt(rec.get("tm_mean"), 3),
            _fmt(rec.get("hard_lddt"), 3),
            _fmt(rec.get("global_epi"), 3),
            _fmt(rec.get("rg_over_L13"), 2),
            _fmt(rec.get("within_chain_rho"), 3),
        ])
    return render_summary_table(
        f"Table 3b — Top 5 Overconfident Global Failures "
        f"(τ={cold.ref.tau:g})",
        ["Protein", "L", "TM Mean", "Hard lDDT", "Global Epi (Å²)",
         "Rg/L^(1/3) (Å)", "Within-chain ρ"],
        rows, raw_html=True,
        note=(
            "Rank gap = rank(1 − TM Mean) − rank(Global Epistemic); the "
            "largest positive gaps are under-predicted global failures."),
    )


def _selective_metrics_card(
    headline: Mapping[str, Any],
) -> str:
    sel = headline.get("selective_prediction") or {}
    items = [
        (
            "Retained TM @ 50% / 80% / 100%",
            f"{_fmt(sel.get('retained_tm_50'), 3)} / "
            f"{_fmt(sel.get('retained_tm_80'), 3)} / "
            f"{_fmt(sel.get('retained_tm_100'), 3)}",
        ),
        (
            "Retained Hard lDDT-Cα @ 80% (residue)",
            _fmt(sel.get("retained_hard_lddt_80"), 3),
        ),
        (
            "AUROC (TM < 0.50) / AUROC (Hard lDDT < 0.60)",
            f"{_fmt(sel.get('auroc_tm50_cold'), 3)} / "
            f"{_fmt(sel.get('auroc_hard_lddt60'), 3)}",
        ),
        (
            "Chains with positive within-chain ρ",
            f"{_fmt(100.0 * _num(sel.get('within_chain_fraction_positive')), 1)}%",
        ),
    ]
    body = "".join(
        f'<li><b>{_decorate_text(label)}</b>: {_decorate_text(value)}</li>'
        for label, value in items
    )
    note = (
        "Balanced caveat: local_epistemic leads on 1 − Hard lDDT while "
        "Ens RMSF leads on aligned Cα error, so the residue-level ranking "
        "depends on which error target is scored."
    )
    return (
        '<div class="card"><h3>Selective Prediction Summary</h3>'
        f"<ul>{body}</ul>"
        f'<div class="note">{_decorate_text(note)}</div></div>'
    )


def _used_terms(html_fragment: str) -> tuple[str, ...]:
    groups = _used_definition_groups(html_fragment)
    return tuple(sorted({
        canonical
        for _name, entries in groups
        for canonical, _aliases, _definition in entries
    }))


def _figure_card(
    fig: Any, *, div_id: str, title: str = "", note: str = ""
) -> str:
    """Render a Plotly figure in a card with a deterministic ``div_id``.

    ``plotly`` otherwise injects a random UUID per figure, which would make
    ``study_report.html`` differ between regenerations.
    """
    if title:
        fig.update_layout(title_text="")
    heading = f"<h3>{_decorate_text(title)}</h3>" if title else ""
    note_html = (
        f'<div class="note">{_decorate_text(note)}</div>'
        if note else "")
    body = fig.to_html(
        include_plotlyjs=False,
        full_html=False,
        div_id=div_id,
        config={"displaylogo": False},
    )
    return f'<div class="card fig">{heading}{body}{note_html}</div>'


def _figure_grid(
    items: Sequence[tuple[Any, str, str, str]],
) -> str:
    cards = [
        _figure_card(fig, div_id=div_id, title=title, note=note)
        for fig, div_id, title, note in items
    ]
    return '<div class="grid-2">' + "".join(cards) + "</div>"


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportSection:
    """One self-contained, page-level report section."""

    id: str
    nav_label: str
    title: str
    summary_data: Mapping[str, Any]
    headline_html: str
    appendix_html: str
    used_terms: tuple[str, ...]


def _callout(title: str, body: str) -> str:
    return (
        f'<div class="card"><h3>{_decorate_text(title)}</h3>'
        f'<p style="margin:0">{_decorate_text(body)}</p></div>'
    )


def build_ensemble_tau_calibration_section(
    *,
    analyses: Sequence[ConditionAnalysis],
    cold: ConditionAnalysis,
    failure_autopsy: Mapping[str, Any],
    method_sanity: Mapping[str, Any],
    spread: Mapping[str, Any],
) -> ReportSection:
    """Headline section: temperature sweep, calibration and failure modes."""
    headline = _headline_numbers(analyses, cold, spread)
    tag = cold.ref.tau_label
    split = headline.get("cold_failure_split") or {}
    coll = headline.get("collinearity") or {}

    fig_anova = anova_variance_scaling_figure(analyses)
    fig_collinearity = collinearity_vs_tau_figure(analyses)
    subsection_one = render_section(
        "collinearity",
        "Cold Collinearity & Temperature-Driven Disentanglement",
        _figure_grid([
            (
                fig_anova, "fig-anova",
                "ANOVA Variance Scaling vs. τ",
                "Global and Local aleatoric (U) variance scales steeply "
                "with τ while epistemic (U) variance holds flat through the "
                "knee.  ODE (τ=0) sits at ~5× the aleatoric variance of "
                "SDE τ=0.01 because the pure ODE disables the Langevin "
                "score-corrective drift (c_eff).",
            ),
            (
                fig_collinearity, "fig-collinearity",
                "Aleatoric–Epistemic Collinearity vs. τ",
                "Across-protein Global, Across-protein Local, Pooled "
                "residue and Within-chain median Spearman ρ(epistemic, "
                "aleatoric); collinearity collapses once τ warms past the "
                "knee.",
            ),
        ]) + _callout(
            "Takeaway",
            (
                f"Pooled ρ(epi, ale) drops from "
                f"{_fmt(coll.get('cold_pooled'), 3)} at τ={tag} to "
                f"{_fmt(coll.get('min_pooled'), 3)} at "
                f"τ={_tau_text(coll.get('min_tau'))}, so warm temperature "
                "separates the two variance components.  At cold "
                f"τ={tag} failed folds (TM < 0.50, "
                f"N={split.get('n_failed', '—')}) drive aleatoric up "
                f"{_fmt(split.get('ale_ratio'), 0)}× versus epistemic "
                f"{_fmt(split.get('epi_ratio'), 0)}×, pulling the "
                "epistemic share down from "
                f"{_fmt(split.get('share_good_pct'), 1)}% to "
                f"{_fmt(split.get('share_failed_pct'), 1)}%."
            ),
        ),
    )

    warm_idx = next(
        (i for i, a in enumerate(analyses)
         if a.ref.condition == headline.get("warm_ref")), None)
    warm = analyses[warm_idx] if warm_idx is not None else cold
    fig_quality = quality_vs_tau_figure(analyses)
    fig_nll = nll_calibration_vs_tau_figure(analyses)
    table_two_html, table_two_data = _baseline_comparison_table(
        analyses, cold, warm)
    subsection_two = render_section(
        "dynamics-nll",
        "ODE vs. SDE Dynamics & The Accuracy–Calibration Tradeoff",
        _figure_card(
            fig_quality, div_id="fig-quality",
            title="Structural Quality vs. τ",
            note=(
                "TM Mean, TM Ens-Medoid, TM Oracle-250 (best of M×K) and "
                "Hard lDDT-Cα across all conditions; ODE (τ=0) dips below "
                "SDE τ=0.01, the oracle keeps a headroom above the mean and "
                "accuracy degrades past the knee at τ ≈ 1.0–1.5."),
        ) + _figure_card(
            fig_nll, div_id="fig-nll",
            title="Probabilistic Calibration (Gaussian NLL & 95% PI) vs. τ",
            note=(
                "Local and Global raw NLL plus CV-calibrated NLL for Deep "
                "Ensemble Total, Single-Model Aleatoric and the "
                "Homoscedastic 5-fold CV baseline, with 95% PI coverage "
                "and the dashed 0.95 target."),
        ) + _headline_summary_table(analyses)
          + '<div class="study-wide">' + table_two_html + "</div>",
    )

    fig_selective = selective_prediction_figure(cold, spread)
    subsection_three = render_section(
        "selective",
        "Near-Oracle Selective Prediction & Failure Detection",
        _figure_card(
            fig_selective, div_id="fig-selective",
            title="Protein & Residue Selective Prediction (Risk–Coverage)",
            note=(
                f"Cold τ={tag}: Global/Local Epistemic, Single-Model Spread, "
                "Random and Oracle risk–coverage curves.  Retained TM @ 80% "
                "hugs the oracle curve."),
        ) + _selective_metrics_card(headline),
    )

    fig_autopsy = compactness_vs_fold_error_figure(failure_autopsy)
    median_rg = _num(
        _get(failure_autopsy, "medians", "median_rg_over_L13"))
    subsection_four = render_section(
        "autopsy",
        "Extended-Chain / Global-Hinge Failure Autopsy",
        _figure_card(
            fig_autopsy, div_id="fig-autopsy",
            title="Chain Compactness (Rg / L^(1/3)) vs. Global Fold Error "
                  "(1 − TM Mean)",
            note=(
                f"Colored by Hard lDDT-Cα; dashed line marks the "
                f"{failure_autopsy.get('n_proteins', '—')}-protein median "
                f"Rg/L^(1/3) = {_fmt(median_rg, 2)} Å; 3g2b-1 and 7vz2-1 "
                "are annotated."),
        ) + _length_stratification_table(failure_autopsy, cold)
          + _top_failures_table(failure_autopsy, cold),
    )

    headline_html = (
        subsection_one + subsection_two + subsection_three
        + subsection_four)
    appendix_html = _method_sanity_html(method_sanity)
    summary_data = {
        "headline": headline,
        "table_two": table_two_data,
        "single_model_spread": {
            "n_models": spread.get("n_models"),
            "protein_curve": spread.get("protein_curve"),
            "residue_curve": spread.get("residue_curve"),
            "m_ablation": spread.get("m_ablation"),
        },
    }
    return ReportSection(
        id="ensemble-tau-calibration",
        nav_label="Ensemble Temperature Calibration",
        title="Ensemble Temperature Sweep & Calibration",
        summary_data=summary_data,
        headline_html=headline_html,
        appendix_html=appendix_html,
        used_terms=_used_terms(headline_html + appendix_html),
    )


# ---------------------------------------------------------------------------
# Distribution shift & flexibility section helpers
# ---------------------------------------------------------------------------

_RUNG_KEYS: tuple[str, ...] = ("id", "near_ood", "denovo", "shuffled")
_RUNG_SHORT = {
    "id": "ID",
    "near_ood": "Near-OOD",
    "denovo": "De Novo",
    "shuffled": "Shuffled",
}
_RUNG_COLORS = {
    "id": "#2b6cb0",
    "near_ood": "#dd6b20",
    "denovo": "#805ad5",
    "shuffled": "#718096",
}


def _fmt_auroc_ci(block: Any) -> str:
    if not isinstance(block, Mapping):
        return "—"
    value = _num(block.get("auroc"))
    if not np.isfinite(value):
        return "—"
    ci = block.get("ci") or []
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        lo, hi = _num(ci[0]), _num(ci[1])
        if np.isfinite(lo) and np.isfinite(hi):
            return f"{value:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{value:.3f}"


def _fmt_value_ci(value: Any, ci: Any) -> str:
    val = _num(value)
    if not np.isfinite(val):
        return "—"
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        lo, hi = _num(ci[0]), _num(ci[1])
        if np.isfinite(lo) and np.isfinite(hi):
            return f"{val:.3f} [{lo:.3f}, {hi:.3f}]"
    return f"{val:.3f}"


def _fmt_med_iqr(stats: Any, digits: int = 4) -> str:
    if not isinstance(stats, Mapping):
        return "—"
    med = _num(stats.get("median"))
    if not np.isfinite(med):
        return "—"
    iqr = stats.get("iqr") or []
    if isinstance(iqr, (list, tuple)) and len(iqr) >= 2:
        lo, hi = _num(iqr[0]), _num(iqr[1])
        if np.isfinite(lo) and np.isfinite(hi):
            return f"{med:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
    return f"{med:.{digits}f}"


def _rung_pairs(
    summary: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    out: dict[tuple[str, str], Mapping[str, Any]] = {}
    ood = summary.get("ood_auroc") or {}
    for item in ood.get("pairs") or []:
        if not isinstance(item, Mapping):
            continue
        out[(str(item.get("reference")), str(item.get("other")))] = item
    return out


def _shift_ladder_figure(summary: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go

    rungs = summary.get("rungs") or {}
    fig = go.Figure()
    first = {"global_epistemic": True, "global_aleatoric": True}
    all_vals: list[float] = []
    specs = (
        ("global_epistemic", "Global Epistemic (U)", "#2b6cb0"),
        ("global_aleatoric", "Global Aleatoric (U)", "#dd6b20"),
    )
    for field, trace_name, color in specs:
        for key in _RUNG_KEYS:
            profile = rungs.get(key) or {}
            per = profile.get("per_protein") or []
            vals: list[float] = []
            for item in per:
                if not isinstance(item, Mapping) or item.get(field) is None:
                    continue
                value = _num(item.get(field))
                if np.isfinite(value) and value > 0:
                    vals.append(value)
            if not vals:
                continue
            all_vals.extend(vals)
            fig.add_trace(go.Box(
                x=[_RUNG_SHORT[key]] * len(vals),
                y=vals,
                name=trace_name,
                legendgroup=field,
                showlegend=first[field],
                marker_color=color,
                boxpoints="all",
                jitter=0.25,
                pointpos=0,
                opacity=0.65,
                hovertemplate=(
                    f"{trace_name}<br>%{{x}}"
                    "<br>variance=%{y:.4f} Å²<extra></extra>"),
            ))
            first[field] = False
    pairs = _rung_pairs(summary)
    ann_lines = ["OOD AUROC (Global Epistemic)"]
    for a_key, b_key in (
        ("id", "near_ood"), ("id", "denovo"), ("id", "shuffled")
    ):
        item = pairs.get((a_key, b_key))
        auroc = (
            _fmt_auroc_ci((item.get("scores") or {}).get("global_epistemic"))
            if item is not None else "—"
        )
        ann_lines.append(f"ID vs {_RUNG_SHORT[b_key]}: {auroc}")
    fig.add_annotation(
        text="<br>".join(ann_lines),
        xref="paper", yref="paper", x=0.01, y=0.99,
        xanchor="left", yanchor="top", showarrow=False,
        align="left", font=dict(size=11, color="#3b4252"),
        bgcolor="rgba(255,255,255,0.85)", bordercolor="#d8dee9",
        borderwidth=1, borderpad=4,
    )
    log_y: dict[str, Any] = {
        "type": "log", "title_text": "Variance (Å², log scale)",
        "automargin": True,
    }
    if all_vals:
        lo, hi = min(all_vals), max(all_vals)
        grid = (
            0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0,
            20.0, 50.0, 100.0,
        )
        ticks = [t for t in grid if lo / 1.6 <= t <= hi * 1.6]
        if ticks:
            log_y["tickmode"] = "array"
            log_y["tickvals"] = ticks
            log_y["ticktext"] = [f"{t:g}" for t in ticks]
    fig.update_yaxes(**log_y)
    fig.update_xaxes(title_text="Distribution-shift rung", automargin=True)
    fig.update_layout(
        height=520, margin=dict(l=70, r=25, t=30, b=70),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.18),
        boxmode="group",
    )
    return fig


def _shift_error_figure(summary: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rungs = summary.get("rungs") or {}
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            "TM Mean vs. Global Epistemic (U)",
            "Hard lDDT-Cα vs. Global Epistemic (U)"),
        horizontal_spacing=0.09,
    )
    for col, target_key, y_title in (
        (1, "tm_mean", "TM Mean"),
        (2, "lddt_ca_hard_mean", "Hard lDDT-Cα"),
    ):
        for key in ("id", "near_ood", "denovo"):
            profile = rungs.get(key) or {}
            per = profile.get("per_protein") or []
            xs: list[float] = []
            ys: list[float] = []
            for item in per:
                if not isinstance(item, Mapping):
                    continue
                x = _num(item.get("global_epistemic"))
                y = _num(item.get(target_key))
                if np.isfinite(x) and x > 0 and np.isfinite(y):
                    xs.append(x)
                    ys.append(y)
            if not xs:
                continue
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers",
                name=profile.get("label") or _RUNG_SHORT[key],
                legendgroup=key,
                showlegend=(col == 1),
                marker=dict(
                    size=6, color=_RUNG_COLORS[key], opacity=0.72,
                    line=dict(width=0.4, color="white")),
                hovertemplate=(
                    f"{_RUNG_SHORT[key]}<br>Global Epi=%{{x:.4f}} Å²"
                    f"<br>{y_title}=%{{y:.3f}}<extra></extra>"),
            ), row=1, col=col)
        fig.update_xaxes(
            type="log", title_text="Global Epistemic (U) variance (Å²)",
            automargin=True, row=1, col=col)
        fig.update_yaxes(
            title_text=y_title, range=[0.0, 1.02],
            automargin=True, row=1, col=col)
    fig.update_layout(
        height=470, margin=dict(l=65, r=25, t=45, b=65),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.22),
    )
    return fig


def _contiguous_runs(mask: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _sumo_flexibility_figure(sumo_doc: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    conditions = sumo_doc.get("tau_conditions") or {}
    cond = conditions.get("1") or conditions.get("1.0") or {}
    if not cond and conditions:
        key = sorted(conditions, key=lambda k: float(k))[0]
        cond = conditions.get(key) or {}
    profiles = cond.get("profiles") or {}
    residue_ids = np.asarray(
        sumo_doc.get("residue_index") or [], dtype=np.float64)
    nmr_rmsf = np.asarray(sumo_doc.get("nmr_rmsf") or [], dtype=np.float64)
    if residue_ids.size == 0:
        residue_ids = np.arange(1, nmr_rmsf.size + 1, dtype=np.float64)
    nmr_var = np.asarray(
        sumo_doc.get("nmr_local_variance") or [], dtype=np.float64)
    ale = np.asarray(profiles.get("local_aleatoric") or [], dtype=np.float64)
    epi = np.asarray(
        profiles.get("local_epistemic") or [], dtype=np.float64)
    rigid = [bool(v) for v in (sumo_doc.get("rigid_core_mask") or [])]
    flex = [bool(v) for v in (sumo_doc.get("flexible_mask") or [])]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.09, row_heights=[0.42, 0.58],
        subplot_titles=(
            "A. Experimental NMR flexibility (RMSF, Å)",
            "B. Local 15 Å distance variance (Å², log scale)"),
    )
    if nmr_rmsf.size == residue_ids.size:
        fig.add_trace(go.Scatter(
            x=residue_ids, y=nmr_rmsf, mode="lines", name="NMR RMSF (Å)",
            line=dict(color="#2b6cb0", width=2.2),
            hovertemplate=(
                "residue %{x}<br>NMR RMSF=%{y:.3f} Å<extra></extra>"),
        ), row=1, col=1)
    for vals, label, color, dash in (
        (nmr_var, "NMR local variance (Å²)", "#2b6cb0", "dot"),
        (ale, "Local Aleatoric (U) (Å²)", "#dd6b20", "solid"),
        (epi, "Local Epistemic (U) (Å²)", "#805ad5", "solid"),
    ):
        if vals.size != residue_ids.size:
            continue
        ys = np.where(vals > 0, vals, np.nan)
        fig.add_trace(go.Scatter(
            x=residue_ids, y=ys, mode="lines", name=label,
            line=dict(color=color, width=1.8, dash=dash),
            hovertemplate=(
                f"residue %{{x}}<br>{label}=%{{y:.4f}}<extra></extra>"),
        ), row=2, col=1)
    for flag_mask, color in (
        (rigid, "rgba(43,108,176,0.10)"),
        (flex, "rgba(221,107,32,0.14)"),
    ):
        for start, end in _contiguous_runs(flag_mask):
            if start >= residue_ids.size or end >= residue_ids.size:
                continue
            fig.add_shape(
                type="rect",
                x0=float(residue_ids[start]) - 0.5,
                x1=float(residue_ids[end]) + 0.5,
                y0=0.0, y1=1.0, xref="x", yref="paper",
                fillcolor=color, line_width=0, layer="below",
            )
    fig.update_xaxes(title_text="Residue index", row=2, col=1)
    fig.update_yaxes(title_text="RMSF (Å)", row=1, col=1)
    pos_vals = [
        float(v) for arr in (nmr_var, ale, epi)
        for v in arr.ravel() if np.isfinite(v) and v > 0
    ]
    tick_vals = None
    if pos_vals:
        lo, hi = min(pos_vals), max(pos_vals)
        grid = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
        tick_vals = [t for t in grid if lo / 1.6 <= t <= hi * 1.6]
    log_y: dict[str, Any] = {
        "type": "log", "title_text": "Variance (Å²)",
    }
    if tick_vals:
        log_y["tickmode"] = "array"
        log_y["tickvals"] = tick_vals
        log_y["ticktext"] = [f"{t:g}" for t in tick_vals]
    fig.update_yaxes(**log_y, row=2, col=1)
    fig.update_layout(
        height=560, margin=dict(l=65, r=25, t=50, b=60),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.16),
    )
    return fig


def _shift_summary_table(summary: Mapping[str, Any]) -> str:
    rungs = summary.get("rungs") or {}
    short_labels = {
        "id": "ID", "near_ood": "Near-OOD",
        "denovo": "De Novo", "shuffled": "Shuffled",
    }
    headers = [
        "Rung", "N", "TM Mean / Medoid", "Hard lDDT-Cα",
        "Global Epi / Ale", "Local Epi / Ale",
        "ρ(epi,ale) P/R", "Error ρ P/R",
        "AUROC (TM<0.5)", "Local NLL · PI95",
    ]
    rows: list[list[str]] = []
    for key in _RUNG_KEYS:
        profile = rungs.get(key) or {}
        accuracy = profile.get("accuracy") or {}
        unc = profile.get("uncertainty") or {}
        coll = profile.get("collinearity") or {}
        cal = profile.get("error_calibration") or {}
        has_truth = bool(profile.get("has_truth"))
        tm_text = (
            f"{_fmt(accuracy.get('tm_mean'), 3)} / "
            f"{_fmt(accuracy.get('tm_ens_medoid'), 3)}"
            if has_truth else "—")
        lddt_text = (
            _fmt(accuracy.get("lddt_ca_hard_mean"), 3)
            if has_truth else "—")
        auroc_text = (
            _fmt(cal.get("auroc_tm50"), 3) if has_truth else "—")
        nll_text = "—"
        if has_truth and np.isfinite(_num(cal.get("local_nll"))):
            nll_text = _fmt(cal.get("local_nll"), 3)
            pi95 = _num(cal.get("local_pi95_coverage"))
            if np.isfinite(pi95):
                nll_text += f" · PI {100.0 * pi95:.1f}%"
        def _median(field: str, digits: int = 3) -> str:
            block = unc.get(field) or {}
            return _fmt(block.get("median"), digits)

        rows.append([
            short_labels[key],
            str(profile.get("n", "—")),
            tm_text, lddt_text,
            f"{_median('global_epistemic')} / "
            f"{_median('global_aleatoric')}",
            f"{_median('local_epistemic')} / "
            f"{_median('local_aleatoric')}",
            f"{_fmt(coll.get('across_protein_global'), 3)} / "
            f"{_fmt(coll.get('pooled_residue'), 3)}",
            (f"{_fmt(cal.get('across_protein_rho_epi_vs_tm_err'), 3)} / "
             f"{_fmt(cal.get('pooled_residue_rho_local_epi_vs_lddt_err'), 3)}"
             if has_truth else "—"),
            auroc_text, nll_text,
        ])
    return render_summary_table(
        "4-Rung Distribution-Shift Summary", headers, rows,
        note=(
            "Rungs: ID (length-matched train subset), Near-OOD (valid), "
            "Post-2023 De Novo Far-OOD and Shuffled (unphysical control, "
            "ground-truth-free).  Values are per-protein medians of "
            "unbiased variances (Å²); full median [IQR] and mean are in "
            "shift_ladder_summary.json / .csv.  P/R = across-protein / "
            "pooled-residue; Error ρ P/R is Global Epi vs 1−TM (P) / Local "
            "Epi vs 1−Hard lDDT (R); Local NLL with 95% PI coverage."),
    )


_PLDDT_DIAGNOSTIC_NAMES = (
    "summary.json", "plddt_diagnostics_summary.json")


def _load_plddt_diagnostics(
    baselines_dir: Path | str | None,
) -> dict[str, Any] | None:
    """Read the persisted pLDDT diagnostics summary for a baselines run."""
    if baselines_dir is None:
        return None
    root = Path(baselines_dir) / "plddt_diagnostics"
    for name in _PLDDT_DIAGNOSTIC_NAMES:
        path = root / name
        if path.is_file():
            payload = _read_json(path)
            return payload if isinstance(payload, dict) else None
    direct = Path(baselines_dir) / "plddt_diagnostics_summary.json"
    if direct.is_file():
        payload = _read_json(direct)
        return payload if isinstance(payload, dict) else None
    return None


def _plddt_auroc_cell(
    plddt_diag: Mapping[str, Any] | None,
    head: str,
    key: str,
) -> str:
    if not isinstance(plddt_diag, Mapping):
        return "—"
    full = ((plddt_diag.get("shift_ladder") or {}).get(
        "ood_auroc_full") or {})
    value = ((full.get(head) or {}).get(key))
    num = _num(value)
    return _fmt(num, 3) if np.isfinite(num) else "—"


def _plddt_shift_calibration_table(
    plddt_diag: Mapping[str, Any] | None,
) -> str:
    if not isinstance(plddt_diag, Mapping):
        return ""
    shift = plddt_diag.get("shift_ladder") or {}
    id_split = shift.get("id_overlap_with_4000_cache") or {}
    rungs = shift.get("rungs") or {}

    def _cell(head: str, view: str) -> str:
        if view == "disjoint_id":
            block = ((id_split.get(head) or {}).get("disjoint") or {})
        else:
            block = (((rungs.get(view) or {}).get(head)) or {})
        bias = _num(block.get("signed_bias_residue"))
        ece = _num(block.get("ece10_residue"))
        if not (np.isfinite(bias) and np.isfinite(ece)):
            return "—"
        return f"{bias:+.3f} / {ece:.3f}"

    headers = [
        "Head", "ID disjoint (76)", "Near-OOD (174)",
        "Post-2023 De Novo (31)",
    ]
    rows = [
        ["pLDDT SF1", _cell("sf1", "disjoint_id"),
         _cell("sf1", "near_ood"), _cell("sf1", "denovo")],
        ["pLDDT SF2", _cell("sf2", "disjoint_id"),
         _cell("sf2", "near_ood"), _cell("sf2", "denovo")],
    ]
    return render_summary_table(
        "pLDDT Shift Calibration (signed bias / 10-bin ECE)", headers, rows,
        note=(
            "Residue-level signed bias mean(pLDDT − true Hard lDDT-Cα) / "
            "10-bin ECE.  pLDDT overconfidence grows from disjoint ID "
            "(+0.008 SF1) → Near-OOD (+0.111) → Post-2023 De Novo "
            "(+0.169, ≈+0.170), while shuffled controls drop predicted "
            "pLDDT to 0.566 (SF1)."),
    )


def _ood_matrix_table(
    summary: Mapping[str, Any],
    plddt_diag: Mapping[str, Any] | None = None,
) -> str:
    ood = summary.get("ood_auroc") or {}
    score_keys = (
        "global_epistemic", "local_epistemic", "global_aleatoric",
        "global_total", "epistemic_share",
    )
    headers = [
        "Comparison", "Global Epi", "Local Epi", "Global Ale",
        "Global Total", "Epi Share", "pLDDT SF1", "pLDDT SF2",
    ]
    pair_to_key = {
        ("id", "near_ood"): "ID_vs_NearOOD",
        ("id", "denovo"): "ID_vs_DeNovo",
        ("id", "shuffled"): "ID_vs_Shuffled",
        ("near_ood", "denovo"): "NearOOD_vs_DeNovo",
        ("near_ood", "shuffled"): "NearOOD_vs_Shuffled",
        ("denovo", "shuffled"): "DeNovo_vs_Shuffled",
    }
    subset_to_key = {
        "near_ood_solved": "ID_vs_NearOOD_Solved",
        "near_ood_failed": "ID_vs_NearOOD_Failed",
    }
    rows: list[list[str]] = []
    for item in ood.get("pairs") or []:
        if not isinstance(item, Mapping):
            continue
        scores = item.get("scores") or {}
        ref = str(item.get("reference") or "")
        other = str(item.get("other") or "")
        key = pair_to_key.get((ref, other), "")
        rows.append(
            [str(item.get("label") or "—")]
            + [_fmt_auroc_ci(scores.get(key2)) for key2 in score_keys]
            + [
                _plddt_auroc_cell(plddt_diag, "plddt_sf1", key),
                _plddt_auroc_cell(plddt_diag, "plddt_sf2", key),
            ]
        )
    subsets = ood.get("near_ood_subsets") or {}
    for key in ("near_ood_solved", "near_ood_failed"):
        block = subsets.get(key)
        if not isinstance(block, Mapping):
            continue
        scores = block.get("scores") or {}
        label = str(block.get("label") or key)
        n_other = block.get("n_other")
        if n_other is not None:
            label += f" (n={n_other})"
        pkey = subset_to_key.get(key, "")
        rows.append(
            [label]
            + [_fmt_auroc_ci(scores.get(sk)) for sk in score_keys]
            + [
                _plddt_auroc_cell(plddt_diag, "plddt_sf1", pkey),
                _plddt_auroc_cell(plddt_diag, "plddt_sf2", pkey),
            ]
        )
    note = (
        "AUROC [95% bootstrap CI] for separating rung pairs using each "
        "uncertainty score; 0.50 = chance.  Higher score is taken as "
        "evidence for the second rung.  The Near-OOD difficulty split "
        "compares Solved (TM Mean &gt;= 0.70) and Failed "
        "(TM Mean &lt; 0.50) subsets against ID.")
    if isinstance(plddt_diag, Mapping):
        note += (
            "  pLDDT columns use 1 − mean pLDDT (K=25 mean, ID all): SF1 "
            "flags Shuffled at 0.998 AUROC but is blind to Post-2023 "
            "De Novo at 0.500 and weak on Near-OOD at 0.615, vs Deep "
            "Ensemble Epi Share 0.817–0.838.")
    return render_summary_table(
        "OOD Detection AUROC Matrix", headers, rows, note=note)


def _sumo_tau_table(sumo_doc: Mapping[str, Any]) -> str:
    conditions = sumo_doc.get("tau_conditions") or {}
    keys = sorted(conditions, key=lambda k: _num(k))
    headers = [
        "τ", "TM Mean / Medoid / Hard lDDT-Cα",
        "ρ(NMR var, ale / epi)", "ρ(NMR RMSF, ale / epi)",
        "Flexible tails (NMR var / ale / epi / share)",
        "Rigid core (NMR var / ale / epi / share)",
    ]

    def _group_cell(group: Mapping[str, Any]) -> str:
        return (
            f"{_fmt(group.get('nmr_local_var_mean'), 3)} / "
            f"{_fmt(group.get('local_aleatoric_mean'), 3)} / "
            f"{_fmt(group.get('local_epistemic_mean'), 3)} / "
            f"{_fmt(group.get('epistemic_share_pct'), 1)}%")

    rows: list[list[str]] = []
    for key in keys:
        cond = conditions.get(key) or {}
        acc = cond.get("accuracy") or {}
        corr = cond.get("correlations") or {}
        rows.append([
            f"{_num(cond.get('tau')):g}",
            f"{_fmt(acc.get('tm_mean'), 3)} / "
            f"{_fmt(acc.get('tm_ens_medoid'), 3)} / "
            f"{_fmt(acc.get('lddt_ca_hard_mean'), 3)}",
            f"{_fmt(corr.get('nmr_local_var_vs_local_aleatoric'), 3)} / "
            f"{_fmt(corr.get('nmr_local_var_vs_local_epistemic'), 3)}",
            f"{_fmt(corr.get('nmr_rmsf_vs_local_aleatoric'), 3)} / "
            f"{_fmt(corr.get('nmr_rmsf_vs_local_epistemic'), 3)}",
            _group_cell(cond.get("flexible_tails") or {}),
            _group_cell(cond.get("rigid_core") or {}),
        ])
    return render_summary_table(
        "SUMO-1 (1A5R) Flexibility Summary — τ ∈ {0.01, 1.0, 1.5}",
        headers, rows,
        note=(
            "Flexible tails = top-25% experimental NMR RMSF residues; rigid "
            "core = bottom-50% iterative rigid-core residues.  Groups show "
            "NMR local variance (Å²) / predicted local aleatoric (Å²) / "
            "predicted local epistemic (Å²) / epistemic share (%).  τ=1.0 "
            "is the locked ladder temperature."),
    )


def build_shift_flexibility_section(
    shift_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    plddt_diagnostics: Mapping[str, Any] | None = None,
) -> ReportSection:
    """Headline section: 4-rung distribution shift and SUMO-1 flexibility."""
    shift_dir = Path(shift_dir)
    summary_path = shift_dir / "shift_ladder_summary.json"
    sumo_path = shift_dir / "sumo1_flexibility.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing shift-ladder summary: {summary_path}")
    if not sumo_path.is_file():
        raise FileNotFoundError(
            f"Missing SUMO-1 flexibility summary: {sumo_path}")
    summary = _read_json(summary_path)
    sumo_doc = _read_json(sumo_path)
    link_target = shift_dir / "sumo1_3d.html"
    link_href = (
        _relative_href(link_target, Path(out_dir))
        if out_dir is not None else link_target.name)
    rungs = summary.get("rungs") or {}
    pairs = _rung_pairs(summary)

    def _pair_auroc(a_key: str, b_key: str) -> str:
        item = pairs.get((a_key, b_key))
        if item is None:
            return "—"
        return _fmt_auroc_ci((item.get("scores") or {}).get("global_epistemic"))

    def _median(key: str, field: str) -> float:
        profile = rungs.get(key) or {}
        block = (profile.get("uncertainty") or {}).get(field) or {}
        return _num(block.get("median"))

    conditions = sumo_doc.get("tau_conditions") or {}
    cond = conditions.get("1") or conditions.get("1.0") or {}
    corr = cond.get("correlations") or {}
    flex = cond.get("flexible_tails") or {}
    core = cond.get("rigid_core") or {}
    denovo_cal = (rungs.get("denovo") or {}).get("error_calibration") or {}
    denovo_auroc = _fmt_value_ci(
        denovo_cal.get("auroc_tm50"), denovo_cal.get("auroc_tm50_ci"))
    takeaway = (
        f"Median Global Epistemic (U) moves ID "
        f"{_fmt(_median('id', 'global_epistemic'), 4)} → Near-OOD "
        f"{_fmt(_median('near_ood', 'global_epistemic'), 4)} → De Novo "
        f"{_fmt(_median('denovo', 'global_epistemic'), 4)} → Shuffled "
        f"{_fmt(_median('shuffled', 'global_epistemic'), 4)} Å²; OOD AUROC "
        f"for Global Epistemic is {_pair_auroc('id', 'near_ood')} "
        f"(ID vs Near-OOD), {_pair_auroc('id', 'denovo')} (ID vs De Novo) "
        f"and {_pair_auroc('id', 'shuffled')} (ID vs Shuffled).  On "
        f"Post-2023 De Novo chains, you can see error tracking is "
        f"preserved (protein ρ="
        f"{_fmt(denovo_cal.get('across_protein_rho_epi_vs_tm_err'), 3)}, "
        f"residue ρ="
        f"{_fmt(denovo_cal.get('pooled_residue_rho_local_epi_vs_lddt_err'), 3)}, "
        f"AUROC TM<0.5 {denovo_auroc})."
    )
    sumo_takeaway = (
        f"At τ=1.0, flexible tails carry NMR local variance "
        f"{_fmt(flex.get('nmr_local_var_mean'), 3)} Å² vs rigid core "
        f"{_fmt(core.get('nmr_local_var_mean'), 3)} Å²; predicted local "
        f"aleatoric {_fmt(flex.get('local_aleatoric_mean'), 3)} vs "
        f"{_fmt(core.get('local_aleatoric_mean'), 3)} Å², predicted local "
        f"epistemic {_fmt(flex.get('local_epistemic_mean'), 3)} vs "
        f"{_fmt(core.get('local_epistemic_mean'), 3)} Å² "
        f"(epistemic share {_fmt(flex.get('epistemic_share_pct'), 1)}% vs "
        f"{_fmt(core.get('epistemic_share_pct'), 1)}%).  Within-chain "
        f"Spearman ρ(NMR local var, local aleatoric)="
        f"{_fmt(corr.get('nmr_local_var_vs_local_aleatoric'), 3)}, "
        f"ρ(NMR local var, local epistemic)="
        f"{_fmt(corr.get('nmr_local_var_vs_local_epistemic'), 3)}, "
        f"ρ(NMR RMSF, local aleatoric)="
        f"{_fmt(corr.get('nmr_rmsf_vs_local_aleatoric'), 3)}, "
        f"ρ(NMR RMSF, local epistemic)="
        f"{_fmt(corr.get('nmr_rmsf_vs_local_epistemic'), 3)}."
    )
    section_ladder = render_section(
        "shift-ladder",
        "4-Rung Distribution Shift Ladder (ID → Near-OOD → De Novo → Shuffled)",
        _figure_card(
            _shift_ladder_figure(summary), div_id="fig-shift-ladder",
            title=(
                "4-Rung Distribution Shift Ladder — "
                "Global Epistemic vs. Global Aleatoric (U)"),
            note=(
                "Per-protein Global Epistemic (U) and Global Aleatoric (U) "
                "variances (Å², log scale) across ID → Near-OOD → Post-2023 "
                "De Novo Far-OOD → Shuffled.  Inset reports OOD-detection "
                "AUROC for Global Epistemic."),
        ) + _callout("Takeaway", takeaway),
    )
    section_error = render_section(
        "shift-error-tracking",
        "Error Tracking Across Shift Regimes",
        _figure_card(
            _shift_error_figure(summary), div_id="fig-shift-error",
            title=(
                "Folding Error vs. Global Epistemic (U) Across Shift Regimes"),
            note=(
                "Each point is one protein; colors denote ID, Near-OOD and "
                "Post-2023 De Novo Far-OOD.  Left: TM Mean; right: Hard "
                "lDDT-Cα.  The De Novo cloud tests whether epistemic "
                "uncertainty still ranks folding error on novel folds."),
        ),
    )
    section_tables = render_section(
        "shift-summary",
        "4-Rung Distribution-Shift Summary",
        _shift_summary_table(summary),
    )
    section_matrix = render_section(
        "ood-auroc-matrix",
        "OOD Detection AUROC Matrix",
        _ood_matrix_table(summary, plddt_diagnostics)
        + _plddt_shift_calibration_table(plddt_diagnostics),
    )
    prot = sumo_doc.get("protein") or {}
    sumo_link = (
        f'<p style="margin:0.5rem 0 0"><a href="{link_href}">'
        "Open the standalone 3D NMR vs. predicted ensemble superposition "
        "(sumo1_3d.html)</a></p>")
    section_sumo = render_section(
        "sumo1-flexibility",
        "Single-Protein Flexibility Case Study — Human SUMO-1 (1A5R)",
        _figure_card(
            _sumo_flexibility_figure(sumo_doc), div_id="fig-sumo1-flex",
            title="SUMO-1 (1A5R) 1D Flexibility Profile — τ = 1.0",
            note=(
                f"Human SUMO-1 (1A5R, chain {prot.get('chain', 'A')}, "
                f"L={prot.get('length')}, {prot.get('n_models')} NMR models; "
                f"max seq-id to train "
                f"{_fmt(prot.get('max_seq_id_to_train'), 3)}).  Shaded "
                "columns mark the rigid core (blue, bottom-50% iterative NMR "
                "RMSF) and flexible tails (orange, top-25% NMR RMSF)."),
        ) + sumo_link + _sumo_tau_table(sumo_doc)
        + _callout("SUMO-1 Takeaway", sumo_takeaway),
    )
    headline_html = (
        section_ladder + section_error + section_tables
        + section_matrix + section_sumo)
    tau_summary = {
        key: {
            kk: vv for kk, vv in (value or {}).items() if kk != "profiles"
        }
        for key, value in conditions.items()
    }
    summary_data = {
        "rungs": {
            key: {
                kk: vv for kk, vv in (profile or {}).items()
                if kk != "per_protein"
            }
            for key, profile in rungs.items()
        },
        "plddt_shift_ladder": (
            plddt_diagnostics.get("shift_ladder")
            if isinstance(plddt_diagnostics, Mapping) else None),
        "ood_auroc": summary.get("ood_auroc"),
        "sumo1": {"protein": prot, "tau_conditions": tau_summary},
    }
    return ReportSection(
        id="distribution-shift-flexibility",
        nav_label="Distribution Shift & Flexibility",
        title="Distribution Shift & Flexibility",
        summary_data=summary_data,
        headline_html=headline_html,
        appendix_html="",
        used_terms=_used_terms(headline_html),
    )


_BASELINE_ORDER: tuple[tuple[str, str, str], ...] = (
    ("deep_ensemble", "Deep Ensemble (Epistemic)", "#2b6cb0"),
    ("single_model", "Single-Model Spread (K=250)", "#c0392b"),
    ("mc_dropout", "Locked-Mask MC Dropout", "#dd6b20"),
    ("plddt_sf1_k25", "Frozen-Trunk pLDDT SF1", "#805ad5"),
    ("plddt_sf2_k25", "Frozen-Trunk pLDDT SF2", "#2f855a"),
)
_BASELINE_SHORT = {
    "deep_ensemble": "Deep",
    "single_model": "Single",
    "mc_dropout": "MC",
    "plddt_sf1_k1": "SF1 K=1",
    "plddt_sf1_k25": "SF1",
    "plddt_sf2_k1": "SF2 K=1",
    "plddt_sf2_k25": "SF2",
}


def _baseline_methods(
    summary: Mapping[str, Any],
) -> Mapping[str, Any]:
    methods = summary.get("methods")
    return methods if isinstance(methods, Mapping) else {}


def _baseline_summary(
    summary: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    entry = _baseline_methods(summary).get(key)
    if not isinstance(entry, Mapping):
        return {}
    block = entry.get("summary")
    return block if isinstance(block, Mapping) else {}


def _baseline_selective_figure(summary: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    methods = _baseline_methods(summary)
    random_oracle = summary.get("random_oracle_curves") or {}
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.11,
        subplot_titles=(
            "Protein — Selective Risk (1 − TM Mean)",
            "Residue — Selective Risk (1 − Hard lDDT-Cα)"))
    for col, curve_key in ((1, "protein"), (2, "residue")):
        for key, label, color in _BASELINE_ORDER:
            entry = methods.get(key) or {}
            curve = (entry.get("curves") or {}).get(curve_key) or {}
            cov = curve.get("coverage") or []
            risk = curve.get("risk") or []
            if not cov or not risk:
                continue
            fig.add_trace(
                go.Scatter(
                    x=cov, y=risk, mode="lines", name=label,
                    legendgroup=key, showlegend=(col == 1),
                    line=dict(color=color, width=2.2),
                    hovertemplate=(
                        f"{label}<br>coverage=%{{x:.2f}}"
                        "<br>selective risk=%{y:.3f}<extra></extra>"),
                ), row=1, col=col)
        for kind, label, color, dash in (
            ("random", "Random", "#a0aec0", "dot"),
            ("oracle", "Oracle", "#1a202c", "dash"),
        ):
            curve = (random_oracle.get(curve_key) or {}).get(kind) or {}
            cov = curve.get("coverage") or []
            risk = curve.get("risk") or []
            if not cov or not risk:
                continue
            fig.add_trace(
                go.Scatter(
                    x=cov, y=risk, mode="lines", name=label,
                    legendgroup=kind, showlegend=(col == 1),
                    line=dict(color=color, width=1.6, dash=dash),
                    hovertemplate=(
                        f"{label}<br>coverage=%{{x:.2f}}"
                        "<br>selective risk=%{y:.3f}<extra></extra>"),
                ), row=1, col=col)
        fig.update_xaxes(
            title_text="Coverage", range=[0.0, 1.0], automargin=True,
            row=1, col=col)
    fig.update_yaxes(
        title_text="Selective risk (lower is better)", automargin=True,
        row=1, col=1)
    fig.update_layout(
        height=470, margin=dict(l=70, r=25, t=55, b=85),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.22))
    return fig


def _baseline_failure_figure(summary: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    methods = _baseline_methods(summary)
    fig = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.09,
        subplot_titles=(
            "Protein ROC (TM < 0.50)",
            "Residue ROC (Hard lDDT-Cα < 0.60)",
            "pLDDT Reliability (K=25 mean)"))
    for col, roc_key in ((1, "tm50"), (2, "res_lddt60")):
        for key, label, color in _BASELINE_ORDER:
            roc = ((methods.get(key) or {}).get("roc") or {}).get(
                roc_key) or {}
            fpr = roc.get("fpr") or []
            tpr = roc.get("tpr") or []
            if not fpr or not tpr:
                continue
            fig.add_trace(
                go.Scatter(
                    x=fpr, y=tpr, mode="lines", name=label,
                    legendgroup=key, showlegend=(col == 1),
                    line=dict(color=color, width=2.0),
                    hovertemplate=(
                        f"{label}<br>FPR=%{{x:.3f}}"
                        "<br>TPR=%{y:.3f}<extra></extra>"),
                ), row=1, col=col)
        fig.add_trace(
            go.Scatter(
                x=[0.0, 1.0], y=[0.0, 1.0], mode="lines",
                name="Chance", legendgroup="chance",
                showlegend=(col == 1),
                line=dict(color="#a0aec0", width=1.2, dash="dash"),
                hoverinfo="skip"),
            row=1, col=col)
        lines = []
        for key, label, _color in _BASELINE_ORDER:
            roc = ((methods.get(key) or {}).get("roc") or {}).get(
                roc_key) or {}
            auc = _num(roc.get("auc"))
            if np.isfinite(auc):
                lines.append(
                    f"{_BASELINE_SHORT.get(key, label)}: {auc:.3f}")
        if lines:
            xref = "x domain" if col == 1 else f"x{col} domain"
            yref = "y domain" if col == 1 else f"y{col} domain"
            fig.add_annotation(
                text="<br>".join(lines), xref=xref, yref=yref,
                x=0.98, y=0.04, xanchor="right", yanchor="bottom",
                showarrow=False, align="right",
                font=dict(size=9, color="#3b4252"),
                bgcolor="rgba(255,255,255,0.88)",
                bordercolor="#d8dee9", borderwidth=1, borderpad=3)
        fig.update_xaxes(
            title_text="False positive rate", range=[0.0, 1.0],
            automargin=True, row=1, col=col)
        fig.update_yaxes(
            title_text="True positive rate", range=[0.0, 1.0],
            automargin=True, row=1, col=col)
    plddt_block = summary.get("plddt") or {}
    calibration = plddt_block.get("calibration") or {}
    for head, label, color in (
        ("sf1", "pLDDT SF1", "#805ad5"),
        ("sf2", "pLDDT SF2", "#2f855a"),
    ):
        cal = ((calibration.get(head) or {}).get("k25") or {}).get(
            "residue") or {}
        bins = cal.get("bins") or []
        xs, ys = [], []
        for item in bins:
            if not isinstance(item, Mapping) or int(
                    item.get("count", 0) or 0) <= 0:
                continue
            mp = _num(item.get("mean_pred"))
            mt = _num(item.get("mean_true"))
            if np.isfinite(mp) and np.isfinite(mt):
                xs.append(mp)
                ys.append(mt)
        ece = _num(cal.get("ece"))
        name = (
            f"{label} (ECE {ece:.3f})" if np.isfinite(ece)
            else label)
        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys, mode="lines+markers", name=name,
                    legendgroup=head, showlegend=True,
                    line=dict(color=color, width=1.8),
                    marker=dict(size=7, color=color),
                    hovertemplate=(
                        f"{label}<br>predicted=%{{x:.3f}}"
                        "<br>observed=%{y:.3f}<extra></extra>"),
                ), row=1, col=3)
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0], y=[0.0, 1.0], mode="lines",
            name="Identity", legendgroup="identity",
            showlegend=False,
            line=dict(color="#1a202c", width=1.2, dash="dash"),
            hoverinfo="skip"),
        row=1, col=3)
    fig.update_xaxes(
        title_text="Predicted pLDDT", range=[0.0, 1.0], automargin=True,
        row=1, col=3)
    fig.update_yaxes(
        title_text="Observed Hard lDDT-Cα", range=[0.0, 1.0],
        automargin=True, row=1, col=3)
    fig.update_layout(
        height=450, margin=dict(l=65, r=25, t=55, b=90),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.24))
    return fig


def _baseline_rerank_figure(summary: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go

    plddt_block = summary.get("plddt") or {}
    plddt_summary = plddt_block.get("summary") or {}
    shared = plddt_summary.get("shared") or {}
    reranking = plddt_block.get("reranking") or {}
    tm_mean = _num(shared.get("tm_mean_250"))
    tm_ens = _num(shared.get("tm_ens_medoid"))
    tm_oracle = _num(shared.get("tm_oracle_250"))
    tm_sf1 = _num(
        (reranking.get("sf1") or {}).get("tm_reranked_mean"))
    tm_sf2 = _num(
        (reranking.get("sf2") or {}).get("tm_reranked_mean"))
    labels = [
        "Single-Draw Mean", "Ens-Medoid",
        "pLDDT SF1 Reranked", "pLDDT SF2 Reranked", "Oracle-250",
    ]
    values = [tm_mean, tm_ens, tm_sf1, tm_sf2, tm_oracle]
    colors = ["#718096", "#2b6cb0", "#805ad5", "#2f855a", "#1a202c"]
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        text=[_fmt(v, 3) for v in values], textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>TM Mean = %{y:.4f}<extra></extra>",
    ))
    finite = [v for v in values if np.isfinite(v)]
    if finite:
        lo = max(0.0, min(finite) - 0.05)
        hi = min(1.0, max(finite) + 0.07)
        fig.update_yaxes(range=[lo, hi])
    fig.update_layout(
        height=420, margin=dict(l=65, r=25, t=50, b=80),
        paper_bgcolor="white", plot_bgcolor="white",
        yaxis_title="TM Mean (SO(3))", showlegend=False)
    if np.isfinite(tm_oracle) and np.isfinite(tm_ens) and (
            tm_oracle > tm_ens):
        headroom = tm_oracle - tm_ens
        parts = []
        if np.isfinite(tm_sf1):
            parts.append(
                f"SF1 recovers {100.0 * (tm_sf1 - tm_ens) / headroom:.0f}%")
        if np.isfinite(tm_sf2):
            parts.append(
                f"SF2 recovers {100.0 * (tm_sf2 - tm_ens) / headroom:.0f}%")
        if parts:
            fig.add_annotation(
                text=(
                    f"Oracle headroom: {headroom:+.3f} TM<br>"
                    + " · ".join(parts)),
                xref="paper", yref="paper", x=0.01, y=0.97,
                xanchor="left", yanchor="top", showarrow=False,
                align="left", font=dict(size=11, color="#3b4252"),
                bgcolor="rgba(255,255,255,0.88)",
                bordercolor="#d8dee9", borderwidth=1, borderpad=4)
    return fig


def _baseline_calibration_cell(
    summary: Mapping[str, Any], key: str
) -> str:
    s = _baseline_summary(summary, key)
    family = ((_baseline_methods(summary).get(key) or {}).get("family"))
    if family == "plddt":
        return (
            f"{_fmt(s.get('plddt_residue_mae'), 3)} / "
            f"{_fmt(s.get('plddt_residue_ece'), 3)}")
    pi95 = _num(s.get("local_nll_pi95"))
    pi_text = (
        f"{100.0 * pi95:.1f}%" if np.isfinite(pi95) else "—")
    return (
        f"{_fmt(s.get('local_nll'), 3)} [{pi_text}] / "
        f"{_fmt(s.get('local_nll_cal'), 3)}")


def _baselines_benchmark_table(summary: Mapping[str, Any]) -> str:
    headers = [
        "Method", "TM (Mean / Selected)", "Hard lDDT",
        "Prot. ρ", "Pooled ρ", "Within ρ",
        "Retained TM @ 80%", "E-AURC (Prot / Res)",
        "AUROC (TM<0.50 / Res lDDT<0.60)",
        "Calibration (NLL [PI95] / CV-Cal · MAE / ECE)",
    ]
    rows: list[list[str]] = []
    for key, _label, _color in (
        ("deep_ensemble", "", ""),
        ("single_model", "", ""),
        ("mc_dropout", "", ""),
        ("plddt_sf1_k1", "", ""),
        ("plddt_sf1_k25", "", ""),
        ("plddt_sf2_k1", "", ""),
        ("plddt_sf2_k25", "", ""),
    ):
        entry = _baseline_methods(summary).get(key)
        if not isinstance(entry, Mapping):
            continue
        s = _baseline_summary(summary, key)
        rows.append([
            str(entry.get("label") or key),
            f"{_fmt(s.get('tm_mean'), 3)} / "
            f"{_fmt(s.get('tm_selected'), 3)}",
            _fmt(s.get("hard_lddt_mean"), 3),
            _fmt(s.get("across_protein_rho"), 3),
            _fmt(s.get("pooled_residue_rho"), 3),
            _fmt(s.get("within_chain_median_rho"), 3),
            _fmt(s.get("retained_tm_80"), 3),
            f"{_fmt(s.get('protein_e_aurc'), 3)} / "
            f"{_fmt(s.get('residue_e_aurc'), 3)}",
            f"{_fmt(s.get('auroc_tm50'), 3)} / "
            f"{_fmt(s.get('auroc_res_lddt60'), 3)}",
            _baseline_calibration_cell(summary, key),
        ])
    return '<div class="baselines-wide">' + render_summary_table(
        "Four-Way UQ Benchmark (valid, τ = 1.0, N = 174)", headers, rows,
        note=(
            "TM Selected = Deep Ensemble / MC Dropout Ens-Medoid, "
            "Single-Model Medoid, pLDDT pLDDT-selected draw.  "
            "Lower E-AURC is better.  Calibration column: distance-UQ "
            "rows show Local Gaussian NLL [95% PI coverage] / 5-fold "
            "CV-calibrated NLL; pLDDT rows show residue-level MAE / "
            "10-bin ECE.  All rows use the same 174 valid monomers at "
            "τ = 1.0."),
    ) + "</div>"


def _baselines_failure_table(summary: Mapping[str, Any]) -> str:
    headers = [
        "Protein (L)", "TM / Hard lDDT-Cα", "Deep Epi / Ale",
        "Single Spread", "MC Epi / Ale", "pLDDT SF1 (K=25)",
        "pLDDT SF2 (K=25)", "Flagged (top-quartile uncertainty)",
    ]
    rows: list[list[str]] = []
    failure_block = summary.get("failures") or {}
    for row in failure_block.get("rows") or []:
        if not isinstance(row, Mapping):
            continue
        entries = row.get("methods") or {}

        def _entry(key: str) -> Mapping[str, Any]:
            item = entries.get(key)
            return item if isinstance(item, Mapping) else {}

        def _epi_ale(key: str) -> str:
            item = _entry(key)
            epi = item.get("global_epistemic")
            ale = item.get("global_aleatoric")
            if epi is None:
                epi = item.get("uncertainty")
            return f"{_fmt(epi, 3)} / {_fmt(ale, 3)}"

        def _plddt_cell(key: str) -> str:
            item = _entry(key)
            val = item.get("plddt_protein")
            if val is None:
                val = 1.0 - _num(item.get("uncertainty"))
            return _fmt(val, 3)

        flagged = [
            _BASELINE_SHORT.get(key, key)
            for key in (
                "deep_ensemble", "single_model", "mc_dropout",
                "plddt_sf1_k25", "plddt_sf2_k25")
            if bool(_entry(key).get("flagged"))
        ]
        stem = Path(str(row.get("id", "?"))).stem
        rows.append([
            f"{stem} · {row.get('chain', '')} "
            f"(L={row.get('length', '—')})",
            f"{_fmt(row.get('tm_mean'), 3)} / "
            f"{_fmt(row.get('hard_lddt'), 3)}",
            _epi_ale("deep_ensemble"),
            _fmt(_entry("single_model").get("uncertainty"), 3),
            _epi_ale("mc_dropout"),
            _plddt_cell("plddt_sf1_k25"),
            _plddt_cell("plddt_sf2_k25"),
            ", ".join(flagged) if flagged else "—",
        ])
    return render_summary_table(
        "Extended-Chain & Top Failure Comparison", headers, rows,
        note=(
            "3g2b-1 and 7vz2-1 plus the next top overconfident failures "
            "ranked by Deep Ensemble rank gap.  pLDDT cells show the "
            "predicted protein pLDDT confidence (higher is better; "
            "flagged via 1 − pLDDT).  Flagged = protein uncertainty in "
            "the top quartile (≥75th percentile) of the 174 valid "
            "proteins; a dash means all methods missed the failure."),
    )


def _baselines_takeaway(summary: Mapping[str, Any]) -> str:
    deep = _baseline_summary(summary, "deep_ensemble")
    single = _baseline_summary(summary, "single_model")
    mc = _baseline_summary(summary, "mc_dropout")
    sf1 = _baseline_summary(summary, "plddt_sf1_k25")
    sf2 = _baseline_summary(summary, "plddt_sf2_k25")
    plddt_block = summary.get("plddt") or {}
    shared = (plddt_block.get("summary") or {}).get("shared") or {}
    reranking = plddt_block.get("reranking") or {}
    tm_ens = _num(shared.get("tm_ens_medoid"))
    tm_oracle = _num(shared.get("tm_oracle_250"))
    tm_sf1 = _num((reranking.get("sf1") or {}).get("tm_reranked_mean"))
    tm_sf2 = _num((reranking.get("sf2") or {}).get("tm_reranked_mean"))
    return (
        f"Deep Ensemble protein E-AURC {_fmt(deep.get('protein_e_aurc'), 3)} "
        f"vs Single-Model {_fmt(single.get('protein_e_aurc'), 3)}, "
        f"MC Dropout {_fmt(mc.get('protein_e_aurc'), 3)}, pLDDT SF1 "
        f"{_fmt(sf1.get('protein_e_aurc'), 3)} and pLDDT SF2 "
        f"{_fmt(sf2.get('protein_e_aurc'), 3)}; pooled residue ρ "
        f"{_fmt(deep.get('pooled_residue_rho'), 3)} vs "
        f"{_fmt(single.get('pooled_residue_rho'), 3)} / "
        f"{_fmt(mc.get('pooled_residue_rho'), 3)} / "
        f"{_fmt(sf1.get('pooled_residue_rho'), 3)} / "
        f"{_fmt(sf2.get('pooled_residue_rho'), 3)}.  At the same 250-draw "
        f"budget, pLDDT reranking reaches TM {_fmt(tm_sf1, 3)} (SF1) and "
        f"{_fmt(tm_sf2, 3)} (SF2) vs Ens-Medoid {_fmt(tm_ens, 3)} and "
        f"Oracle-250 {_fmt(tm_oracle, 3)}; see the failure table for "
        "extended-chain overconfidence.")


def _baselines_plddt_diagnostics_text(
    diagnostics: Mapping[str, Any] | None,
) -> str:
    if not isinstance(diagnostics, Mapping):
        return ""
    reranking = (
        (diagnostics.get("reranking") or {}).get(
            "within_protein_rank_correlations") or {})

    def _rho(head: str, setting: str) -> float:
        return _num(
            ((((reranking.get(head) or {}).get(setting) or {}).get(
                "rho_tm") or {}).get("mean")))

    own_sf1 = _rho("sf1", "single_model_k250")
    deep_sf1 = _rho("sf1", "deep_ensemble_250")
    own_sf2 = _rho("sf2", "single_model_k250")
    deep_sf2 = _rho("sf2", "deep_ensemble_250")
    ablations = (
        (diagnostics.get("sf2_ablations") or {}).get(
            "valid_k25_metrics") or {})
    pair = ablations.get("sf2_pair") or {}
    flow = ablations.get("sf2_flow_only") or {}
    sentences = []
    if np.isfinite(own_sf1) and np.isfinite(deep_sf1):
        sentences.append(
            "Same-model K=250 reranking rules out cross-member latent "
            "mismatch as the main bottleneck: within-protein "
            f"ρ(TM) = {own_sf1:.3f} scoring model_00's own draws vs. "
            f"{deep_sf1:.3f} cross-member "
            f"(SF2 {own_sf2:.3f} vs. {deep_sf2:.3f}).")
    if np.isfinite(_num(pair.get("protein_rho"))) and np.isfinite(
            _num(flow.get("protein_rho"))):
        sentences.append(
            "Removing h_enc (sf2_flow_only) rescues SF2 ranking "
            f"(Protein ρ {_num(pair.get('protein_rho')):.3f} → "
            f"{_num(flow.get('protein_rho')):.3f}, "
            f"AUROC(TM<0.50) {_num(pair.get('auroc_tm50')):.3f} → "
            f"{_num(flow.get('auroc_tm50')):.3f}), confirming "
            "h_enc + pair-track sequence memorization rather than a "
            "numerical/masking bug.")
    return " ".join(sentences)


def build_baselines_section(baselines_dir: Path | str) -> ReportSection:
    """Headline section: four-way UQ baselines + pLDDT reliability."""
    baselines_dir = Path(baselines_dir)
    summary_path = baselines_dir / "comparison_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing baselines comparison summary: {summary_path}")
    summary = _read_json(summary_path)
    diag = _load_plddt_diagnostics(baselines_dir)
    diag_text = _baselines_plddt_diagnostics_text(diag)
    fig_selective = _baseline_selective_figure(summary)
    fig_failure = _baseline_failure_figure(summary)
    fig_rerank = _baseline_rerank_figure(summary)
    diag_callout = (
        _callout("pLDDT Diagnostics", diag_text) if diag_text else "")
    section_bench = render_section(
        "uq-baselines",
        "Four-Way UQ Baselines (valid, τ = 1.0)",
        _baselines_benchmark_table(summary)
        + _callout("Baselines Takeaway", _baselines_takeaway(summary))
        + diag_callout,
    )
    section_selective = render_section(
        "baselines-selective",
        "Baselines — Selective Prediction (Risk–Coverage)",
        _figure_card(
            fig_selective, div_id="fig-baselines-selective",
            title="Protein & Residue Risk–Coverage (τ = 1.0)",
            note=(
                "Overlaid selective-risk curves for Deep Ensemble "
                "(epistemic), Single-Model Spread (K=250), Locked-Mask MC "
                "Dropout, Frozen-Trunk pLDDT SF1 and pLDDT SF2 (1 − pLDDT), "
                "Random and Oracle.  Lower risk at a given coverage is "
                "better; the Oracle curve sorts by true error."),
        ),
    )
    section_failure = render_section(
        "baselines-failure",
        "Baselines — Failure Detection & pLDDT Calibration",
        _figure_card(
            fig_failure, div_id="fig-baselines-failure",
            title=(
                "High-Error ROC Curves & pLDDT Reliability Diagram"),
            note=(
                "Left/centre: overlaid ROC curves for flagging high-error "
                "proteins (TM < 0.50) and residues (Hard lDDT-Cα < 0.60); "
                "inset lists AUROC per method.  Right: 10-bin reliability "
                "diagram of predicted pLDDT vs observed Hard lDDT-Cα for "
                "both heads (K=25 mean), with the dashed identity line and "
                "ECE in the legend."),
        ),
    )
    section_rerank = render_section(
        "baselines-reranking",
        "Baselines — Deep Ensemble Reranking & Extended-Chain Check",
        _figure_card(
            fig_rerank, div_id="fig-baselines-rerank",
            title=(
                "Deep Ensemble 250-Draw Reranking vs. Ens-Medoid & Oracle"),
            note=(
                "TM score of the Deep Ensemble single-draw mean, pairwise "
                "Ens-Medoid, pLDDT-SF1/SF2 top-1 reranked draw among all "
                "250 draws, and the Oracle-250 best draw."),
        ) + _baselines_failure_table(summary),
    )
    headline_html = (
        section_bench + section_selective + section_failure
        + section_rerank)
    compact_methods = {
        key: {
            "label": entry.get("label"),
            "family": entry.get("family"),
            "n_draws": entry.get("n_draws"),
            "summary": entry.get("summary"),
        }
        for key, entry in _baseline_methods(summary).items()
        if isinstance(entry, Mapping)
    }
    summary_data = {
        "methods": compact_methods,
        "paired_bootstrap": summary.get("paired_bootstrap"),
        "plddt": summary.get("plddt"),
        "failures": summary.get("failures"),
        "source_dirs": summary.get("source_dirs"),
    }
    return ReportSection(
        id="uq-baselines",
        nav_label="Four-Way UQ Baselines",
        title="Four-Way UQ Baselines",
        summary_data=summary_data,
        headline_html=headline_html,
        appendix_html="",
        used_terms=_used_terms(headline_html),
    )


def build_test_evaluation_section(test_dir: Path | str) -> ReportSection:
    """Reserved hook for the held-out ``test`` evaluation section."""
    raise NotImplementedError(
        f"Held-out test evaluation has not been implemented yet; cannot "
        f"consume {test_dir}.")


_OPTIONAL_SECTIONS: tuple[
    tuple[str, str,
          Callable[[Path | str], ReportSection]], ...
] = (
    ("shift_dir", "shift", build_shift_flexibility_section),
    ("baselines_dir", "baselines", build_baselines_section),
    ("test_dir", "test", build_test_evaluation_section),
)


# ---------------------------------------------------------------------------
# Appendix
# ---------------------------------------------------------------------------


def _finite_k_bullet(method_sanity: Mapping[str, Any]) -> str:
    finite = method_sanity.get("finite_k") or {}
    by_k = finite.get("global") or {}
    parts: list[str] = []
    for k in ("2", "5", "10", "25"):
        item = by_k.get(k)
        if not isinstance(item, Mapping):
            continue
        parts.append(
            f"K_s={k}: {_fmt(item.get('unbiased'), 3)} unbiased vs "
            f"{_fmt(item.get('plugin'), 3)} plug-in Å²")
    clipped = method_sanity.get("zero_clipped") or []
    late = [
        c for c in clipped if _num(c.get("tau")) >= 1.5
    ]
    early = [
        c for c in clipped if _num(c.get("tau")) < 1.5
    ]
    early_max = max(
        (_num(c.get("global_pct")) for c in early), default=float("nan"))
    late_text = ", ".join(
        f"τ={_num(c.get('tau')):g}: {_fmt(c.get('global_pct'), 1)}%"
        for c in late
    )
    return (
        "Finite-K unbiased vs. plug-in global epistemic: "
        + "; ".join(parts)
        + f". Zero-clipped pairs stay ≤ {_fmt(early_max, 1)}% for τ < 1.5 "
        + f"and reach {late_text} (the max(0, ·) Jensen clipping only "
          "matters past τ ≥ 2.0)."
    )


def _m_ablation_bullet(method_sanity: Mapping[str, Any]) -> str:
    rows = list(method_sanity.get("m_ablation") or [])
    if not rows:
        return "M-scaling: not computed for this run."
    parts = ", ".join(
        f"M={int(r.get('M_s'))}: ρ {_fmt(r.get('rho_mean'), 3)}"
        + (f" ± {_fmt(r.get('rho_std'), 3)}"
           if _num(r.get("rho_std")) > 0 else "")
        for r in rows
    )
    saturation = None
    target = _num(rows[-1].get("rho_mean"))
    for r in rows:
        if (
            np.isfinite(target)
            and abs(_num(r.get("rho_mean")) - target) <= 0.01
        ):
            saturation = int(r.get("M_s"))
            break
    sat_text = (
        f" — ranking saturates at M ≥ {saturation}"
        if saturation is not None else "")
    return (
        f"M = 2..{int(rows[-1].get('M_s'))} stability of the protein "
        f"ranking ρ(global epi, 1 − TM Mean): {parts}{sat_text}."
    )


def _floor_bullet(method_sanity: Mapping[str, Any]) -> str:
    floor = method_sanity.get("nll_floor_sensitivity") or {}
    parts: list[str] = []
    for region in ("local", "global"):
        block = floor.get(region) or {}
        if not isinstance(block, Mapping) or not block:
            continue
        values = " / ".join(
            f"{k}: {_fmt(block[k], 3)}"
            for k in sorted(block, key=lambda s: float(s)))
        parts.append(f"{region} NLL ({values})")
    if not parts:
        return "NLL variance-floor sensitivity: not available."
    return (
        "NLL variance-floor sensitivity ε ∈ {1e-4, 1e-2, 1e-1} Å² on the "
        "cold reference: " + "; ".join(parts) + "."
    )


def _method_sanity_html(method_sanity: Mapping[str, Any]) -> str:
    flip = method_sanity.get("mirror_flip") or {}
    negative = method_sanity.get("negative_within_chain_rho") or {}
    bullets = [
        _finite_k_bullet(method_sanity),
        (
            f"Mirror-flip concentration: "
            f"{_fmt(flip.get('chains_at_zero_pct'), 1)}% of "
            f"{flip.get('n_chains', '—')} chains have 0% mirror flips "
            f"(mean M×K flip rate "
            f"{_fmt(flip.get('mean_flip_pct'), 1)}%)."
        ),
        (
            f"Negative within-chain ρ is confined to "
            f"{negative.get('n_chains', '—')} chains (all TM < "
            f"{_fmt(negative.get('max_tm'), 2)}, global epistemic ≥ "
            f"{_fmt(negative.get('min_global_epi'), 2)} Å²)."
        ),
        _m_ablation_bullet(method_sanity),
        _floor_bullet(method_sanity),
    ]
    items = "".join(
        f"<li>{_decorate_text(text)}</li>" for text in bullets)
    return (
        "<h3>Methodological Sanity Checks</h3>"
        f"<ul>{items}</ul>"
    )


def _relative_href(target: Path, out_dir: Path) -> str:
    try:
        return os.path.relpath(str(target), str(out_dir))
    except ValueError:
        return str(target)


def _linked_artifacts_html(
    out_dir: Path,
    analyses: Sequence[ConditionAnalysis],
    n_proteins: int | None = None,
) -> str:
    entries = []
    for name, description, rows in (
        ("study_summary.json",
         "Canonical machine-readable bundle for this study report", None),
        ("study_summary.csv",
         "Flat per-condition headline metrics", len(analyses)),
        ("failure_autopsy.json",
         "Failure-autopsy medians, length stratification and all-protein "
         "records", None),
        ("failure_autopsy.csv",
         "All-protein geometry and failure-autopsy fields", n_proteins),
        ("study_manifest.json",
         "Run command, prerequisites, git commit and condition status",
         None),
    ):
        path = out_dir / name
        entries.append({
            "name": name,
            "href": name,
            "description": description,
            "rows": rows,
            "size": _file_size_text(path) if path.is_file() else "—",
        })
    card = render_raw_data_card(entries)
    links: list[str] = []
    for analysis in analyses:
        ens_report = analysis.path / "ensemble_report.html"
        cal_report = (
            analysis.path / "calibration_report" / "calibration_report.html")
        parts = []
        if ens_report.is_file():
            parts.append(
                f'<a href="{_relative_href(ens_report, out_dir)}">'
                "ensemble_report.html</a>")
        if cal_report.is_file():
            parts.append(
                f'<a href="{_relative_href(cal_report, out_dir)}">'
                "calibration_report.html</a>")
        if parts:
            links.append(
                f"<li><b>{analysis.ref.run_name}</b> — "
                + " · ".join(parts) + "</li>")
    run_links = (
        "<h3>Per-Run Sub-Reports</h3><ul>" + "".join(links) + "</ul>"
        if links else "")
    return card + run_links


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------


def _strip_tags(value: str) -> str:
    out: list[str] = []
    depth = 0
    for char in value:
        if char == "<":
            depth += 1
        elif char == ">":
            depth = max(depth - 1, 0)
        elif depth == 0:
            out.append(char)
    return "".join(out)


def _section_anchors(html_fragment: str) -> list[tuple[str, str]]:
    import html as html_module
    import re

    anchors: list[tuple[str, str]] = []
    for match in re.finditer(
        r'<section id="([^"]+)"><h2>(.*?)</h2>', html_fragment, re.S
    ):
        anchor = html_module.unescape(match.group(1))
        label = html_module.unescape(
            _strip_tags(match.group(2)))
        label = " ".join(label.split())
        anchors.append((anchor, label))
    return anchors


def _kpi_rows(
    analyses: Sequence[ConditionAnalysis],
    cold: ConditionAnalysis,
    headline: Mapping[str, Any],
) -> list[tuple[str, str, str]]:
    scope = headline.get("scope") or {}
    sel = headline.get("selective_prediction") or {}
    ensemble = headline.get("ensemble_vs_single") or {}
    best = headline.get("best_local_nll") or {}
    coll = headline.get("collinearity") or {}
    scope_value = (
        f"M={scope.get('M')} · K={scope.get('K')} · "
        f"{scope.get('n_conditions')} τ · N={scope.get('N')} valid")
    selective_value = (
        f"Retained TM @ 80% = {_fmt(sel.get('retained_tm_80'), 3)}")
    selective_hint = (
        f"vs {_fmt(sel.get('raw_tm'), 3)} raw / "
        f"{_fmt(sel.get('oracle_tm_80'), 3)} oracle · AUROC "
        f"{_fmt(sel.get('auroc_tm50_min'), 3)}–"
        f"{_fmt(sel.get('auroc_tm50_max'), 3)}")
    ensemble_value = (
        f"Raw NLL {_fmt(ensemble.get('global_nll_ratio'), 1)}× / "
        f"{_fmt(ensemble.get('local_nll_ratio'), 1)}× lower")
    ensemble_hint = (
        f"global / local vs Single-Model at τ={cold.ref.tau_label} · "
        f"within-chain ρ {_signed(ensemble.get('within_chain_rho_diff'))}")
    if best:
        local_nll_value = (
            f"{_fmt(best.get('nll'), 3)} nats @ "
            f"τ={_tau_text(best.get('tau'))}")
        local_nll_hint = (
            f"RMS z {_fmt(best.get('rms_z'), 2)} · 95% PI "
            f"{_fmt(best.get('pi95_coverage'), 3)} · α "
            f"{_fmt(best.get('alpha_mean'), 2)} · Homoscedastic "
            f"{_fmt(best.get('homoscedastic_nll'), 2)}")
    else:
        local_nll_value = "—"
        local_nll_hint = ""
    collinearity_value = (
        f"Pooled ρ(epi, ale): {_fmt(coll.get('cold_pooled'), 3)} → "
        f"{_fmt(coll.get('min_pooled'), 3)}")
    collinearity_hint = (
        f"min @ τ={_tau_text(coll.get('min_tau'))}"
        if coll.get("min_tau") is not None else "")
    return [
        ("Evaluation Scope", scope_value,
         f"S={scope.get('steps')} · split={scope.get('split')} · "
         f"cold τ={cold.ref.tau_label}"),
        ("Selective Prediction", selective_value, selective_hint),
        (f"Ensemble vs. Single-Model (τ={cold.ref.tau_label})",
         ensemble_value, ensemble_hint),
        ("Peak Raw Local NLL Calibration", local_nll_value,
         local_nll_hint),
        ("Collinearity Broken by τ", collinearity_value,
         collinearity_hint),
    ]


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _condition_summary(
    analysis: ConditionAnalysis, study_root: Path
) -> dict[str, Any]:
    try:
        rel = str(
            analysis.path.resolve().relative_to(study_root.resolve()))
    except ValueError:
        rel = str(analysis.path)
    return {
        "condition": analysis.ref.condition,
        "run": analysis.ref.run_name,
        "run_dir": rel,
        "sampler": analysis.ref.sampler,
        "tau": analysis.ref.tau,
        "M": analysis.M,
        "K": analysis.K,
        "N": analysis.N,
        "steps": analysis.meta.get("steps"),
        "quality": dict(analysis.quality),
        "anova": dict(analysis.anova),
        "collinearity": dict(analysis.collinearity),
        "ranking": dict(analysis.ranking),
        "single_model_baseline": dict(analysis.baseline),
    }


def _write_summary_csv(
    out_dir: Path, analyses: Sequence[ConditionAnalysis]
) -> Path:
    csv_path = out_dir / "study_summary.csv"
    rows: list[dict[str, Any]] = []
    for a in analyses:
        g = _get(a.anova, "global") or {}
        row: dict[str, Any] = {
            "condition": a.ref.condition,
            "run": a.ref.run_name,
            "sampler": a.ref.sampler,
            "tau": a.ref.tau,
            "M": a.M,
            "K": a.K,
            "N": a.N,
            "steps": a.meta.get("steps"),
        }
        for key, value in a.quality.items():
            row[f"quality_{key}"] = value
        for key in (
            "aleatoric_unbiased", "epistemic_unbiased", "total_unbiased",
            "epistemic_share_mean_of_ratios_pct",
            "zero_clipped_pairs_pct",
        ):
            row[f"global_{key}"] = g.get(key)
        for key in (
            "across_protein_global", "across_protein_local",
            "pooled_residue", "within_chain_median",
        ):
            row[f"collinear_{key}"] = a.collinearity.get(key)
        for key in (
            "protein_spearman_vs_tm", "residue_spearman_vs_lddt",
            "within_chain_median_rho", "protein_aurc_tm",
            "protein_e_aurc_tm", "retained_tm_80", "auroc_protein_tm50",
            "auroc_protein_lddt60",
        ):
            row[f"rank_{key}"] = a.ranking.get(key)
        for region in ("local", "global"):
            for model in NLL_MODELS:
                for field in (
                    "nll", "cal_nll", "rms_z", "pi95_coverage",
                    "cal_pi95_coverage", "alpha_mean",
                ):
                    row[f"nll_{region}_{model}_{field}"] = a.nll(
                        region, model, field)
        rows.append(row)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def build_study_report(
    *,
    study_root: Path | str,
    out_dir: Path | str,
    cold_ref: str,
    conditions: Sequence[str] = STUDY_CONDITIONS,
    plotly_js: str = "directory",
    shift_dir: Path | str | None = None,
    baselines_dir: Path | str | None = None,
    test_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Regenerate ``study_report.html`` and the machine-readable bundle."""
    study_root = Path(study_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = [parse_condition_ref(spec) for spec in conditions]
    analyses = load_study_conditions(study_root, refs)
    if not analyses:
        raise ValueError("No completed conditions available for the report")
    cold = _resolve_cold(analyses, parse_condition_ref(cold_ref))
    autopsy = compute_failure_autopsy(cold.path)
    write_failure_autopsy_files(out_dir, autopsy)
    spread = compute_single_model_spread(cold.path, cutoff=cold.cutoff)
    finite_k = compute_finite_k_bias(
        cold.path,
        k_values=FINITE_K_VALUES,
        repeats=FINITE_K_REPEATS,
        seed=42,
        cutoff=cold.cutoff,
    )
    method_sanity = compute_method_sanity(
        analyses, cold, spread=spread,
        finite_k=_finite_k_summary(finite_k))
    sections: list[ReportSection] = [
        build_ensemble_tau_calibration_section(
            analyses=analyses,
            cold=cold,
            failure_autopsy=autopsy,
            method_sanity=method_sanity,
            spread=spread,
        )
    ]
    optional_dirs = {
        "shift_dir": shift_dir,
        "baselines_dir": baselines_dir,
        "test_dir": test_dir,
    }
    for key, _name, builder in _OPTIONAL_SECTIONS:
        target = optional_dirs.get(key)
        if target is None:
            continue
        if key == "shift_dir":
            diagnostics = _load_plddt_diagnostics(
                optional_dirs.get("baselines_dir"))
            sections.append(builder(
                target, out_dir=out_dir, plddt_diagnostics=diagnostics))
        else:
            sections.append(builder(target))
    headline_html = "\n".join(s.headline_html for s in sections)
    appendix_body = (
        "".join(s.appendix_html for s in sections)
        + _linked_artifacts_html(
            out_dir, analyses,
            int(autopsy.get("n_proteins") or 0) or None)
    )
    appendix = render_details(
        "Methods Sanity Checks & Linked Artifacts", appendix_body,
        details_id="appendix")
    glossary = render_glossary(
        details_id="glossary",
        reference_html=headline_html + "\n" + appendix_body,
    )
    kpis = _kpi_rows(analyses, cold, sections[0].summary_data["headline"])
    nav = _section_anchors(headline_html)
    nav.extend([("appendix", "Methods & Artifacts"),
                ("glossary", "Glossary")])
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    scope = sections[0].summary_data["headline"]["scope"]
    subtitle = (
        f"M={scope.get('M')} · K={scope.get('K')} · N={scope.get('N')} · "
        f"S={scope.get('steps')} · split={scope.get('split')} · "
        f"conditions={scope.get('n_conditions')} · "
        f"cold τ={cold.ref.tau_label}")
    page = render_html_page(
        "SSY317 Study Report — Headline Findings",
        subtitle,
        kpis,
        [
            _STUDY_CSS,
            *[s.headline_html for s in sections],
            appendix,
            glossary,
        ],
        plotly_js_src=js_src,
        nav=nav,
    )
    report_path = out_dir / "study_report.html"
    report_path.write_text(page, encoding="utf-8")
    summary_doc = {
        "format": "foldit-study-report-v1",
        "study": {
            "M": cold.M,
            "K": cold.K,
            "N": cold.N,
            "steps": cold.meta.get("steps"),
            "split": str(cold.meta.get("split") or "valid"),
            "cold_ref": cold.ref.condition,
            "conditions": [a.ref.condition for a in analyses],
        },
        "headline": sections[0].summary_data["headline"],
        "sections": [
            {
                "id": s.id,
                "title": s.title,
                "nav_label": s.nav_label,
                "used_terms": list(s.used_terms),
            }
            for s in sections
        ],
        "conditions": [
            _condition_summary(a, study_root) for a in analyses
        ],
        "failure_autopsy": autopsy,
        "method_sanity": method_sanity,
        "single_model_spread": {
            "n_models": spread.get("n_models"),
            "protein_curve": spread.get("protein_curve"),
            "residue_curve": spread.get("residue_curve"),
            "m_ablation": spread.get("m_ablation"),
        },
    }
    summary_json = out_dir / "study_summary.json"
    summary_json.write_text(
        json.dumps(_json_safe(summary_doc), indent=2), encoding="utf-8")
    summary_csv = _write_summary_csv(out_dir, analyses)
    return {
        "report": report_path,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "plotly_js": out_dir / "plotly.min.js",
    }


def _resolve_cold(
    analyses: Sequence[ConditionAnalysis], ref: ConditionRef
) -> ConditionAnalysis:
    for analysis in analyses:
        if analysis.ref.key() == ref.key():
            return analysis
    raise ValueError(
        f"Cold reference {ref.condition} is not part of the study "
        f"conditions: {[a.ref.condition for a in analyses]}")


# ---------------------------------------------------------------------------
# Run mode
# ---------------------------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    ens = _read_json(ens_path)
    cal = _read_json(cal_path)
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


def run_study(
    *,
    manifest: Path | str | None,
    study_root: Path | str,
    out_dir: Path | str,
    conditions: Sequence[str] = STUDY_CONDITIONS,
    cold_ref: str = DEFAULT_COLD_REF,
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
    shift_dir: Path | str | None = None,
    baselines_dir: Path | str | None = None,
    test_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Resumable ``run`` mode: reuse or execute conditions, then report."""
    study_root = Path(study_root)
    out_dir = Path(out_dir)
    study_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    prerequisites = validate_prerequisites(manifest)
    n_members = int(prerequisites["n_members"])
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
    refs = sorted(
        (parse_condition_ref(spec) for spec in conditions),
        key=lambda r: _condition_sort_key(
            {"sampler": r.sampler, "tau": r.tau}),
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
            "started_at": _utcnow(),
        }
        if ready and not force:
            record["status"] = "reused"
            record["finished_at"] = _utcnow()
            print(f"[STUDY:run] REUSE {ref.run_name} (completed artifacts)")
        else:
            print(
                f"[STUDY:run] RUN {ref.run_name} "
                f"(sampler={ref.sampler}, tau={ref.tau:g})")
            execute(manifest, run_dir, ref.sampler, ref.tau, params)
            if not condition_is_ready(
                run_dir, ref, M=n_members, K=num_samples, N=max_proteins,
                steps=steps,
            ):
                raise RuntimeError(
                    f"Condition did not produce matching artifacts: "
                    f"{run_dir}")
            record["status"] = "ran"
            record["finished_at"] = _utcnow()
            print(f"[STUDY:run] DONE {ref.run_name}")
        records.append(record)
    git_info = _git_commit_info()
    manifest_doc: dict[str, Any] = {
        "format": "foldit-study-report-run-manifest-v1",
        "created_at": started_at,
        "finished_at": _utcnow(),
        "git_commit": git_info.get("commit"),
        "git_branch": git_info.get("branch"),
        "python": sys.version.split()[0],
        "args": params,
        "prerequisites": prerequisites,
        "conditions": records,
    }
    manifest_path = out_dir / "study_manifest.json"
    manifest_path.write_text(
        json.dumps(_json_safe(manifest_doc), indent=2), encoding="utf-8")
    print(f"[STUDY:run] wrote {manifest_path}")
    if build_report:
        outputs = build_study_report(
            study_root=study_root,
            out_dir=out_dir,
            cold_ref=cold_ref,
            conditions=[r.condition for r in refs],
            plotly_js=plotly_js,
            shift_dir=shift_dir,
            baselines_dir=baselines_dir,
            test_dir=test_dir,
        )
        print(f"[STUDY:run] wrote {outputs['report']}")
    return manifest_doc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run",
        help="Execute or reuse study conditions, then build the report")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--study-root", type=Path, required=True)
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument(
        "--conditions", nargs="+", default=list(STUDY_CONDITIONS))
    run_p.add_argument("--cold-ref", default=DEFAULT_COLD_REF)
    run_p.add_argument("--num-samples", type=int, default=25)
    run_p.add_argument("--max-proteins", type=int, default=174)
    run_p.add_argument("--steps", type=int, default=200)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--plots", type=int, default=6)
    run_p.add_argument("--cutoff", type=float, default=15.0)
    run_p.add_argument("--n-boot", type=int, default=500)
    run_p.add_argument("--m-ablation", type=int, default=10)
    run_p.add_argument("--examples", type=int, default=6)
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--plotly-js", default="directory",
                       choices=["directory", "cdn", "inline"])
    run_p.add_argument("--shift-dir", type=Path, default=None)
    run_p.add_argument("--baselines-dir", type=Path, default=None)
    run_p.add_argument("--test-dir", type=Path, default=None)

    report_p = sub.add_parser(
        "report",
        help="Regenerate the report on CPU from completed artifacts")
    report_p.add_argument("--study-root", type=Path, required=True)
    report_p.add_argument("--cold-ref", default=DEFAULT_COLD_REF)
    report_p.add_argument("--out", type=Path, required=True)
    report_p.add_argument(
        "--conditions", nargs="+", default=list(STUDY_CONDITIONS))
    report_p.add_argument("--plotly-js", default="directory",
                          choices=["directory", "cdn", "inline"])
    report_p.add_argument("--shift-dir", type=Path, default=None)
    report_p.add_argument("--baselines-dir", type=Path, default=None)
    report_p.add_argument("--test-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        run_study(
            manifest=args.manifest,
            study_root=args.study_root,
            out_dir=args.out,
            conditions=args.conditions,
            cold_ref=args.cold_ref,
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
            shift_dir=args.shift_dir,
            baselines_dir=args.baselines_dir,
            test_dir=args.test_dir,
        )
    elif args.command == "report":
        outputs = build_study_report(
            study_root=args.study_root,
            out_dir=args.out,
            cold_ref=args.cold_ref,
            conditions=args.conditions,
            plotly_js=args.plotly_js,
            shift_dir=args.shift_dir,
            baselines_dir=args.baselines_dir,
            test_dir=args.test_dir,
        )
        print(
            f"[STUDY:report] wrote {outputs['report']}, "
            f"{outputs['summary_json']}, {outputs['summary_csv']}")


if __name__ == "__main__":
    main()
