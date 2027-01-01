"""Condensed five-section SSY317 paper report (pure CPU presentation layer).

``report`` mode regenerates ``study_report.html`` and
``study_summary.json`` / ``study_summary.csv`` from completed per-condition
artifacts (zero GPU work).  Sweep execution lives in
``python -m foldit.study_analysis run``; this module is strictly read-only.

Only the SDE temperatures requested via ``--conditions`` are rendered; the
legacy ODE condition is ignored.  Artifacts are read split-agnostically
from the configured study root.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .presentation import (
    figure_card,
    fmt,
    log_positive_mask,
    render_callout,
    render_html_page,
    render_section,
    render_summary_table,
    resolve_plotlyjs,
    signed,
)
from .study_analysis import (
    LENGTH_EXTRAP_BINS,
    LOCKED_TAU,
    NLL_ENSEMBLE,
    NLL_HOMOSCEDASTIC,
    NLL_SINGLE,
    ConditionAnalysis,
    discover_condition_specs,
    load_study_conditions,
    parse_condition_ref,
)
from .utils import get_path, number, read_json, write_json

_LOCK_TOL = 1e-9
_RUNG_KEYS: tuple[str, ...] = ("id", "near_ood", "denovo", "shuffled")
_RUNG_SHORT = {
    "id": "ID Train",
    "near_ood": "ID Valid",
    "denovo": "OOD De Novo",
    "shuffled": "OOD Shuffled",
}
_RUNG_LABELS = {
    "id": "ID Training",
    "near_ood": "ID Validation",
    "denovo": "OOD De Novo",
    "shuffled": "OOD Shuffled",
}
_RUNG_NOTES = {
    "id": "backbone-seen training monomers",
    "near_ood": "held-out ≤30% seq-id target distribution",
    "denovo": "post-2023 synthetic designs",
    "shuffled": "unphysical control",
}
_BASELINE_KEYS: tuple[str, ...] = (
    "deep_ensemble", "single_model", "mc_dropout", "plddt_sf1_k25",
)
_RISK_METHODS: tuple[tuple[str, str], ...] = (
    ("deep_ensemble", "#2b6cb0"),
    ("single_model", "#c0392b"),
    ("mc_dropout", "#dd6b20"),
    ("plddt_sf1_k25", "#805ad5"),
)
_SPLIT_LABELS: dict[str, str] = {
    "valid": "ID Validation",
    "train": "ID Training",
    "test": "Held-Out Test",
}
_SELECTION_LABELS: dict[str, str] = {
    "deep_ensemble": "Ens-Medoid",
    "single_model": "Medoid",
    "mc_dropout": "Ens-Medoid",
    "plddt_sf1_k25": "Argmax pLDDT",
}


def _split_label(split: str) -> str:
    key = str(split or "").lower()
    return _SPLIT_LABELS.get(key, str(split or ""))


def _delta_ci_cell(item: Any) -> str:
    if not isinstance(item, Mapping):
        return "—"
    delta = number(item.get("delta"))
    ci = item.get("ci")
    if not np.isfinite(delta):
        return "—"
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        lo, hi = number(ci[0]), number(ci[1])
        if np.isfinite(lo) and np.isfinite(hi):
            return f"{signed(delta, 3)} [{lo:.3f}, {hi:.3f}]"
    return signed(delta, 3)


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------


def _tau_text(value: Any) -> str:
    try:
        tau = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(tau):
        return "—"
    return f"{tau:.1f}" if tau.is_integer() else f"{tau:g}"


def _ci_text(ci: Any, digits: int = 3) -> str:
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        lo, hi = number(ci[0]), number(ci[1])
        if np.isfinite(lo) and np.isfinite(hi):
            return f"{lo:.{digits}f}, {hi:.{digits}f}"
    return "—"


def _as_map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _pair_curve(item: Any) -> tuple[list[float], list[float]]:
    if not isinstance(item, Mapping):
        return [], []
    source = (
        item.get("curve")
        if isinstance(item.get("curve"), Mapping)
        else item
    )
    cov = [float(v) for v in (source.get("coverage") or [])]
    risk = [float(v) for v in (source.get("risk") or [])]
    return cov, risk


def _rung_label(key: str, split: str = "") -> str:
    del split
    return _RUNG_LABELS.get(key, key)


def _log_tick_values(
    values: Sequence[float], *, factor: float = 1.6
) -> list[float]:
    arr = np.asarray(
        [v for v in values if np.isfinite(v) and v > 0], dtype=np.float64)
    if arr.size == 0:
        return []
    lo, hi = float(arr.min()), float(arr.max())
    grid = (
        0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0,
        2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0,
    )
    return [t for t in grid if lo / factor <= t <= hi * factor]


def _base_layout(
    fig: Any, *, height: int, legend_y: float | None = None
) -> Any:
    layout: dict[str, Any] = {
        "height": int(height),
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "font": {"size": 12, "color": "#1c2430"},
    }
    if legend_y is not None:
        layout["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": float(legend_y),
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 10.5},
        }
    fig.update_layout(**layout)
    return fig


def _find_optional_dir(
    explicit: Path | str | None,
    study_root: Path,
    default_name: str,
    sibling_glob: str | None = None,
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing directory: {path}")
        return path
    parent = study_root.parent
    path = parent / default_name
    if path.is_dir():
        return path
    if sibling_glob:
        matches = sorted(
            item for item in parent.glob(sibling_glob) if item.is_dir())
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Missing directory: {path}")


# ---------------------------------------------------------------------------
# Section 1 — Single-model backbone & pLDDT parity
# ---------------------------------------------------------------------------


def _plddt_rung_block(
    diag: Mapping[str, Any] | None, rung: str, head: str
) -> Mapping[str, Any]:
    if not isinstance(diag, Mapping):
        return {}
    block = get_path(diag, "shift_ladder", "rungs", rung, head)
    return block if isinstance(block, Mapping) else {}


def _sf1_mean_plddt_res(block: Mapping[str, Any]) -> float:
    return number(block.get(
        "mean_plddt_res", block.get("mean_plddt_residue")))


def _sf1_mean_true_res(block: Mapping[str, Any]) -> float:
    return number(block.get(
        "mean_true_lddt_res", block.get("mean_true_lddt_protein")))


def _sf1_bias_res(block: Mapping[str, Any]) -> float:
    return number(block.get(
        "signed_bias_res", block.get("signed_bias_residue")))


def _sf1_ece_res(block: Mapping[str, Any]) -> float:
    return number(block.get(
        "ece_10bin_res", block.get("ece10_residue")))


def _sf1_prot_err_rho(block: Mapping[str, Any]) -> float:
    return number(block.get(
        "protein_error_rho", block.get("protein_rho_vs_1mTM")))


def _sf1_all_err_rho(block: Mapping[str, Any]) -> float:
    return number(block.get(
        "all_residue_error_rho", block.get("pooled_residue_rho_vs_1mLDdt")))


def _id_disjoint_plddt(
    diag: Mapping[str, Any] | None, head: str
) -> Mapping[str, Any]:
    if not isinstance(diag, Mapping):
        return {}
    block = get_path(
        diag, "shift_ladder", "id_overlap_with_train_split", head,
        "internal_val")
    return block if isinstance(block, Mapping) else {}


def _single_model_reranking(
    diag: Mapping[str, Any] | None, head: str
) -> Mapping[str, Any]:
    if not isinstance(diag, Mapping):
        return {}
    block = get_path(diag, "reranking", "single_model_reranking", head)
    return block if isinstance(block, Mapping) else {}


def _model00_summary(run_dir: Path) -> dict[str, float]:
    """Read model_00 fidelity metrics, preferring summary.json."""
    model_dir = run_dir / "model_00"
    from_summary: dict[str, float] = {}
    summary_path = model_dir / "summary.json"
    if summary_path.is_file():
        payload = read_json(summary_path)
        for key in (
            "tm_mean", "tm_medoid", "lddt_ca_hard_mean",
            "bond_len_err_angstrom", "clash_excess_per_res_angstrom",
        ):
            from_summary[key] = number(payload.get(key))
    samples_path = model_dir / "samples.npz"
    if (not np.isfinite(from_summary.get("lddt_ca_hard_mean", np.nan))
            or not np.isfinite(from_summary.get("tm_mean", np.nan))):
        if samples_path.is_file():
            with np.load(samples_path, allow_pickle=False) as data:
                files = set(data.files)
                if (not np.isfinite(from_summary.get("lddt_ca_hard_mean",
                                                      np.nan))
                        and "lddt_hard" in files):
                    lddt = np.asarray(data["lddt_hard"], dtype=np.float64)
                    from_summary["lddt_ca_hard_mean"] = float(
                        np.nanmean(lddt))
                if (not np.isfinite(from_summary.get("tm_mean", np.nan))
                        and "tm_vs_true" in files):
                    tm = np.asarray(data["tm_vs_true"], dtype=np.float64)
                    from_summary["tm_mean"] = float(np.nanmean(tm))
                    medoid = (
                        np.asarray(data["medoid"]).reshape(-1)
                        if "medoid" in files else np.zeros(tm.shape[0]))
                    shape = tm.shape
                    if tm.ndim == 2:
                        vals = tm[np.arange(len(medoid)),
                                  medoid.astype(int)]
                    else:
                        vals = np.nanmean(tm.reshape(shape[0], -1), axis=1)
                    from_summary["tm_medoid"] = float(np.nanmean(vals))
    for key in (
        "tm_mean", "tm_medoid", "lddt_ca_hard_mean",
        "bond_len_err_angstrom", "clash_excess_per_res_angstrom",
    ):
        from_summary.setdefault(key, float("nan"))
    return from_summary


def _model00_representativeness(
    run_dir: Path,
) -> dict[str, Any] | None:
    """Rank model_00 TM Medoid/Mean among ensemble member summaries."""
    entries: list[tuple[str, float, float]] = []
    for path in sorted(Path(run_dir).glob("model_*/summary.json")):
        try:
            payload = read_json(path)
        except (OSError, ValueError):
            continue
        tm_medoid = number(payload.get("tm_medoid"))
        tm_mean = number(payload.get("tm_mean"))
        if not np.isfinite(tm_medoid):
            continue
        entries.append((path.parent.name, tm_medoid, tm_mean))
    if len(entries) < 2:
        return None
    model00 = next(
        (item for item in entries if item[0] == "model_00"), None)
    if model00 is None:
        return None
    medoids = np.asarray([item[1] for item in entries], dtype=np.float64)
    means = np.asarray([item[2] for item in entries], dtype=np.float64)
    finite_means = means[np.isfinite(means)]
    rank_mean = None
    if np.isfinite(model00[2]) and finite_means.size:
        rank_mean = int((finite_means > model00[2]).sum()) + 1
    return {
        "n_members": int(len(entries)),
        "rank_tm_medoid": int((medoids > model00[1]).sum()) + 1,
        "tm_medoid": float(model00[1]),
        "member_tm_medoid_mean": float(medoids.mean()),
        "member_tm_medoid_min": float(medoids.min()),
        "member_tm_medoid_max": float(medoids.max()),
        "rank_tm_mean": rank_mean,
        "tm_mean": (
            float(model00[2]) if np.isfinite(model00[2]) else None),
        "member_tm_mean_mean": (
            float(finite_means.mean()) if finite_means.size else None),
        "member_tm_mean_min": (
            float(finite_means.min()) if finite_means.size else None),
        "member_tm_mean_max": (
            float(finite_means.max()) if finite_means.size else None),
    }


def _valid_homology_cluster_span(
    study_root: Path,
    split: str,
    shift_summary: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Count homology clusters spanned by the ID-validation cohort."""
    if not isinstance(shift_summary, Mapping):
        return None
    rungs = shift_summary.get("rungs")
    if not isinstance(rungs, Mapping):
        return None
    near = rungs.get("near_ood")
    if not isinstance(near, Mapping):
        return None
    rows = near.get("per_protein") or []
    keys = [
        (str(row.get("id")), str(row.get("chain") or ""))
        for row in rows
        if isinstance(row, Mapping) and row.get("id") is not None
    ]
    if not keys:
        return None
    config_path = Path(study_root).parent / "config.yaml"
    if not config_path.is_file():
        return None
    try:
        from .config import load_config
        cfg = load_config(config_path)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    parsed_raw = str(getattr(cfg.data, "parsed_dir", "") or "")
    parsed_dir = Path(parsed_raw)
    meta_path = parsed_dir / f"{split}_meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = read_json(meta_path)
    except (OSError, ValueError):
        return None
    lookup: dict[tuple[str, str], str] = {}
    for record in meta.get("records") or []:
        if not isinstance(record, Mapping):
            continue
        cluster = record.get("cluster")
        if cluster is None or str(cluster) == "":
            continue
        lookup[(
            str(record.get("file")),
            str(record.get("chain") or ""),
        )] = str(cluster)
    clusters: list[str] = []
    for pid, chain in keys:
        cluster = lookup.get((pid, chain))
        if cluster is None:
            return None
        clusters.append(cluster)
    counts = Counter(clusters)
    return {
        "n_sequences": int(len(keys)),
        "n_clusters": int(len(counts)),
        "max_cluster_size": int(max(counts.values())),
    }


def _provenance_notes(
    provenance: Mapping[str, Any] | None,
    n_proteins: int | None,
) -> list[str]:
    """Dynamic Table 1 scope/repr notes, cleanly omitted when absent."""
    info = provenance or {}
    notes: list[str] = []
    if n_proteins is not None:
        scope = (
            f"Held-out {n_proteins}-protein scope uses exact-sequence "
            "medoid deduplication (one representative per unique "
            "sequence).")
        clusters = info.get("valid_homology_clusters")
        if isinstance(clusters, Mapping):
            scope += (
                f" Its {clusters.get('n_sequences')} unique sequences "
                f"span {clusters.get('n_clusters')} homology clusters "
                "(max "
                f"{clusters.get('max_cluster_size')} sequences/cluster).")
        notes.append(scope)
    repr_block = info.get("model00_representativeness")
    if isinstance(repr_block, Mapping):
        n_members = number(repr_block.get("n_members"))
        rank = number(repr_block.get("rank_tm_medoid"))
        value = number(repr_block.get("tm_medoid"))
        lo = number(repr_block.get("member_tm_medoid_min"))
        hi = number(repr_block.get("member_tm_medoid_max"))
        if (np.isfinite(n_members) and np.isfinite(rank)
                and np.isfinite(value) and np.isfinite(lo)
                and np.isfinite(hi)):
            text = (
                "model_00 TM Medoid "
                f"{fmt(value, 3)} ranks {int(rank)}/{int(n_members)} "
                "among ensemble members (member range "
                f"{fmt(lo, 3)}–{fmt(hi, 3)}).")
            rank_mean = number(repr_block.get("rank_tm_mean"))
            tm_mean = number(repr_block.get("tm_mean"))
            if np.isfinite(rank_mean) and np.isfinite(tm_mean):
                text = text[:-1] + (
                    "; TM Mean "
                    f"{fmt(tm_mean, 3)} ranks "
                    f"{int(rank_mean)}/{int(n_members)}.")
            notes.append(text)
    return notes


def _cell_pair(a: Any, b: Any, digits: int = 3) -> str:
    left, right = number(a), number(b)
    if not np.isfinite(left) and not np.isfinite(right):
        return "—"
    return f"{fmt(a, digits)} / {fmt(b, digits)}"


def _resolve_id_train_dir(shift_dir: Path) -> Path:
    """Locate the ``id_train_<n>`` rung directory for a shift run."""
    shift_dir = Path(shift_dir)
    manifest = shift_dir / "shift_manifest.json"
    if manifest.is_file():
        try:
            params = read_json(manifest).get("params") or {}
            value = params.get("id_size")
            if value is not None:
                candidate = shift_dir / f"id_train_{int(value)}"
                if candidate.is_dir():
                    return candidate
        except (OSError, ValueError, TypeError):
            pass
    candidates = sorted(
        path for path in shift_dir.glob("id_train_*") if path.is_dir())
    if candidates:
        return candidates[-1]
    subsets = sorted(shift_dir.glob("id_subset_*.json"))
    if subsets:
        suffix = subsets[-1].stem.rsplit("_", 1)[-1]
        candidate = shift_dir / f"id_train_{suffix}"
        if candidate.is_dir():
            return candidate
    return shift_dir / "id_train_134"


def _find_length_extrap_summary(
    study_root: Path, explicit: Path | str | None
) -> dict[str, Any] | None:
    if explicit is not None:
        path = Path(explicit)
        if path.is_dir():
            path = path / "length_stratified_summary.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing length-extrapolation summary: {path}")
        return read_json(path)
    auto = (
        study_root.parent / "length_extrapolation_valid"
        / "length_stratified_summary.json"
    )
    if auto.is_file():
        return read_json(auto)
    return None


def _length_extrap_bin_rows(
    summary: Mapping[str, Any],
) -> list[list[str]]:
    unique = get_path(summary, "views", "unique_sequences") or {}
    all_chains = get_path(summary, "views", "all_chains") or {}
    u_map = {
        str(row.get("bin")): row for row in unique.get("bins") or []
    }
    a_map = {
        str(row.get("bin")): row
        for row in all_chains.get("bins") or []
    }
    labels = [f"{lo}-{hi}" for lo, hi in LENGTH_EXTRAP_BINS]
    labels += [label for label in u_map if label not in labels]
    rows: list[list[str]] = []
    for label in labels:
        u = u_map.get(label)
        if not u:
            continue
        a = a_map.get(label) or {}
        rows.append([
            label.replace("-", "–"),
            f"{fmt(u.get('n'), 0)} ({fmt(a.get('n'), 0)})",
            fmt(u.get("median_len"), 0),
            fmt(u.get("solved_rate"), 3),
            _cell_pair(
                u.get("tm_medoid_mean"),
                u.get("tm_medoid_median"), 3),
            _cell_pair(
                u.get("hard_lddt_mean"),
                u.get("hard_lddt_median"), 3),
            fmt(u.get("rmsd_median"), 2),
            fmt(u.get("tm_oracle_mean"), 3),
        ])
    return rows


def _length_extrap_block(summary: Mapping[str, Any]) -> str:
    rows = _length_extrap_bin_rows(summary)
    k_value = int(number(summary.get("num_samples"), 0.0))
    cap = number(summary.get("store_max_len_cap"), float("nan"))
    cap_text = str(int(cap)) if np.isfinite(cap) else "—"
    split = str(summary.get("split") or "valid")
    k_label = f"Oracle-{k_value} TM" if k_value else "Oracle TM"
    highlight = [
        idx for idx, row in enumerate(rows) if row and row[0] == "30–128"
    ]
    table = render_summary_table(
        "Table 1b — Length-Extrapolation Scope — model_00, "
        f"K = {k_value}, τ = {_tau_text(summary.get('tau'))}, "
        f"{split} monomers",
        [
            "Length Bin", "N_uniq (N_all)", "Median L",
            "Solved (TM ≥ 0.5)", "Mean / Median TM",
            "Mean / Median Hard lDDT-Cα", "Median RMSD (Å)",
            k_label,
        ],
        rows,
        note=(
            "Each protein is represented by its K = "
            f"{k_value} medoid draw. Unique-sequence view applies "
            "exact-sequence medoid deduplication (geometric medoid "
            "minimising mean pairwise Kabsch Cα RMSD over the shared "
            "finite mask; n = 2 breaks by lowest missing_frac, then "
            "lexicographic (protein_id, chain)); N_all in parentheses "
            "counts every evaluated monomer record. Highlighted row is "
            "the canonical 30–128 study bin. Single backbone model_00 at "
            f"τ={_tau_text(summary.get('tau'))}, K={k_value}, "
            f"S={summary.get('steps')}; data-side store_max_len = "
            f"{cap_text} bounds the evaluable length range."
        ),
        highlight_rows=highlight,
        compact=True,
    )
    return table


def _scope_context_bullets(
    provenance: Mapping[str, Any] | None,
    n_proteins: int | None,
    diag: Mapping[str, Any] | None,
) -> list[str]:
    info = provenance or {}
    bullets = [
        "51M DiT encoder–decoder trunk over frozen ESM-C 600M sequence "
        "embeddings.",
        "No pair track, triangle multiplicative updates, MSA, or "
        "recycling; flow-matching objective with smooth lDDT loss.",
        "Langevin SDE sampler with temperature τ; pLDDT SF1 is a "
        "sequence-only confidence head.",
    ]
    clusters = info.get("valid_homology_clusters")
    if n_proteins is not None:
        text = (
            f"ID validation cohort: N = {n_proteins} unique sequences "
            "after exact-sequence medoid deduplication")
        if isinstance(clusters, Mapping):
            text += (
                f", spanning {clusters.get('n_clusters')} homology "
                "clusters (max "
                f"{clusters.get('max_cluster_size')} sequences/cluster)")
        bullets.append(text + ".")
    repr_block = info.get("model00_representativeness")
    if isinstance(repr_block, Mapping):
        n_members = number(repr_block.get("n_members"))
        rank = number(repr_block.get("rank_tm_medoid"))
        lo = number(repr_block.get("member_tm_medoid_min"))
        hi = number(repr_block.get("member_tm_medoid_max"))
        if (np.isfinite(n_members) and np.isfinite(rank)
                and np.isfinite(lo) and np.isfinite(hi)):
            bullets.append(
                f"model_00 rank {int(rank)}/{int(n_members)} by TM Medoid "
                f"(member range {fmt(lo, 3)}–{fmt(hi, 3)}).")
    id_split = get_path(
        diag, "shift_ladder", "id_overlap_with_train_split") or {}
    n_total = number(id_split.get("n_total"))
    n_disjoint = number(id_split.get("n_disjoint"))
    n_train = number(id_split.get("n_plddt_train"))
    if (np.isfinite(n_total) and np.isfinite(n_disjoint)
            and np.isfinite(n_train)):
        bullets.append(
            f"id_diag: {int(n_disjoint)}/{int(n_total)} ID chains "
            "disjoint from pLDDT-train "
            f"({int(n_train)} of {int(n_total)} ID proteins in "
            "pLDDT-train).")
    return bullets


def _build_section_one(
    *,
    shift_dir: Path,
    baselines_dir: Path,
    diag: Mapping[str, Any] | None,
    split: str,
    meta: Mapping[str, Any] | None = None,
    length_extrap: Mapping[str, Any] | None = None,
    n_proteins: int | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> str:
    info = meta or {
        "deep_k": 25, "single_k": 250, "oracle_draws": 250,
    }
    deep_k = int(info.get("deep_k") or 25)
    single_k = int(info.get("single_k") or 250)
    oracle_draws = int(info.get("oracle_draws") or single_k)
    id_train_dir = _resolve_id_train_dir(shift_dir)
    id_model = _model00_summary(id_train_dir)
    sm_std = read_json(
        baselines_dir / "single_model_standardized_metrics.json")
    id_sf1 = _plddt_rung_block(diag, "id", "sf1")
    near_sf1 = _plddt_rung_block(diag, "near_ood", "sf1")
    rerank_sf1 = _single_model_reranking(diag, "sf1")
    id_disjoint = _id_disjoint_plddt(diag, "sf1")
    id_split = get_path(
        diag, "shift_ladder", "id_overlap_with_train_split") or {}
    n_held = number(id_split.get("n_internal_val"))
    n_disjoint = number(id_split.get("n_disjoint"))
    n_train_overlap = number(id_split.get("n_plddt_train"))
    n_total = number(id_split.get("n_total"))
    n_held_text = str(int(n_held)) if np.isfinite(n_held) else "—"
    n_disjoint_text = (
        str(int(n_disjoint)) if np.isfinite(n_disjoint) else "—")
    n_total_text = str(int(n_total)) if np.isfinite(n_total) else "—"
    n_train_text = (
        str(int(n_train_overlap))
        if np.isfinite(n_train_overlap) else "—")

    def _bias_ece_cell(block: Mapping[str, Any]) -> str:
        if not block:
            return "—"
        bias = _sf1_bias_res(block)
        ece = _sf1_ece_res(block)
        if not (np.isfinite(bias) or np.isfinite(ece)):
            return "—"
        return f"{signed(bias, 4)} / {fmt(ece, 3)}"

    rows = [
        ["TM (Mean / Medoid)",
         _cell_pair(id_model.get("tm_mean"),
                    id_model.get("tm_medoid")),
         _cell_pair(sm_std.get("tm_mean"), sm_std.get("tm_medoid"))],
        ["Hard lDDT-Cα (res)",
         fmt(_sf1_mean_true_res(id_sf1), 4),
         fmt(_sf1_mean_true_res(near_sf1), 4)],
        ["Cα Bond-Length Error (Å)",
         fmt(id_model.get("bond_len_err_angstrom"), 3),
         fmt(sm_std.get("bond_len_err_angstrom"), 3)],
        ["pLDDT SF1 Mean (res)",
         fmt(_sf1_mean_plddt_res(id_sf1), 4),
         fmt(_sf1_mean_plddt_res(near_sf1), 4)],
        ["pLDDT SF1 Signed Bias / 10-bin ECE (res)",
         _bias_ece_cell(id_sf1), _bias_ece_cell(near_sf1)],
        ["pLDDT SF1 All-Res ρ",
         fmt(_sf1_all_err_rho(id_sf1), 3),
         fmt(_sf1_all_err_rho(near_sf1), 3)],
    ]
    prov_notes = _provenance_notes(provenance, n_proteins)
    note_parts = [
        "Rows: TM Mean / Medoid over draws; Hard lDDT-Cα and pLDDT SF1 "
        "Mean are residue-level pooled means on matched model_00 draws; "
        "Cα Bond-Length Error in Å; Signed Bias = pLDDT Mean − "
        "Hard lDDT-Cα; 10-bin ECE over equal-width [b/10, (b+1)/10) "
        "residue bins; All-Res ρ = Spearman(1 − pLDDT, 1 − Hard lDDT) "
        "over pooled residues.",
        "ID Training fidelity is read from "
        f"{id_train_dir.name}/model_00 (K = {deep_k}); ID Validation "
        f"fidelity and reranking use the matched single-model "
        f"K = {single_k} evaluation.",
    ]
    note_parts.extend(prov_notes)
    note_parts.append(
        "Clash excess (< 0.003 Å/res across both splits) is omitted "
        "from the table rows. ID held-out pLDDT SF1 calibration "
        f"(n = {n_held_text}; {n_disjoint_text}/{n_total_text} "
        f"disjoint ID chains, {n_train_text} of {n_total_text} ID "
        f"proteins in pLDDT-train): ECE "
        f"{fmt(id_disjoint.get('ece10_residue'), 3)}, bias "
        f"{signed(id_disjoint.get('signed_bias_residue'), 3)}. "
        f"Post-hoc pLDDT reranking on {split} (K = {single_k}): SF1 "
        f"{fmt(rerank_sf1.get('tm_reranked'), 3)} vs. Medoid "
        f"{fmt(rerank_sf1.get('tm_medoid'), 3)} vs. "
        f"Oracle-{oracle_draws} "
        f"{fmt(rerank_sf1.get('tm_oracle_250'), 3)}.")
    table = render_summary_table(
        "Table 1 — Single-Model Backbone & pLDDT Summary "
        "(model_00, τ = 1.0)",
        ["Metric", f"ID Training (model_00, K = {deep_k})",
         f"ID Validation (model_00, K = {single_k})"],
        rows,
        note=" ".join(note_parts),
    )
    bullets = render_callout(
        "Model & Scope Context",
        _scope_context_bullets(provenance, n_proteins, diag),
    )
    content = table + bullets
    if length_extrap is not None:
        content += _length_extrap_block(length_extrap)
    return render_section(
        "backbone-transfer",
        "1 · Single-Model Backbone & pLDDT Summary",
        content,
    )


# ---------------------------------------------------------------------------
# Section 2 — SDE temperature dynamics
# ---------------------------------------------------------------------------


def _sde_composite_figure(
    analyses: Sequence[ConditionAnalysis], locked_tau: float
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    taus = [a.ref.tau for a in analyses]
    tau_lo, tau_hi = min(taus), max(taus)
    base_ticks = (
        (0.01, "0.01"), (0.1, "0.1"), (0.3, "0.3"),
        (1.0, "1"), (3.0, "3"),
    )
    in_range = [
        (value, text) for value, text in base_ticks
        if tau_lo / 1.6 <= value <= tau_hi * 1.6
    ]
    if not in_range:
        in_range = [(tau, _tau_text(tau)) for tau in sorted(set(taus))]
    tick_vals = [value for value, _text in in_range]
    tick_text = [text for _value, text in in_range]
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.10,
        vertical_spacing=0.20,
        specs=[
            [{}, {"secondary_y": True}],
            [{"secondary_y": True}, None],
        ],
        subplot_titles=(
            "1a · Structural quality",
            "1b · Variance & collinearity",
            "1c · Local NLL & 95% PI coverage",
        ),
    )
    oracle_draws = int(analyses[0].M) * int(analyses[0].K)
    quality_specs = (
        ("tm_mean", "TM Mean", "#2b6cb0", "solid", "circle"),
        ("tm_ens_medoid", "Ens-Medoid", "#27ae60", "solid", "square"),
        ("tm_oracle", f"Oracle-{oracle_draws}", "#8e44ad", "solid",
         "diamond"),
        ("lddt_ca_hard_mean", "Hard lDDT-Cα", "#e67e22", "solid",
         "circle"),
    )
    for idx, (key, name, color, dash, symbol) in enumerate(quality_specs):
        group = (
            {"legendgrouptitle": {"text": "1a · Structural quality"}}
            if idx == 0 else {}
        )
        fig.add_trace(go.Scatter(
            x=taus, y=[a.quality.get(key) for a in analyses],
            mode="lines+markers", name=name,
            legendgroup="grp1a",
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=6, color=color, symbol=symbol),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>%{{y:.4f}}<extra></extra>"),
            **group,
        ), row=1, col=1)
    fig.update_xaxes(
        type="log", tickvals=tick_vals, ticktext=tick_text,
        title_text="SDE temperature τ (log)", row=1, col=1)
    fig.update_yaxes(
        title_text="Score", range=[0.0, 1.02], row=1, col=1)
    variance_samples: list[float] = []
    for idx, (region, key, name, color) in enumerate((
        ("global", "aleatoric_unbiased", "Global Aleatoric (U)",
         "#27ae60"),
        ("global", "epistemic_unbiased", "Global Epistemic (U)",
         "#2b6cb0"),
    )):
        vals = np.asarray([
            number(get_path(a.anova, region, key)) for a in analyses
        ], dtype=np.float64)
        vals = np.where(log_positive_mask(vals), vals, np.nan)
        variance_samples.extend(
            float(v) for v in vals if np.isfinite(v) and v > 0)
        group = (
            {"legendgrouptitle": {
                "text": "1b · Variance & collinearity"}}
            if idx == 0 else {}
        )
        fig.add_trace(go.Scatter(
            x=taus, y=vals, mode="lines+markers", name=name,
            legendgroup="grp1b",
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>%{{y:.4g}} Å²"
                "<extra></extra>"),
            **group,
        ), row=1, col=2, secondary_y=False)
    coll = np.asarray([
        number(a.collinearity.get("pooled_residue")) for a in analyses
    ], dtype=np.float64)
    fig.add_trace(go.Scatter(
        x=taus, y=coll, mode="lines+markers",
        name="Collinearity ρ(epi, ale)",
        legendgroup="grp1b",
        line=dict(color="#e67e22", width=2, dash="dash"),
        marker=dict(size=6, color="#e67e22"),
        hovertemplate=(
            "All-Res ρ(epi, ale)<br>τ=%{x:g}<br>ρ=%{y:.3f}"
            "<extra></extra>"),
    ), row=1, col=2, secondary_y=True)
    fig.update_xaxes(
        type="log", tickvals=tick_vals, ticktext=tick_text, row=1, col=2)
    var_ticks = _log_tick_values(variance_samples)
    var_yaxis: dict[str, Any] = {
        "type": "log", "title_text": "Variance (Å², log)",
    }
    if var_ticks:
        var_yaxis.update({
            "tickmode": "array", "tickvals": var_ticks,
            "ticktext": [f"{t:g}" for t in var_ticks],
        })
    fig.update_yaxes(row=1, col=2, secondary_y=False, **var_yaxis)
    fig.update_yaxes(
        title_text="Collinearity ρ", range=[0.0, 1.02],
        row=1, col=2, secondary_y=True)
    finite_coll = coll[np.isfinite(coll)]
    if finite_coll.size:
        fig.add_annotation(
            x=0.98, y=0.04, xref="x2 domain", yref="y2 domain",
            xanchor="right", yanchor="bottom", showarrow=False,
            text=(
                f"ρ: {fmt(coll[0], 3)} → "
                f"{fmt(float(finite_coll.min()), 3)}"),
            font=dict(size=10, color="#5b6675"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cbd5e1", borderwidth=1)
    nll_samples: list[float] = []

    for idx, (model, name, color, dash) in enumerate((
        (NLL_ENSEMBLE, "Deep Ensemble", "#2b6cb0", "solid"),
        (NLL_SINGLE, "Single-Model", "#c0392b", "solid"),
        (NLL_HOMOSCEDASTIC, "Homoscedastic", "#6b7684", "dash"),
    )):
        vals = np.asarray([
            a.nll("local", model, "nll") for a in analyses
        ], dtype=np.float64)
        vals = np.where(log_positive_mask(vals), vals, np.nan)
        nll_samples.extend(
            float(v) for v in vals if np.isfinite(v) and v > 0)
        group = (
            {"legendgrouptitle": {
                "text": "1c · NLL & 95% PI"}}
            if idx == 0 else {}
        )
        fig.add_trace(go.Scatter(
            x=taus, y=vals, mode="lines+markers", name=name,
            legendgroup="grp1c",
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=5, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>NLL=%{{y:.3f}}"
                "<extra></extra>"),
            **group,
        ), row=2, col=1, secondary_y=False)
    for model, name, color in (
        (NLL_ENSEMBLE, "Deep 95% PI", "#2b6cb0"),
        (NLL_SINGLE, "Single 95% PI", "#c0392b"),
    ):
        vals = [a.nll("local", model, "pi95_coverage")
                for a in analyses]
        fig.add_trace(go.Scatter(
            x=taus, y=vals, mode="lines+markers", name=name,
            legendgroup="grp1c",
            line=dict(color=color, width=1.6, dash="dot"),
            marker=dict(size=4, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>coverage=%{{y:.3f}}"
                "<extra></extra>"),
        ), row=2, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(
        x=[min(taus), max(taus)], y=[0.95, 0.95], mode="lines",
        name="0.95 target", showlegend=False, hoverinfo="skip",
        line=dict(color="#1c2430", width=1.4, dash="dash"),
    ), row=2, col=1, secondary_y=True)
    fig.update_xaxes(
        type="log", tickvals=tick_vals, ticktext=tick_text,
        title_text="SDE temperature τ (log)", row=2, col=1)
    nll_ticks = _log_tick_values(nll_samples)
    nll_yaxis: dict[str, Any] = {
        "type": "log", "title_text": "Local NLL (nats, log)",
    }
    if nll_ticks:
        nll_yaxis.update({
            "tickmode": "array", "tickvals": nll_ticks,
            "ticktext": [f"{t:g}" for t in nll_ticks],
        })
    fig.update_yaxes(row=2, col=1, secondary_y=False, **nll_yaxis)
    fig.update_yaxes(
        title_text="95% PI coverage", range=[0.0, 1.05],
        row=2, col=1, secondary_y=True)
    for row, col in ((1, 1), (1, 2), (2, 1)):
        fig.add_vline(
            x=float(locked_tau),
            line=dict(color="#8b95a3", width=1, dash="dot"),
            row=row, col=col)
    _base_layout(fig, height=865)
    fig.update_layout(
        margin=dict(l=64, r=54, t=44, b=80),
        legend=dict(
            orientation="v", yanchor="top", y=0.38,
            xanchor="left", x=0.60, font=dict(size=10.5),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1", borderwidth=1,
            tracegroupgap=10),
    )
    return fig


def _sde_summary_table(
    analyses: Sequence[ConditionAnalysis], locked_tau: float, split: str
) -> str:
    first = analyses[0]
    m_count = int(getattr(first, "M", 0) or 0)
    k_count = int(getattr(first, "K", 0) or 0)
    n_count = int(getattr(first, "N", 0) or 0)
    split_text = _split_label(split)
    rows: list[list[str]] = []
    highlight: list[int] = []
    for idx, a in enumerate(analyses):
        g = get_path(a.anova, "global") or {}
        local_nll = a.nll("local", NLL_ENSEMBLE, "nll")
        pi95 = a.nll("local", NLL_ENSEMBLE, "pi95_coverage")
        if abs(a.ref.tau - locked_tau) <= _LOCK_TOL:
            highlight.append(idx)
            tau_label = f"{_tau_text(a.ref.tau)} ★"
        else:
            tau_label = _tau_text(a.ref.tau)
        rows.append([
            tau_label,
            _cell_pair(
                a.quality.get("tm_mean"),
                a.quality.get("tm_ens_medoid")),
            fmt(a.quality.get("lddt_ca_hard_mean"), 3),
            fmt(g.get("aleatoric_unbiased"), 3),
            fmt(g.get("epistemic_unbiased"), 3),
            fmt(a.collinearity.get("pooled_residue"), 3),
            fmt(a.ranking.get("residue_spearman_vs_lddt"), 3),
            f"{fmt(local_nll, 3)} [{fmt(pi95, 3)}]",
        ])
    locked = min(
        analyses,
        key=lambda item: abs(item.ref.tau - locked_tau),
    )
    cal_nll = locked.nll("local", NLL_ENSEMBLE, "cal_nll")
    return render_summary_table(
        "Table 2 — Deep Ensemble SDE τ-Sweep — "
        f"M = {m_count} × K = {k_count}, {split_text}, N = {n_count}",
        [
            "τ", "TM (Mean / Ens-Medoid)", "Hard lDDT-Cα",
            "Global Ale (Å²)", "Global Epi (Å²)",
            "Collinearity ρ (All-Res)", "All-Res ρ",
            "Local NLL [PI95]",
        ],
        rows,
        note=(
            f"Table 2 reports the Deep Ensemble (M = {m_count} × "
            f"K = {k_count}) on {split_text} (N = {n_count}). All values "
            "use unbiased ANOVA estimators. Collinearity is All-Res "
            "ρ(local_epi, local_ale), matching Figure 1b; All-Res ρ is "
            "the residue-level Spearman ρ between predicted uncertainty "
            "and 1 − Hard lDDT over pooled residues. ★ marks the locked "
            f"operating point τ* = {_tau_text(locked_tau)}. Local NLL "
            "uses the Deep Ensemble total predictive variance; brackets "
            "show raw 95% PI coverage. Five-fold CV-calibrated NLL at "
            f"τ* = {_tau_text(locked_tau)} is {fmt(cal_nll, 3)}."),
        highlight_rows=highlight,
        compact=True,
    )


def _build_section_two(
    analyses: Sequence[ConditionAnalysis], locked_tau: float, split: str
) -> str:
    figure = _sde_composite_figure(analyses, locked_tau)
    table = _sde_summary_table(analyses, locked_tau, split)
    first = analyses[0]
    m_count = int(getattr(first, "M", 0) or 0)
    k_count = int(getattr(first, "K", 0) or 0)
    n_count = int(getattr(first, "N", 0) or 0)
    split_text = _split_label(split)
    figure_note = (
        f"Figure 1 evaluates the Deep Ensemble (M = {m_count} × "
        f"K = {k_count}) on {split_text} (N = {n_count}) across "
        f"{len(analyses)} SDE temperatures τ. Panel 1a: TM Mean, "
        "Ens-Medoid, Oracle-"
        f"{int(m_count) * int(k_count)}, and Hard lDDT-Cα versus τ "
        "(log x). Panel 1b: global unbiased aleatoric and epistemic "
        "variance (Å², log y left) and All-Res collinearity "
        "ρ(local_epi, local_ale) (right y). Panel 1c: local pairwise "
        "Gaussian NLL (nats, log y left) and raw 95% PI coverage "
        "(right y) with the 0.95 target line. Dotted vertical lines mark "
        f"locked τ* = {_tau_text(locked_tau)}. Legend groups: 1a "
        "structural quality, 1b variance & collinearity, 1c NLL & 95% PI.")
    return render_section(
        "sde-dynamics",
        f"2 · SDE Temperature Dynamics "
        f"({split_text}, {len(analyses)} SDE temperatures)",
        figure_card(
            figure, div_id="fig-sde-composite", note=figure_note,
        ) + table,
    )


# ---------------------------------------------------------------------------
# Section 3 — Distribution-shift disentanglement
# ---------------------------------------------------------------------------


def _ood_pair_map(
    summary: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    out: dict[tuple[str, str], Mapping[str, Any]] = {}
    ood = summary.get("ood_auroc") or {}
    for item in ood.get("pairs") or []:
        if isinstance(item, Mapping):
            out[(str(item.get("reference")), str(item.get("other")))] = item
    return out


def _shift_contrast_figure(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rungs = shift_summary.get("rungs") or {}
    x_labels = [_RUNG_SHORT[key] for key in _RUNG_KEYS]
    plddt_vals: list[float] = []
    true_vals: list[float] = []
    share_vals: list[float] = []
    for key in _RUNG_KEYS:
        sf1 = _plddt_rung_block(diag, key, "sf1")
        has_truth = bool((rungs.get(key) or {}).get("has_truth"))
        plddt_vals.append(_sf1_mean_plddt_res(sf1))
        true_vals.append(
            _sf1_mean_true_res(sf1)
            if has_truth else float("nan"))
        share_block = get_path(
            rungs, key, "uncertainty", "epistemic_share") or {}
        share_vals.append(number(share_block.get("median")))
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.14,
        specs=[[{"secondary_y": True}, {}]],
        subplot_titles=(
            "2a · Shift ladder: quality & epistemic share",
            "2b · OOD AUROC across shift pairs",
        ),
    )
    fig.add_trace(go.Bar(
        x=x_labels, y=share_vals, name="Deep Epistemic Share (%)",
        marker_color="rgba(43,108,176,0.28)",
        marker_line_color="#2b6cb0", marker_line_width=1,
        hovertemplate=(
            "Epistemic share<br>%{x}<br>%{y:.1f}%<extra></extra>"),
    ), row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(
        x=x_labels, y=plddt_vals, mode="lines+markers",
        name="pLDDT SF1 (res)",
        line=dict(color="#805ad5", width=2.4),
        marker=dict(size=8, color="#805ad5"),
        hovertemplate=(
            "pLDDT SF1 (res)<br>%{x}<br>%{y:.3f}<extra></extra>"),
    ), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(
        x=x_labels, y=true_vals, mode="lines+markers",
        name="True Hard lDDT-Cα (res)",
        line=dict(color="#2f855a", width=2.4),
        marker=dict(size=8, color="#2f855a"),
        hovertemplate=(
            "True Hard lDDT-Cα (res)<br>%{x}<br>%{y:.3f}"
            "<extra></extra>"),
    ), row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="pLDDT / Hard lDDT (res)", range=[0.0, 1.05],
        row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Epistemic share (%)", range=[0.0, 100.0],
        row=1, col=1, secondary_y=True)

    pairs = _ood_pair_map(shift_summary)
    subsets = get_path(shift_summary, "ood_auroc", "near_ood_subsets") or {}
    id_block = get_path(
        diag, "shift_ladder", "ood_auroc", "id_all") or {}
    valid_block = get_path(
        diag, "shift_ladder", "ood_auroc", "valid_all") or {}
    id_ci_block = get_path(
        diag, "shift_ladder", "ood_auroc_ci", "id_all") or {}
    valid_ci_block = get_path(
        diag, "shift_ladder", "ood_auroc_ci", "valid_all") or {}
    id_plddt = _as_map(id_block.get("plddt_sf1"))
    valid_plddt = _as_map(valid_block.get("plddt_sf1"))
    id_plddt_ci = _as_map(id_ci_block.get("plddt_sf1"))
    valid_plddt_ci = _as_map(valid_ci_block.get("plddt_sf1"))
    pair_labels = (
        "Train vs.<br>Solved Valid", "Train vs.<br>De Novo",
        "Valid vs.<br>De Novo", "Valid vs.<br>Shuffled",
    )

    def _score_block(which: str) -> Mapping[str, Any]:
        if which == "solved":
            block = subsets.get("near_ood_solved") or {}
            return block.get("scores") or {}
        if which == "train_denovo":
            item = pairs.get(("id", "denovo")) or {}
            return item.get("scores") or {}
        if which == "valid_denovo":
            item = pairs.get(("near_ood", "denovo")) or {}
            return item.get("scores") or {}
        item = pairs.get(("near_ood", "shuffled")) or {}
        return item.get("scores") or {}

    blocks = [
        _score_block(k)
        for k in ("solved", "train_denovo", "valid_denovo",
                  "valid_shuffled")
    ]
    plddt_series = [
        number(id_plddt.get("ID_vs_NearOOD_Solved")),
        number(id_plddt.get("ID_vs_DeNovo")),
        number(valid_plddt.get("valid_vs_denovo")),
        number(valid_plddt.get("valid_vs_shuffled")),
    ]
    plddt_ci_blocks = [
        _as_map(id_plddt_ci.get("ID_vs_NearOOD_Solved")),
        _as_map(id_plddt_ci.get("ID_vs_DeNovo")),
        _as_map(valid_plddt_ci.get("valid_vs_denovo")),
        _as_map(valid_plddt_ci.get("valid_vs_shuffled")),
    ]

    def _error_y(
        values: list[float],
        ci_blocks: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        plus: list[float] = []
        minus: list[float] = []
        for value, block in zip(values, ci_blocks, strict=True):
            ci = block.get("ci") if isinstance(block, Mapping) else None
            if isinstance(ci, (list, tuple)) and len(ci) >= 2:
                lo, hi = number(ci[0]), number(ci[1])
                if np.isfinite(lo) and np.isfinite(hi) and np.isfinite(value):
                    plus.append(max(hi - value, 0.0))
                    minus.append(max(value - lo, 0.0))
                else:
                    plus.append(0.0)
                    minus.append(0.0)
            else:
                plus.append(0.0)
                minus.append(0.0)
        return dict(
            type="data", array=plus, arrayminus=minus,
            color="#4a5568", thickness=1.2, width=3)

    for score_key, name, color in (
        ("epistemic_share", "Deep Epi Share", "#2b6cb0"),
        ("global_epistemic", "Deep Global Epi", "#63b3ed"),
        ("global_aleatoric", "Deep Global Ale", "#e67e22"),
        ("plddt_sf1", "pLDDT SF1", "#805ad5"),
    ):
        if score_key == "plddt_sf1":
            values = plddt_series
            ci_blocks = plddt_ci_blocks
        else:
            values = [
                number((block.get(score_key) or {}).get("auroc"))
                for block in blocks
            ]
            ci_blocks = [
                block.get(score_key) or {} for block in blocks
            ]
        error_y = _error_y(values, ci_blocks)
        fig.add_trace(go.Bar(
            x=pair_labels, y=values, name=name, marker_color=color,
            error_y=error_y,
            hovertemplate=(
                f"{name}<br>%{{x}}<br>AUROC=%{{y:.3f}}<extra></extra>"),
        ), row=1, col=2)
    fig.add_hline(
        y=0.5, line=dict(color="#8b95a3", width=1.2, dash="dash"),
        row=1, col=2)
    fig.update_yaxes(
        title_text="OOD AUROC", range=[0.0, 1.05], row=1, col=2)
    fig.update_xaxes(
        tickangle=0, tickfont=dict(size=10), row=1, col=2)
    _base_layout(fig, height=520, legend_y=-0.28)
    fig.update_layout(
        barmode="group",
        margin=dict(l=62, r=22, t=72, b=124),
        legend=dict(
            orientation="h", yanchor="top", y=-0.22,
            xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    return fig


def _signal_auroc(scores: Mapping[str, Any], signal: str) -> float:
    return number(_as_map(scores.get(signal)).get("auroc"))


def _shift_pair_auroc(
    shift_summary: Mapping[str, Any],
    ref: str,
    other: str,
    signal: str,
) -> float:
    pairs = _ood_pair_map(shift_summary)
    item = pairs.get((ref, other)) or {}
    return _signal_auroc(_as_map(item.get("scores")), signal)


def _diag_pair_value(
    diag: Mapping[str, Any] | None,
    group: str,
    signal: str,
    pair: str,
) -> float:
    block = _as_map(get_path(
        diag, "shift_ladder", "ood_auroc", group, signal))
    return number(block.get(pair))


def _shift_summary_table(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
    split: str,
    meta: Mapping[str, Any] | None = None,
) -> str:
    rungs = shift_summary.get("rungs") or {}
    id_params = _as_map(get_path(rungs, "id", "params"))
    m_count = number(id_params.get("M"))
    k_count = number(id_params.get("K"))
    if isinstance(meta, Mapping) and meta.get("deep_m"):
        m_count = number(meta.get("deep_m"))
        k_count = number(meta.get("deep_k"))
    draw_text = (
        f"M = {int(m_count)} × K = {int(k_count)}"
        if np.isfinite(m_count) and np.isfinite(k_count)
        else "M = 10 × K = 25")
    rows: list[list[str]] = []
    for key in _RUNG_KEYS:
        profile = rungs.get(key) or {}
        has_truth = bool(profile.get("has_truth"))
        acc = profile.get("accuracy") or {}
        unc = profile.get("uncertainty") or {}
        cal = profile.get("error_calibration") or {}
        epi = number(get_path(unc, "global_epistemic", "median"))
        ale = number(get_path(unc, "global_aleatoric", "median"))
        share = number(get_path(unc, "epistemic_share", "median"))
        sf1 = _plddt_rung_block(diag, key, "sf1")
        plddt_res = _sf1_mean_plddt_res(sf1)
        true_res = _sf1_mean_true_res(sf1)
        bias = _sf1_bias_res(sf1)
        ece = _sf1_ece_res(sf1)
        if has_truth:
            err_cell = (
                f"{fmt(cal.get('across_protein_rho_epi_vs_tm_err'), 3)} / "
                f"{fmt(cal.get('pooled_residue_rho_local_epi_vs_lddt_err'), 3)}"
            )
            plddt_err_cell = (
                f"{fmt(_sf1_prot_err_rho(sf1), 3)} / "
                f"{fmt(_sf1_all_err_rho(sf1), 3)}")
            lddt_cell = f"{fmt(plddt_res, 3)} / {fmt(true_res, 3)}"
            bias_cell = f"{signed(bias, 3)} / {fmt(ece, 3)}"
        else:
            err_cell = "—"
            plddt_err_cell = "—"
            lddt_cell = f"{fmt(plddt_res, 3)} / —"
            bias_cell = "—"
        rows.append([
            f"{_rung_label(key, split)} ({profile.get('n', '—')})",
            fmt(acc.get("tm_ens_medoid"), 3) if has_truth else "—",
            fmt(acc.get("lddt_ca_hard_mean"), 3) if has_truth else "—",
            f"{fmt(epi, 3)} / {fmt(ale, 3)}",
            f"{fmt(share, 1)}%" if np.isfinite(share) else "—",
            err_cell,
            plddt_err_cell,
            lddt_cell,
            bias_cell,
        ])
    id_pairs = ", ".join(sorted(_as_map(get_path(
        diag, "shift_ladder", "ood_auroc", "id_all",
        "plddt_sf1")).keys()))
    valid_pairs = ", ".join(sorted(_as_map(get_path(
        diag, "shift_ladder", "ood_auroc", "valid_all",
        "plddt_sf1")).keys()))
    rung_desc = ", ".join(
        f"{_RUNG_LABELS[key]} ({_RUNG_NOTES[key]})" for key in _RUNG_KEYS)
    note = (
        f"Rungs: {rung_desc}; OOD Shuffled is ground-truth-free. "
        "Global Epi / Ale are per-protein medians of unbiased ANOVA "
        "estimators (Å²). Deep Error ρ: Prot = Spearman(global "
        "epistemic, 1 − TM Mean) across proteins; All-Res = "
        "Spearman(local epistemic, 1 − Hard lDDT) over pooled residues. "
        "pLDDT Error ρ: Prot = Spearman(1 − mean pLDDT, 1 − TM Mean) "
        "across proteins; All-Res = Spearman(1 − pLDDT_i, 1 − Hard "
        "lDDT_i) over pooled residues. pLDDT / True lDDT are "
        "residue-level pooled means on matched model_00 draws; pLDDT "
        "Bias = pLDDT − True lDDT; 10-bin ECE over equal-width "
        "[b/10, (b+1)/10) residue bins. Pairs stored in summary.json but "
        "not plotted in Panel 2b: id_all "
        f"[{id_pairs or '—'}]; valid_all [{valid_pairs or '—'}] under "
        "shift_ladder.ood_auroc and shift_ladder.ood_auroc_ci.")
    return render_summary_table(
        "Table 3 — 4-Rung Distribution-Shift Summary — Deep Ensemble "
        f"{draw_text} & model_00 pLDDT SF1, τ = 1.0",
        [
            "Rung (N)", "Deep TM (Ens-Medoid)", "Deep Hard lDDT-Cα",
            "Global Epi / Ale (Å²)", "Epi Share (%)",
            "Deep Error ρ (Prot / All-Res)",
            "pLDDT Error ρ (Prot / All-Res)",
            "pLDDT / True lDDT (res)", "pLDDT Bias / ECE (res)",
        ],
        rows,
        note=note,
        compact=True,
    )


def _build_section_three(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
    split: str,
    meta: Mapping[str, Any] | None = None,
) -> str:
    figure = _shift_contrast_figure(shift_summary, diag)
    table = _shift_summary_table(shift_summary, diag, split, meta=meta)
    note = (
        "Panel 2a plots residue-level pLDDT SF1 predicted mean and "
        "residue-level matched True Hard lDDT-Cα (model_00) against rung "
        "(left axis), with Deep Ensemble median Epistemic Share (%) "
        "(right axis). Panel 2b plots AUROC with 95% bootstrap CIs "
        "(n_boot = 500, seed = 42) for four shift pairs: Train vs. "
        "Solved Valid (ID Training vs. ID Validation, TM ≥ 0.5), Train "
        "vs. De Novo (ID Training vs. OOD De Novo), Valid vs. De Novo "
        "(ID Validation vs. OOD De Novo), and Valid vs. Shuffled "
        "(ID Validation vs. OOD Shuffled). Higher scores separate the "
        "post-shift (other) cohort from the reference cohort. Series: "
        "Deep Epi Share (epistemic share), Deep Global Epi, Deep Global "
        "Ale, and pLDDT SF1 (1 − mean pLDDT).")
    return render_section(
        "shift-disentanglement",
        "3 · Distribution-Shift Disentanglement (τ = 1.0)",
        figure_card(
            figure, div_id="fig-shift-contrast",
            note=note,
        ) + table,
    )


# ---------------------------------------------------------------------------
# Section 4 — UQ baselines benchmark & shift overconfidence
# ---------------------------------------------------------------------------


def _baseline_summary(
    summary: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    entry = get_path(summary, "methods", key)
    if not isinstance(entry, Mapping):
        return {}
    block = entry.get("summary")
    return block if isinstance(block, Mapping) else {}


def _oracle_from_csv(path: Path) -> float:
    if not path.is_file():
        return float("nan")
    values: list[float] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            raw = row.get("tm_oracle")
            if raw is None:
                continue
            value = number(raw)
            if np.isfinite(value):
                values.append(value)
    return float(np.mean(values)) if values else float("nan")


def _baseline_calibration_cell(
    summary: Mapping[str, Any], key: str
) -> str:
    entry = get_path(summary, "methods", key) or {}
    family = entry.get("family")
    s = _baseline_summary(summary, key)
    if family == "plddt":
        ece = number(s.get("plddt_residue_ece"))
        return fmt(ece, 3) if np.isfinite(ece) else "—"
    nll = number(s.get("local_nll"))
    if not np.isfinite(nll):
        return "—"
    pi95 = number(s.get("local_nll_pi95"))
    if np.isfinite(pi95):
        return f"{fmt(nll, 3)} [{100.0 * pi95:.1f}%]"
    return fmt(nll, 3)


def _meta_int(*sources: Mapping[str, Any], key: str) -> int | None:
    for source in sources:
        value = source.get(key)
        if value is None:
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed > 0:
            return parsed
    return None


def _benchmark_meta(
    comparison: Mapping[str, Any],
    *,
    scope_m: int,
    scope_k: int,
    sm_std: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive draw budgets from stored summary metadata (with fallbacks)."""
    deep_entry = get_path(comparison, "methods", "deep_ensemble") or {}
    deep_sum = _baseline_summary(comparison, "deep_ensemble")
    single_entry = get_path(comparison, "methods", "single_model") or {}
    single_sum = _baseline_summary(comparison, "single_model")
    mc_entry = get_path(comparison, "methods", "mc_dropout") or {}
    mc_sum = _baseline_summary(comparison, "mc_dropout")
    plddt_sum = get_path(comparison, "plddt", "summary") or {}
    plddt_entry = get_path(comparison, "methods", "plddt_sf1_k25") or {}
    plddt_s = _baseline_summary(comparison, "plddt_sf1_k25")
    deep_m = (
        _meta_int(deep_entry, deep_sum, key="M")
        or int(scope_m or 0) or None
    )
    deep_k = (
        _meta_int(deep_entry, deep_sum, key="K")
        or int(scope_k or 0) or None
    )
    if deep_m and not deep_k:
        n_draws = _meta_int(deep_entry, deep_sum, key="n_draws")
        if n_draws:
            deep_k = max(1, n_draws // deep_m)
    if not deep_m:
        deep_m = 1
    single_k = (
        _meta_int(single_entry, single_sum, key="K")
        or _meta_int(single_entry, single_sum, key="n_samples")
        or _meta_int(single_entry, single_sum, key="n_draws")
        or int(sm_std.get("K") or sm_std.get("n_draws") or 0)
        or None
    )
    mc_m = (
        _meta_int(mc_entry, mc_sum, key="M")
        or int(scope_m or 0) or None
    )
    mc_k = (
        _meta_int(mc_entry, mc_sum, key="K")
        or int(scope_k or 0) or None
    )
    if mc_m and not mc_k:
        n_draws = _meta_int(mc_entry, mc_sum, key="n_draws")
        if n_draws:
            mc_k = max(1, n_draws // mc_m)
    plddt_k = (
        _meta_int(plddt_sum, plddt_entry, plddt_s, key="K")
        or _meta_int(plddt_entry, plddt_s, key="n_draws")
        or 25
    )
    plddt_m = (
        _meta_int(plddt_sum, plddt_entry, plddt_s, key="M")
        or int(scope_m or 0) or None
    )
    deep_k = deep_k or 1
    single_k = single_k or 1
    mc_m = mc_m or 1
    mc_k = mc_k or 1
    oracle_draws = int(deep_m) * int(deep_k)
    return {
        "deep_m": int(deep_m), "deep_k": int(deep_k),
        "single_k": int(single_k),
        "mc_m": int(mc_m), "mc_k": int(mc_k),
        "plddt_m": plddt_m, "plddt_k": int(plddt_k),
        "oracle_draws": oracle_draws,
        "labels": {
            "deep_ensemble": (
                f"Deep Ensemble (M = {int(deep_m)} × K = {int(deep_k)})"),
            "single_model": (
                f"Single-Model Spread (K = {int(single_k)})"),
            "mc_dropout": (
                "Locked-Mask MC Dropout "
                f"(M = {int(mc_m)} × K = {int(mc_k)})"),
            "plddt_sf1_k25": (
                f"pLDDT SF1 (K = {int(plddt_k)})"),
        },
        "selection": {
            "deep_ensemble": "Ens-Medoid",
            "single_model": "Medoid",
            "mc_dropout": "Ens-Medoid",
            "plddt_sf1_k25": "Argmax pLDDT",
        },
        "risk_labels": {
            "deep_ensemble": "Deep Ensemble",
            "single_model": f"Single-Model K = {int(single_k)}",
            "mc_dropout": "MC Dropout",
            "plddt_sf1_k25": f"pLDDT SF1 K = {int(plddt_k)}",
        },
    }


def _mc_dropout_oracle(
    comparison: Mapping[str, Any],
    baselines_dir: Path | None = None,
) -> float:
    """Read MC Dropout oracle TM from comparison summary, else source CSV."""
    method = get_path(comparison, "methods", "mc_dropout") or {}
    summary = _baseline_summary(comparison, "mc_dropout")
    for value in (method.get("tm_oracle"), summary.get("tm_oracle")):
        parsed = number(value)
        if np.isfinite(parsed):
            return parsed
    paths: list[Path] = []
    source = (
        get_path(comparison, "source_dirs", "mc_dropout")
        or (method.get("source_dir") if isinstance(method, Mapping) else None)
    )
    if source:
        paths.append(Path(str(source)) / "ensemble_per_protein.csv")
    if baselines_dir is not None:
        paths.extend(sorted(
            Path(baselines_dir).glob("mc_dropout_*/ensemble_per_protein.csv")
        ))
    for path in paths:
        parsed = _oracle_from_csv(path)
        if np.isfinite(parsed):
            return parsed
    return float("nan")


def _single_model_oracle(
    comparison: Mapping[str, Any], sm_std: Mapping[str, Any]
) -> float:
    for source in (
        sm_std,
        _baseline_summary(comparison, "single_model"),
        get_path(comparison, "methods", "single_model") or {},
    ):
        for key in ("tm_oracle", "tm_oracle_250"):
            parsed = number(source.get(key))
            if np.isfinite(parsed):
                return parsed
    return float("nan")


def _within_mean_rho(summary: Mapping[str, Any]) -> float:
    for key in (
        "res_spearman_within_mean",
        "within_chain_mean_rho",
        "within_chain_median_rho",
    ):
        value = number(summary.get(key))
        if np.isfinite(value):
            return value
    return float("nan")


def _master_benchmark_table(
    comparison: Mapping[str, Any],
    *,
    deep_oracle: float,
    mc_oracle: float,
    sm_std: Mapping[str, Any],
    split: str,
    n_proteins: int,
    scope_m: int = 1,
    scope_k: int = 1,
) -> str:
    meta = _benchmark_meta(
        comparison, scope_m=scope_m, scope_k=scope_k, sm_std=sm_std)
    labels = meta["labels"]
    selection = meta["selection"]
    oracle_draws = meta["oracle_draws"]
    split_text = _split_label(split)
    rows: list[list[str]] = []
    for key in _BASELINE_KEYS:
        entry = get_path(comparison, "methods", key)
        if not isinstance(entry, Mapping):
            continue
        s = _baseline_summary(comparison, key)
        oracle = float("nan")
        if key == "deep_ensemble":
            oracle = deep_oracle
        elif key == "single_model":
            oracle = _single_model_oracle(comparison, sm_std)
        elif key == "mc_dropout":
            oracle = mc_oracle
        elif key.startswith("plddt"):
            oracle = number(s.get("tm_oracle"))
        selected = fmt(s.get("tm_selected"), 3)
        tm_cell = (
            f"{selected} ({fmt(oracle, 3)})"
            if np.isfinite(oracle) else selected)
        per_prot = number(s.get("within_res_rho_all"))
        if not np.isfinite(per_prot):
            per_prot = _within_mean_rho(s)
        all_res = number(s.get("all_res_rho"))
        if not np.isfinite(all_res):
            all_res = number(s.get("pooled_residue_rho"))
        protein_rho = number(s.get("protein_rho"))
        if not np.isfinite(protein_rho):
            protein_rho = number(s.get("across_protein_rho"))
        retained = number(s.get("retained_tm_at_80"))
        if not np.isfinite(retained):
            retained = number(s.get("retained_tm_80"))
        fail_rate = number(s.get("failure_rate_at_80"))
        sel_label = (
            selection.get(key)
            or _SELECTION_LABELS.get(key, "—"))
        rows.append([
            labels[key],
            sel_label,
            tm_cell,
            fmt(protein_rho, 3),
            f"{fmt(per_prot, 3)} / {fmt(all_res, 3)}",
            fmt(retained, 3),
            fmt(fail_rate, 3),
            fmt(s.get("auroc_tm50"), 3),
            _baseline_calibration_cell(comparison, key),
        ])
    note = (
        "Rows are compute-matched at "
        f"{oracle_draws} draws: Deep Ensemble M = {meta['deep_m']} × "
        f"K = {meta['deep_k']}; Single-Model Spread "
        f"K = {meta['single_k']}; Locked-Mask MC Dropout "
        f"M = {meta['mc_m']} × K = {meta['mc_k']}; pLDDT SF1 "
        f"K = {meta['plddt_k']}. Selection rule: Ens-Medoid, Medoid, "
        "Ens-Medoid, and Argmax mean pLDDT respectively. TM Selected is "
        "the selected draw's TM Mean; Oracle-"
        f"{oracle_draws} is the per-protein maximum TM across the same "
        "draws. Protein ρ = Spearman(protein uncertainty, 1 − TM Mean) "
        "across proteins. Per-Prot Res ρ = mean per-protein residue "
        "Spearman ρ(uncertainty, 1 − Hard lDDT); All-Res ρ = single "
        "Spearman ρ over all residues pooled across proteins. Retained "
        "TM @ 80% = mean TM Mean among the top-80% most confident "
        "proteins; Fail Rate @ 80% = fraction with TM Mean < 0.5 among "
        "the top-80% most confident proteins. AUROC (TM < 0.5) uses "
        "TM Mean < 0.50 as the positive label. Calibration column: "
        "distance-UQ rows show Local Gaussian NLL [raw 95% PI coverage] "
        "over pairs < 15 Å; the pLDDT row shows 10-bin residue ECE. "
        "pLDDT uncertainty = 1 − mean pLDDT averaged across "
        f"K = {meta['plddt_k']} draws; selection = argmax mean pLDDT "
        "draw.")
    return render_summary_table(
        "Table 4 — Master UQ Benchmark — Compute-Matched "
        f"{oracle_draws} Draws, {split_text}, τ = 1.0, "
        f"N = {n_proteins}",
        [
            "Method", "Selection",
            f"TM Selected (Oracle-{oracle_draws})", "Protein ρ",
            "Res ρ (Per-Prot / All-Res)", "Retained TM @ 80%",
            "Fail Rate @ 80%", "AUROC (TM < 0.5)", "Calibration",
        ],
        rows,
        note=note,
        compact=True,
    )


def _stratified_benchmark_table(
    comparison: Mapping[str, Any],
    *,
    split: str,
    labels: Mapping[str, str],
) -> str:
    deep = _baseline_summary(comparison, "deep_ensemble")
    raw_solved = number(deep.get("n_solved"))
    raw_unsolved = number(deep.get("n_unsolved"))
    n_solved = int(raw_solved) if np.isfinite(raw_solved) else None
    n_unsolved = (
        int(raw_unsolved) if np.isfinite(raw_unsolved) else None)
    solved_header = "Solved Per-Prot / All-Res ρ"
    unsolved_header = "Unsolved Per-Prot / All-Res ρ"
    cohort_text = "Deep Ensemble TM Ens-Medoid ≥ 0.5"
    if n_solved is not None:
        solved_header += f" (n={n_solved})"
        cohort_text += f" (Solved n={n_solved}"
    if n_unsolved is not None:
        unsolved_header += f" (n={n_unsolved})"
        cohort_text += (
            f", Unsolved n={n_unsolved})" if n_solved is not None
            else f" (Unsolved n={n_unsolved}")
    elif n_solved is not None:
        cohort_text += ")"
    rows: list[list[str]] = []
    for key in _BASELINE_KEYS:
        s = _baseline_summary(comparison, key)
        if not s:
            continue
        rows.append([
            labels.get(key, key),
            f"{fmt(s.get('within_res_rho_solved'), 3)} / "
            f"{fmt(s.get('pooled_res_rho_solved'), 3)}",
            f"{fmt(s.get('within_res_rho_unsolved'), 3)} / "
            f"{fmt(s.get('pooled_res_rho_unsolved'), 3)}",
        ])
    note = (
        f"Shared cohort partition: {cohort_text}, identical paired "
        "proteins across methods. Per-Prot Res ρ = mean per-protein "
        "residue Spearman ρ(uncertainty, 1 − Hard lDDT); All-Res ρ = "
        "single Spearman ρ over all residues pooled across proteins.")
    return render_summary_table(
        "Table 4b — Residue-ρ Stratification — Solved TM ≥ 0.5 vs. "
        f"Unsolved TM < 0.5, {_split_label(split)}",
        ["Method", solved_header, unsolved_header],
        rows,
        note=note,
        compact=True,
    )


def _paired_delta_table(
    comparison: Mapping[str, Any],
    *,
    meta: Mapping[str, Any],
) -> str:
    paired = comparison.get("paired_bootstrap") or {}
    specs = (
        (
            "deep_vs_single_model",
            f"vs. Single-Model K = {int(meta['single_k'])}",
        ),
        (
            "deep_vs_mc_dropout",
            "vs. MC Dropout M = "
            f"{int(meta['mc_m'])} × K = {int(meta['mc_k'])}",
        ),
        (
            "deep_vs_plddt_sf1_k25",
            f"vs. pLDDT SF1 K = {int(meta['plddt_k'])}",
        ),
    )
    metrics = (
        "tm_selected", "protein_rho", "within_res_rho_all",
        "within_res_rho_solved", "all_res_rho",
        "retained_tm_at_80", "auroc_tm50", "local_nll",
    )
    rows: list[list[str]] = []
    for comp_key, label in specs:
        block = _as_map(paired.get(comp_key))
        block_metrics = _as_map(block.get("metrics"))
        rows.append(
            [label]
            + [_delta_ci_cell(block_metrics.get(metric))
               for metric in metrics])
    note = (
        "Paired protein-level bootstrap resamples paired proteins with "
        "replacement (n_boot = 1,000, seed = 42), reports Δ = Deep "
        "Ensemble − Baseline point differences with 95% percentile CIs, "
        f"and defines pLDDT uncertainty as 1 − mean pLDDT averaged across "
        f"K = {int(meta['plddt_k'])} draws (negative Δ Local NLL = lower "
        "NLL for Deep Ensemble).")
    return render_summary_table(
        "Table 4c — Paired-Bootstrap Deltas vs. Deep Ensemble — "
        "Deep − Baseline, 1,000 Protein Resamples, 95% CI",
        [
            "Baseline", "Δ TM Selected", "Δ Protein ρ",
            "Δ Per-Prot Res ρ (All)", "Δ Per-Prot Res ρ (Solved)",
            "Δ All-Res ρ", "Δ Retained TM @ 80%",
            "Δ AUROC (TM < 0.5)", "Δ Local NLL",
        ],
        rows,
        note=note,
        compact=True,
    )


def _regime_bins(regime: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    bins = regime.get("bins")
    if isinstance(bins, Sequence) and not isinstance(bins, (str, bytes)):
        cleaned = [item for item in bins if isinstance(item, Mapping)]
        if cleaned:
            return cleaned
    pred_raw = regime.get("pred")
    true_raw = regime.get("true")
    if pred_raw is None or true_raw is None:
        return []
    pred = np.asarray(pred_raw, dtype=np.float64)
    true = np.asarray(true_raw, dtype=np.float64)
    keep = np.isfinite(pred) & np.isfinite(true)
    pred, true = pred[keep], true[keep]
    if pred.size == 0:
        return []
    total = int(pred.size)
    edges = np.linspace(0.0, 1.0, 11)
    out: list[dict[str, Any]] = []
    for idx in range(10):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        sel = (
            (pred >= lo) & (pred <= hi) if idx == 9
            else (pred >= lo) & (pred < hi)
        )
        count = int(sel.sum())
        if count == 0:
            out.append({
                "bin": idx + 1, "lower": lo, "upper": hi,
                "bin_count": 0, "bin_frac": 0.0,
                "mean_pred_plddt": None, "mean_obs_lddt": None,
            })
            continue
        out.append({
            "bin": idx + 1, "lower": lo, "upper": hi,
            "bin_count": count, "bin_frac": count / total,
            "mean_pred_plddt": float(pred[sel].mean()),
            "mean_obs_lddt": float(true[sel].mean()),
        })
    return out


def _baseline_utility_figure(
    comparison: Mapping[str, Any],
    reliability: Sequence[Mapping[str, Any]],
    *,
    risk_labels: Mapping[str, str] | None = None,
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.10,
        vertical_spacing=0.16,
        specs=[[{}, {}], [{}, None]],
        subplot_titles=(
            "3a · Mean Retained TM-score vs. coverage",
            "3b · Fold-failure rate (TM < 0.5) vs. coverage",
            "3c · Residue-level pLDDT SF1 reliability",
        ),
    )
    labels = risk_labels or {}

    def _retained_xy(
        block: Mapping[str, Any],
    ) -> tuple[list[float], list[float]]:
        retained = _as_map(block.get("retained_tm_curve"))
        cov = [float(v) for v in (retained.get("coverage") or [])]
        val = [float(v) for v in (retained.get("retained_tm") or [])]
        if cov and val:
            return cov, val
        old = _as_map(block.get("curve")) or _as_map(
            block.get("protein"))
        cov = [float(v) for v in (old.get("coverage") or [])]
        risk = [float(v) for v in (old.get("risk") or [])]
        if cov and risk:
            return cov, [1.0 - float(r) for r in risk]
        return [], []

    def _failure_xy(
        block: Mapping[str, Any],
    ) -> tuple[list[float], list[float]]:
        fail = _as_map(block.get("failure_rate_curve"))
        return (
            [float(v) for v in (fail.get("coverage") or [])],
            [float(v) for v in (fail.get("failure_rate") or [])],
        )

    curves: list[tuple[
        str, str, str, list[float], list[float], list[float], list[float]
    ]] = []
    for key, color in _RISK_METHODS:
        label = labels.get(key, key)
        block = _as_map(get_path(
            comparison, "methods", key, "curves"))
        rcov, rval = _retained_xy(block)
        fcov, fval = _failure_xy(block)
        curves.append((label, color, "solid", rcov, rval, fcov, fval))
    random_oracle = _as_map(comparison.get("random_oracle_curves"))
    protein_oracle = _as_map(random_oracle.get("protein"))
    for kind, label, color, dash in (
        ("random", "Random", "#a0aec0", "dot"),
        ("oracle", "Oracle", "#1a202c", "dash"),
    ):
        block = _as_map(protein_oracle.get(kind))
        rcov, rval = _retained_xy(block)
        fcov, fval = _failure_xy(block)
        curves.append((label, color, dash, rcov, rval, fcov, fval))

    first_3ab = True
    for label, color, dash, rcov, rval, fcov, fval in curves:
        if rcov and rval:
            group = (
                {"legendgrouptitle": {
                    "text": "3a–3b · Selective prediction"}}
                if first_3ab else {}
            )
            fig.add_trace(go.Scatter(
                x=rcov, y=rval, mode="lines", name=label,
                legendgroup="grp3ab",
                line=dict(color=color, width=2.2, dash=dash),
                hovertemplate=(
                    f"{label}<br>coverage=%{{x:.2f}}"
                    "<br>mean retained TM=%{y:.3f}<extra></extra>"),
                **group,
            ), row=1, col=1)
            first_3ab = False
        if fcov and fval:
            fig.add_trace(go.Scatter(
                x=fcov, y=fval, mode="lines", name=label,
                legendgroup="grp3ab", showlegend=False,
                line=dict(color=color, width=2.2, dash=dash),
                hovertemplate=(
                    f"{label}<br>coverage=%{{x:.2f}}"
                    "<br>failure rate=%{y:.3f}<extra></extra>"),
            ), row=1, col=2)
    fig.update_xaxes(
        title_text="Coverage", range=[0.0, 1.02], row=1, col=1)
    fig.update_yaxes(
        title_text="Mean Retained TM-score (higher is better)",
        range=[0.0, 1.02], row=1, col=1)
    fig.update_xaxes(
        title_text="Coverage", range=[0.0, 1.02], row=1, col=2)
    fig.update_yaxes(
        title_text="Fraction with TM < 0.5 (lower is better)",
        range=[0.0, 1.02], row=1, col=2)

    colors = {
        "ID Train": "#2b6cb0", "ID Valid": "#dd6b20",
        "OOD De Novo": "#008080",
    }
    ann_lines: list[str] = []
    first_3c = True
    for regime in reliability:
        label = str(regime.get("label"))
        color = colors.get(label, "#4a5568")
        bins = _regime_bins(regime)
        bx: list[float] = []
        by: list[float] = []
        sizes: list[float] = []
        custom: list[list[float]] = []
        for item in bins:
            frac = number(item.get("bin_frac"))
            count = number(item.get("bin_count"))
            pred = number(item.get("mean_pred_plddt"))
            obs = number(item.get("mean_obs_lddt"))
            if not (np.isfinite(frac) and frac >= 0.01
                    and np.isfinite(pred) and np.isfinite(obs)):
                continue
            bx.append(float(pred))
            by.append(float(obs))
            sizes.append(4.0 + 26.0 * float(frac))
            custom.append([float(count), float(frac)])
        if bx:
            group = (
                {"legendgrouptitle": {"text": "3c · Shift regime"}}
                if first_3c else {}
            )
            fig.add_trace(go.Scatter(
                x=bx, y=by, mode="lines+markers", name=label,
                legendgroup="grp3c",
                line=dict(color=color, width=2.2),
                marker=dict(size=sizes, color=color),
                customdata=custom,
                hovertemplate=(
                    f"{label}<br>mean predicted pLDDT=%{{x:.3f}}"
                    "<br>mean observed Hard lDDT=%{y:.3f}"
                    "<br>n=%{customdata[0]:.0f}"
                    "<br>bin_frac=%{customdata[1]:.4f}"
                    "<extra></extra>"),
                **group,
            ), row=2, col=1)
            first_3c = False
        ann_lines.append(
            f"{label}: bias {signed(regime.get('bias'), 3)} · "
            f"ECE {fmt(regime.get('ece'), 3)}")
    fig.add_trace(go.Scatter(
        x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", name="Identity",
        showlegend=False, hoverinfo="skip",
        line=dict(color="#1a202c", width=1.3, dash="dash"),
    ), row=2, col=1)
    if ann_lines:
        fig.add_annotation(
            x=0.02, y=0.98, xref="x3 domain", yref="y3 domain",
            xanchor="left", yanchor="top", showarrow=False,
            align="left", text="<br>".join(ann_lines),
            font=dict(size=9.5, color="#3b4252"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#d8dee9", borderwidth=1, borderpad=4)
    fig.update_xaxes(
        title_text="Mean predicted pLDDT SF1 (res)",
        range=[0.0, 1.05], row=2, col=1)
    fig.update_yaxes(
        title_text="Mean observed Hard lDDT-Cα (res)",
        range=[0.0, 1.05], row=2, col=1)
    _base_layout(fig, height=780)
    fig.update_layout(
        margin=dict(l=64, r=24, t=64, b=64),
        legend=dict(
            orientation="v", yanchor="bottom", y=0.02,
            xanchor="left", x=0.555, font=dict(size=10.5),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1", borderwidth=1,
            tracegroupgap=10),
    )
    return fig


def _build_section_four(
    comparison: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
    reliability: Sequence[Mapping[str, Any]],
    *,
    deep_oracle: float,
    mc_oracle: float,
    sm_std: Mapping[str, Any],
    split: str,
    n_proteins: int,
    scope_m: int = 1,
    scope_k: int = 1,
) -> str:
    del diag
    meta = _benchmark_meta(
        comparison, scope_m=scope_m, scope_k=scope_k, sm_std=sm_std)
    table = _master_benchmark_table(
        comparison,
        deep_oracle=deep_oracle,
        mc_oracle=mc_oracle,
        sm_std=sm_std,
        split=split,
        n_proteins=n_proteins,
        scope_m=scope_m,
        scope_k=scope_k,
    )
    strat_table = _stratified_benchmark_table(
        comparison, split=split, labels=meta["labels"])
    delta_table = _paired_delta_table(comparison, meta=meta)
    figure = _baseline_utility_figure(
        comparison, reliability,
        risk_labels=meta["risk_labels"],
    )
    note = (
        "Panel 3a: Mean Retained TM-score (mean TM Mean among the top-c "
        "most confident proteins, higher is better) versus coverage "
        "c ∈ (0, 1] for the four compute-matched 250-draw methods plus "
        "Random and Oracle. Panel 3b: fold-failure rate (fraction with "
        "TM Mean < 0.5 among the top-c most confident proteins, lower "
        "is better) versus coverage c ∈ (0, 1] for the same methods and "
        "references. Panel 3c: residue-level pLDDT SF1 reliability "
        "across shift regimes — equal-width 10-bin residue bins, mean "
        "predicted pLDDT versus mean observed Hard lDDT-Cα for ID Train, "
        "ID Valid, and OOD De Novo, dashed y = x reference line; marker "
        "diameter scales with bin residue share, connected lines show "
        "bins with bin_frac ≥ 0.01, and hover shows residue count n and "
        "bin_frac; annotation box lists full-residue signed bias and "
        "10-bin ECE for each regime. Bottom-right: grouped legend "
        "(3a–3b · Selective prediction; 3c · Shift regime).")
    return render_section(
        "uq-baselines",
        f"4 · UQ Baselines Benchmark ({_split_label(split)}, "
        "τ = 1.0)",
        table + strat_table + delta_table + figure_card(
            figure, div_id="fig-baseline-utility", note=note,
        ),
    )


# ---------------------------------------------------------------------------
# Section 5 — Physical manifestation & SUMO-1 flexibility
# ---------------------------------------------------------------------------


def _contiguous_runs(mask: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _sumo_figure(sumo_doc: Mapping[str, Any]) -> Any:
    import plotly.graph_objects as go

    fig = go.Figure()
    conditions = sumo_doc.get("tau_conditions") or {}
    cond = conditions.get("1") or conditions.get("1.0") or {}
    if not cond and conditions:
        key = sorted(conditions, key=lambda item: float(item))[0]
        cond = conditions.get(key) or {}
    profiles = cond.get("profiles") or {}
    residue_ids = np.asarray(
        sumo_doc.get("residue_index") or [], dtype=np.float64)
    nmr_var = np.asarray(
        sumo_doc.get("nmr_local_variance") or [], dtype=np.float64)
    ale = np.asarray(
        profiles.get("local_aleatoric") or [], dtype=np.float64)
    epi = np.asarray(
        profiles.get("local_epistemic") or [], dtype=np.float64)
    if residue_ids.size == 0:
        residue_ids = np.arange(1, nmr_var.size + 1, dtype=np.float64)
    for vals, label, color, dash in (
        (nmr_var, "NMR local variance", "#2b6cb0", "dot"),
        (ale, "Local Aleatoric (U)", "#dd6b20", "solid"),
        (epi, "Local Epistemic (U)", "#805ad5", "solid"),
    ):
        if vals.size != residue_ids.size:
            continue
        ys_log = np.where(vals > 0, vals, np.nan)
        fig.add_trace(go.Scatter(
            x=residue_ids, y=ys_log, mode="lines", name=label,
            line=dict(color=color, width=1.9, dash=dash),
            hovertemplate=(
                f"{label}<br>residue %{{x}}<br>%{{y:.4f}} Å²"
                "<extra></extra>"),
        ))
    rigid = [bool(v) for v in (sumo_doc.get("rigid_core_mask") or [])]
    flex = [bool(v) for v in (sumo_doc.get("flexible_mask") or [])]
    for mask, color in (
        (rigid, "rgba(43,108,176,0.25)"),
        (flex, "rgba(221,107,32,0.30)"),
    ):
        for start, end in _contiguous_runs(mask):
            if start >= residue_ids.size or end >= residue_ids.size:
                continue
            fig.add_vrect(
                x0=float(residue_ids[start]) - 0.5,
                x1=float(residue_ids[end]) + 0.5,
                fillcolor=color, line_width=0, layer="below")
    fig.update_xaxes(title_text="Residue index")
    sumo_ticks = _log_tick_values(
        list(nmr_var) + list(ale) + list(epi), factor=1.8)
    sumo_yaxis: dict[str, Any] = {
        "type": "log", "title_text": "Local variance (Å², log)",
    }
    if sumo_ticks:
        sumo_yaxis.update({
            "tickmode": "array", "tickvals": sumo_ticks,
            "ticktext": [f"{t:g}" for t in sumo_ticks],
        })
    fig.update_yaxes(**sumo_yaxis)
    _base_layout(fig, height=460, legend_y=-0.24)
    fig.update_layout(
        title=dict(
            text="Figure 4 — SUMO-1 (1A5R) 1D Flexibility Profile "
            "(τ = 1.0)",
            x=0.0, xanchor="left", font=dict(size=14)),
        margin=dict(l=62, r=22, t=72, b=104),
        legend=dict(
            orientation="h", yanchor="top", y=-0.18,
            xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    return fig


def _sumo_table(
    sumo_doc: Mapping[str, Any],
    *,
    meta: Mapping[str, Any] | None = None,
) -> str:
    conditions = sumo_doc.get("tau_conditions") or {}
    keys = sorted(conditions, key=lambda item: float(item))
    ordered = [conditions.get(key) or {} for key in keys]
    first = ordered[0] if ordered else {}
    flex_ref = number(
        (first.get("flexible_tails") or {}).get("nmr_local_var_mean"))
    rigid_ref = number(
        (first.get("rigid_core") or {}).get("nmr_local_var_mean"))
    headers = [
        "τ", "ρ(NMR var, Ale)", "ρ(NMR var, Epi)",
        f"Flexible Tails Ale / Epi (NMR {fmt(flex_ref, 2)})",
        f"Rigid Core Ale / Epi (NMR {fmt(rigid_ref, 2)})",
        "Tail Epi Share",
    ]
    rows: list[list[str]] = []
    for cond in ordered:
        corr = cond.get("correlations") or {}
        flex = cond.get("flexible_tails") or {}
        rigid = cond.get("rigid_core") or {}
        rows.append([
            _tau_text(cond.get("tau")),
            fmt(corr.get("nmr_local_var_vs_local_aleatoric"), 3),
            fmt(corr.get("nmr_local_var_vs_local_epistemic"), 3),
            f"{fmt(flex.get('local_aleatoric_mean'), 3)} / "
            f"{fmt(flex.get('local_epistemic_mean'), 3)}",
            f"{fmt(rigid.get('local_aleatoric_mean'), 3)} / "
            f"{fmt(rigid.get('local_epistemic_mean'), 3)}",
            f"{fmt(flex.get('epistemic_share_pct'), 1)}%",
        ])
    mid = (
        conditions.get("1") or conditions.get("1.0")
        or (ordered[len(ordered) // 2] if ordered else {})
    )
    mid_corr = mid.get("correlations") or {}
    has_meta = isinstance(meta, Mapping) and meta.get("deep_m")
    draw_text = (
        f"Deep Ensemble M = {int(meta['deep_m'])} × "
        f"K = {int(meta['deep_k'])}, "
        if has_meta else "")
    tau_labels = ", ".join(_tau_text(cond.get("tau")) for cond in ordered)
    return render_summary_table(
        "Table 5 — SUMO-1 (1A5R) Flexibility Summary — "
        f"{draw_text}N = 1, τ ∈ {{{tau_labels}}}",
        headers,
        rows,
        note=(
            "Flexible Tails = top-25% experimental NMR RMSF residues; "
            "Rigid Core = bottom-50% iterative rigid-core residues. "
            "Columns: Spearman ρ between experimental NMR local variance "
            "(variance of NMR conformer CA positions) and predicted local "
            "aleatoric / epistemic variance; mean local variance (Å²) in "
            "Flexible Tails and Rigid Core; Flexible-Tail epistemic share "
            "(%). The 80-residue rigid core matches crystallographic "
            "training homolog 1tgz-B at TM ≈ 0.88; the ~23 disordered "
            "N/C-terminal residues are unresolved in crystal structures "
            "and mobile in NMR. At τ = 1.0, ρ(NMR RMSF, Ale / Epi) is "
            f"{fmt(mid_corr.get('nmr_rmsf_vs_local_aleatoric'), 3)} / "
            f"{fmt(mid_corr.get('nmr_rmsf_vs_local_epistemic'), 3)}."),
        compact=True,
    )


def _case_links_html(cases_dir: Path, out_dir: Path) -> str:
    entries: list[tuple[str, str, str]] = []
    manifest = cases_dir / "manifest.json"
    if manifest.is_file():
        payload = read_json(manifest)
        for item in payload.get("cases") or []:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("href") or item.get("file") or "")
            if not name:
                continue
            label = str(item.get("label") or Path(name).stem)
            desc = str(item.get("description") or "")
            entries.append((label, name, desc))
    elif cases_dir.is_dir():
        for path in sorted(cases_dir.glob("*.html")):
            entries.append((path.stem, path.name, ""))
    if not entries:
        return (
            '<div class="card"><h3>Case-Study Viewers</h3>'
            '<p class="note">No case-study viewers generated yet.</p></div>'
        )
    links: list[str] = []
    for label, name, desc in entries:
        href = os.path.relpath(cases_dir / name, out_dir)
        desc_html = f" — {desc}" if desc else ""
        links.append(f'<li><a href="{href}">{label}</a>{desc_html}</li>')
    return (
        '<div class="card"><h3>Case-Study Viewers</h3>'
        '<ul class="case-links">' + "".join(links) + "</ul>"
        '<div class="note">Interactive per-protein pages generated by '
        'foldit.protein_viewer (3D superposition toggles and synchronized '
        '1D per-residue diagnostics).</div></div>'
    )


def _build_section_five(
    *,
    sumo_doc: Mapping[str, Any],
    cases_dir: Path,
    out_dir: Path,
    meta: Mapping[str, Any] | None = None,
) -> str:
    figure = _sumo_figure(sumo_doc)
    methodological = render_callout(
        "Methodological Context",
        [
            "Distance-UQ locality: local pairwise variance is computed "
            "for residue pairs within the 15 Å cutoff; global-hinge "
            "errors are measured by protein-level TM.",
            "Frozen ESM-C 600M sequence encodings are fixed for all "
            "evaluations; post-2023 OOD De Novo designs are included as "
            "a separate rung.",
            "Local NLL is a marginal composite score over pairwise "
            "distances < 15 Å (correlated residue pairs are not "
            "independent).",
            "Exact-sequence medoid deduplication removes duplicate "
            "sequences; the ID validation cohort spans 30%-identity "
            "homology clusters.",
        ],
    )
    figure_note = (
        "SUMO-1 (1A5R) N = 1 case study at τ = 1.0: experimental NMR "
        "local variance against predicted local aleatoric and epistemic "
        "profiles, with shaded rigid-core (blue) and flexible-tail "
        "(orange) regions. Flexible Tails = top-25% experimental NMR "
        "RMSF residues; Rigid Core = bottom-50% iterative rigid-core "
        "residues. The 80-residue rigid core matches crystallographic "
        "training homolog 1tgz-B at TM ≈ 0.88; the ~23 disordered "
        "N/C-terminal residues are unresolved in crystal structures and "
        "mobile in NMR.")
    body = (
        figure_card(
            figure, div_id="fig-mechanistic", note=figure_note,
        )
        + _sumo_table(sumo_doc, meta=meta)
        + _case_links_html(cases_dir, out_dir)
        + methodological
    )
    return render_section(
        "physical-locality",
        "5 · Physical Manifestation & SUMO-1 Flexibility (τ = 1.0)",
        body,
    )


# ---------------------------------------------------------------------------
# Reliability data for Section 4 panel 3b
# ---------------------------------------------------------------------------


def _find_plddt_npz(
    plddt_dir: Path | None, split: str
) -> Path | None:
    if plddt_dir is None:
        return None
    filename = f"plddt_{split}.npz"
    candidates = [
        plddt_dir / filename,
        plddt_dir / f"eval_{split}" / filename,
    ]
    if split == "valid":
        candidates.append(plddt_dir / "plddt_valid.npz")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _true_lddt_lookup(run_dir: Path) -> tuple[
    dict[tuple[str, str], float], dict[str, float], list[float]
]:
    path = run_dir / "model_00" / "samples.npz"
    if not path.is_file():
        return {}, {}, []
    with np.load(path, allow_pickle=False) as data:
        ids = [str(x) for x in data["ids"]]
        chains = [str(x) for x in data["chains"]]
        valid = np.asarray(data["valid"]) > 0
        lddt = np.asarray(data["lddt_hard"], dtype=np.float64)
    by_key: dict[tuple[str, str], float] = {}
    by_stem: dict[str, float] = {}
    ordered: list[float] = []
    for idx in range(len(ids)):
        mask = valid[idx]
        value = (
            float(np.nanmean(lddt[idx][:, mask]))
            if bool(mask.any()) else float("nan")
        )
        ordered.append(value)
        stem = Path(ids[idx]).stem.lower()
        by_key[(stem, chains[idx].upper())] = value
        by_stem.setdefault(stem, value)
    return by_key, by_stem, ordered


def _map_true_values(
    ids: Sequence[str],
    chains: Sequence[str],
    by_key: Mapping[tuple[str, str], float],
    by_stem: Mapping[str, float],
    ordered: Sequence[float],
) -> np.ndarray:
    out: list[float] = []
    for idx, pid in enumerate(ids):
        stem = Path(pid).stem.lower()
        chain = str(chains[idx]).upper() if idx < len(chains) else ""
        value = by_key.get((stem, chain))
        if value is None:
            value = by_stem.get(stem)
        if value is None and len(ordered) == len(ids):
            value = float(ordered[idx])
        out.append(float("nan") if value is None else float(value))
    return np.asarray(out, dtype=np.float64)


def _plddt_reliability(
    *,
    shift_dir: Path,
    baselines_dir: Path,
    plddt_dir: Path | None,
    diag: Mapping[str, Any] | None,
    split: str,
) -> list[dict[str, Any]]:
    rel_block = _as_map(get_path(
        diag, "shift_ladder", "reliability_residue_10bin"))
    if rel_block:
        regimes: list[dict[str, Any]] = []
        for rung_key, default_label in (
            ("id", "ID Train"),
            ("near_ood", "ID Valid"),
            ("denovo", "OOD De Novo"),
        ):
            block = _as_map(rel_block.get(rung_key))
            if not block:
                continue
            bins = [
                dict(item) for item in (block.get("bins") or [])
                if isinstance(item, Mapping)
            ]
            sf1 = _plddt_rung_block(diag, rung_key, "sf1")
            label = str(block.get("label") or default_label)
            bias = number(block.get("signed_bias_res"))
            if not np.isfinite(bias):
                bias = _sf1_bias_res(sf1)
            ece = number(block.get("ece_10bin_res"))
            if not np.isfinite(ece):
                ece = _sf1_ece_res(sf1)
            n_res = number(block.get("n_residues"))
            if not np.isfinite(n_res):
                n_res = float(sum(
                    number(item.get("bin_count"), 0.0)
                    for item in bins))
            rung_info = _as_map(get_path(
                diag, "shift_ladder", "rungs", rung_key))
            n_prot = number(rung_info.get("n"))
            regimes.append({
                "label": label,
                "n": int(n_prot) if np.isfinite(n_prot) else None,
                "n_residues": int(n_res),
                "bins": bins,
                "bias": bias,
                "ece": ece,
            })
        order = {"ID Train": 0, "ID Valid": 1, "OOD De Novo": 2}
        regimes.sort(key=lambda item: order.get(str(item["label"]), 99))
        return regimes
    diag_dir = baselines_dir / "plddt_diagnostics"
    arrays_paths = (
        diag_dir / "shift_ladder_plddt_arrays.npz",
        diag_dir / "inquiry1_shift_ladder_plddt_arrays.npz",
    )
    arrays_path = next(
        (path for path in arrays_paths if path.is_file()), None)
    plddt_npz = _find_plddt_npz(plddt_dir, split)
    if arrays_path is None or plddt_npz is None:
        return []
    regimes = []
    with np.load(arrays_path, allow_pickle=False) as arrays:
        id_ids = [str(x) for x in arrays["id_ids"]]
        id_chains = [str(x) for x in arrays["id_chains"]]
        id_pred = np.asarray(
            arrays["id_sf1_plddt_prot"], dtype=np.float64)
        keep = np.asarray(arrays["id_internal_val_mask"], dtype=bool)
        by_key, by_stem, ordered = _true_lddt_lookup(
            _resolve_id_train_dir(shift_dir))
        id_true = _map_true_values(
            id_ids, id_chains, by_key, by_stem, ordered)
        id_block = _id_disjoint_plddt(diag, "sf1")
        regimes.append({
            "label": "ID Train",
            "n": int(keep.sum()),
            "n_residues": int(keep.sum()),
            "pred": id_pred[keep],
            "true": id_true[keep],
            "bias": _sf1_bias_res(id_block),
            "ece": _sf1_ece_res(id_block),
        })
        den_ids = [str(x) for x in arrays["den_ids"]]
        den_pred = np.asarray(
            arrays["den_sf1_plddt_prot"], dtype=np.float64)
        by_key, by_stem, ordered = _true_lddt_lookup(
            shift_dir / "denovo_far_ood")
        den_true = _map_true_values(
            den_ids, [""] * len(den_ids), by_key, by_stem, ordered)
        den_block = _plddt_rung_block(diag, "denovo", "sf1")
        regimes.append({
            "label": "OOD De Novo",
            "n": int(len(den_ids)),
            "n_residues": int(len(den_ids)),
            "pred": den_pred,
            "true": den_true,
            "bias": _sf1_bias_res(den_block),
            "ece": _sf1_ece_res(den_block),
        })
    with np.load(plddt_npz, allow_pickle=False) as pe:
        files = set(pe.files)
        if "sf1_plddt_prot_k25" in files and "hard_lddt_prot_k25" in files:
            near_pred = np.asarray(
                pe["sf1_plddt_prot_k25"], dtype=np.float64)
            near_true = np.asarray(
                pe["hard_lddt_prot_k25"], dtype=np.float64)
            near_block = _plddt_rung_block(diag, "near_ood", "sf1")
            regimes.append({
                "label": "ID Valid",
                "n": int(near_pred.size),
                "n_residues": int(near_pred.size),
                "pred": near_pred,
                "true": near_true,
                "bias": _sf1_bias_res(near_block),
                "ece": _sf1_ece_res(near_block),
            })
    order = {"ID Train": 0, "ID Valid": 1, "OOD De Novo": 2}
    regimes.sort(key=lambda item: order.get(str(item["label"]), 99))
    return regimes


# ---------------------------------------------------------------------------
# Summary bundle and report assembly
# ---------------------------------------------------------------------------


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
        g = get_path(a.anova, "global") or {}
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
            for model in (
                NLL_ENSEMBLE, NLL_SINGLE, NLL_HOMOSCEDASTIC,
            ):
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


def _parse_refs(conditions: Sequence[str]) -> list[Any]:
    return [parse_condition_ref(spec) for spec in conditions]


def build_study_report(
    *,
    study_root: Path | str,
    out_dir: Path | str,
    conditions: Sequence[str] | None = None,
    locked_tau: float = LOCKED_TAU,
    shift_dir: Path | str | None = None,
    baselines_dir: Path | str | None = None,
    plddt_dir: Path | str | None = None,
    cases_dir: Path | str | None = None,
    length_extrap_dir: Path | str | None = None,
    plotly_js: str = "directory",
) -> dict[str, Path]:
    """Regenerate the condensed five-section report from completed artifacts."""
    study_root_path = Path(study_root)
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    shift_path = _find_optional_dir(
        shift_dir, study_root_path, "shift_ladder_k25_tau1.0",
        sibling_glob="shift_ladder_*_tau1.0")
    baselines_path = _find_optional_dir(
        baselines_dir, study_root_path, "baselines_valid_k25_tau1.0",
        sibling_glob="baselines_valid_*")
    plddt_root = study_root_path.parent / "plddt_sf1_replay_m00_tau1.0"
    if plddt_dir is not None:
        plddt_path = Path(plddt_dir)
    elif (plddt_root / "eval_single_model_k250").is_dir():
        plddt_path = plddt_root / "eval_single_model_k250"
    elif (plddt_root / "eval_valid").is_dir():
        plddt_path = plddt_root / "eval_valid"
    elif (plddt_root / "eval_last").is_dir():
        plddt_path = plddt_root / "eval_last"
    elif plddt_root.is_dir():
        plddt_path = plddt_root
    else:
        plddt_path = plddt_root / "eval_valid"
    plddt_opt = plddt_path if plddt_path.is_dir() else None
    cases_path = (
        Path(cases_dir) if cases_dir is not None
        else out_dir_path / "cases"
    )
    if conditions is None:
        conditions = discover_condition_specs(study_root_path)
    if not conditions:
        raise ValueError(
            f"No completed SDE condition directories under {study_root_path}")
    refs = _parse_refs(conditions)
    analyses = load_study_conditions(study_root_path, refs)
    if not analyses:
        raise ValueError("No completed SDE conditions available")
    scope = analyses[0]
    split = str(scope.meta.get("split") or "")
    lock = next(
        (a for a in analyses if abs(a.ref.tau - locked_tau) <= _LOCK_TOL),
        analyses[0],
    )
    shift_summary = read_json(shift_path / "shift_ladder_summary.json")
    sumo_doc = read_json(shift_path / "sumo1_flexibility.json")
    comparison = read_json(baselines_path / "comparison_summary.json")
    diag_path = baselines_path / "plddt_diagnostics" / "summary.json"
    diag = read_json(diag_path) if diag_path.is_file() else None
    sm_std_path = (
        baselines_path / "single_model_standardized_metrics.json")
    sm_std = read_json(sm_std_path) if sm_std_path.is_file() else {}
    reliability = _plddt_reliability(
        shift_dir=shift_path,
        baselines_dir=baselines_path,
        plddt_dir=plddt_opt,
        diag=diag,
        split=split,
    )
    deep_oracle = number(lock.quality.get("tm_oracle"))
    if not np.isfinite(deep_oracle):
        deep_oracle = number(_baseline_summary(
            comparison, "deep_ensemble").get("tm_oracle"))
    mc_oracle = _mc_dropout_oracle(comparison, baselines_path)

    meta = _benchmark_meta(
        comparison, scope_m=int(scope.M), scope_k=int(scope.K),
        sm_std=sm_std)
    length_extrap = _find_length_extrap_summary(
        study_root_path, length_extrap_dir)
    provenance: dict[str, Any] = {}
    model00_info = _model00_representativeness(lock.path)
    if model00_info is not None:
        provenance["model00_representativeness"] = model00_info
    cluster_info = _valid_homology_cluster_span(
        study_root_path, split, shift_summary)
    if cluster_info is not None:
        provenance["valid_homology_clusters"] = cluster_info
    section_one = _build_section_one(
        shift_dir=shift_path,
        baselines_dir=baselines_path,
        diag=diag,
        split=split,
        n_proteins=int(scope.N),
        meta=meta,
        length_extrap=length_extrap,
        provenance=provenance,
    )
    section_two = _build_section_two(analyses, locked_tau, split)
    section_three = _build_section_three(
        shift_summary, diag, split, meta=meta)
    section_four = _build_section_four(
        comparison, diag, reliability,
        deep_oracle=deep_oracle, mc_oracle=mc_oracle, sm_std=sm_std,
        split=split, n_proteins=int(scope.N),
        scope_m=int(scope.M), scope_k=int(scope.K),
    )
    section_five = _build_section_five(
        sumo_doc=sumo_doc,
        cases_dir=cases_path,
        out_dir=out_dir_path,
        meta=meta,
    )
    subtitle = (
        f"M={scope.M} · K={scope.K} · N={scope.N} · "
        f"S={scope.meta.get('steps')} · split={scope.meta.get('split')} · "
        f"{len(analyses)} SDE τ · locked τ*={_tau_text(locked_tau)}"
    )
    js_src = resolve_plotlyjs(out_dir_path, plotly_js, depth=0)
    nav = [
        ("backbone-transfer", "1 · Backbone"),
        ("sde-dynamics", "2 · SDE Dynamics"),
        ("shift-disentanglement", "3 · Shift"),
        ("uq-baselines", "4 · Baselines"),
        ("physical-locality", "5 · Physical & SUMO-1"),
    ]
    page = render_html_page(
        "SSY317 Study Report — Headline Findings",
        subtitle,
        [section_one, section_two, section_three, section_four,
         section_five],
        plotly_js_src=js_src,
        nav=nav,
    )
    report_path = out_dir_path / "study_report.html"
    report_path.write_text(page, encoding="utf-8")
    summary_doc = {
        "format": "foldit-study-report-v1",
        "study": {
            "M": scope.M,
            "K": scope.K,
            "N": scope.N,
            "steps": scope.meta.get("steps"),
            "split": str(scope.meta.get("split") or ""),
            "locked_tau": float(locked_tau),
            "conditions": [a.ref.condition for a in analyses],
        },
        "sections": [
            "Single-Model Backbone & pLDDT Summary",
            "SDE Temperature Dynamics",
            "Distribution-Shift Disentanglement",
            "UQ Baselines Benchmark",
            "Physical Manifestation & SUMO-1 Flexibility",
        ],
        "conditions": [
            _condition_summary(a, study_root_path) for a in analyses
        ],
        "reliability": [
            {
                "label": item["label"],
                "n": item.get("n"),
                "n_residues": item.get("n_residues"),
                "bias": item["bias"],
                "ece": item["ece"],
            }
            for item in reliability
        ],
        "shift": {
            "rungs": {
                key: {
                    field: value
                    for field, value in (profile or {}).items()
                    if field != "per_protein"
                }
                for key, profile in (
                    shift_summary.get("rungs") or {}).items()
            },
            "ood_auroc": shift_summary.get("ood_auroc"),
        },
        "baselines": {
            "methods": {
                key: {
                    "label": entry.get("label"),
                    "family": entry.get("family"),
                    "n_draws": entry.get("n_draws"),
                    "summary": entry.get("summary"),
                }
                for key, entry in (
                    comparison.get("methods") or {}).items()
                if isinstance(entry, Mapping)
            },
            "paired_bootstrap": comparison.get("paired_bootstrap"),
        },
    }
    if length_extrap is not None:
        summary_doc["length_extrapolation"] = length_extrap
    if provenance:
        summary_doc["provenance"] = provenance
    summary_json = out_dir_path / "study_summary.json"
    write_json(summary_json, summary_doc)
    summary_csv = _write_summary_csv(out_dir_path, analyses)
    return {
        "report": report_path,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "plotly_js": out_dir_path / "plotly.min.js",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_report_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--conditions", nargs="+", default=None,
        help="explicit SDE condition specs (default: auto-discover)")
    parser.add_argument("--locked-tau", type=float, default=LOCKED_TAU)
    parser.add_argument("--shift-dir", type=Path, default=None)
    parser.add_argument("--baselines-dir", type=Path, default=None)
    parser.add_argument("--plddt-dir", type=Path, default=None)
    parser.add_argument("--cases-dir", type=Path, default=None)
    parser.add_argument("--length-extrap-dir", type=Path, default=None)
    parser.add_argument(
        "--plotly-js", default="directory",
        choices=["directory", "cdn", "inline"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report_p = sub.add_parser(
        "report", help="Regenerate the report on CPU from completed artifacts")
    _add_report_arguments(report_p)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command != "report":
        parser.error(f"Unknown command: {args.command}")
    outputs = build_study_report(
        study_root=args.study_root,
        out_dir=args.out_dir,
        conditions=args.conditions,
        locked_tau=args.locked_tau,
        shift_dir=args.shift_dir,
        baselines_dir=args.baselines_dir,
        plddt_dir=args.plddt_dir,
        cases_dir=args.cases_dir,
        length_extrap_dir=args.length_extrap_dir,
        plotly_js=args.plotly_js,
    )
    print(
        f"[STUDY] wrote {outputs['report']}, {outputs['summary_json']}, "
        f"{outputs['summary_csv']}")


if __name__ == "__main__":
    main()
