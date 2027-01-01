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
                "model_00 is a typical backbone: TM Medoid "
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


def _length_extrap_takeaway(summary: Mapping[str, Any]) -> str:
    unique = get_path(summary, "views", "unique_sequences") or {}
    bins = {
        str(row.get("bin")): row for row in unique.get("bins") or []
    }
    b_256 = bins.get("193-256") or {}
    b_384 = bins.get("257-384") or {}
    b_512 = bins.get("385-512") or {}
    k_value = int(number(summary.get("num_samples"), 0.0))
    cap = number(summary.get("store_max_len_cap"), float("nan"))
    cap_text = str(int(cap)) if np.isfinite(cap) else "—"
    k_label = f"Oracle-{k_value}" if k_value else "Oracle"
    tm_384 = fmt(b_384.get("tm_medoid_mean"), 3)
    tm_512 = fmt(b_512.get("tm_medoid_mean"), 3)
    return (
        "This single-backbone model trained with a 128-residue crop keeps "
        "strong global folding through L ≤ 256 (TM medoid mean "
        f"{fmt(b_256.get('tm_medoid_mean'), 3)}, solved "
        f"{fmt(b_256.get('solved_rate'), 3)}) before a systematic "
        "global-folding drop at L > 256 (TM medoid mean "
        f"{tm_384} → {tm_512}; solved "
        f"{fmt(b_384.get('solved_rate'), 3)} → "
        f"{fmt(b_512.get('solved_rate'), 3)}), with a narrow K=1 → "
        f"{k_label} gap ({fmt(b_384.get('tm_k1_mean'), 3)} → "
        f"{fmt(b_384.get('tm_oracle_mean'), 3)} at 257–384) and local "
        "Hard lDDT-Cα degrading more gradually than global TM "
        f"({fmt(b_512.get('hard_lddt_mean'), 3)} vs {tm_512} at "
        "385–512). The data-side store_max_len cap of "
        f"{cap_text} bounds any evaluation beyond L = {cap_text}; this "
        "scope boundary frames the 30–128 UQ benchmark, with longer "
        "chains invoking SimpleFold1/2's multi-stage length curricula "
        "and parameter scaling."
    )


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
        f"Table 1b — Length-Extrapolation Scope Check ({split} monomers)",
        [
            "Bin", "N_uniq (N_all)", "Med L", "Solved (TM≥0.5)",
            "TM Medoid (Mean / Med)",
            "Hard lDDT-Cα (Mean / Med)",
            "RMSD Med (Å)", k_label,
        ],
        rows,
        note=(
            "Unique-sequence view applies exact-sequence medoid "
            "deduplication (geometric medoid minimising mean pairwise "
            "Kabsch Cα RMSD over the shared finite mask; n = 2 breaks by "
            "lowest missing_frac, then lexicographic (protein_id, chain)). "
            "N_all in parentheses counts every evaluated monomer record. "
            "Highlighted row is the canonical 30–128 study bin. Single "
            "backbone model_00 at "
            f"τ={_tau_text(summary.get('tau'))}, K={k_value}, "
            f"S={summary.get('steps')}; data-side store_max_len cap "
            f"{cap_text} bounds the evaluable length range."
        ),
        highlight_rows=highlight,
    )
    return table + render_callout(
        "Length-extrapolation scope boundary",
        _length_extrap_takeaway(summary),
    )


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

    def _plddt_cell(block: Mapping[str, Any]) -> str:
        if not block:
            return "—"
        mean = number(block.get("mean_plddt_protein"))
        true = number(block.get("mean_true_lddt_protein"))
        ece = number(block.get("ece10_residue"))
        if not (np.isfinite(mean) or np.isfinite(true)
                or np.isfinite(ece)):
            return "—"
        return (
            f"{fmt(mean, 3)} / {fmt(true, 3)} · {fmt(ece, 3)}")

    rows = [
        ["TM Mean / Medoid",
         _cell_pair(id_model.get("tm_mean"),
                    id_model.get("tm_medoid")),
         _cell_pair(sm_std.get("tm_mean"), sm_std.get("tm_medoid"))],
        ["Hard lDDT-Cα",
         fmt(id_model.get("lddt_ca_hard_mean"), 3),
         fmt(sm_std.get("hard_lddt_ca_mean"), 3)],
        ["Bond Err (Å)",
         fmt(id_model.get("bond_len_err_angstrom"), 3),
         fmt(sm_std.get("bond_len_err_angstrom"), 3)],
        ["pLDDT SF1 (Mean / True lDDT · 10-bin ECE)",
         _plddt_cell(id_sf1), _plddt_cell(near_sf1)],
        ["pLDDT SF1 Pooled Res ρ",
         fmt(id_sf1.get("pooled_residue_rho_vs_1mLDdt"), 3),
         fmt(near_sf1.get("pooled_residue_rho_vs_1mLDdt"), 3)],
    ]
    prov_notes = _provenance_notes(provenance, n_proteins)
    note_parts = [
        "ID fidelity is computed strictly from "
        f"{id_train_dir.name}/model_00 (K = {deep_k}); ID Validation "
        f"fidelity and reranking use the matched single-model "
        f"K = {single_k} evaluation.",
    ]
    note_parts.extend(prov_notes)
    note_parts.append(
        "Clash excess (< 0.003 Å/res across both splits) "
        "is omitted from the table rows. ID held-out pLDDT SF1 "
        f"calibration (n = {n_held_text}; {n_disjoint_text}/"
        f"{n_total_text} disjoint ID chains, {n_train_text} of "
        f"{n_total_text} ID proteins in pLDDT-train): "
        f"ECE {fmt(id_disjoint.get('ece10_residue'), 3)}, "
        f"bias {signed(id_disjoint.get('signed_bias_residue'), 3)}. "
        f"Post-hoc pLDDT reranking on {split} (K = {single_k}): SF1 "
        f"{fmt(rerank_sf1.get('tm_reranked'), 3)} vs. Medoid "
        f"{fmt(rerank_sf1.get('tm_medoid'), 3)} vs. "
        f"Oracle-{oracle_draws} "
        f"{fmt(rerank_sf1.get('tm_oracle_250'), 3)}.")
    table = render_summary_table(
        "Table 1 — Single-Model Backbone & pLDDT Parity Summary "
        "(model_00, τ = 1.0)",
        ["Metric", "ID Training (model_00, τ = 1.0)",
         "ID Validation (model_00, τ = 1.0)"],
        rows,
        note=" ".join(note_parts),
    )
    rerank_line = (
        "In-distribution pLDDT is well calibrated, while "
        f"post-hoc reranking on {split} remains a bottleneck (pLDDT-reranked "
        f"{fmt(rerank_sf1.get('tm_reranked'), 3)} vs Medoid "
        f"{fmt(rerank_sf1.get('tm_medoid'), 3)} vs "
        f"Oracle-{oracle_draws} "
        f"{fmt(rerank_sf1.get('tm_oracle_250'), 3)})."
    )
    bullets = render_callout(
        "Architectural parity with SimpleFold v1",
        [
            "51M DiT encoder–decoder trunk over frozen ESM-C 600M sequence "
            "embeddings.",
            "No pair track, triangle multiplicative updates, MSA or "
            "recycling; same flow-matching objective and smooth lDDT loss.",
            "Langevin SDE sampler exposes temperature τ; pLDDT SF1 mirrors "
            "the SimpleFold v1 sequence-only confidence head.",
            rerank_line,
        ],
    )
    content = table + bullets
    if length_extrap is not None:
        content += _length_extrap_block(length_extrap)
    return render_section(
        "backbone-transfer",
        "1 · Single-Model Backbone & pLDDT Parity",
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
            "Pooled ρ(epi, ale)<br>τ=%{x:g}<br>ρ=%{y:.3f}"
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
            fmt(a.quality.get("tm_ens_medoid"), 3),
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
    flat = [
        a for a in analyses
        if a.ref.tau <= locked_tau + _LOCK_TOL
    ]

    def _mean(values: Sequence[Any]) -> float:
        arr = np.asarray(
            [number(v) for v in values], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return float(finite.mean()) if finite.size else float("nan")

    rho_flat = _mean([
        a.ranking.get("protein_spearman_vs_tm") for a in flat])
    auroc_flat = _mean([
        a.ranking.get("auroc_protein_tm50") for a in flat])
    tau_min = _tau_text(min(a.ref.tau for a in analyses))
    return render_summary_table(
        f"Table 2 — Compact {len(analyses)}-Row SDE τ-Sweep Reference",
        [
            "τ", "TM Medoid", "Hard lDDT-Cα", "Global Ale (Å²)",
            "Global Epi (Å²)", "Collinearity ρ (pooled res)",
            "Pooled Res ρ", "Local NLL [PI95]",
        ],
        rows,
        note=(
            f"All values use unbiased ANOVA estimators on the {split} split. "
            "Collinearity is pooled-residue ρ(local_epi, local_ale), "
            "matching Figure 1b. ★ marks the locked operating point "
            f"τ* = {_tau_text(locked_tau)}. Local NLL uses the deep-"
            "ensemble total predictive variance; brackets show raw 95% PI "
            f"coverage. Five-fold CV-calibrated NLL at τ* = "
            f"{_tau_text(locked_tau)} is {fmt(cal_nll, 3)}. Across-protein "
            f"ρ ≈ {fmt(rho_flat, 2)} / AUROC ≈ {fmt(auroc_flat, 2)} are "
            f"flat across τ ∈ [{tau_min}, {_tau_text(locked_tau)}]."),
        highlight_rows=highlight,
    )


def _build_section_two(
    analyses: Sequence[ConditionAnalysis], locked_tau: float, split: str
) -> str:
    figure = _sde_composite_figure(analyses, locked_tau)
    table = _sde_summary_table(analyses, locked_tau, split)
    return render_section(
        "sde-dynamics",
        f"2 · SDE Temperature Dynamics "
        f"({split}, {len(analyses)} SDE temperatures)",
        figure_card(
            figure, div_id="fig-sde-composite",
            note=(
                "Panel 1a tracks structural quality and generative headroom "
                "versus τ; 1b overlays global variance scaling with "
                "aleatoric–epistemic collinearity; 1c shows local pairwise "
                "Gaussian NLL and 95% PI coverage against the 0.95 target. "
                "Dotted vertical lines mark τ* = 1.0."),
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
        plddt_vals.append(number(sf1.get("mean_plddt_protein")))
        true_vals.append(
            number(sf1.get("mean_true_lddt_protein"))
            if has_truth else float("nan"))
        share_block = get_path(
            rungs, key, "uncertainty", "epistemic_share") or {}
        share_vals.append(number(share_block.get("median")))
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.14,
        specs=[[{"secondary_y": True}, {}]],
        subplot_titles=(
            "2a · Shift ladder: quality & epistemic share",
            "2b · OOD AUROC (decisive shift pairs)",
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
        name="pLDDT SF1 (predicted)",
        line=dict(color="#805ad5", width=2.4),
        marker=dict(size=8, color="#805ad5"),
        hovertemplate=(
            "pLDDT SF1<br>%{x}<br>%{y:.3f}<extra></extra>"),
    ), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(
        x=x_labels, y=true_vals, mode="lines+markers",
        name="True Hard lDDT",
        line=dict(color="#2f855a", width=2.4),
        marker=dict(size=8, color="#2f855a"),
        hovertemplate=(
            "True Hard lDDT<br>%{x}<br>%{y:.3f}<extra></extra>"),
    ), row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="pLDDT / Hard lDDT", range=[0.0, 1.05],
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
) -> str:
    rungs = shift_summary.get("rungs") or {}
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
        plddt_mean = number(sf1.get("mean_plddt_protein"))
        bias = number(sf1.get("signed_bias_residue"))
        if np.isfinite(bias) and np.isfinite(plddt_mean):
            plddt_cell = (
                f"{fmt(plddt_mean, 3)} ({signed(bias, 3)})")
        else:
            plddt_cell = (
                f"{fmt(plddt_mean, 3)} (—)"
                if np.isfinite(plddt_mean) else "—")
        rows.append([
            f"{_rung_label(key, split)} ({profile.get('n', '—')})",
            fmt(acc.get("tm_ens_medoid"), 3) if has_truth else "—",
            fmt(acc.get("lddt_ca_hard_mean"), 3) if has_truth else "—",
            f"{fmt(epi, 3)} / {fmt(ale, 3)}",
            f"{fmt(share, 1)}%" if np.isfinite(share) else "—",
            (f"{fmt(cal.get('across_protein_rho_epi_vs_tm_err'), 3)} / "
             f"{fmt(cal.get('pooled_residue_rho_local_epi_vs_lddt_err'), 3)}"
             if has_truth else "—"),
            plddt_cell,
        ])
    id_ece = number(
        _plddt_rung_block(diag, "id", "sf1").get("ece10_residue"))
    near_ece = number(
        _plddt_rung_block(diag, "near_ood", "sf1").get("ece10_residue"))
    denovo_ece = number(
        _plddt_rung_block(diag, "denovo", "sf1").get("ece10_residue"))
    pairs = _ood_pair_map(shift_summary)
    id_plddt = _as_map(get_path(
        diag, "shift_ladder", "ood_auroc", "id_all", "plddt_sf1"))
    valid_plddt = _as_map(get_path(
        diag, "shift_ladder", "ood_auroc", "valid_all", "plddt_sf1"))
    valid_deep = _as_map(get_path(
        diag, "shift_ladder", "ood_auroc", "valid_all",
        "epistemic_share"))
    train_valid_scores = _as_map(
        (pairs.get(("id", "near_ood")) or {}).get("scores"))
    kept_bits = [
        "Train vs. Valid (All) pLDDT "
        f"{fmt(id_plddt.get('ID_vs_NearOOD'), 3)} / epi-share "
        f"{fmt(_signal_auroc(train_valid_scores, 'epistemic_share'), 3)}",
        "Train vs. Failed Valid pLDDT "
        f"{fmt(id_plddt.get('ID_vs_NearOOD_Failed'), 3)}",
        "Solved Valid vs. Solved De Novo pLDDT "
        f"{fmt(valid_plddt.get('valid_solved_vs_denovo_solved'), 3)} "
        "/ epi-share "
        f"{fmt(valid_deep.get('valid_solved_vs_denovo_solved'), 3)}",
        "Train vs. Shuffled pLDDT "
        f"{fmt(id_plddt.get('ID_vs_Shuffled'), 3)}",
    ]
    rung_desc = ", ".join(
        f"{_RUNG_LABELS[key]} ({_RUNG_NOTES[key]})" for key in _RUNG_KEYS)
    note = (
        f"Rungs: {rung_desc}; OOD Shuffled is ground-truth-free. "
        "Global variances are per-protein "
        "medians of unbiased estimators (Å²); pLDDT SF1 entries show "
        "the protein-level mean and residue-level signed bias. "
        "pLDDT SF1 overconfidence on OOD is one-sided: 10-bin ECE "
        f"{fmt(id_ece, 3)} / {fmt(near_ece, 3)} / "
        f"{fmt(denovo_ece, 3)} on ID Training / ID Validation / "
        "OOD De Novo matches the signed bias. "
        "Also reported in summary.json beyond the plotted bars: "
        + "; ".join(kept_bits)
        + ". Full Local NLL and AUROC remain in shift_ladder_summary.json "
        "and plddt_diagnostics/summary.json.")
    return render_summary_table(
        "Table 3 — Compact 4-Rung Shift & pLDDT Bias Summary",
        [
            "Rung (N)", "TM Medoid", "Hard lDDT-Cα",
            "Global Epi / Ale (Å²)", "Epi Share (%)",
            "Error ρ (Prot / Res)", "pLDDT SF1 (Bias)",
        ],
        rows,
        note=note,
    )


def _build_section_three(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
    split: str,
) -> str:
    figure = _shift_contrast_figure(shift_summary, diag)
    table = _shift_summary_table(shift_summary, diag, split)
    id_true = number(
        _plddt_rung_block(diag, "id", "sf1").get(
            "mean_true_lddt_protein"))
    ens_lddt = number(get_path(
        shift_summary, "rungs", "id", "accuracy", "lddt_ca_hard_mean"))
    share_id = number(get_path(
        shift_summary, "rungs", "id", "uncertainty",
        "epistemic_share", "median"))
    share_valid = number(get_path(
        shift_summary, "rungs", "near_ood", "uncertainty",
        "epistemic_share", "median"))
    train_valid_share = _shift_pair_auroc(
        shift_summary, "id", "near_ood", "epistemic_share")
    valid_denovo_plddt = _diag_pair_value(
        diag, "valid_all", "plddt_sf1", "valid_vs_denovo")
    valid_denovo_epi = _diag_pair_value(
        diag, "valid_all", "global_epistemic", "valid_vs_denovo")
    if not np.isfinite(valid_denovo_epi):
        valid_denovo_epi = _shift_pair_auroc(
            shift_summary, "near_ood", "denovo", "global_epistemic")
    if np.isfinite(train_valid_share):
        step_text = (
            "The Train → Valid (≤30% seq-id) shift is a strong "
            "epistemic-share step-change (AUROC "
            f"{fmt(train_valid_share, 3)}; median share "
            f"{fmt(share_id, 1)}% → {fmt(share_valid, 1)}%).")
    else:
        step_text = (
            "The Train → Valid (≤30% seq-id) epistemic-share step-change "
            "is reported in summary.json.")
    if np.isfinite(valid_denovo_plddt) and np.isfinite(valid_denovo_epi):
        if valid_denovo_plddt < 0.50 and valid_denovo_epi > 0.50:
            unseen_text = (
                "In the unseen-vs-unseen Valid vs. OOD De Novo comparison, "
                "pLDDT inverts below 0.50 (AUROC "
                f"{fmt(valid_denovo_plddt, 3)}) while raw Global Epistemic "
                f"stays above chance ({fmt(valid_denovo_epi, 3)}).")
        else:
            unseen_text = (
                "In the unseen-vs-unseen Valid vs. OOD De Novo comparison, "
                f"pLDDT AUROC is {fmt(valid_denovo_plddt, 3)} and raw "
                f"Global Epistemic AUROC is {fmt(valid_denovo_epi, 3)}.")
    else:
        unseen_text = (
            "The unseen-vs-unseen Valid vs. OOD De Novo comparison is "
            "reported in summary.json.")
    note = (
        "Panel 2a contrasts rising deep-ensemble epistemic share against "
        "a flat, overconfident pLDDT SF1 profile while true Hard lDDT "
        "falls on ID Validation and OOD De Novo chains (pLDDT only drops "
        "on the unphysical OOD Shuffled control); the green True Hard "
        "lDDT curve scores the matched model_00 draws by pLDDT SF1 "
        f"({fmt(id_true, 3)} on ID Training) rather than the 10-member "
        f"ensemble mean ({fmt(ens_lddt, 3)} in Table 3). "
        "Panel 2b reports AUROC with 95% bootstrap CIs on four decisive "
        "shift pairs contrasting seen→unseen with unseen→OOD. "
        "AUROC is used because it is threshold-free rank separability "
        "across incompatible uncertainty scales, warranted because "
        "predictive accuracy and pLDDT calibration degrade across the "
        "ladder in Panel 2a / Table 3. "
        + step_text + " " + unseen_text)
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
        return f"ECE {fmt(ece, 3)}" if np.isfinite(ece) else "—"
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
                f"Deep Ensemble (M={int(deep_m)}×K={int(deep_k)})"),
            "single_model": f"Single-Model Spread (K={int(single_k)})",
            "mc_dropout": (
                f"Locked-Mask MC Dropout (M={int(mc_m)}×K={int(mc_k)})"),
            "plddt_sf1_k25": f"pLDDT SF1 (K={int(plddt_k)} mean)",
        },
        "risk_labels": {
            "deep_ensemble": "Deep Ensemble",
            "single_model": f"Single-Model K={int(single_k)}",
            "mc_dropout": "MC Dropout",
            "plddt_sf1_k25": f"pLDDT SF1 (K={int(plddt_k)})",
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
    oracle_draws = meta["oracle_draws"]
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
        selected = fmt(s.get("tm_selected"), 3)
        tm_cell = (
            f"{selected} ({fmt(oracle, 3)})"
            if np.isfinite(oracle) else selected)
        within = _within_mean_rho(s)
        pooled = number(s.get("pooled_residue_rho"))
        rows.append([
            labels[key],
            tm_cell,
            fmt(s.get("across_protein_rho"), 3),
            f"{fmt(within, 3)} / {fmt(pooled, 3)}",
            fmt(s.get("retained_tm_80"), 3),
            fmt(s.get("auroc_tm50"), 3),
            _baseline_calibration_cell(comparison, key),
        ])
    k1 = _baseline_summary(comparison, "plddt_sf1_k1")
    mc = _baseline_summary(comparison, "mc_dropout")
    tm_pool = np.asarray([
        number(_baseline_summary(comparison, "deep_ensemble").get(
            "tm_mean")),
        number(_baseline_summary(comparison, "single_model").get(
            "tm_mean")),
        number(_baseline_summary(comparison, "plddt_sf1_k25").get(
            "tm_mean")),
    ], dtype=np.float64)
    tm_pool = tm_pool[np.isfinite(tm_pool)]
    if tm_pool.size:
        tm_range = f"{fmt(tm_pool.min(), 3)}–{fmt(tm_pool.max(), 3)}"
    else:
        tm_range = "—"
    return render_summary_table(
        f"Table 4 — Master UQ Benchmark ({split}, τ = 1.0, "
        f"N = {n_proteins})",
        [
            "Method", f"TM Selected (Oracle-{oracle_draws})", "Protein ρ",
            "Res ρ (Within / Pooled)", "Retained TM @ 80%",
            "AUROC (TM < 0.5)", "Calibration",
        ],
        rows,
        note=(
            "TM Selected is the ensemble/medoid or pLDDT-selected draw; "
            f"Oracle-{oracle_draws} appears in parentheses where available. "
            "Calibration column: distance-UQ rows show Local Gaussian NLL "
            "[95% PI coverage]; pLDDT rows show 10-bin residue ECE. "
            "Res ρ (Within / Pooled) is mean per-protein residue Spearman ρ "
            "over pooled residue Spearman ρ; see the Solved/Unsolved "
            "stratification below. pLDDT SF1 (K=1) single-shot: Protein ρ "
            f"{fmt(k1.get('across_protein_rho'), 3)}, Pooled Res ρ "
            f"{fmt(k1.get('pooled_residue_rho'), 3)}, AUROC "
            f"{fmt(k1.get('auroc_tm50'), 3)}, ECE "
            f"{fmt(k1.get('plddt_residue_ece'), 3)}. MC Dropout shows a "
            "slight accuracy dip (TM Mean "
            f"{fmt(mc.get('tm_mean'), 3)} vs. {tm_range})."),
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
    solved_header = "Solved Within / Pooled Res ρ"
    unsolved_header = "Unsolved Within / Pooled Res ρ"
    cohort_text = "Deep Ensemble TM Medoid ≥ 0.5"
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
    paired = comparison.get("paired_bootstrap") or {}
    comp_keys = {
        "deep_ensemble": None,
        "single_model": "deep_vs_single_model",
        "mc_dropout": "deep_vs_mc_dropout",
        "plddt_sf1_k25": "deep_vs_plddt_sf1_k25",
    }

    def _delta_cell(comp_key: str | None, metric: str) -> str:
        if comp_key is None:
            return "—"
        item = _as_map(get_path(paired, comp_key, "metrics", metric))
        if not item:
            return "—"
        delta = number(item.get("delta"))
        if not np.isfinite(delta):
            return "—"
        return f"{signed(delta, 3)} [{_ci_text(item.get('ci'))}]"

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
            _delta_cell(comp_keys[key], "res_spearman_within_mean"),
            _delta_cell(comp_keys[key], "within_res_rho_solved"),
        ])
    note = (
        f"Cohort partition: {cohort_text}, identical paired proteins "
        "across methods. Δ is baseline minus Deep Ensemble from the paired "
        "protein bootstrap with 95% CI. Separating within-protein ρ on "
        "solved proteins rules out Simpson's paradox from inter-protein "
        "difficulty differences and isolates loop/motif localization inside "
        "correctly folded structures.")
    return render_summary_table(
        "Table 4b — Residue-ρ Stratification: Solved vs. Unsolved "
        f"(TM Medoid ≥ 0.5 vs. < 0.5; {split})",
        [
            "Method", solved_header, unsolved_header,
            "Δ Within-Prot ρ (All) [95% CI]",
            "Δ Within-Prot ρ (Solved) [95% CI]",
        ],
        rows,
        note=note,
    )


def _baseline_callout_bullets(
    comparison: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
    *,
    single_k: int = 250,
    plddt_k: int = 25,
) -> list[str]:
    paired = comparison.get("paired_bootstrap") or {}
    parts: list[str] = []
    for key, label in (
        ("deep_vs_single_model", "Single-Model"),
        ("deep_vs_mc_dropout", "MC Dropout"),
        ("deep_vs_plddt_sf1_k25", f"pLDDT SF1 K={plddt_k}"),
    ):
        item = (paired.get(key) or {}).get("metrics") or {}
        rho = item.get("across_protein_rho") or {}
        pooled = item.get("pooled_residue_rho") or {}
        within = item.get("res_spearman_within_mean") or {}
        parts.append(
            f"{label}: Δ protein ρ {signed(rho.get('delta'), 3)} "
            f"[{_ci_text(rho.get('ci'))}], Δ pooled ρ "
            f"{signed(pooled.get('delta'), 3)} "
            f"[{_ci_text(pooled.get('ci'))}], Δ within-prot ρ "
            f"{signed(within.get('delta'), 3)} "
            f"[{_ci_text(within.get('ci'))}]")
    bullet_a = (
        "Paired protein bootstrap vs Deep Ensemble — " + "; ".join(parts)
        + "."
    )
    rerank = get_path(
        diag, "reranking", "within_protein_rank_correlations") or {}

    def _rho(head: str, setting: str) -> float:
        return number(get_path(
            rerank, head, setting, "rho_tm", "mean"))

    bullet_b = (
        f"Same-model K={single_k} vs cross-member reranking rules out "
        "latent mismatch: within-protein ρ(TM) "
        f"{fmt(_rho('sf1', 'single_model_k250'), 3)} (SF1 own draws) vs "
        f"{fmt(_rho('sf1', 'deep_ensemble_250'), 3)} cross-member."
    )
    single_rerank = get_path(
        diag, "reranking", "single_model_reranking", "sf1") or {}
    bullet_c = (
        f"Single-Model K={single_k} pLDDT SF1 reranking: TM "
        f"{fmt(single_rerank.get('tm_reranked'), 3)} vs medoid "
        f"{fmt(single_rerank.get('tm_medoid'), 3)} vs oracle-{single_k} "
        f"{fmt(single_rerank.get('tm_oracle_250'), 3)}."
    )
    return [bullet_a, bullet_b, bullet_c]


def _baseline_utility_figure(
    comparison: Mapping[str, Any],
    reliability: Sequence[Mapping[str, Any]],
    *,
    risk_labels: Mapping[str, str] | None = None,
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.11,
        subplot_titles=(
            "3a · Protein risk–coverage (τ = 1.0)",
            "3b · pLDDT SF1 reliability across shift regimes",
        ),
    )
    labels = risk_labels or {}
    first_3a = True
    for key, color in _RISK_METHODS:
        label = labels.get(key, key)
        curves = get_path(
            comparison, "methods", key, "curves", "protein")
        cov, risk = _pair_curve(curves)
        if not cov:
            continue
        group = (
            {"legendgrouptitle": {"text": "3a · Risk–coverage"}}
            if first_3a else {}
        )
        fig.add_trace(go.Scatter(
            x=cov, y=risk, mode="lines", name=label,
            legendgroup="grp3a",
            line=dict(color=color, width=2.2),
            hovertemplate=(
                f"{label}<br>coverage=%{{x:.2f}}"
                "<br>selective risk=%{y:.3f}<extra></extra>"),
            **group,
        ), row=1, col=1)
        first_3a = False
    random_oracle = comparison.get("random_oracle_curves") or {}
    for kind, label, color, dash in (
        ("random", "Random", "#a0aec0", "dot"),
        ("oracle", "Oracle", "#1a202c", "dash"),
    ):
        cov, risk = _pair_curve(
            (random_oracle.get("protein") or {}).get(kind))
        if not cov:
            continue
        fig.add_trace(go.Scatter(
            x=cov, y=risk, mode="lines", name=label,
            legendgroup="grp3a",
            line=dict(color=color, width=1.7, dash=dash),
            hovertemplate=(
                f"{label}<br>coverage=%{{x:.2f}}"
                "<br>selective risk=%{y:.3f}<extra></extra>"),
        ), row=1, col=1)
    fig.update_xaxes(
        title_text="Coverage", range=[0.0, 1.0], row=1, col=1)
    fig.update_yaxes(
        title_text="Selective risk (1 − TM Mean, lower is better)",
        row=1, col=1)

    colors = {
        "ID Train": "#2b6cb0", "ID Valid": "#dd6b20",
        "OOD De Novo": "#008080",
    }
    ann_lines: list[str] = []
    first_3b = True
    for regime in reliability:
        label = str(regime["label"])
        color = colors.get(label, "#4a5568")
        pred = np.asarray(regime["pred"], dtype=np.float64)
        true = np.asarray(regime["true"], dtype=np.float64)
        keep = np.isfinite(pred) & np.isfinite(true)
        pred = pred[keep]
        true = true[keep]
        if pred.size == 0:
            continue
        fig.add_trace(go.Scatter(
            x=pred, y=true, mode="markers", showlegend=False,
            legendgroup="grp3b",
            marker=dict(size=4.5, color=color, opacity=0.35),
            hovertemplate=(
                f"{label}<br>predicted pLDDT=%{{x:.3f}}"
                "<br>observed Hard lDDT=%{y:.3f}<extra></extra>"),
        ), row=1, col=2)
        edges = np.linspace(0.0, 1.0, 11)
        bx: list[float] = []
        by: list[float] = []
        for idx in range(10):
            lo, hi = edges[idx], edges[idx + 1]
            sel = (
                (pred >= lo) & (pred <= hi) if idx == 9
                else (pred >= lo) & (pred < hi)
            )
            if int(sel.sum()) == 0:
                continue
            bx.append(float(pred[sel].mean()))
            by.append(float(true[sel].mean()))
        if bx:
            group = (
                {"legendgrouptitle": {"text": "3b · Shift regime"}}
                if first_3b else {}
            )
            fig.add_trace(go.Scatter(
                x=bx, y=by, mode="lines+markers", name=label,
                legendgroup="grp3b",
                line=dict(color=color, width=2.2),
                marker=dict(size=6, color=color),
                hovertemplate=(
                    f"{label}<br>bin pred=%{{x:.3f}}"
                    "<br>bin observed=%{y:.3f}<extra></extra>"),
                **group,
            ), row=1, col=2)
            first_3b = False
        ann_lines.append(
            f"{label} (n={regime['n']}): "
            f"bias {signed(regime.get('bias'), 3)} · "
            f"ECE {fmt(regime.get('ece'), 3)}")
    fig.add_trace(go.Scatter(
        x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", name="Identity",
        showlegend=False, hoverinfo="skip",
        line=dict(color="#1a202c", width=1.3, dash="dash"),
    ), row=1, col=2)
    if ann_lines:
        fig.add_annotation(
            x=0.02, y=0.98, xref="x2 domain", yref="y2 domain",
            xanchor="left", yanchor="top", showarrow=False,
            align="left", text="<br>".join(ann_lines),
            font=dict(size=9.5, color="#3b4252"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#d8dee9", borderwidth=1, borderpad=4)
    fig.update_xaxes(
        title_text="Predicted pLDDT SF1", range=[0.0, 1.05],
        row=1, col=2)
    fig.update_yaxes(
        title_text="Observed Hard lDDT-Cα", range=[0.0, 1.05],
        row=1, col=2)
    _base_layout(fig, height=500, legend_y=-0.26)
    fig.update_layout(
        margin=dict(l=62, r=22, t=56, b=120),
        legend=dict(
            orientation="h", yanchor="top", y=-0.20,
            xanchor="left", x=0.0, font=dict(size=10.5),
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
    callout = render_callout(
        "Baselines — key statistical checks",
        _baseline_callout_bullets(
            comparison, diag,
            single_k=int(meta["single_k"]),
            plddt_k=int(meta["plddt_k"]),
        ),
    )
    figure = _baseline_utility_figure(
        comparison, reliability,
        risk_labels=meta["risk_labels"],
    )
    return render_section(
        "uq-baselines",
        f"4 · UQ Baselines Benchmark & Shift Overconfidence ({split}, "
        "τ = 1.0)",
        table + strat_table + callout + figure_card(
            figure, div_id="fig-baseline-utility",
            note=(
                "Panel 3a overlays protein risk–coverage curves for all "
                "baselines against random and oracle sortings. Panel 3b "
                "plots per-protein predicted pLDDT SF1 against observed "
                "Hard lDDT-Cα with 10-bin binned means for ID Train, "
                "ID Valid and OOD De Novo regimes; annotation values are "
                "canonical residue-level signed bias and 10-bin ECE."),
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


def _sumo_table(sumo_doc: Mapping[str, Any]) -> str:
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
    mid_flex = mid.get("flexible_tails") or {}
    tail_epi_seq = " → ".join(
        fmt((cond.get("flexible_tails") or {}).get(
            "local_epistemic_mean"), 3)
        for cond in ordered
    )
    share_seq = " → ".join(
        f"{fmt((cond.get('flexible_tails') or {}).get(
            'epistemic_share_pct'), 1)}%"
        for cond in ordered
    )
    return render_summary_table(
        "Table 5 — SUMO-1 (1A5R) Flexibility Summary — "
        "τ ∈ {0.01, 1.0, 1.5}",
        headers,
        rows,
        note=(
            "SUMO-1 (1A5R) is an illustrative N = 1 biophysical case "
            "study corroborating residue-level aleatoric/epistemic "
            "decomposition, not a multi-protein NMR benchmark. "
            "Flexible tails = top-25% experimental NMR RMSF residues; "
            "rigid core = bottom-50% iterative rigid-core residues. The "
            "80-residue rigid core of the 51M DiT SUMO-1 prediction matches "
            "its crystallographic training homolog 1tgz-B at TM ≈ 0.88, "
            "while the ~23 disordered N/C-terminal residues are unresolved "
            "in crystal structures and mobile in NMR. "
            "ρ(NMR RMSF, Ale / Epi) mirrors ρ(NMR var) "
            f"({fmt(mid_corr.get('nmr_rmsf_vs_local_aleatoric'), 3)} / "
            f"{fmt(mid_corr.get('nmr_rmsf_vs_local_epistemic'), 3)} at "
            "τ = 1.0). Warming from 0.01 → 1.0 → 1.5 unfreezes cold static "
            f"tail modes (tail epistemic {tail_epi_seq} Å², share "
            f"{share_seq}) into physical aleatoric motion "
            f"({fmt(mid_flex.get('local_aleatoric_mean'), 3)} vs. "
            f"experimental {fmt(mid_flex.get('nmr_local_var_mean'), 3)} "
            "Å² at τ = 1.0)."),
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
) -> str:
    figure = _sumo_figure(sumo_doc)
    limitations = render_callout(
        "Limitations",
        [
            "Local pairwise UQ and lDDT-supervised heads (pLDDT) share "
            "a locality blind spot on rare extended-chain global-hinge "
            "errors, where local secondary structure is accurate "
            "(Hard lDDT > 0.85) despite global fold failure (TM < 0.21); "
            "reliable detection of these global hinge errors is left to "
            "future work.",
            "Frozen PLM pretraining overlap: ESM-C 600M sequence "
            "pretraining likely includes natural families in valid/test, "
            "making post-2023 OOD De Novo designs the cleanest true-OOD "
            "stress test.",
            "Composite local NLL and exact-sequence deduplication: "
            "pairwise distance NLL (< 15 Å) is a marginal composite "
            "scoring rule over correlated pairs, and exact-sequence "
            "medoid deduplication removes deposition repeats without "
            "collapsing remote homologs inside 30%-identity clusters.",
        ],
    )
    body = (
        figure_card(
            figure, div_id="fig-mechanistic",
            note=(
                "SUMO-1 (1A5R) is an illustrative N = 1 biophysical case "
                "study corroborating residue-level aleatoric/epistemic "
                "decomposition (not a multi-protein NMR benchmark). "
                "Figure 4: SUMO-1 (1A5R) 1D flexibility profile at "
                "τ = 1.0 — experimental NMR local variance against "
                "predicted local aleatoric and epistemic profiles, with "
                "shaded rigid-core (blue) and flexible-tail (orange) "
                "regions."),
        )
        + _sumo_table(sumo_doc)
        + _case_links_html(cases_dir, out_dir)
        + limitations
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
    regimes: list[dict[str, Any]] = []
    with np.load(arrays_path, allow_pickle=False) as arrays:
        id_ids = [str(x) for x in arrays["id_ids"]]
        id_chains = [str(x) for x in arrays["id_chains"]]
        id_pred = np.asarray(arrays["id_sf1_plddt_prot"], dtype=np.float64)
        keep = np.asarray(arrays["id_internal_val_mask"], dtype=bool)
        by_key, by_stem, ordered = _true_lddt_lookup(
            _resolve_id_train_dir(shift_dir))
        id_true = _map_true_values(
            id_ids, id_chains, by_key, by_stem, ordered)
        id_block = _id_disjoint_plddt(diag, "sf1")
        regimes.append({
            "label": "ID Train",
            "n": int(keep.sum()),
            "pred": id_pred[keep],
            "true": id_true[keep],
            "bias": number(id_block.get("signed_bias_residue")),
            "ece": number(id_block.get("ece10_residue")),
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
            "pred": den_pred,
            "true": den_true,
            "bias": number(den_block.get("signed_bias_residue")),
            "ece": number(den_block.get("ece10_residue")),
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
                "pred": near_pred,
                "true": near_true,
                "bias": number(near_block.get("signed_bias_residue")),
                "ece": number(near_block.get("ece10_residue")),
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
    section_three = _build_section_three(shift_summary, diag, split)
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
            "Single-Model Backbone & pLDDT Parity",
            "SDE Temperature Dynamics",
            "Distribution-Shift Disentanglement",
            "UQ Baselines Benchmark & Shift Overconfidence",
            "Physical Manifestation & SUMO-1 Flexibility",
        ],
        "conditions": [
            _condition_summary(a, study_root_path) for a in analyses
        ],
        "reliability": [
            {
                "label": item["label"],
                "n": item["n"],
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
