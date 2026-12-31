"""Consolidated interactive per-protein case-study HTML viewer.

The viewer accepts any subset of available method artifacts (Deep Ensemble,
Single-Model Spread, Locked-Mask MC Dropout, frozen-trunk pLDDT SF1,
and experimental NMR bundles) and renders a self-contained Plotly page with
synchronized 3D and 1D per-residue diagnostics plus PNG/SVG export.

This module belongs to the presentation layer: it reads canonical
JSON/CSV/NPZ artifacts and never runs GPU evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import (
    calculate_tm_score,
    kabsch_align,
    pairwise_tm,
    spearman,
)
from .presentation import (
    figure_card,
    fmt,
    render_html_page,
    render_section,
    render_summary_table,
    resolve_plotlyjs,
)
from .schema import load_samples_archive, off_diagonal_upper_mean
from .shift_cohorts import nmr_local_variance, rigid_core_rmsf
from .uncertainty import decompose_uncertainty
from .utils import nanmean

METHOD_ORDER: tuple[str, ...] = (
    "deep_ensemble", "single_model", "mc_dropout", "nmr",
)
METHOD_LABELS = {
    "deep_ensemble": "Deep Ensemble",
    "single_model": "Single-Model Spread",
    "mc_dropout": "Locked-Mask MC Dropout",
    "nmr": "NMR Bundle",
}
MAX_SAMPLE_BACKBONES = 22
CUTOFF = 15.0

COLOR_LABELS = {
    "true_error": "True Error (1 − Hard lDDT)",
    "nmr_local_var": "NMR Local Variance",
    "local_epistemic": "Local Epistemic",
    "local_aleatoric": "Local Aleatoric",
    "epi_share": "Epistemic Share (%)",
    "plddt_sf1": "pLDDT Unc (1 − SF1)",
    "sequence": "N→C Sequence Index",
}


@dataclass
class RawMethod:
    key: str
    label: str
    residue_labels: np.ndarray
    all_draws: np.ndarray
    medoid: np.ndarray
    true: np.ndarray | None = None
    local_epi: np.ndarray | None = None
    local_ale: np.ndarray | None = None
    epi_share: np.ndarray | None = None
    lddt_res: np.ndarray | None = None
    tm_draws: np.ndarray | None = None
    global_epi: float = float("nan")
    global_ale: float = float("nan")
    epi_share_pct: float = float("nan")


@dataclass
class MethodView:
    key: str
    label: str
    residue_labels: np.ndarray
    medoid: np.ndarray
    samples: list[np.ndarray]
    local_epi: np.ndarray | None
    local_ale: np.ndarray | None
    epi_share: np.ndarray | None
    true_error: np.ndarray | None
    ca_error: np.ndarray | None
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class CaseData:
    protein: str
    chain: str
    length: int
    residue_labels: np.ndarray
    truth: np.ndarray | None
    methods: dict[str, MethodView]
    plddt_sf1: np.ndarray | None = None
    plddt_summary: dict[str, Any] = field(default_factory=dict)
    nmr_local_var: np.ndarray | None = None
    nmr_rmsf: np.ndarray | None = None
    nmr_models: int | None = None
    rigid_core_mask: np.ndarray | None = None
    flexible_mask: np.ndarray | None = None
    split: str | None = None


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def _stem(value: Any) -> str:
    return Path(str(value)).stem.lower()


def _match_index(
    ids: Sequence[str],
    chains: Sequence[str],
    protein: str,
    chain: str | None = None,
) -> int:
    target = _stem(protein)
    candidates: list[int] = []
    for idx, ident in enumerate(ids):
        if _stem(ident) != target:
            continue
        if chain is not None and str(chains[idx]).upper() != chain.upper():
            continue
        candidates.append(idx)
    if not candidates:
        raise ValueError(
            f"Protein {protein!r} (chain={chain!r}) not found")
    return candidates[0]


def _find_plddt_npz(
    plddt_dir: Path | str, split: str = "valid"
) -> Path:
    root = Path(plddt_dir)
    if root.is_file():
        return root
    filename = f"plddt_{split}.npz"
    candidates = [
        root / filename,
        root / f"eval_{split}" / filename,
    ]
    if split == "valid":
        candidates.append(root / "plddt_valid.npz")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No {filename} under {root}")


def _uncertainty_fields(
    scores: Mapping[str, np.ndarray],
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
    float,
]:
    local_epi_arr = np.asarray(scores["local_between_unbiased"], float)
    local_ale_arr = np.asarray(scores["local_within_unbiased"], float)
    local_epi = (
        local_epi_arr if np.isfinite(local_epi_arr).any()
        else np.asarray(scores["local_between"], float)
    )
    local_ale = (
        local_ale_arr if np.isfinite(local_ale_arr).any()
        else np.asarray(scores["local_within"], float)
    )
    epi_mat = np.asarray(scores["between_unbiased"], float)
    ale_mat = np.asarray(scores["within_unbiased"], float)
    if not np.isfinite(epi_mat).any():
        epi_mat = np.asarray(scores["between"], float)
    if not np.isfinite(ale_mat).any():
        ale_mat = np.asarray(scores["within"], float)
    global_epi = off_diagonal_upper_mean(epi_mat)
    global_ale = off_diagonal_upper_mean(ale_mat)
    total = global_epi + global_ale
    share_pct = (
        100.0 * global_epi / total
        if np.isfinite(total) and total > 0 else float("nan")
    )
    local_total = local_epi + local_ale
    epi_share = np.divide(
        local_epi * 100.0,
        local_total,
        out=np.full_like(local_epi, np.nan),
        where=np.isfinite(local_total) & (local_total > 0),
    )
    return local_epi, local_ale, epi_share, global_epi, global_ale, share_pct


def _single_model_uncertainty(
    draws: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Within-model local/global distance variance across K draws."""
    distances = np.linalg.norm(
        draws[:, :, None, :] - draws[:, None, :, :], axis=-1)
    within = distances.var(axis=0, ddof=1) if draws.shape[0] > 1 else (
        np.zeros(distances.shape[1:], dtype=np.float64))
    mean_distance = distances.mean(axis=0)
    length = mean_distance.shape[0]
    neighbours = (
        (mean_distance <= CUTOFF) & ~np.eye(length, dtype=bool)
    )
    counts = neighbours.sum(axis=1)
    local = np.divide(
        (within * neighbours).sum(axis=1),
        counts,
        out=np.full(length, np.nan, dtype=np.float64),
        where=counts > 0,
    )
    return local, off_diagonal_upper_mean(within)


def _load_ensemble_like(
    archive_dir: Path | str,
    protein: str,
    chain: str | None,
    key: str,
) -> RawMethod:
    root = Path(archive_dir)
    model_dirs = sorted(
        path for path in root.glob("model_*")
        if path.is_dir() and (path / "samples.npz").is_file()
    )
    if not model_dirs:
        raise FileNotFoundError(f"No model_*/samples.npz under {root}")
    idx: int | None = None
    mask_ref: np.ndarray | None = None
    ids: list[str] = []
    chains: list[str] = []
    true: np.ndarray | None = None
    coords_models: list[np.ndarray] = []
    medoid_indices: list[int] = []
    lddt_models: list[np.ndarray] = []
    tm_models: list[np.ndarray] = []
    for mdir in model_dirs:
        path = mdir / "samples.npz"
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            if idx is None:
                ids = [str(x) for x in data["ids"]]
                chains = [str(x) for x in data["chains"]]
                idx = _match_index(ids, chains, protein, chain)
            valid = np.asarray(data["valid"]) > 0
            mask = valid[idx]
            if mask_ref is None:
                mask_ref = mask
            length = int(mask.sum())
            coords = np.asarray(data["coords"], dtype=np.float64)[idx]
            coords_models.append(coords[:, mask])
            if "medoid" in files:
                medoid_indices.append(int(data["medoid"][idx]))
            else:
                medoid_indices.append(0)
            if "lddt_hard" in files:
                lddt = np.asarray(data["lddt_hard"], dtype=np.float64)[idx]
                lddt_models.append(lddt[:, mask])
            elif "true" in files:
                loaded = load_samples_archive(path, compute_lddt_hard=True)
                lddt = np.asarray(loaded["lddt_hard"], dtype=np.float64)[idx]
                lddt_models.append(lddt[:, mask])
            if "tm_vs_true" in files:
                tm_models.append(
                    np.asarray(data["tm_vs_true"], dtype=np.float64)[idx])
            elif "tm" in files:
                tm_models.append(
                    np.asarray(data["tm"], dtype=np.float64)[idx])
            if true is None and "true" in files:
                candidate = np.asarray(data["true"], dtype=np.float64)[idx]
                candidate = candidate[mask]
                if np.isfinite(candidate).any():
                    true = candidate
    assert idx is not None and mask_ref is not None
    draws = np.stack(coords_models, axis=0)
    member_medoids = np.stack([
        draws[m, medoid_indices[m]] for m in range(draws.shape[0])
    ], axis=0)
    pair_tm = pairwise_tm([member_medoids[m] for m in range(len(member_medoids))])
    best = int(np.argmax(pair_tm.sum(axis=1)))
    medoid = member_medoids[best]
    n_models, n_draws = draws.shape[:2]
    n_res = draws.shape[2]
    diag_path = root / f"protein_{idx:04d}.npz"
    if diag_path.is_file():
        with np.load(diag_path, allow_pickle=False) as data:
            scores = {name: np.asarray(data[name]) for name in data.files}
    else:
        scores = decompose_uncertainty(draws, cutoff=CUTOFF)
    local_epi, local_ale, epi_share, global_epi, global_ale, share_pct = (
        _uncertainty_fields(scores)
    )
    lddt_res = (
        np.stack(lddt_models, axis=0).reshape(-1, n_res)
        if lddt_models else None
    )
    tm_draws = (
        np.stack(tm_models, axis=0).reshape(-1)
        if tm_models else None
    )
    labels = np.flatnonzero(mask_ref) + 1
    return RawMethod(
        key=key,
        label=METHOD_LABELS[key],
        residue_labels=labels.astype(np.int64),
        all_draws=draws.reshape(n_models * n_draws, n_res, 3),
        medoid=medoid,
        true=true,
        local_epi=local_epi,
        local_ale=local_ale,
        epi_share=epi_share,
        lddt_res=lddt_res,
        tm_draws=tm_draws,
        global_epi=float(global_epi),
        global_ale=float(global_ale),
        epi_share_pct=float(share_pct),
    )


def _load_single_model(
    path_or_dir: Path | str,
    protein: str,
    chain: str | None,
) -> RawMethod:
    root = Path(path_or_dir)
    path = root if root.is_file() else root / "samples.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing single-model archive: {path}")
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        ids = [str(x) for x in data["ids"]]
        chains = [str(x) for x in data["chains"]]
        idx = _match_index(ids, chains, protein, chain)
        valid = np.asarray(data["valid"]) > 0
        mask = valid[idx]
        coords = np.asarray(data["coords"], dtype=np.float64)[idx]
        draws = coords[:, mask]
        medoid_idx = int(data["medoid"][idx]) if "medoid" in files else 0
        medoid = draws[medoid_idx]
        true: np.ndarray | None = None
        if "true" in files:
            candidate = np.asarray(data["true"], dtype=np.float64)[idx]
            candidate = candidate[mask]
            if np.isfinite(candidate).any():
                true = candidate
        lddt_res: np.ndarray | None = None
        if "lddt_hard" in files:
            lddt_res = np.asarray(
                data["lddt_hard"], dtype=np.float64)[idx][:, mask]
        elif true is not None:
            loaded = load_samples_archive(path, compute_lddt_hard=True)
            lddt_res = np.asarray(loaded["lddt_hard"], dtype=np.float64)[
                idx][:, mask]
        tm_draws: np.ndarray | None = None
        if "tm_vs_true" in files:
            tm_draws = np.asarray(data["tm_vs_true"], dtype=np.float64)[idx]
        elif "tm" in files:
            tm_draws = np.asarray(data["tm"], dtype=np.float64)[idx]
    local_ale, global_ale = _single_model_uncertainty(draws)
    labels = np.flatnonzero(mask) + 1
    return RawMethod(
        key="single_model",
        label=METHOD_LABELS["single_model"],
        residue_labels=labels.astype(np.int64),
        all_draws=draws,
        medoid=medoid,
        true=true,
        local_epi=None,
        local_ale=local_ale,
        epi_share=None,
        lddt_res=lddt_res,
        tm_draws=tm_draws,
        global_epi=float("nan"),
        global_ale=float(global_ale),
        epi_share_pct=float("nan"),
    )


def _load_nmr(
    nmr_path: Path | str,
) -> tuple[RawMethod, dict[str, Any]]:
    root = Path(nmr_path)
    path = root if root.is_file() else root / "nmr_models.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing NMR models archive: {path}")
    with np.load(path, allow_pickle=False) as data:
        models = np.asarray(data["models"], dtype=np.float64)
        residue_ids = (
            np.asarray(data["residue_ids"], dtype=np.int64).reshape(-1)
            if "residue_ids" in data.files
            else np.arange(1, models.shape[1] + 1, dtype=np.int64)
        )
        if "nmr_medoid_index" in data.files:
            medoid_idx = int(
                np.asarray(data["nmr_medoid_index"]).reshape(-1)[0])
        else:
            tms = pairwise_tm([models[i] for i in range(models.shape[0])])
            medoid_idx = int(np.argmax(tms.sum(axis=1)))
    var_scores = nmr_local_variance(models, cutoff=CUTOFF)
    nmr_var = np.asarray(var_scores["local_variance"], dtype=np.float64)
    rmsf, core_mask, _aligned = rigid_core_rmsf(
        models, ref_index=medoid_idx)
    flex_mask = rmsf >= float(np.quantile(rmsf, 0.75))
    raw = RawMethod(
        key="nmr",
        label=METHOD_LABELS["nmr"],
        residue_labels=residue_ids,
        all_draws=models,
        medoid=models[medoid_idx],
        true=None,
        lddt_res=None,
        tm_draws=None,
        global_epi=float("nan"),
        global_ale=float("nan"),
        epi_share_pct=float("nan"),
    )
    global_var = float("nan")
    if models.shape[0] > 1:
        distances = np.linalg.norm(
            models[:, :, None, :] - models[:, None, :, :], axis=-1)
        within = distances.var(axis=0, ddof=1)
        upper = np.triu_indices(models.shape[1], k=1)
        if upper[0].size:
            global_var = float(np.nanmean(within[upper]))
    extra = {
        "nmr_local_var": nmr_var,
        "nmr_rmsf": np.asarray(rmsf, dtype=np.float64),
        "nmr_global_var": global_var,
        "nmr_local_var_mean": float(np.nanmean(nmr_var)),
        "rigid_core_mask": np.asarray(core_mask, dtype=bool),
        "flexible_mask": np.asarray(flex_mask, dtype=bool),
        "n_models": int(models.shape[0]),
        "medoid_index": medoid_idx,
    }
    return raw, extra


def _load_plddt(
    plddt_dir: Path | str,
    protein: str,
    chain: str | None,
    *,
    split: str = "valid",
) -> dict[str, Any]:
    path = _find_plddt_npz(plddt_dir, split)
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        ids = [str(x) for x in data["ids"]]
        chains = [str(x) for x in data["chains"]]
        idx = _match_index(ids, chains, protein, chain)
        valid = np.asarray(data["valid"]) > 0
        mask = valid[idx]
        length = int(mask.sum())
        residue_labels = (np.flatnonzero(mask) + 1).astype(np.int64)

        def _select_res(arr: np.ndarray) -> np.ndarray:
            values = np.asarray(arr, dtype=np.float64)
            if values.ndim == 2:
                values = values.mean(axis=0)
            return values[: mask.shape[0]][mask]

        def _res(prefix: str) -> np.ndarray | None:
            key = f"{prefix}_plddt_res_k25"
            if key in files:
                return _select_res(data[key][idx])
            return None

        def _prot(prefix: str) -> float:
            key = f"{prefix}_plddt_prot_k25"
            if key in files:
                return float(np.asarray(data[key])[idx])
            return float("nan")

        sf1 = _res("sf1")
        out: dict[str, Any] = {
            "residue_labels": residue_labels,
            "sf1_res": sf1,
            "sf1_mean": _prot("sf1"),
            "length": length,
            "path": str(path),
        }
        if "hard_lddt_res_k25" in files and sf1 is not None:
            hard = _select_res(data["hard_lddt_res_k25"][idx])
            keep = np.isfinite(hard) & np.isfinite(sf1)
            out["sf1_mae"] = (
                float(np.mean(np.abs(sf1[keep] - hard[keep])))
                if keep.any() else float("nan")
            )
            out["hard_res"] = hard
    return out


# ---------------------------------------------------------------------------
# Assembly and alignment
# ---------------------------------------------------------------------------


def _subsample_indices(total: int, limit: int) -> np.ndarray:
    count = min(int(total), int(limit))
    if count <= 0:
        return np.zeros(0, dtype=int)
    return np.unique(
        np.linspace(0, total - 1, count).astype(int)
    )


def _residue_error(
    lddt_res: np.ndarray | None,
) -> np.ndarray | None:
    if lddt_res is None or lddt_res.size == 0:
        return None
    mean_lddt = np.nanmean(lddt_res, axis=0)
    return 1.0 - mean_lddt


def _geometry_rg_over_l13(coords: np.ndarray | None) -> float:
    if coords is None or coords.shape[0] < 1:
        return float("nan")
    centered = coords - coords.mean(axis=0, keepdims=True)
    rg = float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))
    return rg / float(np.cbrt(coords.shape[0]))


def _safe_spearman(
    x: np.ndarray | None, y: np.ndarray | None
) -> float:
    if x is None or y is None or x.size != y.size:
        return float("nan")
    keep = np.isfinite(x) & np.isfinite(y)
    if int(keep.sum()) < 3:
        return float("nan")
    return float(spearman(x[keep], y[keep]))


def load_case_data(
    protein: str,
    *,
    chain: str | None = None,
    deep_ensemble: Path | str | None = None,
    single_model: Path | str | None = None,
    mc_dropout: Path | str | None = None,
    plddt: Path | str | None = None,
    nmr: Path | str | None = None,
    split: str | None = None,
) -> CaseData:
    """Load and align every requested method for one protein."""
    raw_methods: dict[str, RawMethod] = {}
    if deep_ensemble is not None:
        raw_methods["deep_ensemble"] = _load_ensemble_like(
            deep_ensemble, protein, chain, "deep_ensemble")
    if single_model is not None:
        raw_methods["single_model"] = _load_single_model(
            single_model, protein, chain)
    if mc_dropout is not None:
        raw_methods["mc_dropout"] = _load_ensemble_like(
            mc_dropout, protein, chain, "mc_dropout")
    nmr_extra: dict[str, Any] | None = None
    if nmr is not None:
        nmr_raw, nmr_extra = _load_nmr(nmr)
        raw_methods["nmr"] = nmr_raw
    plddt_data = (
        _load_plddt(
            plddt, protein, chain, split=split or "valid")
        if plddt is not None else None
    )
    if not raw_methods:
        raise ValueError(
            "Provide at least one of --deep-ensemble, --single-model, "
            "--mc-dropout, --plddt or --nmr")
    primary_key = next(
        key for key in METHOD_ORDER if key in raw_methods)
    primary = raw_methods[primary_key]
    residue_labels = primary.residue_labels
    length = int(len(residue_labels))
    truth: np.ndarray | None = None
    for key in METHOD_ORDER:
        raw = raw_methods.get(key)
        if raw is not None and raw.true is not None:
            truth = raw.true
            break
    if truth is None and nmr_extra is not None:
        truth = raw_methods["nmr"].medoid
    reference = truth
    if reference is None:
        reference = primary.medoid
    views: dict[str, MethodView] = {}
    nmr_var: np.ndarray | None = None
    nmr_rmsf: np.ndarray | None = None
    nmr_global_var = float("nan")
    nmr_local_var_mean = float("nan")
    if nmr_extra is not None:
        nmr_var = np.asarray(nmr_extra["nmr_local_var"], dtype=np.float64)
        nmr_rmsf = np.asarray(nmr_extra["nmr_rmsf"], dtype=np.float64)
        nmr_global_var = float(
            nmr_extra.get("nmr_global_var", float("nan")))
        nmr_local_var_mean = float(
            nmr_extra.get("nmr_local_var_mean", float("nan")))
    for key in METHOD_ORDER:
        raw = raw_methods.get(key)
        if raw is None:
            continue
        if raw.residue_labels.size != length:
            raise ValueError(
                f"Residue mismatch for {key}: {raw.residue_labels.size} "
                f"vs {length}")
        medoid_aligned = kabsch_align(reference, raw.medoid)
        sample_idx = _subsample_indices(
            raw.all_draws.shape[0], MAX_SAMPLE_BACKBONES)
        samples = [
            kabsch_align(reference, raw.all_draws[i])
            for i in sample_idx
        ]
        true_error = _residue_error(raw.lddt_res)
        ca_error = (
            np.linalg.norm(medoid_aligned - reference, axis=1)
            if truth is not None else None
        )
        tm_mean = float("nan")
        tm_oracle = float("nan")
        tm_medoid = float("nan")
        if truth is not None:
            if raw.tm_draws is not None and raw.tm_draws.size:
                tm_mean = float(np.nanmean(raw.tm_draws))
                tm_oracle = float(np.nanmax(raw.tm_draws))
            tm_medoid = float(calculate_tm_score(
                medoid_aligned, reference))
        hard_lddt = (
            float(np.nanmean(raw.lddt_res))
            if raw.lddt_res is not None else float("nan")
        )
        local_epi_mean = (
            nanmean(raw.local_epi) if raw.local_epi is not None
            else float("nan")
        )
        local_ale_mean = (
            nanmean(raw.local_ale) if raw.local_ale is not None
            else float("nan")
        )
        if true_error is not None:
            predictor = (
                raw.local_epi
                if raw.local_epi is not None
                and np.isfinite(raw.local_epi).any()
                else raw.local_ale
            )
            within_rho = _safe_spearman(predictor, true_error)
        else:
            predictor = (
                raw.local_epi
                if raw.local_epi is not None
                and np.isfinite(raw.local_epi).any()
                else raw.local_ale
            )
            within_rho = _safe_spearman(predictor, nmr_var)
        within_rho_ale = float("nan")
        within_rho_epi = float("nan")
        if nmr_var is not None:
            if (raw.local_ale is not None
                    and raw.local_ale.size == nmr_var.size):
                within_rho_ale = _safe_spearman(
                    raw.local_ale, nmr_var)
            if (raw.local_epi is not None
                    and raw.local_epi.size == nmr_var.size):
                within_rho_epi = _safe_spearman(
                    raw.local_epi, nmr_var)
        global_ale_value = raw.global_ale
        local_ale_value = local_ale_mean
        if key == "nmr" and nmr_extra is not None:
            global_ale_value = nmr_global_var
            local_ale_value = nmr_local_var_mean
            tm_medoid = float("nan")
        summary = {
            "tm_mean": tm_mean,
            "tm_medoid": tm_medoid,
            "tm_oracle": tm_oracle,
            "hard_lddt": hard_lddt,
            "global_epi": raw.global_epi,
            "global_ale": global_ale_value,
            "epi_share_pct": raw.epi_share_pct,
            "local_epi": local_epi_mean,
            "local_ale": local_ale_value,
            "within_rho": within_rho,
            "within_rho_ale": within_rho_ale,
            "within_rho_epi": within_rho_epi,
        }
        views[key] = MethodView(
            key=key,
            label=raw.label,
            residue_labels=residue_labels,
            medoid=medoid_aligned,
            samples=samples,
            local_epi=raw.local_epi,
            local_ale=raw.local_ale,
            epi_share=raw.epi_share,
            true_error=true_error,
            ca_error=ca_error,
            summary=summary,
        )
    plddt_raw = None
    if plddt_data is not None:
        plddt_raw = {
            "sf1_res": plddt_data.get("sf1_res"),
            "sf1_mean": plddt_data.get("sf1_mean"),
            "sf1_mae": plddt_data.get("sf1_mae"),
        }
    plddt_summary: dict[str, Any] = {}
    if plddt_raw is not None:
        primary_true_error = next(
            (view.true_error for view in views.values()
             if view.true_error is not None), None)
        for head in ("sf1",):
            pred = plddt_raw.get(f"{head}_res")
            if pred is None:
                continue
            unc = 1.0 - np.asarray(pred, dtype=np.float64)
            if nmr_var is not None and unc.size == nmr_var.size:
                plddt_summary[f"{head}_rho_nmr"] = _safe_spearman(
                    unc, nmr_var)
            plddt_summary[f"{head}_mean"] = plddt_raw.get(
                f"{head}_mean")
            plddt_summary[f"{head}_rho"] = _safe_spearman(
                unc, primary_true_error)
            plddt_summary[f"{head}_mae"] = plddt_raw.get(
                f"{head}_mae")
    chain_value = chain or _protein_chain_from_archive(
        protein, deep_ensemble, single_model, mc_dropout)
    if not chain_value and nmr is not None:
        chain_value = "A"
    return CaseData(
        protein=_display_protein(protein),
        chain=chain_value,
        length=length,
        residue_labels=residue_labels,
        truth=truth,
        methods=views,
        plddt_sf1=plddt_raw.get("sf1_res") if plddt_raw else None,
        plddt_summary=plddt_summary,
        nmr_local_var=nmr_var,
        nmr_rmsf=nmr_rmsf,
        nmr_models=(
            int(raw_methods["nmr"].all_draws.shape[0])
            if "nmr" in raw_methods else None),
        rigid_core_mask=(
            np.asarray(nmr_extra["rigid_core_mask"], dtype=bool)
            if nmr_extra is not None else None),
        flexible_mask=(
            np.asarray(nmr_extra["flexible_mask"], dtype=bool)
            if nmr_extra is not None else None),
        split=split,
    )


def _display_protein(protein: str) -> str:
    raw = str(protein)
    stem = Path(raw).stem
    return stem.upper() if "-" not in stem else stem


def _protein_chain_from_archive(
    protein: str,
    deep_ensemble: Path | str | None,
    single_model: Path | str | None,
    mc_dropout: Path | str | None,
) -> str:
    for source in (deep_ensemble, single_model, mc_dropout):
        if source is None:
            continue
        root = Path(source)
        if root.is_file():
            sample = root
        else:
            model_dirs = sorted(
                path for path in root.glob("model_*")
                if (path / "samples.npz").is_file()
            )
            sample = (
                model_dirs[0] / "samples.npz" if model_dirs
                else root / "samples.npz"
            )
        if not sample.is_file():
            continue
        with np.load(sample, allow_pickle=False) as data:
            chains = [str(x) for x in data["chains"]]
            ids = [str(x) for x in data["ids"]]
        try:
            idx = _match_index(ids, chains, protein)
        except ValueError:
            continue
        return str(chains[idx])
    return ""


# ---------------------------------------------------------------------------
# 3D and 1D Plotly figures
# ---------------------------------------------------------------------------


def _color_profile(
    case: CaseData,
    view: MethodView,
    key: str,
) -> tuple[np.ndarray, str, float | None, float | None] | None:
    """Return ``(values, colorbar title, cmin, cmax)`` for one color key."""
    title = COLOR_LABELS[key]
    values: np.ndarray | None = None
    cmin: float | None = None
    cmax: float | None = None
    if key == "true_error":
        values = view.true_error
        cmin, cmax = 0.0, 1.0
    elif key == "nmr_local_var":
        if (
            case.nmr_local_var is not None
            and case.nmr_local_var.size == view.medoid.shape[0]
        ):
            values = case.nmr_local_var
            cmin = 0.0
    elif key == "local_epistemic":
        values = view.local_epi
        cmin = 0.0
    elif key == "local_aleatoric":
        values = view.local_ale
        cmin = 0.0
    elif key == "epi_share":
        values = view.epi_share
        cmin, cmax = 0.0, 100.0
    elif key == "plddt_sf1":
        if (
            case.plddt_sf1 is not None
            and case.plddt_sf1.size == view.medoid.shape[0]
        ):
            values = 1.0 - np.asarray(case.plddt_sf1, dtype=np.float64)
            cmin, cmax = 0.0, 1.0
    elif key == "sequence":
        values = view.residue_labels.astype(np.float64)
    if values is None:
        return None
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    if cmin is None:
        cmin = float(finite.min())
    if cmax is None:
        cmax = float(finite.max())
    if cmax <= cmin:
        cmax = cmin + 1e-6
    return np.asarray(values, dtype=np.float64), title, cmin, cmax


def _color_colorscale(key: str) -> str:
    """Return the old-report colorscale convention for a color key."""
    if key in {"nmr_local_var", "local_epistemic", "local_aleatoric"}:
        return "Magma"
    return "RdYlBu_r"


def _scaled_marker_sizes(
    values: np.ndarray,
    cmin: float,
    cmax: float,
    *,
    base: float = 5.0,
    span: float = 16.0,
) -> np.ndarray:
    """Map finite metric values onto visible 3D marker sizes."""
    arr = np.asarray(values, dtype=np.float64)
    span_value = float(cmax) - float(cmin)
    if not np.isfinite(span_value) or span_value <= 0:
        span_value = 1.0
    norm = np.where(
        np.isfinite(arr), (arr - float(cmin)) / span_value, 0.0)
    norm = np.clip(norm, 0.0, 1.0)
    return base + span * norm


def _gradient_chain_trace(
    go: Any,
    coords: np.ndarray,
    residue_indices: np.ndarray,
    *,
    cmin: float,
    cmax: float,
    opacity: float,
    width: float,
    marker_size: float,
    show_colorbar: bool,
    show_markers: bool = True,
    marker_line: dict[str, Any] | None = None,
    name: str = "",
    showlegend: bool = False,
) -> Any:
    """Build an N→C gradient Scatter3d trace."""
    idx = np.asarray(residue_indices, dtype=np.float64)
    line = dict(
        color=idx, colorscale="Viridis", cmin=cmin, cmax=cmax,
        width=width)
    marker: dict[str, Any] = {
        "size": marker_size,
        "color": idx,
        "colorscale": "Viridis",
        "cmin": cmin,
        "cmax": cmax,
        "showscale": show_colorbar,
    }
    if marker_line is not None:
        marker["line"] = marker_line
    if show_colorbar:
        marker["colorbar"] = dict(
            title=dict(text="Residue index (N → C)", side="top"),
            orientation="h", x=0.5, xanchor="center", y=-0.05,
            yanchor="top", len=0.45, thickness=12,
            thicknessmode="pixels")
    trace_kwargs: dict[str, Any] = {
        "x": coords[:, 0],
        "y": coords[:, 1],
        "z": coords[:, 2],
        "mode": "lines+markers" if show_markers else "lines",
        "line": line,
        "name": name,
        "showlegend": showlegend,
        "opacity": opacity,
        "hoverinfo": "skip",
        "visible": False,
    }
    if show_markers:
        trace_kwargs["marker"] = marker
    return go.Scatter3d(**trace_kwargs)


def _method_color_keys(case: CaseData, view: MethodView) -> list[str]:
    keys = [
        "true_error", "nmr_local_var", "local_epistemic",
        "local_aleatoric", "epi_share", "plddt_sf1",
        "sequence",
    ]
    return [key for key in keys if _color_profile(case, view, key) is not None]


def _render_3d_figure(case: CaseData) -> tuple[Any, dict[str, Any]]:
    import plotly.graph_objects as go

    fig = go.Figure()
    state_methods: dict[str, Any] = {}
    trace_index = 0
    for key in METHOD_ORDER:
        view = case.methods.get(key)
        if view is None:
            continue
        labels = np.asarray(view.residue_labels, dtype=np.float64)
        seq_min = float(labels.min())
        seq_max = float(labels.max())
        if seq_max <= seq_min:
            seq_max = seq_min + 1.0
        sequence_indices: list[int] = []
        for coords in view.samples:
            fig.add_trace(_gradient_chain_trace(
                go, coords, labels,
                cmin=seq_min, cmax=seq_max, opacity=0.38,
                width=1.3, marker_size=0.0,
                show_colorbar=False, show_markers=False,
            ))
            sequence_indices.append(trace_index)
            trace_index += 1
        color_traces: dict[str, int] = {}
        for color_key in _method_color_keys(case, view):
            if color_key == "sequence":
                fig.add_trace(_gradient_chain_trace(
                    go, view.medoid, labels,
                    cmin=seq_min, cmax=seq_max, opacity=1.0,
                    width=4.0, marker_size=6.0,
                    show_colorbar=True,
                    marker_line=dict(color="white", width=0.5),
                ))
            else:
                profile = _color_profile(case, view, color_key)
                if profile is None:
                    continue
                values, title, cmin, cmax = profile
                sizes = _scaled_marker_sizes(
                    values, cmin, cmax, base=5.0, span=16.0)
                fig.add_trace(go.Scatter3d(
                    x=view.medoid[:, 0], y=view.medoid[:, 1],
                    z=view.medoid[:, 2],
                    mode="lines+markers",
                    line=dict(color="#555555", width=2.5),
                    marker=dict(
                        size=sizes, color=values,
                        colorscale=_color_colorscale(color_key),
                        cmin=cmin, cmax=cmax, showscale=True,
                        colorbar=dict(
                            title=dict(text=title, side="top"),
                            orientation="h", x=0.5, xanchor="center",
                            y=-0.05, yanchor="top", len=0.45,
                            thickness=12, thicknessmode="pixels",
                        ),
                        line=dict(width=0),
                    ),
                    text=[
                        str(int(label)) for label in view.residue_labels
                    ],
                    hovertemplate=(
                        f"{view.label}<br>residue %{{text}}"
                        f"<br>{title}=%{{marker.color:.4f}}"
                        "<extra></extra>"),
                    name=f"{view.label} · {title}",
                    legendgroup=key, showlegend=False, visible=False,
                ))
            color_traces[color_key] = trace_index
            trace_index += 1
        default_color = (
            "true_error" if "true_error" in color_traces
            else "local_epistemic" if "local_epistemic" in color_traces
            else "local_aleatoric" if "local_aleatoric" in color_traces
            else "nmr_local_var" if "nmr_local_var" in color_traces
            else next(iter(color_traces))
        )
        state_methods[key] = {
            "label": view.label,
            "sequence_traces": sequence_indices,
            "color_traces": color_traces,
            "colors": [
                [color_key, COLOR_LABELS[color_key]]
                for color_key in color_traces
            ],
            "default_color": default_color,
        }
    gt_trace = -1
    if case.truth is not None:
        fig.add_trace(go.Scatter3d(
            x=case.truth[:, 0], y=case.truth[:, 1],
            z=case.truth[:, 2],
            mode="lines+markers",
            line=dict(color="lightgray", width=3),
            marker=dict(size=4, color="lightgray"),
            name="Ground Truth ghost", legendgroup="ground_truth",
            showlegend=True, opacity=0.85, visible=False,
            hoverinfo="skip",
        ))
        gt_trace = trace_index
        trace_index += 1
    fig.update_layout(
        height=620,
        margin=dict(l=10, r=10, t=24, b=118),
        paper_bgcolor="white",
        scene=dict(
            xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
            aspectmode="data",
            camera=dict(eye=dict(x=1.0, y=1.0, z=1.0)),
        ),
        legend=dict(
            orientation="h", x=0.5, xanchor="center", y=-0.20,
            yanchor="top"),
        uirevision="case-viewer",
    )
    method_order = [key for key in METHOD_ORDER if key in state_methods]
    state = {
        "trace_count": trace_index,
        "methods": state_methods,
        "method_order": method_order,
        "gt_trace": gt_trace,
    }
    return fig, state


def _build_1d_traces(case: CaseData) -> tuple[list[dict[str, Any]], list]:
    traces: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    labels = case.residue_labels

    def add(
        name: str,
        values: np.ndarray | None,
        color: str,
        *,
        group: str,
        yaxis: str | None = None,
        dash: str | None = None,
        width: float = 2.0,
    ) -> None:
        if values is None or len(values) != len(labels):
            return
        arr = np.asarray(values, dtype=np.float64)
        if not np.isfinite(arr).any():
            return
        entry: dict[str, Any] = {
            "name": name, "x": labels, "y": arr,
            "color": color, "dash": dash, "width": width,
            "yaxis": yaxis, "group": group,
        }
        traces.append(entry)
        meta.append({"name": name, "group": group})

    primary_true: np.ndarray | None = None
    primary_ca: np.ndarray | None = None
    deep = case.methods.get("deep_ensemble")
    if deep is not None:
        primary_true = deep.true_error
        primary_ca = deep.ca_error
    if primary_true is None or primary_ca is None:
        for key in METHOD_ORDER:
            view = case.methods.get(key)
            if view is None:
                continue
            if primary_true is None and view.true_error is not None:
                primary_true = view.true_error
            if primary_ca is None and view.ca_error is not None:
                primary_ca = view.ca_error
    error_color = "#1c2430"
    nmr_color = "#2f855a"
    deep_color = "#2b6cb0"
    add("True Error (1 − Hard lDDT)", primary_true, error_color,
        group="truth", width=2.2)
    add("Aligned Cα Error (Å)", primary_ca, error_color,
        group="truth", yaxis="y2", dash="dash", width=1.8)
    add("NMR Local Variance", case.nmr_local_var, nmr_color,
        group="nmr", width=2.0)
    add("NMR RMSF (Å)", case.nmr_rmsf, nmr_color,
        group="nmr", yaxis="y2", dash="dash", width=1.8)
    if deep is not None:
        if deep.local_epi is not None:
            add("Deep Local Epi", deep.local_epi, deep_color,
                group="pred_deep_ensemble", width=2.0)
        if deep.local_ale is not None:
            add("Deep Local Ale", deep.local_ale, deep_color,
                group="pred_deep_ensemble", dash="dash", width=1.8)
    return traces, meta


def _render_1d_figure(case: CaseData) -> tuple[Any, dict[str, Any]]:
    import plotly.graph_objects as go

    traces, meta = _build_1d_traces(case)
    fig = go.Figure()
    for trace in traces:
        line: dict[str, Any] = {
            "color": trace["color"],
            "width": trace["width"],
        }
        if trace["dash"] is not None:
            line["dash"] = trace["dash"]
        trace_kwargs: dict[str, Any] = {
            "x": trace["x"], "y": trace["y"], "mode": "lines",
            "line": line, "name": trace["name"],
            "legendgroup": f"1d_{trace['group']}",
            "hovertemplate": (
                f"{trace['name']}<br>residue %{{x}}"
                "<br>%{y:.4f}<extra></extra>"),
        }
        if trace["yaxis"] == "y2":
            trace_kwargs["yaxis"] = "y2"
        fig.add_trace(go.Scatter(**trace_kwargs))
    fig.update_layout(
        height=380,
        margin=dict(l=62, r=64, t=24, b=48),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis=dict(title="Residue index", automargin=True),
        yaxis=dict(title="Error (1 − lDDT) / local variance",
                   automargin=True),
        yaxis2=dict(
            title="Cα error / RMSF (Å)", overlaying="y", side="right",
            showgrid=False, automargin=True,
        ),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.22),
    )
    presets: dict[str, list[int]] = {}
    present = {item["group"] for item in meta}
    truth_groups = {"truth"}

    def add_preset(label: str, wanted: set[str]) -> None:
        indices = [
            idx for idx, item in enumerate(meta)
            if item["group"] in wanted
        ]
        if indices:
            presets[label] = indices

    if "nmr" in present and "pred_deep_ensemble" in present:
        add_preset("All three groups", present)
    add_preset(
        "Error + Deep Ensemble", truth_groups | {"pred_deep_ensemble"})
    if "nmr" in present:
        add_preset("Error + NMR", truth_groups | {"nmr"})
    if "nmr" in present and "pred_deep_ensemble" in present:
        add_preset("NMR + Deep Ensemble", {"nmr", "pred_deep_ensemble"})
    if not presets:
        add_preset("All traces", present)
    state = {
        "trace_count": len(traces),
        "presets": presets,
        "preset_order": list(presets),
        "all_groups": [item["group"] for item in meta],
    }
    return fig, state


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------


def _num_text(value: Any, digits: int = 3) -> str | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    return f"{numeric:.{digits}f}"


def _pct_text(value: Any, digits: int = 1) -> str | None:
    text = _num_text(value, digits)
    return f"{text}%" if text is not None else None


def _join_parts(parts: Sequence[str | None]) -> str:
    if all(part is None for part in parts):
        return "—"
    return " / ".join(part if part is not None else "—" for part in parts)


def _summary_table(case: CaseData) -> str:
    nmr_target = case.nmr_local_var is not None
    rows: list[list[str]] = []
    for key in METHOD_ORDER:
        view = case.methods.get(key)
        if view is None:
            continue
        summary = view.summary
        tm_cell = _join_parts([
            _num_text(summary.get("tm_mean"), 3),
            _num_text(summary.get("tm_medoid"), 3),
            _num_text(summary.get("tm_oracle"), 3),
        ])
        hard_cell = _num_text(summary.get("hard_lddt"), 3) or "—"
        global_cell = _join_parts([
            _num_text(summary.get("global_epi"), 3),
            _num_text(summary.get("global_ale"), 3),
            _pct_text(summary.get("epi_share_pct"), 1),
        ])
        local_cell = _join_parts([
            _num_text(summary.get("local_epi"), 3),
            _num_text(summary.get("local_ale"), 3),
        ])
        if nmr_target:
            if key == "nmr":
                rho_cell = "—"
            else:
                rho_cell = _join_parts([
                    _num_text(summary.get("within_rho_ale"), 3),
                    _num_text(summary.get("within_rho_epi"), 3),
                ])
        else:
            rho_cell = _num_text(summary.get("within_rho"), 3) or "—"
        rows.append([
            view.label, tm_cell, hard_cell, global_cell, local_cell,
            "—", rho_cell,
        ])
    if case.plddt_summary:
        for head, label in (("sf1", "pLDDT SF1"),):
            if f"{head}_mean" not in case.plddt_summary:
                continue
            if nmr_target:
                rho_value = case.plddt_summary.get(f"{head}_rho_nmr")
            else:
                rho_value = case.plddt_summary.get(f"{head}_rho")
            rows.append([
                label, "—", "—", "—", "—",
                _num_text(case.plddt_summary.get(f"{head}_mean"), 3)
                or "—",
                _num_text(rho_value, 3) or "—",
            ])
    rho_header = (
        "Within-Chain ρ (vs. NMR var)" if nmr_target
        else "Within-Chain ρ (vs. 1−lDDT)")
    headers = [
        "Method", "TM Mean / Medoid / Oracle", "Hard lDDT",
        "Global Epi / Ale / Share (%)", "Local Epi / Ale",
        "Mean pLDDT", rho_header,
    ]
    keep = [0] + [
        idx for idx in range(1, len(headers))
        if any(row[idx] != "—" for row in rows)
    ]
    headers = [headers[idx] for idx in keep]
    rows = [[row[idx] for idx in keep] for row in rows]
    if nmr_target:
        note = (
            "Within-chain ρ is reported against experimental NMR local "
            "variance as Ale ρ / Epi ρ when --nmr is supplied. NMR Bundle "
            "Global/Local Variance entries are experimental conformational "
            "variance (Å²). pLDDT rows use 1 − pLDDT. Columns with no "
            "populated values are omitted dynamically.")
    else:
        note = (
            "ρ is the within-chain Spearman correlation between the "
            "primary uncertainty predictor (local epistemic; local "
            "aleatoric for Single-Model) and per-residue 1 − Hard lDDT. "
            "pLDDT rows use 1 − pLDDT. Columns with no populated values "
            "are omitted dynamically.")
    return render_summary_table(
        "Per-Method Case Summary", headers, rows, note=note)


def _metadata_html(case: CaseData) -> str:
    main_view = next(
        (case.methods[key] for key in METHOD_ORDER
         if key in case.methods), None)
    tm_medoid = (
        main_view.summary.get("tm_medoid") if main_view is not None
        else float("nan")
    )
    hard_lddt = (
        main_view.summary.get("hard_lddt") if main_view is not None
        else float("nan")
    )
    rg_over = _geometry_rg_over_l13(case.truth)
    badges: list[str] = []
    if np.isfinite(rg_over):
        badges.append(f"Rg/L^(1/3) = <b>{rg_over:.2f} Å</b>")
    if np.isfinite(tm_medoid):
        badges.append(f"TM Medoid = <b>{tm_medoid:.3f}</b>")
    if np.isfinite(hard_lddt):
        badges.append(f"Hard lDDT-Cα = <b>{hard_lddt:.3f}</b>")
    if case.nmr_models:
        badges.append(f"NMR models = <b>{case.nmr_models}</b>")
    if not badges:
        return ""
    return (
        '<p style="margin:4px 0 12px">'
        + "".join(f'<span class="badge">{item}</span>' for item in badges)
        + "</p>"
    )


def _viewer_script(
    three_d_state: Mapping[str, Any],
    one_d_state: Mapping[str, Any],
) -> str:
    safe_state = json.dumps(
        {"threeD": three_d_state, "oneD": one_d_state}
    ).replace("</", "<\\/")
    return (
        "<script>\n"
        f"const CASE_STATE = {safe_state};\n"
        "(function () {\n"
        "  function apply3d() {\n"
        "    var gd = document.getElementById('fig-case-3d');\n"
        "    if (!gd || !window.Plotly) { return; }\n"
        "    var methodSelect = document.getElementById('method-select');\n"
        "    var colorSelect = document.getElementById('color-select');\n"
        "    var truthBox = document.getElementById('truth-toggle');\n"
        "    var method = methodSelect ? methodSelect.value :\n"
        "      CASE_STATE.threeD.method_order[0];\n"
        "    var info = CASE_STATE.threeD.methods[method];\n"
        "    if (!info) { return; }\n"
        "    var color = colorSelect ? colorSelect.value : info.default_color;\n"
        "    if (!(color in info.color_traces)) { color = info.default_color; }\n"
        "    var visible = new Array(CASE_STATE.threeD.trace_count).fill(false);\n"
        "    var seq = color === 'sequence';\n"
        "    var members = seq ? (info.sequence_traces || []) : [];\n"
        "    members.forEach(function (idx) { visible[idx] = true; });\n"
        "    if (info.color_traces[color] !== undefined) {\n"
        "      visible[info.color_traces[color]] = true;\n"
        "    }\n"
        "    if (truthBox && truthBox.checked &&\n"
        "        CASE_STATE.threeD.gt_trace >= 0) {\n"
        "      visible[CASE_STATE.threeD.gt_trace] = true;\n"
        "    }\n"
        "    window.Plotly.restyle(gd, {visible: visible});\n"
        "  }\n"
        "  function syncColorOptions() {\n"
        "    var methodSelect = document.getElementById('method-select');\n"
        "    var colorSelect = document.getElementById('color-select');\n"
        "    if (!methodSelect || !colorSelect) { return; }\n"
        "    var method = methodSelect.value;\n"
        "    var info = CASE_STATE.threeD.methods[method];\n"
        "    if (!info) { return; }\n"
        "    var previous = colorSelect.value;\n"
        "    colorSelect.innerHTML = '';\n"
        "    info.colors.forEach(function (pair) {\n"
        "      var opt = document.createElement('option');\n"
        "      opt.value = pair[0];\n"
        "      opt.textContent = pair[1];\n"
        "      colorSelect.appendChild(opt);\n"
        "    });\n"
        "    if (info.color_traces[previous] !== undefined) {\n"
        "      colorSelect.value = previous;\n"
        "    } else {\n"
        "      colorSelect.value = info.default_color;\n"
        "    }\n"
        "  }\n"
        "  function apply1d() {\n"
        "    var gd = document.getElementById('fig-case-1d');\n"
        "    if (!gd || !window.Plotly) { return; }\n"
        "    var presetSelect = document.getElementById('preset-select');\n"
        "    if (!presetSelect) { return; }\n"
        "    var indices = CASE_STATE.oneD.presets[presetSelect.value] || [];\n"
        "    var visible = new Array(CASE_STATE.oneD.trace_count).fill(false);\n"
        "    indices.forEach(function (idx) { visible[idx] = true; });\n"
        "    window.Plotly.restyle(gd, {visible: visible});\n"
        "  }\n"
        "  function init() {\n"
        "    var methodSelect = document.getElementById('method-select');\n"
        "    var colorSelect = document.getElementById('color-select');\n"
        "    var truthBox = document.getElementById('truth-toggle');\n"
        "    var presetSelect = document.getElementById('preset-select');\n"
        "    if (presetSelect && CASE_STATE.oneD.preset_order.length) {\n"
        "      presetSelect.innerHTML = '';\n"
        "      CASE_STATE.oneD.preset_order.forEach(function (name) {\n"
        "        var opt = document.createElement('option');\n"
        "        opt.value = name; opt.textContent = name;\n"
        "        presetSelect.appendChild(opt);\n"
        "      });\n"
        "      presetSelect.value = CASE_STATE.oneD.preset_order[0];\n"
        "    }\n"
        "    if (methodSelect) {\n"
        "      methodSelect.addEventListener('change', function () {\n"
        "        syncColorOptions(); apply3d();\n"
        "      });\n"
        "    }\n"
        "    if (colorSelect) {\n"
        "      colorSelect.addEventListener('change', apply3d);\n"
        "    }\n"
        "    if (truthBox) { truthBox.addEventListener('change', apply3d); }\n"
        "    if (presetSelect) {\n"
        "      presetSelect.addEventListener('change', apply1d);\n"
        "    }\n"
        "    syncColorOptions();\n"
        "    apply3d();\n"
        "    apply1d();\n"
        "  }\n"
        "  window.addEventListener('load', init);\n"
        "})();\n"
        "</script>"
    )


def render_case_html(
    case: CaseData,
    *,
    plotly_js_src: str | bool | None = None,
    title: str | None = None,
    back_link: tuple[str, str] | None = None,
) -> str:
    """Render the standalone case-study HTML page."""
    fig3d, state3d = _render_3d_figure(case)
    fig1d, state1d = _render_1d_figure(case)
    summary_table = _summary_table(case)
    method_options = "".join(
        f'<option value="{key}">{state3d["methods"][key]["label"]}'
        "</option>"
        for key in state3d["method_order"]
    )
    default_method = state3d["method_order"][0]
    color_options = "".join(
        f'<option value="{key}">{label}</option>'
        for key, label in state3d["methods"][default_method]["colors"]
    )
    truth_checked = " checked" if state3d["gt_trace"] >= 0 else ""
    truth_disabled = "" if state3d["gt_trace"] >= 0 else " disabled"
    preset_options = "".join(
        f'<option value="{name}">{name}</option>'
        for name in state1d["preset_order"]
    )
    controls_3d = (
        '<div class="card"><h3>Interactive 3D Ensemble Superposition</h3>'
        '<div class="controls">'
        '<div class="control"><label for="method-select">Ensemble source'
        f'</label><select id="method-select">{method_options}</select></div>'
        '<div class="control"><label for="color-select">Backbone coloring'
        f'</label><select id="color-select">{color_options}</select></div>'
        '<div class="control"><label><input type="checkbox" '
        f'id="truth-toggle"{truth_checked}{truth_disabled}> '
        "Show ground truth</label></div>"
        "</div></div>"
    )
    controls_1d = (
        '<div class="card"><h3>Synchronized 1D Per-Residue Diagnostic</h3>'
        '<div class="controls">'
        '<div class="control"><label for="preset-select">Trace preset'
        f'</label><select id="preset-select">{preset_options}</select>'
        "</div></div></div>"
    )
    card_3d = figure_card(
        fig3d, div_id="fig-case-3d",
        note=(
            "Overlay of Kabsch-aligned medoid backbones and a "
            "deterministic subsample of trajectory backbones.  Use the "
            "controls above to switch method, per-residue coloring, or "
            "ground-truth visibility.  Modebar PNG export is 3× scale; "
            "use the SVG button for vector export."),
    )
    card_1d = figure_card(
        fig1d, div_id="fig-case-1d",
        note=(
            "Residue-index synchronized diagnostic in three color-coded "
            "groups: ground-truth error, NMR flexibility, and Deep "
            "Ensemble uncertainty. Solid and dashed lines of the same "
            "color distinguish the paired metrics."),
    )
    title_text = title or f"{case.protein} · Chain {case.chain}"
    method_names = ", ".join(
        str(state3d["methods"][key]["label"])
        for key in state3d["method_order"]
    )
    subtitle = (
        f"Case study · L = {case.length}"
        + (f" · split = {case.split}" if case.split else "")
        + f" · methods: {method_names}"
    )
    body = [
        _metadata_html(case),
        summary_table,
        controls_3d,
        card_3d,
        controls_1d,
        card_1d,
        _viewer_script(state3d, state1d),
    ]
    return render_html_page(
        title_text,
        subtitle,
        body,
        plotly_js_src=plotly_js_src,
        back_link=back_link,
    )


def upsert_case_manifest(
    manifest_path: Path | str,
    *,
    out_path: Path | str,
    protein: str,
    title: str | None = None,
    description: str | None = None,
) -> Path:
    """Insert or update a case entry in ``cases/manifest.json``."""
    manifest_path = Path(manifest_path)
    out_path = Path(out_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        with open(manifest_path) as fh:
            payload = json.load(fh)
    else:
        payload = {"format": "foldit-cases-v1", "cases": []}
    cases = [
        dict(item) for item in (payload.get("cases") or [])
        if isinstance(item, Mapping)
    ]
    href = Path(os.path.relpath(out_path, manifest_path.parent)).as_posix()
    entry = {
        "label": str(title or protein),
        "href": href,
        "description": str(description or ""),
        "protein": str(protein),
    }
    for index, item in enumerate(cases):
        if str(item.get("href") or "") == href:
            cases[index] = {**item, **entry}
            break
    else:
        cases.append(entry)
    payload.update({"format": "foldit-cases-v1", "cases": cases})
    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return manifest_path


def build_protein_case(
    protein: str,
    *,
    out_path: Path | str,
    deep_ensemble: Path | str | None = None,
    single_model: Path | str | None = None,
    mc_dropout: Path | str | None = None,
    plddt: Path | str | None = None,
    nmr: Path | str | None = None,
    chain: str | None = None,
    split: str | None = None,
    title: str | None = None,
    description: str | None = None,
    manifest: Path | str | None = None,
    plotly_js: str = "directory",
    back_link: tuple[str, str] | None = None,
) -> Path:
    """Load case data, render the HTML page and write it to ``out_path``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    case = load_case_data(
        protein,
        chain=chain,
        deep_ensemble=deep_ensemble,
        single_model=single_model,
        mc_dropout=mc_dropout,
        plddt=plddt,
        nmr=nmr,
        split=split,
    )
    js_src = resolve_plotlyjs(out_path.parent, plotly_js, depth=0)
    page = render_case_html(
        case, plotly_js_src=js_src, title=title, back_link=back_link)
    out_path.write_text(page, encoding="utf-8")
    if manifest is not None:
        upsert_case_manifest(
            manifest, out_path=out_path, protein=protein,
            title=title, description=description)
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protein", required=True)
    parser.add_argument("--chain", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--deep-ensemble", type=Path, default=None)
    parser.add_argument("--single-model", type=Path, default=None)
    parser.add_argument("--mc-dropout", type=Path, default=None)
    parser.add_argument("--plddt", type=Path, default=None)
    parser.add_argument("--nmr", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--description", default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--plotly-js", default="directory",
        choices=["directory", "cdn", "inline"])
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(
        list(argv) if argv is not None else None)
    path = build_protein_case(
        args.protein,
        out_path=args.out,
        deep_ensemble=args.deep_ensemble,
        single_model=args.single_model,
        mc_dropout=args.mc_dropout,
        plddt=args.plddt,
        nmr=args.nmr,
        chain=args.chain,
        split=args.split,
        title=args.title,
        description=args.description,
        manifest=args.manifest,
        plotly_js=args.plotly_js,
    )
    print(f"[VIEWER] wrote {path}")


if __name__ == "__main__":
    main()
