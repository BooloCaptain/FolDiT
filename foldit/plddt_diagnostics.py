"""Shift-ladder pLDDT diagnostics and reliability-array generation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .metrics import bootstrap_auroc_ci, spearman
from .plddt import (
    N_PLDDT_BINS,
    calibration_stats,
    expected_plddt,
    load_plddt_head,
    plddt_bin_centers,
)
from .utils import finite_std as _finite_std
from .utils import finite_values as _finite_values
from .utils import read_json as _read_json
from .utils import utcnow as _utcnow
from .utils import write_json as _write_json


DIAG_RELIABILITY_ARRAYS: tuple[str, ...] = (
    "id_ids",
    "id_chains",
    "id_sf1_plddt_prot",
    "id_internal_val_mask",
    "den_ids",
    "den_sf1_plddt_prot",
)

_DIAG_SOLVED_TM = 0.70

_DIAG_FAILED_TM = 0.50

_UNSEEN_SOLVED_TM = 0.50

_DEEP_SIGNAL_KEYS: tuple[str, ...] = (
    "epistemic_share",
    "global_epistemic",
    "global_aleatoric",
)

def _rung_metrics(
    plddt_res: np.ndarray,
    plddt_prot: np.ndarray,
    valid: np.ndarray,
    true_res: np.ndarray,
    true_prot: np.ndarray,
    tm: np.ndarray,
) -> dict[str, Any]:
    mask = np.asarray(valid, dtype=bool)
    p_res = np.asarray(plddt_res, dtype=np.float64)[mask]
    t_res = np.asarray(true_res, dtype=np.float64)[mask]
    finite = np.isfinite(p_res) & np.isfinite(t_res)
    p_res, t_res = p_res[finite], t_res[finite]
    mean_plddt_res = (
        float(p_res.mean()) if p_res.size else float("nan"))
    mean_true_res = (
        float(t_res.mean()) if t_res.size else float("nan"))
    signed_bias_res = float(mean_plddt_res - mean_true_res)
    cal_res = calibration_stats(plddt_res, true_res, mask, n_bins=10)
    ece_res = cal_res["ece"]
    ece_prot = calibration_stats(
        plddt_prot, true_prot, None, n_bins=10)["ece"]
    prot_rho = spearman(
        1.0 - np.asarray(plddt_prot, dtype=np.float64),
        1.0 - np.asarray(tm, dtype=np.float64))
    pooled_rho = spearman(1.0 - p_res, 1.0 - t_res)
    widths: list[float] = []
    for i in range(mask.shape[0]):
        v = mask[i]
        if not v.any():
            continue
        pr = np.asarray(plddt_res[i], dtype=np.float64)[v]
        tr = np.asarray(true_res[i], dtype=np.float64)[v]
        keep = np.isfinite(pr) & np.isfinite(tr)
        if int(keep.sum()) >= 3:
            widths.append(spearman(1.0 - pr[keep], 1.0 - tr[keep]))
    finite_widths = [w for w in widths if np.isfinite(w)]
    return {
        "n_proteins": int(len(plddt_prot)),
        "mean_plddt_protein": float(np.nanmean(plddt_prot)),
        "mean_plddt_residue": mean_plddt_res,
        "mean_plddt_res": mean_plddt_res,
        "mean_true_lddt_protein": float(np.nanmean(true_prot)),
        "mean_true_lddt_res": mean_true_res,
        "signed_bias_residue": signed_bias_res,
        "signed_bias_res": signed_bias_res,
        "mae_residue": float(cal_res["mae"]),
        "rmse_residue": float(cal_res["rmse"]),
        "ece10_residue": float(ece_res),
        "ece_10bin_res": float(ece_res),
        "ece10_protein": float(ece_prot),
        "protein_rho_vs_1mTM": float(prot_rho),
        "protein_error_rho": float(prot_rho),
        "pooled_residue_rho_vs_1mLDdt": float(pooled_rho),
        "all_residue_error_rho": float(pooled_rho),
        "within_chain_median_rho": (
            float(np.median(finite_widths))
            if finite_widths else float("nan")),
    }

def _truthless_rung_metrics(
    plddt_res: np.ndarray,
    plddt_prot: np.ndarray,
    valid: np.ndarray,
) -> dict[str, Any]:
    mask = np.asarray(valid, dtype=bool)
    vals = np.asarray(plddt_res, dtype=np.float64)[mask]
    mean_res = float(vals.mean()) if vals.size else float("nan")
    return {
        "n_proteins": int(len(plddt_prot)),
        "mean_plddt_protein": float(np.nanmean(plddt_prot)),
        "mean_plddt_residue": mean_res,
        "mean_plddt_res": mean_res,
        "mean_true_lddt_res": None,
        "signed_bias_res": None,
        "ece_10bin_res": None,
        "protein_error_rho": None,
        "all_residue_error_rho": None,
    }

def _reliability_residue_bins(
    plddt_res: np.ndarray,
    true_res: np.ndarray,
    valid: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Equal-width residue reliability bins matching ``calibration_stats``."""
    mask = np.asarray(valid, dtype=bool)
    cal = calibration_stats(plddt_res, true_res, mask, n_bins=n_bins)
    total = int(cal["n"])
    bins: list[dict[str, Any]] = []
    for item in cal["bins"]:
        count = int(item["count"])
        if count > 0 and total > 0:
            bins.append({
                "bin": int(item["bin"]),
                "lower": float(item["lower"]),
                "upper": float(item["upper"]),
                "bin_count": count,
                "bin_frac": float(count / total),
                "mean_pred_plddt": float(item["mean_pred"]),
                "mean_obs_lddt": float(item["mean_true"]),
            })
        else:
            bins.append({
                "bin": int(item["bin"]),
                "lower": float(item["lower"]),
                "upper": float(item["upper"]),
                "bin_count": 0,
                "bin_frac": 0.0,
                "mean_pred_plddt": None,
                "mean_obs_lddt": None,
            })
    return {"n_residues": total, "bins": bins}

def _ece_from_bins(block: Mapping[str, Any]) -> float:
    total = 0.0
    for item in block.get("bins") or []:
        if not isinstance(item, Mapping):
            continue
        count = int(item.get("bin_count") or 0)
        if count <= 0:
            continue
        pred = item.get("mean_pred_plddt")
        obs = item.get("mean_obs_lddt")
        if pred is None or obs is None:
            continue
        total += float(item["bin_frac"]) * abs(float(pred) - float(obs))
    return float(total)

def _subset_rung_metrics(
    rung: Mapping[str, Any], index: np.ndarray
) -> dict[str, Any]:
    idx = np.asarray(index, dtype=int)
    return _rung_metrics(
        np.asarray(rung["plddt_res"])[idx],
        np.asarray(rung["plddt_prot"])[idx],
        np.asarray(rung["valid"])[idx],
        np.asarray(rung["true_res"])[idx],
        np.asarray(rung["true_prot"])[idx],
        np.asarray(rung["tm_mean"])[idx],
    )

def _finite_or_nan(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed if math.isfinite(parsed) else float("nan")


def _auroc_with_ci(
    ref_map: Mapping[tuple[str, str], float],
    ref_keys: Sequence[tuple[str, str]],
    other_map: Mapping[tuple[str, str], float],
    other_keys: Sequence[tuple[str, str]],
) -> tuple[float, dict[str, Any]]:
    ref_scores = [
        _finite_or_nan(ref_map.get(key)) for key in ref_keys]
    other_scores = [
        _finite_or_nan(other_map.get(key)) for key in other_keys]
    block = bootstrap_auroc_ci(
        ref_scores, other_scores, n_boot=500, seed=42)
    return float(block["auroc"]), block


def _load_shift_deep_signals(
    shift_dir: Path,
) -> dict[str, dict[str, dict[tuple[str, str], float]]] | None:
    """Load per-protein deep-uncertainty signals from shift summary."""
    path = Path(shift_dir) / "shift_ladder_summary.json"
    if not path.is_file():
        return None
    try:
        payload = _read_json(path)
    except (OSError, ValueError):
        return None
    rungs = payload.get("rungs")
    if not isinstance(rungs, Mapping):
        return None
    out: dict[str, dict[str, dict[tuple[str, str], float]]] = {}
    for signal in _DEEP_SIGNAL_KEYS:
        signal_map: dict[str, dict[tuple[str, str], float]] = {}
        for rung_name, profile in rungs.items():
            if not isinstance(profile, Mapping):
                continue
            key_map: dict[tuple[str, str], float] = {}
            for row in profile.get("per_protein") or []:
                if not isinstance(row, Mapping):
                    continue
                pid = str(row.get("id") or "")
                chain = str(row.get("chain") or "")
                if not pid:
                    continue
                value = _finite_or_nan(row.get(signal))
                if math.isfinite(value):
                    key_map[(pid, chain)] = value
            signal_map[str(rung_name)] = key_map
        out[signal] = signal_map
    return out

def _mean_std(values: np.ndarray) -> dict[str, Any]:
    """Summary block under the shared ``foldit.utils`` finite contract."""
    finite = _finite_values(values)
    if finite.size == 0:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "fraction_positive": None,
            "n": 0,
        }
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": _finite_std(finite),
        "fraction_positive": float((finite > 0).mean()),
        "n": int(finite.size),
    }

def _within_rho(plddt250: np.ndarray, target: np.ndarray) -> np.ndarray:
    out = np.full(plddt250.shape[0], np.nan, dtype=np.float64)
    for i in range(plddt250.shape[0]):
        value = spearman(plddt250[i], target[i])
        if np.isfinite(value):
            out[i] = value
    return out

def build_plddt_diagnostics(
    rungs: Mapping[str, Mapping[str, Any]],
    *,
    id_train_mask: np.ndarray,
    id_internal_val_mask: np.ndarray,
    reranking: Mapping[str, Any],
    out_dir: Path | str,
    deep_signals: (
        Mapping[str, Mapping[str, Mapping[tuple[str, str], float]]]
        | None
    ) = None,
) -> dict[str, Any]:
    """Assemble canonical pLDDT diagnostics JSON + slim reliability arrays."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rung_names = ("id", "near_ood", "denovo", "shuffled")
    metrics: dict[str, dict[str, Any]] = {}
    for name in rung_names:
        rung = rungs[name]
        if bool(rung.get("has_truth", True)):
            metrics[name] = _rung_metrics(
                np.asarray(rung["plddt_res"]),
                np.asarray(rung["plddt_prot"]),
                np.asarray(rung["valid"]),
                np.asarray(rung["true_res"]),
                np.asarray(rung["true_prot"]),
                np.asarray(rung["tm_mean"]),
            )
        else:
            metrics[name] = _truthless_rung_metrics(
                np.asarray(rung["plddt_res"]),
                np.asarray(rung["plddt_prot"]),
                np.asarray(rung["valid"]),
            )
    keys = {
        name: list(zip(
            [str(x) for x in rungs[name]["ids"]],
            [str(x) for x in rungs[name]["chains"]],
        ))
        for name in rung_names
    }
    id_rung = rungs["id"]
    train_mask = np.asarray(id_train_mask, dtype=bool)
    val_mask = np.asarray(id_internal_val_mask, dtype=bool)
    disjoint_mask = ~train_mask
    split_metrics = {
        "all": metrics["id"],
        "internal_val": (
            _subset_rung_metrics(id_rung, np.flatnonzero(val_mask))
            if val_mask.any() else {}),
        "plddt_train": (
            _subset_rung_metrics(id_rung, np.flatnonzero(train_mask))
            if train_mask.any() else {}),
    }
    plddt_map = {
        name: {
            (str(pid), str(chain)): 1.0 - float(prot)
            for (pid, chain), prot in zip(
                keys[name],
                np.asarray(rungs[name]["plddt_prot"], dtype=np.float64),
                strict=True,
            )
        }
        for name in rung_names
    }
    near_tm = np.asarray(rungs["near_ood"]["tm_mean"], dtype=np.float64)
    near_keys = keys["near_ood"]
    solved_keys = [
        key for key, tm in zip(near_keys, near_tm, strict=True)
        if np.isfinite(tm) and float(tm) >= _DIAG_SOLVED_TM]
    failed_keys = [
        key for key, tm in zip(near_keys, near_tm, strict=True)
        if np.isfinite(tm) and float(tm) < _DIAG_FAILED_TM]
    valid_solved_keys = [
        key for key, tm in zip(near_keys, near_tm, strict=True)
        if np.isfinite(tm) and float(tm) >= _UNSEEN_SOLVED_TM]
    den_tm_raw = rungs["denovo"].get("tm_mean")
    if den_tm_raw is None:
        den_tm = np.full(len(keys["denovo"]), np.nan, dtype=np.float64)
    else:
        den_tm = np.asarray(den_tm_raw, dtype=np.float64)
    denovo_solved_keys = [
        key for key, tm in zip(keys["denovo"], den_tm, strict=True)
        if np.isfinite(tm) and float(tm) >= _UNSEEN_SOLVED_TM]
    id_pair_specs = (
        ("ID_vs_NearOOD", "id", keys["id"], "near_ood", keys["near_ood"]),
        ("ID_vs_NearOOD_Solved", "id", keys["id"], "near_ood",
         solved_keys),
        ("ID_vs_NearOOD_Failed", "id", keys["id"], "near_ood",
         failed_keys),
        ("ID_vs_DeNovo", "id", keys["id"], "denovo", keys["denovo"]),
        ("ID_vs_Shuffled", "id", keys["id"], "shuffled",
         keys["shuffled"]),
        ("NearOOD_vs_DeNovo", "near_ood", keys["near_ood"], "denovo",
         keys["denovo"]),
        ("NearOOD_vs_Shuffled", "near_ood", keys["near_ood"], "shuffled",
         keys["shuffled"]),
        ("DeNovo_vs_Shuffled", "denovo", keys["denovo"], "shuffled",
         keys["shuffled"]),
    )
    valid_pair_specs = (
        ("valid_vs_denovo", "near_ood", keys["near_ood"], "denovo",
         keys["denovo"]),
        ("valid_solved_vs_denovo_solved", "near_ood", valid_solved_keys,
         "denovo", denovo_solved_keys),
        ("valid_vs_shuffled", "near_ood", keys["near_ood"], "shuffled",
         keys["shuffled"]),
    )
    plddt_id_pairs: dict[str, float] = {}
    plddt_id_ci: dict[str, dict[str, Any]] = {}
    for name, ref_name, ref_keys, other_name, other_keys in id_pair_specs:
        value, block = _auroc_with_ci(
            plddt_map[ref_name], ref_keys,
            plddt_map[other_name], other_keys)
        plddt_id_pairs[name] = value
        plddt_id_ci[name] = block
    plddt_valid_pairs: dict[str, float] = {}
    plddt_valid_ci: dict[str, dict[str, Any]] = {}
    for name, ref_name, ref_keys, other_name, other_keys in (
        valid_pair_specs
    ):
        value, block = _auroc_with_ci(
            plddt_map[ref_name], ref_keys,
            plddt_map[other_name], other_keys)
        plddt_valid_pairs[name] = value
        plddt_valid_ci[name] = block
    id_all_block: dict[str, Any] = {"plddt_sf1": plddt_id_pairs}
    valid_all_block: dict[str, Any] = {"plddt_sf1": plddt_valid_pairs}
    id_all_ci: dict[str, Any] = {"plddt_sf1": plddt_id_ci}
    valid_all_ci: dict[str, Any] = {"plddt_sf1": plddt_valid_ci}
    if deep_signals is not None:
        for signal in _DEEP_SIGNAL_KEYS:
            signal_block = deep_signals.get(signal) or {}
            id_values: dict[str, float] = {}
            id_ci: dict[str, dict[str, Any]] = {}
            for name, ref_name, ref_keys, other_name, other_keys in (
                id_pair_specs
            ):
                ref_map = signal_block.get(ref_name) or {}
                other_map = signal_block.get(other_name) or {}
                value, block = _auroc_with_ci(
                    ref_map, ref_keys, other_map, other_keys)
                id_values[name] = value
                id_ci[name] = block
            valid_values: dict[str, float] = {}
            valid_ci: dict[str, dict[str, Any]] = {}
            for name, ref_name, ref_keys, other_name, other_keys in (
                valid_pair_specs
            ):
                ref_map = signal_block.get(ref_name) or {}
                other_map = signal_block.get(other_name) or {}
                value, block = _auroc_with_ci(
                    ref_map, ref_keys, other_map, other_keys)
                valid_values[name] = value
                valid_ci[name] = block
            id_all_block[signal] = id_values
            valid_all_block[signal] = valid_values
            id_all_ci[signal] = id_ci
            valid_all_ci[signal] = valid_ci
    reliability_residue: dict[str, Any] = {}
    for name, label in (
        ("id", "ID Train"),
        ("near_ood", "ID Valid"),
        ("denovo", "OOD De Novo"),
    ):
        rung = rungs[name]
        if not bool(rung.get("has_truth", True)):
            continue
        block = _reliability_residue_bins(
            np.asarray(rung["plddt_res"]),
            np.asarray(rung["true_res"]),
            np.asarray(rung["valid"]),
            n_bins=10,
        )
        block["label"] = label
        block["signed_bias_res"] = metrics[name].get("signed_bias_res")
        block["ece_10bin_res"] = metrics[name].get("ece_10bin_res")
        reliability_residue[name] = block
    summary: dict[str, Any] = {
        "format": "foldit-plddt-diagnostics-summary-v3",
        "created_at": _utcnow(),
        "shift_ladder": {
            "rungs": {
                name: {
                    "n": len(keys[name]),
                    "has_truth": bool(rungs[name].get("has_truth", True)),
                    "sf1": metrics[name],
                }
                for name in rung_names
            },
            "reliability_residue_10bin": reliability_residue,
            "id_overlap_with_train_split": {
                "n_total": int(len(keys["id"])),
                "n_internal_val": int(val_mask.sum()),
                "n_plddt_train": int(train_mask.sum()),
                "n_disjoint": int(disjoint_mask.sum()),
                "sf1": split_metrics,
            },
            "ood_auroc": {
                "id_all": id_all_block,
                "valid_all": valid_all_block,
            },
            "ood_auroc_ci": {
                "id_all": id_all_ci,
                "valid_all": valid_all_ci,
            },
        },
        "reranking": {
            "within_protein_rank_correlations": dict(
                reranking.get("within_protein_rank_correlations") or {}),
            "single_model_reranking": dict(
                reranking.get("single_model_reranking") or {}),
        },
    }
    arrays = {
        "id_ids": np.asarray([str(x) for x in id_rung["ids"]]),
        "id_chains": np.asarray([str(x) for x in id_rung["chains"]]),
        "id_sf1_plddt_prot": np.asarray(
            id_rung["plddt_prot"], dtype=np.float32),
        "id_internal_val_mask": val_mask.astype(bool),
        "den_ids": np.asarray(
            [str(x) for x in rungs["denovo"]["ids"]]),
        "den_sf1_plddt_prot": np.asarray(
            rungs["denovo"]["plddt_prot"], dtype=np.float32),
    }
    _write_json(out_dir / "summary.json", summary)
    np.savez_compressed(
        out_dir / "shift_ladder_plddt_arrays.npz", **arrays)
    return summary

def _evaluate_plddt_rung(
    cfg: Any,
    model_00: nn.Module,
    head: nn.Module,
    *,
    name: str,
    archive_path: Path,
    cache_dir: Path,
    pool: str,
    seq_by_key: Mapping[tuple[str, str], str],
    has_truth: bool,
    device: torch.device,
) -> dict[str, Any]:
    from .cache import open_cache_reader, sequence_checksum
    from .flow import zero_com

    with np.load(archive_path, allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid_raw = np.asarray(data["valid"], dtype=np.float32)
        lengths = [int(x) for x in data["lengths"]]
        ids = [str(x) for x in data["ids"]]
        chains = [str(x) for x in data["chains"]]
        lddt = (
            np.asarray(data["lddt_hard"], dtype=np.float32)
            if has_truth and "lddt_hard" in data.files else None)
        tm_arr = (
            np.asarray(data["tm_vs_true"], dtype=np.float32)
            if has_truth and "tm_vs_true" in data.files else None)
    seqs: list[str] = []
    for pid, chain, length in zip(ids, chains, lengths, strict=True):
        seq = seq_by_key.get((pid, chain))
        if seq is None:
            raise KeyError(f"{name}: missing sequence for {pid} {chain}")
        if len(seq) != length:
            raise ValueError(
                f"{name}: seq length {len(seq)} != {length} for {pid}")
        seqs.append(seq)
    reader = open_cache_reader(str(cache_dir), pool, drop_pages=False)
    n, k, lmax = coords.shape[0], coords.shape[1], coords.shape[2]
    plddt_res = np.zeros((n, lmax), dtype=np.float32)
    plddt_prot = np.zeros(n, dtype=np.float32)
    true_res = np.zeros((n, lmax), dtype=np.float32)
    true_prot = np.zeros(n, dtype=np.float32)
    tm_mean = np.zeros(n, dtype=np.float32)
    valid_eff = np.zeros((n, lmax), dtype=np.float32)
    use_amp = device.type == "cuda" and bool(cfg.training.amp)
    centers = plddt_bin_centers(
        N_PLDDT_BINS, device=device, dtype=torch.float32)
    scale = float(cfg.data.coord_scale)
    for i in range(n):
        length = lengths[i]
        v_pad = valid_raw[i, :length] > 0
        if has_truth and lddt is not None:
            tr = np.nanmean(lddt[i], axis=0)[:length]
            v_eff = v_pad & np.isfinite(tr)
            true_res[i, :length] = np.where(v_eff, tr, 0.0)
        else:
            v_eff = v_pad
        valid_eff[i, :length] = v_eff.astype(np.float32)
        rows = np.asarray(
            reader.rows(sequence_checksum(seqs[i])),
            copy=True).astype(np.uint16)
        esm_t = torch.from_numpy(rows).view(torch.bfloat16).to(
            device)[None]
        valid_1 = torch.from_numpy(
            v_pad.astype(np.float32))[None].to(device)
        with torch.no_grad():
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                tokens_1 = model_00.encode_sequence(esm_t, valid_1)
            coords_b = torch.from_numpy(
                coords[i, :, :length, :].astype(np.float32)).to(
                device).float()
            valid_b = valid_1.expand(k, length)
            tokens_b = tokens_1.expand(k, length, tokens_1.shape[-1])
            x1 = zero_com(coords_b, valid_b) / scale
            t_ones = torch.ones(k, device=device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                _out, lat = model_00(
                    tokens_b, x1, t_ones, valid_b, return_latents=True)
            logits = head(lat["flow"].float(), valid_b)
            p_draw = expected_plddt(logits, centers)
            p_mean = p_draw.mean(dim=0).cpu().numpy()
        plddt_res[i, :length] = p_mean
        plddt_prot[i] = (
            float(p_mean[v_eff].mean()) if v_eff.any() else float("nan"))
        if has_truth and tm_arr is not None:
            true_prot[i] = (
                float(true_res[i, :length][v_eff].mean())
                if v_eff.any() else float("nan"))
            tm_mean[i] = float(np.asarray(tm_arr[i]).mean())
        if (i + 1) % 50 == 0 or i == 0:
            print(f"[PLDDT:diagnostics] {name} {i + 1}/{n}", flush=True)
    return {
        "ids": ids,
        "chains": chains,
        "lengths": lengths,
        "valid": valid_eff,
        "plddt_res": plddt_res,
        "plddt_prot": plddt_prot,
        "has_truth": bool(has_truth),
        "true_res": true_res,
        "true_prot": true_prot,
        "tm_mean": tm_mean,
    }

def _reranking_diagnostics(
    *,
    eval_npz: Path,
    single_eval_npz: Path,
    archives_dir: Path,
    single_samples: Path,
) -> dict[str, Any]:
    with np.load(eval_npz, allow_pickle=False) as data:
        de_sf1_250 = np.asarray(data["sf1_plddt250"], dtype=np.float64)
        de_valid = np.asarray(data["valid"], dtype=bool)
        de_lengths = [int(x) for x in data["lengths"]]
    with np.load(single_eval_npz, allow_pickle=False) as data:
        sm_sf1_250 = np.asarray(data["sf1_plddt250"], dtype=np.float64)
        sm_valid = np.asarray(data["valid"], dtype=bool)
    tm_models: list[np.ndarray] = []
    lddt_models: list[np.ndarray] = []
    for path in sorted(archives_dir.glob("model_*/samples.npz")):
        with np.load(path, allow_pickle=False) as data:
            tm_models.append(
                np.asarray(data["tm_vs_true"], dtype=np.float64))
            lddt_models.append(
                np.asarray(data["lddt_hard"], dtype=np.float32))
    tm_stack = np.stack(tm_models, axis=0)
    lddt_stack = np.stack(lddt_models, axis=0)
    m_count, n_prot, k_draws = tm_stack.shape
    n_draws = m_count * k_draws
    de_tm250 = tm_stack.transpose(1, 0, 2).reshape(n_prot, n_draws)
    de_lddt250 = lddt_stack.transpose(1, 0, 2, 3).reshape(
        n_prot, n_draws, lddt_stack.shape[-1])
    de_lddt_mean_draw = np.zeros((n_prot, n_draws), dtype=np.float64)
    for i in range(n_prot):
        v = de_valid[i, :de_lengths[i]]
        de_lddt_mean_draw[i] = (
            de_lddt250[i, :, :de_lengths[i]][:, v].mean(axis=1))
    with np.load(single_samples, allow_pickle=False) as data:
        sm_tm250 = np.asarray(data["tm_vs_true"], dtype=np.float64)
        sm_lddt250 = np.asarray(data["lddt_hard"], dtype=np.float32)
        sm_medoid = np.asarray(data["medoid"], dtype=np.int64)
        sm_lengths = [int(x) for x in data["lengths"]]
    sm_lddt_mean_draw = np.zeros_like(sm_tm250)
    sm_lddt_medoid = np.zeros(n_prot, dtype=np.float64)
    for i in range(n_prot):
        v = sm_valid[i, :sm_lengths[i]]
        sm_lddt_mean_draw[i] = (
            sm_lddt250[i, :, :sm_lengths[i]][:, v].mean(axis=1))
        sm_lddt_medoid[i] = float(
            sm_lddt250[i, int(sm_medoid[i]), :sm_lengths[i]][v].mean())
    own = de_sf1_250[:, :k_draws]
    other = de_sf1_250[:, k_draws:]
    sm_rho_tm = _within_rho(sm_sf1_250, sm_tm250)
    sm_rho_lddt = _within_rho(sm_sf1_250, sm_lddt_mean_draw)
    de_rho_tm = _within_rho(de_sf1_250, de_tm250)
    de_rho_lddt = _within_rho(de_sf1_250, de_lddt_mean_draw)
    de_own_rho_tm = _within_rho(own, de_tm250[:, :k_draws])
    de_own_rho_lddt = _within_rho(own, de_lddt_mean_draw[:, :k_draws])
    de_other_rho_tm = _within_rho(other, de_tm250[:, k_draws:])
    de_other_rho_lddt = _within_rho(other, de_lddt_mean_draw[:, k_draws:])
    single_summary = _read_json(
        single_eval_npz.parent / "plddt_eval_summary.json")
    deep_summary = _read_json(
        eval_npz.parent / "plddt_eval_summary.json")
    single_block = single_summary["reranking"]["sf1"]
    deep_block = deep_summary["reranking"]["sf1"]
    rho_comparison = {
        "sf1": {
            "single_model_k250": {
                "rho_tm": _mean_std(sm_rho_tm),
                "rho_hard_lddt": _mean_std(sm_rho_lddt),
                "summary_rank_rho_tm": single_block.get(
                    "rank_rho_tm_mean"),
                "summary_rank_rho_lddt": single_block.get(
                    "rank_rho_lddt_mean"),
            },
            "deep_ensemble_250": {
                "rho_tm": _mean_std(de_rho_tm),
                "rho_hard_lddt": _mean_std(de_rho_lddt),
                "summary_rank_rho_tm": deep_block.get(
                    "rank_rho_tm_mean"),
                "summary_rank_rho_lddt": deep_block.get(
                    "rank_rho_lddt_mean"),
            },
            "deep_model00_25": {
                "rho_tm": _mean_std(de_own_rho_tm),
                "rho_hard_lddt": _mean_std(de_own_rho_lddt),
            },
            "deep_model01_09_225": {
                "rho_tm": _mean_std(de_other_rho_tm),
                "rho_hard_lddt": _mean_std(de_other_rho_lddt),
            },
        }
    }
    own25_idx = np.argmax(sm_sf1_250[:, :k_draws], axis=1)
    single_rerank = {
        "sf1": {
            "tm_mean": float(sm_tm250.mean()),
            "tm_medoid": float(
                sm_tm250[np.arange(n_prot), sm_medoid].mean()),
            "tm_reranked": float(single_block["tm_reranked_mean"]),
            "tm_reranked_model00_only25": float(
                sm_tm250[np.arange(n_prot), own25_idx].mean()),
            "tm_oracle_250": float(sm_tm250.max(axis=1).mean()),
            "hard_lddt_mean": float(sm_lddt_mean_draw.mean()),
            "hard_lddt_medoid": float(sm_lddt_medoid.mean()),
            "hard_lddt_reranked": float(
                single_block["hard_lddt_reranked_mean"]),
            "hard_lddt_oracle_250": float(
                sm_lddt_mean_draw.max(axis=1).mean()),
            "rank_rho_tm_mean": float(
                single_block["rank_rho_tm_mean"]),
            "rank_rho_lddt_mean": float(
                single_block["rank_rho_lddt_mean"]),
        }
    }
    return {
        "within_protein_rank_correlations": rho_comparison,
        "single_model_reranking": single_rerank,
    }

def _resolve_id_rung_paths(shift: Path) -> tuple[Path, Path]:
    """Locate the ID subset manifest and ``id_train_*`` archive."""
    manifest = shift / "shift_manifest.json"
    id_size: int | None = None
    if manifest.is_file():
        try:
            params = _read_json(manifest).get("params") or {}
            value = params.get("id_size")
            if value is not None:
                id_size = int(value)
        except (OSError, ValueError, TypeError):
            id_size = None
    if id_size is not None:
        subset = shift / f"id_subset_{id_size}.json"
        archive = shift / f"id_train_{id_size}" / "model_00" / "samples.npz"
        if subset.is_file() and archive.is_file():
            return subset, archive
    subsets = sorted(shift.glob("id_subset_*.json"))
    if subsets:
        subset = subsets[-1]
        suffix = subset.stem.rsplit("_", 1)[-1]
        archive = shift / f"id_train_{suffix}" / "model_00" / "samples.npz"
        return subset, archive
    return (
        shift / "id_subset_134.json",
        shift / "id_train_134" / "model_00" / "samples.npz",
    )


def run_plddt_diagnostics(
    cfg: Any,
    *,
    checkpoint_path: Path | str,
    head_dir: Path | str,
    head_checkpoint: Path | str | None = None,
    shift_dir: Path | str,
    eval_dir: Path | str,
    single_eval_dir: Path | str,
    archives_dir: Path | str,
    single_samples: Path | str,
    train_manifest: Path | str | None = None,
    out_dir: Path | str,
    split: str = "valid",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute and write canonical shift-ladder pLDDT diagnostics."""
    from .cache import cache_pool_name
    from .evaluate import load_model_from_checkpoint

    shift = Path(shift_dir)
    if train_manifest is None:
        train_manifest = Path(head_dir) / "train_manifest.json"
    eval_dir = Path(eval_dir)
    single_eval_dir = Path(single_eval_dir)
    archives_dir = Path(archives_dir)
    out_dir = Path(out_dir)
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    head, _ = load_plddt_head(
        head_dir, device, checkpoint=head_checkpoint)
    model_00 = load_model_from_checkpoint(
        cfg, str(checkpoint_path), device)
    model_00.eval()
    id_subset_path, id_archive_path = _resolve_id_rung_paths(shift)
    id_records = _read_json(id_subset_path)["records"]
    id_seq = {
        (str(r["file"]), str(r["chain"])): str(r["seq"])
        for r in id_records}
    rungs: dict[str, dict[str, Any]] = {}
    rungs["id"] = _evaluate_plddt_rung(
        cfg, model_00, head, name="id",
        archive_path=id_archive_path,
        cache_dir=Path(cfg.cache.dir), pool=cache_pool_name(cfg, "train"),
        seq_by_key=id_seq, has_truth=True, device=device)
    den_records = _read_json(shift / "denovo_manifest.json")["records"]
    den_seq = {
        (str(r["pdb_id"]), str(r["chain"])): str(r["sequence"])
        for r in den_records}
    rungs["denovo"] = _evaluate_plddt_rung(
        cfg, model_00, head, name="denovo",
        archive_path=shift / "denovo_far_ood" / "model_00" / "samples.npz",
        cache_dir=shift / "denovo_esm_cache",
        pool="denovo_mono_L30-128_mf0.1",
        seq_by_key=den_seq, has_truth=True, device=device)
    shuf_records = _read_json(shift / "shuffled_50.json")["records"]
    shuf_seq = {
        (str(r["id"]), str(r["chain"])): str(r["shuffled_seq"])
        for r in shuf_records}
    rungs["shuffled"] = _evaluate_plddt_rung(
        cfg, model_00, head, name="shuffled",
        archive_path=(
            shift / "shuffled_controls" / "model_00" / "samples.npz"),
        cache_dir=shift / "shuffled_esm_cache",
        pool="shuffled_mono_L30-128_mf0.1",
        seq_by_key=shuf_seq, has_truth=False, device=device)
    eval_npz = eval_dir / f"plddt_{split}.npz"
    with np.load(eval_npz, allow_pickle=False) as data:
        near_valid = np.asarray(data["valid"], dtype=np.float32)
        near_true_res = np.asarray(
            data["hard_lddt_res_k25"], dtype=np.float32)
        valid_eff = near_valid * np.isfinite(near_true_res)
        rungs["near_ood"] = {
            "ids": [str(x) for x in data["ids"]],
            "chains": [str(x) for x in data["chains"]],
            "lengths": [int(x) for x in data["lengths"]],
            "valid": valid_eff,
            "plddt_res": np.asarray(
                data["sf1_plddt_res_k25"], dtype=np.float32),
            "plddt_prot": np.asarray(
                data["sf1_plddt_prot_k25"], dtype=np.float32),
            "has_truth": True,
            "true_res": near_true_res,
            "true_prot": np.asarray(
                data["hard_lddt_prot_k25"], dtype=np.float32),
            "tm_mean": np.asarray(data["tm_k25"], dtype=np.float32),
        }
    manifest = _read_json(train_manifest)
    splits = manifest.get("splits") or {}
    train_keys = {
        (str(r["file"]), str(r["chain"]))
        for r in splits.get("plddt_train", [])}
    held_keys = {
        (str(r["file"]), str(r["chain"]))
        for r in splits.get("id_diag", [])}
    id_keys_list = list(zip(
        [str(x) for x in rungs["id"]["ids"]],
        [str(x) for x in rungs["id"]["chains"]]))
    id_internal_val_mask = np.array(
        [key in held_keys for key in id_keys_list], dtype=bool)
    id_train_mask = np.array(
        [key in train_keys for key in id_keys_list], dtype=bool)
    reranking = _reranking_diagnostics(
        eval_npz=eval_npz,
        single_eval_npz=single_eval_dir / f"plddt_{split}.npz",
        archives_dir=archives_dir,
        single_samples=Path(single_samples),
    )
    return build_plddt_diagnostics(
        rungs,
        id_train_mask=id_train_mask,
        id_internal_val_mask=id_internal_val_mask,
        reranking=reranking,
        out_dir=out_dir,
        deep_signals=_load_shift_deep_signals(shift),
    )
