"""Ensemble uncertainty analysis, reports, and comparison CLI.

Run ``--checkpoints`` to evaluate several trained checkpoints and compare
their sample sets, ``--archives`` to compare existing ``samples.npz`` files,
or ``--manifest`` to consume a completed ``foldit.train_ensemble`` run.
``--manifest`` may also accompany ``--archives``/``--checkpoints`` to attach
member metadata (seeds, checkpoint steps) to the ensemble report.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import (
    calculate_tm_score,
    kabsch_align,
    pairwise_tm,
    per_residue_lddt_hard,
)
from .schema import (
    load_samples_archive,
    off_diagonal_upper_mean,
    read_summary_json,
)
from .uncertainty import decompose_uncertainty

ChainKey = tuple[str, str]
Prediction = tuple[np.ndarray, np.ndarray | None, np.ndarray]


def load_predictions(path: Path | str) -> dict[ChainKey, Prediction]:
    """Load per-chain masks, optional reference coords, and sample draws."""
    path = Path(path)
    archive = load_samples_archive(path)
    xyz = archive["coords"]
    valid = archive["valid"]
    true = archive["true"]
    ids = archive["ids"]
    chains = archive["chains"]
    keys = list(zip(ids, chains, strict=True))
    if not keys or len(set(keys)) != len(keys) or len(keys) != len(xyz):
        raise ValueError(f"Missing or duplicate chain IDs in {path}")
    out: dict[ChainKey, Prediction] = {}
    for i, key in enumerate(keys):
        mask = valid[i]
        ref = None
        if true is not None:
            candidate = np.asarray(true[i], dtype=np.float32)
            if np.isfinite(candidate[mask]).any():
                ref = candidate[mask]
        out[key] = (np.flatnonzero(mask), ref, xyz[i][:, mask])
    return out


def _validate_shapes(
    key: ChainKey,
    paths: Sequence[Path],
    draws: Sequence[np.ndarray],
) -> None:
    """Ensure every archive has the same ``(K, L)`` sample shape for ``key``."""
    expected = draws[0].shape
    for path, samples in zip(paths[1:], draws[1:], strict=True):
        if samples.shape != expected:
            raise ValueError(
                f"Shape mismatch for archive {path} chain {key[1]!r} "
                f"({key[0]}): expected (K={expected[0]}, "
                f"L={expected[1]}) from {paths[0]}, got "
                f"(K={samples.shape[0]}, L={samples.shape[1]})"
            )


_AGGREGATE_FIELDS = (
    "aleatoric_global_plugin",
    "aleatoric_global_unbiased",
    "epistemic_global_plugin",
    "epistemic_global_unbiased",
    "total_global_plugin",
    "total_global_unbiased",
    "aleatoric_local_plugin",
    "aleatoric_local_unbiased",
    "epistemic_local_plugin",
    "epistemic_local_unbiased",
    "total_local_plugin",
    "total_local_unbiased",
    "epistemic_fraction_global_plugin_pct",
    "epistemic_fraction_global_unbiased_pct",
)


def _nanmean(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def _decomposition_record(
    scores: Mapping[str, np.ndarray]
) -> dict[str, float]:
    """Reduce a decomposition dict to canonical scalar report values."""
    within = off_diagonal_upper_mean(scores["within"])
    between = off_diagonal_upper_mean(scores["between"])
    total = off_diagonal_upper_mean(scores["total"])
    within_u = off_diagonal_upper_mean(scores["within_unbiased"])
    between_u = off_diagonal_upper_mean(scores["between_unbiased"])
    total_u = off_diagonal_upper_mean(scores["total_unbiased"])
    lw = _nanmean(scores["local_within"])
    lb = _nanmean(scores["local_between"])
    lt = _nanmean(scores["local_total"])
    lwu = _nanmean(scores["local_within_unbiased"])
    lbu = _nanmean(scores["local_between_unbiased"])
    ltu = _nanmean(scores["local_total_unbiased"])

    def frac(epi: float, tot: float) -> float:
        if np.isfinite(epi) and np.isfinite(tot) and tot > 0:
            return 100.0 * epi / tot
        return float("nan")

    counts = np.asarray(scores["neighbor_count"], dtype=np.float64)
    counts = counts[np.isfinite(counts)]
    record = {
        "aleatoric_global_plugin": within,
        "aleatoric_global_unbiased": within_u,
        "epistemic_global_plugin": between,
        "epistemic_global_unbiased": between_u,
        "total_global_plugin": total,
        "total_global_unbiased": total_u,
        "aleatoric_local_plugin": lw,
        "aleatoric_local_unbiased": lwu,
        "epistemic_local_plugin": lb,
        "epistemic_local_unbiased": lbu,
        "total_local_plugin": lt,
        "total_local_unbiased": ltu,
        "epistemic_fraction_global_plugin_pct": frac(between, total),
        "epistemic_fraction_global_unbiased_pct": frac(between_u, total_u),
        "neighbor_count_min": float(counts.min()) if counts.size else float("nan"),
        "neighbor_count_median": (
            float(np.median(counts)) if counts.size else float("nan")),
        "neighbor_count_max": float(counts.max()) if counts.size else float("nan"),
    }
    return record


def _ground_truth_record(
    archives: Sequence[Mapping[str, Any]], rows: Sequence[int]
) -> dict[str, float]:
    """Pool median-model accuracy metrics for one protein (GT required)."""
    first = archives[0]
    row0 = rows[0]
    valid = first["valid"][row0]
    if not valid.any():
        return {}
    true = first["true"][row0]
    t_valid = true[valid]
    tms_all: list[np.ndarray] = []
    tm_medoid: list[float] = []
    tm_mirror: list[float] = []
    hard_list: list[np.ndarray] = []
    smooth_med: list[float] = []
    rmsf_means: list[float] = []
    flips = 0
    draws_count = 0
    for archive, row in zip(archives, rows, strict=True):
        coords = archive["coords"][row]
        draws = coords[:, valid]
        medoid = int(archive["medoid"][row])
        tm_arr = archive["tm_vs_true"]
        if tm_arr is None:
            tm_i = np.array([
                calculate_tm_score(kabsch_align(t_valid, draws[k]), t_valid)
                for k in range(draws.shape[0])
            ], dtype=np.float64)
        else:
            tm_i = np.asarray(tm_arr[row], dtype=np.float64)
        tms_all.append(tm_i)
        tm_medoid.append(float(tm_i[medoid]))
        for k in range(draws.shape[0]):
            draw = draws[k]
            positive = float(tm_i[k])
            negative = calculate_tm_score(
                kabsch_align(t_valid, -draw), t_valid)
            tm_mirror.append(max(positive, negative))
            flips += int(negative > positive)
            draws_count += 1
        hard = archive["lddt_hard"]
        if hard is None:
            hard_i = per_residue_lddt_hard(
                coords, true, valid).astype(np.float64)
            hard_i = np.where(np.isfinite(hard_i), hard_i, 0.0)
        else:
            hard_i = np.asarray(hard[row], dtype=np.float64)
        hard_list.append(hard_i)
        smooth = archive["lddt_smooth"]
        if smooth is not None:
            smooth_med.append(
                float(np.asarray(smooth[row][medoid])[valid].mean()))
        rmsf = archive["rmsf"]
        if rmsf is not None:
            rmsf_means.append(float(np.asarray(rmsf[row])[valid].mean()))
    flat_tm = np.concatenate(tms_all)
    hard_stack = np.stack(hard_list)
    record = {
        "tm_mean": float(flat_tm.mean()),
        "tm_oracle": float(flat_tm.max()),
        "tm_medoid": float(np.mean(tm_medoid)),
        "tm_mirror_inv_mean": float(np.mean(tm_mirror)),
        "mirror_flip_pct": 100.0 * flips / max(draws_count, 1),
        "lddt_ca_hard_mean": float(hard_stack[:, :, valid].mean()),
        "lddt_ca_hard_medoid": float(np.mean([
            hard_list[m][int(archives[m]["medoid"][rows[m]])][valid].mean()
            for m in range(len(archives))
        ])),
    }
    if smooth_med:
        record["lddt_ca_smooth_medoid"] = float(np.mean(smooth_med))
    if rmsf_means:
        record["rmsf_mean_angstrom"] = float(np.mean(rmsf_means))
    return record


def _consensus_record(
    archives: Sequence[Mapping[str, Any]], rows: Sequence[int]
) -> dict[str, float] | None:
    """Single-member medoid TM vs pairwise-TM ensemble medoid TM."""
    first = archives[0]
    row0 = rows[0]
    if first["true"] is None:
        return None
    valid = first["valid"][row0]
    if not valid.any():
        return None
    true = first["true"][row0]
    t_valid = true[valid]
    candidates: list[np.ndarray] = []
    member_tm: list[float] = []
    member_mirror: list[float] = []
    member_hard: list[float] = []
    for archive, row in zip(archives, rows, strict=True):
        medoid = int(archive["medoid"][row])
        draw = archive["coords"][row][medoid][valid]
        candidates.append(draw)
        positive = calculate_tm_score(kabsch_align(t_valid, draw), t_valid)
        negative = calculate_tm_score(
            kabsch_align(t_valid, -draw), t_valid)
        member_tm.append(positive)
        member_mirror.append(max(positive, negative))
        hard = archive["lddt_hard"]
        if hard is not None:
            member_hard.append(
                float(np.asarray(hard[row][medoid])[valid].mean()))
        else:
            member_hard.append(float(per_residue_lddt_hard(
                draw, t_valid, np.ones(draw.shape[0])).mean()))
    tm_mat = pairwise_tm(candidates)
    best = int(np.argmax(tm_mat.sum(axis=1)))
    ens_draw = candidates[best]
    ens_positive = calculate_tm_score(
        kabsch_align(t_valid, ens_draw), t_valid)
    ens_negative = calculate_tm_score(
        kabsch_align(t_valid, -ens_draw), t_valid)
    hard_best = archives[best]["lddt_hard"]
    if hard_best is not None:
        ens_hard = float(np.asarray(
            hard_best[rows[best]][int(archives[best]["medoid"][
                rows[best]])])[valid].mean())
    else:
        ens_hard = float(per_residue_lddt_hard(
            ens_draw, t_valid, np.ones(ens_draw.shape[0])).mean())
    return {
        "member_tm_mean": float(np.mean(member_tm)),
        "member_tm_medoid_mean": float(np.mean(member_tm)),
        "ensemble_medoid_tm_mean": float(ens_positive),
        "member_tm_mirror_inv_mean": float(np.mean(member_mirror)),
        "ensemble_medoid_tm_mirror_inv_mean": float(
            max(ens_positive, ens_negative)),
        "member_lddt_ca_hard_mean": float(np.mean(member_hard)),
        "ensemble_medoid_lddt_ca_hard_mean": ens_hard,
    }


def _best_step_from_csv(member_dir: Path) -> int | None:
    csv_path = member_dir / "val_metrics.csv"
    if not csv_path.exists():
        return None
    best_step: int | None = None
    best_tm = -np.inf
    try:
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                raw_tm = row.get("val_tm")
                if raw_tm is None:
                    continue
                value = float(raw_tm)
                if not np.isfinite(value):
                    continue
                if value > best_tm:
                    best_tm = value
                    raw_step = row.get("step")
                    best_step = (
                        int(float(raw_step)) if raw_step is not None else None)
    except (OSError, ValueError):
        return None
    return best_step


def read_manifest_members(
    manifest_path: Path | str
) -> list[dict[str, Any]]:
    """Read manifest member entries with the manifest directory attached."""
    manifest_path = Path(manifest_path)
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    members = manifest.get("members") or []
    out: list[dict[str, Any]] = []
    for member in members:
        entry = dict(member)
        entry.setdefault("root", str(manifest_path.parent))
        out.append(entry)
    return out


def _member_record(
    path: Path,
    index: int,
    manifest_meta: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    record: dict[str, Any] = {"name": f"model_{index:02d}"}
    summary_path = path.parent / "summary.json"
    if summary_path.exists():
        record.update(read_summary_json(summary_path))
    if manifest_meta and index < len(manifest_meta):
        meta = manifest_meta[index]
        if meta.get("seed") is not None:
            record["seed"] = meta.get("seed")
        if meta.get("dir"):
            record["member_dir"] = str(meta.get("dir"))
        step = meta.get("step")
        if step is None and meta.get("dir") and meta.get("root"):
            step = _best_step_from_csv(
                Path(str(meta["root"])) / str(meta["dir"]))
        if step is not None:
            record["step"] = step
    return record


def _select_plot_indices(
    records: Sequence[Mapping[str, Any]], plots: int
) -> list[int]:
    n = len(records)
    if plots <= 0 or n == 0:
        return []
    if plots >= n:
        return list(range(n))

    from .visualize import select_indices

    chosen: list[int] = []
    per_group = max(1, int(plots) // 3)

    def add_by_key(key: str, largest: bool, count: int) -> None:
        values = np.array([
            float(record.get(key, np.nan)) for record in records
        ], dtype=np.float64)
        finite = np.isfinite(values)
        if not finite.any():
            return
        masked = np.where(
            finite, values, -np.inf if largest else np.inf)
        order = (
            np.argsort(-masked) if largest else np.argsort(masked)
        )
        added = 0
        for idx in order:
            idx_int = int(idx)
            if idx_int in chosen:
                continue
            chosen.append(idx_int)
            added += 1
            if added >= count:
                break

    add_by_key("epistemic_global_unbiased", True, per_group)
    add_by_key("aleatoric_global_unbiased", True, per_group)
    add_by_key("total_global_unbiased", False, per_group)
    for idx in select_indices(n, plots):
        if len(chosen) >= plots:
            break
        if idx not in chosen:
            chosen.append(int(idx))
    for idx in range(n):
        if len(chosen) >= plots:
            break
        if idx not in chosen:
            chosen.append(idx)
    return chosen[:plots]


def _json_default(value: Any):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON")


def analyze(
    paths: Sequence[Path | str],
    out: Path | str,
    cutoff: float = 15.0,
    plots: int = 3,
    *,
    report_only: bool = False,
    plotly_js: str = "directory",
    manifest_meta: Sequence[Mapping[str, Any]] | None = None,
    split: str = "valid",
    include_full_tables: bool = False,
) -> Path:
    """Compare archives and write per-chain and ensemble-level reports."""
    path_list = [Path(path) for path in paths]
    archives = [
        load_samples_archive(path, cutoff=cutoff, compute_lddt_hard=True)
        for path in path_list
    ]
    models = [load_predictions(path) for path in path_list]
    if any(model.keys() != models[0].keys() for model in models):
        raise ValueError("Chain IDs differ across models")
    row_lookup = [
        {
            (str(ident), str(chain)): row
            for row, (ident, chain) in enumerate(
                zip(archive["ids"], archive["chains"], strict=True))
        }
        for archive in archives
    ]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    proteins_dir = out / "proteins"
    has_gt = all(archive["true"] is not None for archive in archives)
    if any(a["true"] is not None for a in archives) and not has_gt:
        raise ValueError(
            "Some archives have reference coordinates and others do not")
    n_models = len(path_list)
    K = int(archives[0]["coords"].shape[1])
    keys = list(models[0].keys())
    source_root = path_list[0].parent.parent
    per_protein: list[dict[str, Any]] = []
    consensus_rows: list[dict[str, float]] = []
    payloads: dict[int, dict[str, Any]] = {}
    for i, key in enumerate(keys):
        per_model = [model[key] for model in models]
        draws = [samples for _, _, samples in per_model]
        _validate_shapes(key, path_list, draws)
        indices, reference, _ = per_model[0]
        for path, (idx, ref, _) in zip(path_list, per_model, strict=True):
            if not np.array_equal(indices, idx):
                raise ValueError(
                    f"Different masks or reference crops for {key} in {path}"
                )
            if (reference is None) != (ref is None):
                raise ValueError(
                    f"Different reference availability for {key} in {path}")
            if reference is not None and not np.array_equal(
                reference, ref, equal_nan=True
            ):
                raise ValueError(
                    f"Different masks or reference crops for {key} in {path}"
                )
        source_npz = source_root / f"protein_{i:04d}.npz"
        out_npz = out / f"protein_{i:04d}.npz"
        scores = None
        if report_only:
            reuse = (
                source_npz if source_npz.is_file()
                else (out_npz if out_npz.is_file() else None)
            )
            if reuse is not None:
                with np.load(reuse) as data:
                    skip = {
                        "file_id", "chain", "residue_index", "cutoff",
                        "example",
                    }
                    loaded_scores = {
                        name: np.asarray(data[name])
                        for name in data.files if name not in skip
                    }
                if "within_unbiased" in loaded_scores:
                    scores = loaded_scores
        if scores is None:
            scores = decompose_uncertainty(np.stack(draws), cutoff)
        if not report_only:
            np.savez_compressed(
                out_npz,
                file_id=key[0],
                chain=key[1],
                residue_index=indices,
                cutoff=cutoff,
                example=draws[0][0],
                **scores,
            )
        record: dict[str, Any] = {
            "index": i,
            "id": key[0],
            "chain": key[1],
            "length": int(len(indices)),
        }
        record.update(_decomposition_record(scores))
        rows = [lookup[key] for lookup in row_lookup]
        if has_gt:
            record.update(_ground_truth_record(archives, rows))
            consensus = _consensus_record(archives, rows)
            if consensus is not None:
                consensus_rows.append(consensus)
        member_medoids = np.stack([
            draws[model_idx][
                int(archives[model_idx]["medoid"][rows[model_idx]])]
            for model_idx in range(n_models)
        ])
        per_protein.append(record)
        payloads[i] = {
            "xyz": draws[0][0],
            "indices": indices,
            "scores": scores,
            "record": record,
            "key": key,
            "member_medoids": member_medoids,
            "true_coords": reference,
        }

    selected = _select_plot_indices(per_protein, int(plots))
    links: dict[int, str] = {}
    if selected:
        from .visualize import write_uncertainty_html

        for i in selected:
            payload = payloads[i]
            record = payload["record"]
            name = f"protein_{i:04d}_uncertainty.html"
            identity = (
                f"{Path(str(record['id'])).stem} · Chain "
                f"{record['chain']} (L = {int(record['length'])})"
            )
            selected_draws = np.stack([
                model[payload["key"]][2] for model in models
            ]).reshape(-1, len(payload["indices"]), 3)
            member_medoids = payload["member_medoids"]
            pair_tm = pairwise_tm(member_medoids)
            ens_medoid_index = int(np.argmax(pair_tm.sum(axis=1)))
            write_uncertainty_html(
                proteins_dir / name,
                member_medoids[ens_medoid_index],
                payload["indices"],
                payload["scores"],
                title=identity,
                subtitle=(
                    f"Ensemble UQ · M={n_models}, K={K} · "
                    "Unbiased estimator"
                ),
                estimator="auto",
                metrics=record,
                cutoff=cutoff,
                member_medoids=member_medoids,
                all_draws=selected_draws,
                ens_medoid_index=ens_medoid_index,
                true_coords=payload.get("true_coords"),
                plotly_js=plotly_js,
                js_dir=out,
                js_depth=1,
                back_link=(
                    "../ensemble_report.html",
                    "Back to ensemble report"),
            )
            links[i] = f"proteins/{name}"

    aggregates: dict[str, dict[str, float | None]] = {}
    for field in (
        *_AGGREGATE_FIELDS,
        "neighbor_count_min",
        "neighbor_count_median",
        "neighbor_count_max",
    ):
        values = np.array([
            float(record.get(field, np.nan)) for record in per_protein
        ], dtype=np.float64)
        finite = values[np.isfinite(values)]
        aggregates[field] = {
            "mean": float(finite.mean()) if finite.size else None,
            "std": (
                float(finite.std(ddof=1)) if finite.size > 1
                else (0.0 if finite.size else None)
            ),
        }
    consensus_summary = None
    if consensus_rows:
        consensus_summary = {}
        for key in consensus_rows[0]:
            values = np.array(
                [row[key] for row in consensus_rows], dtype=np.float64)
            finite = values[np.isfinite(values)]
            consensus_summary[key] = (
                float(finite.mean()) if finite.size else None)
        consensus_summary["n_proteins"] = len(consensus_rows)

    metadata_source: dict[str, Any] = {}
    summary_path = path_list[0].parent / "summary.json"
    if summary_path.exists():
        metadata_source = read_summary_json(summary_path)
    member_records = [
        _member_record(path, j, manifest_meta)
        for j, path in enumerate(path_list)
    ]
    for j, archive in enumerate(archives):
        hard = archive.get("lddt_hard")
        if hard is None:
            continue
        values = []
        for row in range(len(archive["ids"])):
            valid = np.asarray(archive["valid"][row]) > 0
            if not valid.any():
                continue
            arr = np.asarray(hard[row], dtype=np.float64)
            values.append(float(np.nanmean(arr[:, valid])))
        if values and member_records[j].get("lddt_ca_hard_mean") is None:
            member_records[j]["lddt_ca_hard_mean"] = float(
                np.mean(values))
    summary = {
        "format": "foldit-ensemble-report-v1",
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "M": n_models,
        "K": K,
        "N": len(per_protein),
        "cutoff": float(cutoff),
        "split": split,
        "sampler": metadata_source.get("sampler"),
        "tau": metadata_source.get("tau"),
        "eta": metadata_source.get("eta"),
        "steps": metadata_source.get("steps"),
        "seed": metadata_source.get("seed"),
        "has_ground_truth": bool(has_gt),
        "estimator_default": "unbiased",
        "source_archives": [str(path) for path in path_list],
        "aggregates": aggregates,
        "consensus": consensus_summary,
        "members": member_records,
    }
    summary_path_out = out / "ensemble_summary.json"
    with open(summary_path_out, "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)

    csv_path = out / "ensemble_per_protein.csv"
    fieldnames = list(per_protein[0].keys())
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_protein)

    from .visualize import write_ensemble_report

    report_path = write_ensemble_report(
        out,
        summary=summary,
        per_protein=per_protein,
        links=links,
        title="Ensemble UQ Report",
        plotly_js=plotly_js,
        include_full_tables=include_full_tables,
    )
    print(
        f"Saved {len(per_protein)} chain reports ({n_models} models, "
        f"K={K}) to {out}")
    return report_path


def resolve_manifest_checkpoints(
    manifest_path: Path | str,
) -> tuple[list[Path], Path, str]:
    """Resolve completed ensemble member checkpoints in manifest order."""
    manifest_path = Path(manifest_path)
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "foldit-ensemble-manifest-v1"
    ):
        raise ValueError(f"Unsupported ensemble manifest: {manifest_path}")
    members = manifest.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError(f"Ensemble manifest has no members: {manifest_path}")
    root = manifest_path.parent
    checkpoints: list[Path] = []
    incomplete: list[str] = []
    for member in members:
        name = str(member.get("dir", "?"))
        if member.get("status") != "completed":
            incomplete.append(f"{name} ({member.get('status', 'unknown')})")
            continue
        checkpoint = root / name / "best.pt"
        if not checkpoint.is_file():
            incomplete.append(f"{name} (missing best.pt)")
            continue
        checkpoints.append(checkpoint)
    if incomplete:
        raise ValueError(
            f"Ensemble is not complete: {', '.join(incomplete)}. Finish "
            f"training with python -m foldit.train_ensemble."
        )
    if len(checkpoints) < 2:
        raise ValueError(
            "Ensemble manifest must contain at least two completed members."
        )
    snapshot = root / str(manifest.get("config_snapshot", "config.yaml"))
    return checkpoints, snapshot, str(manifest.get("config_hash", ""))


def run_checkpoints(args: argparse.Namespace) -> list[Path]:
    """Evaluate checkpoints with deterministic seeds and restore RNG state."""
    import torch

    from .config import DEFAULT_CONFIG_PATH, load_config
    from .evaluate import evaluate

    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None
    )
    try:
        cfg = load_config(args.config or DEFAULT_CONFIG_PATH)
        out = Path(args.out)
        paths = []
        for i, checkpoint in enumerate(args.checkpoints):
            folder = out / f"model_{i:02d}"
            np.random.seed(args.seed)
            torch.manual_seed(args.seed + i)
            evaluate(
                cfg,
                checkpoint_path=str(checkpoint),
                split=getattr(args, "split", None) or cfg.data.val_split,
                num_samples=args.num_samples,
                max_proteins=args.max_proteins,
                output_dir=str(folder),
                save_samples=True,
                visualize_proteins=0,
                sampler=getattr(args, "sampler", None),
                tau=getattr(args, "tau", None),
                eta=getattr(args, "eta", None),
                sample_steps=getattr(args, "sample_steps", None),
                seed=args.seed + i,
                report=False,
                plotly_js=getattr(args, "plotly_js", "directory"),
            )
            paths.append(folder / "samples.npz")
        return paths
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def main() -> None:
    """Parse CLI arguments and run ensemble uncertainty analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path)
    parser.add_argument("--archives", nargs="+", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        help=("completed train_ensemble manifest.json; used as the source "
              "when no checkpoints/archives are given, or as member "
              "metadata alongside --archives"),
    )
    parser.add_argument(
        "--manifest-meta", type=Path,
        help="manifest used only to attach member metadata")
    parser.add_argument("--config")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-proteins", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/ensemble"))
    parser.add_argument("--plots", type=int, default=3)
    parser.add_argument("--cutoff", type=float, default=15.0)
    parser.add_argument("--split", default=None)
    parser.add_argument("--sampler", default=None, choices=["sde", "ode"])
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument(
        "--report-only", action="store_true",
        help="analyze existing archives into --out without evaluating")
    parser.add_argument(
        "--include-full-tables", action="store_true", default=False,
        help="include full 174-row HTML tables (default: raw-data links)")
    parser.add_argument("--plotly-js", default="directory",
                        choices=["directory", "cdn", "inline"])
    args = parser.parse_args()
    if args.checkpoints and args.archives:
        parser.error("--checkpoints and --archives are mutually exclusive")
    if not (args.checkpoints or args.archives or args.manifest):
        parser.error("provide --checkpoints, --archives or --manifest")
    if args.manifest is not None and not args.archives \
            and not args.checkpoints:
        try:
            checkpoints, snapshot, config_hash = (
                resolve_manifest_checkpoints(args.manifest)
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        config_path = Path(args.config) if args.config else snapshot
        if not config_path.is_file():
            parser.error(f"Missing config for ensemble manifest: {config_path}")
        from .config import load_config
        from .train_ensemble import canonical_config_hash

        if canonical_config_hash(load_config(config_path)) != config_hash:
            parser.error(
                "Config does not match the ensemble manifest config hash.")
        args.config = str(config_path)
        args.checkpoints = checkpoints
    manifest_meta = None
    meta_path = args.manifest_meta or (
        args.manifest if (args.archives or args.checkpoints) else None)
    if meta_path is not None:
        try:
            manifest_meta = read_manifest_members(meta_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"Could not read manifest metadata: {exc}")
    paths = args.checkpoints or args.archives
    if not paths:
        parser.error("no checkpoints or archives to analyze")
    if len(paths) < 2 or len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Provide at least two distinct files")
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.checkpoints and (args.num_samples < 2 or args.max_proteins < 1):
        parser.error("Need at least two samples per model and one protein")
    source_paths = args.archives or run_checkpoints(args)
    analyze(
        source_paths,
        args.out,
        args.cutoff,
        args.plots,
        report_only=bool(args.report_only),
        plotly_js=args.plotly_js,
        manifest_meta=manifest_meta,
        split=args.split or "valid",
        include_full_tables=args.include_full_tables,
    )


if __name__ == "__main__":
    main()
