"""Four-rung distribution-shift ladder and SUMO-1 flexibility analysis.

Locked operating parameters (Step 1):
``M = 10`` ensemble members, ``K = 25`` draws, ``S = 200`` sampling steps,
``sampler = sde``, ``tau = 1.0``, ``eta = 0.05``, ``seed = 42``.

Rungs
-----
1. ``ID`` (train subset, N=134 unique sequences, ground truth):
   exact-length-matched
   monomers sampled from ``parsed/train_meta.json`` with the existing
   ESM-C 600M train cache (zero embedding cost).
2. ``Near-OOD`` (valid, N=134 unique sequences, ground truth): the
   completed
   ``tau_sweep_valid_k25/sde_tau1.0`` run reused strictly read-only.
3. ``De Novo`` (post-2023 experimental de novo monomers, target N=50,
   ground truth): RCSB PDB entries released >= 2023-01-03 with a
   single protein polymer entity, sequence/geometry filtered and
   deduplicated (<30% internal and vs train/valid), embedded with
   ESM-C 600M and evaluated.
4. ``Shuffled`` (N=50, ground-truth-free): length-stratified valid
   sequences with residues randomly permuted at fixed composition,
   embedded with ESM-C 600M and run through ``foldit.ensemble`` only.

Plus a single-protein case study: human SUMO-1 (``1A5R``, L=103, 10 NMR
models) comparing experimental NMR flexibility against the predicted
aleatoric/epistemic profile at ``tau in {0.01, 1.0, 1.5}``.

Two CLI modes share the same helpers:

* ``run``    - resumable GPU execution of rung construction, embeddings
               and evaluations (``foldit.ensemble`` + ``foldit.calibration``).
* ``report`` - pure-CPU regeneration of ``shift_ladder_summary.json/.csv``,
               ``sumo1_flexibility.json`` and summary CSV/JSON.

The held-out ``test`` split is never read, embedded, cached or evaluated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .shift_cohorts import (
    DENOVO_MAX_N,
    DENOVO_MIN_N,
    DENOVO_TARGET_N,
    ID_SUBSET_SIZE,
    ProteinSpec,
    SHUFFLED_N,
    SUMO1_CHAIN,
    SUMO1_LENGTH,
    SUMO1_PDB_ID,
    SUMO1_TAUS,
    build_shuffled_controls,
    construct_denovo_cohort,
    denovo_specs,
    embed_sequences_to_cache,
    id_subset_filename,
    import_frozen_cohorts,
    nmr_local_variance,
    prepare_id_subset,
    prepare_sumo_nmr,
    record_passes_monomer_filter,
    rigid_core_rmsf,
)
from .metrics import (
    auroc,
    bootstrap_auroc_ci,
    calculate_tm_score,
    kabsch_align,
    pairwise_tm,
    per_residue_lddt_hard,
    spearman,
)
from .uncertainty import decompose_uncertainty
from .utils import json_safe as _json_safe
from .utils import nanmean as _nanmean
from .utils import nanmedian as _nanmedian
from .utils import read_json as _read_json
from .utils import utcnow as _utcnow
from .utils import write_json as _write_json

# ---------------------------------------------------------------------------
# Locked operating parameters and constants
# ---------------------------------------------------------------------------

LADDER_TAU = 1.0
LADDER_K = 25
LADDER_STEPS = 200
LADDER_ETA = 0.05
LADDER_SEED = 42
LADDER_CUTOFF = 15.0
LADDER_N_BOOT = 500

ENSEMBLE_SCORE_COLUMNS: dict[str, str] = {
    "global_epistemic": "epistemic_global_unbiased",
    "global_aleatoric": "aleatoric_global_unbiased",
    "global_total": "total_global_unbiased",
    "local_epistemic": "epistemic_local_unbiased",
    "local_aleatoric": "aleatoric_local_unbiased",
    "local_total": "total_local_unbiased",
    "epistemic_share": "epistemic_fraction_global_unbiased_pct",
}
OOD_SCORE_KEYS: tuple[str, ...] = (
    "global_epistemic", "local_epistemic", "global_aleatoric",
    "global_total", "epistemic_share",
)
RUNGS: tuple[tuple[str, str, bool], ...] = (
    ("id", "ID (train subset)", True),
    ("near_ood", "Near-OOD (valid)", True),
    ("denovo", "Post-2023 De Novo (Far-OOD)", True),
    ("shuffled", "Shuffled (unphysical control)", False),
)



# ---------------------------------------------------------------------------
# Small I/O and numeric helpers
# ---------------------------------------------------------------------------


def _read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _flt(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _finite_values(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def _nanquantile(values: Any, q: float) -> float:
    arr = _finite_values(values)
    return float(np.quantile(arr, q)) if arr.size else float("nan")


def _summary_stats(values: Any) -> dict[str, Any]:
    arr = _finite_values(values)
    if not arr.size:
        return {
            "median": float("nan"),
            "iqr": [float("nan"), float("nan")],
            "q25": float("nan"),
            "q75": float("nan"),
            "mean": float("nan"),
            "n": 0,
        }
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
    return {
        "median": float(med),
        "iqr": [float(q25), float(q75)],
        "q25": float(q25),
        "q75": float(q75),
        "mean": float(arr.mean()),
        "n": int(arr.size),
    }





























# ---------------------------------------------------------------------------
# mmCIF parsing (standard 20 amino acids, C-alpha, multi-model)
# ---------------------------------------------------------------------------












# ---------------------------------------------------------------------------
# NMR flexibility helpers
# ---------------------------------------------------------------------------










# ---------------------------------------------------------------------------
# RCSB PDB fetching (stdlib urllib / json / gzip only)
# ---------------------------------------------------------------------------




















# ---------------------------------------------------------------------------
# Custom-dataset evaluation (mirrors foldit.evaluate for arbitrary chains)
# ---------------------------------------------------------------------------


def _collate_specs(
    specs: Sequence[ProteinSpec],
    rows_by_index: Sequence[np.ndarray],
    pad_multiple: int,
) -> dict[str, Any]:
    from .data import collate_fn

    items: list[dict[str, Any]] = []
    for spec, rows in zip(specs, rows_by_index, strict=True):
        coords = np.nan_to_num(
            np.asarray(spec.coords, dtype=np.float32),
            nan=0.0, posinf=0.0, neginf=0.0)
        length = int(coords.shape[0])
        seg = (
            np.zeros(length, dtype=np.int64)
            if spec.segment_ids is None
            else np.asarray(spec.segment_ids, dtype=np.int64)
        )
        items.append({
            "coords": coords,
            "mask_1d": np.asarray(spec.mask, dtype=np.float32),
            "segment_ids": seg,
            "length": length,
            "esm_emb": rows,
        })
    return collate_fn(items, int(pad_multiple))


def evaluate_proteins(
    *,
    cfg: Any,
    checkpoints: Sequence[Path],
    specs: Sequence[ProteinSpec],
    esm_reader: Any,
    out_dir: Path,
    num_samples: int = LADDER_K,
    sampler: str = "sde",
    tau: float = LADDER_TAU,
    eta: float = LADDER_ETA,
    steps: int = LADDER_STEPS,
    seed: int = LADDER_SEED,
    split: str = "shift",
    batch_size: int = 8,
    device: Any = None,
) -> list[Path]:
    """Evaluate M checkpoints x K draws on a custom chain list."""
    import torch

    from .cache import sequence_checksum
    from .evaluate import _protein_metrics, load_model_from_checkpoint
    from .flow import sample

    if not specs:
        raise ValueError("No protein specs supplied")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    K = int(num_samples)
    cutoff = float(cfg.flow.lddt_cutoff)
    thresholds = tuple(float(c) for c in cfg.flow.lddt_thresholds)
    pad_multiple = int(cfg.data.pad_multiple)
    rows_all = [
        esm_reader.rows(sequence_checksum(spec.seq)) for spec in specs
    ]
    all_have_truth = all(spec.has_truth for spec in specs)
    archives: list[Path] = []
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None)
    try:
        for model_idx, ckpt in enumerate(checkpoints):
            model_dir = out_dir / f"model_{model_idx:02d}"
            model_dir.mkdir(parents=True, exist_ok=True)
            np.random.seed(int(seed))
            torch.manual_seed(int(seed) + int(model_idx))
            model = load_model_from_checkpoint(
                cfg, str(ckpt), device)
            records: list[dict[str, Any]] = []
            pred_list: list[np.ndarray] = []
            valid_list: list[np.ndarray] = []
            truth_list: list[np.ndarray] = []
            lddt_s_list: list[np.ndarray] = []
            lddt_h_list: list[np.ndarray] = []
            rmsf_list: list[np.ndarray] = []
            tm_list: list[np.ndarray] = []
            medoid_list: list[int] = []
            with torch.inference_mode():
                for start in range(0, len(specs), int(batch_size)):
                    batch_specs = specs[start:start + int(batch_size)]
                    batch_rows = rows_all[start:start + int(batch_size)]
                    batch = _collate_specs(
                        batch_specs, batch_rows, pad_multiple)
                    esm_emb = batch["esm_emb"].view(
                        torch.bfloat16).to(device)
                    valid_t = batch["mask_1d"].to(device)
                    use_amp = (
                        device.type == "cuda"
                        and bool(cfg.training.amp))
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp,
                    ):
                        tokens = model.encode_sequence(esm_emb, valid_t)
                    pred = sample(
                        model, tokens, valid_t, cfg,
                        num_samples=K, sampler=sampler, tau=float(tau),
                        eta=float(eta), steps=int(steps))
                    pred_np = pred.float().cpu().numpy()
                    for b, spec in enumerate(batch_specs):
                        length = int(batch["lengths"][b])
                        v = batch["mask_1d"][b, :length].numpy()
                        true = batch["coords"][b, :length].numpy()
                        true = np.where(v[:, None] > 0, true, 0.0)
                        samples_full = [
                            pred_np[b, k, :length] for k in range(K)]
                        if spec.has_truth:
                            metric, extras = _protein_metrics(
                                samples_full, true, v, cutoff=cutoff,
                                thresholds=thresholds)
                            metric["id"] = spec.protein_id
                            metric["chain"] = spec.chain
                            metric["length"] = int(length)
                            metric["medoid"] = int(extras["medoid"])
                            records.append(metric)
                            truth_list.append(
                                true.astype(np.float32))
                            lddt_s_list.append(np.asarray(
                                extras["lddt_smooth"], dtype=np.float32))
                            lddt_h_list.append(np.asarray(
                                extras["lddt_hard"], dtype=np.float32))
                            rmsf_list.append(np.asarray(
                                extras["rmsf"], dtype=np.float32))
                            tm_list.append(np.asarray(
                                extras["tms"], dtype=np.float32))
                            medoid_list.append(int(extras["medoid"]))
                        else:
                            tm_mat = pairwise_tm(samples_full)
                            medoid = int(np.argmax(tm_mat.sum(axis=1)))
                            records.append({
                                "id": spec.protein_id,
                                "chain": spec.chain,
                                "length": int(length),
                                "medoid": medoid,
                            })
                            medoid_list.append(medoid)
                        pred_list.append(
                            pred_np[b, :, :length].astype(np.float32))
                        valid_list.append(v.astype(np.float32))
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            l_max = max(int(r["length"]) for r in records)
            n_rec = len(records)
            coords_arr = np.zeros(
                (n_rec, K, l_max, 3), dtype=np.float32)
            valid_arr = np.zeros((n_rec, l_max), dtype=np.float32)
            for i in range(n_rec):
                length = int(records[i]["length"])
                coords_arr[i, :, :length] = pred_list[i]
                valid_arr[i, :length] = valid_list[i]
            arrays: dict[str, Any] = {
                "coords": coords_arr,
                "valid": valid_arr,
                "medoid": np.asarray(medoid_list, dtype=np.int32),
                "ids": np.array([r["id"] for r in records]),
                "chains": np.array([r["chain"] for r in records]),
                "lengths": np.array(
                    [r["length"] for r in records], dtype=np.int64),
                "checkpoint": str(ckpt),
                "seed": np.int64(seed),
            }
            if all_have_truth:
                true_arr = np.zeros(
                    (n_rec, l_max, 3), dtype=np.float32)
                lddt_smooth_arr = np.zeros(
                    (n_rec, K, l_max), dtype=np.float32)
                lddt_hard_arr = np.zeros(
                    (n_rec, K, l_max), dtype=np.float32)
                rmsf_arr = np.zeros((n_rec, l_max), dtype=np.float32)
                tm_arr = np.zeros((n_rec, K), dtype=np.float32)
                for i in range(n_rec):
                    length = int(records[i]["length"])
                    true_arr[i, :length] = truth_list[i]
                    lddt_smooth_arr[i, :, :length] = lddt_s_list[i]
                    lddt_hard_arr[i, :, :length] = lddt_h_list[i]
                    rmsf_arr[i, :length] = rmsf_list[i]
                    tm_arr[i] = tm_list[i]
                arrays.update({
                    "true": true_arr,
                    "lddt_smooth": lddt_smooth_arr,
                    "lddt_hard": lddt_hard_arr,
                    "rmsf": rmsf_arr,
                    "tm_vs_true": tm_arr,
                })
            archive_path = model_dir / "samples.npz"
            np.savez_compressed(archive_path, **arrays)
            archives.append(archive_path)
            if all_have_truth:
                meta_keys = {"id", "chain", "length", "medoid"}
                numeric_keys = sorted(
                    k for k in records[0]
                    if k not in meta_keys
                    and isinstance(records[0][k], (int, float)))
                summary: dict[str, Any] = {
                    key: float(np.nanmean([
                        float(r.get(key, np.nan)) for r in records
                    ]))
                    for key in numeric_keys
                }
            else:
                summary = {}
            summary.update({
                "n_proteins": n_rec,
                "sampler": str(sampler),
                "tau": float(tau),
                "eta": float(eta),
                "K": K,
                "steps": int(steps),
                "split": str(split),
                "checkpoint": str(ckpt),
                "seed": int(seed),
            })
            (model_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
            (model_dir / "per_protein.json").write_text(
                json.dumps(records, indent=2), encoding="utf-8")
            print(
                f"[SHIFT:EVAL] {out_dir.name} model_{model_idx:02d} "
                f"done ({n_rec} proteins, K={K}, tau={float(tau):g})")
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return archives


def _run_subprocess(cmd: Sequence[str]) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("TMPDIR", "/dev/shm/foldit_tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    print("[SHIFT:CMD] " + " ".join(str(c) for c in cmd[:7]) + " ...")
    subprocess.run(cmd, check=True, cwd=str(repo_root), env=env)


def run_ensemble_analysis(
    run_dir: Path,
    archives: Sequence[Path],
    *,
    manifest: Path | None,
    split: str,
) -> None:
    cmd = [
        sys.executable, "-m", "foldit.ensemble",
        "--archives", *[str(p) for p in archives],
        "--out-dir", str(run_dir),
        "--cutoff", str(LADDER_CUTOFF),
        "--split", str(split),
    ]
    if manifest is not None:
        cmd.extend(["--manifest", str(manifest)])
    _run_subprocess(cmd)


def run_calibration(
    run_dir: Path,
    *,
    manifest: Path | None,
    n_boot: int = LADDER_N_BOOT,
    m_ablation: int = 10,
    seed: int = LADDER_SEED,
) -> None:
    cmd = [
        sys.executable, "-m", "foldit.calibration",
        "--ensemble-dir", str(run_dir),
        "--out-dir", str(Path(run_dir) / "calibration_report"),
        "--estimator", "unbiased",
        "--cutoff", str(LADDER_CUTOFF),
        "--n-boot", str(int(n_boot)),
        "--m-ablation", str(int(m_ablation)),
        "--seed", str(int(seed)),
    ]
    if manifest is not None:
        cmd.extend(["--manifest", str(manifest)])
    _run_subprocess(cmd)


# ---------------------------------------------------------------------------
# Rung construction helpers
# ---------------------------------------------------------------------------


def _load_parsed_meta(parsed_dir: Path, split: str) -> dict[str, Any]:
    return _read_json(Path(parsed_dir) / f"{split}_meta.json")










def _id_run_name(id_size: int) -> str:
    return f"id_train_{int(id_size)}"


def id_subset_filename(id_size: int) -> str:
    return f"id_subset_{int(id_size)}.json"


def _resolved_id_size(out_root: Path) -> int:
    manifest_path = Path(out_root) / "shift_manifest.json"
    if manifest_path.is_file():
        try:
            params = _read_json(manifest_path).get("params") or {}
            value = params.get("id_size")
            if value is not None:
                return int(value)
        except (OSError, ValueError, TypeError):
            pass
    for pattern, source in (
        ("id_subset_*.json", "stem"),
        ("id_train_*", "name"),
    ):
        for path in sorted(Path(out_root).glob(pattern)):
            text = path.stem if source == "stem" else path.name
            suffix = text.rsplit("_", 1)[-1]
            if suffix.isdigit():
                return int(suffix)
    return ID_SUBSET_SIZE


def _expected_id_n(out_root: Path, id_size: int) -> int | None:
    path = Path(out_root) / id_subset_filename(id_size)
    candidates = [path] if path.is_file() else sorted(
        Path(out_root).glob("id_subset_*.json"))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            value = int(_read_json(candidate).get("n") or 0)
        except (OSError, ValueError, TypeError):
            continue
        if value > 0:
            return value
    return None


def _valid_ref_n(valid_ref: Path) -> int | None:
    ens_path = Path(valid_ref) / "ensemble_summary.json"
    if ens_path.is_file():
        try:
            value = int(_read_json(ens_path).get("N") or 0)
        except (OSError, ValueError, TypeError):
            value = 0
        if value > 0:
            return value
    samples = Path(valid_ref) / "model_00" / "samples.npz"
    if samples.is_file():
        with np.load(samples, allow_pickle=False) as data:
            if "ids" in data:
                return int(np.asarray(data["ids"]).shape[0])
    return None


def _expected_shuffled_n(out_root: Path) -> int | None:
    path = Path(out_root) / "shuffled_50.json"
    if not path.is_file():
        return None
    doc = _read_json(path)
    records = doc.get("records") or []
    value = int(doc.get("n") or len(records) or 0)
    return value if value > 0 else None










# ---------------------------------------------------------------------------
# SUMO-1 flexibility analysis + 3D page
# ---------------------------------------------------------------------------


def _load_tau_draws(
    tau_dir: Path,
) -> tuple[np.ndarray, list[int]]:
    model_dirs = sorted(
        p for p in Path(tau_dir).glob("model_*")
        if (p / "samples.npz").is_file())
    if not model_dirs:
        raise FileNotFoundError(f"No model_*/samples.npz in {tau_dir}")
    coords: list[np.ndarray] = []
    medoids: list[int] = []
    for mdir in model_dirs:
        with np.load(mdir / "samples.npz", allow_pickle=False) as data:
            c = np.asarray(data["coords"], dtype=np.float64)
            lengths = np.asarray(data["lengths"], dtype=np.int64)
            length = int(lengths[0])
            coords.append(c[0, :, :length, :])
            medoids.append(int(np.asarray(data["medoid"])[0]))
    return np.stack(coords, axis=0), medoids


def analyze_sumo(
    out_root: Path | str,
    *,
    tau_values: Sequence[float] = SUMO1_TAUS,
) -> dict[str, Any]:
    out_root = Path(out_root)
    sumo_dir = out_root / "sumo1_nmr"
    manifest = _read_json(sumo_dir / "sumo1_manifest.json")
    with np.load(sumo_dir / "nmr_models.npz", allow_pickle=False) as data:
        models = np.asarray(data["models"], dtype=np.float64)
        seq = str(np.asarray(data["seq"]).reshape(-1)[0])
        residue_ids = np.asarray(
            data["residue_ids"], dtype=np.int64).reshape(-1)
        medoid_idx = int(
            np.asarray(data["nmr_medoid_index"]).reshape(-1)[0])
    gt = models[medoid_idx]
    length = int(gt.shape[0])
    mask_ones = np.ones(length, dtype=np.float64)
    nmr_scores = nmr_local_variance(models, cutoff=LADDER_CUTOFF)
    nmr_local_var = np.asarray(
        nmr_scores["local_variance"], dtype=np.float64)
    nmr_rmsf, rigid_core_mask, _ = rigid_core_rmsf(
        models, ref_index=medoid_idx)
    flexible_mask = nmr_rmsf >= float(np.quantile(nmr_rmsf, 0.75))
    tau_conditions: dict[str, Any] = {}
    for tau in tau_values:
        tau_dir = sumo_dir / f"tau_{float(tau):g}"
        draws, medoids = _load_tau_draws(tau_dir)
        n_models, n_draws = draws.shape[0], draws.shape[1]
        scores = decompose_uncertainty(draws, cutoff=LADDER_CUTOFF)
        ale = np.asarray(scores["local_within_unbiased"], dtype=np.float64)
        epi = np.asarray(scores["local_between_unbiased"], dtype=np.float64)
        tot = np.asarray(scores["local_total_unbiased"], dtype=np.float64)
        within_models: list[np.ndarray] = []
        for mi in range(n_models):
            medoid_draw = draws[mi, medoids[mi]]
            aligned = np.stack([
                kabsch_align(medoid_draw, draws[mi, ki])
                for ki in range(n_draws)
            ], axis=0)
            mean = aligned.mean(axis=0)
            within_models.append(np.sqrt(
                ((aligned - mean[None]) ** 2).sum(axis=-1).mean(axis=0)))
        within_rmsf = np.mean(np.stack(within_models, axis=0), axis=0)
        tm_grid = np.zeros((n_models, n_draws), dtype=np.float64)
        for mi in range(n_models):
            for ki in range(n_draws):
                tm_grid[mi, ki] = calculate_tm_score(
                    kabsch_align(gt, draws[mi, ki]), gt)
        tm_mean = float(tm_grid.mean())
        member_medoids = np.stack([
            draws[mi, medoids[mi]] for mi in range(n_models)], axis=0)
        member_tm_medoid = np.array([
            tm_grid[mi, medoids[mi]] for mi in range(n_models)])
        medoid_tm_mat = pairwise_tm([
            member_medoids[mi] for mi in range(n_models)])
        best_member = int(np.argmax(medoid_tm_mat.sum(axis=1)))
        tm_ens_medoid = float(member_tm_medoid[best_member])
        hard = per_residue_lddt_hard(
            draws, gt, mask_ones, cutoff=LADDER_CUTOFF)
        lddt_mean = float(np.nanmean(hard))

        def corr(a: np.ndarray, b: np.ndarray) -> float:
            return float(spearman(
                np.asarray(a, dtype=np.float64),
                np.asarray(b, dtype=np.float64)))

        share = np.where(
            np.isfinite(tot) & (tot > 0), 100.0 * epi / tot, np.nan)

        def subset_stats(mask: np.ndarray) -> dict[str, Any]:
            m = np.asarray(mask, dtype=bool)
            total_sum = float(np.nansum(tot[m]))
            return {
                "n_residues": int(m.sum()),
                "nmr_rmsf_mean": _nanmean(nmr_rmsf[m]),
                "nmr_local_var_mean": _nanmean(nmr_local_var[m]),
                "local_aleatoric_mean": _nanmean(ale[m]),
                "local_epistemic_mean": _nanmean(epi[m]),
                "local_total_mean": _nanmean(tot[m]),
                "epistemic_share_pct": _nanmean(share[m]),
                "epistemic_share_ratio_pct": (
                    100.0 * float(np.nansum(epi[m])) / total_sum
                    if total_sum > 0 else float("nan")),
            }

        tau_conditions[f"{float(tau):g}"] = {
            "tau": float(tau),
            "dir": f"sumo1_nmr/tau_{float(tau):g}",
            "M": int(n_models),
            "K": int(n_draws),
            "accuracy": {
                "tm_mean": tm_mean,
                "tm_ens_medoid": tm_ens_medoid,
                "lddt_ca_hard_mean": lddt_mean,
            },
            "correlations": {
                "nmr_local_var_vs_local_aleatoric": corr(
                    nmr_local_var, ale),
                "nmr_local_var_vs_local_epistemic": corr(
                    nmr_local_var, epi),
                "nmr_local_var_vs_within_model_rmsf": corr(
                    nmr_local_var, within_rmsf),
                "nmr_rmsf_vs_local_aleatoric": corr(nmr_rmsf, ale),
                "nmr_rmsf_vs_local_epistemic": corr(nmr_rmsf, epi),
                "nmr_rmsf_vs_within_model_rmsf": corr(
                    nmr_rmsf, within_rmsf),
                "nmr_rmsf_vs_nmr_local_var": corr(
                    nmr_rmsf, nmr_local_var),
            },
            "flexible_tails": subset_stats(flexible_mask),
            "rigid_core": subset_stats(rigid_core_mask),
            "profiles": {
                "local_aleatoric": ale.tolist(),
                "local_epistemic": epi.tolist(),
                "local_total": tot.tolist(),
                "within_model_rmsf": within_rmsf.tolist(),
                "epistemic_share_pct": share.tolist(),
            },
        }
    doc = {
        "format": "foldit-sumo1-flexibility-v1",
        "created_at": _utcnow(),
        "protein": {
            "pdb_id": manifest.get("pdb_id", SUMO1_PDB_ID),
            "chain": manifest.get("chain", SUMO1_CHAIN),
            "length": length,
            "n_models": int(models.shape[0]),
            "nmr_medoid_index": int(medoid_idx),
            "release_date": manifest.get("release_date"),
            "exp_method": manifest.get("exp_method"),
            "sequence": seq,
            "max_seq_id_to_train": manifest.get("max_seq_id_to_train"),
            "max_seq_id_to_train_id": manifest.get(
                "max_seq_id_to_train_id"),
        },
        "residue_index": residue_ids.tolist(),
        "nmr_rmsf": nmr_rmsf.tolist(),
        "nmr_local_variance": nmr_local_var.tolist(),
        "rigid_core_mask": rigid_core_mask.astype(bool).tolist(),
        "flexible_mask": flexible_mask.astype(bool).tolist(),
        "tau_conditions": tau_conditions,
    }
    _write_json(out_root / "sumo1_flexibility.json", doc)
    return doc


# ---------------------------------------------------------------------------
# Shift-ladder summary and OOD-detection AUROC
# ---------------------------------------------------------------------------


def _pooled_residue_collinearity(run_dir: Path, n_rows: int) -> float:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for i in range(int(n_rows)):
        path = Path(run_dir) / f"protein_{i:04d}.npz"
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
    if not xs:
        return float("nan")
    return float(spearman(np.concatenate(xs), np.concatenate(ys)))


def _extract_calibration_blocks(
    cal_dir: Path,
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = _read_csv_rows(cal_dir / "calibration_per_protein.csv")
    accuracy = {
        "tm_mean": _nanmean([
            _flt(r.get("tm_mean")) for r in rows]),
        "tm_ens_medoid": _nanmean([
            _flt(r.get("tm_ens_medoid")) for r in rows]),
        "lddt_ca_hard_mean": _nanmean([
            _flt(r.get("lddt_ca_hard_mean")) for r in rows]),
    }
    cal_path = cal_dir / "calibration_summary.json"
    if not cal_path.is_file():
        return accuracy, {}
    cal = _read_json(cal_path)
    prot = (((cal.get("protein_corr") or {}).get("global_epistemic") or {})
            .get("prot_err_tm_mean") or {})
    res = (((cal.get("pooled_residue") or {}).get("local_epistemic") or {})
           .get("res_err_lddt_hard") or {})
    au = (((cal.get("auroc_protein") or {}).get("global_epistemic") or {})
          .get("tm_mean < 0.50") or {})
    nll = (((cal.get("pairwise_nll") or {}).get("regions") or {})
           .get("local") or {}).get("ensemble_total_unbiased") or {}
    error_cal = {
        "across_protein_rho_epi_vs_tm_err": prot.get("spearman"),
        "across_protein_rho_epi_vs_tm_err_ci": prot.get("spearman_ci"),
        "pooled_residue_rho_local_epi_vs_lddt_err": res.get("spearman"),
        "pooled_residue_rho_local_epi_vs_lddt_err_ci": res.get(
            "spearman_ci"),
        "auroc_tm50": au.get("auroc"),
        "auroc_tm50_ci": au.get("ci"),
        "local_nll": nll.get("nll"),
        "local_nll_ci": nll.get("nll_ci"),
        "local_pi95_coverage": nll.get("pi95_coverage"),
        "n_proteins": len(rows),
    }
    return accuracy, error_cal


def _build_rung_profile(
    key: str,
    label: str,
    run_dir: Path,
    *,
    has_truth: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, str]]]:
    ens_path = run_dir / "ensemble_per_protein.csv"
    if not ens_path.is_file():
        raise FileNotFoundError(
            f"Missing ensemble_per_protein.csv in {run_dir}")
    ens_rows = _read_csv_rows(ens_path)
    ens_summary_path = run_dir / "ensemble_summary.json"
    ens_summary = (
        _read_json(ens_summary_path)
        if ens_summary_path.is_file() else {})
    score_arrays: dict[str, np.ndarray] = {}
    for key_name, col in ENSEMBLE_SCORE_COLUMNS.items():
        score_arrays[key_name] = np.asarray(
            [_flt(r.get(col)) for r in ens_rows], dtype=np.float64)
    uncertainty = {
        name: _summary_stats(arr) for name, arr in score_arrays.items()
    }
    collinearity = {
        "across_protein_global": float(spearman(
            score_arrays["global_epistemic"],
            score_arrays["global_aleatoric"])),
        "pooled_residue": _pooled_residue_collinearity(
            run_dir, len(ens_rows)),
    }
    lengths = [_flt(r.get("length")) for r in ens_rows]
    per_protein: list[dict[str, Any]] = []
    for i, row in enumerate(ens_rows):
        per_protein.append({
            "id": str(row.get("id", "")),
            "chain": str(row.get("chain", "")),
            "length": int(_flt(row.get("length"), 0.0)),
            "global_epistemic": float(score_arrays["global_epistemic"][i]),
            "global_aleatoric": float(score_arrays["global_aleatoric"][i]),
            "global_total": float(score_arrays["global_total"][i]),
            "local_epistemic": float(score_arrays["local_epistemic"][i]),
            "local_aleatoric": float(score_arrays["local_aleatoric"][i]),
            "epistemic_share": float(score_arrays["epistemic_share"][i]),
            "tm_mean": _flt(row.get("tm_mean")),
            "lddt_ca_hard_mean": _flt(row.get("lddt_ca_hard_mean")),
        })
    accuracy: dict[str, Any] = {}
    error_cal: dict[str, Any] = {}
    if has_truth:
        cal_dir = run_dir / "calibration_report"
        accuracy, error_cal = _extract_calibration_blocks(
            cal_dir, run_dir)
    profile: dict[str, Any] = {
        "key": key,
        "label": label,
        "run_dir": str(run_dir),
        "has_truth": bool(has_truth),
        "n": int(len(ens_rows)),
        "median_length": _nanmedian(lengths),
        "params": {
            "M": ens_summary.get("M"),
            "K": ens_summary.get("K"),
            "sampler": ens_summary.get("sampler"),
            "tau": ens_summary.get("tau"),
            "eta": ens_summary.get("eta"),
            "steps": ens_summary.get("steps"),
            "seed": ens_summary.get("seed"),
            "has_ground_truth": ens_summary.get("has_ground_truth"),
        },
        "accuracy": accuracy,
        "uncertainty": uncertainty,
        "collinearity": collinearity,
        "error_calibration": error_cal,
        "per_protein": per_protein,
    }
    return profile, score_arrays, [dict(r) for r in ens_rows]


def _verify_rung_params(
    profile: Mapping[str, Any],
    *,
    expected_n: int | None,
    min_n: int | None = None,
    max_n: int | None = None,
    require_truth: bool,
    expected_m: int | None = None,
    expected_k: int | None = None,
    expected_tau: float = LADDER_TAU,
) -> None:
    params = profile.get("params") or {}
    n = int(profile.get("n") or 0)
    m_value = int(params.get("M") or -1)
    if m_value < 2:
        raise ValueError(
            f"Rung {profile['key']} M={params.get('M')} < 2")
    if expected_m is not None and m_value != int(expected_m):
        raise ValueError(
            f"Rung {profile['key']} M={m_value} != {expected_m}")
    k_value = int(params.get("K") or -1)
    if expected_k is not None and k_value != int(expected_k):
        raise ValueError(
            f"Rung {profile['key']} K={params.get('K')} != {expected_k}")
    tau = _flt(params.get("tau"))
    if not math.isclose(tau, float(expected_tau), abs_tol=1e-9):
        raise ValueError(
            f"Rung {profile['key']} tau={tau} != {expected_tau}")
    if expected_n is not None and n != expected_n:
        raise ValueError(
            f"Rung {profile['key']} N={n} != {expected_n}")
    if min_n is not None and n < min_n:
        raise ValueError(f"Rung {profile['key']} N={n} < {min_n}")
    if max_n is not None and n > max_n:
        raise ValueError(f"Rung {profile['key']} N={n} > {max_n}")
    if require_truth and params.get("has_ground_truth") is False:
        raise ValueError(f"Rung {profile['key']} lacks ground truth")


def summarize_shift_ladder(
    *,
    out_root: Path | str,
    valid_ref: Path | str,
    n_boot: int = LADDER_N_BOOT,
    seed: int = LADDER_SEED,
) -> dict[str, Any]:
    """Compute all rung profiles, OOD AUROCs and write summary files."""
    out_root = Path(out_root)
    manifest_path = out_root / "shift_manifest.json"
    manifest_doc = _read_json(manifest_path) if manifest_path.is_file() else {}
    manifest_params = manifest_doc.get("params") or {}
    id_size = _resolved_id_size(out_root)
    run_dirs: dict[str, Path] = {
        "id": out_root / _id_run_name(id_size),
        "near_ood": Path(valid_ref),
        "denovo": out_root / "denovo_far_ood",
        "shuffled": out_root / "shuffled_controls",
    }
    expected_m: int | None = (
        int(manifest_params["M"]) if manifest_params.get("M") is not None
        else None)
    expected_k: int | None = (
        int(manifest_params["K"]) if manifest_params.get("K") is not None
        else None)
    expected_tau = _flt(manifest_params.get("tau"), LADDER_TAU)
    valid_n = _valid_ref_n(Path(valid_ref))
    profiles: dict[str, dict[str, Any]] = {}
    scores: dict[str, dict[str, np.ndarray]] = {}
    rows: dict[str, list[dict[str, str]]] = {}
    for key, label, has_truth in RUNGS:
        profile, score_arrays, ens_rows = _build_rung_profile(
            key, label, run_dirs[key], has_truth=has_truth)
        rung_params = profile.get("params") or {}
        if expected_m is None:
            expected_m = int(rung_params.get("M") or -1)
        if expected_k is None:
            expected_k = int(rung_params.get("K") or -1)
        if key == "denovo":
            expected_n = None
            min_n, max_n = DENOVO_MIN_N, DENOVO_MAX_N
            if (out_root / "denovo_manifest.json").is_file():
                dm = _read_json(out_root / "denovo_manifest.json")
                expected_n = int(dm.get("n") or 0) or None
        elif key == "shuffled":
            expected_n = _expected_shuffled_n(out_root)
            min_n, max_n = None, None
        elif key == "near_ood":
            expected_n = valid_n
            min_n, max_n = None, None
        else:
            expected_n = _expected_id_n(out_root, id_size)
            min_n, max_n = None, None
        _verify_rung_params(
            profile, expected_n=expected_n, min_n=min_n, max_n=max_n,
            require_truth=has_truth, expected_m=expected_m,
            expected_k=expected_k, expected_tau=expected_tau)
        profiles[key] = profile
        scores[key] = score_arrays
        rows[key] = ens_rows
    pairs: list[tuple[str, str, str]] = [
        ("id", "near_ood", "ID vs. Near-OOD"),
        ("id", "denovo", "ID vs. De Novo"),
        ("id", "shuffled", "ID vs. Shuffled"),
        ("near_ood", "denovo", "Near-OOD vs. De Novo"),
        ("near_ood", "shuffled", "Near-OOD vs. Shuffled"),
        ("denovo", "shuffled", "De Novo vs. Shuffled"),
    ]
    ood_pairs: list[dict[str, Any]] = []
    for a_key, b_key, label in pairs:
        score_block: dict[str, Any] = {}
        for score_key in OOD_SCORE_KEYS:
            score_block[score_key] = bootstrap_auroc_ci(
                scores[a_key][score_key], scores[b_key][score_key],
                n_boot=n_boot, seed=seed)
        ood_pairs.append({
            "reference": a_key,
            "other": b_key,
            "label": label,
            "scores": score_block,
        })
    # Near-OOD difficulty split versus ID.
    near_tm = np.asarray(
        [_flt(r.get("tm_mean")) for r in rows["near_ood"]],
        dtype=np.float64)
    near_subsets: dict[str, Any] = {}
    for subset_key, subset_label, mask in (
        ("near_ood_solved", "Near-OOD Solved (TM >= 0.70) vs. ID",
         near_tm >= 0.70),
        ("near_ood_failed", "Near-OOD Failed (TM < 0.50) vs. ID",
         near_tm < 0.50),
    ):
        subset_scores = {
            score_key: scores["near_ood"][score_key][mask]
            for score_key in OOD_SCORE_KEYS
        }
        block: dict[str, Any] = {
            "label": subset_label,
            "n_other": int(mask.sum()),
            "scores": {},
        }
        for score_key in OOD_SCORE_KEYS:
            block["scores"][score_key] = bootstrap_auroc_ci(
                scores["id"][score_key], subset_scores[score_key],
                n_boot=n_boot, seed=seed)
        near_subsets[subset_key] = block
    first_params = (
        profiles[RUNGS[0][0]].get("params") or {}
        if profiles else {})
    summary = {
        "format": "foldit-shift-ladder-summary-v1",
        "created_at": _utcnow(),
        "params": {
            "M": int(expected_m or first_params.get("M") or 0),
            "K": int(expected_k or first_params.get("K") or 0),
            "steps": int(
                first_params.get("steps") or manifest_params.get("steps")
                or LADDER_STEPS),
            "sampler": str(
                first_params.get("sampler")
                or manifest_params.get("sampler") or "sde"),
            "tau": _flt(
                first_params.get("tau"), _flt(
                    manifest_params.get("tau"), LADDER_TAU)),
            "eta": _flt(
                first_params.get("eta"), _flt(
                    manifest_params.get("eta"), LADDER_ETA)),
            "seed": int(
                manifest_params.get("seed") or LADDER_SEED),
            "cutoff": float(
                manifest_params.get("cutoff") or LADDER_CUTOFF),
            "n_boot": int(n_boot),
        },
        "valid_reference": str(valid_ref),
        "rungs": profiles,
        "ood_auroc": {
            "pairs": ood_pairs,
            "near_ood_subsets": near_subsets,
        },
    }
    sumo_path = out_root / "sumo1_flexibility.json"
    if sumo_path.is_file():
        summary["sumo1"] = _read_json(sumo_path)
    _write_json(out_root / "shift_ladder_summary.json", summary)
    _write_shift_summary_csv(out_root / "shift_ladder_summary.csv", profiles)
    return summary


def _write_shift_summary_csv(
    path: Path, profiles: Mapping[str, Mapping[str, Any]]
) -> None:
    fieldnames: list[str] = [
        "rung", "label", "run_dir", "n", "median_length",
        "tm_mean", "tm_ens_medoid", "lddt_ca_hard_mean",
        "across_protein_rho_epi_vs_tm_err",
        "pooled_residue_rho_local_epi_vs_lddt_err",
        "auroc_tm50", "local_nll", "local_pi95_coverage",
        "collinearity_across_protein_global",
        "collinearity_pooled_residue",
    ]
    for name in ENSEMBLE_SCORE_COLUMNS:
        for suffix in ("median", "q25", "q75", "mean"):
            fieldnames.append(f"{name}_{suffix}")
    out_rows: list[dict[str, Any]] = []
    for key, _label, _has_truth in RUNGS:
        profile = profiles.get(key)
        if profile is None:
            continue
        row: dict[str, Any] = {
            "rung": key,
            "label": profile.get("label"),
            "run_dir": profile.get("run_dir"),
            "n": profile.get("n"),
            "median_length": profile.get("median_length"),
        }
        accuracy = profile.get("accuracy") or {}
        for field in ("tm_mean", "tm_ens_medoid", "lddt_ca_hard_mean"):
            row[field] = accuracy.get(field)
        cal = profile.get("error_calibration") or {}
        row["across_protein_rho_epi_vs_tm_err"] = cal.get(
            "across_protein_rho_epi_vs_tm_err")
        row["pooled_residue_rho_local_epi_vs_lddt_err"] = cal.get(
            "pooled_residue_rho_local_epi_vs_lddt_err")
        row["auroc_tm50"] = cal.get("auroc_tm50")
        row["local_nll"] = cal.get("local_nll")
        row["local_pi95_coverage"] = cal.get("local_pi95_coverage")
        coll = profile.get("collinearity") or {}
        row["collinearity_across_protein_global"] = coll.get(
            "across_protein_global")
        row["collinearity_pooled_residue"] = coll.get("pooled_residue")
        unc = profile.get("uncertainty") or {}
        for name in ENSEMBLE_SCORE_COLUMNS:
            block = unc.get(name) or {}
            row[f"{name}_median"] = block.get("median")
            row[f"{name}_q25"] = (block.get("iqr") or [None, None])[0]
            row[f"{name}_q75"] = (block.get("iqr") or [None, None])[1]
            row[f"{name}_mean"] = block.get("mean")
        out_rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)


# ---------------------------------------------------------------------------
# Run orchestrator
# ---------------------------------------------------------------------------


def _run_ready(
    run_dir: Path,
    *,
    need_calibration: bool,
    expected_n: int | None,
    M: int,
    K: int,
    tau: float,
) -> bool:
    ens_path = Path(run_dir) / "ensemble_summary.json"
    if not ens_path.is_file():
        return False
    try:
        ens = _read_json(ens_path)
    except (OSError, json.JSONDecodeError):
        return False
    if int(ens.get("M", -1)) != int(M):
        return False
    if int(ens.get("K", -1)) != int(K):
        return False
    if not math.isclose(_flt(ens.get("tau"), -99.0), float(tau),
                        abs_tol=1e-9):
        return False
    if expected_n is not None and int(ens.get("N", -1)) != int(expected_n):
        return False
    if need_calibration and not (
        Path(run_dir) / "calibration_report" / "calibration_summary.json"
    ).is_file():
        return False
    return True


def _sumo_tau_ready(tau_dir: Path, M: int) -> bool:
    for idx in range(M):
        if not (Path(tau_dir) / f"model_{idx:02d}" /
                "samples.npz").is_file():
            return False
    return True


def run_shift_ladder(
    *,
    manifest: Path | str,
    out_root: Path | str,
    valid_ref: Path | str | None = None,
    parsed_dir: Path | str | None = None,
    esm_cache_dir: Path | str | None = None,
    reuse_cohorts_from: Path | str | None = None,
    stages: Sequence[str] = ("id", "denovo", "shuffled", "sumo"),
    force: bool = False,
    build_report: bool = True,
    num_samples: int = LADDER_K,
    steps: int = LADDER_STEPS,
    tau: float = LADDER_TAU,
    eta: float = LADDER_ETA,
    seed: int = LADDER_SEED,
    id_size: int = ID_SUBSET_SIZE,
    denovo_n: int = DENOVO_TARGET_N,
    shuffled_n: int = SHUFFLED_N,
    tau_values: Sequence[float] = SUMO1_TAUS,
    n_boot: int = LADDER_N_BOOT,
) -> dict[str, Any]:
    """Resumable ``run`` mode: build rungs, evaluate, then report."""
    from .cache import DedupESMCacheReader, cache_pool_name, sequence_checksum
    from .config import load_config
    from .ensemble import resolve_manifest_checkpoints

    manifest = Path(manifest)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    checkpoints, snapshot, _config_hash = resolve_manifest_checkpoints(
        manifest)
    cfg = load_config(str(snapshot))
    parsed_root = Path(parsed_dir or cfg.data.parsed_dir)
    esm_root = Path(esm_cache_dir or cfg.cache.dir)
    if valid_ref is None:
        valid_ref = manifest.parent / "tau_sweep_valid_k25" / "sde_tau1.0"
    valid_ref = Path(valid_ref)
    selected_stages = [str(s) for s in stages]
    id_size_int = int(id_size)
    M = len(checkpoints)
    statuses: dict[str, Any] = {}
    if reuse_cohorts_from is not None:
        import_frozen_cohorts(
            reuse_cohorts_from, out_root, id_size=id_size_int,
            stages=selected_stages)
    train_meta: dict[str, Any] | None = None
    valid_meta: dict[str, Any] | None = None
    if "id" in selected_stages or "denovo" in selected_stages or (
        "sumo" in selected_stages
    ):
        train_meta = _load_parsed_meta(parsed_root, "train")
        valid_meta = _load_parsed_meta(parsed_root, "valid")

    # ---- Rung 1: ID train subset -------------------------------------
    if "id" in selected_stages:
        assert train_meta is not None and valid_meta is not None
        run_dir = out_root / _id_run_name(id_size_int)
        if not force and _run_ready(
            run_dir, need_calibration=True, expected_n=id_size_int,
            M=M, K=int(num_samples), tau=float(tau),
        ):
            statuses["id"] = "reused"
            print(f"[SHIFT:run] REUSE {run_dir.name}")
        else:
            specs = prepare_id_subset(
                cfg=cfg, parsed_dir=parsed_root, esm_cache_dir=esm_root,
                out_root=out_root, train_meta=train_meta,
                valid_meta=valid_meta, seed=int(seed), force=force,
                id_size=id_size_int)
            if len(specs) != id_size_int:
                raise RuntimeError(
                    f"ID subset has {len(specs)} chains, expected "
                    f"{id_size_int}")
            train_pool = cache_pool_name(cfg, "train")
            reader = DedupESMCacheReader(
                str(esm_root), train_pool, drop_pages=False)
            archives = evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=specs,
                esm_reader=reader, out_dir=run_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(tau), eta=float(eta), steps=int(steps),
                seed=int(seed), split="id_train")
            run_ensemble_analysis(
                run_dir, archives, manifest=manifest, split="id_train")
            run_calibration(
                run_dir, manifest=manifest, n_boot=int(n_boot),
                seed=int(seed))
            statuses["id"] = "ran"

    # ---- Rung 3: post-2023 de novo cohort ----------------------------
    if "denovo" in selected_stages:
        assert train_meta is not None and valid_meta is not None
        run_dir = out_root / "denovo_far_ood"
        manifest_doc = construct_denovo_cohort(
            out_root=out_root, parsed_dir=parsed_root, cfg=cfg,
            target_n=int(denovo_n),
            force=(False if reuse_cohorts_from is not None else force))
        n_denovo = int(manifest_doc.get("n") or 0)
        if not force and _run_ready(
            run_dir, need_calibration=True, expected_n=n_denovo,
            M=M, K=int(num_samples), tau=float(tau),
        ):
            statuses["denovo"] = "reused"
            print("[SHIFT:run] REUSE denovo_far_ood")
        else:
            records = list(manifest_doc.get("records") or [])
            seqs = [str(r["sequence"]) for r in records]
            cache_pool = "denovo_mono_L30-128_mf0.1"
            cache_dir = out_root / "denovo_esm_cache"
            embed_sequences_to_cache(
                seqs, cache_dir, cache_pool, cfg=cfg, overwrite=force)
            reader = DedupESMCacheReader(
                str(cache_dir), cache_pool, drop_pages=False)
            specs = denovo_specs(out_root, records)
            missing = [
                s.protein_id for s in specs
                if sequence_checksum(s.seq) not in reader
            ]
            if missing:
                raise RuntimeError(
                    f"Missing de novo embeddings for {missing[:3]}")
            archives = evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=specs,
                esm_reader=reader, out_dir=run_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(tau), eta=float(eta), steps=int(steps),
                seed=int(seed), split="denovo")
            run_ensemble_analysis(
                run_dir, archives, manifest=manifest, split="denovo")
            run_calibration(
                run_dir, manifest=manifest, n_boot=int(n_boot),
                seed=int(seed))
            statuses["denovo"] = "ran"

    # ---- Rung 4: shuffled control ------------------------------------
    if "shuffled" in selected_stages:
        assert valid_meta is not None
        run_dir = out_root / "shuffled_controls"
        manifest_path = out_root / "shuffled_50.json"
        if (force and reuse_cohorts_from is None) or not manifest_path.is_file():
            valid_records = [
                r for r in valid_meta["records"]
                if record_passes_monomer_filter(r)
            ]
            controls = build_shuffled_controls(
                valid_records, n=int(shuffled_n), seed=int(seed))
            _write_json(manifest_path, {
                "format": "foldit-shift-shuffled-v1",
                "created_at": _utcnow(),
                "seed": int(seed),
                "n": len(controls),
                "max_identity_to_original": float(max(
                    c["identity_to_original"] for c in controls)),
                "records": controls,
            })
        else:
            controls = list(
                _read_json(manifest_path).get("records") or [])
        if not force and _run_ready(
            run_dir, need_calibration=False,
            expected_n=len(controls), M=M, K=int(num_samples),
            tau=float(tau),
        ):
            statuses["shuffled"] = "reused"
            print("[SHIFT:run] REUSE shuffled_controls")
        else:
            seqs = [str(c["shuffled_seq"]) for c in controls]
            cache_pool = "shuffled_mono_L30-128_mf0.1"
            cache_dir = out_root / "shuffled_esm_cache"
            embed_sequences_to_cache(
                seqs, cache_dir, cache_pool, cfg=cfg, overwrite=force)
            reader = DedupESMCacheReader(
                str(cache_dir), cache_pool, drop_pages=False)
            specs: list[ProteinSpec] = []
            for c in controls:
                length = int(c["length"])
                specs.append(ProteinSpec(
                    protein_id=str(c["id"]),
                    chain=str(c.get("chain", "")),
                    seq=str(c["shuffled_seq"]),
                    coords=np.zeros((length, 3), dtype=np.float32),
                    mask=np.ones(length, dtype=np.float32),
                    has_truth=False,
                ))
            missing = [
                s.protein_id for s in specs
                if sequence_checksum(s.seq) not in reader
            ]
            if missing:
                raise RuntimeError(
                    f"Missing shuffled embeddings for {missing[:3]}")
            archives = evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=specs,
                esm_reader=reader, out_dir=run_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(tau), eta=float(eta), steps=int(steps),
                seed=int(seed), split="shuffled")
            run_ensemble_analysis(
                run_dir, archives, manifest=manifest, split="shuffled")
            statuses["shuffled"] = "ran"

    # ---- SUMO-1 flexibility case study -------------------------------
    if "sumo" in selected_stages:
        assert train_meta is not None and valid_meta is not None
        sumo_manifest = prepare_sumo_nmr(
            out_root=out_root, parsed_dir=parsed_root, cfg=cfg,
            force=(False if reuse_cohorts_from is not None else force))
        seq = str(sumo_manifest["sequence"])
        cache_pool = "sumo1_mono_L30-128_mf0.1"
        cache_dir = out_root / "sumo1_nmr" / "esm_cache"
        embed_sequences_to_cache(
            [seq], cache_dir, cache_pool, cfg=cfg, overwrite=force)
        reader = DedupESMCacheReader(
            str(cache_dir), cache_pool, drop_pages=False)
        with np.load(
            out_root / "sumo1_nmr" / "nmr_models.npz",
            allow_pickle=False,
        ) as data:
            nmr_models = np.asarray(data["models"], dtype=np.float32)
            medoid_idx = int(
                np.asarray(data["nmr_medoid_index"]).reshape(-1)[0])
        gt = nmr_models[medoid_idx]
        spec = ProteinSpec(
            protein_id=SUMO1_PDB_ID,
            chain=SUMO1_CHAIN,
            seq=seq,
            coords=np.asarray(gt, dtype=np.float32),
            mask=np.ones(int(gt.shape[0]), dtype=np.float32),
            has_truth=True,
        )
        sumo_status: dict[str, str] = {}
        for t_val in tau_values:
            tau_dir = (
                out_root / "sumo1_nmr" / f"tau_{float(t_val):g}")
            if not force and _sumo_tau_ready(tau_dir, M):
                sumo_status[f"{float(t_val):g}"] = "reused"
                print(
                    f"[SHIFT:run] REUSE sumo1 tau={float(t_val):g}")
                continue
            evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=[spec],
                esm_reader=reader, out_dir=tau_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(t_val), eta=float(eta), steps=int(steps),
                seed=int(seed), split=f"sumo1_tau{float(t_val):g}")
            sumo_status[f"{float(t_val):g}"] = "ran"
        analyze_sumo(out_root, tau_values=tau_values)
        statuses["sumo"] = sumo_status

    run_manifest = {
        "format": "foldit-shift-ladder-run-manifest-v1",
        "created_at": _utcnow(),
        "finished_at": _utcnow(),
        "manifest": str(manifest),
        "out_root": str(out_root),
        "valid_ref": str(valid_ref),
        "parsed_dir": str(parsed_root),
        "esm_cache_dir": str(esm_root),
        "params": {
            "M": M, "K": int(num_samples), "steps": int(steps),
            "sampler": "sde", "tau": float(tau), "eta": float(eta),
            "seed": int(seed), "cutoff": LADDER_CUTOFF,
            "id_size": int(id_size_int), "denovo_n": int(denovo_n),
            "shuffled_n": int(shuffled_n),
            "sumo1_taus": [float(t) for t in tau_values],
            "reuse_cohorts_from": (
                str(reuse_cohorts_from)
                if reuse_cohorts_from is not None else None),
        },
        "stages": statuses,
    }
    _write_json(out_root / "shift_manifest.json", run_manifest)
    summary: dict[str, Any] = {}
    if build_report:
        summary = build_shift_ladder_report(
            out_root=out_root, valid_ref=valid_ref,
            n_boot=int(n_boot), seed=int(seed))
    return summary if summary else run_manifest


def build_shift_ladder_report(
    *,
    out_root: Path | str,
    valid_ref: Path | str | None = None,
    n_boot: int = LADDER_N_BOOT,
    seed: int = LADDER_SEED,
) -> dict[str, Any]:
    """``report`` mode: regenerate summary JSON/CSV artifacts on CPU."""
    out_root = Path(out_root)
    if valid_ref is None:
        valid_ref = (
            out_root.parent / "tau_sweep_valid_k25" / "sde_tau1.0")
    if (out_root / "sumo1_nmr" / "nmr_models.npz").is_file():
        analyze_sumo(out_root)
    else:
        print(
            "[SHIFT:report] warning: SUMO-1 NMR models missing; skipping "
            "sumo1_flexibility.json")
    summary = summarize_shift_ladder(
        out_root=out_root, valid_ref=Path(valid_ref),
        n_boot=int(n_boot), seed=int(seed))
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run", help="Build rungs, run evaluations, then report")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--out-dir", type=Path, required=True)
    run_p.add_argument("--valid-ref", type=Path, default=None)
    run_p.add_argument("--parsed-dir", type=Path, default=None)
    run_p.add_argument("--esm-cache-dir", type=Path, default=None)
    run_p.add_argument(
        "--reuse-cohorts-from", type=Path, default=None,
        help=("read-only source shift dir for frozen denovo/sumo cohorts "
              "(skips live RCSB queries)"))
    run_p.add_argument(
        "--stages", nargs="+",
        default=["id", "denovo", "shuffled", "sumo"],
        choices=["id", "denovo", "shuffled", "sumo"])
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument(
        "--no-report", action="store_true", default=False)
    run_p.add_argument("--num-samples", type=int, default=LADDER_K)
    run_p.add_argument("--steps", type=int, default=LADDER_STEPS)
    run_p.add_argument("--tau", type=float, default=LADDER_TAU)
    run_p.add_argument("--eta", type=float, default=LADDER_ETA)
    run_p.add_argument("--seed", type=int, default=LADDER_SEED)
    run_p.add_argument("--id-size", type=int, default=ID_SUBSET_SIZE)
    run_p.add_argument("--denovo-n", type=int, default=DENOVO_TARGET_N)
    run_p.add_argument("--shuffled-n", type=int, default=SHUFFLED_N)
    run_p.add_argument(
        "--sumo-taus", type=float, nargs="+",
        default=list(SUMO1_TAUS))
    run_p.add_argument("--n-boot", type=int, default=LADDER_N_BOOT)

    rep_p = sub.add_parser(
        "report", help="Regenerate summary artifacts on CPU")
    rep_p.add_argument("--out-dir", type=Path, required=True)
    rep_p.add_argument("--valid-ref", type=Path, default=None)
    rep_p.add_argument("--n-boot", type=int, default=LADDER_N_BOOT)
    rep_p.add_argument("--seed", type=int, default=LADDER_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        run_shift_ladder(
            manifest=args.manifest,
            out_root=args.out_dir,
            valid_ref=args.valid_ref,
            parsed_dir=args.parsed_dir,
            esm_cache_dir=args.esm_cache_dir,
            reuse_cohorts_from=args.reuse_cohorts_from,
            stages=args.stages,
            force=args.force,
            build_report=not args.no_report,
            num_samples=args.num_samples,
            steps=args.steps,
            tau=args.tau,
            eta=args.eta,
            seed=args.seed,
            id_size=args.id_size,
            denovo_n=args.denovo_n,
            shuffled_n=args.shuffled_n,
            tau_values=args.sumo_taus,
            n_boot=args.n_boot,
        )
    elif args.command == "report":
        summary = build_shift_ladder_report(
            out_root=args.out_dir,
            valid_ref=args.valid_ref,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        print(
            f"[SHIFT:report] wrote summary for "
            f"{len(summary.get('rungs') or {})} rungs to {args.out_dir}")


if __name__ == "__main__":
    main()
