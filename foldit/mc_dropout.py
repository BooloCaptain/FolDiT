"""Locked-mask MC Dropout virtual ensembles for matched-budget UQ baselines.

A :class:`LockedMCDropoutContext` wraps an already-evaluated model and turns
every active ``nn.Dropout`` site into a deterministic, spatially locked
dropout mask.  For a given ``mask_seed`` and ``(module, shape_without_batch)``
one Bernoulli mask is sampled once and reused for every forward call, so a
virtual ensemble member shares identical weights ``w_m``:

* across all 200 SDE integration steps of a rollout, and
* across all ``K`` draws in the batch (the mask broadcasts over the batch /
  draw axis).

All non-dropout layers remain strictly in ``eval()`` mode and the original
training flags plus the exact hook set are restored on context exit.

The functional ``F.dropout`` in ``MiniSimpleFoldDiT.project_esm`` is exposed
as the ``esm_drop`` :class:`torch.nn.Dropout` module so that no dropout site
can be silently skipped by the hook mechanism.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

LOCKED_MASK_SCALE_EPS = 1e-6


def _mask_seed_int(mask_seed: int, key: str) -> int:
    """Derive a stable 63-bit generator seed from ``mask_seed`` and ``key``."""
    digest = hashlib.blake2b(
        f"{int(mask_seed)}:{key}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") % (2**63 - 1)


def _draw_locked_mask(
    mask_seed: int,
    module_name: str,
    shape: tuple[int, ...],
    p: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Deterministic inverted-dropout mask of ``shape`` (no batch axis)."""
    p_value = float(p)
    if p_value <= 0.0:
        return torch.ones(shape, device=device, dtype=dtype)
    if p_value >= 1.0:
        return torch.zeros(shape, device=device, dtype=dtype)
    rng = np.random.default_rng(
        _mask_seed_int(mask_seed, f"{module_name}:{tuple(shape)}"))
    keep = rng.random(shape, dtype=np.float32) >= p_value
    scale = 1.0 / max(1.0 - p_value, LOCKED_MASK_SCALE_EPS)
    values = keep.astype(np.float32) * np.float32(scale)
    return torch.from_numpy(values).to(device=device, dtype=dtype)


def dropout_modules(model: nn.Module) -> list[tuple[str, nn.Dropout]]:
    """Return ``(module_path, module)`` for every active ``nn.Dropout``."""
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Dropout) and float(module.p) > 0.0
    ]


def audit_dropout(model: nn.Module) -> dict[str, Any]:
    """Return a JSON-serializable dropout-site audit for ``model``."""
    modules = dropout_modules(model)
    return {
        "n_dropout_modules": len(modules),
        "modules": [
            {"path": name, "p": float(module.p)}
            for name, module in modules
        ],
        "max_p": max((float(m.p) for _, m in modules), default=0.0),
        "min_p": min((float(m.p) for _, m in modules), default=0.0),
    }


class LockedMCDropoutContext:
    """Context manager applying locked Bernoulli masks to all dropout sites."""

    def __init__(self, model: nn.Module, seed: int):
        self.model = model
        self.mask_seed = int(seed)
        self._saved_training: list[tuple[nn.Module, bool]] = []
        self._handles: list[Any] = []
        self._masks: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}
        self._entered = False

    @property
    def masks(self) -> dict[tuple[str, tuple[int, ...]], torch.Tensor]:
        """Locked masks keyed by ``(module_path, shape_without_batch)``."""
        return dict(self._masks)

    def _make_hook(self, name: str, p: float):
        def hook(
            _module: nn.Module, _inputs: Any, output: torch.Tensor
        ) -> torch.Tensor:
            if not isinstance(output, torch.Tensor) or output.ndim < 2:
                return output
            shape = tuple(int(dim) for dim in output.shape[1:])
            key = (name, shape)
            mask = self._masks.get(key)
            if (
                mask is None
                or mask.device != output.device
                or mask.dtype != output.dtype
            ):
                mask = _draw_locked_mask(
                    self.mask_seed,
                    name,
                    shape,
                    p,
                    device=output.device,
                    dtype=output.dtype,
                )
                self._masks[key] = mask
            return output * mask

        return hook

    def __enter__(self) -> "LockedMCDropoutContext":
        if self._entered:
            raise RuntimeError("LockedMCDropoutContext is not re-entrant")
        self._saved_training = [
            (module, bool(module.training))
            for module in self.model.modules()
        ]
        self.model.eval()
        for name, module in dropout_modules(self.model):
            self._handles.append(
                module.register_forward_hook(
                    self._make_hook(name, float(module.p))))
        self._entered = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module, was_training in self._saved_training:
            module.training = was_training
        self._saved_training.clear()
        self._entered = False


def _save_member_archive(
    model_dir: Path,
    *,
    pred_list: Sequence[np.ndarray],
    valid_list: Sequence[np.ndarray],
    truth_list: Sequence[np.ndarray],
    lddt_smooth_list: Sequence[np.ndarray],
    lddt_hard_list: Sequence[np.ndarray],
    rmsf_list: Sequence[np.ndarray],
    tm_list: Sequence[np.ndarray],
    medoid_list: Sequence[int],
    records: Sequence[dict[str, Any]],
    K: int,
    checkpoint: str,
    seed: int,
    mask_seed: int,
) -> Path:
    l_max = max(int(r["length"]) for r in records)
    n_rec = len(records)
    coords = np.zeros((n_rec, K, l_max, 3), dtype=np.float32)
    valid_arr = np.zeros((n_rec, l_max), dtype=np.float32)
    true_arr = np.zeros((n_rec, l_max, 3), dtype=np.float32)
    lddt_s_arr = np.zeros((n_rec, K, l_max), dtype=np.float32)
    lddt_h_arr = np.zeros((n_rec, K, l_max), dtype=np.float32)
    rmsf_arr = np.zeros((n_rec, l_max), dtype=np.float32)
    tm_arr = np.zeros((n_rec, K), dtype=np.float32)
    for i, rec in enumerate(records):
        length = int(rec["length"])
        coords[i, :, :length] = pred_list[i]
        valid_arr[i, :length] = valid_list[i]
        true_arr[i, :length] = truth_list[i]
        lddt_s_arr[i, :, :length] = lddt_smooth_list[i]
        lddt_h_arr[i, :, :length] = lddt_hard_list[i]
        rmsf_arr[i, :length] = rmsf_list[i]
        tm_arr[i] = tm_list[i]
    model_dir.mkdir(parents=True, exist_ok=True)
    archive_path = model_dir / "samples.npz"
    np.savez_compressed(
        archive_path,
        coords=coords,
        valid=valid_arr,
        true=true_arr,
        lddt_smooth=lddt_s_arr,
        lddt_hard=lddt_h_arr,
        rmsf=rmsf_arr,
        tm_vs_true=tm_arr,
        medoid=np.asarray(medoid_list, dtype=np.int32),
        ids=np.array([str(r["id"]) for r in records]),
        chains=np.array([str(r["chain"]) for r in records]),
        lengths=np.array([int(r["length"]) for r in records],
                         dtype=np.int64),
        checkpoint=str(checkpoint),
        seed=np.int64(seed),
        mask_seed=np.int64(mask_seed),
    )
    meta_keys = {"id", "chain", "length", "medoid"}
    numeric_keys = sorted(
        k for k in records[0]
        if k not in meta_keys
        and isinstance(records[0][k], (int, float))
    )
    summary: dict[str, Any] = {
        key: float(np.nanmean([float(r.get(key, np.nan))
                               for r in records]))
        for key in numeric_keys
    }
    summary.update({
        "n_proteins": n_rec,
        "K": int(K),
        "mask_seed": int(mask_seed),
        "seed": int(seed),
        "checkpoint": str(checkpoint),
    })
    with open(model_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    return archive_path


@torch.no_grad()
def run_mc_dropout_eval(
    cfg: Any,
    checkpoint_path: Path | str,
    out_dir: Path | str,
    *,
    M: int = 10,
    K: int = 25,
    split: str = "valid",
    sampler: str = "sde",
    tau: float = 1.0,
    eta: float = 0.05,
    steps: int = 200,
    seed: int = 42,
    base_mask_seed: int = 42,
    max_proteins: int | None = None,
    batch_size: int = 8,
    device: torch.device | None = None,
    max_batch_sequences: int = 500,
) -> list[Path]:
    """Evaluate ``M`` locked-mask virtual members x ``K`` draws on ``split``."""
    from .cache import cache_pool_name, open_cache_reader
    from .config import resolve_split_filters
    from .data import ProteinFlowMonomerDataset, collate_fn
    from .evaluate import _protein_metrics, load_model_from_checkpoint
    from .flow import (
        make_protein_generators,
        resolve_sampling_batch,
        sample,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    cutoff = float(cfg.flow.lddt_cutoff)
    thresholds = tuple(float(c) for c in cfg.flow.lddt_thresholds)
    reader = open_cache_reader(
        cfg.cache.dir, cache_pool_name(cfg, split), drop_pages=False)
    ds = ProteinFlowMonomerDataset(cfg, split, cache_reader=reader)
    if max_proteins is None and split == cfg.data.val_split:
        max_proteins = 134
    if max_proteins is not None:
        ds.records = ds.records[:int(max_proteins)]
    n_proteins = len(ds)
    effective_batch_size = resolve_sampling_batch(
        n_proteins, K, batch_size=batch_size,
        max_batch_sequences=max_batch_sequences)
    if effective_batch_size != batch_size:
        print(f"[MC-DROP] sampling batch cap: batch_size {batch_size} -> "
              f"{effective_batch_size} proteins "
              f"(B={effective_batch_size * K} <= {max_batch_sequences})")
    filters = resolve_split_filters(cfg, split)
    fixed_len = filters.get("max_len")
    if fixed_len is None or int(fixed_len) <= 0:
        fixed_len = max(
            (ds.get_length(i) for i in range(n_proteins)), default=0)
    fixed_len = int(fixed_len) if n_proteins else None
    archives: list[Path] = []
    audit = None
    for member in range(int(M)):
        mask_seed = int(base_mask_seed) + int(member)
        member_seed = int(seed) + int(member)
        np.random.seed(member_seed)
        torch.manual_seed(member_seed)
        model = load_model_from_checkpoint(
            cfg, str(checkpoint_path), device)
        if audit is None:
            audit = audit_dropout(model)
        model_dir = out_dir / f"model_{member:02d}"
        records: list[dict[str, Any]] = []
        pred_list: list[np.ndarray] = []
        valid_list: list[np.ndarray] = []
        truth_list: list[np.ndarray] = []
        lddt_s_list: list[np.ndarray] = []
        lddt_h_list: list[np.ndarray] = []
        rmsf_list: list[np.ndarray] = []
        tm_list: list[np.ndarray] = []
        medoid_list: list[int] = []
        with LockedMCDropoutContext(model, mask_seed):
            for start in range(0, n_proteins, int(effective_batch_size)):
                idxs = list(range(
                    start, min(start + int(effective_batch_size),
                               n_proteins)))
                batch = collate_fn(
                    [ds[i] for i in idxs], cfg.data.pad_multiple,
                    fixed_len)
                esm_emb = batch["esm_emb"].view(
                    torch.bfloat16).to(device)
                valid = batch["mask_1d"].to(device)
                use_amp = (
                    device.type == "cuda"
                    and bool(cfg.training.amp))
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    tokens = model.encode_sequence(esm_emb, valid)
                protein_gens = make_protein_generators(
                    member_seed, idxs, device)
                pred = sample(
                    model, tokens, valid, cfg,
                    num_samples=int(K), sampler=sampler,
                    tau=float(tau), eta=float(eta), steps=int(steps),
                    protein_generators=protein_gens,
                    noise_length=fixed_len)
                pred_np = pred.float().cpu().numpy()
                for b, idx in enumerate(idxs):
                    length = int(batch["lengths"][b])
                    v = batch["mask_1d"][b, :length].numpy()
                    true = batch["coords"][b, :length].numpy()
                    true = np.where(v[:, None] > 0, true, 0.0)
                    samples_full = [
                        pred_np[b, k, :length] for k in range(int(K))]
                    metric, extras = _protein_metrics(
                        samples_full, true, v, cutoff=cutoff,
                        thresholds=thresholds)
                    metric["id"] = ds.records[idx]["file"]
                    metric["chain"] = ds.records[idx]["chain"]
                    metric["length"] = int(length)
                    metric["medoid"] = int(extras["medoid"])
                    records.append(metric)
                    pred_list.append(
                        pred_np[b, :, :length].astype(np.float32))
                    valid_list.append(v.astype(np.float32))
                    truth_list.append(true.astype(np.float32))
                    lddt_s_list.append(np.asarray(
                        extras["lddt_smooth"], dtype=np.float32))
                    lddt_h_list.append(np.asarray(
                        extras["lddt_hard"], dtype=np.float32))
                    rmsf_list.append(np.asarray(
                        extras["rmsf"], dtype=np.float32))
                    tm_list.append(np.asarray(
                        extras["tms"], dtype=np.float32))
                    medoid_list.append(int(extras["medoid"]))
                print(f"[MC-DROP] member {member + 1}/{M} "
                      f"{min(start + int(effective_batch_size), n_proteins)}"
                      f"/{n_proteins}")
        archive = _save_member_archive(
            model_dir, pred_list=pred_list, valid_list=valid_list,
            truth_list=truth_list, lddt_smooth_list=lddt_s_list,
            lddt_hard_list=lddt_h_list, rmsf_list=rmsf_list,
            tm_list=tm_list, medoid_list=medoid_list, records=records,
            K=int(K), checkpoint=str(checkpoint_path), seed=int(seed),
            mask_seed=mask_seed)
        archives.append(archive)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meta = {
        "format": "foldit-mc-dropout-meta-v1",
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "M": int(M),
        "K": int(K),
        "N": int(n_proteins),
        "split": str(split),
        "sampler": str(sampler),
        "tau": float(tau),
        "eta": float(eta),
        "steps": int(steps),
        "seed": int(seed),
        "base_mask_seed": int(base_mask_seed),
        "mask_seeds": [int(base_mask_seed) + i for i in range(int(M))],
        "checkpoint": str(checkpoint_path),
        "dropout_audit": audit,
        "archives": [str(p) for p in archives],
    }
    with open(out_dir / "mc_dropout_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return archives


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-members", type=int, default=10)
    parser.add_argument("--num-samples", type=int, default=25)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--sampler", default="sde")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-mask-seed", type=int, default=42)
    parser.add_argument(
        "--max-proteins", type=int, default=None,
        help="protein cap (default: 134 on valid, all others on other splits)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--max-batch-sequences", type=int, default=500,
        help="cap on proteins_per_batch * num_samples (0 disables)")
    parser.add_argument(
        "--skip-analysis", action="store_true",
        help="skip ensemble --report-only and calibration post-processing")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    from .config import load_config

    args = _build_parser().parse_args(
        list(argv) if argv is not None else None)
    cfg = load_config(args.config)
    archives = run_mc_dropout_eval(
        cfg, args.checkpoint, args.out_dir,
        M=args.num_members, K=args.num_samples,
        split=args.split, sampler=args.sampler, tau=args.tau, eta=args.eta,
        steps=args.steps, seed=args.seed,
        base_mask_seed=args.base_mask_seed, max_proteins=args.max_proteins,
        batch_size=args.batch_size,
        max_batch_sequences=args.max_batch_sequences)
    if args.skip_analysis:
        return
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    cutoff = str(float(cfg.flow.lddt_cutoff))
    subprocess.run(
        [
            sys.executable, "-m", "foldit.ensemble",
            "--archives", *[str(path) for path in archives],
            "--out-dir", str(args.out_dir),
            "--cutoff", cutoff,
            "--split", str(args.split),
            "--report-only",
        ],
        check=True, cwd=str(repo_root), env=env)
    subprocess.run(
        [
            sys.executable, "-m", "foldit.calibration",
            "--ensemble-dir", str(args.out_dir),
            "--out-dir", str(Path(args.out_dir) / "calibration_report"),
            "--estimator", "unbiased",
            "--cutoff", cutoff,
            "--seed", str(int(args.seed)),
        ],
        check=True, cwd=str(repo_root), env=env)


if __name__ == "__main__":
    main()
