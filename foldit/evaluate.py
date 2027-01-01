"""K-sample evaluation and canonical metrics (JSON/NPZ only).

This module belongs to the compute layer: it never writes HTML and never
imports Plotly or any presentation helper.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch

from .cache import attach_cache
from .config import DEFAULT_CONFIG_PATH, Config, load_config
from .data import ProteinFlowMonomerDataset, collate_fn
from .flow import (
    DEFAULT_MAX_SAMPLING_SEQUENCES,
    make_protein_generators,
    per_residue_smooth_lddt,
    resolve_sampling_batch,
    sample,
)
from .metrics import (
    best_mirror_tm,
    bond_len_err,
    calculate_gdt_ts,
    calculate_steric_clashes,
    calculate_tm_score,
    chirality_right_pct,
    helix_labels_from_ca,
    kabsch_align,
    medoid_index,
    pairwise_tm,
    per_residue_lddt_hard,
    rmsd_after_alignment,
)
from .model import MiniSimpleFoldDiT
from .utils import EMA, pairwise_distances, strip_orig_mod


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy and Torch RNGs for reproducible sampling."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def load_model_from_checkpoint(cfg: Config, checkpoint_path: str,
                               device: torch.device) -> MiniSimpleFoldDiT:
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint '{checkpoint_path}' not found. Run training first: "
            f"python -m foldit.train --config <config>")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MiniSimpleFoldDiT(cfg)
    model.load_state_dict(strip_orig_mod(ckpt["model_state"]), strict=True)
    if ckpt.get("ema_state"):
        ema = EMA(model, decay=0.0)
        ema.load_state_dict(strip_orig_mod(ckpt["ema_state"]))
        ema.copy_to(model)
    return model.to(device).eval()


def _aleatoric_spread(samples: List[np.ndarray]) -> Dict[str, float]:
    K = len(samples)
    if K < 2:
        return {
            "pairwise_dist_std_mean_angstrom": float("nan"),
            "rmsf_mean_angstrom": float("nan"),
        }
    D = np.stack([pairwise_distances(s) for s in samples])
    mean = np.stack(samples).mean(axis=0)
    rmsf = float(np.sqrt(((np.stack(samples) - mean[None]) ** 2)
                         .sum(-1).mean(axis=0)).mean())
    return {
        "pairwise_dist_std_mean_angstrom": float(D.std(axis=0).mean()),
        "rmsf_mean_angstrom": rmsf,
    }


def _residue_confidence(
    samples_full: List[np.ndarray],
    true_full: np.ndarray,
    valid: np.ndarray,
    aligned: List[np.ndarray],
    *,
    cutoff: float = 15.0,
    thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth/hard per-residue lDDT [K, L] and ensemble RMSF [L]."""
    stack = np.stack(samples_full).astype(np.float32)
    v = valid > 0
    lddt_smooth = per_residue_smooth_lddt(
        torch.from_numpy(stack),
        torch.from_numpy(true_full.astype(np.float32))[None].expand(
            len(samples_full), -1, -1),
        torch.from_numpy(valid.astype(np.float32))[None].expand(
            len(samples_full), -1),
        cutoff=float(cutoff),
        thresholds=tuple(float(c) for c in thresholds),
    ).numpy()
    lddt_hard = per_residue_lddt_hard(
        stack, true_full, valid, cutoff=cutoff, thresholds=thresholds
    ).astype(np.float32)
    aligned_stack = np.stack(aligned).astype(np.float32)
    rmsf_valid = np.sqrt(
        ((aligned_stack - aligned_stack.mean(axis=0)) ** 2)
        .sum(-1).mean(axis=0))
    rmsf = np.zeros(len(v), dtype=np.float32)
    rmsf[v] = rmsf_valid
    lddt_smooth = np.where(v[None], lddt_smooth, 0.0).astype(np.float32)
    lddt_hard = np.where(v[None], lddt_hard, 0.0).astype(np.float32)
    return lddt_smooth, lddt_hard, rmsf


def _protein_metrics(
    samples_full: List[np.ndarray],
    true_full: np.ndarray,
    valid: np.ndarray,
    *,
    cutoff: float = 15.0,
    thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Canonical scalar metrics plus per-residue confidence for one protein."""
    v = valid > 0
    t = true_full[v]
    samples = [s[v] for s in samples_full]
    tms = np.array([calculate_tm_score(kabsch_align(t, s), t)
                    for s in samples])
    tm_mat = pairwise_tm(samples)
    medoid = medoid_index(tm_mat) if len(samples) > 1 else 0
    out: Dict[str, Any] = {
        "tm_mean": float(tms.mean()),
        "tm_medoid": float(tms[medoid]),
        "tm_oracle": float(tms.max()),
        "tm_std": float(tms.std()) if len(samples) > 1 else 0.0,
    }
    mir, flips = [], 0
    for k, s in enumerate(samples):
        _direct, best_tm, flipped = best_mirror_tm(
            s, t, tm_direct=float(tms[k]))
        mir.append(best_tm)
        flips += int(flipped)
    out["tm_mirror_inv_mean"] = float(np.mean(mir))
    out["mirror_flip_pct"] = 100.0 * flips / len(samples)
    s0 = kabsch_align(t, samples[medoid])
    out["gdt_ts"] = calculate_gdt_ts(s0, t)
    out["rmsd_medoid_angstrom"] = rmsd_after_alignment(s0, t)
    out["clash_excess_per_res_angstrom"] = calculate_steric_clashes(
        samples[medoid])
    out["bond_len_err_angstrom"] = bond_len_err(samples_full[medoid], valid)
    out["chirality_right_pct"] = chirality_right_pct(
        samples_full[medoid], v, helix_labels_from_ca(true_full, v))
    aligned = [kabsch_align(samples[medoid], s) for s in samples]
    out.update(_aleatoric_spread(aligned))
    lddt_smooth, lddt_hard, rmsf = _residue_confidence(
        samples_full, true_full, valid, aligned,
        cutoff=cutoff, thresholds=thresholds)
    if v.any():
        out["lddt_ca_smooth_medoid"] = float(
            lddt_smooth[medoid][v].mean())
        out["lddt_ca_hard_medoid"] = float(lddt_hard[medoid][v].mean())
        out["lddt_ca_hard_mean"] = float(lddt_hard[:, v].mean())
    else:
        out["lddt_ca_smooth_medoid"] = float("nan")
        out["lddt_ca_hard_medoid"] = float("nan")
        out["lddt_ca_hard_mean"] = float("nan")
    extras = {
        "medoid": medoid,
        "lddt_smooth": lddt_smooth,
        "lddt_hard": lddt_hard,
        "rmsf": rmsf,
        "tms": tms,
    }
    return out, extras


@torch.no_grad()
def evaluate(cfg: Config, checkpoint_path: Optional[str] = None,
             num_samples: Optional[int] = None, sampler: Optional[str] = None,
             tau: Optional[float] = None, sample_steps: Optional[int] = None,
             eta: Optional[float] = None,
             device: Optional[torch.device] = None,
             max_proteins: Optional[int] = None,
             output_dir: Optional[str] = None,
             save_samples: Optional[bool] = None,
             split: Optional[str] = None,
             batch_size: int = 8,
             seed: Optional[int] = None,
             deduplicate: Optional[bool] = None,
             max_batch_sequences: int = DEFAULT_MAX_SAMPLING_SEQUENCES
             ) -> Dict:
    device = device or torch.device(
        cfg.device if torch.cuda.is_available() or cfg.device == "cpu"
        else "cpu")
    if save_samples is None:
        save_samples = bool(cfg.evaluation.save_samples)
    K = int(num_samples if num_samples is not None
            else cfg.evaluation.num_samples)
    sampler = sampler or (cfg.evaluation.sampler or cfg.flow.sampler)
    tau = tau if tau is not None else (
        cfg.evaluation.tau if cfg.evaluation.tau >= 0 else cfg.flow.tau)
    steps = int(sample_steps if sample_steps is not None
                else cfg.flow.eval_sample_steps)
    eta_value = float(cfg.flow.sde_eta if eta is None else eta)
    split = split or cfg.evaluation.split or cfg.data.val_split
    base_seed = int(seed) if seed is not None else 0
    if seed is not None:
        _seed_everything(int(seed))
    ckpt_path = checkpoint_path or cfg.evaluation.checkpoint_path or str(
        Path(cfg.training.output_dir) / "best.pt")
    cutoff = float(cfg.flow.lddt_cutoff)
    thresholds = tuple(float(c) for c in cfg.flow.lddt_thresholds)
    model = load_model_from_checkpoint(cfg, ckpt_path, device)
    ds = ProteinFlowMonomerDataset(cfg, split, deduplicate=deduplicate)
    ds = attach_cache(ds, cfg, split)
    if max_proteins is None and split == cfg.data.val_split:
        max_proteins = cfg.evaluation.max_proteins
    if max_proteins is not None:
        ds.records = ds.records[:int(max_proteins)]
    effective_batch_size = resolve_sampling_batch(
        len(ds), K, batch_size=batch_size,
        max_batch_sequences=max_batch_sequences)
    if effective_batch_size != batch_size:
        print(f"[EVAL] sampling batch cap: batch_size {batch_size} -> "
              f"{effective_batch_size} proteins "
              f"(B={effective_batch_size * K} <= {max_batch_sequences})")
    max_pad_len = max(
        (int(r.get("length", 0)) for r in ds.records), default=0)
    noise_length = None
    if max_pad_len > 0:
        pad_multiple = max(int(cfg.data.pad_multiple), 1)
        noise_length = (
            (max_pad_len + pad_multiple - 1) // pad_multiple
        ) * pad_multiple
    tag = f"{sampler}_tau{tau:g}" if sampler == "sde" else sampler
    out_dir = Path(output_dir or cfg.evaluation.output_dir or
                   str(Path(cfg.training.output_dir) /
                       f"eval_{split}_{tag}_S{steps}_M{K}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EVAL] split={split}, {len(ds)} proteins x K={K}, "
          f"sampler={sampler}, tau={tau:g}, steps={steps} -> {out_dir}")

    all_metrics: List[Dict] = []
    saved_preds, saved_valid, saved_true = [], [], []
    saved_lddt_smooth, saved_lddt_hard = [], []
    saved_rmsf, saved_medoid, saved_tm = [], [], []
    t_all = time.time()
    for start in range(0, len(ds), effective_batch_size):
        idxs = list(range(
            start, min(start + effective_batch_size, len(ds))))
        batch = collate_fn([ds[i] for i in idxs], cfg.data.pad_multiple)
        esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
        valid = batch["mask_1d"].to(device)
        with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=device.type == "cuda" and cfg.training.amp):
            tokens = model.encode_sequence(esm_emb, valid)
        protein_gens = make_protein_generators(base_seed, idxs, device)
        pred = sample(model, tokens, valid, cfg, num_samples=K,
                      sampler=sampler, tau=tau, eta=eta, steps=steps,
                      protein_generators=protein_gens,
                      noise_length=noise_length)
        pred = pred.float().cpu().numpy()
        for b in range(pred.shape[0]):
            idx = start + b
            L = batch["lengths"][b]
            v = batch["mask_1d"][b, :L].numpy()
            true = batch["coords"][b, :L].numpy()
            true = np.where(v[:, None] > 0, true, 0.0)
            samples_full = [pred[b, k, :L] for k in range(K)]
            m, extras = _protein_metrics(
                samples_full, true, v, cutoff=cutoff, thresholds=thresholds)
            m["id"] = ds.records[idx]["file"]
            m["chain"] = ds.records[idx]["chain"]
            m["length"] = int(L)
            m["medoid"] = int(extras["medoid"])
            all_metrics.append(m)
            if save_samples:
                saved_preds.append(pred[b, :, :L])
                saved_valid.append(v > 0)
                saved_true.append(true)
                saved_lddt_smooth.append(extras["lddt_smooth"])
                saved_lddt_hard.append(extras["lddt_hard"])
                saved_rmsf.append(extras["rmsf"])
                saved_medoid.append(extras["medoid"])
                saved_tm.append(extras["tms"])
        print(
            f"[EVAL] {min(start + effective_batch_size, len(ds))}/{len(ds)} "
            f"({time.time() - t_all:.0f}s)")

    if not all_metrics:
        raise RuntimeError("No proteins were evaluated.")
    meta_keys = {"id", "chain", "length", "medoid"}
    keys = [k for k in all_metrics[0] if k not in meta_keys]
    summary = {k: float(np.nanmean([m[k] for m in all_metrics]))
               for k in keys}
    summary.update({"n_proteins": len(all_metrics),
                    "sampler": sampler, "tau": tau, "eta": eta_value,
                    "K": K, "steps": steps,
                    "batch_size": int(effective_batch_size),
                    "max_batch_sequences": int(max_batch_sequences),
                    "split": split, "checkpoint": str(ckpt_path),
                    "seconds_per_protein": (time.time() - t_all)
                    / max(len(all_metrics), 1)})
    if seed is not None:
        summary["seed"] = int(seed)
    print("[EVAL] summary:")
    for k in sorted(summary):
        if isinstance(summary[k], float):
            print(f"    {k:28s} {summary[k]:.4f}")
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(out_dir / "per_protein.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2)

    if save_samples:
        L_max = max(len(s) for s in saved_valid)
        N = len(saved_preds)
        coords = np.zeros((N, K, L_max, 3), dtype=np.float32)
        valid_arr = np.zeros((N, L_max), dtype=np.float32)
        true_arr = np.zeros((N, L_max, 3), dtype=np.float32)
        lddt_smooth_arr = np.zeros((N, K, L_max), dtype=np.float32)
        lddt_hard_arr = np.zeros((N, K, L_max), dtype=np.float32)
        rmsf_arr = np.zeros((N, L_max), dtype=np.float32)
        tm_arr = np.zeros((N, K), dtype=np.float32)
        for i in range(N):
            L = saved_preds[i].shape[1]
            coords[i, :, :L] = saved_preds[i]
            valid_arr[i, :L] = saved_valid[i]
            true_arr[i, :L] = saved_true[i]
            lddt_smooth_arr[i, :, :L] = saved_lddt_smooth[i]
            lddt_hard_arr[i, :, :L] = saved_lddt_hard[i]
            rmsf_arr[i, :L] = saved_rmsf[i]
            tm_arr[i] = saved_tm[i]
        extra = {"seed": np.int64(seed)} if seed is not None else {}
        np.savez_compressed(
            out_dir / "samples.npz", coords=coords, valid=valid_arr,
            true=true_arr, lddt_smooth=lddt_smooth_arr,
            lddt_hard=lddt_hard_arr, rmsf=rmsf_arr, tm_vs_true=tm_arr,
            medoid=np.asarray(saved_medoid, dtype=np.int32),
            ids=np.array([m["id"] for m in all_metrics]),
            chains=np.array([m["chain"] for m in all_metrics]),
            lengths=np.array([m["length"] for m in all_metrics]),
            checkpoint=str(ckpt_path), **extra)
        print(f"[EVAL] saved {out_dir / 'samples.npz'}")
    print(f"[EVAL] saved summary + per_protein.json to {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampler", default=None,
                        choices=["sde", "ode"])
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-proteins", type=int, default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--save-samples",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="save samples.npz (default: evaluation.save_samples)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--max-batch-sequences", type=int,
        default=DEFAULT_MAX_SAMPLING_SEQUENCES,
        help="cap on proteins_per_batch * num_samples (0 disables)")
    parser.add_argument(
        "--deduplicate", action=argparse.BooleanOptionalAction,
        default=None,
        help="exact-sequence medoid deduplication (default: eval splits on)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    evaluate(cfg, checkpoint_path=args.checkpoint,
             num_samples=args.num_samples, sampler=args.sampler,
             tau=args.tau, sample_steps=args.steps, eta=args.eta,
             max_proteins=args.max_proteins, output_dir=args.out_dir,
             save_samples=args.save_samples, split=args.split,
             batch_size=args.batch_size, seed=args.seed,
             deduplicate=args.deduplicate,
             max_batch_sequences=args.max_batch_sequences)


if __name__ == "__main__":
    main()
