"""K-sample evaluation, canonical metrics, and evaluation reports."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import DEFAULT_CONFIG_PATH, Config, load_config
from .data import ProteinFlowMonomerDataset, collate_fn
from .flow import per_residue_smooth_lddt, sample
from .metrics import (
    bond_len_err,
    calculate_gdt_ts,
    calculate_steric_clashes,
    calculate_tm_score,
    chirality_right_pct,
    helix_labels_from_ca,
    kabsch_align,
    pairwise_tm,
    per_residue_lddt_hard,
    rmsd_after_alignment,
)
from .model import MiniSimpleFoldDiT
from .schema import (
    load_samples_archive,
    read_per_protein_json,
    read_summary_json,
)
from .train import EMA, attach_cache, strip_orig_mod
from .visualize import (
    select_indices,
    write_evaluation_report,
    write_protein_html,
)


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
    D = np.stack([np.linalg.norm(s[:, None] - s[None], axis=-1)
                  for s in samples])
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
    medoid = int(np.argmax(tm_mat.sum(axis=1))) if len(samples) > 1 else 0
    out: Dict[str, Any] = {
        "tm_mean": float(tms.mean()),
        "tm_medoid": float(tms[medoid]),
        "tm_oracle": float(tms.max()),
        "tm_std": float(tms.std()) if len(samples) > 1 else 0.0,
    }
    mir, flips = [], 0
    for k, s in enumerate(samples):
        tm_neg = calculate_tm_score(kabsch_align(t, -s), t)
        mir.append(max(float(tms[k]), tm_neg))
        flips += int(tm_neg > float(tms[k]))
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


def select_report_indices(
    per_protein: Sequence[Mapping[str, Any]], count: int
) -> List[int]:
    """Pick best, median and worst proteins plus an evenly spaced fill."""
    n = len(per_protein)
    if count <= 0 or n == 0:
        return []
    count = min(int(count), n)
    if count <= 3:
        return select_indices(n, count)
    keys = np.array(
        [float(m.get("tm_mean", float("nan"))) for m in per_protein]
    )
    order = np.argsort(np.where(np.isfinite(keys), keys, -np.inf))
    chosen: List[int] = []

    def add(idx: int) -> None:
        if 0 <= idx < n and idx not in chosen:
            chosen.append(int(idx))

    third = max(1, count // 3)
    for i in range(third):
        add(int(order[n - 1 - i]))
    mid = n // 2
    for i in range(third):
        add(int(order[int(np.clip(mid - third // 2 + i, 0, n - 1))]))
    for i in range(third):
        add(int(order[i]))
    if len(chosen) < count:
        for idx in select_indices(n, count):
            add(idx)
            if len(chosen) >= count:
                break
    if len(chosen) < count:
        for idx in range(n):
            add(idx)
            if len(chosen) >= count:
                break
    return chosen[:count]


def _per_protein_from_archive(
    archive: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Synthesize minimal per-protein records from a ``samples.npz``."""
    valid = archive["valid"]
    tm = archive["tm_vs_true"]
    rmsf = archive["rmsf"]
    lddt_smooth = archive["lddt_smooth"]
    lddt_hard = archive["lddt_hard"]
    medoid = archive["medoid"]
    out: List[Dict[str, Any]] = []
    for i in range(len(archive["ids"])):
        v = valid[i]
        rec: Dict[str, Any] = {
            "id": archive["ids"][i],
            "chain": archive["chains"][i],
            "length": int(archive["lengths"][i]),
            "medoid": int(medoid[i]),
        }
        if tm is not None and tm.shape[1] > 0:
            values = tm[i]
            rec["tm_mean"] = float(values.mean())
            rec["tm_oracle"] = float(values.max())
            rec["tm_std"] = float(values.std())
            rec["tm_medoid"] = float(values[int(medoid[i])])
        if rmsf is not None and v.any():
            rec["rmsf_mean_angstrom"] = float(rmsf[i][v].mean())
        if lddt_smooth is not None and v.any():
            rec["lddt_ca_smooth_medoid"] = float(
                lddt_smooth[i][int(medoid[i])][v].mean())
        if lddt_hard is not None and v.any():
            rec["lddt_ca_hard_medoid"] = float(
                lddt_hard[i][int(medoid[i])][v].mean())
            rec["lddt_ca_hard_mean"] = float(lddt_hard[i][:, v].mean())
        out.append(rec)
    return out


def _fill_derived_metrics(
    records: List[Dict[str, Any]], archive: Mapping[str, Any]
) -> None:
    """Backfill hard/smooth lDDT aggregates from archive arrays when absent."""
    valid = archive["valid"]
    medoid = archive["medoid"]
    lddt_smooth = archive["lddt_smooth"]
    lddt_hard = archive["lddt_hard"]
    if len(records) != len(valid):
        return
    for i, rec in enumerate(records):
        v = valid[i]
        if not v.any():
            continue
        med = int(medoid[i])
        if lddt_hard is not None:
            rec.setdefault(
                "lddt_ca_hard_mean", float(lddt_hard[i][:, v].mean()))
            rec.setdefault(
                "lddt_ca_hard_medoid", float(lddt_hard[i][med][v].mean()))
        if lddt_smooth is not None:
            rec.setdefault(
                "lddt_ca_smooth_medoid",
                float(lddt_smooth[i][med][v].mean()))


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
             visualize_proteins: Optional[int] = None,
             batch_size: int = 8,
             seed: Optional[int] = None,
             report: Optional[bool] = None,
             plotly_js: str = "directory",
             include_full_tables: bool = False) -> Dict:
    device = device or torch.device(
        cfg.device if torch.cuda.is_available() or cfg.device == "cpu"
        else "cpu")
    if save_samples is None:
        save_samples = bool(cfg.evaluation.save_samples)
    if report is None:
        report = True
    K = int(num_samples if num_samples is not None
            else cfg.evaluation.num_samples)
    sampler = sampler or (cfg.evaluation.sampler or cfg.flow.sampler)
    tau = tau if tau is not None else (
        cfg.evaluation.tau if cfg.evaluation.tau >= 0 else cfg.flow.tau)
    steps = int(sample_steps if sample_steps is not None
                else cfg.flow.eval_sample_steps)
    eta_value = float(cfg.flow.sde_eta if eta is None else eta)
    split = split or cfg.evaluation.split or cfg.data.val_split
    ckpt_path = checkpoint_path or cfg.evaluation.checkpoint_path or str(
        Path(cfg.training.output_dir) / "best.pt")
    cutoff = float(cfg.flow.lddt_cutoff)
    thresholds = tuple(float(c) for c in cfg.flow.lddt_thresholds)
    model = load_model_from_checkpoint(cfg, ckpt_path, device)
    ds = ProteinFlowMonomerDataset(cfg, split)
    ds = attach_cache(ds, cfg, split)
    if max_proteins is None:
        max_proteins = cfg.evaluation.max_proteins
    if max_proteins is not None:
        ds.records = ds.records[:int(max_proteins)]
    n_viz = (cfg.evaluation.visualize_proteins
             if visualize_proteins is None else int(visualize_proteins))
    viz_indices = set(select_indices(len(ds), n_viz))
    tag = f"{sampler}_tau{tau:g}" if sampler == "sde" else sampler
    out_dir = Path(output_dir or cfg.evaluation.output_dir or
                   str(Path(cfg.training.output_dir) /
                       f"eval_{tag}_S{steps}_M{K}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EVAL] split={split}, {len(ds)} proteins x K={K}, "
          f"sampler={sampler}, tau={tau:g}, steps={steps} -> {out_dir}")

    all_metrics: List[Dict] = []
    all_payloads: Dict[int, Tuple] = {}
    saved_preds, saved_valid, saved_true = [], [], []
    saved_lddt_smooth, saved_lddt_hard = [], []
    saved_rmsf, saved_medoid, saved_tm = [], [], []
    t_all = time.time()
    for start in range(0, len(ds), batch_size):
        idxs = list(range(start, min(start + batch_size, len(ds))))
        batch = collate_fn([ds[i] for i in idxs], cfg.data.pad_multiple)
        esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
        valid = batch["mask_1d"].to(device)
        with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=device.type == "cuda" and cfg.training.amp):
            tokens = model.encode_sequence(esm_emb, valid)
        pred = sample(model, tokens, valid, cfg, num_samples=K,
                      sampler=sampler, tau=tau, eta=eta, steps=steps)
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
            all_payloads[idx] = (m, samples_full, true, v, extras)
            if save_samples:
                saved_preds.append(pred[b, :, :L])
                saved_valid.append(v > 0)
                saved_true.append(true)
                saved_lddt_smooth.append(extras["lddt_smooth"])
                saved_lddt_hard.append(extras["lddt_hard"])
                saved_rmsf.append(extras["rmsf"])
                saved_medoid.append(extras["medoid"])
                saved_tm.append(extras["tms"])
        print(f"[EVAL] {min(start + batch_size, len(ds))}/{len(ds)} "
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

    if report:
        indices = select_report_indices(all_metrics, n_viz)
        proteins_dir = out_dir / "proteins"
        links: Dict[int, str] = {}
        for idx in indices:
            m, samples_full, true, v, extras = all_payloads[idx]
            stem = Path(str(m["id"])).stem
            name = f"{idx:04d}_{stem}_{m['chain']}.html"
            ckpt = Path(str(ckpt_path))
            ckpt_short = (
                f"{ckpt.parent.name}/{ckpt.name}"
                if ckpt.parent.name else ckpt.name
            )
            write_protein_html(
                proteins_dir / name, np.stack(samples_full), true, v,
                lddt=extras["lddt_smooth"],
                lddt_hard=extras["lddt_hard"],
                rmsf=extras["rmsf"],
                medoid=extras["medoid"],
                title=f"{stem} · Chain {m['chain']} (L = {m['length']})",
                subtitle=(f"Evaluation · split={split} · K={K} · "
                          f"{ckpt_short}"),
                metrics=m, plotly_js=plotly_js, js_dir=out_dir, js_depth=1,
                back_link=("../evaluation_report.html",
                           "Back to evaluation report"))
            links[idx] = f"proteins/{name}"
        report_path = write_evaluation_report(
            out_dir, summary=summary, per_protein=all_metrics, links=links,
            title="Evaluation Report", plotly_js=plotly_js,
            include_full_tables=include_full_tables)
        print(f"[EVAL] wrote report -> {report_path}")
    elif viz_indices:
        viz_dir = out_dir / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)
        for idx in sorted(viz_indices):
            m, samples_full, true, v, extras = all_payloads[idx]
            stem = Path(str(m["id"])).stem
            path = viz_dir / f"{idx:03d}_{stem}_{m['chain']}.html"
            write_protein_html(
                path, np.stack(samples_full), true, v,
                lddt=extras["lddt_smooth"], lddt_hard=extras["lddt_hard"],
                rmsf=extras["rmsf"], medoid=extras["medoid"],
                title=f"{stem} · Chain {m['chain']} (L = {m['length']})",
                subtitle=f"Evaluation · split={split} · K={K}",
                metrics=m, plotly_js=plotly_js, js_dir=out_dir, js_depth=1)
        print(f"[EVAL] wrote {len(viz_indices)} visualizations -> {viz_dir}")
    print(f"[EVAL] saved summary + per_protein.json to {out_dir}")
    return summary


def run_report_from_dir(
    eval_dir: Path | str,
    output_dir: Path | str,
    *,
    cfg: Config,
    viz_proteins: int = 9,
    plotly_js: str = "directory",
    title: str = "Evaluation Report",
    include_full_tables: bool = False,
) -> Path:
    """Build report + per-protein pages from an existing eval dir (CPU-only).

    ``eval_dir`` is only read; every output is written under ``output_dir``.
    """
    eval_dir = Path(eval_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cutoff = float(cfg.flow.lddt_cutoff)
    thresholds = tuple(float(c) for c in cfg.flow.lddt_thresholds)
    archive = load_samples_archive(
        eval_dir / "samples.npz",
        cutoff=cutoff,
        thresholds=thresholds,
        compute_lddt_hard=True,
        compute_tm=True,
    )
    summary_path = eval_dir / "summary.json"
    per_protein_path = eval_dir / "per_protein.json"
    summary = read_summary_json(summary_path) if summary_path.exists() else {}
    per_protein = (
        read_per_protein_json(per_protein_path)
        if per_protein_path.exists()
        else _per_protein_from_archive(archive)
    )
    _fill_derived_metrics(per_protein, archive)
    if not summary:
        keys = [
            k for k in per_protein[0]
            if k not in {"id", "chain", "length", "medoid"}
        ] if per_protein else []
        summary = {
            k: float(np.nanmean([r.get(k, float("nan")) for r in per_protein]))
            for k in keys
        }
        summary["n_proteins"] = len(per_protein)
        summary["K"] = int(archive["coords"].shape[1])
        summary["checkpoint"] = archive.get("checkpoint", "")

    split_name = str(summary.get("split", "valid"))
    k_value = summary.get("K", archive["coords"].shape[1])
    ckpt_raw = summary.get("checkpoint", "")
    ckpt_path = Path(str(ckpt_raw)) if ckpt_raw else Path("")
    ckpt_short = (
        f"{ckpt_path.parent.name}/{ckpt_path.name}"
        if ckpt_path.name and ckpt_path.parent.name
        else (ckpt_path.name or "—")
    )
    indices = select_report_indices(per_protein, int(viz_proteins))
    proteins_dir = out_dir / "proteins"
    links: Dict[int, str] = {}
    for idx in indices:
        rec = per_protein[idx]
        stem = Path(str(rec.get("id", f"protein_{idx}"))).stem
        chain = str(rec.get("chain", ""))
        name = f"{idx:04d}_{stem}_{chain}.html"
        length = int(rec.get("length", int(archive["lengths"][idx])))
        valid = archive["valid"][idx, :length]
        coords = archive["coords"][idx][:, :length]
        true = (
            None if archive["true"] is None
            else archive["true"][idx, :length]
        )
        lddt_smooth = (
            None if archive["lddt_smooth"] is None
            else archive["lddt_smooth"][idx, :, :length]
        )
        lddt_hard = (
            None if archive["lddt_hard"] is None
            else archive["lddt_hard"][idx, :, :length]
        )
        rmsf = (
            None if archive["rmsf"] is None
            else archive["rmsf"][idx, :length]
        )
        write_protein_html(
            proteins_dir / name, coords, true, valid,
            lddt=lddt_smooth, lddt_hard=lddt_hard, rmsf=rmsf,
            medoid=int(archive["medoid"][idx]),
            title=f"{stem} · Chain {chain} (L = {length})",
            subtitle=(f"Evaluation · split={split_name} · "
                      f"K={k_value} · {ckpt_short}"),
            metrics=rec, plotly_js=plotly_js, js_dir=out_dir, js_depth=1,
            back_link=("../evaluation_report.html",
                       "Back to evaluation report"))
        links[idx] = f"proteins/{name}"
    return write_evaluation_report(
        out_dir, summary=summary, per_protein=per_protein, links=links,
        title=title, plotly_js=plotly_js,
        include_full_tables=include_full_tables)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampler", default=None,
                        choices=["sde", "ode"])
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--sample-steps", type=int, default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-proteins", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--save-samples",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="save samples.npz (default: evaluation.save_samples)")
    parser.add_argument("--viz-proteins", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--report",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="write evaluation_report.html + proteins/")
    parser.add_argument("--plotly-js", default="directory",
                        choices=["directory", "cdn", "inline"])
    parser.add_argument(
        "--include-full-tables", action="store_true", default=False,
        help="include full 174-row HTML tables (default: raw-data links)")
    parser.add_argument("--from-dir", default=None,
                        help="post-hoc CPU report from an existing eval dir")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.from_dir is not None:
        if not args.output_dir:
            parser.error("--from-dir requires --output-dir")
        n_viz = (int(args.viz_proteins) if args.viz_proteins is not None
                 else int(cfg.evaluation.visualize_proteins))
        path = run_report_from_dir(
            args.from_dir, args.output_dir, cfg=cfg,
            viz_proteins=n_viz, plotly_js=args.plotly_js,
            include_full_tables=args.include_full_tables)
        print(f"[EVAL] wrote report -> {path}")
        return
    evaluate(cfg, checkpoint_path=args.checkpoint,
             num_samples=args.num_samples, sampler=args.sampler,
             tau=args.tau, sample_steps=args.sample_steps, eta=args.eta,
             max_proteins=args.max_proteins, output_dir=args.output_dir,
             save_samples=args.save_samples, split=args.split,
             visualize_proteins=args.viz_proteins, seed=args.seed,
             report=args.report, plotly_js=args.plotly_js,
             include_full_tables=args.include_full_tables)


if __name__ == "__main__":
    main()
