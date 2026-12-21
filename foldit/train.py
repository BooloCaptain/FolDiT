"""Trainer: EMA weights, val_tm-selected checkpoints, periodic snapshots."""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .cache import (DedupESMCacheReader, cache_pool_name,
                    cache_signature_hash, open_cache_reader,
                    sequence_checksum)
from .config import DEFAULT_CONFIG_PATH, Config, load_config, save_config
from .data import (ProteinFlowMonomerDataset, build_train_loader,
                   build_val_loader)
from .embedders import resolve_embedder_spec
from .flow import build_multicopy_batch, sample, training_step
from .metrics import (bond_len_err, calculate_gdt_ts, calculate_steric_clashes,
                      calculate_tm_score, chirality_right_pct,
                      helix_labels_from_ca, kabsch_align, mean_ignore_nan,
                      rmsd_after_alignment)
from .model import MiniSimpleFoldDiT, count_parameters


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs (including CUDA)."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int = 0) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return dict(self.shadow)

    def load_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.clone().float() for k, v in sd.items()}

    def copy_to(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    p.copy_(self.shadow[n].to(p.dtype))


def build_ema_eval_model(model, ema: EMA, device) -> torch.nn.Module:
    eval_model = copy.deepcopy(model)
    ema.copy_to(eval_model)
    return eval_model.to(device).eval()


@torch.no_grad()
def validate_sampled(model, loader, cfg: Config, device,
                     max_proteins: Optional[int] = None,
                     seed: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    g = torch.Generator(device=device) if seed is not None else None
    if g is not None:
        g.manual_seed(int(seed))
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device.type == "cuda" else None
    try:
        tms, rmsds, gdts, bonds, clashes, chir = [], [], [], [], [], []
        n = 0
        for batch in loader:
            esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
            valid = batch["mask_1d"].to(device)
            with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=device.type == "cuda" and cfg.training.amp):
                tokens = model.encode_sequence(esm_emb, valid)
            pred = sample(model, tokens, valid, cfg, num_samples=1,
                          steps=cfg.flow.val_sample_steps, generator=g)
            pred = pred[:, 0].float().cpu().numpy()
            for b in range(pred.shape[0]):
                L = batch["lengths"][b]
                v = batch["mask_1d"][b, :L].numpy() > 0
                true = batch["coords"][b, :L].numpy()
                p, t = pred[b, :L][v], true[v]
                if len(p) < 4 or not np.isfinite(p).all():
                    continue
                aligned = kabsch_align(t, p)
                tms.append(calculate_tm_score(aligned, t))
                rmsds.append(rmsd_after_alignment(aligned, t))
                gdts.append(calculate_gdt_ts(aligned, t))
                bonds.append(bond_len_err(pred[b, :L], v))
                clashes.append(calculate_steric_clashes(p))
                chir.append(chirality_right_pct(
                    pred[b, :L], v, helix_labels_from_ca(true, v)))
                n += 1
                if max_proteins is not None and n >= max_proteins:
                    break
            if max_proteins is not None and n >= max_proteins:
                break
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)
    return {"val_tm": mean_ignore_nan(tms), "val_rmsd": mean_ignore_nan(rmsds),
            "val_gdt": mean_ignore_nan(gdts),
            "val_bond_len_err": mean_ignore_nan(bonds),
            "val_clash": mean_ignore_nan(clashes),
            "val_chirality_right_pct": mean_ignore_nan(chir),
            "val_n_proteins": n}


class CsvLogger:
    def __init__(self, path, fieldnames: List[str], append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        if self.path.exists() and (not append or not self._matches()):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.path.rename(self.path.with_name(
                f"{self.path.stem}_archived_{stamp}{self.path.suffix}"))
        if not self.path.exists():
            with open(self.path, "w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=self.fieldnames).writeheader()

    def _matches(self) -> bool:
        try:
            with open(self.path, newline="") as fh:
                return fh.readline().strip().split(",") == self.fieldnames
        except OSError:
            return False

    def log(self, row: Dict) -> None:
        with open(self.path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=self.fieldnames).writerow(row)


def lr_multiplier_at(step: int, warmup: int, total: int,
                     min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if step >= total:
        return min_ratio
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (
        1.0 + math.cos(math.pi * progress))


class MuonAdamW:
    """Hybrid Muon + AdamW optimizer wrapper.

    Muon handles 2-D transformer-block weight matrices; AdamW handles all
    remaining parameters (1-D params with zero weight decay, other 2-D
    projections/heads with the configured weight decay).
    """

    def __init__(self, muon: torch.optim.Optimizer,
                 adamw: torch.optim.Optimizer):
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def step(self, closure=None):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict(),
                "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict):
        if (not isinstance(state_dict, dict)
                or "muon" not in state_dict or "adamw" not in state_dict):
            raise ValueError(
                "Optimizer state is not a muon_adamw checkpoint.")
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])


class _CombinedScheduler:
    def __init__(self, *schedulers):
        self.schedulers = schedulers

    def step(self):
        for s in self.schedulers:
            s.step()

    def get_last_lr(self):
        return self.schedulers[0].get_last_lr()

    def state_dict(self):
        return {"schedulers": [s.state_dict() for s in self.schedulers]}

    def load_state_dict(self, state_dict):
        for s, sd in zip(self.schedulers, state_dict["schedulers"]):
            s.load_state_dict(sd)


def build_optimizer(model: torch.nn.Module, cfg: Config):
    muon_params, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        in_block = (name.startswith("blocks.")
                    or name.startswith("enc_blocks."))
        if in_block and p.ndim == 2:
            muon_params.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    muon = torch.optim.Muon(
        muon_params, lr=float(cfg.training.muon_lr),
        weight_decay=cfg.training.weight_decay,
        momentum=0.95, nesterov=True,
        adjust_lr_fn="match_rms_adamw")
    adamw = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.training.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=float(cfg.training.adamw_lr))
    return MuonAdamW(muon, adamw)


class TokenMeter:
    """Accumulate token counts without draining at checkpoint boundaries."""

    def __init__(self, device):
        self.total = 0
        self.acc = torch.zeros((), device=device)

    def add(self, n_tokens: torch.Tensor) -> None:
        self.acc = self.acc + n_tokens

    def drain(self) -> int:
        n = int(self.acc.item())
        self.total += n
        self.acc = torch.zeros((), device=self.acc.device)
        return n

    def peek_total(self) -> int:
        return self.total + int(self.acc.item())


def check_step_finite(loss: torch.Tensor,
                      grads: List[torch.Tensor]) -> tuple[torch.Tensor, bool]:
    """Return ``(total_norm, ok)`` where ``ok`` is False on non-finite loss/grad.

    Called before gradient clipping: ``clip_grad_norm_`` computes
    ``clip_coef = max_norm / (inf + 1e-6) = 0`` for a non-finite total norm,
    and ``0 * inf = nan`` would poison the parameters on ``opt.step()``.
    """
    total_norm = (torch.nn.utils.get_total_norm(grads, 2.0)
                  if grads else torch.zeros((), device=loss.device))
    ok = bool((torch.isfinite(loss) & torch.isfinite(total_norm)).item())
    return total_norm, ok


def first_bad_grad_name(model: torch.nn.Module) -> str:
    """Return the first parameter whose gradient has a non-finite entry."""
    return next(
        (n for n, p in model.named_parameters()
         if p.grad is not None and not bool(torch.isfinite(p.grad).all())),
        "loss_only")


class NonFiniteSkipGuard:
    """Per-step guard: skip non-finite updates, abort on divergence.

    An isolated non-finite loss or gradient (e.g. a ROCm/WSL transient) is
    absorbed by skipping the optimizer/scheduler/EMA update.  Five
    consecutive skips or twenty-five total skips raise ``RuntimeError`` so a
    genuinely diverged run still fails fast.
    """

    def __init__(self, max_consecutive_skips: int = 5,
                 max_total_skips: int = 25):
        self.max_consecutive = int(max_consecutive_skips)
        self.max_total = int(max_total_skips)
        self.consecutive_skips = 0
        self.total_skips = 0

    def apply(self, model: torch.nn.Module, opt, scheduler, ema,
              loss: torch.Tensor, grads: List[torch.Tensor], *,
              grad_clip: float, step: int):
        """Apply one optimizer step, skipping non-finite loss/grad.

        Returns ``(skipped, total_norm, first_bad_param)``.  Raises
        ``RuntimeError`` when the consecutive or total skip limits are hit.
        """
        total_norm, ok = check_step_finite(loss, grads)
        if ok:
            params_with_grad = [p for p in model.parameters()
                                if p.grad is not None]
            torch.nn.utils.clip_grads_with_norm_(
                params_with_grad, grad_clip, total_norm)
            opt.step()
            scheduler.step()
            ema.update(model, step)
            self.consecutive_skips = 0
            return False, total_norm, None

        bad_param = first_bad_grad_name(model)
        opt.zero_grad(set_to_none=True)
        self.consecutive_skips += 1
        self.total_skips += 1
        if (self.consecutive_skips >= self.max_consecutive
                or self.total_skips >= self.max_total):
            raise RuntimeError(
                f"aborting after {self.total_skips} skipped step(s) "
                f"({self.consecutive_skips} consecutive) at step {step}; "
                f"last bad grad={bad_param}.")
        return True, total_norm, bad_param


def build_lr_scheduler(opt, cfg: Config):
    def lr_lambda(step: int) -> float:
        return lr_multiplier_at(
            step, cfg.training.warmup_steps, cfg.training.total_steps,
            cfg.training.min_lr_ratio)
    if not isinstance(opt, MuonAdamW):
        raise TypeError("build_lr_scheduler expects a MuonAdamW optimizer.")
    return _CombinedScheduler(
        torch.optim.lr_scheduler.LambdaLR(opt.muon, lr_lambda),
        torch.optim.lr_scheduler.LambdaLR(opt.adamw, lr_lambda))


def strip_orig_mod(state_dict: Dict[str, torch.Tensor]
                   ) -> Dict[str, torch.Tensor]:
    prefix = "_orig_mod."
    return {k[len(prefix):] if k.startswith(prefix) else k: v
            for k, v in state_dict.items()}


def save_resume_checkpoint(path, model, ema, opt, scheduler, step: int,
                           tokens_seen: int, best_val_tm: float) -> None:
    torch.save({"model_state": model.state_dict(),
                "ema_state": ema.state_dict(),
                "opt_state": opt.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "step": int(step), "tokens_seen": int(tokens_seen),
                "best_val_tm": float(best_val_tm)}, path)


def load_resume_checkpoint(path, model, ema, opt, scheduler) -> Dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(strip_orig_mod(ckpt["model_state"]))
    ema.load_state_dict(strip_orig_mod(ckpt["ema_state"]))
    dev = next(model.parameters()).device
    ema.shadow = {k: v.to(dev) for k, v in ema.shadow.items()}
    try:
        opt.load_state_dict(ckpt["opt_state"])
    except ValueError as e:
        raise RuntimeError(
            "Resume checkpoint optimizer state is incompatible with the "
            "current parameter groups (e.g. an old single-group AdamW "
            "last.pt from before the decay/no-decay split). Start a fresh "
            "run or archive that last.pt.") from e
    if ckpt.get("scheduler_state"):
        scheduler.load_state_dict(ckpt["scheduler_state"])
    return {"step": int(ckpt["step"]),
            "tokens_seen": int(ckpt.get("tokens_seen", 0)),
            "best_val_tm": float(ckpt.get("best_val_tm", float("-inf")))}


def save_snapshot(path, model, ema, step: int, val_tm: float) -> None:
    torch.save({"model_state": model.state_dict(),
                "ema_state": ema.state_dict(),
                "step": int(step), "val_tm": float(val_tm)}, path)


def load_existing_snapshots(out_dir: Path, resume: bool) -> List[Path]:
    return sorted(out_dir.glob("step_*.pt")) if resume else []


def prune_snapshots(snapshots: List[Path], keep: int) -> None:
    if keep <= 0:
        return
    while len(snapshots) > keep:
        snapshots.pop(0).unlink(missing_ok=True)


def save_step_snapshot(out_dir: Path, step: int, model, ema,
                       last_val_tm: float, snapshots: List[Path],
                       keep: int) -> Optional[Path]:
    if keep == 0:
        return None
    snap = out_dir / f"step_{step:07d}.pt"
    save_snapshot(snap, model, ema, step, last_val_tm)
    snapshots.append(snap)
    prune_snapshots(snapshots, keep)
    return snap


def attach_cache(dataset: ProteinFlowMonomerDataset, cfg: Config, split: str,
                 cache_dir: Optional[str] = None) -> ProteinFlowMonomerDataset:
    if not cfg.cache.enabled:
        raise RuntimeError(
            "ESM cache is disabled in config; set cache.enabled: true and "
            "extract it with `python -m foldit.cache`.")
    name = cache_pool_name(cfg, split)
    reader = open_cache_reader(cache_dir or cfg.cache.dir, name,
                               drop_pages=bool(getattr(cfg.cache,
                                                       "drop_pages", True)))
    if not isinstance(reader, DedupESMCacheReader):
        raise RuntimeError("Expected a deduplicated ESM cache.")
    expected_sig = cache_signature_hash(cfg, split)
    stored_sig = reader.meta.get("signature")
    if stored_sig != expected_sig:
        raise ValueError(
            f"ESM cache '{name}' does not match config for split '{split}': "
            f"expected signature {expected_sig[:8]}, found "
            f"{str(stored_sig)[:8] if stored_sig else 'none'}. Re-extract "
            f"with `python -m foldit.cache --config <config> --split "
            f"{split} --overwrite`.")
    spec = resolve_embedder_spec(cfg)
    if reader.embed_dim != spec.embed_dim:
        raise ValueError(
            f"ESM cache '{name}' embed_dim ({reader.embed_dim}) does not "
            f"match cache.embedder '{spec.name}' ({spec.embed_dim}). "
            f"Re-extract with `python -m foldit.cache --config <config> "
            f"--split {split} --overwrite`.")
    missing = [i for i in range(len(dataset))
               if sequence_checksum(dataset.sequence(i)) not in reader]
    if missing:
        raise RuntimeError(
            f"Cache '{name}' missing {len(missing)}/{len(dataset)} sequences "
            f"(first at {missing[0]}).")
    dataset.cache = reader
    return dataset


def make_datasets(cfg: Config, cache_dir: Optional[str] = None):
    train_ds = ProteinFlowMonomerDataset(cfg, cfg.data.train_split)
    train_ds = attach_cache(train_ds, cfg, cfg.data.train_split, cache_dir)
    val_ds = ProteinFlowMonomerDataset(cfg, cfg.data.val_split,
                                       deterministic_crops=True)
    val_ds = attach_cache(val_ds, cfg, cfg.data.val_split, cache_dir)
    return train_ds, val_ds


def train(cfg: Config, cache_dir: Optional[str] = None,
          seed: Optional[int] = None, output_dir: Optional[str] = None,
          resume: Optional[bool] = None,
          val_seed: Optional[int] = None) -> Path:
    if seed is not None:
        cfg.training.seed = int(seed)
    if output_dir is not None:
        cfg.training.output_dir = output_dir
    if resume is not None:
        cfg.training.resume = bool(resume)
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")
    seed_everything(cfg.training.seed)
    out_dir = Path(cfg.training.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out_dir / "config.yaml")

    train_ds, val_ds = make_datasets(cfg, cache_dir)
    model = MiniSimpleFoldDiT(cfg).to(device)
    print(f"[TRAIN] {count_parameters(model) / 1e6:.2f}M parameters on "
          f"{device}.")
    run_model = model
    if cfg.training.compile:
        try:
            run_model = torch.compile(model, dynamic=False)
            print("[TRAIN] torch.compile enabled.")
        except Exception as e:
            print(f"[TRAIN] torch.compile failed ({repr(e)[:100]}); eager.")

    train_loader = build_train_loader(train_ds, cfg)
    val_loader = build_val_loader(val_ds, cfg)
    opt = build_optimizer(model, cfg)
    scheduler = build_lr_scheduler(opt, cfg)
    ema = EMA(model, cfg.training.ema_decay)
    train_logger = CsvLogger(
        str(out_dir / "train_metrics.csv"),
        ["step", "tokens", "tok_s", "peak_vram_gb", "active_train_s",
         "ms_per_step", "data_ms_per_step", "loss", "grad_norm", "loss_vel",
         "loss_lddt", "t_mean", "lr"],
        append=cfg.training.resume)
    val_logger = CsvLogger(
        str(out_dir / "val_metrics.csv"),
        ["step", "val_tm", "val_rmsd", "val_gdt", "val_bond_len_err",
         "val_clash", "val_chirality_right_pct", "val_n_proteins"],
        append=cfg.training.resume)

    best_tm = -float("inf")
    last_val_tm = float("nan")
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    snapshots: List[Path] = []
    step, tokens_seen = 0, 0
    if cfg.training.resume and last_path.exists():
        state = load_resume_checkpoint(last_path, model, ema, opt, scheduler)
        step, tokens_seen = state["step"], state["tokens_seen"]
        best_tm = state["best_val_tm"]
        print(f"[TRAIN] resumed step {step}, best val_tm {best_tm:.4f}.")
        if step >= cfg.training.total_steps:
            return best_path
    if cfg.training.resume:
        snapshots = load_existing_snapshots(out_dir, True)

    if val_seed is None:
        val_seed = cfg.training.seed + 1000
    else:
        val_seed = int(val_seed)
    model.train()
    time_acc = data_wait_acc = 0.0
    steps_since_log = 0
    skip_guard = NonFiniteSkipGuard(max_consecutive_skips=5,
                                    max_total_skips=25)
    active_train_s = 0.0
    tok_meter = TokenMeter(device)
    tok_meter.total = tokens_seen
    zero = torch.zeros((), device=device)
    seg_t0 = time.time()
    acc: Dict[str, torch.Tensor] = {}
    LOG_KEYS = ("loss", "grad_norm", "loss_vel", "loss_lddt", "t_mean")
    batch_iter = iter(train_loader)

    def next_batch():
        nonlocal batch_iter
        try:
            return next(batch_iter)
        except StopIteration:
            batch_iter = iter(train_loader)
            return next(batch_iter)

    def to_device(batch: Dict) -> Dict:
        return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v)
                    else v) for k, v in batch.items()}

    while step < cfg.training.total_steps:
        t_step0 = time.time()
        batch = to_device(next_batch())
        data_wait_acc += time.time() - t_step0
        coords, valid = batch["coords"], batch["mask_1d"]
        esm_emb = batch["esm_emb"].view(torch.bfloat16)
        mc = build_multicopy_batch(run_model, coords, valid, esm_emb, cfg)
        out = training_step(run_model, mc, cfg)
        loss = out["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        # One scalar sync per step; the guard skips non-finite updates
        # before clipping/step so inf grads can't poison weights with NaN.
        skipped, total_norm, bad_param = skip_guard.apply(
            model, opt, scheduler, ema, loss, grads,
            grad_clip=cfg.training.grad_clip, step=step + 1)
        if not skipped:
            tok_meter.add(valid.sum() * cfg.training.num_copies)
            with torch.no_grad():
                acc["loss"] = acc.get("loss", zero) + loss.detach()
                acc["grad_norm"] = (acc.get("grad_norm", zero)
                                    + total_norm.detach())
                for k in LOG_KEYS[2:]:
                    if k in out:
                        acc[k] = acc.get(k, zero) + out[k]
            steps_since_log += 1
        else:
            scalars = ", ".join(
                f"{k}={float(v.detach()):.4g}" for k, v in out.items()
                if torch.is_tensor(v) and v.numel() == 1)
            print(f"[TRAIN] skipping step {step + 1}: non-finite "
                  f"loss={float(loss.detach()):.4g} "
                  f"grad_norm={float(total_norm.detach()):.4g} "
                  f"first_bad_param={bad_param} ({scalars}); "
                  f"consecutive_skips={skip_guard.consecutive_skips} "
                  f"total_skips={skip_guard.total_skips}", flush=True)

        if (step + 1) % cfg.training.log_interval == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - seg_t0
            active_train_s += dt
            time_acc += dt
            n_tok = tok_meter.drain()
            peak = (torch.cuda.max_memory_allocated() / 2**30
                    if device.type == "cuda" else 0.0)
            bad = {k: float(v.item()) for k, v in acc.items()
                   if not bool(torch.isfinite(v))}
            assert not bad, f"non-finite loss/grad at step {step + 1}: {bad}"
            row = {"step": step + 1, "tokens": n_tok,
                   "tok_s": round(n_tok / max(time_acc, 1e-6), 1),
                   "peak_vram_gb": round(peak, 2),
                   "active_train_s": round(active_train_s, 1),
                   "ms_per_step": round(1000.0 * time_acc
                                        / max(steps_since_log, 1), 2),
                   "data_ms_per_step": round(1000.0 * data_wait_acc
                                             / max(steps_since_log, 1), 2),
                   "lr": scheduler.get_last_lr()[0]}
            for k in LOG_KEYS:
                if k in acc:
                    row[k] = round(float(acc[k].item())
                                   / max(steps_since_log, 1), 5)
            train_logger.log(row)
            print(f"[TRAIN] step {step + 1}/{cfg.training.total_steps} "
                  f"loss {row.get('loss', float('nan')):.4f} "
                  f"active {active_train_s:.0f}s")
            acc, steps_since_log = {}, 0
            time_acc = data_wait_acc = 0.0
            seg_t0 = time.time()

        if ((step + 1) % cfg.training.val_interval == 0
                or (step + 1) == cfg.training.total_steps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - seg_t0
            if steps_since_log > 0:
                active_train_s += dt
                time_acc += dt
            eval_model = build_ema_eval_model(model, ema, device)
            metrics = validate_sampled(
                eval_model, val_loader, cfg, device,
                max_proteins=cfg.data.val_max_proteins, seed=val_seed)
            metrics["step"] = step + 1
            val_logger.log({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in metrics.items()})
            print(f"[VAL] step {step + 1}: " + " ".join(
                f"{k}={v:.3f}" for k, v in metrics.items()
                if isinstance(v, float)))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            tm = metrics["val_tm"]
            last_val_tm = tm
            if tm == tm and tm > best_tm:
                best_tm = tm
                save_snapshot(best_path, model, ema, step + 1, tm)
                print(f"[VAL] new best val_tm={tm:.4f}")
            del eval_model
            seg_t0 = time.time()

        if (step + 1) % cfg.training.checkpoint_interval == 0:
            save_resume_checkpoint(last_path, model, ema, opt, scheduler,
                                   step + 1, tok_meter.peek_total(), best_tm)
            save_step_snapshot(out_dir, step + 1, model, ema, last_val_tm,
                               snapshots,
                               int(cfg.training.keep_checkpoints))
        step += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - seg_t0
    if steps_since_log > 0:
        active_train_s += dt
        time_acc += dt
    tokens_seen = tok_meter.peek_total()
    save_resume_checkpoint(last_path, model, ema, opt, scheduler, step,
                           tokens_seen, best_tm)
    print(f"[TRAIN] done. best val_tm={best_tm:.4f}; best -> {best_path}; "
          f"non-finite skips total={skip_guard.total_skips} "
          f"(consecutive={skip_guard.consecutive_skips})")
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=None,
        help="override training.resume (default: use config)")
    parser.add_argument(
        "--val-seed", type=int, default=None,
        help="validation sampling RNG seed (default: seed + 1000)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg, cache_dir=args.cache_dir, seed=args.seed,
          output_dir=args.output_dir, resume=args.resume,
          val_seed=args.val_seed)


if __name__ == "__main__":
    main()
