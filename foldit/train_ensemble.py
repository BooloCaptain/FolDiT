"""Train an ensemble of independent models sequentially in child processes.

Each member runs in a fresh ``python -m foldit.train`` subprocess so GPU
memory, DataLoader workers, and ``torch.compile`` state are reclaimed between
members. Member directories, a frozen config snapshot, an atomic manifest,
and a summary CSV make runs deterministic, resumable, and safe to re-run.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import DEFAULT_CONFIG_PATH, Config, load_config, save_config

MANIFEST_FORMAT = "foldit-ensemble-manifest-v1"
IGNORED_CONFIG_FIELDS = ("seed", "output_dir", "resume")
DEFAULT_NUM_MODELS = 5
DEFAULT_MIN_FREE_GB = 5.0
DEFAULT_MIN_RAM_GB = 2.0
SUMMARY_FIELDS = [
    "index",
    "seed",
    "member_dir",
    "status",
    "exit_code",
    "steps_completed",
    "best_val_tm",
    "best_path",
    "log_path",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_config_dict(cfg: Config) -> Dict:
    """Effective config dict without per-member training fields."""
    payload = dataclasses.asdict(cfg)
    training = payload.get("training")
    if isinstance(training, dict):
        for key in IGNORED_CONFIG_FIELDS:
            training.pop(key, None)
    return payload


def canonical_config_hash(cfg: Config) -> str:
    """Stable SHA-256 of the ensemble-relevant configuration."""
    blob = json.dumps(
        canonical_config_dict(cfg), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def resolve_seeds(
    seeds: Optional[Sequence[int]],
    num_models: Optional[int],
    base_seed: Optional[int],
    config_seed: int,
) -> List[int]:
    """Resolve explicit or sequential member seeds and validate them."""
    if seeds is not None:
        if num_models is not None:
            raise ValueError(
                "Specify either --seeds or --num-models, not both."
            )
        if base_seed is not None:
            raise ValueError("--base-seed cannot be used with --seeds.")
        result = [int(seed) for seed in seeds]
        if not result:
            raise ValueError("--seeds must contain at least one seed.")
    else:
        count = DEFAULT_NUM_MODELS if num_models is None else int(num_models)
        if count < 1:
            raise ValueError("--num-models must be >= 1.")
        first = int(config_seed if base_seed is None else base_seed)
        result = [first + i for i in range(count)]
    if len(set(result)) != len(result):
        raise ValueError("Duplicate seeds are not allowed.")
    for seed in result:
        if not 0 <= seed <= 2**32 - 1:
            raise ValueError(
                f"Seed {seed} is outside the supported range "
                f"0..{2**32 - 1}."
            )
    return result


def member_dir_name(index: int, seed: int) -> str:
    return f"member_{index:02d}_seed{int(seed)}"


def _build_members(seeds: Sequence[int]) -> List[Dict]:
    return [
        {
            "index": index,
            "seed": int(seed),
            "dir": member_dir_name(index, seed),
            "status": "pending",
            "exit_code": None,
            "steps_completed": 0,
            "best_val_tm": None,
            "pruned_last": False,
            "started_at": None,
            "finished_at": None,
        }
        for index, seed in enumerate(seeds)
    ]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def save_manifest(path: Path, manifest: Dict) -> None:
    manifest["updated_at"] = _now()
    _atomic_write_text(
        path, json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def load_manifest(path: Path) -> Dict:
    with open(path) as fh:
        manifest = json.load(fh)
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != MANIFEST_FORMAT
    ):
        raise ValueError(f"Unsupported or invalid ensemble manifest: {path}")
    if not isinstance(manifest.get("members"), list):
        raise ValueError(f"Ensemble manifest has no member list: {path}")
    return manifest


def write_summary(path: Path, manifest: Dict) -> None:
    """Rewrite ensemble_summary.csv atomically from the manifest."""
    rows = []
    for member in manifest["members"]:
        member_dir = str(member["dir"])
        best_tm = member.get("best_val_tm")
        rows.append(
            {
                "index": member["index"],
                "seed": member["seed"],
                "member_dir": member_dir,
                "status": member.get("status", "pending"),
                "exit_code": (
                    "" if member.get("exit_code") is None
                    else member["exit_code"]
                ),
                "steps_completed": member.get("steps_completed", 0),
                "best_val_tm": "" if best_tm is None else f"{best_tm:.6f}",
                "best_path": str(Path(member_dir) / "best.pt"),
                "log_path": str(Path(member_dir) / "train.log"),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_config_snapshot(cfg: Config, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    save_config(cfg, tmp)
    os.replace(tmp, path)


def _load_checkpoint(path: Path) -> Dict:
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint {path}: {exc}") from exc
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Checkpoint {path} is not a dictionary.")
    return ckpt


def _verify_best_checkpoint(path: Path) -> None:
    ckpt = _load_checkpoint(path)
    for key in ("model_state", "ema_state"):
        if key not in ckpt:
            raise RuntimeError(f"Checkpoint {path} is missing '{key}'.")


def _val_csv_reached_total(path: Path, total_steps: int) -> bool:
    if not path.is_file():
        return False
    try:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if "step" not in (reader.fieldnames or []):
                return False
            steps: List[int] = []
            for row in reader:
                try:
                    steps.append(int(float(row["step"])))
                except (TypeError, ValueError):
                    continue
            return bool(steps) and max(steps) >= total_steps
    except OSError:
        return False


def inspect_member(
    member_dir: Path,
    total_steps: int,
    manifest_member: Optional[Dict] = None,
) -> tuple[str, int, Optional[float]]:
    """Classify a member directory as fresh, partial, or completed.

    ``last.pt`` is authoritative while present. After it is pruned, a member
    counts as completed only if ``best.pt`` exists and ``val_metrics.csv``
    reached ``total_steps``; a manifest marked completed must satisfy the same
    on-disk checks.
    """
    manifest_status = (
        None if manifest_member is None else manifest_member.get("status")
    )
    existing_best_tm = (
        None if manifest_member is None
        else manifest_member.get("best_val_tm")
    )
    last_path = member_dir / "last.pt"
    best_path = member_dir / "best.pt"
    if last_path.is_file():
        ckpt = _load_checkpoint(last_path)
        step = int(ckpt.get("step", -1))
        best_raw = ckpt.get("best_val_tm")
        best_tm = None if best_raw is None else float(best_raw)
        if step >= total_steps:
            if not best_path.is_file():
                raise RuntimeError(
                    f"{last_path} is at step {step} >= {total_steps}, but "
                    f"{best_path} is missing."
                )
            return "completed", step, best_tm
        return "partial", step, best_tm
    val_done = _val_csv_reached_total(
        member_dir / "val_metrics.csv", total_steps
    )
    if manifest_status == "completed":
        if not best_path.is_file():
            raise RuntimeError(
                f"Manifest marks {member_dir.name} completed but "
                f"{best_path} is missing."
            )
        if not val_done:
            raise RuntimeError(
                f"Manifest marks {member_dir.name} completed but "
                f"val_metrics.csv has no row at step >= {total_steps}."
            )
        best_tm = (
            None if existing_best_tm is None else float(existing_best_tm)
        )
        return "completed", total_steps, best_tm
    if best_path.is_file() and val_done:
        best_tm = (
            None if existing_best_tm is None else float(existing_best_tm)
        )
        return "completed", total_steps, best_tm
    return "fresh", 0, None


def prune_last_if_safe(member_dir: Path, total_steps: int) -> bool:
    """Delete last.pt only after completion and best.pt loadability checks."""
    last_path = member_dir / "last.pt"
    best_path = member_dir / "best.pt"
    if not last_path.is_file() or not best_path.is_file():
        return False
    ckpt = _load_checkpoint(last_path)
    if int(ckpt.get("step", -1)) < total_steps:
        return False
    _verify_best_checkpoint(best_path)
    last_path.unlink()
    return True


def _is_wsl() -> bool:
    try:
        with open("/proc/version") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _disk_check_paths(out_dir: Path) -> List[Path]:
    candidates = [_existing_ancestor(out_dir)]
    root = Path("/")
    if root.exists():
        candidates.append(root)
    c_drive = Path("/mnt/c")
    if _is_wsl() and c_drive.exists():
        candidates.append(c_drive)
    unique: List[Path] = []
    seen_devs = set()
    for path in candidates:
        try:
            dev = path.stat().st_dev
        except OSError:
            continue
        if dev in seen_devs:
            continue
        seen_devs.add(dev)
        unique.append(path)
    return unique


def _available_ram_bytes() -> Optional[int]:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(
            os.sysconf("SC_PAGE_SIZE")
        )
    except (AttributeError, OSError, ValueError):
        return None


def check_resources(
    out_dir: Path, min_free_gb: float, min_ram_gb: float
) -> None:
    """Abort with a clear error if disk or available RAM is too low."""
    for path in _disk_check_paths(out_dir):
        free = shutil.disk_usage(path).free
        if free < min_free_gb * 2**30:
            raise RuntimeError(
                f"Low disk space on {path}: {free / 2**30:.2f} GiB free, "
                f"require at least {min_free_gb:g} GiB. Free space or "
                f"adjust --min-free-gb."
            )
    available = _available_ram_bytes()
    if available is not None and available < min_ram_gb * 2**30:
        raise RuntimeError(
            f"Low available RAM: {available / 2**30:.2f} GiB available, "
            f"require at least {min_ram_gb:g} GiB. Free memory or adjust "
            f"--min-ram-gb."
        )


def preflight_data_and_cache(cfg: Config) -> None:
    """Validate parsed sidecars and ESM caches before launching members."""
    from .train import make_datasets

    make_datasets(cfg)


def child_env(out_dir: Path) -> Dict[str, str]:
    """Environment with safe tmpdir and shared reusable compile caches."""
    env = os.environ.copy()
    cache_root = out_dir / "_compile_cache"
    inductor = cache_root / "inductor"
    triton = cache_root / "triton"
    inductor.mkdir(parents=True, exist_ok=True)
    triton.mkdir(parents=True, exist_ok=True)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor)
    env["TRITON_CACHE_DIR"] = str(triton)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    tmpdir = env.get("TMPDIR")
    if not tmpdir:
        tmpdir = (
            "/dev/shm/foldit_tmp"
            if Path("/dev/shm").is_dir()
            else tempfile.gettempdir()
        )
    Path(tmpdir).mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = tmpdir
    return env


def build_train_command(
    config_path: Path,
    seed: int,
    member_dir: Path,
    val_seed: int,
    resume: bool,
) -> List[str]:
    return [
        sys.executable,
        "-m",
        "foldit.train",
        "--config",
        str(config_path),
        "--seed",
        str(int(seed)),
        "--output-dir",
        str(member_dir),
        "--val-seed",
        str(int(val_seed)),
        "--resume" if resume else "--no-resume",
    ]


def run_member_command(
    cmd: Sequence[str],
    log_path: Path,
    env: Dict[str, str],
    member_index: int,
) -> int:
    """Run one member subprocess, teeing output to train.log and stdout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"[member {member_index:02d}] "
    with open(log_path, "w") as log_fh:
        proc = subprocess.Popen(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                log_fh.write(line)
                log_fh.flush()
                sys.stdout.write(prefix + line)
                sys.stdout.flush()
        finally:
            proc.stdout.close()
        return proc.wait()


def _manifest_mismatch(
    manifest: Dict,
    config_hash: str,
    seeds: Sequence[int],
    total_steps: int,
    val_seed: int,
) -> Optional[str]:
    if manifest.get("config_hash") != config_hash:
        return (
            f"Config drift detected for existing ensemble: manifest hash "
            f"{str(manifest.get('config_hash'))[:12]} != current "
            f"{config_hash[:12]}. Use a new --output-dir or restore the "
            f"original config."
        )
    manifest_seeds = [int(seed) for seed in manifest.get("seeds", [])]
    if manifest_seeds != list(seeds):
        return (
            f"Requested seeds {list(seeds)} do not match manifest seeds "
            f"{manifest_seeds}."
        )
    if int(manifest.get("total_steps", -1)) != total_steps:
        return (
            f"Requested total_steps {total_steps} does not match manifest "
            f"total_steps {manifest.get('total_steps')}."
        )
    if int(manifest.get("val_seed", -1)) != int(val_seed):
        return (
            f"Requested val_seed {val_seed} does not match manifest "
            f"val_seed {manifest.get('val_seed')}."
        )
    return None


def _complete_member(
    member: Dict,
    step: int,
    best_tm: Optional[float],
) -> None:
    member["status"] = "completed"
    member["exit_code"] = 0
    member["steps_completed"] = int(step)
    member["best_val_tm"] = best_tm
    member["finished_at"] = _now()
    member.pop("error", None)


def run_ensemble(args: argparse.Namespace) -> int:
    """Execute the resumable sequential ensemble workflow."""
    cfg = load_config(args.config)
    total_steps = int(cfg.training.total_steps)
    if total_steps < 1:
        raise ValueError("training.total_steps must be >= 1.")
    config_seed = int(getattr(cfg.training, "seed", 42))
    seeds = resolve_seeds(
        args.seeds, args.num_models, args.base_seed, config_seed
    )
    config_hash = canonical_config_hash(cfg)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path(cfg.training.output_dir) / "ensemble"
    )
    validation_base = (
        config_seed if args.base_seed is None else int(args.base_seed)
    )
    val_seed = int(
        args.val_seed if args.val_seed is not None else validation_base + 1000
    )
    manifest_path = out_dir / "manifest.json"
    summary_path = out_dir / "ensemble_summary.csv"
    snapshot_path = out_dir / "config.yaml"

    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
        problem = _manifest_mismatch(
            manifest, config_hash, seeds, total_steps, val_seed
        )
        if problem:
            raise RuntimeError(problem)
    else:
        manifest = {
            "format": MANIFEST_FORMAT,
            "config_hash": config_hash,
            "config_snapshot": snapshot_path.name,
            "total_steps": total_steps,
            "seeds": seeds,
            "val_seed": val_seed,
            "created_at": _now(),
            "updated_at": _now(),
            "members": _build_members(seeds),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    if not snapshot_path.exists():
        _write_config_snapshot(cfg, snapshot_path)
    save_manifest(manifest_path, manifest)
    write_summary(summary_path, manifest)
    print(
        f"[ENSEMBLE] {len(manifest['members'])} members, "
        f"total_steps={total_steps}, config={config_hash[:12]} -> {out_dir}"
    )

    preflight_done = False
    for member in manifest["members"]:
        member_dir = out_dir / member["dir"]
        state, step, best_tm = inspect_member(
            member_dir, total_steps, member
        )
        if state == "completed":
            changed = False
            if member.get("status") != "completed":
                member["status"] = "completed"
                changed = True
            if member.get("steps_completed") != step:
                member["steps_completed"] = step
                changed = True
            if best_tm is not None and member.get("best_val_tm") != best_tm:
                member["best_val_tm"] = best_tm
                changed = True
            if args.prune_last and (member_dir / "last.pt").is_file():
                if prune_last_if_safe(member_dir, total_steps):
                    member["pruned_last"] = True
                    changed = True
            elif not (member_dir / "last.pt").is_file():
                if not member.get("pruned_last"):
                    member["pruned_last"] = True
                    changed = True
            if changed:
                save_manifest(manifest_path, manifest)
                write_summary(summary_path, manifest)
            print(
                f"[ENSEMBLE] member {member['index']:02d} "
                f"(seed {member['seed']}): already completed; skipping."
            )
            continue

        if not preflight_done:
            preflight_data_and_cache(cfg)
            preflight_done = True
        check_resources(out_dir, args.min_free_gb, args.min_ram_gb)
        resume = state == "partial"
        member["status"] = "running"
        member["exit_code"] = None
        member.pop("error", None)
        member["started_at"] = _now()
        member["finished_at"] = None
        member["steps_completed"] = int(step)
        if best_tm is not None:
            member["best_val_tm"] = best_tm
        save_manifest(manifest_path, manifest)
        write_summary(summary_path, manifest)
        cmd = build_train_command(
            snapshot_path,
            int(member["seed"]),
            member_dir,
            val_seed,
            resume,
        )
        env = child_env(out_dir)
        mode = (
            f"resuming at step {step}" if resume else "starting fresh"
        )
        print(
            f"[ENSEMBLE] member {member['index']:02d} "
            f"(seed {member['seed']}): {mode}"
        )
        try:
            exit_code = run_member_command(
                cmd,
                member_dir / "train.log",
                env,
                int(member["index"]),
            )
        except Exception as exc:
            member["status"] = "failed"
            member["exit_code"] = 1
            member["error"] = f"failed to launch: {exc}"
            member["finished_at"] = _now()
            save_manifest(manifest_path, manifest)
            write_summary(summary_path, manifest)
            print(f"[ENSEMBLE] member {member['index']:02d} launch error: "
                  f"{exc}")
            return 1
        if exit_code != 0:
            member["status"] = "failed"
            member["exit_code"] = int(exit_code)
            member["finished_at"] = _now()
            save_manifest(manifest_path, manifest)
            write_summary(summary_path, manifest)
            print(
                f"[ENSEMBLE] member {member['index']:02d} failed with exit "
                f"code {exit_code}; stopping (fail-fast)."
            )
            return int(exit_code) if exit_code > 0 else 1

        state2, step2, best_tm2 = inspect_member(
            member_dir, total_steps, member
        )
        if state2 != "completed":
            message = (
                f"child exited 0 but member {member['index']:02d} is "
                f"{state2} at step {step2}/{total_steps}"
            )
            member["status"] = "failed"
            member["exit_code"] = 0
            member["error"] = message
            member["steps_completed"] = int(step2)
            member["finished_at"] = _now()
            save_manifest(manifest_path, manifest)
            write_summary(summary_path, manifest)
            raise RuntimeError(message)

        pruned = False
        if args.prune_last:
            try:
                pruned = prune_last_if_safe(member_dir, total_steps)
            except RuntimeError as exc:
                member["status"] = "failed"
                member["exit_code"] = 0
                member["error"] = f"prune-last verification failed: {exc}"
                member["finished_at"] = _now()
                save_manifest(manifest_path, manifest)
                write_summary(summary_path, manifest)
                raise
        _complete_member(member, step2, best_tm2)
        member["pruned_last"] = bool(pruned)
        save_manifest(manifest_path, manifest)
        write_summary(summary_path, manifest)
        best_label = "n/a" if best_tm2 is None else f"{best_tm2:.4f}"
        print(
            f"[ENSEMBLE] member {member['index']:02d} completed at step "
            f"{step2}/{total_steps} (best_val_tm={best_label})."
        )

    save_manifest(manifest_path, manifest)
    write_summary(summary_path, manifest)
    print(
        f"[ENSEMBLE] all {len(manifest['members'])} members completed -> "
        f"{out_dir}"
    )
    print(
        "[ENSEMBLE] next: python -m foldit.ensemble --manifest "
        f"{manifest_path} --out {out_dir / 'uncertainty'}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="ensemble output directory "
        "(default: <training.output_dir>/ensemble)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="explicit member seeds (alternative to --num-models)",
    )
    parser.add_argument(
        "--num-models",
        type=int,
        default=None,
        help=f"number of sequential members "
        f"(default: {DEFAULT_NUM_MODELS})",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="first seed for --num-models (default: config training.seed)",
    )
    parser.add_argument(
        "--val-seed",
        type=int,
        default=None,
        help="fixed validation RNG seed shared by all members "
        "(default: base seed + 1000)",
    )
    parser.add_argument(
        "--prune-last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="delete last.pt after verified completion (default: enabled)",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=DEFAULT_MIN_FREE_GB,
        help=f"minimum free disk GiB on checked paths "
        f"(default: {DEFAULT_MIN_FREE_GB})",
    )
    parser.add_argument(
        "--min-ram-gb",
        type=float,
        default=DEFAULT_MIN_RAM_GB,
        help=f"minimum available RAM GiB "
        f"(default: {DEFAULT_MIN_RAM_GB})",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        exit_code = run_ensemble(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"[ENSEMBLE] ERROR: {exc}\n")
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
