"""Tests for the ensemble training CLI and resume/state-machine logic."""

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from foldit import ensemble as ensemble_module
from foldit import train_ensemble as te
from foldit.cache import (
    DedupESMCacheWriter,
    cache_pool_name,
    cache_signature_hash_for_spec,
    sequence_checksum,
)
from foldit.config import (
    Config,
    resolve_split_filters,
    save_config,
)
from foldit.data import ProteinFlowMonomerDataset
from foldit.embedders import resolve_embedder_spec

from conftest import make_cfg, write_sidecar

REPO_ROOT = Path(__file__).resolve().parents[2]


def _save_last(path: Path, step: int, best_tm: float = 0.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": int(step), "best_val_tm": float(best_tm)}, path)


def _save_best(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": {}, "ema_state": {}}, path)


def _write_val_csv(path: Path, steps) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["step,val_tm"] + [f"{int(step)},0.5" for step in steps]
    path.write_text("\n".join(lines) + "\n")


def _ensemble_args(cfg_path: Path, out_dir: Path, *extra: str):
    argv = [
        "--config",
        str(cfg_path),
        "--output-dir",
        str(out_dir),
        "--min-free-gb",
        "0",
        "--min-ram-gb",
        "0",
        *extra,
    ]
    return te.build_parser().parse_args(argv)


def test_resolve_seeds_validation():
    assert te.resolve_seeds(None, 3, None, 10) == [10, 11, 12]
    assert te.resolve_seeds(None, None, None, 7) == [7, 8, 9, 10, 11]
    assert te.resolve_seeds(None, 2, 100, 7) == [100, 101]
    assert te.resolve_seeds([5, 9], None, None, 7) == [5, 9]
    with pytest.raises(ValueError, match="Duplicate"):
        te.resolve_seeds([1, 1], None, None, 7)
    with pytest.raises(ValueError, match="not both"):
        te.resolve_seeds([1], 2, None, 7)
    with pytest.raises(ValueError, match="base-seed"):
        te.resolve_seeds([1], None, 5, 7)
    with pytest.raises(ValueError, match=">= 1"):
        te.resolve_seeds(None, 0, None, 7)
    with pytest.raises(ValueError, match="range"):
        te.resolve_seeds([2**32], None, None, 7)


def test_canonical_config_hash_ignores_member_fields():
    cfg = make_cfg()
    baseline = te.canonical_config_hash(cfg)
    cfg.training.seed = 999
    cfg.training.output_dir = "/mnt/d/somewhere_else"
    cfg.training.resume = not cfg.training.resume
    assert te.canonical_config_hash(cfg) == baseline
    cfg.model.d_model = 128
    assert te.canonical_config_hash(cfg) != baseline
    cfg2 = make_cfg()
    cfg2.flow.tau = 0.02
    assert te.canonical_config_hash(cfg2) != baseline


def test_inspect_member_states(tmp_path):
    member = tmp_path / "member"
    state, step, best_tm = te.inspect_member(member, 4)
    assert (state, step, best_tm) == ("fresh", 0, None)

    _save_last(member / "last.pt", 2, 0.3)
    state, step, best_tm = te.inspect_member(member, 4)
    assert state == "partial" and step == 2
    assert best_tm == pytest.approx(0.3)

    _save_last(member / "last.pt", 4, 0.7)
    _save_best(member / "best.pt")
    state, step, best_tm = te.inspect_member(member, 4)
    assert state == "completed" and step == 4
    assert best_tm == pytest.approx(0.7)

    (member / "last.pt").unlink()
    _write_val_csv(member / "val_metrics.csv", [2, 4])
    state, step, _ = te.inspect_member(member, 4)
    assert state == "completed" and step == 4

    missing_best = tmp_path / "missing_best"
    _write_val_csv(missing_best / "val_metrics.csv", [4])
    with pytest.raises(RuntimeError, match="best.pt is missing"):
        te.inspect_member(
            missing_best, 4, {"status": "completed", "best_val_tm": 0.5}
        )

    missing_val = tmp_path / "missing_val"
    _save_best(missing_val / "best.pt")
    with pytest.raises(RuntimeError, match="val_metrics.csv"):
        te.inspect_member(
            missing_val, 4, {"status": "completed", "best_val_tm": 0.5}
        )

    last_without_best = tmp_path / "last_without_best"
    _save_last(last_without_best / "last.pt", 4)
    with pytest.raises(RuntimeError, match="best.pt is missing"):
        te.inspect_member(last_without_best, 4)


def test_prune_last_if_safe(tmp_path):
    incomplete = tmp_path / "incomplete"
    _save_last(incomplete / "last.pt", 2)
    _save_best(incomplete / "best.pt")
    assert not te.prune_last_if_safe(incomplete, 4)
    assert (incomplete / "last.pt").is_file()

    no_best = tmp_path / "no_best"
    _save_last(no_best / "last.pt", 4)
    assert not te.prune_last_if_safe(no_best, 4)
    assert (no_best / "last.pt").is_file()

    corrupt = tmp_path / "corrupt"
    _save_last(corrupt / "last.pt", 4)
    (corrupt / "best.pt").write_text("not a checkpoint")
    with pytest.raises(RuntimeError):
        te.prune_last_if_safe(corrupt, 4)
    assert (corrupt / "last.pt").is_file()

    good = tmp_path / "good"
    _save_last(good / "last.pt", 4)
    _save_best(good / "best.pt")
    assert te.prune_last_if_safe(good, 4)
    assert not (good / "last.pt").exists()


def test_check_resources_watchdog(monkeypatch, tmp_path):
    free = {"bytes": 100 * 2**30}
    ram = {"bytes": 8 * 2**30}
    monkeypatch.setattr(te, "_disk_check_paths", lambda _out: [tmp_path])
    monkeypatch.setattr(
        te.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=free["bytes"]),
    )
    monkeypatch.setattr(te, "_available_ram_bytes", lambda: ram["bytes"])
    te.check_resources(tmp_path, min_free_gb=5.0, min_ram_gb=2.0)

    free["bytes"] = 1 * 2**30
    with pytest.raises(RuntimeError, match="Low disk space"):
        te.check_resources(tmp_path, min_free_gb=5.0, min_ram_gb=2.0)
    free["bytes"] = 100 * 2**30
    ram["bytes"] = 1 * 2**30
    with pytest.raises(RuntimeError, match="Low available RAM"):
        te.check_resources(tmp_path, min_free_gb=5.0, min_ram_gb=2.0)


def test_child_env_sets_safe_cache_and_tmpdir(monkeypatch, tmp_path):
    monkeypatch.delenv("TMPDIR", raising=False)
    env = te.child_env(tmp_path)
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(
        tmp_path / "_compile_cache" / "inductor"
    )
    assert env["TRITON_CACHE_DIR"] == str(
        tmp_path / "_compile_cache" / "triton"
    )
    assert Path(env["TMPDIR"]).is_dir()
    assert Path(env["TORCHINDUCTOR_CACHE_DIR"]).is_dir()


def test_manifest_drift_guard(monkeypatch, tmp_path):
    cfg = make_cfg()
    cfg.training.total_steps = 4
    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    out = tmp_path / "ensemble"
    out.mkdir()
    manifest = {
        "format": te.MANIFEST_FORMAT,
        "config_hash": te.canonical_config_hash(cfg),
        "config_snapshot": "config.yaml",
        "total_steps": 4,
        "seeds": [42, 43],
        "val_seed": 1042,
        "members": te._build_members([42, 43]),
    }
    te.save_manifest(out / "manifest.json", manifest)
    changed = copy.deepcopy(cfg)
    changed.model.d_model = 128
    save_config(changed, cfg_path)
    monkeypatch.setattr(
        te, "preflight_data_and_cache", lambda _cfg: pytest.fail("preflight")
    )
    monkeypatch.setattr(
        te, "run_member_monitored", lambda *a, **k: pytest.fail("runner")
    )
    args = _ensemble_args(cfg_path, out, "--num-models", "2")
    with pytest.raises(RuntimeError, match="Config drift"):
        te.run_ensemble(args)


def test_run_ensemble_skip_resume_prune_and_idempotency(
    monkeypatch, tmp_path
):
    cfg = make_cfg()
    cfg.training.total_steps = 4
    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    out = tmp_path / "ensemble"
    member0 = out / "member_00_seed42"
    member1 = out / "member_01_seed43"
    _save_last(member0 / "last.pt", 4, 0.5)
    _save_best(member0 / "best.pt")
    _write_val_csv(member0 / "val_metrics.csv", [2, 4])
    _save_last(member1 / "last.pt", 2, 0.3)

    preflights = []
    resource_checks = []
    calls = []

    monkeypatch.setattr(
        te,
        "preflight_data_and_cache",
        lambda _cfg: preflights.append(True),
    )
    monkeypatch.setattr(
        te,
        "check_resources",
        lambda *a, **k: resource_checks.append(True),
    )
    monkeypatch.setattr(te, "child_env", lambda _out: {})

    def fake_run(config_path, seed, member_dir, val_seed, env,
                 member_index, **kwargs):
        del env
        calls.append((Path(config_path), seed, Path(member_dir), val_seed,
                      member_index, kwargs))
        (member_dir / "train.log").write_text("fake child\n")
        _save_last(member1 / "last.pt", 4, 0.6)
        _save_best(member1 / "best.pt")
        _write_val_csv(member1 / "val_metrics.csv", [2, 4])
        return te.MonitoredTrainResult(0, 0, False)

    monkeypatch.setattr(te, "run_member_monitored", fake_run)
    args = _ensemble_args(cfg_path, out, "--num-models", "2")
    assert te.run_ensemble(args) == 0
    assert len(preflights) == 1
    assert len(resource_checks) == 1
    assert len(calls) == 1
    (config_path, seed, member_dir, val_seed, member_index,
     kwargs) = calls[0]
    assert config_path == out / "config.yaml"
    assert seed == 43
    assert member_dir == member1
    assert val_seed == 1042
    assert member_index == 1
    assert kwargs["initial_resume"] is True
    assert kwargs["stall_timeout_min"] == te.DEFAULT_STALL_TIMEOUT_MIN
    assert kwargs["max_stall_retries"] == te.DEFAULT_MAX_STALL_RETRIES

    manifest = te.load_manifest(out / "manifest.json")
    assert [m["status"] for m in manifest["members"]] == [
        "completed",
        "completed",
    ]
    assert [m["pruned_last"] for m in manifest["members"]] == [True, True]
    assert not (member0 / "last.pt").exists()
    assert not (member1 / "last.pt").exists()
    with open(out / "ensemble_summary.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["status"] for row in rows] == ["completed", "completed"]
    assert (out / "config.yaml").is_file()

    preflights.clear()
    resource_checks.clear()
    calls.clear()
    monkeypatch.setattr(
        te, "run_member_monitored",
        lambda *a, **k: calls.append(a) or te.MonitoredTrainResult(
            0, 0, False),
    )
    assert te.run_ensemble(args) == 0
    assert not preflights
    assert not resource_checks
    assert not calls


def test_run_ensemble_fail_fast_updates_manifest(monkeypatch, tmp_path):
    cfg = make_cfg()
    cfg.training.total_steps = 4
    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    out = tmp_path / "ensemble"
    calls = []
    monkeypatch.setattr(te, "preflight_data_and_cache", lambda _cfg: None)
    monkeypatch.setattr(te, "check_resources", lambda *a, **k: None)
    monkeypatch.setattr(te, "child_env", lambda _out: {})
    monkeypatch.setattr(
        te,
        "run_member_monitored",
        lambda *a, **k: calls.append(a) or te.MonitoredTrainResult(
            7, 0, False),
    )
    args = _ensemble_args(cfg_path, out, "--num-models", "2")
    assert te.run_ensemble(args) == 7
    assert len(calls) == 1
    manifest = te.load_manifest(out / "manifest.json")
    assert manifest["members"][0]["status"] == "failed"
    assert manifest["members"][0]["exit_code"] == 7
    assert manifest["members"][1]["status"] == "pending"
    assert not (out / "manifest.json.tmp").exists()
    assert (out / "ensemble_summary.csv").is_file()


def test_run_ensemble_watchdog_aborts_before_child(monkeypatch, tmp_path):
    cfg = make_cfg()
    cfg.training.total_steps = 4
    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    out = tmp_path / "ensemble"
    launched = []
    monkeypatch.setattr(te, "preflight_data_and_cache", lambda _cfg: None)

    def fail_resources(*args, **kwargs):
        raise RuntimeError("Low disk space on test device")

    monkeypatch.setattr(te, "check_resources", fail_resources)
    monkeypatch.setattr(
        te, "run_member_monitored",
        lambda *a, **k: launched.append(a) or te.MonitoredTrainResult(
            0, 0, False),
    )
    args = _ensemble_args(cfg_path, out, "--num-models", "2")
    with pytest.raises(RuntimeError, match="Low disk space"):
        te.run_ensemble(args)
    assert not launched
    manifest = te.load_manifest(out / "manifest.json")
    assert [m["status"] for m in manifest["members"]] == [
        "pending",
        "pending",
    ]


def test_run_monitored_train_kills_stall_and_auto_resumes(tmp_path):
    flag = tmp_path / "attempts.txt"
    log_path = tmp_path / "train.log"
    script = (
        "import pathlib, sys, time\n"
        "flag = pathlib.Path(sys.argv[1])\n"
        "if not flag.exists():\n"
        "    flag.write_text('1')\n"
        "    print('attempt1-start', flush=True)\n"
        "    time.sleep(30)\n"
        "else:\n"
        "    print('attempt2-ok', flush=True)\n"
        "    sys.exit(0)\n"
    )

    def cmd_factory():
        return [sys.executable, "-c", script, str(flag)]

    stalls = []
    result = te.run_monitored_train(
        cmd_factory,
        log_path,
        _subprocess_env(),
        prefix="[test] ",
        stall_timeout_min=0.02,
        max_stall_retries=1,
        activity_paths=(),
        on_stall=stalls.append,
        kill_grace_s=0.5,
        gpu_release_s=0.0,
    )
    assert result.exit_code == 0
    assert not result.stall_exhausted
    assert result.stall_restarts == 1
    assert stalls == [1]
    text = log_path.read_text()
    assert "[STALL]" in text
    assert "attempt1-start" in text
    assert "attempt2-ok" in text


def test_run_monitored_train_stall_exhaustion_cleans_process_group(
    tmp_path,
):
    pid_file = tmp_path / "pids.txt"
    log_path = tmp_path / "train.log"
    script = (
        "import os, pathlib, subprocess, sys, time\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        "with p.open('a') as fh:\n"
        "    fh.write(f'{os.getpid()} {child.pid}\\n')\n"
        "time.sleep(30)\n"
    )
    stalls = []
    result = te.run_monitored_train(
        [sys.executable, "-c", script, str(pid_file)],
        log_path,
        _subprocess_env(),
        stall_timeout_min=0.01,
        max_stall_retries=1,
        on_stall=stalls.append,
        kill_grace_s=0.3,
        gpu_release_s=0.0,
    )
    assert result.stall_exhausted
    assert result.exit_code == 124
    assert result.stall_restarts == 2
    assert stalls == [1, 2]
    assert "[STALL]" in log_path.read_text()
    pids = [int(x) for x in pid_file.read_text().split()]
    assert len(pids) == 4
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            alive.append(pid)
        if not alive:
            break
        time.sleep(0.05)
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_run_ensemble_stall_exhaustion_fails_atomically(
    monkeypatch, tmp_path
):
    cfg = make_cfg()
    cfg.training.total_steps = 4
    cfg_path = tmp_path / "cfg.yaml"
    save_config(cfg, cfg_path)
    out = tmp_path / "ensemble"
    calls = []
    monkeypatch.setattr(te, "preflight_data_and_cache", lambda _cfg: None)
    monkeypatch.setattr(te, "check_resources", lambda *a, **k: None)
    monkeypatch.setattr(te, "child_env", lambda _out: {})

    def fake_monitored(*args, **kwargs):
        calls.append((args, kwargs))
        on_stall = kwargs["on_stall"]
        on_stall(1)
        on_stall(2)
        mid = te.load_manifest(out / "manifest.json")
        assert mid["members"][0]["stall_restarts"] == 2
        assert mid["members"][0]["status"] == "running"
        return te.MonitoredTrainResult(
            124, 2, True, "stall timeout test")

    monkeypatch.setattr(te, "run_member_monitored", fake_monitored)
    args = _ensemble_args(
        cfg_path,
        out,
        "--num-models",
        "2",
        "--stall-timeout-min",
        "0.02",
        "--max-stall-retries",
        "1",
    )
    assert te.run_ensemble(args) == 124
    assert len(calls) == 1
    assert calls[0][1]["stall_timeout_min"] == pytest.approx(0.02)
    assert calls[0][1]["max_stall_retries"] == 1
    manifest = te.load_manifest(out / "manifest.json")
    assert manifest["members"][0]["status"] == "failed"
    assert manifest["members"][0]["exit_code"] == 124
    assert manifest["members"][0]["stall_restarts"] == 2
    assert "stall watchdog exhausted" in manifest["members"][0]["error"]
    assert manifest["members"][1]["status"] == "pending"
    assert not (out / "manifest.json.tmp").exists()


def test_ensemble_manifest_handoff(tmp_path):
    cfg = make_cfg()
    cfg.training.total_steps = 4
    save_config(cfg, tmp_path / "config.yaml")
    for index, seed in enumerate((42, 43)):
        member_dir = tmp_path / f"member_{index:02d}_seed{seed}"
        member_dir.mkdir()
        _save_best(member_dir / "best.pt")
    manifest = {
        "format": te.MANIFEST_FORMAT,
        "config_hash": te.canonical_config_hash(cfg),
        "config_snapshot": "config.yaml",
        "members": [
            {"index": 0, "seed": 42, "dir": "member_00_seed42",
             "status": "completed"},
            {"index": 1, "seed": 43, "dir": "member_01_seed43",
             "status": "completed"},
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    paths, snapshot, config_hash = (
        ensemble_module.resolve_manifest_checkpoints(manifest_path)
    )
    assert paths == [
        tmp_path / "member_00_seed42" / "best.pt",
        tmp_path / "member_01_seed43" / "best.pt",
    ]
    assert snapshot == tmp_path / "config.yaml"
    assert config_hash == te.canonical_config_hash(cfg)

    manifest["members"][1]["status"] = "running"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not complete"):
        ensemble_module.resolve_manifest_checkpoints(manifest_path)

    manifest["members"][1]["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest))
    (tmp_path / "member_01_seed43" / "best.pt").unlink()
    with pytest.raises(ValueError, match="missing best.pt"):
        ensemble_module.resolve_manifest_checkpoints(manifest_path)


def _tiny_config(tmp_path: Path, total_steps: int = 4) -> Config:
    cfg = make_cfg()
    cfg.device = "cpu"
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.min_len = 10
    cfg.data.max_len = 24
    cfg.data.num_workers = 0
    cfg.data.pin_memory = False
    cfg.data.cluster_balanced = False
    cfg.data.val_max_proteins = 2
    cfg.data.pad_multiple = 16
    cfg.data.pad_to_max_len = False
    cfg.data.crop_len = None
    cfg.cache.enabled = True
    cfg.cache.dir = str(tmp_path / "cache")
    cfg.cache.embedder = "esmc_300m"
    cfg.cache.drop_pages = False
    cfg.training.batch_size = 2
    cfg.training.num_copies = 2
    cfg.training.total_steps = total_steps
    cfg.training.warmup_steps = 1
    cfg.training.log_interval = 1
    cfg.training.val_interval = 2
    cfg.training.checkpoint_interval = 2
    cfg.training.keep_checkpoints = 0
    cfg.training.compile = False
    cfg.training.output_dir = str(tmp_path / "base_run")
    cfg.flow.val_sample_steps = 2
    return cfg


def _write_tiny_cache(cfg: Config) -> None:
    spec = resolve_embedder_spec(cfg)
    for split in (cfg.data.train_split, cfg.data.val_split):
        ds = ProteinFlowMonomerDataset(cfg, split)
        pool = cache_pool_name(cfg, split)
        writer = DedupESMCacheWriter(
            cfg.cache.dir, pool, embed_dim=spec.embed_dim, resume=False
        )
        seen = set()
        for index in range(len(ds)):
            sha = sequence_checksum(ds.sequence(index))
            if sha in seen:
                continue
            seen.add(sha)
            hidden = torch.randn(ds.get_length(index), spec.embed_dim)
            writer.append(sha, hidden)
        writer.finalize(
            extra_meta={
                "split": split,
                "num_chains": len(ds),
                "filters": resolve_split_filters(cfg, split),
                "layer": spec.repr_layer,
                "model": spec.model_id,
                "embedder": spec.name,
                "signature": cache_signature_hash_for_spec(
                    spec, cfg, split
                ),
            }
        )


def _subprocess_env() -> dict:
    env = os.environ.copy()
    env.setdefault("TMPDIR", "/dev/shm/foldit_tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_cli(command, env):
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )


def _best_weights_differ(path_a: Path, path_b: Path) -> bool:
    ckpt_a = torch.load(path_a, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(path_b, map_location="cpu", weights_only=False)
    state_a = ckpt_a["model_state"]
    state_b = ckpt_b["model_state"]
    assert state_a.keys() == state_b.keys()
    return any(
        not torch.equal(state_a[key], state_b[key]) for key in state_a
    )


def test_subprocess_smoke_fresh_resume_and_idempotent(tmp_path):
    cfg = _tiny_config(tmp_path)
    write_sidecar(tmp_path, "train", [12, 14, 16, 18])
    write_sidecar(tmp_path, cfg.data.val_split, [12, 16])
    _write_tiny_cache(cfg)
    cfg_path = tmp_path / "tiny.yaml"
    save_config(cfg, cfg_path)
    env = _subprocess_env()
    out = tmp_path / "ensemble"

    result = _run_cli(
        [
            sys.executable,
            "-m",
            "foldit.train_ensemble",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out),
            "--num-models",
            "2",
            "--base-seed",
            "42",
            "--min-free-gb",
            "0",
            "--min-ram-gb",
            "0",
        ],
        env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (out / "config.yaml").is_file()
    assert (out / "manifest.json").is_file()
    assert (out / "ensemble_summary.csv").is_file()
    manifest = te.load_manifest(out / "manifest.json")
    assert [m["status"] for m in manifest["members"]] == [
        "completed",
        "completed",
    ]
    assert [m["pruned_last"] for m in manifest["members"]] == [True, True]
    member0 = out / "member_00_seed42"
    member1 = out / "member_01_seed43"
    for member_dir in (member0, member1):
        assert (member_dir / "train.log").is_file()
        assert (member_dir / "train.log").stat().st_size > 0
        assert (member_dir / "best.pt").is_file()
        assert not (member_dir / "last.pt").exists()
    assert _best_weights_differ(
        member0 / "best.pt", member1 / "best.pt"
    )

    # Simulate a completed member plus a member that crashed at step 2.
    out2 = tmp_path / "ensemble_resume"
    copied_member0 = out2 / "member_00_seed42"
    copied_member0.mkdir(parents=True)
    for name in ("best.pt", "val_metrics.csv", "train_metrics.csv"):
        source = member0 / name
        if source.is_file():
            shutil.copy2(source, copied_member0 / name)
    partial_cfg = copy.deepcopy(cfg)
    partial_cfg.training.total_steps = 2
    partial_cfg_path = tmp_path / "partial.yaml"
    save_config(partial_cfg, partial_cfg_path)
    partial_member = out2 / "member_01_seed43"
    partial = _run_cli(
        [
            sys.executable,
            "-m",
            "foldit.train",
            "--config",
            str(partial_cfg_path),
            "--seed",
            "43",
            "--output-dir",
            str(partial_member),
            "--val-seed",
            "1042",
            "--no-resume",
        ],
        env,
    )
    assert partial.returncode == 0, partial.stdout + partial.stderr
    partial_ckpt = torch.load(
        partial_member / "last.pt", map_location="cpu", weights_only=False
    )
    assert partial_ckpt["step"] == 2

    resumed = _run_cli(
        [
            sys.executable,
            "-m",
            "foldit.train_ensemble",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out2),
            "--num-models",
            "2",
            "--base-seed",
            "42",
            "--min-free-gb",
            "0",
            "--min-ram-gb",
            "0",
        ],
        env,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert "already completed; skipping" in resumed.stdout
    assert "resuming at step 2" in resumed.stdout
    assert not (copied_member0 / "train.log").exists()
    assert "resumed step 2" in (partial_member / "train.log").read_text()
    assert not (partial_member / "last.pt").exists()
    resumed_manifest = te.load_manifest(out2 / "manifest.json")
    assert [m["status"] for m in resumed_manifest["members"]] == [
        "completed",
        "completed",
    ]
    assert [m["pruned_last"] for m in resumed_manifest["members"]] == [
        True,
        True,
    ]
    assert (partial_member / "best.pt").is_file()

    before_mtime = (partial_member / "best.pt").stat().st_mtime_ns
    rerun = _run_cli(
        [
            sys.executable,
            "-m",
            "foldit.train_ensemble",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out2),
            "--num-models",
            "2",
            "--base-seed",
            "42",
            "--min-free-gb",
            "0",
            "--min-ram-gb",
            "0",
        ],
        env,
    )
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert rerun.stdout.count("already completed; skipping") == 2
    assert "starting fresh" not in rerun.stdout
    assert "resuming at step" not in rerun.stdout
    assert "[member " not in rerun.stdout
    assert (partial_member / "best.pt").stat().st_mtime_ns == before_mtime
