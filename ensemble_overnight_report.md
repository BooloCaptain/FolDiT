# Overnight Ensemble Training Report — INTERIM STATUS

**STATUS: IN PROGRESS** — this is an interim snapshot. The unattended
orchestrator (`/mnt/d/foldit_data/runs/overnight_orchestrator.py`, PID 45495)
is running the pipeline and will overwrite this file with the final morning
report and commit it when the adaptive ensemble run completes.

- T0 epoch: `1797812983` (2026-12-21 ~01:29 UTC)
- Elapsed at this snapshot: **0.64 h** (hard cap 12.0 h)
- Current phase: **Phase 1 — `11M @ 60k`** (restarted after a transient WSL
  GPU allocation failure; see below)
- Python: `/home/noaha/graphrnn_env/bin/python` (torch 2.13 ROCm, RX 9070 XT)
- Branch: `ensemble/train-cli` (no merge, no push)

## 1. Executive Summary (current)

- Phase 0 hardening: complete and committed.
- Phase 1: restarted at 02:06 (local) after attempt 1 hit a transient WSL GPU
  allocation failure at ~step 7700. The orchestrator runs it unattended with
  retries and will evaluate the decision gate on completion.
- Phase 2/3/4: delegated to the unattended orchestrator (gate → Branch A 11M
  ensemble or Branch B 51M ensemble → optional K=10 UQ → final report + git
  commit).

## 2. Phase 0 Hardening Audit

- Guard commit: `668cbf7` — *Add per-step non-finite loss/grad skip guard to
  training loop*.
- Config commit: `fef03f2` — *Add 11M @ 60k production config for overnight
  ensemble probe*.
- Mitigation commit: `b07bdac` — *Disable pin_memory in 11M config after
  transient WSL GPU allocation failure*.
- Test suite: **94 passed** (`python -m pytest foldit/tests -q`), including
  new tests that verify an `inf` gradient step is skipped without weight
  poisoning and that 5 consecutive non-finite steps raise `RuntimeError`.
- Guard semantics: every step checks `torch.isfinite(loss)` and
  `get_total_norm(grads)` before clipping; non-finite steps skip clipping,
  optimizer, scheduler and EMA updates; abort at 5 consecutive or 25 total
  skips; run-end summary line logs `non-finite skips total=N`.
- Non-finite steps caught & skipped across the overnight run so far: **0**.

### Transient infrastructure event (Phase 1 attempt 1)

- At ~step 7700 (725 s after start) the run died with
  `torch.AcceleratorError: CUDA error: out of memory` in the DataLoader
  pin-memory thread. Kernel log showed `dxgvmb_send_create_allocation:
  send_create_allocation failed` at 01:49:37 — a WSL host GPU allocation
  failure, not a model or guard failure (training peak VRAM was 1.83 GiB).
- Failed attempt preserved at:
  `/mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/_failed_attempts/phase1_attempt1_20261221_020143`
  (reached step 7700; val at 5000: `val_tm=0.4777`, `val_bond_len_err=0.1156`,
  `val_clash=0.0152`, `val_chirality_right_pct=55.56`, 174 proteins).
- Mitigation: `data.pin_memory: false` in `configs/sf2_tiny_11m_60k.yaml`
  (and the generated 51M branch config) to avoid the failing pinned-host
  allocation path; the orchestrator retries Phase 1 up to 3 times and resumes
  from `last.pt` when available.

## 3. Phase 1: `11M @ 60k` (in progress)

- Config: `configs/sf2_tiny_11m_60k.yaml` — 11.03M params, d_model 256,
  4/6 layers, `esmc_600m`, `crop_len: 128`, `cluster_balanced: true`,
  `pad_to_max_len: true`, `sde`, `tau=0.01`, `sde_eta=0.05`,
  `val_interval: 5000`, `checkpoint_interval: 10000`, `keep_checkpoints: 0`.
- Run: `seed 42`, `val_seed 1042`, 60,000 steps into
  `/mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42`.
- Latest snapshot (step 1000): loss ~1.87, ~84.7 ms/step steady,
  peak VRAM **1.83 GiB**, 0 skipped steps.
- Validation progression, probe evaluation, and the 5-criterion decision gate
  will be filled in by the orchestrator on completion.

### Decision gate (to be evaluated by the orchestrator)

1. `best val_tm >= 0.708`
2. `val_bond_len_err <= 0.048` (best or final 60k)
3. `val_clash <= 0.0045` (best or final 60k)
4. `val_chirality_right_pct >= 97.0` (best/final) and `>= 90.0` by step 20000
5. Clean exit 0, `total_skips <= 5`, peak VRAM `< 4.0 GiB`

- Pass → Branch A: `M = min(9, max(6, 1 + floor((11.2 - E_hr) / T_11m_hr)))`
  `11M` members in `/mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens` (reusing
  Member 0).
- Fail → Branch B: 51M `sf2_mini` ensemble, `M = 5`, 50k steps if `E_hr <= 2.2`
  else 45k, in `/mnt/d/foldit_data/runs/sf2_mini_ens5`.

## 4. Phase 2/3/4 (pending)

- The orchestrator will run `foldit.train_ensemble`, monitor startup, run the
  K=10 UQ evaluation if `E_hr <= 11.2`, write the final report, and commit
  `ensemble_overnight_report.md` (+ `configs/sf2_mini_ens5.yaml` if Branch B)
  on `ensemble/train-cli`. No merge or push.

## 5. Resource & Safety Audit (snapshot)

- T0 resources: `/` 860 GiB, `/mnt/c` 11 GiB, `/mnt/d` 211 GiB free;
  available RAM 20 GiB (`/mnt/c` fluctuates 11–20 GiB due to host activity).
- Latest resources: `/` 860 GiB, `/mnt/c` 20 GiB, `/mnt/d` 211 GiB free;
  available RAM ~20 GiB.
- Peak training VRAM so far: **1.83 GiB** (limit 10.5 GiB).
- All outputs/caches on `/mnt/d`; `TMPDIR=/dev/shm/foldit_tmp`;
  `PYTHONDONTWRITEBYTECODE=1`; `keep_checkpoints: 0`.
- Abort thresholds enforced by the orchestrator: `/` < 5 GiB, `/mnt/c` < 5 GiB,
  `/mnt/d` < 25 GiB, available RAM < 2 GiB; hard cap 12.0 h.

### Monitoring and resume commands

```bash
# Live orchestrator status and log
cat /mnt/d/foldit_data/runs/overnight_orchestrator_status.json
tail -f /mnt/d/foldit_data/runs/overnight_orchestrator.log

# Phase 1 progress
tail -f /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42/train.log
tail -n 5 /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42/train_metrics.csv
cat /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42/val_metrics.csv
```

If the orchestrator is interrupted, resume it with:

```bash
cd /home/noaha/FolDiT && nohup setsid /home/noaha/graphrnn_env/bin/python \
  /mnt/d/foldit_data/runs/overnight_orchestrator.py \
  >> /mnt/d/foldit_data/runs/overnight_orchestrator_stdout.log 2>&1 < /dev/null &
```
