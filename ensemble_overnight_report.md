# Overnight Ensemble Training Report

Generated: 2026-12-21 13:30:26 (T0 epoch 1797812983) | Total wall clock: **12.01 h** (hard cap 12.0 h)

## 1. Executive Summary

- **Branch**: n/a
- **M**: n/a members
- **Total steps**: n/a
- **Total wall clock**: 12.01 h
- **Final ensemble directory**: `n/a`
- **Manifest**: `n/a`
- **Phase 3 UQ evaluation**: skipped (not started)
- **Guard commit**: `668cbf7`; pytest: **94 passed**
- **Status**: FAILED/PARTIAL — see Resource & Safety Audit.

## 2. Phase 0 Hardening Audit

- Guard commit: `668cbf7` (`Add per-step non-finite loss/grad skip guard to training loop`).
- Unit/functional test suite: **94 passed** (`python -m pytest foldit/tests -q`).
- Non-finite steps caught & skipped across the entire overnight run: **0**
- Offending parameter names observed: none
- Guard limits: abort after 5 consecutive or 25 total skipped steps; skipped steps bypass clipping/optimizer/scheduler/EMA.
- Transient infrastructure event: first `11M @ 60k` attempt hit a WSL host GPU allocation failure (`torch.AcceleratorError: CUDA error: out of memory` in the pin-memory thread; kernel `dxgvmb_send_create_allocation` failed). Archived attempt details:
  - `phase1_attempt1_20261221_020143`: reached step 7700, out of memory, AcceleratorError, Traceback, status=1 1797813455 1797814180
  - Mitigation: `data.pin_memory: false` in `configs/sf2_tiny_11m_60k.yaml` (commit `b07bdac`) to avoid the failing pinned-host allocation path; the orchestrator retries transient failures.

## 3. Phase 1: `11M @ 60k` Results & Decision Gate

- Config: `configs/sf2_tiny_11m_60k.yaml`; seed 42, val_seed 1042; steps: n/a
- Wall clock (T_11m): **nan h** (attempt wall nan h); active train nan s; steady nan ms/step; peak VRAM nan GiB; skips n/a

### Validation progression (`member_00_seed42/val_metrics.csv`, deduplicated by step)

| step | val_tm | val_rmsd | val_gdt | val_bond_len_err | val_clash | val_chirality_right_pct | val_n_proteins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5000 | 0.4759 | 7.2800 | 0.4203 | 0.1151 | 0.0130 | 56.1 | 174 |
| 10000 | 0.5103 | 6.8389 | 0.4568 | 0.0880 | 0.0075 | 63.1 | 174 |
| 15000 | 0.6887 | 4.0225 | 0.6387 | 0.0754 | 0.0059 | 98.5 | 174 |
| 20000 | 0.6972 | 3.9074 | 0.6487 | 0.0700 | 0.0042 | 98.1 | 174 |
| 25000 | 0.6968 | 3.8770 | 0.6489 | 0.0645 | 0.0044 | 97.7 | 174 |
| 30000 | 0.6954 | 3.9893 | 0.6480 | 0.0599 | 0.0052 | 98.2 | 174 |

### `probe_eval_m0` (`K=5`, `S=200`, `sde`, `tau=0.01`)

_probe eval summary unavailable._

### Decision Gate Scorecard

Gate not evaluated: n/a


## 4. Phase 2: Ensemble Training Summary

_Ensemble did not run._

## 5. Phase 3: UQ Summary

- Skipped: not started
- Exact command for morning:

```bash
n/a
```

## 6. Resource & Safety Audit

- Start `df -BG` available: `/` 860 GiB, `/mnt/c` 11 GiB, `/mnt/d` 211 GiB; start available RAM 20 GiB
- End `df -BG` available: `/` 859.7 GiB, `/mnt/c` 18.74 GiB, `/mnt/d` 209.79 GiB; end available RAM 20.07 GiB
- Minimum available RAM observed by sampler: **16.97 GiB**
- Peak training VRAM (max across all member runs): **1.83 GiB** (limit 10.5 GiB)
- Safety abort thresholds: `/` < 5.0 GiB, `/mnt/c` < 5.0 GiB, `/mnt/d` < 25.0 GiB, RAM < 2.0 GiB; hard cap 12.0 h.

### Exact next command

```bash
cd /home/noaha/FolDiT && /home/noaha/graphrnn_env/bin/python -m foldit.train --config configs/sf2_tiny_11m_60k.yaml --seed 42 --val-seed 1042 --no-resume --output-dir /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42
```

### Orchestrator error

```text
Hard 12h cap reached before Phase 1
Traceback (most recent call last):
  File "/mnt/d/foldit_data/runs/overnight_orchestrator.py", line 1345, in main
    phase1 = run_phase1()
             ^^^^^^^^^^^^
  File "/mnt/d/foldit_data/runs/overnight_orchestrator.py", line 424, in run_phase1
    raise RuntimeError("Hard 12h cap reached before Phase 1")
RuntimeError: Hard 12h cap reached before Phase 1

```

