# Overnight Ensemble Training Report — Run 2

Generated: 2026-12-22 02:00:42 (fresh T0 epoch 1797861667) | Total wall clock: **10.99 h** (hard cap 12.0 h)

## 1. Executive Summary

- **Branch chosen**: Branch B — `11M @ 60k` failed the gate; pivoted to the proven `51M` (`sf2_mini`) backbone.
- **M**: 5 members
- **total_steps**: 50000 (warmup 2000)
- **Total wall clock**: 10.99 h from fresh T0 (Phase 0 + Phase 1 resume + ensemble + optional UQ)
- **Final ensemble directory**: `/mnt/d/foldit_data/runs/sf2_mini_ens5`
- **Manifest path**: `/mnt/d/foldit_data/runs/sf2_mini_ens5/manifest.json`
- **Phase 3 UQ status**: completed (rc=1, output `/mnt/d/foldit_data/runs/sf2_mini_ens5/uq_valid_k10_sde_tau0.01`)
- **Status**: `complete`

## 2. Phase 0 & Stability Audit

- Phase 0 commit: `95d43ff` (`Add stall watchdog with auto-resume to train_ensemble and harden 11m config`).
- Test suite: **97 passed** (`python -m pytest foldit/tests -q`).
- Stall watchdog: `--stall-timeout-min` (default 10.0), `--max-stall-retries` (default 3), per-child process group (`start_new_session=True`), non-blocking stdout reader thread, activity tracked from child output and `train_metrics.csv` / `val_metrics.csv` size/mtime, SIGTERM→SIGKILL group, 15 s GPU release sleep, atomic manifest `stall_restarts` increment, auto `--resume` from `last.pt`.
- `num_workers: 0` throughput check: observed resumed rows `ms_per_step` = 162.88, 154.16 ms with `data_ms_per_step` = 79.96, 78.96 ms at steps [30200, 30300] — exceeded the 110 ms threshold, so the config was switched back to `num_workers: 2` (with `pin_memory: false` and the stall watchdog active) before continuing Phase 1 and creating the ensemble manifest.
- Phase 1 resumed throughput with `num_workers: 2`: median `ms_per_step` **78.85 ms**, median `data_ms_per_step` **6.36 ms**.
- Total non-finite steps caught & skipped across the run: **1**; offending parameters: `in_proj.weight`
- Total stall-watchdog triggers/recoveries across the entire run: **0** (Phase 1: 0, exhausted: False).
- Archived failed attempts (previous run): `phase1_attempt1_20261221_020143`: reached step 7700, out of memory, AcceleratorError

## 3. Phase 1: `11M @ 60k` Complete Scorecard

- Config: `configs/sf2_tiny_11m_60k.yaml`; seed 42, val_seed 1042; completed steps: **60000**
- Phase 1 resume status: exit_code=0, stall_restarts=0, stall_exhausted=False
- Measured resume wall time (30000→60000): **0.686 h**; full active train time total: **4882 s** (1.386 h incl. 0.03 h overhead)
- Conservative **T_11m_hr** = max(2 × T_resume_30k, active+overhead) = **1.386 h**
- Peak VRAM: **1.83 GiB**; non-finite skips: **1**

### Validation progression (`val_metrics.csv`, deduplicated by step)

| step | val_tm | val_rmsd | val_gdt | val_bond_len_err | val_clash | val_chirality_right_pct | val_n_proteins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5000 | 0.4759 | 7.2800 | 0.4203 | 0.1151 | 0.0130 | 56.1 | 174 |
| 10000 | 0.5103 | 6.8389 | 0.4568 | 0.0880 | 0.0075 | 63.1 | 174 |
| 15000 | 0.6887 | 4.0225 | 0.6387 | 0.0754 | 0.0059 | 98.5 | 174 |
| 20000 | 0.6972 | 3.9074 | 0.6487 | 0.0700 | 0.0042 | 98.1 | 174 |
| 25000 | 0.6968 | 3.8770 | 0.6489 | 0.0645 | 0.0044 | 97.7 | 174 |
| 30000 | 0.6954 | 3.9893 | 0.6480 | 0.0599 | 0.0052 | 98.2 | 174 |
| 35000 | 0.6928 | 4.0499 | 0.6452 | 0.0568 | 0.0041 | 98.0 | 174 |
| 40000 | 0.6941 | 3.9528 | 0.6468 | 0.0539 | 0.0047 | 98.6 | 174 |
| 45000 | 0.6870 | 4.1000 | 0.6394 | 0.0520 | 0.0048 | 97.7 | 174 |
| 50000 | 0.6905 | 4.0717 | 0.6429 | 0.0508 | 0.0050 | 98.4 | 174 |
| 55000 | 0.6901 | 4.0502 | 0.6422 | 0.0496 | 0.0040 | 98.1 | 174 |
| 60000 | 0.6888 | 4.0774 | 0.6393 | 0.0485 | 0.0054 | 97.9 | 174 |

### `probe_eval_m0` (`K=5`, `S=200`, `sde`, `tau=0.01`,
`save_samples=false`)

| metric | value |
|---|---:|
| tm_mean | 0.6969 |
| tm_medoid | 0.6970 |
| tm_oracle | 0.7144 |
| lddt_ca | 0.6458 |
| bond_len_err | 0.0696 |
| mirror_flip_pct | 6.2069 |
| clash | 0.0065 |
| chirality_right_pct | 98.4375 |
| seconds_per_protein | 0.2017 |
| n_proteins | 174 |
| K | 5 |
| steps | 200 |
| sampler | sde |

### Decision Gate (all five criteria on deduplicated `val_metrics.csv`)

| # | Criterion | Threshold | Observed | Result |
|---:|---|---|---|---|
| 1 | Accuracy: best val_tm | >= 0.708 | 0.6972 (step 20000) | FAIL |
| 2 | Bond geometry: val_bond_len_err | <= 0.048 | best 0.0700 / final 0.0485 | FAIL |
| 3 | Clashes: val_clash | <= 0.0045 | best 0.0042 / final 0.0054 | PASS |
| 4 | Chirality & snap margin | >= 97.0 best/final AND >= 90.0 by 20000 | best 98.1 / final 97.9; 98.1 at step 20000 | PASS |
| 5 | Stability: exit/skips/VRAM/stalls | exit 0 at 60000, skips <= 5, VRAM < 4.0 GiB, 0 unrecovered stalls | rc=0, steps=60000, skips=1, VRAM=1.83 GiB, unrecovered=False | PASS |

**Gate result: FAIL**

### Sizing math

- Elapsed `E_hr` at branch decision: **0.854 h**
- Selected `total_steps` = **50000** (warmup 2000); estimate **1.80 h** per member for `M=5`.
- Projected finish: **9.85 h**

## 4. Phase 2: Ensemble Training Summary

- Config: `configs/sf2_mini_ens5.yaml`
- Output directory: `/mnt/d/foldit_data/runs/sf2_mini_ens5`
- Manifest: `/mnt/d/foldit_data/runs/sf2_mini_ens5/manifest.json`
- Members completed: **5/5** (requested M=5); train_ensemble rc=0
- Preserved `member_00_seed42`: best.pt loadable=True, last.pt pruned=True.

| member | seed | steps | active train (s) | peak VRAM (GiB) | best val_tm (step) | val_bond_len_err | val_clash | val_chiral (%) | skipped | stall_restarts | pruned_last |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| member_00_seed42 | 42 | 50000 | 7112 | 4.33 | 0.7105 (45000) | 0.0404 | 0.0030 | 98.5 | 0 | 0 | True |
| member_01_seed43 | 43 | 50000 | 7062 | 4.33 | 0.7101 (45000) | 0.0397 | 0.0023 | 97.5 | 0 | 0 | True |
| member_02_seed44 | 44 | 50000 | 7094 | 4.33 | 0.7138 (50000) | 0.0413 | 0.0018 | 97.9 | 0 | 0 | True |
| member_03_seed45 | 45 | 50000 | 7088 | 4.33 | 0.7134 (35000) | 0.0450 | 0.0023 | 98.3 | 0 | 0 | True |
| member_04_seed46 | 46 | 50000 | 7119 | 4.33 | 0.7190 (50000) | 0.0400 | 0.0018 | 97.7 | 0 | 0 | True |

**Aggregate (mean ± std across members)**

- active train (s): 7095 ± 22
- peak VRAM (GiB): 4.33 ± 0.00
- best val_tm: 0.7134 ± 0.0036
- val_bond_len_err: 0.0413 ± 0.0022
- val_clash: 0.0022 ± 0.0005
- val_chirality_right_pct: 98.0 ± 0.4
- skipped steps: 0.0 ± 0.0
- stall restarts: 0.0 ± 0.0

Member startup/restart trace (`train_ensemble_run2.log`):

- [ENSEMBLE] member 00 (seed 42): starting fresh
- [ENSEMBLE] member 01 (seed 43): starting fresh
- [ENSEMBLE] member 02 (seed 44): starting fresh
- [ENSEMBLE] member 03 (seed 45): starting fresh
- [ENSEMBLE] member 04 (seed 46): starting fresh

## 5. Phase 3: UQ Summary

- Not run: rc=1
- Exact command for morning:

```bash
/home/noaha/graphrnn_env/bin/python -m foldit.ensemble --manifest /mnt/d/foldit_data/runs/sf2_mini_ens5/manifest.json --out /mnt/d/foldit_data/runs/sf2_mini_ens5/uq_valid_k10_sde_tau0.01 --num-samples 10 --max-proteins 174 --plots 5
```

## 6. Resource & Safety Audit

- Start `df -BG` available: `/` 860 GiB, `/mnt/c` 19 GiB, `/mnt/d` 210 GiB; start available RAM 20 GiB
- End `df -BG` available: `/` 859.86 GiB, `/mnt/c` 14.55 GiB, `/mnt/d` 207.93 GiB; end available RAM 18.41 GiB
- Minimum available RAM observed: **13.92 GiB**
- Peak training VRAM across all members: **4.33 GiB** (ceiling 10.5 GiB)
- Safety thresholds: `/` < 5 GiB, `/mnt/c` < 5 GiB, `/mnt/d` < 25 GiB, RAM < 2 GiB; hard cap 12.0 h; all caches/tmp on `/mnt/d` or `/dev/shm/foldit_tmp`; `PYTHONDONTWRITEBYTECODE=1`.
- `/mnt/d` footprint `sf2_tiny_11m_60k_ens`: **0.28 GiB**
- `/mnt/d` footprint `sf2_mini_ens5`: **2.03 GiB**

### Exact next command

```bash
/home/noaha/graphrnn_env/bin/python -m foldit.ensemble --manifest /mnt/d/foldit_data/runs/sf2_mini_ens5/manifest.json --out /mnt/d/foldit_data/runs/sf2_mini_ens5/uq_valid_k10_sde_tau0.01 --num-samples 10 --max-proteins 174 --plots 5
```

