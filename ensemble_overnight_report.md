# Overnight Ensemble Training Report — 10-Member Final

Generated: 2026-12-22 12:03:12 (original T0 epoch 1797861667; extension T0 epoch 1797900112)
Total wall clock from original T0: **21.03 h**; extension wall clock: **10.36 h** (user-approved ~10 h extension; extension hard cap 12.0 h).

## 1. Executive Summary

- **Branch chosen**: Branch B — `11M @ 60k` failed the 5-criterion gate; pivoted to the proven `51M` (`sf2_mini`) backbone.
- **M**: **10** members total (5 original seeds 42–46 + 5 extension seeds 47–51)
- **total_steps**: 50000 per member (warmup 2000), `val_seed=1042`
- **Combined ensemble directory**: `/mnt/d/foldit_data/runs/sf2_mini_ens10`
- **Manifest path**: `/mnt/d/foldit_data/runs/sf2_mini_ens10/manifest.json`
- **Total wall clock**: 21.03 h from original T0 (10.36 h extension)
- **Phase 3 UQ status**: not run (n/a)
- **Overall status**: `failed`
- **Error**: `'PosixPath' object has no attribute 'flush'
Traceback (most recent call last):
  File "/mnt/d/foldit_data/runs/overnight_extension_run3.py", line 971, in main
    combined = build_combined()
               ^^^^^^^^^^^^^^^^
  File "/mnt/d/foldit_data/runs/overnight_extension_run3.py", line 503, in bu`

## 2. Phase 0 & Stability Audit

- Phase 0 guard/watchdog commit: `95d43ff` (`Add stall watchdog with auto-resume to train_ensemble and harden 11m config`).
- Test suite: **97 passed** (`python -m pytest foldit/tests -q`).
- Stall watchdog: 10 min timeout, 3 retries, process-group kill, non-blocking stdout reader, activity from output + `train_metrics.csv`/`val_metrics.csv`, 15 s GPU release sleep, atomic `stall_restarts`, auto `--resume` from `last.pt`.
- `num_workers: 0` check: observed `ms_per_step` = 162.88, 154.16 ms with `data_ms_per_step` = 79.96, 78.96 ms (steps [30200, 30300]); switched back to `num_workers: 2` (with `pin_memory: false`).
- Phase 1 resumed throughput (`num_workers: 2`): median `ms_per_step` **78.85 ms**, median `data_ms_per_step` **6.36 ms**.
- Total non-finite steps caught & skipped across the run: **1**; offending parameters: `in_proj.weight`
- Total stall-watchdog triggers/recoveries across the entire run: **0** (unrecovered: `False` in Phase 1; extension half completed with `True`).

## 3. Phase 1: `11M @ 60k` Complete Scorecard

- Config: `configs/sf2_tiny_11m_60k.yaml`; seed 42, val_seed 1042; steps completed: **60000**
- Resume wall time 30000→60000: **0.686 h**; active total: **4882 s** (1.386 h incl. 0.03 h overhead); conservative **T_11m_hr = 1.386 h**
- Peak VRAM: **1.83 GiB**; non-finite skips: **1**

### Validation progression (`member_00_seed42/val_metrics.csv`, deduplicated by step)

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

### `probe_eval_m0` (`K=5`, `S=200`, `sde`, `tau=0.01`, `save_samples=false`)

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

### Decision Gate (five criteria on deduplicated `val_metrics.csv`)

| # | Criterion | Threshold | Observed | Result |
|---:|---|---|---|---|
| 1 | Accuracy: best val_tm | >= 0.708 | 0.6972 (step 20000) | FAIL |
| 2 | Bond geometry: val_bond_len_err | <= 0.048 | best 0.0700 / final 0.0485 | FAIL |
| 3 | Clashes: val_clash | <= 0.0045 | best 0.0042 / final 0.0054 | PASS |
| 4 | Chirality & snap margin | >= 97.0 best/final AND >= 90.0 by 20000 | best 98.1 / final 97.9; 98.1 at step 20000 | PASS |
| 5 | Stability: exit/skips/VRAM/stalls | exit 0 at 60000, skips <= 5, VRAM < 4.0 GiB, 0 unrecovered stalls | rc=0, steps=60000, skips=1, VRAM=1.83 GiB, unrecovered=False | PASS |

**Gate result: FAIL**

### Branch / sizing math

- Elapsed `E_hr` at Branch B decision: **0.854 h**
- Initial Branch B: `total_steps=50000`, warmup 2000, M=5, est 1.80 h/member, projected 9.85 h.
- User-approved extension: train 5 more identical 51M @ 50k members (seeds 47–51) into `sf2_mini_ens5_b` and combine into 10-member `sf2_mini_ens10` via a symlinked manifest (no retraining of the first half). Extension wall clock: **10.36 h**; hard cap 12.0 h.

## 4. Phase 2: Ensemble Training Summary (10 members)

_No combined manifest yet._

- First half: `sf2_mini_ens5` (seeds 42–46); extension half: `sf2_mini_ens5_b` (seeds 47–51); combined directory: `sf2_mini_ens10` (member directories are symlinks to the source member directories).

## 5. Phase 3: UQ Summary

- Not run: not started
- Exact command for morning:

```bash
n/a
```

## 6. Resource & Safety Audit

- Start `df -BG` available: `/` 860 GiB, `/mnt/c` 19 GiB, `/mnt/d` 210 GiB; start available RAM 20 GiB
- End `df -BG` available: `/` 859.86 GiB, `/mnt/c` 14.94 GiB, `/mnt/d` 205.93 GiB; end available RAM 18.54 GiB
- Minimum available RAM observed: **13.92 GiB**
- Peak training VRAM across all runs: **4.33 GiB** (ceiling 10.5 GiB)
- Safety thresholds: `/` < 5 GiB, `/mnt/c` < 5 GiB, `/mnt/d` < 25 GiB, RAM < 2 GiB; extension hard cap 12.0 h; all caches/tmp on `/mnt/d` or `/dev/shm/foldit_tmp`; `PYTHONDONTWRITEBYTECODE=1`.
- `/mnt/d` footprint `sf2_tiny_11m_60k_ens`: **0.28 GiB**
- `/mnt/d` footprint `sf2_mini_ens5`: **2.03 GiB**
- `/mnt/d` footprint `sf2_mini_ens5_b`: **2.01 GiB**
- Total `/mnt/d` run footprint (excl. symlink dir): **4.33 GiB**; `sf2_mini_ens10` holds only symlinks + config/manifest/UQ output.

### Exact next command

```bash
cd /home/noaha/FolDiT && /home/noaha/graphrnn_env/bin/python -m foldit.train_ensemble \
  --config configs/sf2_mini_ens5.yaml \
  --output-dir /mnt/d/foldit_data/runs/sf2_mini_ens5_b --num-models 5 --base-seed 47 --val-seed 1042 --prune-last --stall-timeout-min 10 --max-stall-retries 3 --min-free-gb 5.0 --min-ram-gb 2.0
```

### Extension orchestrator error

```text
'PosixPath' object has no attribute 'flush'
Traceback (most recent call last):
  File "/mnt/d/foldit_data/runs/overnight_extension_run3.py", line 971, in main
    combined = build_combined()
               ^^^^^^^^^^^^^^^^
  File "/mnt/d/foldit_data/runs/overnight_extension_run3.py", line 503, in build_combined
    _atomic_write(ENS10 / "manifest.json",
  File "/mnt/d/foldit_data/runs/overnight_extension_run3.py", line 426, in _atomic_write
    tmp.flush()
    ^^^^^^^^^
AttributeError: 'PosixPath' object has no attribute 'flush'

```

