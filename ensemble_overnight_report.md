# Overnight Ensemble Training Report — 10-Member Final

Generated: 2026-12-22 12:57:15 (original T0 epoch 1797861667; extension T0 epoch 1797900112)
Total wall clock from original T0: **21.94 h**; extension wall clock: **11.26 h** (user-approved ~10 h extension; extension hard cap 12.0 h).

## 1. Executive Summary

- **Branch chosen**: Branch B — `11M @ 60k` failed the 5-criterion gate; pivoted to the proven `51M` (`sf2_mini`) backbone.
- **M**: **10** members total (5 original seeds 42–46 + 5 extension seeds 47–51)
- **total_steps**: 50000 per member (warmup 2000), `val_seed=1042`
- **Combined ensemble directory**: `/mnt/d/foldit_data/runs/sf2_mini_ens10`
- **Manifest path**: `/mnt/d/foldit_data/runs/sf2_mini_ens10/manifest.json`
- **Total wall clock**: 21.94 h from original T0 (11.26 h extension)
- **Phase 3 UQ status**: completed (rc=0, output `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01`)
- **Overall status**: `complete`

## 2. Phase 0 & Stability Audit

- Phase 0 guard/watchdog commit: `95d43ff` (`Add stall watchdog with auto-resume to train_ensemble and harden 11m config`).
- Test suite: **97 passed** at Phase 0 (`python -m pytest foldit/tests -q`).
- UQ visualization fix: commit `7fc2f1f` fixed positional coordinate indexing in `uncertainty_figure` for offset/gapped residue indices; final full pytest: **98 passed**.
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
- User-approved extension: train 5 more identical 51M @ 50k members (seeds 47–51) into `sf2_mini_ens5_b` and combine into 10-member `sf2_mini_ens10` via a symlinked manifest (no retraining of the first half). Extension wall clock: **11.26 h**; hard cap 12.0 h.

## 4. Phase 2: Ensemble Training Summary (10 members)

| member | seed | steps | active train (s) | peak VRAM (GiB) | best val_tm (step) | val_bond_len_err | val_clash | val_chiral (%) | skipped | stall_restarts | pruned_last |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| member_00_seed42 | 42 | 50000 | 7112 | 4.33 | 0.7105 (45000) | 0.0404 | 0.0030 | 98.5 | 0 | 0 | True |
| member_01_seed43 | 43 | 50000 | 7062 | 4.33 | 0.7101 (45000) | 0.0397 | 0.0023 | 97.5 | 0 | 0 | True |
| member_02_seed44 | 44 | 50000 | 7094 | 4.33 | 0.7138 (50000) | 0.0413 | 0.0018 | 97.9 | 0 | 0 | True |
| member_03_seed45 | 45 | 50000 | 7088 | 4.33 | 0.7134 (35000) | 0.0450 | 0.0023 | 98.3 | 0 | 0 | True |
| member_04_seed46 | 46 | 50000 | 7119 | 4.33 | 0.7190 (50000) | 0.0400 | 0.0018 | 97.7 | 0 | 0 | True |
| member_05_seed47 | 47 | 50000 | 7102 | 4.33 | 0.7150 (40000) | 0.0446 | 0.0013 | 98.1 | 0 | 0 | True |
| member_06_seed48 | 48 | 50000 | 7067 | 4.33 | 0.7132 (25000) | 0.0498 | 0.0035 | 98.4 | 0 | 0 | True |
| member_07_seed49 | 49 | 50000 | 7122 | 4.33 | 0.7175 (25000) | 0.0538 | 0.0024 | 97.8 | 0 | 0 | True |
| member_08_seed50 | 50 | 50000 | 7131 | 4.33 | 0.7157 (35000) | 0.0438 | 0.0010 | 96.9 | 0 | 0 | True |
| member_09_seed51 | 51 | 50000 | 7136 | 4.33 | 0.7174 (50000) | 0.0395 | 0.0025 | 97.6 | 0 | 0 | True |

**Aggregate (mean ± std across 10 members)**

- active train (s): 7103 ± 25
- peak VRAM (GiB): 4.33 ± 0.00
- best val_tm: 0.7146 ± 0.0029
- val_bond_len_err: 0.0438 ± 0.0048
- val_clash: 0.0022 ± 0.0007
- val_chirality_right_pct: 97.9 ± 0.5
- skipped steps: 0.0 ± 0.0
- stall restarts: 0.0 ± 0.0

- First half: `sf2_mini_ens5` (seeds 42–46); extension half: `sf2_mini_ens5_b` (seeds 47–51); combined directory: `sf2_mini_ens10` (member directories are symlinks to the source member directories).

## 5. Phase 3: UQ Summary

- Output: `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01`
- Valid monomers processed: **174**; plots written: 5 (M=10 ensemble, K=10)

| component | Plug-in (mean ± std over proteins) | Finite-K unbiased (mean ± std) |
|---|---:|---:|
| Aleatoric (`within`) | 0.41423 ± 1.25300 | 0.46026 ± 1.39222 |
| Epistemic (`between`) | 1.84330 ± 3.79125 | 2.00209 ± 4.09092 |
| Total (`total`) | 2.25753 ± 4.92726 | 2.46234 ± 5.34560 |
| Local aleatoric (`local_within`) | 0.16457 ± 0.48257 | 0.18285 ± 0.53619 |
| Local epistemic (`local_between`) | 0.66129 ± 1.13336 | 0.71648 ± 1.21235 |
| Local total (`local_total`) | 0.82586 ± 1.57496 | 0.89933 ± 1.69965 |

- Plotly visualizations (5):
  - `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01/protein_0000_uncertainty.html`
  - `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01/protein_0001_uncertainty.html`
  - `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01/protein_0002_uncertainty.html`
  - `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01/protein_0003_uncertainty.html`
  - `/mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k10_sde_tau0.01/protein_0004_uncertainty.html`
- Sampler/metadata: `sde`, `tau=0.01`, `eta=0.05`, `S=200`, `K=10`, `max_proteins=174`, cutoff 15 Å.

## 6. Resource & Safety Audit

- Start `df -BG` available: `/` 860 GiB, `/mnt/c` 19 GiB, `/mnt/d` 210 GiB; start available RAM 20 GiB
- End `df -BG` available: `/` 859.86 GiB, `/mnt/c` 14.94 GiB, `/mnt/d` 205.82 GiB; end available RAM 18.65 GiB
- Minimum available RAM observed: **13.92 GiB**
- Peak training VRAM across all runs: **4.33 GiB** (ceiling 10.5 GiB)
- Safety thresholds: `/` < 5 GiB, `/mnt/c` < 5 GiB, `/mnt/d` < 25 GiB, RAM < 2 GiB; extension hard cap 12.0 h; all caches/tmp on `/mnt/d` or `/dev/shm/foldit_tmp`; `PYTHONDONTWRITEBYTECODE=1`.
- `/mnt/d` footprint `sf2_tiny_11m_60k_ens`: **0.28 GiB**
- `/mnt/d` footprint `sf2_mini_ens5`: **2.03 GiB**
- `/mnt/d` footprint `sf2_mini_ens5_b`: **2.01 GiB**
- Total `/mnt/d` run footprint (excl. symlink dir): **4.33 GiB**; `sf2_mini_ens10` holds only symlinks + config/manifest/UQ output.

### Exact next command

```bash
cd /home/noaha/FolDiT && /home/noaha/graphrnn_env/bin/python -m foldit.ensemble \
  --manifest /mnt/d/foldit_data/runs/sf2_mini_ens10/manifest.json \
  --out /mnt/d/foldit_data/runs/sf2_mini_ens10/uq_valid_k25_sde_tau0.01 \
  --num-samples 25 --max-proteins 174 --plots 5
```

