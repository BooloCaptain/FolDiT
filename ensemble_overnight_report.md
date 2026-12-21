# Overnight Ensemble Training Report

Generated: 2026-12-21 13:35 CET (morning follow-up; T0 epoch 1797812983) | Total wall clock from T0: **12.01 h** (hard cap 12.0 h)

**Status: INTERRUPTED — Phase 1 stalled at step 31800; the 12 h hard-cap watchdog stopped the pipeline. No ensemble was trained.**

## 1. Executive Summary

- **Branch chosen**: none — Phase 1 did not complete, so the 5-criterion gate was not evaluated on a finished 60k model and neither Branch A (11M ensemble) nor Branch B (51M pivot) was launched.
- **M**: n/a (not reached)
- **Total steps**: n/a (Phase 1 reached 31800 / 60000 steps)
- **Total wall clock**: 12.01 h from T0; actual Phase 1 compute was ~0.73 h before the stall, then ~10.7 h stalled until the watchdog.
- **Final ensemble directory**: none (no `manifest.json` exists)
- **Phase 3 UQ evaluation**: not run (no completed ensemble)
- **Guard commit**: `668cbf7`; pytest: **94 passed**
- **Status**: INTERRUPTED / PARTIAL — see Resource & Safety Audit and the resume plan below.

## 2. Phase 0 Hardening Audit

- Guard commit: `668cbf7` (`Add per-step non-finite loss/grad skip guard to training loop`).
- Unit/functional test suite: **94 passed** (`python -m pytest foldit/tests -q`).
- Non-finite steps caught & skipped across the entire overnight run: **0**
- Offending parameter names observed: none
- Guard limits: abort after 5 consecutive or 25 total skipped steps; skipped steps bypass clipping/optimizer/scheduler/EMA.

### Infrastructure and runtime events

- **Attempt 1 (01:37:36–01:49:37):** hit a WSL host GPU allocation failure 12 min in (`torch.AcceleratorError: CUDA error: out of memory` in the DataLoader pin-memory thread; kernel `dxgvmb_send_create_allocation: send_create_allocation failed`). Preserved at `sf2_tiny_11m_60k_ens/_failed_attempts/phase1_attempt1_20261221_020143` (reached step 7700; val at 5000: `val_tm=0.4777`).
  - Mitigation: `data.pin_memory: false` in `configs/sf2_tiny_11m_60k.yaml` (commit `b07bdac`); the orchestrator retries transient failures.
- **Attempt 2 (restarted 02:06:15):** ran cleanly with `pin_memory: false` to step 31800 (val at 30000: `val_tm=0.6954`), then stopped producing output at **02:49:55** with no traceback and no kernel error at that time. The VM stayed awake all night (journal entries every minute), so this was a process/runtime stall, not a host suspend. The 12 h hard-cap watchdog terminated the stalled process at **13:29:54**.

## 3. Phase 1: `11M @ 60k` Results & Decision Gate

- Config: `configs/sf2_tiny_11m_60k.yaml`; seed 42, val_seed 1042; target 60000 steps.
- Progress: **31800 / 60000 steps** (last logged step 31800; last checkpoint `last.pt` at step 30000; best checkpoint `best.pt` at step 20000).
- Measured throughput: steady **~82 ms/step** (last 20 log intervals 80.2–85.9 ms); active train time **2590.1 s** at step 31800; peak VRAM **1.83 GiB**; non-finite skips **0**.
- Full-run wall-clock estimate at this rate: **~1.36–1.37 h** for 60000 steps (measured 0.73 h for 31800 steps; the 70–85 min probe estimate was on track).
- Actual timeline: started 02:06:15, last progress 02:49:55, stalled until hard-cap kill at 13:29:54. Best `val_tm` observed: **0.6972** at step 20000; `last.pt` records `best_val_tm=0.69723855`, step 30000.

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

**Not run** — Phase 1 did not reach 60000 steps, so `best.pt` was not evaluated. Exact command to run after resume completes:

```bash
cd /home/noaha/FolDiT && /home/noaha/graphrnn_env/bin/python -m foldit.evaluate \
  --config configs/sf2_tiny_11m_60k.yaml \
  --checkpoint /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42/best.pt \
  --num-samples 5 --sampler sde --tau 0.01 --sample-steps 200 \
  --max-proteins 174 --split valid \
  --output-dir /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/probe_eval_m0 \
  --no-save-samples --viz-proteins 0
```

### Decision Gate Scorecard (partial, observed at interruption — NOT a final gate decision)

The run was killed at 31800/60000 steps, so the final gate was not reached. Values observed at the interruption:

| # | Criterion | Threshold | Observed at interruption | Result |
|---:|---|---|---|---|
| 1 | Accuracy: best `val_tm` | >= 0.708 | 0.6972 (step 20000) | not met (incomplete) |
| 2 | Local bond geometry: `val_bond_len_err` | <= 0.048 | best 0.0700 / step-30k 0.0599 | not met |
| 3 | Clashes: `val_clash` | <= 0.0045 | best 0.0042 / step-30k 0.0052 | met at best checkpoint |
| 4 | Chirality & snap margin | >= 97.0 best/final AND >= 90.0 by step 20000 | best 98.1, final 98.2; 98.1 at step 20000 | met |
| 5 | Stability: exit 0, skips <= 5, VRAM < 4.0 GiB, steps = 60000 | all | killed by 12 h watchdog; 31800 steps; skips 0; VRAM 1.83 GiB | not met (incomplete) |

**Gate result: NOT REACHED (incomplete).** On the observed partial trajectory the model had not yet cleared the accuracy (`>= 0.708`) or bond (`<= 0.048`) thresholds; re-evaluate on the completed 60k run after resume.


## 4. Phase 2: Ensemble Training Summary

**Not run** — the Phase 1 gate was never reached, so neither Branch A (`11M`) nor Branch B (`51M`) was launched. There is no ensemble manifest, member table, or aggregate table.

Planned decision logic for the resumed run:
- `T_11m_hr` measured/projected: **~1.37 h**.
- If the completed 60k model passes all five criteria: Branch A, `M = min(9, max(6, 1 + floor((11.2 - E_hr) / T_11m_hr)))` members at 60k steps, reusing `member_00_seed42`.
- If it fails: Branch B, `configs/sf2_mini_ens5.yaml`, `M = 5` members, 50k steps if `E_hr <= 2.2` else 45k steps.

## 5. Phase 3: UQ Summary

**Not run** — no completed ensemble exists. After the resumed run and ensemble training finish, run:

```bash
cd /home/noaha/FolDiT && /home/noaha/graphrnn_env/bin/python -m foldit.ensemble \
  --manifest <ENSEMBLE_DIR>/manifest.json \
  --out <ENSEMBLE_DIR>/uq_valid_k10_sde_tau0.01 \
  --num-samples 10 --max-proteins 174 --plots 5
```

This produces aggregate aleatoric/epistemic variance summaries across the 174 valid monomers (plug-in and finite-K unbiased) and five Plotly `.html` visualizations.

## 6. Resource & Safety Audit

- Start `df -BG` available: `/` 860 GiB, `/mnt/c` 11 GiB, `/mnt/d` 211 GiB; start available RAM 20 GiB
- End `df -BG` available: `/` 859.7 GiB, `/mnt/c` 18.74 GiB, `/mnt/d` 209.79 GiB; end available RAM 20.07 GiB
- Minimum available RAM observed by sampler: **16.97 GiB**
- Peak training VRAM (max across all member runs): **1.83 GiB** (limit 10.5 GiB)
- Safety abort thresholds: `/` < 5.0 GiB, `/mnt/c` < 5.0 GiB, `/mnt/d` < 25.0 GiB, RAM < 2.0 GiB; hard cap 12.0 h.
- `/mnt/d` footprint: `sf2_tiny_11m_60k_ens` = 424 MiB (member_00 214 MiB, `_compile_cache` 127 MiB, `_failed_attempts` 85 MiB); no ensemble directory or UQ output exists.
- Safety events: transient WSL dxg OOM (attempt 1, 01:49:37); Phase 1 runtime stall at 02:49:55; 12 h watchdog stop at 13:29:54; orchestrator wrote/committed the report at 13:30:28. No new training or eval was launched after T0 + 12 h.

### Exact next command (resume Phase 1 from `last.pt` step 30000)

```bash
cd /home/noaha/FolDiT
export TMPDIR=/dev/shm/foldit_tmp TEMP=$TMPDIR TMP=$TMPDIR PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_CACHE_DIR=/mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/_compile_cache/inductor
export TRITON_CACHE_DIR=/mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/_compile_cache/triton
/home/noaha/graphrnn_env/bin/python -m foldit.train \
  --config configs/sf2_tiny_11m_60k.yaml \
  --seed 42 --val-seed 1042 --resume \
  --output-dir /mnt/d/foldit_data/runs/sf2_tiny_11m_60k_ens/member_00_seed42
```

- `--resume` is required: `last.pt` exists at step 30000 (`best.pt` at step 20000). The 31800 progress reached after the last checkpoint was lost.
- ~28200 steps remain (~0.65 h at ~82 ms/step) to finish the 60000-step Phase 1 run.
- The original 12 h T0 budget has already elapsed, so this is a manual morning resume. Do not reuse the stale T0 with the overnight orchestrator (it correctly refuses to continue past the 12 h cap); run the resume command directly (or reset T0 for a new session).
- After resume, run the probe evaluation above, evaluate all five gate criteria on the completed `val_metrics.csv`, then launch Branch A or Branch B as described in §4.

### Orchestrator stop

The orchestrator's own error was `Hard 12h cap reached before Phase 1` (watchdog terminated the stalled training at 12.003 h). Its auto-generated "exact next command" incorrectly used `--no-resume`; the corrected command above uses `--resume`.

