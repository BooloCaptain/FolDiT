# Reproducing the FolDiT Study

This document is the canonical Stage 0–6 command sequence for the five-section
study, the overnight mini-reproduction, and the locked held-out `test` pass.
Run commands from the repository root.

> **Data guard:** Stage 0–5 use only `train` and `valid`. The `test` split is
> sealed until Stage 6. Never run `prepare_data --splits test` or
> `cache --split test` before the valid study is frozen.

## Environment

```bash
export TMPDIR=/dev/shm/foldit_tmp
export TEMP=$TMPDIR
export TMP=$TMPDIR
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"

export HF_HOME=/mnt/d/models/huggingface   # frozen ESM-C 600M weights
export TORCH_HOME=/mnt/d/models/torch      # ESM-2 weights if selected

CFG=configs/sf2_mini_ens5.yaml
DATA=/mnt/d/foldit_data
```

`configs/sf2_mini_ens5.yaml` is the canonical production config with canonical
SHA-256 `2e883c6700e15f02e84be3f574ab12232523495b796cabc3a4eb12678b4999bc`.
All `--out-dir` flags are canonical; `study_report report` takes
`--study-root` (input sweep) and `--out-dir` (report directory).

---

## Full Study (`M=10, K=25`, `sf2_mini_ens10`)

```bash
BASE=/mnt/d/foldit_data/runs/sf2_mini_ens10
```

Held-out evaluation splits (`valid` and `test`) are **exact-sequence medoid
deduplicated** by default, while `train` stays un-deduplicated. The canonical
`valid` monomer cohort (30 ≤ L ≤ 128) therefore resolves to `N = 134` unique
sequences and the matched ID shift rung uses `--id-size 134`. Prior `N = 174`
artifacts are preserved read-only under `$BASE/_archive_n174_pre_dedup/`.
`evaluate`/`mc_dropout` additionally cap `proteins_per_batch × num_samples` at
500 (`--max-batch-sequences`), so Single-Model `K=250` runs at 2 proteins per
batch (`B=500`) with deterministic per-protein generators; `K<=25` keeps 8
proteins per batch.

### Stage 0 — Parse sidecars and build ESM-C 600M caches

```bash
python -m foldit.prepare_data \
  --config "$CFG" \
  --dataset-dir /mnt/d/proteinflow_data/proteinflow_20230102_stable \
  --splits train valid \
  --parsed-dir "$DATA/parsed"

python -m foldit.cache \
  --config "$CFG" \
  --cache-dir "$DATA/esm_cache"
```

The external `proteinflow_20230102_stable` clustered dataset is an input
artifact; curation/clustering is not implemented in this repository. Passing
`--splits train valid` explicitly keeps the sealed split untouched.

### Stage 1 — 10-member backbone ensemble

```bash
python -m foldit.train_ensemble \
  --config "$CFG" \
  --out-dir "$BASE" \
  --num-models 10 \
  --base-seed 42 \
  --val-seed 1042
```

Fresh provenance: this single command creates `member_00_seed42` through
`member_09_seed51` with a frozen `config.yaml` and `manifest.json`. The
archived `sf2_mini_ens10/manifest.json` was stitched from the completed
`sf2_mini_ens5` and `sf2_mini_ens5_b` member directories (member symlinks +
`source_dir` metadata); the resulting checkpoints are the same 10-member
ensemble referenced below. Per-member wall time is ~120 min (~20 h total on
an AMD Radeon RX 9070 XT).

### Stage 2 — 9-temperature SDE τ-sweep on `valid` (`M=10 × K=25`)

```bash
python -m foldit.study_analysis run \
  --manifest "$BASE/manifest.json" \
  --study-root "$BASE/tau_sweep_valid_k25" \
  --split valid \
  --num-samples 25 \
  --max-proteins 134 \
  --steps 200 \
  --seed 42 \
  --cutoff 15 \
  --n-boot 500 \
  --m-ablation 10
```

The default 9-point SDE grid is `τ ∈ {0.01, 0.1, 0.3, 0.7, 1.0, 1.25, 1.5,
2.0, 3.0}` (preserving the original 0.01–3.0 range, including the 2.0–3.0
collapse/upturn regimes, with 1.25 resolving the 1.0→1.5 NLL/PI95 trade-off).
Condition directories are written canonically (`sde_tau0.01`, `sde_tau1.0`,
…). The reader also resolves legacy `sde_tau1` directories. Stage 2 does
**not** require Stage 3 or Stage 4 to exist.

### Stage 3 — 4-rung distribution-shift ladder + SUMO-1 NMR

```bash
ARCH="$BASE/_archive_n174_pre_dedup"
python -m foldit.shift_ladder run \
  --manifest "$BASE/manifest.json" \
  --out-dir "$BASE/shift_ladder_k25_tau1.0" \
  --valid-ref "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --reuse-cohorts-from "$ARCH/shift_ladder_k25_tau1.0" \
  --num-samples 25 \
  --steps 200 \
  --tau 1.0 \
  --eta 0.05 \
  --seed 42 \
  --id-size 134 \
  --denovo-n 50 \
  --shuffled-n 50 \
  --sumo-taus 0.01 1.0 1.5 \
  --n-boot 500
```

For a frozen-cohort reproduction without live RCSB queries, pass
`--reuse-cohorts-from` pointing at a completed shift directory (the archived
`N = 174` run lives in `$ARCH/shift_ladder_k25_tau1.0`). Frozen `denovo_*`,
`shuffled_50.json`, and `sumo1_nmr` inputs are reused read-only. When the
requested `--id-size` (`134`) does not match an archived `id_subset_*.json`
(`174`), the mismatched ID subset is **not** copied: the rung freshly samples
a deduplicated `id_subset_134.json` under `--out-dir` (reusing the frozen
non-ID cohorts). The de novo cohort targets post-2023 RCSB entries (observed
`n=31` in the archived run, within the allowed 25–60 range). Stage-3
report-only regeneration, when needed:

```bash
python -m foldit.shift_ladder report \
  --out-dir "$BASE/shift_ladder_k25_tau1.0" \
  --valid-ref "$BASE/tau_sweep_valid_k25/sde_tau1.0"
```

### Stage 4 — UQ baselines and 4-way comparison

**4a — Single-Model Spread (`K=250`)**

```bash
python -m foldit.evaluate \
  --config "$CFG" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --num-samples 250 \
  --sampler sde \
  --tau 1.0 \
  --eta 0.05 \
  --steps 200 \
  --split valid \
  --max-proteins 134 \
  --out-dir "$BASE/baselines_valid_k25_tau1.0/single_model_k250" \
  --save-samples \
  --seed 42
```

**4b — Locked-Mask MC Dropout (`M=10 × K=25`, self-contained analysis)**

```bash
python -m foldit.mc_dropout \
  --config "$CFG" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --out-dir "$BASE/baselines_valid_k25_tau1.0/mc_dropout_m10_k25" \
  --num-members 10 \
  --num-samples 25 \
  --split valid \
  --sampler sde \
  --tau 1.0 \
  --eta 0.05 \
  --steps 200 \
  --seed 42 \
  --base-mask-seed 42 \
  --max-proteins 134
```

This command now runs `foldit.ensemble --report-only` and `foldit.calibration`
automatically after generating member draws. Pass `--skip-analysis` only when
you want to run those steps yourself; calibration does not require a manifest.

**4c — Frozen-trunk pLDDT SF1 replay head: train, eval, diagnostics**

```bash
PLDDT="$BASE/plddt_sf1_replay_m00_tau1.0"

python -m foldit.plddt train-onthefly \
  --config "$CFG" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --out-dir "$PLDDT" \
  --id-subset "$BASE/shift_ladder_k25_tau1.0/id_subset_134.json"

python -m foldit.plddt eval \
  --config "$CFG" \
  --head-dir "$PLDDT" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --archives-dir "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --split valid \
  --out-dir "$PLDDT/eval_valid"

python -m foldit.plddt eval \
  --config "$CFG" \
  --head-dir "$PLDDT" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --archives-dir "$BASE/baselines_valid_k25_tau1.0/single_model_k250/samples.npz" \
  --split valid \
  --out-dir "$PLDDT/eval_single_model_k250"

python -m foldit.plddt diagnostics \
  --config "$CFG" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --head-dir "$PLDDT" \
  --shift-dir "$BASE/shift_ladder_k25_tau1.0" \
  --eval-dir "$PLDDT/eval_valid" \
  --single-eval-dir "$PLDDT/eval_single_model_k250" \
  --archives-dir "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --single-samples "$BASE/baselines_valid_k25_tau1.0/single_model_k250/samples.npz" \
  --out-dir "$BASE/baselines_valid_k25_tau1.0/plddt_diagnostics" \
  --split valid
```

`--train-manifest` defaults to `<head-dir>/train_manifest.json` when omitted.
`plddt eval` and `plddt diagnostics` load the converged `best.pt` replay head
by default and write canonical `eval_valid` / `eval_single_model_k250`
directories (the legacy `eval_last` / `last.pt` convention is retired).

**4d — 4-way comparison**

```bash
python -m foldit.compare_methods \
  --deep-ensemble "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --single-model "$BASE/baselines_valid_k25_tau1.0/single_model_k250" \
  --mc-dropout "$BASE/baselines_valid_k25_tau1.0/mc_dropout_m10_k25" \
  --plddt "$PLDDT/eval_last" \
  --out-dir "$BASE/baselines_valid_k25_tau1.0" \
  --n-boot 1000 \
  --split valid \
  --deep-ensemble "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --single-model "$BASE/baselines_valid_k25_tau1.0/single_model_k250" \
  --mc-dropout "$BASE/baselines_valid_k25_tau1.0/mc_dropout_m10_k25" \
  --plddt "$PLDDT/eval_valid" \
  --out-dir "$BASE/baselines_valid_k25_tau1.0" \
  --n-boot 1000 \
  --seed 42 \
  --tau 1.0t.study_report report \
  --study-root "$BASE/tau_sweep_valid_k25" \
  --out-dir "$BASE/study_report_valid" \
  --shift-dir "$BASE/shift_ladder_k25_tau1.0" \
  --baselines-dir "$BASE/baselines_valid_k25_tau1.0" \
  --plddt-dir "$PLDDT/eval_valid" \
  --length-extrap-dir "$BASE/length_extrapolation_valid" \
  --cases-dir "$BASE/study_report_valid/cases" \
  --plotly-js directory
```

With `--plddt-dir` omitted, auto-discovery prefers
`<study-root parent>/plddt_sf1_replay_m00_tau1.0/eval_valid` and falls back to
`eval_last` only when `eval_valid` is absent.

Omit `--conditions` to auto-discover every completed `sde_tau*` condition under
`--study-root`. Optional sibling `shift_ladder_*_tau1.0` /
`baselines_valid_*` directories are discovered when explicit dirs are omitted.
`--length-extrap-dir` is likewise optional: when omitted,
`study_report report` auto-discovers
`<study-root parent>/length_extrapolation_valid/length_stratified_summary.json`
and omits the Section 1 block cleanly when that file is absent.
Regenerate case pages and keep `cases/manifest.json` in sync with:

```bash
SHIFT="$BASE/shift_ladder_k25_tau1.0"
python -m foldit.protein_viewer \
  --protein 1a5r --chain A \
  --nmr "$SHIFT/sumo1_nmr/nmr_models.npz" \
  --deep-ensemble "$SHIFT/sumo1_nmr/tau_1" \
  --out "$BASE/study_report_valid/cases/1a5r.html" \
  --manifest "$BASE/study_report_valid/cases/manifest.json" \
  --title "SUMO-1 (1A5R) NMR flexibility" \
  --description "Deep Ensemble + NMR bundle at τ = 1.0"

python -m foldit.protein_viewer \
  --protein 3i35-1 --chain A \
  --deep-ensemble "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --single-model "$BASE/baselines_valid_k25_tau1.0/single_model_k250" \
  --mc-dropout "$BASE/baselines_valid_k25_tau1.0/mc_dropout_m10_k25" \
  --plddt "$PLDDT/eval_valid" \
  --out "$BASE/study_report_valid/cases/3i35-1.html" \
  --manifest "$BASE/study_report_valid/cases/manifest.json" \
  --title "3i35-1 high-confidence monomer" \
  --description "High-confidence well-folded monomer — all 4 UQ methods at τ = 1.0"

python -m foldit.protein_viewer \
  --protein 4x8w-3 --chain H \
  --deep-ensemble "$BASE/tau_sweep_valid_k25/sde_tau1.0" \
  --single-model "$BASE/baselines_valid_k25_tau1.0/single_model_k250" \
  --mc-dropout "$BASE/baselines_valid_k25_tau1.0/mc_dropout_m10_k25" \
  --plddt "$PLDDT/eval_valid" \
  --out "$BASE/study_report_valid/cases/4x8w-3.html" \
  --manifest "$BASE/study_report_valid/cases/manifest.json" \
  --title "4x8w-3 high-uncertainty held-out failure" \
  --description "High-uncertainty held-out (ID Validation) failure correctly flagged — all 4 UQ methods at τ = 1.0"
```

### Length-extrapolation scope check (`valid`, single backbone)

`foldit.study_analysis length-extrap` summarizes the frozen single-backbone
model across `valid` length bins (`30–128`, `129–192`, `193–256`, `257–384`,
`385–512`) under all-chains and unique-sequence views. Full mode writes an
isolated `<out-dir>/eval_len_extrap.yaml`, builds
`<out-dir>/esm_cache_<split>_len<max_len>`, evaluates every chain
(`foldit.evaluate --no-deduplicate`) so `all_chains` is complete, and
`--analyze-only` derives the primary `unique_sequences` view with the shared
exact-sequence medoid deduplication helper from the saved `samples.npz`:

```bash
python -m foldit.study_analysis length-extrap \
  --config "$CFG" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --out-dir "$BASE/length_extrapolation_valid" \
  --split valid --max-len 512 --num-samples 5 \
  --tau 1.0 --eta 0.05 --steps 200 --seed 42
```

Regenerate `length_stratified_summary.{json,csv}` on CPU from the existing
`eval_m00_k5_tau1.0/samples.npz` (no GPU work; never overwrites the evaluation
or isolated cache):

```bash
python -m foldit.study_analysis length-extrap --analyze-only \
  --config "$CFG" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --eval-dir "$BASE/length_extrapolation_valid/eval_m00_k5_tau1.0" \
  --out-dir "$BASE/length_extrapolation_valid"
```

Pass `--length-extrap-dir "$BASE/length_extrapolation_valid"` to
`study_report report` (or rely on auto-discovery next to `--study-root`) to
render the Section 1 "Length-Extrapolation Scope Check" table.

---

## Overnight Mini-Reproduction (`M=3, K=15`, ~7.7 h)

Verified settings from `mini_repro_ens3`: seeds `[142, 143, 144]`,
`val_seed=1042`, `50,000` backbone steps/member, 4 SDE temperatures
`{0.01, 0.5, 1.0, 1.5}`, `K=15`, single-model `K=45`, and frozen Step-3
cohorts reused from the archived legacy
`sf2_mini_ens10/_archive_n174_pre_dedup/shift_ladder_k25_tau1.0`. The
archived `mini_repro_ens3` run predates deduplication (`N=174`); a fresh
reproduction uses the canonical deduplicated `valid` (`N=134`, `id_size=134`)
and `eval_valid` / `best.pt` pLDDT defaults shown below. Observed stage wall
times on an RX 9070 XT: training 6.05 h, τ-sweep 0.66 h, shift ladder
0.24 h, baselines + pLDDT + report ~0.72 h (~7.7 h total).

```bash
MINI=/mnt/d/foldit_data/runs/mini_repro_ens3

# Stage 1 — 3 members
python -m foldit.train_ensemble \
  --config "$CFG" --out-dir "$MINI" \
  --num-models 3 --base-seed 142 --val-seed 1042

# Stage 2 — 4-temperature SDE sweep
python -m foldit.study_analysis run \
  --manifest "$MINI/manifest.json" \
  --study-root "$MINI/tau_sweep_valid_k15" \
  --split valid --taus 0.01 0.5 1.0 1.5 \
  --num-samples 15 --max-proteins 134 --steps 200 --seed 142 \
  --cutoff 15 --n-boot 500 --m-ablation 10

# Stage 3 — shift ladder with frozen cohorts (no live RCSB queries)
python -m foldit.shift_ladder run \
  --manifest "$MINI/manifest.json" \
  --out-dir "$MINI/shift_ladder_k15_tau1.0" \
  --valid-ref "$MINI/tau_sweep_valid_k15/sde_tau1.0" \
  --reuse-cohorts-from "$BASE/_archive_n174_pre_dedup/shift_ladder_k25_tau1.0" \
  --num-samples 15 --steps 200 --tau 1.0 --eta 0.05 --seed 142 \
  --id-size 134 --denovo-n 50 --shuffled-n 50 \
  --sumo-taus 0.01 1.0 1.5 --n-boot 500

# Stage 4a — single-model spread (K=45)
python -m foldit.evaluate \
  --config "$CFG" --checkpoint "$MINI/member_00_seed142/best.pt" \
  --num-samples 45 --sampler sde --tau 1.0 --eta 0.05 --steps 200 \
  --split valid --max-proteins 134 \
  --out-dir "$MINI/baselines_valid_k15_tau1.0/single_model_k45" \
  --save-samples --seed 142

# Stage 4b — MC Dropout (M=3 x K=15, integrated analysis)
python -m foldit.mc_dropout \
  --config "$CFG" --checkpoint "$MINI/member_00_seed142/best.pt" \
  --out-dir "$MINI/baselines_valid_k15_tau1.0/mc_dropout_m3_k15" \
  --num-members 3 --num-samples 15 --split valid \
  --sampler sde --tau 1.0 --eta 0.05 --steps 200 \
  --seed 142 --base-mask-seed 142 --max-proteins 134

# Stage 4c — pLDDT SF1 replay head
MINI_PLDDT="$MINI/plddt_sf1_replay_m00_tau1.0"
python -m foldit.plddt train-onthefly \
  --config "$CFG" --checkpoint "$MINI/member_00_seed142/best.pt" \
  --out-dir "$MINI_PLDDT" \
  --id-subset "$MINI/shift_ladder_k15_tau1.0/id_subset_134.json"

python -m foldit.plddt eval \
  --config "$CFG" --head-dir "$MINI_PLDDT" \
  --archives-dir "$MINI/tau_sweep_valid_k15/sde_tau1.0" \
  --out-dir "$MINI_PLDDT/eval_valid" \
  --checkpoint "$MINI/member_00_seed142/best.pt" \
  --split valid

python -m foldit.plddt eval \
  --config "$CFG" --head-dir "$MINI_PLDDT" \
  --archives-dir "$MINI/baselines_valid_k15_tau1.0/single_model_k45/samples.npz" \
  --out-dir "$MINI_PLDDT/eval_single_model_k45" \
  --checkpoint "$MINI/member_00_seed142/best.pt" \
  --split valid

python -m foldit.plddt diagnostics \
  --config "$CFG" --checkpoint "$MINI/member_00_seed142/best.pt" \
  --head-dir "$MINI_PLDDT" \
  --shift-dir "$MINI/shift_ladder_k15_tau1.0" \
  --eval-dir "$MINI_PLDDT/eval_valid" \
  --single-eval-dir "$MINI_PLDDT/eval_single_model_k45" \
  --archives-dir "$MINI/tau_sweep_valid_k15/sde_tau1.0" \
  --single-samples "$MINI/baselines_valid_k15_tau1.0/single_model_k45/samples.npz" \
  --out-dir "$MINI/baselines_valid_k15_tau1.0/plddt_diagnostics" \
  --split valid

# Stage 4d — 4-way comparison
python -m foldit.compare_methods \
  --deep-ensemble "$MINI/tau_sweep_valid_k15/sde_tau1.0" \
  --single-model "$MINI/baselines_valid_k15_tau1.0/single_model_k45" \
  --mc-dropout "$MINI/baselines_valid_k15_tau1.0/mc_dropout_m3_k15" \
  --plddt "$MINI_PLDDT/eval_valid" \
  --out-dir "$MINI/baselines_valid_k15_tau1.0" \
  --n-boot 1000 --seed 142 --tau 1.0 --split valid

# Stage 5 — report auto-discovers the 4 tau conditions and sibling dirs
python -m foldit.study_report report \
  --study-root "$MINI/tau_sweep_valid_k15" \
  --out-dir "$MINI/study_report_valid" \
  --plotly-js directory
```

The archived `mini_repro_ens3` uses legacy `sde_tau1` naming for the τ=1.0
directory; the reader resolves both `sde_tau1` and `sde_tau1.0` while new runs
write canonical `sde_tau1.0`.

---

## Locked Step 4 Held-Out `test` Protocol (`N = 344`, τ* = 1.0)

Run only after the valid study and report are frozen. Expected wall time is
~4.5 h on an AMD Radeon RX 9070 XT.

```bash
TEST_ROOT=/mnt/d/foldit_data/runs/sf2_mini_τ* = 1.0)

Run only after the valid study and report are frozen. The `test` split is
also exact-sequence medoid deduplicated automatically by default (same helper
as `valid`); never inspect or parse it before this stage. The legacy
`--max-proteins 344` value below is retained only as an upper cap — the
evaluated cohort is whatever unique sequences remain after deduplication.
Expected wall time is python -m foldit.prepare_data \
  --config "$CFG" \
  --dataset-dir /mnt/d/proteinflow_data/proteinflow_20230102_stable \
  --splits test \
  --parsed-dir "$DATA/parsed"

python -m foldit.cache --config "$CFG" --split test --cache-dir "$DATA/esm_cache"

# Stage 6.1 — Deep Ensemble (M=10 x K=25)
python -m foldit.ensemble \
  --manifest "$BASE/manifest.json" \
  --split test --num-samples 25 --max-proteins 344 \
  --sampler sde --tau 1.0 --eta 0.05 --steps 200 --seed 42 \
  --out-dir "$TEST_ROOT/deep_test"

python -m foldit.calibration \
  --ensemble-dir "$TEST_ROOT/deep_test" \
  --out-dir "$TEST_ROOT/deep_test/calibration_report" \
  --estimator unbiased --cutoff 15 --m-ablation 10 \
  --n-boot 500 --seed 42

# Stage 6.2 — Single-Model Spread (K=250)
python -m foldit.evaluate \
  --config "$CFG" --checkpoint "$BASE/member_00_seed42/best.pt" \
  --split test --num-samples 250 --sampler sde --tau 1.0 --eta 0.05 \
  --steps 200 --max-proteins 344 \
  --out-dir "$TEST_ROOT/single_model_k250_test" \
  --save-samples --seed 42

# Stage 6.3 — Locked-Mask MC Dropout (M=10 x K=25, integrated analysis)
python -m foldit.mc_dropout \
  --config "$CFG" --checkpoint "$BASE/member_00_seed42/best.pt" \
  --out-dir "$TEST_ROOT/mc_dropout_m10_k25_test" \
  --num-members 10 --num-samples 25 --split test \best.pt default)
python -m foldit.plddt eval \
  --config "$CFG" \
  --head-dir "$BASE/plddt_sf1_replay_m00_tau1.0" \
  --archives-dir "$TEST_ROOT/deep_test" \
  --out-dir "$BASE/plddt_sf1_replay_m00_tau1.0/eval_test" \
  --checkpoint "$BASE/member_00_seed42/be
  --archives-dir "$TEST_ROOT/deep_test" \
  --out-dir "$BASE/plddt_sf1_replay_m00_tau1.0/eval_test" \
  --checkpoint "$BASE/member_00_seed42/best.pt" \
  --head-checkpoint "$BASE/plddt_sf1_replay_m00_tau1.0/last.pt" \
  --split test --max-proteins 344

# Stage 6.5 — 4-way comparison (comparison summary records split=test)
python -m foldit.compare_methods \
  --deep-ensemble "$TEST_ROOT/deep_test" \
  --single-model "$TEST_ROOT/single_model_k250_test" \
  --mc-dropout "$TEST_ROOT/mc_dropout_m10_k25_test" \
  --plddt "$BASE/plddt_sf1_replay_m00_tau1.0/eval_test" \
  --out-dir "$TEST_ROOT/comparison_test" \
  --split test --tau 1.0 --n-boot 1000 --seed 42

# Stage 6.6 (optional) — ID vs. Test distribution-shift check
python -m foldit.shift_ladder run \
  --manifest "$BASE/manifest.json" \
  --out-dir "$TEST_ROOT/shift_ladder_k25_tau1.0_test" \
  --valid-ref "$TEST_ROOT/deep_test" \
  --reuse-cohorts-from "$BASE/shift_ladder_k25_tau1.0" \
  --parsed-dir "$DATA/parsed" --esm-cache-dir "$DATA/esm_cache" \
  --stages id denovo shuffled sumo \
  --num-samples 25 --steps 200 --tau 1.0 --eta 0.05 --seed 42 \
  --id-size 174 --denovo-n 50 --shuffled-n 50 \
  --sumo-taus 0.01 1.0 1.5 --n-boot 500
```

`compare_methods` writes dynamic labels and the MC Dropout oracle/source
metadata into `comparison_summary.json`; `study_report report` reads those
fields and auto-discovers the completed conditions instead of relying on
hardcoded `M=10×K=25`, `K=250`, or `K=25` text.
