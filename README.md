# FolDiT

Flow-matching protein structure generation with a C-alpha backbone
encoder-decoder DiT and frozen protein-language-model embeddings (ESM-2 3B
or selectable ESM-C models). The same package provides the uncertainty
decomposition, calibration, shift-ladder, pLDDT diagnostics, and five-section
study-report workflow used in the paper.

## Install and environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **Compute:** PyTorch CUDA or ROCm. The reference results were produced on
  an AMD Radeon RX 9070 XT (gfx1201, 15.8 GiB VRAM).
- **Embeddings:** point `HF_HOME` at the frozen ESM-C 600M cache (for example
  `/mnt/d/models/huggingface`) and `TORCH_HOME` at the ESM-2 cache when using
  `esm2_3b`.
- **Scratch/TMPDIR:** use a tmpfs path for compile and temp artifacts:
  `export TMPDIR=/dev/shm/foldit_tmp` (also set `TEMP` and `TMP`).

## Module map

The package stays flat and is run through `python -m foldit.<module>`.

| Layer | Modules | Role |
|---|---|---|
| Core data/model | `config`, `embedders`, `prepare_data`, `cache`, `data`, `model`, `flow` | Config, ProteinFlow sidecars and ESM cache, DiT backbone, flow matching |
| Metrics/UQ | `metrics`, `schema`, `uncertainty`, `utils` | Structure metrics, canonical archive schema, ANOVA uncertainty, shared helpers |
| Training/inference | `train`, `train_ensemble`, `evaluate` | Single/ensemble training, resumable K-sample evaluation |
| UQ baselines | `ensemble`, `calibration`, `mc_dropout`, `plddt`, `plddt_diagnostics` | Ensemble ANOVA, calibration/ablation, locked-mask MC Dropout, SF1 pLDDT head and shift-ladder diagnostics |
| Study workflow | `shift_cohorts`, `shift_ladder`, `study_analysis`, `compare_methods` | RCSB/mmCIF/NMR cohort construction, 4-rung ladder, τ-sweep execution/analysis, 4-way comparison |
| Presentation | `presentation`, `study_report`, `protein_viewer` | Pure-CPU HTML report and interactive case viewers |

`foldit/shift_cohorts.py` holds bioinformatics, RCSB/mmCIF, ID/de novo/shuffled
cohort, SUMO-1 NMR, and embedding-cache helpers; `foldit/shift_ladder.py`
keeps ladder orchestration, evaluation, and summaries. `foldit/plddt.py` keeps
the SF1 head, replay-buffer training, and `eval`; diagnostics live in
`foldit/plddt_diagnostics.py` behind `python -m foldit.plddt diagnostics`.

## Configuration

All entry points read `foldit/configs/baseline.yaml` by default (repo-relative
paths). The canonical production study config is
`configs/sf2_mini_ens5.yaml` (canonical SHA-256
`2e883c6700e15f02e84be3f574ab12232523495b796cabc3a4eb12678b4999bc`).
It covers `data` (dataset, parsed sidecar, split filters, lengths),
`cache` (embedder, cache directory, page-cache eviction), `model`/`flow`/`training`
(DiT, SDE sampling, Muon+AdamW, checkpoints, output dir), and `evaluation`.

Cache filenames are derived from split, effective filters, and embedder
identity/layer/width; changing any of these cannot silently reuse an
incompatible cache. Held-out evaluation splits (`valid` and `test`) share the
monomer evaluation filters; `train` uses training filters.

**Exact-sequence medoid deduplication** is applied automatically to held-out
evaluation splits (`valid`, `test`) and is disabled for `train`. Records are
grouped by exact amino-acid sequence: singletons are kept, pairs choose the
lowest `missing_frac` (lexicographic `(protein_id, chain)` tie-break), and
clusters of size >= 3 choose the geometric medoid minimising mean pairwise
Kabsch Cα RMSD on the shared finite mask (ties within `1e-9` break by
`missing_frac`, then lexicographic `(protein_id, chain)`). The canonical
`valid` monomer cohort therefore resolves to `N = 134` unique sequences (the
matched `ID` shift rung is also `id_size = 134`). Diagnostic callers that need
every chain pass `deduplicate=False` (e.g. `evaluate --no-deduplicate`).

**Sampling batch cap and deterministic per-protein RNG.** `evaluate` and
`mc_dropout` cap the effective protein batch so `proteins_per_batch * K <=
500` by default (`--max-batch-sequences`, 0 disables); `K=250` therefore runs
at 2 proteins/batch (`B=500`) while `K<=25` keeps 8 proteins/batch. Each
protein uses an independent generator seeded from `(seed, dataset_index)` so
sampling-noise draws depend only on the protein, not on batch grouping.

## Data provenance

- The repository consumes an **external** ProteinFlow dataset
  (`proteinflow_20230102_stable`, including its `splits_dict` and clustered
  records). Dataset curation/clustering is not implemented in this repository.
- Parse only train/valid while developing the study:
  `python -m foldit.prepare_data --config configs/sf2_mini_ens5.yaml --splits train valid`.
  A bare `prepare_data` follows config defaults; keep the sealed split out of
  work until the locked protocol in `REPRODUCE.md`.
- `python -m foldit.cache --config configs/sf2_mini_ens5.yaml` builds the
  train/valid ESM caches; `--split test` is reserved for Stage 6.

## CLI conventions

- **`--out-dir`** is the output directory for all pipeline stages.
  `protein_viewer --out` is the single HTML file path. `study_report report`
  takes `--study-root` as the input sweep and `--out-dir` as the report output.
- **`--steps`**, **`--num-samples`**, **`--seed`**, **`--split`** are shared
  across `evaluate`, `ensemble`, `mc_dropout`, `plddt`, `shift_ladder`,
  `compare_methods`, `study_analysis`, and `study_report`.
- `mc_dropout` uses `--num-members` and `--num-samples`; after generating
  member draws it automatically runs `ensemble --report-only` and
  `calibration` (disable with `--skip-analysis`). Calibration `--manifest` is
  optional for single-checkpoint/MC ensembles.
- `plddt eval`/`plddt diagnostics` use `--head-dir`; diagnostics defaults
  `--train-manifest` to `<head-dir>/train_manifest.json`. `plddt eval` and
  `plddt diagnostics` load the converged `best.pt` replay head by default and
  write canonical `eval_valid` / `eval_single_model_k250` outputs (the legacy
  `eval_last` / `last.pt` path is retired).
- `cutoff`/`n-boot`/`m-ablation` are explicit where applicable. `study_report
  report` auto-discovers completed `sde_tau*` conditions when `--conditions`
  is omitted and resolves both `sde_tau1` and `sde_tau1.0` directory names.

## Quickstart

See [`REPRODUCE.md`](REPRODUCE.md) for the complete, self-contained Stage 0–6
command sequence, including:

- full study (`M=10, K=25`, 8 SDE temperatures) and the stitched
  `sf2_mini_ens10` manifest provenance;
- overnight mini-reproduction (`M=3, K=15`, 4 temperatures, ~7.7 h) verified
  in `mini_repro_ens3`;
- locked held-out `test` protocol (`N=344`, τ*=1.0, ~4.5 h).

Brief entry-point reference:

```bash
# Data prep and cache
python -m foldit.prepare_data --config configs/sf2_mini_ens5.yaml --splits train valid
python -m foldit.cache --config configs/sf2_mini_ens5.yaml

# Training / evaluation
python -m foldit.train --config configs/sf2_mini_ens5.yaml --out-dir runs/single
python -m foldit.train_ensemble --config configs/sf2_mini_ens5.yaml \
  --out-dir runs/ensemble --num-models 10 --base-seed 42 --val-seed 1042
python -m foldit.evaluate --config configs/sf2_mini_ens5.yaml \
  --checkpoint runs/single/best.pt --num-samples 250 --steps 200 --out-dir runs/eval

# Tau sweep, shift ladder, baselines, report (valid is deduplicated, N=134)
python -m foldit.study_analysis run --manifest runs/ensemble/manifest.json \
  --study-root runs/tau_sweep_valid_k25 --split valid --num-samples 25 \
  --max-proteins 134
python -m foldit.shift_ladder run --manifest runs/ensemble/manifest.json \
  --out-dir runs/shift_ladder_k25_tau1.0 \
  --valid-ref runs/tau_sweep_valid_k25/sde_tau1.0 --id-size 134
python -m foldit.compare_methods --deep-ensemble runs/tau_sweep_valid_k25/sde_tau1.0 \
  --single-model runs/baselines/single_model_k250 \
  --mc-dropout runs/baselines/mc_dropout_m10_k25 \
  --plddt runs/plddt_sf1_replay_m00_tau1.0/eval_valid \
  --out-dir runs/baselines --split valid
python -m foldit.study_report report --study-root runs/tau_sweep_valid_k25 \
  --out-dir runs/study_report_valid
```

## Canonical metric glossary

Legacy archives and JSON files are read through `foldit.schema`
(`normalize_metrics`, `load_samples_archive`), which maps legacy keys in
memory without modifying files on disk.

| Legacy name | Canonical identifier | Meaning |
|---|---|---|
| `per_residue_lddt` | `per_residue_smooth_lddt` | Sigmoid lDDT surrogate used during training |
| `lddt_ca` | `lddt_ca_smooth_medoid` | Smooth lDDT-Cα, medoid sample only |
| — | `lddt_ca_hard_medoid` / `lddt_ca_hard_mean` | Hard-threshold lDDT-Cα (0.5/1/2/4 Å, 15 Å cutoff) |
| `lddt` (in `samples.npz`) | `lddt_smooth` / `lddt_hard` | Per-sample per-residue lDDT arrays |
| `tm` (in `samples.npz`) | `tm_vs_true` | TM-score vs truth (SO(3), proper Kabsch) |
| `tm_mirror_inv` | `tm_mirror_inv_mean` | Mirror-invariant O(3) fold score |
| `rmsd` | `rmsd_medoid_angstrom` | RMSD of the medoid, Å |
| `bond_len_err` | `bond_len_err_angstrom` | Mean \|d − 3.80 Å\| over adjacent valid Cα, Å |
| `clash` | `clash_excess_per_res_angstrom` | Σ max(0, 3.8 − d) / L, Å per residue |
| `sigma_bar_d` | `pairwise_dist_std_mean_angstrom` | Mean pairwise-distance std, Å |
| `rmsf` (scalar) | `rmsf_mean_angstrom` | Mean Cα RMSF, Å (distinct from per-residue `rmsf`) |
| `within`/`between`/`total` | `aleatoric_*` / `epistemic_*` / `total_*` | NPZ keys unchanged; report columns add `_global_`/`_local_` and `_plugin`/`_unbiased` suffixes |
| `residue_index` | `Residue Position (0-indexed)` | Positional index, not PDB residue numbering |

Global variances are strict-upper-triangle means (self-pairs excluded, Å²);
local variances are per-residue neighbourhood means (Å²). Plug-in and Unbiased
(finite-K bias-corrected) estimators are labelled explicitly; `ensemble.py`
defaults to `unbiased`.

## Tests

```bash
python -m pytest foldit/tests -q
```
