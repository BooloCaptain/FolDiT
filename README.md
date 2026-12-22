# FolDiT

Flow-matching protein structure generation with a C-alpha backbone
encoder-decoder DiT and frozen protein-language-model embeddings
(ESM-2 3B by default, or selectable ESM-C models).

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

All entry points read `foldit/configs/baseline.yaml` by default, which uses
repo-relative data/cache/output paths. Individual CLI flags override
the corresponding config values.

The config covers:

- **`data`** — ProteinFlow dataset location, parsed sidecar (`parsed_dir`),
  train/val split names, filtering, cropped training length, batching, and the
  `prepare_data` defaults (`prepare_splits`, `store_max_len`,
  `prepare_workers`).
- **`cache`** — embedding cache directory, `embedder` selector
  (`esm2_3b` default, `esmc_300m`, `esmc_600m`, or `esmc_6b`), and
  page-cache eviction (`drop_pages`). Cache filenames are derived
  automatically from the split, effective dataset filters, and embedder
  identity/layer/width, so changing any of them cannot silently reuse an
  incompatible cache. The model's ESM projection width is derived
  automatically from `cache.embedder`.
- **`model`**, **`flow`**, **`training`** — encoder-decoder architecture
  (`n_enc_layers`, `n_dec_layers`), flow-matching loss and `sde`/`ode`
  sampling, Muon+AdamW optimization (`muon_lr`, `adamw_lr`), schedule,
  checkpoints, and `output_dir`.
- **`evaluation`** — eval sampling settings, `checkpoint_path`, `split` (must
  be one of the prepared splits), `max_proteins`, `save_samples`,
  `visualize_proteins`, and optional `samples_path`.

## Quickstart

Run from the repository root. All commands are config-driven; no CLI options
are required.

### 1. Parse the ProteinFlow dataset

```bash
python -m foldit.prepare_data
```

Reads `data.dataset_dir` and writes compact sidecar arrays
(`{split}_meta.json`, `{split}_coords.bin`, `{split}_mask.bin`) into
`data.parsed_dir`.

### 2. Build the embedding cache

```bash
python -m foldit.cache
```

Extracts the configured train and validation splits into `cache.dir` using
the model selected by `cache.embedder` (`esm2_3b` by default; ESM-C models
require `transformers>=5.16.0`). Each cache file is named automatically from
the split, effective filters, and embedder identity
(for example `train_multi_L30-512_mf0.1_<hash>.bin`); extraction is
resumable and skips pools that already exist. This is a large, long-running
step and needs the selected model's checkpoint (~GBs). Model weights follow
the standard cache environment variables: `TORCH_HOME` controls the ESM-2
checkpoint (`$TORCH_HOME/hub/checkpoints`) and `HF_HOME` controls the Hugging
Face cache used for ESM-C. On machines with a limited system disk, point both
at a roomy drive (e.g. `/mnt/d/models/torch` and `/mnt/d/models/huggingface`).

### 3. Train

```bash
python -m foldit.train
```

Checkpoints, `config.yaml`, and metric CSVs are written to
`training.output_dir`. Set `training.resume: true` to continue from `last.pt`,
or pass `--resume` (`--no-resume` forces a fresh start) without editing the
config. `--val-seed` overrides the validation sampling seed (default:
`training.seed + 1000`). For a short smoke run, temporarily set
`training.total_steps`, `data.val_max_proteins`, and
`training.val_interval` to small values.

### 4. Evaluate (Evaluation Report)

```bash
python -m foldit.evaluate
```

Uses `training.output_dir/best.pt` unless `evaluation.checkpoint_path` or
`--checkpoint` is provided. Results (`summary.json`, `per_protein.json`,
`samples.npz`) are written under `training.output_dir/eval_*` using the
canonical metric identifiers (see glossary below). By default the command
also writes `evaluation_report.html` plus per-protein pages under
`proteins/` (each with a 3D viewer and a structured HTML summary table).
`--no-report` disables the report; `--plotly-js {directory,cdn,inline}`
controls Plotly JS embedding (`directory` writes `plotly.min.js` once).
`--seed` records the sampling seed in `summary.json` and `samples.npz`.

Post-hoc CPU report from an existing evaluation directory (no GPU, source
directory is only read):

```bash
python -m foldit.evaluate \
  --from-dir run/model_00 \
  --output-dir run/eval_report_m00 \
  --viz-proteins 9 --plotly-js directory
```

### 5. Visualize saved samples

```bash
python -m foldit.visualize
```

Finds the newest `eval_*/samples.npz` under `training.output_dir`, or uses
`evaluation.samples_path`. Set `evaluation.visualize_proteins` to control how
many proteins are rendered.

### 6. Ensemble Report (uncertainty decomposition)

```bash
# Compare existing evaluation archives (ground truth optional)
python -m foldit.ensemble --archives run_a/eval_*/samples.npz \
  run_b/eval_*/samples.npz

# Or run validation inference for several checkpoints first
python -m foldit.ensemble --checkpoints ckpt_a.pt ckpt_b.pt \
  --num-samples 10 --plots 3

# Or evaluate a completed train_ensemble manifest directly
python -m foldit.ensemble --manifest runs/ensemble/manifest.json

# Post-hoc CPU report from existing archives (+ manifest metadata)
python -m foldit.ensemble \
  --archives run/uq/model_*/samples.npz \
  --manifest runs/sf2_ensemble/manifest.json \
  --out run/uq/ensemble_report --plots 9 --report-only \
  --plotly-js directory
```

`--archives` compares existing `samples.npz` files, `--checkpoints` runs
`foldit.evaluate` for each checkpoint under `<out>/model_XX/` and then
compares them, and `--manifest` resolves the completed `best.pt` paths from
a `train_ensemble` manifest. `--manifest` may also accompany `--archives`
to attach member metadata (seeds, checkpoint steps) to the report;
`--manifest-meta` is the explicit equivalent. `--report-only` skips nothing
but reuses existing `protein_XXXX.npz` files when present.

For each matched `(id, chain)` the command writes `protein_XXXX.npz` with the
plug-in ANOVA fields (`within`, `between`, `total`, `local_within`,
`local_between`, `local_total`) and the finite-K bias-corrected fields
(`within_unbiased`, `between_unbiased`, `total_unbiased`,
`local_within_unbiased`, `local_between_unbiased`, `local_total_unbiased`),
plus `neighbor_count` and `mean_distance`. It also writes
`ensemble_summary.json`, `ensemble_per_protein.csv`,
`ensemble_report.html`, and per-protein 3D/2D/1D pages at
`proteins/protein_XXXX_uncertainty.html` (each with a summary table that
shows both Plug-in and Unbiased values; the active estimator is named in
the figure title, subplot titles and colorbars). Ground truth (`true`) is
optional: archives without it still produce the full report.

### 7. Calibration Report (ground-truth-paired verification)

```bash
python -m foldit.calibration \
  --ensemble-dir run/uq_valid_k10_sde_tau0.01 \
  --manifest runs/sf2_ensemble/manifest.json \
  --out run/uq_valid_k10_sde_tau0.01/calibration_report \
  --m-ablation 2 3 5 8 10 --m-repeats 20 --n-boot 1000 \
  --examples 6 --plotly-js directory
```

Writes `calibration_summary.json`, `calibration_per_protein.csv`,
`m_ablation.csv`, `calibration_report.html`, and diagnostic per-protein
pages under `examples/`. Analyses: pooled residue-level Spearman/Pearson
with protein-clustered bootstrap 95% CIs, within-protein localization,
per-protein correlations, selective-prediction risk-coverage curves
(AURC / E-AURC with clustered CIs), high-error AUROC with CIs, decile
reliability, an M-scaling ablation over `M in {2,3,5,8,10}`, and 6
auto-selected diagnostic archetypes (confident/uncertain calibrations,
overconfident failure, underconfident conservative, high-aleatoric,
mirror-flip). Ground truth is required for calibration.

### 8. Train an ensemble

```bash
python -m foldit.train_ensemble \
  --config configs/sf2_mini_50k.yaml \
  --output-dir /mnt/d/foldit_data/runs/sf2_ensemble \
  --num-models 5 --base-seed 42
```

Trains `M` independent members sequentially in fresh child subprocesses
(`python -m foldit.train`) under `member_00_seed42/`, `member_01_seed43/`,
... Each member directory contains `train.log`, `best.pt`, and metric CSVs.
The ensemble directory also holds a frozen `config.yaml`, an atomically
updated `manifest.json`, and `ensemble_summary.csv`.

Re-running the same command skips completed members, auto-resumes partial
members from `last.pt` via `--resume`, and rejects config drift using a
canonical SHA-256 of the effective config (ignoring only `training.seed`,
`training.output_dir`, and `training.resume`), plus mismatched seeds or
`val_seed`. Use `--seeds 42 43 ...` for explicit seeds instead of
`--num-models`/`--base-seed`, and `--val-seed` to fix validation sampling
across members (default: base seed + 1000). After verified completion,
`last.pt` is deleted by default to save disk (`--no-prune-last` keeps it).
Before launching, the CLI validates parsed data/ESM caches and checks disk
and RAM floors (`--min-free-gb`, default 5 GiB; `--min-ram-gb`, default
2 GiB). Children reuse `<output-dir>/_compile_cache` and a tmpfs `TMPDIR`
(default `/dev/shm/foldit_tmp` when present).

When all members are complete, evaluate the ensemble with:

```bash
python -m foldit.ensemble --manifest /mnt/d/foldit_data/runs/sf2_ensemble/manifest.json
```

## Canonical metric glossary

Ambiguous names were replaced by explicit identifiers. Legacy archives and
JSON files are read through `foldit.schema` (`normalize_metrics`,
`load_samples_archive`) which accept the old keys and map them in memory
without modifying files on disk.

| Legacy name | Canonical identifier | Meaning |
|---|---|---|
| `per_residue_lddt` | `per_residue_smooth_lddt` | Sigmoid lDDT surrogate used during training |
| `lddt_ca` | `lddt_ca_smooth_medoid` | Smooth lDDT-Cα, medoid sample only (max ~0.804) |
| — | `lddt_ca_hard_medoid` / `lddt_ca_hard_mean` | Hard-threshold lDDT-Cα (0.5/1/2/4 Å, 15 Å cutoff) |
| `lddt` (in `samples.npz`) | `lddt_smooth` (+ new `lddt_hard`) | Per-sample per-residue lDDT arrays |
| `tm` (in `samples.npz`) | `tm_vs_true` | TM-score vs truth (SO(3), proper Kabsch) |
| `tm_mirror_inv` | `tm_mirror_inv_mean` | Mirror-invariant O(3) fold score |
| `rmsd` | `rmsd_medoid_angstrom` | RMSD of the medoid, Å |
| `bond_len_err` | `bond_len_err_angstrom` | Mean \|d − 3.80 Å\| over adjacent valid Cα, Å |
| `clash` | `clash_excess_per_res_angstrom` | Σ max(0, 3.8 − d) / L, Å per residue (not a count) |
| `sigma_bar_d` | `pairwise_dist_std_mean_angstrom` | Mean pairwise-distance std, Å |
| `rmsf` (scalar) | `rmsf_mean_angstrom` | Mean Cα RMSF, Å (distinct from per-residue `rmsf` array) |
| `within`/`between`/`total` | `aleatoric_*`/`epistemic_*`/`total_*` (report JSON/CSV) | NPZ keys stay unchanged; report columns use `_global_`/`_local_` and `_plugin`/`_unbiased` suffixes |
| `residue_index` | `Residue Position (0-indexed)` | Positional index, not PDB residue numbering |

Report conventions: global variances are means of the strict upper triangle
of the pairwise matrix (self-pairs excluded, Å²); local variances are
per-residue neighbourhood means (Å²). The Plug-in and Unbiased (finite-K
bias-corrected) estimators are always labelled explicitly; `ensemble.py`
defaults to `unbiased`. Training-log CSVs (`val_metrics.csv` in `train.py`)
keep their original column names for continuity.

## Useful overrides

```bash
# Different config (e.g., canonical machine-specific production config)
python -m foldit.train --config configs/sf2_mini_50k.yaml

# One-off smoke evaluation
python -m foldit.evaluate --max-proteins 8 --num-samples 1 --sample-steps 20

# Force / suppress samples.npz saving
python -m foldit.evaluate --save-samples
python -m foldit.evaluate --no-save-samples

# Post-hoc CPU evaluation report (no GPU)
python -m foldit.evaluate --from-dir <eval_dir> --output-dir <report_dir>

# Rebuild only the ensemble report from existing archives
python -m foldit.ensemble --archives <uq>/model_*/samples.npz \
  --out <report_dir> --report-only

# Calibration report with M-scaling ablation
python -m foldit.calibration --ensemble-dir <uq_dir> --out <cal_dir>
```

## Tests

```bash
python -m pytest foldit/tests -q
```
