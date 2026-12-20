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

### 4. Evaluate

```bash
python -m foldit.evaluate
```

Uses `training.output_dir/best.pt` unless `evaluation.checkpoint_path` or
`--checkpoint` is provided. Results (`summary.json`, `per_protein.json`) and
visualizations are written under `training.output_dir/eval_*`.
`evaluation.save_samples: true` also writes `samples.npz`.

### 5. Visualize saved samples

```bash
python -m foldit.visualize
```

Finds the newest `eval_*/samples.npz` under `training.output_dir`, or uses
`evaluation.samples_path`. Set `evaluation.visualize_proteins` to control how
many proteins are rendered.

### 6. Analyse ensemble uncertainty

```bash
# Compare existing evaluation archives
python -m foldit.ensemble --archives run_a/eval_*/samples.npz \
  run_b/eval_*/samples.npz

# Or run validation inference for several checkpoints first
python -m foldit.ensemble --checkpoints ckpt_a.pt ckpt_b.pt \
  --num-samples 10 --plots 3

# Or evaluate a completed train_ensemble manifest directly
python -m foldit.ensemble --manifest runs/ensemble/manifest.json
```

`--archives` compares existing `samples.npz` files, `--checkpoints` runs
`foldit.evaluate` for each checkpoint under `<out>/model_XX/` and then
compares them, and `--manifest` resolves the completed `best.pt` paths from
a `train_ensemble` manifest. For each matched `(id, chain)` the command writes
`protein_XXXX.npz` containing the plug-in ANOVA fields (`within`, `between`,
`total`, `local_within`, `local_between`, `local_total`) and the finite-K
bias-corrected fields (`within_unbiased`, `between_unbiased`,
`total_unbiased`, `local_within_unbiased`, `local_between_unbiased`,
`local_total_unbiased`), along with `neighbor_count` and `mean_distance`.
The first `--plots` chains also get interactive Plotly HTML reports at
`protein_XXXX_uncertainty.html`.

### 7. Train an ensemble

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

## Useful overrides

```bash
# Different config (e.g., canonical machine-specific production config)
python -m foldit.train --config configs/sf2_mini_50k.yaml

# One-off smoke evaluation
python -m foldit.evaluate --max-proteins 8 --num-samples 1 --sample-steps 20

# Force / suppress samples.npz saving
python -m foldit.evaluate --save-samples
python -m foldit.evaluate --no-save-samples
```

## Tests

```bash
python -m pytest foldit/tests -q
```
