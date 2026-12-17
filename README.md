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
`training.output_dir`. Set `training.resume: true` to continue from `last.pt`.
For a short smoke run, temporarily set `training.total_steps`,
`data.val_max_proteins`, and `training.val_interval` to small values.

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
