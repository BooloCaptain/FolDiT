import argparse
from pathlib import Path

import numpy as np

from .uncertainty import decompose_uncertainty


def load_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        xyz, valid, true = data["coords"], data["valid"] > 0, data["true"]
        keys = list(zip(data["ids"].astype(str), data["chains"].astype(str), strict=True))
        if not keys or len(set(keys)) != len(keys) or len(keys) != len(xyz):
            raise ValueError(f"Missing or duplicate chain IDs in {path}")
        return {key: (np.flatnonzero(mask), ref[mask], draws[:, mask])
                for key, mask, ref, draws in zip(keys, valid, true, xyz, strict=True)}


def analyze(paths, out, cutoff=15., plots=3):
    models = [load_predictions(path) for path in paths]
    if any(model.keys() != models[0].keys() for model in models):
        raise ValueError("Chain IDs differ across models")
    out.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(models[0]):
        indices, reference, _ = models[0][key]
        draws = []
        for model in models:
            idx, ref, samples = model[key]
            if not np.array_equal(indices, idx) or not np.array_equal(reference, ref):
                raise ValueError(f"Different masks or reference crops for {key}")
            draws.append(samples)
        scores = decompose_uncertainty(np.stack(draws), cutoff)
        stem = out / f"protein_{i:04d}"
        np.savez_compressed(stem.with_suffix(".npz"), file_id=key[0], chain=key[1],
                            residue_index=indices, cutoff=cutoff, example=draws[0][0],
                            **scores)
        if i < plots:
            from .plot_uncertainty import plot_uncertainty
            plot_uncertainty(draws[0][0], indices, scores, stem.with_suffix(".png"))
    print(f"Saved results for {len(models[0])} chains to {out}")


def run_checkpoints(args):
    import torch
    from .config import DEFAULT_CONFIG_PATH, load_config
    from .evaluate import evaluate

    cfg = load_config(args.config or DEFAULT_CONFIG_PATH)
    paths = []
    for i, checkpoint in enumerate(args.checkpoints):
        folder = args.out / f"model_{i:02d}"
        np.random.seed(args.seed)  # Keep any validation crop choices consistent.
        torch.manual_seed(args.seed + i)  # Independent flow draws across models.
        evaluate(cfg, checkpoint_path=str(checkpoint), split=cfg.data.val_split,
                 num_samples=args.num_samples, max_proteins=args.max_proteins,
                 output_dir=str(folder), save_samples=True, visualize_proteins=0)
        paths.append(folder / "samples.npz")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoints", nargs="+", type=Path)
    source.add_argument("--archives", nargs="+", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-proteins", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/ensemble"))
    parser.add_argument("--plots", type=int, default=3)
    parser.add_argument("--cutoff", type=float, default=15.)
    args = parser.parse_args()
    paths = args.checkpoints or args.archives
    if len(paths) < 2 or len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Provide at least two distinct files")
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.checkpoints and (args.num_samples < 2 or args.max_proteins < 1):
        parser.error("Need at least two samples per model and one protein")
    analyze(args.archives or run_checkpoints(args), args.out, args.cutoff, args.plots)


if __name__ == "__main__":
    main()
