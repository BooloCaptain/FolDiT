"""Ensemble uncertainty analysis and comparison CLI.

Run ``--checkpoints`` to evaluate several trained checkpoints and compare
their sample sets, ``--archives`` to compare existing ``samples.npz`` files,
or ``--manifest`` to consume a completed ``foldit.train_ensemble`` run.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .uncertainty import decompose_uncertainty

ChainKey = tuple[str, str]
Prediction = tuple[np.ndarray, np.ndarray, np.ndarray]


def load_predictions(path: Path | str) -> dict[ChainKey, Prediction]:
    """Load per-chain masks, reference coordinates, and sample draws."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        xyz, valid, true = data["coords"], data["valid"] > 0, data["true"]
        keys = list(
            zip(
                data["ids"].astype(str).tolist(),
                data["chains"].astype(str).tolist(),
                strict=True,
            )
        )
        if not keys or len(set(keys)) != len(keys) or len(keys) != len(xyz):
            raise ValueError(f"Missing or duplicate chain IDs in {path}")
        return {
            key: (np.flatnonzero(mask), ref[mask], draws[:, mask])
            for key, mask, ref, draws in zip(
                keys, valid, true, xyz, strict=True
            )
        }


def _validate_shapes(
    key: ChainKey,
    paths: Sequence[Path],
    draws: Sequence[np.ndarray],
) -> None:
    """Ensure every archive has the same ``(K, L)`` sample shape for ``key``."""
    expected = draws[0].shape
    for path, samples in zip(paths[1:], draws[1:], strict=True):
        if samples.shape != expected:
            raise ValueError(
                f"Shape mismatch for archive {path} chain {key[1]!r} "
                f"({key[0]}): expected (K={expected[0]}, "
                f"L={expected[1]}) from {paths[0]}, got "
                f"(K={samples.shape[0]}, L={samples.shape[1]})"
            )


def analyze(
    paths: Sequence[Path | str],
    out: Path | str,
    cutoff: float = 15.0,
    plots: int = 3,
) -> None:
    """Compare archives and write per-chain uncertainty decompositions."""
    path_list = [Path(path) for path in paths]
    models = [load_predictions(path) for path in path_list]
    if any(model.keys() != models[0].keys() for model in models):
        raise ValueError("Chain IDs differ across models")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(models[0]):
        per_model = [model[key] for model in models]
        draws = [samples for _, _, samples in per_model]
        _validate_shapes(key, path_list, draws)
        indices, reference, _ = per_model[0]
        for path, (idx, ref, _) in zip(path_list, per_model, strict=True):
            if not np.array_equal(indices, idx) or not np.array_equal(
                reference, ref
            ):
                raise ValueError(
                    f"Different masks or reference crops for {key} in {path}"
                )
        scores = decompose_uncertainty(np.stack(draws), cutoff)
        stem = out / f"protein_{i:04d}"
        np.savez_compressed(
            stem.with_suffix(".npz"),
            file_id=key[0],
            chain=key[1],
            residue_index=indices,
            cutoff=cutoff,
            example=draws[0][0],
            **scores,
        )
        if i < plots:
            from .visualize import write_uncertainty_html

            write_uncertainty_html(
                out / f"protein_{i:04d}_uncertainty.html",
                draws[0][0],
                indices,
                scores,
                title=f"{key[0]} chain {key[1]} uncertainty",
            )
    print(f"Saved results for {len(models[0])} chains to {out}")


def resolve_manifest_checkpoints(
    manifest_path: Path | str,
) -> tuple[list[Path], Path, str]:
    """Resolve completed ensemble member checkpoints in manifest order."""
    manifest_path = Path(manifest_path)
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "foldit-ensemble-manifest-v1"
    ):
        raise ValueError(f"Unsupported ensemble manifest: {manifest_path}")
    members = manifest.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError(f"Ensemble manifest has no members: {manifest_path}")
    root = manifest_path.parent
    checkpoints: list[Path] = []
    incomplete: list[str] = []
    for member in members:
        name = str(member.get("dir", "?"))
        if member.get("status") != "completed":
            incomplete.append(f"{name} ({member.get('status', 'unknown')})")
            continue
        checkpoint = root / name / "best.pt"
        if not checkpoint.is_file():
            incomplete.append(f"{name} (missing best.pt)")
            continue
        checkpoints.append(checkpoint)
    if incomplete:
        raise ValueError(
            f"Ensemble is not complete: {', '.join(incomplete)}. Finish "
            f"training with python -m foldit.train_ensemble."
        )
    if len(checkpoints) < 2:
        raise ValueError(
            "Ensemble manifest must contain at least two completed members."
        )
    snapshot = root / str(manifest.get("config_snapshot", "config.yaml"))
    return checkpoints, snapshot, str(manifest.get("config_hash", ""))


def run_checkpoints(args: argparse.Namespace) -> list[Path]:
    """Evaluate checkpoints with deterministic seeds and restore RNG state."""
    import torch

    from .config import DEFAULT_CONFIG_PATH, load_config
    from .evaluate import evaluate

    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None
    )
    try:
        cfg = load_config(args.config or DEFAULT_CONFIG_PATH)
        out = Path(args.out)
        paths = []
        for i, checkpoint in enumerate(args.checkpoints):
            folder = out / f"model_{i:02d}"
            np.random.seed(args.seed)
            torch.manual_seed(args.seed + i)
            evaluate(
                cfg,
                checkpoint_path=str(checkpoint),
                split=cfg.data.val_split,
                num_samples=args.num_samples,
                max_proteins=args.max_proteins,
                output_dir=str(folder),
                save_samples=True,
                visualize_proteins=0,
            )
            paths.append(folder / "samples.npz")
        return paths
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def main() -> None:
    """Parse CLI arguments and run ensemble uncertainty analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoints", nargs="+", type=Path)
    source.add_argument("--archives", nargs="+", type=Path)
    source.add_argument(
        "--manifest",
        type=Path,
        help="completed train_ensemble manifest.json",
    )
    parser.add_argument("--config")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-proteins", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/ensemble"))
    parser.add_argument("--plots", type=int, default=3)
    parser.add_argument("--cutoff", type=float, default=15.0)
    args = parser.parse_args()
    if args.manifest is not None:
        try:
            checkpoints, snapshot, config_hash = (
                resolve_manifest_checkpoints(args.manifest)
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        config_path = Path(args.config) if args.config else snapshot
        if not config_path.is_file():
            parser.error(f"Missing config for ensemble manifest: {config_path}")
        from .config import load_config
        from .train_ensemble import canonical_config_hash

        if canonical_config_hash(load_config(config_path)) != config_hash:
            parser.error(
                "Config does not match the ensemble manifest config hash."
            )
        args.config = str(config_path)
        args.checkpoints = checkpoints
    paths = args.checkpoints or args.archives
    if len(paths) < 2 or len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Provide at least two distinct files")
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    if args.checkpoints and (args.num_samples < 2 or args.max_proteins < 1):
        parser.error("Need at least two samples per model and one protein")
    analyze(
        args.archives or run_checkpoints(args),
        args.out,
        args.cutoff,
        args.plots,
    )


if __name__ == "__main__":
    main()
