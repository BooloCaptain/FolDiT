"""Interactive 3D HTML reports, structure viewers, and uncertainty pages."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .config import DEFAULT_CONFIG_PATH, load_config
from .reporting import (
    _PAGE_CSS,
    calibration_3d_figure,
    calibration_scatter_figure,
    calibration_track_figure,
    protein_figure,
    render_html_page,
    render_summary_table,
    resolve_plotlyjs,
    uncertainty_backbone_figure,
    uncertainty_matrix_figure,
    uncertainty_profile_figure,
    write_calibration_protein_html,
    write_calibration_report,
    write_ensemble_report,
    write_evaluation_report,
    write_protein_html,
    write_uncertainty_html,
)

__all__ = [
    "_PAGE_CSS",
    "calibration_3d_figure",
    "calibration_scatter_figure",
    "calibration_track_figure",
    "main",
    "protein_figure",
    "render_html_page",
    "render_summary_table",
    "resolve_plotlyjs",
    "resolve_samples_path",
    "select_indices",
    "uncertainty_backbone_figure",
    "uncertainty_matrix_figure",
    "uncertainty_profile_figure",
    "write_calibration_protein_html",
    "write_calibration_report",
    "write_ensemble_report",
    "write_evaluation_report",
    "write_protein_html",
    "write_samples",
    "write_uncertainty_html",
]


def select_indices(n: int, count: int) -> List[int]:
    """Pick up to count evenly spaced indices in [0, n)."""
    if count <= 0 or n <= 0:
        return []
    k = min(int(count), n)
    if k == 1:
        return [n // 2]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def write_samples(npz_path, output_dir, *, max_proteins=5) -> List[Path]:
    npz_path = Path(npz_path)
    if npz_path.is_dir():
        npz_path = npz_path / "samples.npz"
    from .schema import load_samples_archive

    archive = load_samples_archive(npz_path)
    ids = archive["ids"]
    chains = archive["chains"]
    lengths = archive["lengths"]
    coords, true, valid = archive["coords"], archive["true"], archive["valid"]
    medoid = archive["medoid"]
    lddt_smooth = archive["lddt_smooth"]
    lddt_hard = archive["lddt_hard"]
    rmsf = archive["rmsf"]
    idxs = select_indices(len(ids), max_proteins)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for i in idxs:
        L = int(lengths[i])
        stem = Path(ids[i]).stem
        path = out_dir / f"{i:03d}_{stem}_{chains[i]}.html"
        write_protein_html(
            path, coords[i, :, :L],
            None if true is None else true[i, :L], valid[i, :L],
            lddt=None if lddt_smooth is None else lddt_smooth[i, :, :L],
            lddt_hard=None if lddt_hard is None else lddt_hard[i, :, :L],
            rmsf=None if rmsf is None else rmsf[i, :L],
            medoid=int(medoid[i]),
            title=f"{stem} · Chain {chains[i]} (L = {L})",
            subtitle=f"Evaluation · K={coords.shape[1]}")
        paths.append(path)
    return paths


def resolve_samples_path(cfg, samples: Optional[str] = None) -> Path:
    """Resolve samples.npz from CLI arg, config, or newest eval run."""
    if samples:
        path = Path(samples)
        return path / "samples.npz" if path.is_dir() else path
    if cfg.evaluation.samples_path:
        path = Path(cfg.evaluation.samples_path)
        return path / "samples.npz" if path.is_dir() else path
    if cfg.evaluation.output_dir:
        return Path(cfg.evaluation.output_dir) / "samples.npz"
    run_dir = Path(cfg.training.output_dir)
    candidates = sorted(run_dir.glob("eval_*/samples.npz"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No samples.npz found under '{run_dir}/eval_*/'. Run "
        f"`python -m foldit.evaluate --save-samples` first or pass "
        f"--samples / path via evaluation.samples_path.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--samples", default=None,
                        help="samples.npz path or directory containing it "
                             "(default: newest eval run from config)")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-proteins", type=int, default=None,
                        help="number of proteins to render, 0 = all "
                             "(default: evaluation.visualize_proteins)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    samples = resolve_samples_path(cfg, args.samples)
    if not samples.exists():
        raise FileNotFoundError(
            f"Samples file '{samples}' not found. Run "
            f"`python -m foldit.evaluate --save-samples` first.")
    max_proteins = (args.max_proteins if args.max_proteins is not None
                    else int(cfg.evaluation.visualize_proteins))
    out = (Path(args.output_dir) if args.output_dir
           else samples.parent / "viz")
    paths = write_samples(samples, out, max_proteins=max_proteins)
    print(f"[VIZ] wrote {len(paths)} files to {out}")


if __name__ == "__main__":
    main()
