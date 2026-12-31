"""CLI flag normalization contracts across foldit entrypoints."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

HELP_CASES: tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    (("foldit.train", "--help"), ("--out-dir",), ("--output-dir",)),
    (("foldit.train_ensemble", "--help"), ("--out-dir",), ("--output-dir",)),
    (("foldit.evaluate", "--help"), ("--out-dir", "--steps"),
     ("--output-dir", "--sample-steps")),
    (("foldit.ensemble", "--help"), ("--out-dir", "--steps", "--report-only"),
     ("--sample-steps",)),
    (("foldit.calibration", "--help"), ("--out-dir",), ()),
    (("foldit.mc_dropout", "--help"),
     ("--out-dir", "--num-members", "--num-samples", "--skip-analysis"),
     ("--out ", "--M", "--K")),
    (("foldit.compare_methods", "--help"), ("--out-dir", "--split"), ()),
    (("foldit.shift_ladder", "run", "--help"),
     ("--out-dir", "--reuse-cohorts-from"), ("--out-root",)),
    (("foldit.shift_ladder", "report", "--help"),
     ("--out-dir",), ("--out-root",)),
    (("foldit.plddt", "eval", "--help"),
     ("--head-dir", "--out-dir"), ("--out-root",)),
    (("foldit.plddt", "diagnostics", "--help"),
     ("--head-dir", "--train-manifest"), ()),
    (("foldit.study_analysis", "run", "--help"),
     ("--out-dir", "--taus", "--split"), ()),
    (("foldit.study_report", "report", "--help"),
     ("--out-dir", "--study-root", "--conditions"), ()),
    (("foldit.protein_viewer", "--help"),
     ("--out", "--title", "--description", "--manifest"), ()),
)


@pytest.mark.parametrize("args,required,forbidden", HELP_CASES)
def test_cli_help_flags_are_normalized(
    args: tuple[str, ...],
    required: tuple[str, ...],
    forbidden: tuple[str, ...],
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    output = result.stdout + result.stderr
    for flag in required:
        assert flag in output, f"missing {flag} in {' '.join(args)}"
    for flag in forbidden:
        assert flag not in output, f"unexpected {flag} in {' '.join(args)}"


def test_plddt_diagnostics_train_manifest_default_is_optional() -> None:
    from foldit.plddt import _build_parser

    args = _build_parser().parse_args([
        "diagnostics",
        "--config", "cfg.yaml",
        "--checkpoint", "best.pt",
        "--head-dir", "head",
        "--shift-dir", "shift",
        "--eval-dir", "eval",
        "--single-eval-dir", "single_eval",
        "--archives-dir", "archives",
        "--single-samples", "single.npz",
        "--out-dir", "out",
    ])
    assert args.train_manifest is None
    assert args.head_dir == Path("head")
