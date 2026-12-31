"""Compute-layer isolation: no Plotly or presentation imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

COMPUTE_MODULES = (
    "foldit.model",
    "foldit.flow",
    "foldit.data",
    "foldit.cache",
    "foldit.embedders",
    "foldit.config",
    "foldit.train",
    "foldit.train_ensemble",
    "foldit.metrics",
    "foldit.uncertainty",
    "foldit.schema",
    "foldit.evaluate",
    "foldit.ensemble",
    "foldit.calibration",
    "foldit.mc_dropout",
    "foldit.plddt",
    "foldit.plddt_diagnostics",
    "foldit.shift_cohorts",
    "foldit.shift_ladder",
    "foldit.compare_methods",
    "foldit.study_analysis",
    "foldit.utils",
)

FORBIDDEN = (
    "plotly",
    "foldit.presentation",
    "foldit.study_report",
    "foldit.protein_viewer",
)


def test_compute_modules_import_without_plotly_or_presentation() -> None:
    code = (
        "import importlib, sys\n"
        f"mods = {COMPUTE_MODULES!r}\n"
        "for name in mods:\n"
        "    importlib.import_module(name)\n"
        "broken = []\n"
        "for name in sys.modules:\n"
        f"    if any(name == bad or name.startswith(bad + '.') "
        f"for bad in {FORBIDDEN!r}):\n"
        "        broken.append(name)\n"
        "if broken:\n"
        "    raise SystemExit('forbidden imports: ' + ', '.join(broken))\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "OK" in result.stdout
