"""Small shared I/O, numeric, and model-state helpers for the compute layer.

This module must never import Plotly or any HTML rendering helper so that
compute modules stay presentation-free.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


class EMA:
    """Exponential moving average of trainable model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            n: p.detach().clone().float()
            for n, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int = 0) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(
                    p.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return dict(self.shadow)

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.clone().float() for k, v in sd.items()}

    def copy_to(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in self.shadow:
                    p.copy_(self.shadow[n].to(p.dtype))


def strip_orig_mod(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Remove the ``torch.compile`` ``_orig_mod.`` prefix from keys."""
    prefix = "_orig_mod."
    return {
        k[len(prefix):] if k.startswith(prefix) else k: v
        for k, v in state_dict.items()
    }


def utcnow() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path | str) -> dict[str, Any]:
    """Read a JSON object from ``path`` (empty dict for non-object JSON)."""
    with open(Path(path)) as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy/NaN values into strict JSON-safe types."""
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    """Write a JSON object deterministically with NaN-to-null conversion."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(json_safe(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def number(value: Any, default: float = float("nan")) -> float:
    """Convert ``value`` to a float, returning ``default`` on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_path(
    mapping: Any, *keys: str, default: Any = None
) -> Any:
    """Read a nested mapping path, returning ``default`` when absent."""
    current = mapping
    for key in keys:
        try:
            current = current[key]
        except (KeyError, TypeError, IndexError):
            return default
        if current is None:
            return default
    return current


def nanmean(values: Any) -> float:
    """Mean of finite values (NaN when none are finite)."""
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.mean()) if finite.size else float("nan")


def nanmedian(values: Any) -> float:
    """Median of finite values (NaN when none are finite)."""
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(np.median(finite)) if finite.size else float("nan")


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances over the last spatial dimension."""
    arr = np.asarray(x, dtype=np.float64)
    diff = arr[..., :, None, :] - arr[..., None, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))


def compact_curve(
    coverage: np.ndarray,
    risk: np.ndarray,
    *,
    max_points: int = 80,
) -> dict[str, list[float]]:
    """Downsample a risk-coverage curve for compact JSON storage."""
    cov = np.asarray(coverage, dtype=np.float64)
    val = np.asarray(risk, dtype=np.float64)
    if cov.size == 0 or val.size == 0:
        return {"coverage": [], "risk": []}
    count = min(int(cov.size), max(int(max_points), 2))
    idx = np.unique(np.linspace(0, cov.size - 1, count).astype(int))
    return {
        "coverage": cov[idx].tolist(),
        "risk": val[idx].tolist(),
    }


def discover_archives(directory: Path | str) -> list[Path]:
    """Find ``model_*/samples.npz`` archives, or a single ``samples.npz``."""
    root = Path(directory)
    found = sorted(
        root.glob("model_*/samples.npz"),
        key=lambda path: path.parent.name,
    )
    if found:
        return found
    single = root / "samples.npz"
    return [single] if single.is_file() else []


def local_neighbor_mean(
    matrix: np.ndarray,
    mean_distance: np.ndarray,
    cutoff: float,
) -> np.ndarray:
    """Average ``matrix`` rows over each residue's 15 A neighbour mask."""
    length = matrix.shape[0]
    neighbours = (
        (mean_distance <= float(cutoff))
        & ~np.eye(length, dtype=bool)
    )
    counts = neighbours.sum(axis=1)
    sums = (matrix * neighbours).sum(axis=1)
    return np.divide(
        sums,
        counts,
        out=np.full(length, np.nan, dtype=np.float64),
        where=counts > 0,
    )
