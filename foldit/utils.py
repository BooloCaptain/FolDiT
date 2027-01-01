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
from scipy.spatial.distance import cdist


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


def finite_values(values: Any) -> np.ndarray:
    """Return the finite entries of ``values`` as a 1-D float64 array.

    This is the single finite-filtering contract for numeric summaries:
    ``np.isfinite`` filtering drops ``NaN`` and ``±inf``, input order is
    preserved and the result is always 1-D.
    """
    if isinstance(values, np.ndarray):
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    else:
        arr = np.asarray(list(values), dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def nanmean(values: Any) -> float:
    """Mean of finite values (``nan`` when none are finite)."""
    arr = finite_values(values)
    return float(arr.mean()) if arr.size else float("nan")


def nanmedian(values: Any) -> float:
    """Median of finite values (``nan`` when none are finite)."""
    arr = finite_values(values)
    return float(np.median(arr)) if arr.size else float("nan")


def finite_std(values: Any, *, ddof: int = 1) -> float:
    """Standard deviation of finite values.

    Returns ``nan`` when no value is finite and ``0.0`` when the sample has
    no degrees of freedom left (e.g. a single value with ``ddof=1``).
    """
    arr = finite_values(values)
    if not arr.size:
        return float("nan")
    if int(ddof) >= arr.size:
        return 0.0
    return float(arr.std(ddof=int(ddof)))


def pairwise_distances(x: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix over the last spatial dimension.

    Accepts ``(..., L, D)`` input and returns ``(..., L, L)``.  Each leading
    slice is evaluated with :func:`scipy.spatial.distance.cdist` so no
    ``(..., L, L, D)`` broadcast temporary is materialised and float64
    precision is preserved.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError("x must have shape (..., L, D)")
    if arr.ndim == 2:
        return cdist(arr, arr)
    length = arr.shape[-2]
    flat = arr.reshape(-1, length, arr.shape[-1])
    out = np.empty((flat.shape[0], length, length), dtype=np.float64)
    for i in range(flat.shape[0]):
        out[i] = cdist(flat[i], flat[i])
    return out.reshape(arr.shape[:-2] + (length, length))


def distance_moments(
    coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-draw pairwise-distance mean and variance for one model.

    ``coords`` has shape ``(K, L, 3)``.  Returns ``(mean, var, var_unbiased)``
    each of shape ``(L, L)``, matching ``np.mean``/``np.var`` over the draw
    axis bit for bit while computing each distance matrix with
    :func:`scipy.spatial.distance.cdist` in two passes so only ``O(L^2)``
    temporaries are allocated.  ``var_unbiased`` is ``nan`` when ``K < 2``.
    """
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("coords must have shape (K, L, 3)")
    draws, length = arr.shape[:2]
    if draws < 1:
        raise ValueError("need at least one draw")
    total = np.zeros((length, length), dtype=np.float64)
    for d in range(draws):
        total += cdist(arr[d], arr[d])
    mean = total / draws
    sq = np.zeros((length, length), dtype=np.float64)
    for d in range(draws):
        dev = cdist(arr[d], arr[d]) - mean
        sq += dev * dev
    var = sq / draws
    if draws > 1:
        var_unbiased = sq / (draws - 1)
    else:
        var_unbiased = np.full((length, length), np.nan, dtype=np.float64)
    return mean, var, var_unbiased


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
