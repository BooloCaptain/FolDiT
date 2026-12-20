"""Aleatoric/epistemic uncertainty decomposition for protein distance matrices."""

from __future__ import annotations

import numpy as np


def _local_average(
    matrix: np.ndarray,
    mask: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """Average rows of ``matrix`` over each residue's neighbor mask."""
    sums = (matrix * mask).sum(axis=1)
    return np.divide(
        sums,
        counts,
        out=np.full(len(sums), np.nan),
        where=counts > 0,
    )


def decompose_uncertainty(
    samples: np.ndarray,
    cutoff: float = 15.0,
) -> dict[str, np.ndarray]:
    """Decompose ensemble pairwise-distance variance into uncertainty terms.

    Parameters
    ----------
    samples:
        Coordinate array with shape ``(M, K, L, 3)`` for ``M`` models,
        ``K`` samples per model, and ``L`` residues.
    cutoff:
        Positive distance cutoff defining each residue's spatial neighborhood.

    Returns
    -------
    dict[str, numpy.ndarray]
        Plug-in ANOVA fields (``within``, ``between``, ``total`` and their
        ``local_*``/``neighbor_count`` companions) plus finite-K
        bias-corrected fields (``*_unbiased``). Unbiased fields are NaN when
        ``M < 2`` or ``K < 2``.
    """
    x = np.asarray(samples, dtype=np.float64)
    if (
        x.ndim != 4
        or x.shape[-1] != 3
        or x.shape[0] < 1
        or x.shape[1] < 1
        or x.shape[2] < 2
    ):
        raise ValueError("Expected (M, K, L, 3) with M, K >= 1 and L >= 2")
    if not np.isfinite(x).all() or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Need finite coordinates and a positive, finite cutoff")

    distances = np.linalg.norm(x[:, :, :, None] - x[:, :, None, :], axis=-1)
    model_means = distances.mean(axis=1)
    within = distances.var(axis=1).mean(axis=0)
    between = model_means.var(axis=0)
    total = within + between

    # Same predicted neighborhood for every model; self-pairs are excluded.
    mean_distance = model_means.mean(axis=0)
    length = x.shape[2]
    neighbors = (mean_distance <= cutoff) & ~np.eye(length, dtype=bool)
    counts = neighbors.sum(axis=1)

    local_within = _local_average(within, neighbors, counts)
    local_between = _local_average(between, neighbors, counts)
    local_total = local_within + local_between

    if x.shape[0] >= 2 and x.shape[1] >= 2:
        within_unbiased = distances.var(axis=1, ddof=1).mean(axis=0)
        mean_var = model_means.var(axis=0, ddof=1)
        between_unbiased = np.maximum(
            0.0, mean_var - within_unbiased / x.shape[1]
        )
        total_unbiased = within_unbiased + between_unbiased
        local_within_unbiased = _local_average(
            within_unbiased, neighbors, counts
        )
        local_between_unbiased = _local_average(
            between_unbiased, neighbors, counts
        )
        local_total_unbiased = local_within_unbiased + local_between_unbiased
    else:
        nan_matrix = np.full((length, length), np.nan, dtype=np.float64)
        nan_vector = np.full(length, np.nan, dtype=np.float64)
        within_unbiased = nan_matrix.copy()
        between_unbiased = nan_matrix.copy()
        total_unbiased = nan_matrix.copy()
        local_within_unbiased = nan_vector.copy()
        local_between_unbiased = nan_vector.copy()
        local_total_unbiased = nan_vector.copy()

    return {
        "within": within,
        "between": between,
        "total": total,
        "local_within": local_within,
        "local_between": local_between,
        "local_total": local_total,
        "neighbor_count": counts,
        "mean_distance": mean_distance,
        "within_unbiased": within_unbiased,
        "between_unbiased": between_unbiased,
        "total_unbiased": total_unbiased,
        "local_within_unbiased": local_within_unbiased,
        "local_between_unbiased": local_between_unbiased,
        "local_total_unbiased": local_total_unbiased,
    }
