"""Aleatoric/epistemic uncertainty decomposition for protein distance matrices."""

from __future__ import annotations

import numpy as np

from .utils import distance_moments, local_neighbor_mean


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

    Notes
    -----
    Pairwise distances are evaluated draw-by-draw with
    :func:`scipy.spatial.distance.cdist` (via :func:`utils.distance_moments`)
    so peak temporary memory is ``O(M * L^2)`` rather than the
    ``O(M * K * L^2 * 3)`` broadcast temporary used previously.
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

    m_count, k_count, length = x.shape[:3]
    model_means = np.empty((m_count, length, length), dtype=np.float64)
    within_stack = np.empty((m_count, length, length), dtype=np.float64)
    unbiased = m_count >= 2 and k_count >= 2
    wu_stack = (
        np.empty((m_count, length, length), dtype=np.float64)
        if unbiased else None
    )
    for m in range(m_count):
        mean_m, var_m, var_unbiased_m = distance_moments(x[m])
        model_means[m] = mean_m
        within_stack[m] = var_m
        if wu_stack is not None:
            wu_stack[m] = var_unbiased_m

    within = within_stack.mean(axis=0)
    between = model_means.var(axis=0)
    total = within + between

    # Same predicted neighborhood for every model; self-pairs are excluded.
    mean_distance = model_means.mean(axis=0)
    local_within = local_neighbor_mean(within, mean_distance, cutoff)
    local_between = local_neighbor_mean(between, mean_distance, cutoff)
    local_total = local_within + local_between

    if wu_stack is not None:
        within_unbiased = wu_stack.mean(axis=0)
        mean_var = model_means.var(axis=0, ddof=1)
        between_unbiased = np.maximum(
            0.0, mean_var - within_unbiased / k_count
        )
        total_unbiased = within_unbiased + between_unbiased
        local_within_unbiased = local_neighbor_mean(
            within_unbiased, mean_distance, cutoff)
        local_between_unbiased = local_neighbor_mean(
            between_unbiased, mean_distance, cutoff)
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

    neighbors = (mean_distance <= cutoff) & ~np.eye(length, dtype=bool)
    counts = neighbors.sum(axis=1)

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
