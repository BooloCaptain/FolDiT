import numpy as np


def decompose_uncertainty(samples, cutoff=15.0):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 4 or x.shape[-1] != 3 or min(x.shape[:3]) < 2:
        raise ValueError("Expected (M, K, L, 3) with M, K, L >= 2")
    if not np.isfinite(x).all() or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Need finite coordinates and a positive, finite cutoff")

    distances = np.linalg.norm(x[:, :, :, None] - x[:, :, None, :], axis=-1)
    model_means = distances.mean(axis=1)
    within = distances.var(axis=1).mean(axis=0)
    between = model_means.var(axis=0)

    # Same predicted neighborhood for every model. No reference structure needed.
    mean_distance = model_means.mean(axis=0)
    neighbors = mean_distance <= cutoff
    np.fill_diagonal(neighbors, False)
    counts = neighbors.sum(axis=1)

    def local_average(matrix):
        sums = (matrix * neighbors).sum(axis=1)
        return np.divide(sums, counts, out=np.full(len(sums), np.nan), where=counts > 0)

    local_within = local_average(within)
    local_between = local_average(between)
    return dict(within=within, between=between, total=within + between,
                local_within=local_within, local_between=local_between,
                local_total=local_within + local_between, neighbor_count=counts,
                mean_distance=mean_distance)
