import numpy as np
import matplotlib.pyplot as plt


def plot_uncertainty(xyz, indices, scores, path):
    """Plot a common example backbone and pairwise variance maps."""
    fig = plt.figure(figsize=(10, 8), layout="constrained")
    vmax = max(scores["within"].max(), scores["between"].max(), 1e-10)
    local = np.concatenate([scores["local_within"], scores["local_between"]])
    top = max(np.nan_to_num(local).max(), 1e-10)
    for i, key in enumerate(("within", "between")):
        ax = fig.add_subplot(2, 2, i + 1, projection="3d")
        for segment in np.split(xyz, np.flatnonzero(np.diff(indices) > 1) + 1):
            ax.plot(*segment.T, color="grey", lw=1)
        points = ax.scatter(*xyz.T, c=scores["local_" + key], cmap="magma",
                            vmin=0, vmax=top, depthshade=False, plotnonfinite=True)
        ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 0.1))
        ax.set_axis_off()
        ax.set_title(f"{key.capitalize()}-model variance")
        fig.colorbar(points, ax=ax, shrink=.65, label="Local variance (Å²)")
        ax = fig.add_subplot(2, 2, i + 3)
        image = ax.imshow(scores[key], origin="lower", vmin=0, vmax=vmax, cmap="magma")
        ax.set(xlabel="Residue index", ylabel="Residue index")
        fig.colorbar(image, ax=ax, shrink=.75, label="Pair variance (Å²)")
    fig.savefig(path, dpi=160)
    plt.close(fig)
