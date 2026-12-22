"""Interactive 3D HTML visualization of predictions, metrics, and ensembles."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Mapping, Optional

import numpy as np

from .config import DEFAULT_CONFIG_PATH, load_config
from .metrics import calculate_tm_score, kabsch_align, rmsd_after_alignment


def select_indices(n: int, count: int) -> List[int]:
    """Pick up to count evenly spaced indices in [0, n)."""
    if count <= 0 or n <= 0:
        return []
    k = min(int(count), n)
    if k == 1:
        return [n // 2]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _index_runs(indices: np.ndarray) -> List[np.ndarray]:
    """Split residue indices into runs of contiguous indices."""
    indices = np.asarray(indices)
    if len(indices) == 0:
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def _segments(mask: np.ndarray):
    """Return index runs of contiguous True residues."""
    return _index_runs(np.flatnonzero(mask))


def _add_chain(fig, xyz, valid, col, *, name="", color="lightgray",
               width=3, marker_size=4, values=None, value_sizes=None,
               colorscale="Viridis", value_range=(0.0, 1.0),
               cbar_title="", cbar_x=0.24, opacity=1.0,
               show_legend=True) -> List[int]:
    import plotly.graph_objects as go

    added: List[int] = []
    for n, run in enumerate(_segments(valid)):
        pts = xyz[run]
        if values is not None:
            marker = dict(
                size=value_sizes[run], color=values[run],
                colorscale=colorscale, cmin=value_range[0],
                cmax=value_range[1], showscale=(n == 0),
                colorbar=dict(
                    title=dict(text=cbar_title, side="top"),
                    orientation="h", x=cbar_x, xanchor="center",
                    y=-0.01, yanchor="top", len=0.34, thickness=12,
                    thicknessmode="pixels"))
        else:
            marker = dict(size=marker_size, color=color)
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="lines+markers",
            line=dict(color=color, width=width),
            marker=marker,
            name=name,
            legendgroup=name,
            showlegend=(n == 0 and bool(name) and show_legend),
            opacity=opacity,
        ), row=1, col=col)
        added.append(len(fig.data) - 1)
    return added


def protein_figure(coords, true, valid, *, lddt=None, rmsf=None, medoid=0,
                   title=""):
    """Build Plotly panels: prediction/truth with metric toggles + ensemble."""
    from plotly.colors import qualitative
    from plotly.subplots import make_subplots

    coords = np.asarray(coords, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    valid = np.asarray(valid) > 0
    K = coords.shape[0]
    medoid = int(np.clip(medoid, 0, K - 1))

    t_valid = true[valid]
    aligned = np.zeros_like(coords)
    tms = np.zeros(K, dtype=np.float32)
    for k in range(K):
        aligned[k, valid] = kabsch_align(t_valid, coords[k, valid])
        tms[k] = calculate_tm_score(aligned[k, valid], t_valid)
    true_m = np.where(valid[:, None], true, 0.0).astype(np.float32)

    panels = ["Ground truth vs prediction"]
    if K > 1:
        panels.append(f"Ensemble ({K} samples)")
    fig = make_subplots(rows=1, cols=len(panels),
                        specs=[[{"type": "scene"}] * len(panels)],
                        subplot_titles=panels, horizontal_spacing=0.03)

    cbar_x = 0.24 if K > 1 else 0.5
    _add_chain(fig, true_m, valid, 1, name="Ground truth",
               color="lightgray", width=3, marker_size=3)

    pred = aligned[medoid]
    groups = {}
    groups["plain"] = _add_chain(
        fig, pred, valid, 1, name="prediction", color="#1f77b4",
        width=3, marker_size=4, show_legend=False)

    def bad_size(badness):
        return 4.0 + 18.0 * np.clip(badness, 0.0, 1.0)

    if lddt is not None:
        vals = np.where(valid, np.asarray(lddt, dtype=np.float32)[medoid], 0.0)
        badness = 1.0 - np.clip(vals, 0.0, 1.0)
        groups["lddt"] = _add_chain(
            fig, pred, valid, 1, name="lddt", color="#555555", width=2.5,
            values=vals, value_sizes=bad_size(badness),
            colorscale="RdYlBu", value_range=(0.0, 1.0),
            cbar_title="per-residue lDDT (accuracy vs truth; blue=good)",
            cbar_x=cbar_x, show_legend=False)

    err = np.linalg.norm(pred - true_m, axis=-1)
    err = np.where(valid, err, 0.0).astype(np.float32)
    emax = max(float(err[valid].max()), 1e-3) if valid.any() else 1.0
    groups["error"] = _add_chain(
        fig, pred, valid, 1, name="error", color="#555555", width=2.5,
        values=err, value_sizes=bad_size(err / emax),
        colorscale="RdYlBu_r", value_range=(0.0, emax),
        cbar_title="per-residue Cα error (Å, vs truth; blue=good)",
        cbar_x=cbar_x, show_legend=False)

    if rmsf is not None:
        vals = np.where(valid, np.asarray(rmsf, dtype=np.float32), 0.0)
        rmax = max(float(vals[valid].max()), 1e-3) if valid.any() else 1.0
        groups["rmsf"] = _add_chain(
            fig, pred, valid, 1, name="rmsf", color="#555555", width=2.5,
            values=vals, value_sizes=bad_size(vals / rmax),
            colorscale="RdYlBu_r", value_range=(0.0, rmax),
            cbar_title="ensemble RMSF (Å, confidence; blue=good)",
            cbar_x=cbar_x, show_legend=False)

    if K > 1:
        _add_chain(fig, true_m, valid, 2, name="Ground truth",
                   color="lightgray", width=2, marker_size=2,
                   show_legend=False)
        palette = qualitative.Plotly
        for k in range(K):
            _add_chain(
                fig, aligned[k], valid, 2,
                name=f"sample {k}" + (" (medoid)" if k == medoid else ""),
                color=palette[k % len(palette)],
                width=4 if k == medoid else 2,
                marker_size=5 if k == medoid else 3,
                opacity=1.0 if k == medoid else 0.65)

    labels = {"plain": "Plain", "lddt": "lDDT (accuracy)",
              "error": "Cα error (Å)", "rmsf": "Ensemble RMSF (confidence)"}
    default = "lddt" if "lddt" in groups else "plain"
    for key, idxs in groups.items():
        for idx in idxs:
            fig.data[idx].visible = (key == default)

    def visible_for(mode):
        vis = [True] * len(fig.data)
        for key, idxs in groups.items():
            if key != mode:
                for idx in idxs:
                    vis[idx] = False
        return vis

    buttons = [dict(label=labels[k], method="update",
                    args=[{"visible": visible_for(k)}])
               for k in groups]

    rmsd = rmsd_after_alignment(aligned[medoid, valid], t_valid)
    rows = [("TM mean", f"{tms.mean():.3f}"),
            ("TM medoid", f"{tms[medoid]:.3f}"),
            ("TM oracle", f"{tms.max():.3f}"),
            ("RMSD (Å)", f"{rmsd:.2f}")]
    if lddt is not None and valid.any():
        lddt_med = np.asarray(lddt, dtype=np.float32)[medoid][valid].mean()
        rows.append(("lDDT", f"{lddt_med:.3f}"))
    rows.append(("K samples", str(K)))
    nbsp = "\u00a0"
    table = "<br>".join(
        f"{name}{nbsp * max(1, 12 - len(name))}{val}"
        for name, val in rows)

    fig.update_scenes(xaxis_visible=False, yaxis_visible=False,
                      zaxis_visible=False, aspectmode="data")
    fig.update_layout(
        title=dict(text=title, xref="paper", yref="paper",
                   x=0.012, xanchor="left", y=0.995, yanchor="top"),
        margin=dict(l=0, r=0, t=130, b=175),
        paper_bgcolor="white", showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.22,
                    x=0.5, xanchor="center"),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=True,
            active=list(groups).index(default),
            x=0.01, xanchor="left", y=1.04, yanchor="bottom",
            bgcolor="white", bordercolor="#bbb", font=dict(size=12),
            buttons=buttons)],
        annotations=[dict(
            text=table, xref="paper", yref="paper",
            x=0.012, y=0.93, xanchor="left", yanchor="top",
            showarrow=False, align="left",
            font=dict(size=11, family="monospace"),
            bgcolor="rgba(255,255,255,0.92)", bordercolor="#bbb",
            borderwidth=1, borderpad=5)])
    return fig


_POST_SCRIPT = """
var gd = document.querySelector('.plotly-graph-div');
if (gd) {
  Plotly.relayout(gd, {'updatemenus[0].x': 0.01});
}
"""


def write_protein_html(path, coords, true, valid, *, lddt=None, rmsf=None,
                       medoid=0, title="") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = protein_figure(coords, true, valid, lddt=lddt, rmsf=rmsf,
                         medoid=medoid, title=title)
    fig.write_html(path, include_plotlyjs=True, full_html=True,
                   post_script=_POST_SCRIPT)
    return path


def _preferred_score(
    scores: Mapping[str, np.ndarray], base_key: str
) -> np.ndarray:
    """Return unbiased scores when finite, otherwise the plug-in scores."""
    unbiased_key = f"{base_key}_unbiased"
    if unbiased_key in scores:
        values = np.asarray(scores[unbiased_key], dtype=np.float64)
        if np.isfinite(values).any():
            return values
    return np.asarray(scores[base_key], dtype=np.float64)


def _finite_max(values: np.ndarray) -> float:
    """Return the largest finite value, or a tiny floor when none exist."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.max()) if finite.size else 1e-10


def uncertainty_figure(xyz, indices, scores: Mapping[str, np.ndarray],
                       *, title: str = ""):
    """Build a Plotly figure of local and pairwise uncertainty panels."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    xyz = np.asarray(xyz, dtype=np.float64)
    indices = np.asarray(indices)
    local_within = _preferred_score(scores, "local_within")
    local_between = _preferred_score(scores, "local_between")
    within = _preferred_score(scores, "within")
    between = _preferred_score(scores, "between")
    local_max = max(_finite_max(local_within), _finite_max(local_between),
                    1e-10)
    pair_max = max(_finite_max(within), _finite_max(between), 1e-10)
    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[
            [{"type": "scene"}, {"type": "scene"}],
            [{"type": "heatmap"}, {"type": "heatmap"}],
        ],
        subplot_titles=(
            "Local aleatoric (within) variance",
            "Local epistemic (between) variance",
            "Pairwise aleatoric (within) variance",
            "Pairwise epistemic (between) variance",
        ),
    )
    if len(xyz) != len(indices):
        raise ValueError(
            f"xyz length {len(xyz)} does not match indices length "
            f"{len(indices)}"
        )
    if len(indices):
        positions = np.arange(len(indices))
        segments = np.split(
            positions, np.flatnonzero(np.diff(indices) > 1) + 1
        )
    else:
        segments = []
    colorscale = "Magma"
    for col, values, label in (
        (1, local_within, "local within"),
        (2, local_between, "local between"),
    ):
        for run in segments:
            pts = xyz[run]
            fig.add_trace(
                go.Scatter3d(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2],
                    mode="lines",
                    line=dict(color="lightgray", width=3),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=col,
            )
        finite = np.isfinite(values)
        fig.add_trace(
            go.Scatter3d(
                x=xyz[finite, 0],
                y=xyz[finite, 1],
                z=xyz[finite, 2],
                mode="markers",
                marker=dict(
                    size=5,
                    color=values[finite],
                    colorscale=colorscale,
                    cmin=0.0,
                    cmax=local_max,
                    showscale=True,
                    colorbar=dict(
                        title=dict(text="Local variance (\u00c5\u00b2)",
                                   side="top"),
                        thickness=12,
                    ),
                ),
                text=[str(int(i)) for i in indices[finite]],
                hovertemplate=(
                    f"{label}<br>residue %{{text}}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=col,
        )
    for col, matrix, label in (
        (1, within, "within"),
        (2, between, "between"),
    ):
        fig.add_trace(
            go.Heatmap(
                z=matrix,
                x=indices,
                y=indices,
                colorscale=colorscale,
                zmin=0.0,
                zmax=pair_max,
                colorbar=dict(
                    title=dict(text="Pair variance (\u00c5\u00b2)",
                               side="top"),
                    thickness=12,
                ),
                hovertemplate=(
                    f"{label} pair<br>i=%{{x}}, j=%{{y}}"
                    "<br>variance=%{z:.4f}<extra></extra>"
                ),
            ),
            row=2,
            col=col,
        )
    fig.update_scenes(
        xaxis_visible=False,
        yaxis_visible=False,
        zaxis_visible=False,
        aspectmode="data",
    )
    for col in (1, 2):
        fig.update_xaxes(title_text="Residue index", row=2, col=col)
        fig.update_yaxes(title_text="Residue index", row=2, col=col)
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=900,
        paper_bgcolor="white",
    )
    return fig


def write_uncertainty_html(path, xyz, indices, scores: Mapping[str, np.ndarray],
                           *, title: str = "") -> Path:
    """Write an interactive Plotly uncertainty report to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = uncertainty_figure(xyz, indices, scores, title=title)
    fig.write_html(path, include_plotlyjs=True, full_html=True)
    return path


def write_samples(npz_path, output_dir, *, max_proteins=5) -> List[Path]:
    npz_path = Path(npz_path)
    if npz_path.is_dir():
        npz_path = npz_path / "samples.npz"
    z = np.load(npz_path, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]
    chains = [str(x) for x in z["chains"]]
    lengths = z["lengths"]
    coords, true, valid = z["coords"], z["true"], z["valid"]
    medoid = z["medoid"] if "medoid" in z else np.zeros(len(ids), np.int32)
    lddt = z["lddt"] if "lddt" in z else None
    rmsf = z["rmsf"] if "rmsf" in z else None
    idxs = select_indices(len(ids), max_proteins)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for i in idxs:
        L = int(lengths[i])
        stem = Path(ids[i]).stem
        path = out_dir / f"{i:03d}_{stem}_{chains[i]}.html"
        write_protein_html(
            path, coords[i, :, :L], true[i, :L], valid[i, :L],
            lddt=None if lddt is None else lddt[i, :, :L],
            rmsf=None if rmsf is None else rmsf[i, :L],
            medoid=int(medoid[i]),
            title=f"{ids[i]} chain {chains[i]}  L={L}")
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
