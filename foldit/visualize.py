"""Interactive 3D HTML reports, structure viewers, and uncertainty pages."""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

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


_PAGE_CSS = """
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 32px 64px; background: #f6f7f9;
  color: #1c2430; font: 14px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; }
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 26px 0 10px; }
.sub { color: #5b6675; margin: 0 0 18px; }
.kpi-grid { display: flex; flex-wrap: wrap; gap: 12px; margin: 12px 0 6px; }
.kpi { background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
  padding: 10px 14px; min-width: 136px; }
.kpi .label { font-size: 11px; text-transform: uppercase;
  letter-spacing: .04em; color: #6b7684; }
.kpi .value { font-size: 20px; font-weight: 600; }
.kpi .hint { font-size: 11px; color: #8b95a3; }
.card { background: #fff; border: 1px solid #e2e6ec; border-radius: 10px;
  padding: 16px 18px; margin: 14px 0; overflow-x: auto; }
.card h3 { margin: 0 0 10px; font-size: 15px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 5px 10px; border-bottom: 1px solid #eceff3; }
th { text-align: left; background: #f2f4f7; font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr:nth-child(even) td { background: #fafbfc; }
.note { color: #6b7684; font-size: 12px; margin-top: 8px; }
a { color: #1b5fbe; }
.back { margin-bottom: 12px; display: inline-block; }
.fig { margin: 8px 0; }
"""


def resolve_plotlyjs(
    output_dir: Path, mode: str = "directory", *, depth: int = 0
) -> str | bool:
    """Prepare offline Plotly JS for a report directory.

    ``mode="directory"`` writes ``plotly.min.js`` once into ``output_dir`` and
    returns the relative reference (``plotly.min.js`` for ``depth=0``,
    ``../plotly.min.js`` for ``depth=1``).  ``"cdn"`` returns ``"cdn"`` and
    ``"inline"`` returns ``True``.
    """
    if mode == "inline":
        return True
    if mode == "cdn":
        return "cdn"
    if mode != "directory":
        raise ValueError(f"Unknown plotly_js mode: {mode!r}")
    from plotly.offline import get_plotlyjs

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    js_path = target / "plotly.min.js"
    if not js_path.exists():
        js_path.write_text(get_plotlyjs(), encoding="utf-8")
    return "/".join([".."] * int(depth) + ["plotly.min.js"])


def _is_numeric_cell(value: str) -> bool:
    text = value.strip().replace(",", "").replace("±", "").replace("%", "")
    parts = text.split()
    if not parts:
        return False
    for part in parts:
        try:
            float(part)
        except ValueError:
            return False
    return True


def render_summary_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    note: str = "",
    raw_html: bool = False,
) -> str:
    """Render a titled, zebra-striped HTML table with right-aligned numbers."""
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body: List[str] = []
    for row in rows:
        cells = []
        for cell in row:
            text = str(cell)
            if raw_html:
                cells.append(f'<td class="num">{text}</td>'
                             if _is_numeric_cell(text) else f"<td>{text}</td>")
            else:
                escaped = html.escape(text)
                cells.append(
                    f'<td class="num">{escaped}</td>'
                    if _is_numeric_cell(text) else f"<td>{escaped}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    note_html = f'<div class="note">{note}</div>' if note else ""
    title_html = f"<h3>{html.escape(title)}</h3>" if title else ""
    return (
        f'<div class="card">{title_html}'
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
        f"{note_html}</div>"
    )


def render_html_page(
    title: str,
    subtitle: str,
    kpis: Sequence[tuple[str, str, str]],
    sections: Sequence[str],
    *,
    plotly_js_src: str | bool | None = None,
    back_link: tuple[str, str] | None = None,
) -> str:
    """Assemble a standalone report page from KPI cards and HTML sections."""
    kpi_html = "".join(
        "<div class=\"kpi\">"
        f'<div class="label">{html.escape(str(label))}</div>'
        f'<div class="value">{html.escape(str(value))}</div>'
        + (
            f'<div class="hint">{html.escape(str(hint))}</div>'
            if hint else ""
        )
        + "</div>"
        for label, value, hint in kpis
    )
    if plotly_js_src is True:
        from plotly.offline import get_plotlyjs

        js_tag = f"<script>{get_plotlyjs()}</script>"
    elif isinstance(plotly_js_src, str):
        js_tag = f'<script src="{html.escape(plotly_js_src)}"></script>'
    else:
        js_tag = ""
    back_html = ""
    if back_link:
        href, label = back_link
        text = label or "Back"
        back_html = (
            f'<a class="back" href="{html.escape(str(href))}">'
            f"&larr; {html.escape(str(text))}</a>"
        )
    body = "\n".join(sections)
    kpi_block = (
        f'<div class="kpi-grid">{kpi_html}</div>' if kpi_html else ""
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, '
        'initial-scale=1">'
        f"<title>{html.escape(title)}</title>"
        f"<style>{_PAGE_CSS}</style>{js_tag}</head><body>"
        f"{back_html}<h1>{html.escape(title)}</h1>"
        f'<p class="sub">{subtitle}</p>'
        f"{kpi_block}{body}</body></html>"
    )


def _figure_html(fig) -> str:
    return fig.to_html(
        include_plotlyjs=False,
        full_html=False,
        config={"displaylogo": False},
    )


def _fmt(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


def protein_figure(coords, true=None, valid=None, *, lddt=None,
                   lddt_hard=None, rmsf=None, medoid=0, title=""):
    """Build Plotly 3D panels; supports ground-truth-free mode.

    With ``true`` the figure shows ground truth vs prediction and metric
    toggles (Plain, Hard/Smooth lDDT, Cα error, Ensemble RMSF).  Without
    ``true`` every sample is aligned onto ``coords[medoid]`` and only the
    Plain and Ensemble RMSF modes are offered.
    """
    from plotly.colors import qualitative
    from plotly.subplots import make_subplots

    coords = np.asarray(coords, dtype=np.float32)
    valid = (
        np.asarray(valid) > 0 if valid is not None
        else np.ones(coords.shape[1], dtype=bool)
    )
    K = coords.shape[0]
    medoid = int(np.clip(medoid, 0, K - 1))
    true_arr = None
    if true is not None:
        candidate = np.asarray(true, dtype=np.float32)
        if candidate.shape == (coords.shape[1], 3):
            t_values = candidate[valid]
            if t_values.size and np.isfinite(t_values).all():
                true_arr = candidate
    has_gt = true_arr is not None

    aligned = np.zeros_like(coords)
    tms = None
    if has_gt:
        t_valid = true_arr[valid]
        tms = np.zeros(K, dtype=np.float32)
        for k in range(K):
            aligned[k, valid] = kabsch_align(t_valid, coords[k, valid])
            tms[k] = calculate_tm_score(aligned[k, valid], t_valid)
        true_m = np.where(
            valid[:, None], true_arr, 0.0).astype(np.float32)
    else:
        reference = coords[medoid][valid]
        for k in range(K):
            aligned[k, valid] = kabsch_align(reference, coords[k, valid])
        true_m = None

    if has_gt:
        panels = ["Ground truth vs prediction"]
    else:
        panels = ["Prediction (medoid)"]
    if K > 1:
        panels.append(f"Ensemble ({K} samples)")
    fig = make_subplots(rows=1, cols=len(panels),
                        specs=[[{"type": "scene"}] * len(panels)],
                        subplot_titles=panels, horizontal_spacing=0.03)

    cbar_x = 0.24 if K > 1 else 0.5
    if has_gt:
        _add_chain(fig, true_m, valid, 1, name="Ground truth",
                   color="lightgray", width=3, marker_size=3)

    pred = aligned[medoid]
    groups = {}
    groups["plain"] = _add_chain(
        fig, pred, valid, 1, name="prediction", color="#1f77b4",
        width=3, marker_size=4, show_legend=False)

    def bad_size(badness):
        return 4.0 + 18.0 * np.clip(badness, 0.0, 1.0)

    lddt_used = None
    lddt_label = None
    if has_gt and lddt_hard is not None:
        lddt_used = np.asarray(lddt_hard, dtype=np.float32)
        lddt_label = "Hard lDDT"
    elif has_gt and lddt is not None:
        lddt_used = np.asarray(lddt, dtype=np.float32)
        lddt_label = "Smooth lDDT"
    if lddt_used is not None:
        vals = np.where(valid, lddt_used[medoid], 0.0)
        badness = 1.0 - np.clip(vals, 0.0, 1.0)
        groups["lddt"] = _add_chain(
            fig, pred, valid, 1, name="lddt", color="#555555", width=2.5,
            values=vals, value_sizes=bad_size(badness),
            colorscale="RdYlBu", value_range=(0.0, 1.0),
            cbar_title=(
                f"per-residue {lddt_label}-Cα vs truth (blue=good)"),
            cbar_x=cbar_x, show_legend=False)
    if has_gt and lddt is not None and lddt_hard is not None:
        smooth = np.asarray(lddt, dtype=np.float32)
        vals = np.where(valid, smooth[medoid], 0.0)
        badness = 1.0 - np.clip(vals, 0.0, 1.0)
        groups["lddt_smooth"] = _add_chain(
            fig, pred, valid, 1, name="lddt_smooth", color="#555555",
            width=2.5, values=vals, value_sizes=bad_size(badness),
            colorscale="RdYlBu", value_range=(0.0, 1.0),
            cbar_title="per-residue Smooth lDDT-Cα vs truth (blue=good)",
            cbar_x=cbar_x, show_legend=False)

    if has_gt:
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
        if has_gt:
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

    labels = {"plain": "Plain"}
    if "lddt" in groups:
        labels["lddt"] = f"{lddt_label} (accuracy)"
    if "lddt_smooth" in groups:
        labels["lddt_smooth"] = "Smooth lDDT (accuracy)"
    if "error" in groups:
        labels["error"] = "Cα error (Å)"
    if "rmsf" in groups:
        labels["rmsf"] = "Ensemble RMSF (Å)"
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

    rows = []
    if has_gt:
        rmsd = rmsd_after_alignment(aligned[medoid, valid], true_arr[valid])
        rows += [("TM mean", f"{tms.mean():.3f}"),
                 ("TM medoid", f"{tms[medoid]:.3f}"),
                 ("TM oracle", f"{tms.max():.3f}"),
                 ("RMSD (Å)", f"{rmsd:.2f}")]
    if lddt_used is not None and valid.any():
        lddt_med = float(
            lddt_used[medoid][valid].mean())
        rows.append((lddt_label or "lDDT", f"{lddt_med:.3f}"))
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


_PROTEIN_TABLE_ORDER = (
    ("Protein ID", "id", None),
    ("Chain", "chain", None),
    ("Valid Length", "length", None),
    ("K", "K", None),
    ("Medoid Index", "medoid", None),
    ("TM Mean (SO(3))", "tm_mean", 3),
    ("TM Medoid (SO(3))", "tm_medoid", 3),
    ("TM Oracle (SO(3))", "tm_oracle", 3),
    ("TM Mirror-Inv (O(3))", "tm_mirror_inv_mean", 3),
    ("Hard lDDT-Cα (medoid)", "lddt_ca_hard_medoid", 4),
    ("Hard lDDT-Cα (mean)", "lddt_ca_hard_mean", 4),
    ("Smooth lDDT-Cα (medoid, sigmoid)", "lddt_ca_smooth_medoid", 4),
    ("RMSD Medoid (Å)", "rmsd_medoid_angstrom", 3),
    ("GDT-TS", "gdt_ts", 3),
    ("Bond Length Error (Å)", "bond_len_err_angstrom", 4),
    ("Steric Clash Excess (Å/res)", "clash_excess_per_res_angstrom", 4),
    ("Chirality Right (%)", "chirality_right_pct", 2),
    ("Mirror Flip (%)", "mirror_flip_pct", 2),
    ("Mean Cα RMSF (Å)", "rmsf_mean_angstrom", 4),
    ("Mean Pairwise Dist σ (Å)", "pairwise_dist_std_mean_angstrom", 4),
    ("Checkpoint", "checkpoint", None),
)


def _protein_metric_rows(
    metrics: Mapping[str, Any] | None,
    computed: Mapping[str, Any] | None,
) -> List[tuple[str, str]]:
    source: dict[str, Any] = dict(computed or {})
    if metrics:
        for key, value in metrics.items():
            if value is not None:
                source[key] = value
    rows: List[tuple[str, str]] = []
    for label, key, digits in _PROTEIN_TABLE_ORDER:
        if key not in source:
            continue
        value = source[key]
        text = str(value) if digits is None else _fmt(value, digits)
        rows.append((label, text))
    return rows


def write_protein_html(
    path,
    coords,
    true=None,
    valid=None,
    *,
    lddt=None,
    lddt_hard=None,
    rmsf=None,
    medoid=0,
    title="",
    metrics=None,
    plotly_js="directory",
    js_dir=None,
    js_depth=0,
    back_link=None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = protein_figure(coords, true, valid, lddt=lddt, lddt_hard=lddt_hard,
                         rmsf=rmsf, medoid=medoid, title=title)
    js_root = Path(js_dir) if js_dir is not None else path.parent
    js_src = resolve_plotlyjs(js_root, plotly_js, depth=js_depth)
    coords_arr = np.asarray(coords, dtype=np.float32)
    valid_arr = (
        np.asarray(valid) > 0 if valid is not None
        else np.ones(coords_arr.shape[1], dtype=bool)
    )
    computed: dict[str, Any] = {
        "K": int(coords_arr.shape[0]),
        "medoid": int(medoid),
    }
    true_arr = None
    if true is not None:
        candidate = np.asarray(true, dtype=np.float32)
        if (
            candidate.shape == (coords_arr.shape[1], 3)
            and valid_arr.any()
            and np.isfinite(candidate[valid_arr]).all()
        ):
            true_arr = candidate
    if true_arr is not None:
        t_valid = true_arr[valid_arr]
        tms = np.array([
            calculate_tm_score(
                kabsch_align(t_valid, coords_arr[k, valid_arr]), t_valid)
            for k in range(coords_arr.shape[0])
        ])
        aligned_med = kabsch_align(
            t_valid, coords_arr[int(medoid), valid_arr])
        computed.update({
            "tm_mean": float(tms.mean()),
            "tm_medoid": float(tms[int(medoid)]),
            "tm_oracle": float(tms.max()),
            "rmsd_medoid_angstrom": rmsd_after_alignment(
                aligned_med, t_valid),
        })
    rows = _protein_metric_rows(metrics, computed)
    table = render_summary_table(
        "Protein summary", ["Metric", "Value"], rows,
        note=(
            "TM scores use proper-rotation Kabsch (SO(3)); TM Mirror-Inv is "
            "the O(3) mirror-invariant fold score. Hard lDDT-Cα uses hard "
            "thresholds 0.5/1/2/4 Å at 15 Å cutoff; Smooth lDDT-Cα is the "
            "sigmoid surrogate."),
    )
    sections = [f'<div class="card">{_figure_html(fig)}</div>', table]
    page = render_html_page(
        title or "Protein",
        subtitle=title or "",
        kpis=[],
        sections=sections,
        plotly_js_src=js_src,
        back_link=back_link,
    )
    path.write_text(page, encoding="utf-8")
    return path


_ESTIMATOR_LABEL = {"unbiased": "Unbiased", "plugin": "Plug-in"}


def _finite_max(values: Any) -> float:
    """Return the largest finite value, or a tiny floor when none exist."""
    if values is None:
        return 1e-10
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return float(finite.max()) if finite.size else 1e-10


def _resolve_estimator(scores: Mapping[str, np.ndarray],
                       estimator: str = "auto") -> str:
    """Resolve ``auto`` to unbiased when finite, else plug-in."""
    has_unbiased = False
    for key in (
        "local_within_unbiased",
        "local_between_unbiased",
        "within_unbiased",
        "between_unbiased",
        "local_total_unbiased",
        "total_unbiased",
    ):
        if key in scores:
            arr = np.asarray(scores[key], dtype=np.float64)
            if np.isfinite(arr).any():
                has_unbiased = True
                break
    if estimator == "auto":
        return "unbiased" if has_unbiased else "plugin"
    if estimator not in ("unbiased", "plugin"):
        raise ValueError(f"Unknown estimator: {estimator!r}")
    if estimator == "unbiased" and not has_unbiased:
        return "plugin"
    return estimator


def _score_fields(scores: Mapping[str, np.ndarray],
                  resolved: str) -> dict[str, Any]:
    suffix = "_unbiased" if resolved == "unbiased" else ""
    fields: dict[str, Any] = {}
    for base in (
        "within",
        "between",
        "total",
        "local_within",
        "local_between",
        "local_total",
    ):
        key = f"{base}{suffix}"
        if key in scores:
            fields[base] = np.asarray(scores[key], dtype=np.float64)
        else:
            fields[base] = None
    if (
        fields["local_total"] is None
        and fields["local_within"] is not None
        and fields["local_between"] is not None
    ):
        fields["local_total"] = (
            fields["local_within"] + fields["local_between"])
    if (
        fields["total"] is None
        and fields["within"] is not None
        and fields["between"] is not None
    ):
        fields["total"] = fields["within"] + fields["between"]
    return fields


def uncertainty_figure(xyz, indices, scores: Mapping[str, np.ndarray],
                       *, title: str = "", estimator: str = "auto"):
    """Build a 3D/2D/1D uncertainty figure with explicit estimator labels."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    xyz = np.asarray(xyz, dtype=np.float64)
    indices = np.asarray(indices)
    if len(xyz) != len(indices):
        raise ValueError(
            f"xyz length {len(xyz)} does not match indices length "
            f"{len(indices)}"
        )
    resolved = _resolve_estimator(scores, estimator)
    label = _ESTIMATOR_LABEL[resolved]
    fields = _score_fields(scores, resolved)
    local_within = fields["local_within"]
    local_between = fields["local_between"]
    local_total = fields["local_total"]
    within = fields["within"]
    between = fields["between"]
    local_max = max(
        _finite_max(local_within), _finite_max(local_between), 1e-10)
    pair_max = max(_finite_max(within), _finite_max(between), 1e-10)
    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[
            [{"type": "scene"}, {"type": "scene"}],
            [{"type": "heatmap"}, {"type": "heatmap"}],
            [{"type": "xy", "colspan": 2}, None],
        ],
        subplot_titles=(
            f"Local Aleatoric Var — {label} (Å²)",
            f"Local Epistemic Var — {label} (Å²)",
            f"Pairwise Aleatoric Var — {label} (Å²)",
            f"Pairwise Epistemic Var — {label} (Å²)",
            f"Per-residue profile — {label}",
        ),
        row_heights=[0.42, 0.33, 0.25],
    )
    if len(indices):
        positions = np.arange(len(indices))
        segments = np.split(
            positions, np.flatnonzero(np.diff(indices) > 1) + 1
        )
    else:
        segments = []
    colorscale = "Magma"
    for col, values, trace_name in (
        (1, local_within, "local aleatoric"),
        (2, local_between, "local epistemic"),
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
        if values is None:
            continue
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
                        title=dict(
                            text=f"Local variance (Å²) — {label}",
                            side="top",
                        ),
                        thickness=12,
                    ),
                ),
                text=[str(int(i)) for i in indices[finite]],
                hovertemplate=(
                    f"{trace_name} ({label})<br>residue position "
                    "%{text}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=col,
        )
    for col, matrix, trace_name in (
        (1, within, "aleatoric"),
        (2, between, "epistemic"),
    ):
        if matrix is None:
            continue
        fig.add_trace(
            go.Heatmap(
                z=matrix,
                x=indices,
                y=indices,
                colorscale=colorscale,
                zmin=0.0,
                zmax=pair_max,
                colorbar=dict(
                    title=dict(
                        text=f"Pair variance (Å²) — {label}", side="top"),
                    thickness=12,
                ),
                hovertemplate=(
                    f"{trace_name} pair ({label})<br>i=%{{x}}, j=%{{y}}"
                    "<br>variance=%{z:.4f}<extra></extra>"
                ),
            ),
            row=2,
            col=col,
        )
    neighbor_count = scores.get("neighbor_count")
    neighbors = None
    if neighbor_count is not None:
        candidate = np.asarray(neighbor_count, dtype=np.float64)
        if candidate.shape == indices.shape:
            neighbors = candidate
    for values, trace_name in (
        (local_within, f"Local Aleatoric — {label}"),
        (local_between, f"Local Epistemic — {label}"),
        (local_total, f"Local Total — {label}"),
    ):
        if values is None:
            continue
        if neighbors is not None:
            hovertemplate = (
                f"{trace_name}<br>Residue Position %{{x}}"
                "<br>neighbours=%{customdata}"
                "<br>variance=%{y:.4f} Å²<extra></extra>"
            )
        else:
            hovertemplate = (
                f"{trace_name}<br>Residue Position %{{x}}"
                "<br>variance=%{y:.4f} Å²<extra></extra>"
            )
        trace = go.Scatter(
            x=indices,
            y=values,
            mode="lines+markers",
            name=trace_name,
            marker=dict(size=4),
            hovertemplate=hovertemplate,
        )
        if neighbors is not None:
            trace.customdata = neighbors
        fig.add_trace(trace, row=3, col=1)
    fig.update_scenes(
        xaxis_visible=False,
        yaxis_visible=False,
        zaxis_visible=False,
        aspectmode="data",
    )
    for col in (1, 2):
        fig.update_xaxes(
            title_text="Residue Position (0-indexed)", row=2, col=col)
        fig.update_yaxes(
            title_text="Residue Position (0-indexed)", row=2, col=col)
    fig.update_xaxes(
        title_text="Residue Position (0-indexed)", row=3, col=1)
    fig.update_yaxes(title_text="Variance (Å²)", row=3, col=1)
    fig.update_layout(
        title=dict(
            text=(
                f"{title} — {label} estimator" if title
                else f"Uncertainty — {label} estimator"
            ),
            x=0.5,
            xanchor="center",
        ),
        height=1150,
        paper_bgcolor="white",
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.06,
            x=0.5, xanchor="center"),
        margin=dict(l=40, r=30, t=90, b=60),
    )
    return fig


def _offdiag_mean(matrix: Any) -> float:
    if matrix is None:
        return float("nan")
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return float("nan")
    rows, cols = np.triu_indices(arr.shape[0], k=1)
    vals = arr[rows, cols]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def _nanmean_or_nan(values: Any) -> float:
    if values is None:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    vals = arr[np.isfinite(arr)]
    return float(vals.mean()) if vals.size else float("nan")


def _uncertainty_summary_rows(
    scores: Mapping[str, np.ndarray],
    resolved: str,
    *,
    metrics: Mapping[str, Any] | None = None,
    cutoff: float | None = None,
) -> List[tuple[str, str]]:
    rows: List[tuple[str, str]] = []
    info = dict(metrics or {})
    protein_id = info.get("id", info.get("file_id"))
    if protein_id is not None:
        rows.append(("Protein ID", str(protein_id)))
    if info.get("chain") is not None:
        rows.append(("Chain", str(info["chain"])))
    length = info.get("length")
    if length is not None:
        rows.append(("Valid Length", str(int(length))))
    cut = cutoff if cutoff is not None else scores.get("cutoff")
    if cut is not None:
        rows.append(("Cutoff (Å)", _fmt(cut, 1)))
    rows.append(("Active Estimator", _ESTIMATOR_LABEL[resolved]))

    entries = (
        ("Aleatoric Var (global, pairwise)", "within", _offdiag_mean),
        ("Epistemic Var (global, pairwise)", "between", _offdiag_mean),
        ("Total Var (global, pairwise)", "total", _offdiag_mean),
        ("Aleatoric Var (local)", "local_within", _nanmean_or_nan),
        ("Epistemic Var (local)", "local_between", _nanmean_or_nan),
        ("Total Var (local)", "local_total", _nanmean_or_nan),
    )
    for label, base, reducer in entries:
        plugin = reducer(scores.get(base))
        unbiased = reducer(scores.get(f"{base}_unbiased"))
        rows.append((f"{label} — Plug-in (Å²)", _fmt(plugin, 4)))
        rows.append((f"{label} — Unbiased (Å²)", _fmt(unbiased, 4)))

    fields = _score_fields(scores, resolved)
    global_total = _offdiag_mean(fields["total"])
    global_epistemic = _offdiag_mean(fields["between"])
    local_total = _nanmean_or_nan(fields["local_total"])
    active = _ESTIMATOR_LABEL[resolved]
    rows.append((
        f"Implied RMS Spread (global, {active}) (Å)",
        _fmt(
            np.sqrt(max(global_total, 0.0))
            if np.isfinite(global_total) else float("nan"),
            4,
        ),
    ))
    rows.append((
        f"Implied RMS Spread (local, {active}) (Å)",
        _fmt(
            np.sqrt(max(local_total, 0.0))
            if np.isfinite(local_total) else float("nan"),
            4,
        ),
    ))
    if np.isfinite(global_total) and global_total > 0:
        fraction = 100.0 * global_epistemic / global_total
    else:
        fraction = float("nan")
    rows.append((
        f"Epistemic Fraction (global, {active}) (%)", _fmt(fraction, 2)))
    counts = scores.get("neighbor_count")
    if counts is not None:
        arr = np.asarray(counts, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            rows.append((
                "Neighbor Count (min / median / max)",
                f"{int(arr.min())} / {int(np.median(arr))} / "
                f"{int(arr.max())}",
            ))
    if metrics:
        for label, key, digits in (
            ("TM Mean (SO(3))", "tm_mean", 4),
            ("TM Mirror-Inv (O(3))", "tm_mirror_inv_mean", 4),
            ("Hard lDDT-Cα (mean)", "lddt_ca_hard_mean", 4),
            ("Smooth lDDT-Cα (medoid)", "lddt_ca_smooth_medoid", 4),
            ("RMSD Medoid (Å)", "rmsd_medoid_angstrom", 3),
            ("Mean Cα RMSF (Å)", "rmsf_mean_angstrom", 4),
        ):
            if metrics.get(key) is not None:
                rows.append((label, _fmt(metrics[key], digits)))
    return rows


def write_uncertainty_html(
    path,
    xyz,
    indices,
    scores: Mapping[str, np.ndarray],
    *,
    title: str = "",
    estimator: str = "auto",
    metrics: Mapping[str, Any] | None = None,
    cutoff: float | None = None,
    plotly_js: str = "directory",
    js_dir=None,
    js_depth: int = 0,
    back_link=None,
) -> Path:
    """Write an interactive 3D/2D/1D uncertainty report page."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved = _resolve_estimator(scores, estimator)
    fig = uncertainty_figure(
        xyz, indices, scores, title=title, estimator=resolved)
    js_root = Path(js_dir) if js_dir is not None else path.parent
    js_src = resolve_plotlyjs(js_root, plotly_js, depth=js_depth)
    rows = _uncertainty_summary_rows(
        scores, resolved, metrics=metrics, cutoff=cutoff)
    table = render_summary_table(
        "Uncertainty summary", ["Metric", "Value"], rows,
        note=(
            "Plug-in and Unbiased (finite-K bias-corrected) estimators are "
            "reported side by side; the active estimator is "
            f"<b>{_ESTIMATOR_LABEL[resolved]}</b>. Variances are in Å²; "
            "global values are strict-upper-triangle means (self-pairs "
            "excluded)."),
    )
    sections = [f'<div class="card">{_figure_html(fig)}</div>', table]
    page = render_html_page(
        title or "Uncertainty",
        subtitle=title or "",
        kpis=[],
        sections=sections,
        plotly_js_src=js_src,
        back_link=back_link,
    )
    path.write_text(page, encoding="utf-8")
    return path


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


def _metric_value(record: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if key in record and record[key] is not None:
            try:
                value = float(record[key])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                return value
    return float("nan")


def _mean_text(values: Any, digits: int = 4) -> str:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        return "—"
    return f"{finite.mean():.{digits}f}"


def _histogram_figure(values, *, title: str, xaxis_title: str,
                      nbins: int = 30):
    import plotly.graph_objects as go

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    fig = go.Figure(go.Histogram(
        x=arr, nbinsx=nbins, marker_color="#2b6cb0"))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=290, margin=dict(l=55, r=15, t=45, b=45),
        paper_bgcolor="white", showlegend=False,
        xaxis_title=xaxis_title,
    )
    return fig


def _scatter_figure(x, y, *, title: str, xaxis_title: str,
                    yaxis_title: str, priority_mask=None,
                    priority_label: str = "flagged"):
    import plotly.graph_objects as go

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.isfinite(x) & np.isfinite(y)
    fig = go.Figure()
    if priority_mask is not None:
        pm = np.asarray(priority_mask, dtype=bool) & keep
        fig.add_trace(go.Scatter(
            x=x[keep & ~pm], y=y[keep & ~pm], mode="markers",
            name="proper-fold",
            marker=dict(size=6, color="#4a7fb5", opacity=0.75)))
        fig.add_trace(go.Scatter(
            x=x[pm], y=y[pm], mode="markers", name=priority_label,
            marker=dict(size=8, color="#c0392b", symbol="diamond")))
    else:
        fig.add_trace(go.Scatter(
            x=x[keep], y=y[keep], mode="markers", name="proteins",
            marker=dict(size=6, color="#4a7fb5", opacity=0.75)))
    fig.update_layout(
        title=dict(text=title, x=0.02, xanchor="left"),
        height=330, margin=dict(l=60, r=15, t=45, b=50),
        paper_bgcolor="white",
        xaxis_title=xaxis_title, yaxis_title=yaxis_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.0,
                    xanchor="right", x=1.0),
    )
    return fig


def write_evaluation_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    per_protein: Sequence[Mapping[str, Any]],
    links: Mapping[int, str] | None = None,
    title: str = "Evaluation Report",
    plotly_js: str = "directory",
) -> Path:
    """Write the single-model folding-quality report (KPIs, plots, table)."""
    from .schema import normalize_metrics

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    records = [normalize_metrics(record) for record in per_protein]
    n = len(records)
    tm = np.array([_metric_value(r, "tm_mean") for r in records])
    tm_mir = np.array([_metric_value(r, "tm_mirror_inv_mean")
                       for r in records])
    lddt_hard = np.array([_metric_value(r, "lddt_ca_hard_mean")
                          for r in records])
    lddt_smooth = np.array([_metric_value(
        r, "lddt_ca_smooth_medoid") for r in records])
    rmsd = np.array([_metric_value(r, "rmsd_medoid_angstrom")
                     for r in records])
    bond = np.array([_metric_value(r, "bond_len_err_angstrom")
                     for r in records])
    clash = np.array([_metric_value(
        r, "clash_excess_per_res_angstrom") for r in records])
    mirror = np.array([_metric_value(r, "mirror_flip_pct") for r in records])
    rmsf = np.array([_metric_value(r, "rmsf_mean_angstrom")
                     for r in records])
    lengths = np.array([_metric_value(r, "length") for r in records])
    kpis = [
        ("Proteins", str(n), str(summary.get("split", ""))),
        ("K samples", str(summary.get("K", "—")), "per protein"),
        ("TM Mean (SO(3))", _mean_text(tm), "mean over proteins"),
        ("Hard lDDT-Cα (mean)", _mean_text(lddt_hard),
         "hard 0.5/1/2/4 Å"),
        ("Smooth lDDT-Cα (medoid)", _mean_text(lddt_smooth),
         "sigmoid surrogate"),
        ("RMSD Medoid (Å)", _mean_text(rmsd, 3), "proper Kabsch"),
        ("Bond Length Error (Å)", _mean_text(bond), "|d − 3.80| mean"),
        ("Steric Clash Excess (Å/res)", _mean_text(clash),
         "Σ excess / L"),
        ("Mean Cα RMSF (Å)", _mean_text(rmsf), "within-model spread"),
        ("Mirror Flip (%)", _mean_text(mirror, 2), "mirror preferable"),
    ]
    figures = [
        _histogram_figure(
            tm, title="TM Mean (SO(3)) distribution",
            xaxis_title="TM Mean (SO(3))"),
        _histogram_figure(
            lddt_hard, title="Hard lDDT-Cα (mean) distribution",
            xaxis_title="Hard lDDT-Cα"),
        _histogram_figure(
            rmsd, title="RMSD Medoid (Å) distribution",
            xaxis_title="RMSD (Å)"),
        _histogram_figure(
            bond, title="Bond Length Error (Å) distribution",
            xaxis_title="Bond length error (Å)"),
        _scatter_figure(
            lengths, tm, title="TM Mean (SO(3)) vs length",
            xaxis_title="Valid length (residues)",
            yaxis_title="TM Mean (SO(3))"),
        _scatter_figure(
            rmsf, tm, title="TM Mean (SO(3)) vs Mean Cα RMSF (Å)",
            xaxis_title="Mean Cα RMSF (Å)",
            yaxis_title="TM Mean (SO(3))"),
        _scatter_figure(
            tm, tm_mir,
            title="TM Mean (SO(3)) vs TM Mirror-Inv (O(3))",
            xaxis_title="TM Mean (SO(3))",
            yaxis_title="TM Mirror-Inv (O(3))",
            priority_mask=tm_mir > tm + 1e-9,
            priority_label="mirror-inv > SO(3) (flip)"),
    ]
    figure_html = "".join(
        f'<div class="card fig">{_figure_html(fig)}</div>' for fig in figures)
    headers = [
        "#", "Protein ID", "Chain", "Length", "TM Mean", "TM Medoid",
        "TM Oracle", "TM Mirror-Inv", "Hard lDDT-Cα", "Smooth lDDT-Cα",
        "RMSD (Å)", "Bond Err (Å)", "Clash (Å/res)", "Chirality (%)",
        "Mirror Flip (%)", "RMSF (Å)",
    ]
    rows = []
    for i, r in enumerate(records):
        ident = str(r.get("id", ""))
        href = (links or {}).get(i) or (links or {}).get(str(i))
        if href:
            ident_cell = (
                f'<a href="{html.escape(str(href))}">'
                f"{html.escape(ident)}</a>")
        else:
            ident_cell = html.escape(ident)
        rows.append([
            str(i), ident_cell, html.escape(str(r.get("chain", ""))),
            _fmt(r.get("length"), 0),
            _fmt(r.get("tm_mean"), 3),
            _fmt(r.get("tm_medoid"), 3),
            _fmt(r.get("tm_oracle"), 3),
            _fmt(r.get("tm_mirror_inv_mean"), 3),
            _fmt(r.get("lddt_ca_hard_mean"), 4),
            _fmt(r.get("lddt_ca_smooth_medoid"), 4),
            _fmt(r.get("rmsd_medoid_angstrom"), 3),
            _fmt(r.get("bond_len_err_angstrom"), 4),
            _fmt(r.get("clash_excess_per_res_angstrom"), 4),
            _fmt(r.get("chirality_right_pct"), 2),
            _fmt(r.get("mirror_flip_pct"), 2),
            _fmt(r.get("rmsf_mean_angstrom"), 4),
        ])
    table_html = render_summary_table(
        "Per-protein metrics", headers, rows, raw_html=True,
        note=(
            "TM scores use proper-rotation Kabsch (SO(3)); TM Mirror-Inv "
            "is the O(3) mirror-invariant score. Hard lDDT-Cα is the "
            "canonical hard-threshold score; Smooth lDDT-Cα is the sigmoid "
            "surrogate used during training."))
    meta_keys = (
        ("Checkpoint", "checkpoint"), ("Split", "split"),
        ("Sampler", "sampler"), ("Tau", "tau"),
        ("Sample steps", "steps"), ("K", "K"),
        ("Seed", "seed"), ("Proteins", "n_proteins"),
        ("Seconds / protein", "seconds_per_protein"),
    )
    meta_rows = [
        [label, html.escape(str(summary[key]))]
        for label, key in meta_keys if key in summary
    ]
    meta_html = render_summary_table(
        "Run metadata", ["Field", "Value"], meta_rows, raw_html=True)
    subtitle = (
        f"split={summary.get('split', '—')} · sampler="
        f"{summary.get('sampler', '—')} · tau={summary.get('tau', '—')} · "
        f"K={summary.get('K', '—')} · "
        f"checkpoint={html.escape(str(summary.get('checkpoint', '—')))}"
    )
    page = render_html_page(
        title, subtitle, kpis,
        [meta_html, figure_html, table_html], plotly_js_src=js_src)
    path = out_dir / "evaluation_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def write_ensemble_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    per_protein: Sequence[Mapping[str, Any]],
    links: Mapping[int, str] | None = None,
    title: str = "Ensemble UQ Report",
    plotly_js: str = "directory",
) -> Path:
    """Write the ground-truth-optional ensemble UQ report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    records = list(per_protein)
    aggregates = summary.get("aggregates", {}) or {}

    def agg_text(key: str, digits: int = 4) -> str:
        item = aggregates.get(key) or {}
        mean = item.get("mean")
        std = item.get("std")
        if mean is None:
            return "—"
        if std is None or not np.isfinite(std):
            return _fmt(mean, digits)
        return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"

    kpis = [
        ("M members", str(summary.get("M", "—")), "ensemble models"),
        ("K samples", str(summary.get("K", "—")), "per member"),
        ("N proteins", str(summary.get("N", len(records))),
         str(summary.get("split", ""))),
        ("Cutoff (Å)", _fmt(summary.get("cutoff"), 1),
         f"sampler={summary.get('sampler', '—')}"),
        ("Aleatoric Var — Unbiased (Å²)",
         agg_text("aleatoric_global_unbiased"), "global off-diag mean"),
        ("Epistemic Var — Unbiased (Å²)",
         agg_text("epistemic_global_unbiased"), "global off-diag mean"),
        ("Total Var — Unbiased (Å²)",
         agg_text("total_global_unbiased"), "global off-diag mean"),
        ("Epistemic Share — Unbiased (%)",
         agg_text("epistemic_fraction_global_unbiased_pct", 2),
         "epistemic / total"),
        ("Aleatoric Var — Plug-in (Å²)",
         agg_text("aleatoric_global_plugin"), "global off-diag mean"),
        ("Epistemic Var — Plug-in (Å²)",
         agg_text("epistemic_global_plugin"), "global off-diag mean"),
    ]
    consensus = summary.get("consensus") or None
    if consensus:
        kpis.append((
            "Ens TM Medoid (SO(3))",
            _fmt(consensus.get("ensemble_medoid_tm_mean"), 4),
            f"single member {_fmt(consensus.get('member_tm_mean'), 4)}",
        ))
    ale_glob = np.array([_metric_value(
        r, "aleatoric_global_unbiased") for r in records])
    epi_glob = np.array([_metric_value(
        r, "epistemic_global_unbiased") for r in records])
    ale_loc = np.array([_metric_value(
        r, "aleatoric_local_unbiased") for r in records])
    epi_loc = np.array([_metric_value(
        r, "epistemic_local_unbiased") for r in records])
    share = np.array([_metric_value(
        r, "epistemic_fraction_global_unbiased_pct") for r in records])
    figures = [
        _scatter_figure(
            ale_glob, epi_glob,
            title="Global Aleatoric Var — Unbiased vs Epistemic Var — "
                  "Unbiased (Å²)",
            xaxis_title="Global Aleatoric Var — Unbiased (Å²)",
            yaxis_title="Global Epistemic Var — Unbiased (Å²)"),
        _scatter_figure(
            ale_loc, epi_loc,
            title="Local Aleatoric Var — Unbiased vs Epistemic Var — "
                  "Unbiased (Å²)",
            xaxis_title="Local Aleatoric Var — Unbiased (Å²)",
            yaxis_title="Local Epistemic Var — Unbiased (Å²)"),
        _histogram_figure(
            share,
            title="Epistemic Share — Unbiased (%) distribution",
            xaxis_title="Epistemic share (%) "),
    ]
    figure_html = "".join(
        f'<div class="card fig">{_figure_html(fig)}</div>' for fig in figures)

    sections: List[str] = []
    members = summary.get("members") or []
    if members:
        member_headers = [
            "Member", "Seed", "Step", "TM Mean", "TM Medoid",
            "TM Oracle", "TM Mirror-Inv", "Hard lDDT-Cα",
            "Smooth lDDT-Cα", "RMSD (Å)", "Bond Err (Å)",
            "Clash (Å/res)", "Chirality (%)", "Mirror Flip (%)",
        ]
        member_rows = []
        for member in members:
            member_rows.append([
                html.escape(str(member.get("name", member.get("dir", "")))),
                str(member.get("seed", "—")),
                str(member.get("step", "—")),
                _fmt(member.get("tm_mean"), 4),
                _fmt(member.get("tm_medoid"), 4),
                _fmt(member.get("tm_oracle"), 4),
                _fmt(member.get("tm_mirror_inv_mean"), 4),
                _fmt(member.get("lddt_ca_hard_mean"), 4),
                _fmt(member.get("lddt_ca_smooth_medoid"), 4),
                _fmt(member.get("rmsd_medoid_angstrom"), 3),
                _fmt(member.get("bond_len_err_angstrom"), 4),
                _fmt(member.get("clash_excess_per_res_angstrom"), 4),
                _fmt(member.get("chirality_right_pct"), 2),
                _fmt(member.get("mirror_flip_pct"), 2),
            ])
        sections.append(render_summary_table(
            "Member-by-member summary", member_headers, member_rows,
            raw_html=True,
            note="Per-member metrics read from each member's summary.json."))
    if consensus:
        cons_rows = []
        for label, member_key, ens_key in (
            ("TM Mean (SO(3))", "member_tm_mean",
             "ensemble_medoid_tm_mean"),
            ("TM Medoid (SO(3))", "member_tm_medoid_mean",
             "ensemble_medoid_tm_mean"),
            ("TM Mirror-Inv (O(3))", "member_tm_mirror_inv_mean",
             "ensemble_medoid_tm_mirror_inv_mean"),
            ("Hard lDDT-Cα (mean)", "member_lddt_ca_hard_mean",
             "ensemble_medoid_lddt_ca_hard_mean"),
        ):
            if member_key in consensus or ens_key in consensus:
                cons_rows.append([
                    label,
                    _fmt(consensus.get(member_key), 4),
                    _fmt(consensus.get(ens_key), 4),
                ])
        if cons_rows:
            sections.append(render_summary_table(
                "Single member vs ensemble consensus",
                ["Metric", "Single member mean", "Ensemble medoid"],
                cons_rows, raw_html=True))
    sections.append(figure_html)

    headers = [
        "#", "Protein ID", "Chain", "Length",
        "Aleatoric Global — Unbiased (Å²)",
        "Epistemic Global — Unbiased (Å²)",
        "Total Global — Unbiased (Å²)",
        "Epistemic Share — Unbiased (%)",
        "Aleatoric Local — Unbiased (Å²)",
        "Epistemic Local — Unbiased (Å²)",
        "Total Local — Unbiased (Å²)",
        "Epistemic Local — Plug-in (Å²)",
    ]
    if any("tm_mean" in r for r in records):
        headers += ["TM Mean", "Hard lDDT-Cα"]
    rows = []
    for i, r in enumerate(records):
        ident = str(r.get("id", r.get("file_id", "")))
        href = (links or {}).get(i) or (links or {}).get(str(i))
        if href:
            ident_cell = (
                f'<a href="{html.escape(str(href))}">'
                f"{html.escape(ident)}</a>")
        else:
            ident_cell = html.escape(ident)
        row = [
            str(i), ident_cell, html.escape(str(r.get("chain", ""))),
            _fmt(r.get("length"), 0),
            _fmt(r.get("aleatoric_global_unbiased"), 4),
            _fmt(r.get("epistemic_global_unbiased"), 4),
            _fmt(r.get("total_global_unbiased"), 4),
            _fmt(r.get("epistemic_fraction_global_unbiased_pct"), 2),
            _fmt(r.get("aleatoric_local_unbiased"), 4),
            _fmt(r.get("epistemic_local_unbiased"), 4),
            _fmt(r.get("total_local_unbiased"), 4),
            _fmt(r.get("epistemic_local_plugin"), 4),
        ]
        if any("tm_mean" in rec for rec in records):
            row += [_fmt(r.get("tm_mean"), 3),
                    _fmt(r.get("lddt_ca_hard_mean"), 4)]
        rows.append(row)
    sections.append(render_summary_table(
        "Per-protein uncertainty decomposition (174 proteins)",
        headers, rows, raw_html=True,
        note=(
            "Unbiased (finite-K bias-corrected) values are shown for every "
            "column; the final plug-in column is shown for comparison. "
            "Global variances are strict-upper-triangle means (self-pairs "
            "excluded) in Å²; local variances are per-residue neighbourhood "
            "means in Å².")))
    subtitle = (
        f"M={summary.get('M', '—')} · K={summary.get('K', '—')} · "
        f"N={summary.get('N', len(records))} · "
        f"sampler={summary.get('sampler', '—')} · "
        f"tau={summary.get('tau', '—')} · "
        f"eta={summary.get('eta', '—')} · steps={summary.get('steps', '—')} "
        f"· cutoff={summary.get('cutoff', '—')} Å · active estimator "
        f"default = Unbiased"
    )
    page = render_html_page(
        title, subtitle, kpis, sections, plotly_js_src=js_src)
    path = out_dir / "ensemble_report.html"
    path.write_text(page, encoding="utf-8")
    return path


def _corr_rows(pairs: Mapping[str, Any], predictors: Sequence[str],
               errors: Sequence[str]) -> List[List[str]]:
    rows: List[List[str]] = []
    for predictor in predictors:
        block = pairs.get(predictor) or {}
        for error in errors:
            item = block.get(error)
            if not item:
                continue
            sp_ci = item.get("spearman_ci") or [float("nan")] * 2
            pr_ci = item.get("pearson_ci") or [float("nan")] * 2
            rows.append([
                predictor, error,
                f"{_fmt(item.get('spearman'), 4)} "
                f"[{_fmt(sp_ci[0], 4)}, {_fmt(sp_ci[1], 4)}]",
                f"{_fmt(item.get('pearson'), 4)} "
                f"[{_fmt(pr_ci[0], 4)}, {_fmt(pr_ci[1], 4)}]",
            ])
    return rows


def _within_rows(within: Mapping[str, Any], predictors: Sequence[str],
                 errors: Sequence[str]) -> List[List[str]]:
    rows: List[List[str]] = []
    for predictor in predictors:
        block = within.get(predictor) or {}
        for error in errors:
            item = block.get(error)
            if not item:
                continue
            iqr = item.get("iqr") or [float("nan")] * 2
            rows.append([
                predictor, error,
                _fmt(item.get("median"), 4),
                _fmt(item.get("mean"), 4),
                f"[{_fmt(iqr[0], 4)}, {_fmt(iqr[1], 4)}]",
                _fmt(item.get("fraction_positive"), 3),
            ])
    return rows


def write_calibration_report(
    out_dir: Path | str,
    *,
    summary: Mapping[str, Any],
    per_protein: Sequence[Mapping[str, Any]],
    links: Mapping[int, str] | None = None,
    title: str = "Calibration Report",
    plotly_js: str = "directory",
) -> Path:
    """Write the ground-truth-paired UQ calibration report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js_src = resolve_plotlyjs(out_dir, plotly_js, depth=0)
    predictor_names = list(summary.get("predictors", []))
    res_predictors = list(summary.get("residue_predictors", predictor_names))
    res_errors = list(summary.get("residue_errors", []))
    prot_errors = list(summary.get("protein_errors", []))

    pooled = summary.get("pooled_residue", {}) or {}
    within = summary.get("within_protein", {}) or {}
    prot_corr = summary.get("protein_corr", {}) or {}
    selective_prot = summary.get("selective_protein", {}) or {}
    selective_res = summary.get("selective_residue", {}) or {}
    auroc_prot = summary.get("auroc_protein", {}) or {}
    auroc_res = summary.get("auroc_residue", {}) or {}
    reliability = summary.get("reliability", {}) or {}

    def first_cell(pairs: Mapping[str, Any], predictor: str,
                   error: str, field: str) -> float:
        item = (pairs.get(predictor) or {}).get(error) or {}
        value = item.get(field)
        try:
            return float(value) if value is not None else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    kpis = [
        ("Proteins", str(summary.get("N", "—")), "valid monomers"),
        ("Residues", str(summary.get("n_residues", "—")), "valid residues"),
        ("M members", str(summary.get("M", "—")), "ensemble models"),
        ("K samples", str(summary.get("K", "—")), "per member"),
        ("Pooled ρ (Epistemic vs Hard lDDT)",
         _fmt(first_cell(pooled, "local_epistemic",
                         "res_err_lddt_hard", "spearman"), 4),
         "residue-level"),
        ("Pooled ρ (Epistemic vs Cα Error)",
         _fmt(first_cell(pooled, "local_epistemic",
                         "res_err_ca_angstrom", "spearman"), 4),
         "residue-level"),
        ("Protein ρ (Epistemic vs TM Error)",
         _fmt(first_cell(prot_corr, "global_epistemic",
                         "prot_err_tm_mean", "spearman"), 4),
         "N proteins"),
        ("Protein ρ (Epistemic vs Mirror-Inv)",
         _fmt(first_cell(prot_corr, "global_epistemic",
                         "prot_err_tm_mirror_inv", "spearman"), 4),
         "O(3) fold error"),
    ]
    sections: List[str] = []
    sections.append(render_summary_table(
        "Per-residue correlations (pooled, protein-clustered 95% CIs)",
        ["Predictor", "Error", "Spearman ρ [95% CI]",
         "Pearson r [95% CI]"],
        _corr_rows(pooled, res_predictors, res_errors),
        raw_html=True,
        note=("CIs are percentile bootstrap over proteins (clusters), so "
              "within-protein correlation is respected.")))
    sections.append(render_summary_table(
        "Within-protein (per-chain) residue localization",
        ["Predictor", "Error", "Median ρ", "Mean ρ", "IQR",
         "Fraction > 0"],
        _within_rows(within, res_predictors, res_errors),
        raw_html=True))
    sections.append(render_summary_table(
        "Per-protein correlations (N proteins, clustered 95% CIs)",
        ["Predictor", "Error", "Spearman ρ [95% CI]",
         "Pearson r [95% CI]"],
        _corr_rows(prot_corr, predictor_names, prot_errors),
        raw_html=True))

    def selective_rows(block: Mapping[str, Any]) -> List[List[str]]:
        rows: List[List[str]] = []
        for risk_name, per_ranker in block.items():
            for ranker, item in (per_ranker or {}).items():
                at = item.get("risk_at_coverage") or {}
                aurc_ci = item.get("aurc_ci") or [float("nan")] * 2
                e_ci = item.get("e_aurc_ci") or [float("nan")] * 2
                rows.append([
                    risk_name, ranker,
                    f"{_fmt(item.get('aurc'), 4)} "
                    f"[{_fmt(aurc_ci[0], 4)}, {_fmt(aurc_ci[1], 4)}]",
                    _fmt(item.get("oracle_aurc"), 4),
                    f"{_fmt(item.get('e_aurc'), 4)} "
                    f"[{_fmt(e_ci[0], 4)}, {_fmt(e_ci[1], 4)}]",
                    _fmt(at.get("50%"), 4), _fmt(at.get("70%"), 4),
                    _fmt(at.get("80%"), 4), _fmt(at.get("90%"), 4),
                    _fmt(at.get("100%"), 4),
                ])
        return rows

    sel_headers = [
        "Risk", "Ranked by", "AURC [95% CI]", "Oracle AURC",
        "E-AURC [95% CI]", "Risk@50%", "Risk@70%", "Risk@80%",
        "Risk@90%", "Risk@100%",
    ]
    sel_note = (
        "AURC is the discrete mean of the cumulative selective-risk curve; "
        "E-AURC = AURC − Oracle AURC; lower is better. Retained metric at "
        "coverage c equals 1 − Risk@c (e.g. retained TM or Hard lDDT-Cα). "
        "CIs are 95% percentile bootstrap CIs; rankers include random and "
        "oracle references.")
    sections.append(render_summary_table(
        "Protein-level selective prediction (risk = error)",
        sel_headers, selective_rows(selective_prot), raw_html=True,
        note=sel_note))
    sections.append(render_summary_table(
        "Residue-level selective prediction (risk = error)",
        sel_headers, selective_rows(selective_res), raw_html=True,
        note=("Residue-level CIs use a protein-clustered bootstrap so "
              "within-protein correlation is respected.")))

    def auroc_rows(block: Mapping[str, Any]) -> List[List[str]]:
        rows = []
        for predictor, tasks in block.items():
            for task, item in (tasks or {}).items():
                ci = item.get("ci") or [float("nan")] * 2
                rows.append([
                    predictor, task,
                    _fmt(item.get("auroc"), 4),
                    f"[{_fmt(ci[0], 4)}, {_fmt(ci[1], 4)}]",
                    str(item.get("n_pos", "—")),
                    str(item.get("n_neg", "—")),
                ])
        return rows

    sections.append(render_summary_table(
        "High-error detection — protein level (AUROC with 95% CIs)",
        ["Predictor", "Flag", "AUROC", "95% CI", "n pos", "n neg"],
        auroc_rows(auroc_prot), raw_html=True))
    sections.append(render_summary_table(
        "High-error detection — residue level (AUROC with 95% CIs)",
        ["Predictor", "Flag", "AUROC", "95% CI", "n pos", "n neg"],
        auroc_rows(auroc_res), raw_html=True))

    rel_rows = []
    for name, bins in reliability.items():
        for item in bins:
            rel_rows.append([
                name, str(item.get("bin", "")),
                _fmt(item.get("mean_uncertainty"), 4),
                _fmt(item.get("mean_error"), 4),
                _fmt(item.get("std_error"), 4),
                str(item.get("count", "")),
            ])
    sections.append(render_summary_table(
        "Decile reliability (10 equal-count uncertainty bins)",
        ["Pair", "Bin", "Mean uncertainty", "Mean error",
         "Std error", "Count"],
        rel_rows, raw_html=True))

    ablation = summary.get("ablation") or []
    if ablation:
        ab_headers = list(ablation[0].keys())
        ab_rows = [[str(row.get(key, "")) for key in ab_headers]
                   for row in ablation]
        sections.append(render_summary_table(
            "M-scaling ablation (fast exact ANOVA, subsets averaged)",
            ab_headers, ab_rows, raw_html=True,
            note=("Each row is the mean ± std across unique random member "
                  "subsets of size M; M_s equal to the full ensemble has "
                  "one subset by construction.")))
        sizes = [row.get("M_s") for row in ablation]
        epi_means = [row.get("mean_global_epistemic_unbiased") for row in ablation]
        if sizes and all(v is not None for v in epi_means):
            fig = _scatter_figure(
                sizes, epi_means,
                title="Mean Global Epistemic Var — Unbiased (Å²) vs M",
                xaxis_title="Ensemble size M",
                yaxis_title="Mean Global Epistemic Var — Unbiased (Å²)")
            sections.append(
                f'<div class="card fig">{_figure_html(fig)}</div>')

    examples = summary.get("examples") or []
    if examples:
        ex_rows = []
        for idx, example in enumerate(examples):
            href = example.get("href")
            ident = str(example.get("id", ""))
            ident_cell = (
                f'<a href="{html.escape(str(href))}">{html.escape(ident)}</a>'
                if href else html.escape(ident))
            ex_rows.append([
                html.escape(str(example.get("archetype", ""))),
                ident_cell,
                html.escape(str(example.get("chain", ""))),
                _fmt(example.get("length"), 0),
                _fmt(example.get("tm_mean"), 3),
                _fmt(example.get("tm_ens_medoid"), 3),
                _fmt(example.get("tm_mirror_inv_mean"), 3),
                _fmt(example.get("lddt_ca_hard_mean"), 4),
                _fmt(example.get("global_epistemic_unbiased"), 4),
                _fmt(example.get("global_aleatoric_unbiased"), 4),
                _fmt(example.get("within_spearman_epistemic_lddt"), 3),
            ])
        sections.append(render_summary_table(
            "Auto-selected diagnostic proteins",
            ["Archetype", "Protein ID", "Chain", "Length", "TM Mean",
             "TM Ens-Medoid", "TM Mirror-Inv", "Hard lDDT-Cα",
             "Global Epistemic — Unbiased",
             "Global Aleatoric — Unbiased", "Within-protein ρ"],
            ex_rows, raw_html=True))

    if per_protein:
        pp_headers = [
            "#", "Protein ID", "Chain", "Length", "TM Mean",
            "TM Mirror-Inv", "Hard lDDT-Cα", "RMSD (Å)",
            "Global Epistemic — Unbiased (Å²)",
            "Global Aleatoric — Unbiased (Å²)",
            "Epistemic Share (%)",
            "Within-protein ρ (Epistemic vs Hard lDDT)",
            "Mirror Flip Rate (%)",
        ]
        pp_rows = []
        for i, r in enumerate(per_protein):
            ident = str(r.get("id", ""))
            href = (links or {}).get(i) or (links or {}).get(str(i))
            if href:
                ident_cell = (
                    f'<a href="{html.escape(str(href))}">'
                    f"{html.escape(ident)}</a>")
            else:
                ident_cell = html.escape(ident)
            pp_rows.append([
                str(i), ident_cell,
                html.escape(str(r.get("chain", ""))),
                _fmt(r.get("length"), 0),
                _fmt(r.get("tm_mean"), 3),
                _fmt(r.get("tm_mirror_inv_mean"), 3),
                _fmt(r.get("lddt_ca_hard_mean"), 4),
                _fmt(r.get("rmsd_angstrom"), 3),
                _fmt(r.get("global_epistemic_unbiased"), 4),
                _fmt(r.get("global_aleatoric_unbiased"), 4),
                _fmt(r.get("epistemic_fraction_global_unbiased_pct"), 2),
                _fmt(r.get("within_spearman_epistemic_lddt"), 3),
                _fmt(r.get("prot_mirror_flip_rate_pct"), 2),
            ])
        sections.append(render_summary_table(
            "Per-protein calibration table", pp_headers, pp_rows,
            raw_html=True))

    subtitle = (
        f"M={summary.get('M', '—')} · K={summary.get('K', '—')} · "
        f"N={summary.get('N', '—')} · estimator="
        f"{summary.get('estimator', 'unbiased')} · "
        f"cutoff={summary.get('cutoff', '—')} Å · "
        f"n_boot={summary.get('n_boot', '—')}"
    )
    page = render_html_page(
        title, subtitle, kpis, sections, plotly_js_src=js_src)
    path = out_dir / "calibration_report.html"
    path.write_text(page, encoding="utf-8")
    return path


_CALIBRATION_TABLE_ORDER = (
    ("Archetype", "archetype", None),
    ("Protein ID", "id", None),
    ("Chain", "chain", None),
    ("Valid Length", "length", None),
    ("TM Mean (SO(3))", "tm_mean", 4),
    ("TM Ens-Medoid (SO(3))", "tm_ens_medoid", 4),
    ("TM Mirror-Inv (O(3))", "tm_mirror_inv_mean", 4),
    ("Hard lDDT-Cα (mean)", "lddt_ca_hard_mean", 4),
    ("Smooth lDDT-Cα (medoid)", "lddt_ca_smooth_medoid", 4),
    ("RMSD (Å)", "rmsd_angstrom", 3),
    ("Mirror Flip Rate (%)", "prot_mirror_flip_rate_pct", 2),
    ("Global Aleatoric — Unbiased (Å²)",
     "global_aleatoric_unbiased", 4),
    ("Global Aleatoric — Plug-in (Å²)", "global_aleatoric_plugin", 4),
    ("Global Epistemic — Unbiased (Å²)",
     "global_epistemic_unbiased", 4),
    ("Global Epistemic — Plug-in (Å²)", "global_epistemic_plugin", 4),
    ("Global Total — Unbiased (Å²)", "global_total_unbiased", 4),
    ("Global Total — Plug-in (Å²)", "global_total_plugin", 4),
    ("Local Aleatoric — Unbiased (Å²)", "local_aleatoric_unbiased", 4),
    ("Local Aleatoric — Plug-in (Å²)", "local_aleatoric_plugin", 4),
    ("Local Epistemic — Unbiased (Å²)", "local_epistemic_unbiased", 4),
    ("Local Epistemic — Plug-in (Å²)", "local_epistemic_plugin", 4),
    ("Local Total — Unbiased (Å²)", "local_total_unbiased", 4),
    ("Local Total — Plug-in (Å²)", "local_total_plugin", 4),
    ("Epistemic Share — Unbiased (%)",
     "epistemic_fraction_global_unbiased_pct", 2),
    ("Within-protein Spearman ρ (Epistemic vs Hard lDDT)",
     "within_spearman_epistemic_lddt", 4),
    ("Within-protein Pearson r (Epistemic vs Hard lDDT)",
     "within_pearson_epistemic_lddt", 4),
    ("Within-protein Spearman ρ (Epistemic vs Cα Error)",
     "within_spearman_epistemic_ca", 4),
    ("Within-protein Pearson r (Epistemic vs Cα Error)",
     "within_pearson_epistemic_ca", 4),
)


def calibration_figure(
    per_residue: Mapping[str, Any], *, title: str = "",
    rho_lddt: float | None = None, pearson_lddt: float | None = None,
):
    """Build the diagnostic 3D/1D/scatter calibration figure."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    indices = np.asarray(per_residue["indices"])
    xyz = np.asarray(per_residue["xyz"], dtype=np.float64)
    err_lddt = np.asarray(per_residue["error_lddt"], dtype=np.float64)
    err_ca = np.asarray(per_residue["error_ca"], dtype=np.float64)
    local_epi = np.asarray(per_residue["local_epistemic"], dtype=np.float64)
    local_ale = np.asarray(per_residue["local_aleatoric"], dtype=np.float64)
    valid = np.isfinite(xyz).all(axis=-1)

    scatter_title = "Local Epistemic Var — Unbiased (Å²) vs "
    scatter_title += "1 − Hard lDDT-Cα"
    if rho_lddt is not None and np.isfinite(rho_lddt):
        scatter_title += f"   (ρ = {rho_lddt:.3f}"
        if pearson_lddt is not None and np.isfinite(pearson_lddt):
            scatter_title += f", r = {pearson_lddt:.3f}"
        scatter_title += ")"

    fig = make_subplots(
        rows=3, cols=2,
        specs=[
            [{"type": "scene"}, {"type": "scene"}],
            [{"type": "xy", "colspan": 2}, None],
            [{"type": "xy", "colspan": 2}, None],
        ],
        subplot_titles=(
            "True 1 − Hard lDDT-Cα (per residue)",
            "Predicted Local Epistemic Var — Unbiased (Å²)",
            "Per-residue profile: true error vs predicted uncertainty",
            scatter_title,
        ),
        row_heights=[0.42, 0.29, 0.29],
    )
    def _sizes(values):
        arr = np.asarray(values, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        top = float(finite.max()) if finite.size else 1.0
        top = max(top, 1e-3)
        badness = np.clip(arr / top, 0.0, 1.0)
        return 4.0 + 16.0 * np.where(np.isfinite(badness), badness, 0.0)

    error_vals = np.where(valid, err_lddt, 0.0)
    error_top = max(float(np.nanmax(err_lddt)) if np.isfinite(err_lddt).any()
                    else 1.0, 1e-3)
    _add_chain(
        fig, xyz, valid, 1, name="true error", color="#555555", width=2.5,
        values=error_vals, value_sizes=_sizes(error_vals),
        colorscale="RdYlBu_r", value_range=(0.0, error_top),
        cbar_title="1 − Hard lDDT-Cα (true error)", cbar_x=0.24,
        show_legend=False)
    epi_vals = np.where(valid, local_epi, 0.0)
    epi_top = max(float(np.nanmax(local_epi)) if np.isfinite(local_epi).any()
                  else 1.0, 1e-3)
    _add_chain(
        fig, xyz, valid, 2, name="epistemic", color="#555555", width=2.5,
        values=epi_vals, value_sizes=_sizes(epi_vals),
        colorscale="Magma", value_range=(0.0, epi_top),
        cbar_title="Local Epistemic Var — Unbiased (Å²)", cbar_x=0.74,
        show_legend=False)
    for values, name, color in (
        (err_lddt, "True 1 − Hard lDDT-Cα", "#c0392b"),
        (err_ca, "True Cα Error (Å)", "#e67e22"),
        (local_epi, "Local Epistemic — Unbiased (Å²)", "#2b6cb0"),
        (local_ale, "Local Aleatoric — Unbiased (Å²)", "#27ae60"),
    ):
        fig.add_trace(
            go.Scatter(
                x=indices, y=values, mode="lines+markers", name=name,
                line=dict(color=color, width=1.5),
                marker=dict(size=3, color=color),
                hovertemplate=(
                    f"{name}<br>Residue Position %{{x}}"
                    "<br>value=%{y:.4f}<extra></extra>"
                ),
            ),
            row=2, col=1,
        )
    finite_scatter = (
        np.isfinite(local_epi) & np.isfinite(err_lddt)
    )
    fig.add_trace(
        go.Scatter(
            x=local_epi[finite_scatter],
            y=err_lddt[finite_scatter],
            mode="markers",
            marker=dict(size=6, color="#2b6cb0", opacity=0.8),
            customdata=np.stack(
                [indices[finite_scatter], err_ca[finite_scatter]], axis=1),
            hovertemplate=(
                "Residue Position %{customdata[0]}<br>"
                "Local Epistemic — Unbiased (Å²) = %{x:.4f}<br>"
                "1 − Hard lDDT-Cα = %{y:.4f}<br>"
                "Cα Error (Å) = %{customdata[1]:.3f}<extra></extra>"
            ),
            showlegend=False,
        ),
        row=3, col=1,
    )
    fig.update_scenes(
        xaxis_visible=False, yaxis_visible=False,
        zaxis_visible=False, aspectmode="data")
    fig.update_xaxes(
        title_text="Residue Position (0-indexed)", row=2, col=1)
    fig.update_yaxes(title_text="Error / Variance", row=2, col=1)
    fig.update_xaxes(
        title_text="Local Epistemic Var — Unbiased (Å²)", row=3, col=1)
    fig.update_yaxes(
        title_text="1 − Hard lDDT-Cα", row=3, col=1)
    fig.update_layout(
        title=dict(
            text=title or "Calibration diagnostic",
            x=0.5, xanchor="center"),
        height=1250, paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.06,
                    x=0.5, xanchor="center"),
        margin=dict(l=45, r=30, t=90, b=60),
    )
    return fig


def write_calibration_protein_html(
    path: Path | str,
    *,
    protein: Mapping[str, Any],
    per_residue: Mapping[str, Any],
    title: str = "Calibration example",
    plotly_js: str = "directory",
    js_dir=None,
    js_depth: int = 0,
    back_link=None,
) -> Path:
    """Write a diagnostic calibration page for one archetype-selected protein."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rho = protein.get("within_spearman_epistemic_lddt")
    pearson = protein.get("within_pearson_epistemic_lddt")
    fig = calibration_figure(
        per_residue, title=title,
        rho_lddt=None if rho is None else float(rho),
        pearson_lddt=None if pearson is None else float(pearson))
    js_root = Path(js_dir) if js_dir is not None else path.parent
    js_src = resolve_plotlyjs(js_root, plotly_js, depth=js_depth)
    rows: List[List[str]] = []
    for label, key, digits in _CALIBRATION_TABLE_ORDER:
        if key not in protein or protein[key] is None:
            continue
        value = protein[key]
        text = str(value) if digits is None else _fmt(value, digits)
        rows.append([label, text])
    table = render_summary_table(
        "Diagnostic summary", ["Metric", "Value"], rows,
        note=("Unbiased (finite-K bias-corrected) and Plug-in estimators are "
              "reported side by side. 1 − Hard lDDT-Cα is the purely "
              "O(3)-invariant residue error; Cα error (Å) uses proper "
              "Kabsch (SO(3))."))
    sections = [f'<div class="card">{_figure_html(fig)}</div>', table]
    page = render_html_page(
        title, subtitle=title, kpis=[], sections=sections,
        plotly_js_src=js_src, back_link=back_link)
    path.write_text(page, encoding="utf-8")
    return path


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


# Refined report rendering lives in reporting.py; re-export the public API so
# existing imports from ``foldit.visualize`` receive the new implementation.
from .reporting import (  # noqa: E402
    _PAGE_CSS,
    calibration_3d_figure,
    calibration_scatter_figure,
    calibration_track_figure,
    protein_figure,
    render_html_page,
    render_summary_table,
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


if __name__ == "__main__":
    main()
