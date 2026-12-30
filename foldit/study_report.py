"""Condensed five-section SSY317 paper report (pure CPU presentation layer).

``report`` mode regenerates ``study_report.html``, ``study_summary.json`` /
``study_summary.csv`` and ``failure_autopsy.json/.csv`` from the completed
per-condition artifacts (zero GPU work).  ``run`` mode delegates condition
execution to :mod:`foldit.study_analysis` and then builds the report.

Only the eight SDE temperatures are rendered; the legacy ODE condition is
ignored.  The ``test`` split is never read.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .presentation import (
    figure_card,
    fmt,
    log_positive_mask,
    render_callout,
    render_html_page,
    render_section,
    render_summary_table,
    resolve_plotlyjs,
    signed,
)
from .study_analysis import (
    LOCKED_TAU,
    NLL_ENSEMBLE,
    NLL_HOMOSCEDASTIC,
    NLL_SINGLE,
    STUDY_CONDITIONS,
    ConditionAnalysis,
    compute_failure_autopsy,
    load_study_conditions,
    parse_condition_ref,
    run_study_conditions,
    write_failure_autopsy_files,
)
from .utils import get_path, number, read_json, write_json

_LOCK_TOL = 1e-9
_RUNG_KEYS: tuple[str, ...] = ("id", "near_ood", "denovo", "shuffled")
_RUNG_SHORT = {
    "id": "ID",
    "near_ood": "Near-OOD",
    "denovo": "De Novo",
    "shuffled": "Shuffled",
}
_RUNG_LABELS = {
    "id": "ID train subset",
    "near_ood": "Near-OOD valid",
    "denovo": "Post-2023 De Novo",
    "shuffled": "Shuffled",
}
_BASELINE_ROWS: tuple[tuple[str, str], ...] = (
    ("deep_ensemble", "Deep Ensemble (M=10×K=25)"),
    ("single_model", "Single-Model Spread (K=250)"),
    ("mc_dropout", "Locked-Mask MC Dropout (M=10×K=25)"),
    ("plddt_sf1_k25", "pLDDT SF1 (K=25 mean)"),
    ("plddt_sf2_k25", "pLDDT SF2 (K=25 mean)"),
)
_RISK_METHODS: tuple[tuple[str, str, str], ...] = (
    ("deep_ensemble", "Deep Ensemble", "#2b6cb0"),
    ("single_model", "Single-Model K=250", "#c0392b"),
    ("mc_dropout", "MC Dropout", "#dd6b20"),
    ("plddt_sf1_k25", "pLDDT SF1 (K=25)", "#805ad5"),
    ("plddt_sf2_k25", "pLDDT SF2 (K=25)", "#2f855a"),
)


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------


def _tau_text(value: Any) -> str:
    try:
        tau = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(tau):
        return "—"
    return f"{tau:.1f}" if tau.is_integer() else f"{tau:g}"


def _ci_text(ci: Any, digits: int = 3) -> str:
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        lo, hi = number(ci[0]), number(ci[1])
        if np.isfinite(lo) and np.isfinite(hi):
            return f"{lo:.{digits}f}, {hi:.{digits}f}"
    return "—"


def _pair_curve(item: Any) -> tuple[list[float], list[float]]:
    if not isinstance(item, Mapping):
        return [], []
    source = (
        item.get("curve")
        if isinstance(item.get("curve"), Mapping)
        else item
    )
    cov = [float(v) for v in (source.get("coverage") or [])]
    risk = [float(v) for v in (source.get("risk") or [])]
    return cov, risk


def _log_tick_values(
    values: Sequence[float], *, factor: float = 1.6
) -> list[float]:
    arr = np.asarray(
        [v for v in values if np.isfinite(v) and v > 0], dtype=np.float64)
    if arr.size == 0:
        return []
    lo, hi = float(arr.min()), float(arr.max())
    grid = (
        0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0,
        2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0,
    )
    return [t for t in grid if lo / factor <= t <= hi * factor]


def _base_layout(
    fig: Any, *, height: int, legend_y: float | None = None
) -> Any:
    layout: dict[str, Any] = {
        "height": int(height),
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "font": {"size": 12, "color": "#1c2430"},
    }
    if legend_y is not None:
        layout["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": float(legend_y),
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 10.5},
        }
    fig.update_layout(**layout)
    return fig


def _find_optional_dir(
    explicit: Path | str | None,
    study_root: Path,
    default_name: str,
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_dir():
            raise FileNotFoundError(f"Missing directory: {path}")
        return path
    path = study_root.parent / default_name
    if not path.is_dir():
        raise FileNotFoundError(f"Missing directory: {path}")
    return path


# ---------------------------------------------------------------------------
# Section 1 — Single-model backbone & SimpleFold2 transferability
# ---------------------------------------------------------------------------


def _plddt_rung_block(
    diag: Mapping[str, Any] | None, rung: str, head: str
) -> Mapping[str, Any]:
    if not isinstance(diag, Mapping):
        return {}
    block = get_path(diag, "shift_ladder", "rungs", rung, head)
    return block if isinstance(block, Mapping) else {}


def _id_disjoint_plddt(
    diag: Mapping[str, Any] | None, head: str
) -> Mapping[str, Any]:
    if not isinstance(diag, Mapping):
        return {}
    block = get_path(
        diag, "shift_ladder", "id_overlap_with_4000_cache", head,
        "disjoint")
    return block if isinstance(block, Mapping) else {}


def _single_model_reranking(
    diag: Mapping[str, Any] | None, head: str
) -> Mapping[str, Any]:
    if not isinstance(diag, Mapping):
        return {}
    block = get_path(diag, "reranking", "single_model_reranking", head)
    return block if isinstance(block, Mapping) else {}


def _model00_summary(run_dir: Path) -> dict[str, float]:
    """Read model_00 fidelity metrics, preferring summary.json."""
    model_dir = run_dir / "model_00"
    from_summary: dict[str, float] = {}
    summary_path = model_dir / "summary.json"
    if summary_path.is_file():
        payload = read_json(summary_path)
        for key in (
            "tm_mean", "tm_medoid", "lddt_ca_hard_mean",
            "bond_len_err_angstrom", "clash_excess_per_res_angstrom",
        ):
            from_summary[key] = number(payload.get(key))
    samples_path = model_dir / "samples.npz"
    if (not np.isfinite(from_summary.get("lddt_ca_hard_mean", np.nan))
            or not np.isfinite(from_summary.get("tm_mean", np.nan))):
        if samples_path.is_file():
            with np.load(samples_path, allow_pickle=False) as data:
                files = set(data.files)
                if (not np.isfinite(from_summary.get("lddt_ca_hard_mean",
                                                      np.nan))
                        and "lddt_hard" in files):
                    lddt = np.asarray(data["lddt_hard"], dtype=np.float64)
                    from_summary["lddt_ca_hard_mean"] = float(
                        np.nanmean(lddt))
                tm_key = (
                    "tm_vs_true" if "tm_vs_true" in files
                    else "tm" if "tm" in files else None)
                if (not np.isfinite(from_summary.get("tm_mean", np.nan))
                        and tm_key is not None):
                    tm = np.asarray(data[tm_key], dtype=np.float64)
                    from_summary["tm_mean"] = float(np.nanmean(tm))
                    medoid = (
                        np.asarray(data["medoid"]).reshape(-1)
                        if "medoid" in files else np.zeros(tm.shape[0]))
                    shape = tm.shape
                    if tm.ndim == 2:
                        vals = tm[np.arange(len(medoid)),
                                  medoid.astype(int)]
                    else:
                        vals = np.nanmean(tm.reshape(shape[0], -1), axis=1)
                    from_summary["tm_medoid"] = float(np.nanmean(vals))
    for key in (
        "tm_mean", "tm_medoid", "lddt_ca_hard_mean",
        "bond_len_err_angstrom", "clash_excess_per_res_angstrom",
    ):
        from_summary.setdefault(key, float("nan"))
    return from_summary


def _cell_pair(a: Any, b: Any, digits: int = 3) -> str:
    left, right = number(a), number(b)
    if not np.isfinite(left) and not np.isfinite(right):
        return "—"
    return f"{fmt(a, digits)} / {fmt(b, digits)}"


def _build_section_one(
    *,
    shift_dir: Path,
    baselines_dir: Path,
    diag: Mapping[str, Any] | None,
) -> str:
    id_model = _model00_summary(shift_dir / "id_train_174")
    sm_std = read_json(
        baselines_dir / "single_model_standardized_metrics.json")
    id_sf1 = _plddt_rung_block(diag, "id", "sf1")
    near_sf1 = _plddt_rung_block(diag, "near_ood", "sf1")
    rerank_sf1 = _single_model_reranking(diag, "sf1")
    rerank_sf2 = _single_model_reranking(diag, "sf2")
    id_disjoint = _id_disjoint_plddt(diag, "sf1")

    def _plddt_cell(block: Mapping[str, Any]) -> str:
        if not block:
            return "—"
        mean = number(block.get("mean_plddt_protein"))
        true = number(block.get("mean_true_lddt_protein"))
        ece = number(block.get("ece10_residue"))
        if not (np.isfinite(mean) or np.isfinite(true)
                or np.isfinite(ece)):
            return "—"
        return (
            f"{fmt(mean, 3)} / {fmt(true, 3)} · {fmt(ece, 3)}")

    rows = [
        ["TM Mean / Medoid",
         _cell_pair(id_model.get("tm_mean"),
                    id_model.get("tm_medoid")),
         _cell_pair(sm_std.get("tm_mean"), sm_std.get("tm_medoid"))],
        ["Hard lDDT-Cα",
         fmt(id_model.get("lddt_ca_hard_mean"), 3),
         fmt(sm_std.get("hard_lddt_ca_mean"), 3)],
        ["Bond Err (Å)",
         fmt(id_model.get("bond_len_err_angstrom"), 3),
         fmt(sm_std.get("bond_len_err_angstrom"), 3)],
        ["pLDDT SF1 (Mean / True lDDT · 10-bin ECE)",
         _plddt_cell(id_sf1), _plddt_cell(near_sf1)],
        ["pLDDT SF1 Pooled Res ρ",
         fmt(id_sf1.get("pooled_residue_rho_vs_1mLDdt"), 3),
         fmt(near_sf1.get("pooled_residue_rho_vs_1mLDdt"), 3)],
    ]
    table = render_summary_table(
        "Table 1 — Single-Model Backbone & pLDDT Parity Summary "
        "(model_00, τ = 1.0)",
        ["Metric", "ID train (model_00, τ = 1.0)",
         "Near-OOD valid (model_00, τ = 1.0)"],
        rows,
        note=(
            "ID fidelity is computed strictly from "
            "id_train_174/model_00 (K = 25); Near-OOD fidelity and "
            "reranking use the matched single-model K = 250 evaluation. "
            "Clash excess (< 0.003 Å/res across both splits) is omitted "
            "from the table rows. ID disjoint-chain pLDDT SF1 calibration "
            f"(n = 76): ECE {fmt(id_disjoint.get('ece10_residue'), 3)}, "
            f"bias {signed(id_disjoint.get('signed_bias_residue'), 3)}. "
            "Post-hoc pLDDT reranking remains the SimpleFold2 Appendix J "
            "bottleneck on valid (K = 250): SF1 "
            f"{fmt(rerank_sf1.get('tm_reranked'), 3)} / SF2 "
            f"{fmt(rerank_sf2.get('tm_reranked'), 3)} vs. Medoid "
            f"{fmt(rerank_sf1.get('tm_medoid'), 3)} vs. Oracle-250 "
            f"{fmt(rerank_sf1.get('tm_oracle_250'), 3)}."),
    )
    rerank_line = (
        "In-distribution pLDDT is well calibrated (ECE ≈ 0.009), while "
        "post-hoc reranking remains the SimpleFold2 Appendix J bottleneck "
        "on valid (pLDDT-reranked "
        f"{fmt(rerank_sf1.get('tm_reranked'), 3)} vs Medoid "
        f"{fmt(rerank_sf1.get('tm_medoid'), 3)} vs Oracle-250 "
        f"{fmt(rerank_sf1.get('tm_oracle_250'), 3)})."
    )
    bullets = render_callout(
        "Architectural parity with SimpleFold / SimpleFold2",
        [
            "51M DiT encoder–decoder trunk over frozen ESM-C 600M sequence "
            "embeddings.",
            "No pair track, triangle multiplicative updates, MSA or "
            "recycling; same flow-matching objective and smooth lDDT loss.",
            "Langevin SDE sampler exposes temperature τ; pLDDT SF1 mirrors "
            "SimpleFold v1 sequence-only confidence and SF2 mirrors the "
            "SimpleFold2 pair-track head.",
            rerank_line,
        ],
    )
    return render_section(
        "backbone-transfer",
        "1 · Single-Model Backbone & SimpleFold2 Transferability",
        table + bullets,
    )


# ---------------------------------------------------------------------------
# Section 2 — SDE temperature dynamics
# ---------------------------------------------------------------------------


def _sde_composite_figure(
    analyses: Sequence[ConditionAnalysis], locked_tau: float
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    taus = [a.ref.tau for a in analyses]
    tick_vals = [0.01, 0.1, 0.3, 1.0, 3.0]
    tick_text = ["0.01", "0.1", "0.3", "1", "3"]
    fig = make_subplots(
        rows=2, cols=2, horizontal_spacing=0.10,
        vertical_spacing=0.20,
        specs=[
            [{}, {"secondary_y": True}],
            [{"secondary_y": True}, None],
        ],
        subplot_titles=(
            "1a · Structural quality",
            "1b · Variance & collinearity",
            "1c · Local NLL & 95% PI coverage",
        ),
    )
    quality_specs = (
        ("tm_mean", "TM Mean", "#2b6cb0", "solid", "circle"),
        ("tm_ens_medoid", "Ens-Medoid", "#27ae60", "solid", "square"),
        ("tm_oracle", "Oracle-250", "#8e44ad", "solid", "diamond"),
        ("lddt_ca_hard_mean", "Hard lDDT-Cα", "#e67e22", "solid",
         "circle"),
    )
    for key, name, color, dash, symbol in quality_specs:
        fig.add_trace(go.Scatter(
            x=taus, y=[a.quality.get(key) for a in analyses],
            mode="lines+markers", name=name,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=6, color=color, symbol=symbol),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>%{{y:.4f}}<extra></extra>"),
        ), row=1, col=1)
    fig.update_xaxes(
        type="log", tickvals=tick_vals, ticktext=tick_text,
        title_text="SDE temperature τ (log)", row=1, col=1)
    fig.update_yaxes(
        title_text="Score", range=[0.0, 1.02], row=1, col=1)
    variance_samples: list[float] = []
    for region, key, name, color in (
        ("global", "aleatoric_unbiased", "Global Aleatoric (U)",
         "#27ae60"),
        ("global", "epistemic_unbiased", "Global Epistemic (U)",
         "#2b6cb0"),
    ):
        vals = np.asarray([
            number(get_path(a.anova, region, key)) for a in analyses
        ], dtype=np.float64)
        vals = np.where(log_positive_mask(vals), vals, np.nan)
        variance_samples.extend(
            float(v) for v in vals if np.isfinite(v) and v > 0)
        fig.add_trace(go.Scatter(
            x=taus, y=vals, mode="lines+markers", name=name,
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>%{{y:.4g}} Å²"
                "<extra></extra>"),
        ), row=1, col=2, secondary_y=False)
    coll = np.asarray([
        number(a.collinearity.get("pooled_residue")) for a in analyses
    ], dtype=np.float64)
    fig.add_trace(go.Scatter(
        x=taus, y=coll, mode="lines+markers",
        name="Collinearity ρ(epi, ale)",
        line=dict(color="#e67e22", width=2, dash="dash"),
        marker=dict(size=6, color="#e67e22"),
        hovertemplate=(
            "Pooled ρ(epi, ale)<br>τ=%{x:g}<br>ρ=%{y:.3f}"
            "<extra></extra>"),
    ), row=1, col=2, secondary_y=True)
    fig.update_xaxes(
        type="log", tickvals=tick_vals, ticktext=tick_text, row=1, col=2)
    var_ticks = _log_tick_values(variance_samples)
    var_yaxis: dict[str, Any] = {
        "type": "log", "title_text": "Variance (Å², log)",
    }
    if var_ticks:
        var_yaxis.update({
            "tickmode": "array", "tickvals": var_ticks,
            "ticktext": [f"{t:g}" for t in var_ticks],
        })
    fig.update_yaxes(row=1, col=2, secondary_y=False, **var_yaxis)
    fig.update_yaxes(
        title_text="Collinearity ρ", range=[0.0, 1.02],
        row=1, col=2, secondary_y=True)
    finite_coll = coll[np.isfinite(coll)]
    if finite_coll.size:
        fig.add_annotation(
            x=0.98, y=0.04, xref="x2 domain", yref="y2 domain",
            xanchor="right", yanchor="bottom", showarrow=False,
            text=(
                f"ρ: {fmt(coll[0], 3)} → "
                f"{fmt(float(finite_coll.min()), 3)}"),
            font=dict(size=10, color="#5b6675"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#cbd5e1", borderwidth=1)
    nll_samples: list[float] = []

    for model, name, color, dash in (
        (NLL_ENSEMBLE, "Deep Ensemble", "#2b6cb0", "solid"),
        (NLL_SINGLE, "Single-Model", "#c0392b", "solid"),
        (NLL_HOMOSCEDASTIC, "Homoscedastic", "#6b7684", "dash"),
    ):
        vals = np.asarray([
            a.nll("local", model, "nll") for a in analyses
        ], dtype=np.float64)
        vals = np.where(log_positive_mask(vals), vals, np.nan)
        nll_samples.extend(
            float(v) for v in vals if np.isfinite(v) and v > 0)
        fig.add_trace(go.Scatter(
            x=taus, y=vals, mode="lines+markers", name=name,
            line=dict(color=color, width=2, dash=dash),
            marker=dict(size=5, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>NLL=%{{y:.3f}}"
                "<extra></extra>"),
        ), row=2, col=1, secondary_y=False)
    for model, name, color in (
        (NLL_ENSEMBLE, "Deep 95% PI", "#2b6cb0"),
        (NLL_SINGLE, "Single 95% PI", "#c0392b"),
    ):
        vals = [a.nll("local", model, "pi95_coverage")
                for a in analyses]
        fig.add_trace(go.Scatter(
            x=taus, y=vals, mode="lines+markers", name=name,
            line=dict(color=color, width=1.6, dash="dot"),
            marker=dict(size=4, color=color),
            hovertemplate=(
                f"{name}<br>τ=%{{x:g}}<br>coverage=%{{y:.3f}}"
                "<extra></extra>"),
        ), row=2, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(
        x=[min(taus), max(taus)], y=[0.95, 0.95], mode="lines",
        name="0.95 target", showlegend=False, hoverinfo="skip",
        line=dict(color="#1c2430", width=1.4, dash="dash"),
    ), row=2, col=1, secondary_y=True)
    fig.update_xaxes(
        type="log", tickvals=tick_vals, ticktext=tick_text,
        title_text="SDE temperature τ (log)", row=2, col=1)
    nll_ticks = _log_tick_values(nll_samples)
    nll_yaxis: dict[str, Any] = {
        "type": "log", "title_text": "Local NLL (nats, log)",
    }
    if nll_ticks:
        nll_yaxis.update({
            "tickmode": "array", "tickvals": nll_ticks,
            "ticktext": [f"{t:g}" for t in nll_ticks],
        })
    fig.update_yaxes(row=2, col=1, secondary_y=False, **nll_yaxis)
    fig.update_yaxes(
        title_text="95% PI coverage", range=[0.0, 1.05],
        row=2, col=1, secondary_y=True)
    for row, col in ((1, 1), (1, 2), (2, 1)):
        fig.add_vline(
            x=float(locked_tau),
            line=dict(color="#8b95a3", width=1, dash="dot"),
            row=row, col=col)
    _base_layout(fig, height=865)
    fig.update_layout(
        margin=dict(l=64, r=54, t=44, b=80),
        legend=dict(
            orientation="v", yanchor="top", y=0.38,
            xanchor="left", x=0.60, font=dict(size=10.5),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cbd5e1", borderwidth=1),
    )
    return fig


def _sde_summary_table(
    analyses: Sequence[ConditionAnalysis], locked_tau: float
) -> str:
    rows: list[list[str]] = []
    highlight: list[int] = []
    for idx, a in enumerate(analyses):
        g = get_path(a.anova, "global") or {}
        local_nll = a.nll("local", NLL_ENSEMBLE, "nll")
        pi95 = a.nll("local", NLL_ENSEMBLE, "pi95_coverage")
        if abs(a.ref.tau - locked_tau) <= _LOCK_TOL:
            highlight.append(idx)
            tau_label = f"{_tau_text(a.ref.tau)} ★"
        else:
            tau_label = _tau_text(a.ref.tau)
        rows.append([
            tau_label,
            fmt(a.quality.get("tm_ens_medoid"), 3),
            fmt(a.quality.get("lddt_ca_hard_mean"), 3),
            fmt(g.get("aleatoric_unbiased"), 3),
            fmt(g.get("epistemic_unbiased"), 3),
            fmt(a.collinearity.get("pooled_residue"), 3),
            fmt(a.ranking.get("residue_spearman_vs_lddt"), 3),
            f"{fmt(local_nll, 3)} [{fmt(pi95, 3)}]",
        ])
    locked = min(
        analyses,
        key=lambda item: abs(item.ref.tau - locked_tau),
    )
    cal_nll = locked.nll("local", NLL_ENSEMBLE, "cal_nll")
    flat = [
        a for a in analyses
        if a.ref.tau <= locked_tau + _LOCK_TOL
    ]

    def _mean(values: Sequence[Any]) -> float:
        arr = np.asarray(
            [number(v) for v in values], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        return float(finite.mean()) if finite.size else float("nan")

    rho_flat = _mean([
        a.ranking.get("protein_spearman_vs_tm") for a in flat])
    auroc_flat = _mean([
        a.ranking.get("auroc_protein_tm50") for a in flat])
    return render_summary_table(
        "Table 2 — Compact 8-Row SDE τ-Sweep Reference",
        [
            "τ", "TM Medoid", "Hard lDDT-Cα", "Global Ale (Å²)",
            "Global Epi (Å²)", "Collinearity ρ (pooled res)",
            "Pooled Res ρ", "Local NLL [PI95]",
        ],
        rows,
        note=(
            "All values use unbiased ANOVA estimators on the valid split. "
            "Collinearity is pooled-residue ρ(local_epi, local_ale), "
            "matching Figure 1b. ★ marks the locked operating point "
            f"τ* = {_tau_text(locked_tau)}. Local NLL uses the deep-"
            "ensemble total predictive variance; brackets show raw 95% PI "
            f"coverage. Five-fold CV-calibrated NLL at τ* = "
            f"{_tau_text(locked_tau)} is {fmt(cal_nll, 3)}. Across-protein "
            f"ρ ≈ {fmt(rho_flat, 2)} / AUROC ≈ {fmt(auroc_flat, 2)} are "
            "flat across τ ∈ [0.01, 1.0]."),
        highlight_rows=highlight,
    )


def _build_section_two(
    analyses: Sequence[ConditionAnalysis], locked_tau: float
) -> str:
    figure = _sde_composite_figure(analyses, locked_tau)
    table = _sde_summary_table(analyses, locked_tau)
    return render_section(
        "sde-dynamics",
        "2 · SDE Temperature Dynamics (valid, 8 SDE temperatures)",
        figure_card(
            figure, div_id="fig-sde-composite",
            note=(
                "Panel 1a tracks structural quality and generative headroom "
                "versus τ; 1b overlays global variance scaling with "
                "aleatoric–epistemic collinearity; 1c shows local pairwise "
                "Gaussian NLL and 95% PI coverage against the 0.95 target. "
                "Dotted vertical lines mark τ* = 1.0."),
        ) + table,
    )


# ---------------------------------------------------------------------------
# Section 3 — Distribution-shift disentanglement
# ---------------------------------------------------------------------------


def _ood_pair_map(
    summary: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    out: dict[tuple[str, str], Mapping[str, Any]] = {}
    ood = summary.get("ood_auroc") or {}
    for item in ood.get("pairs") or []:
        if isinstance(item, Mapping):
            out[(str(item.get("reference")), str(item.get("other")))] = item
    return out


def _shift_contrast_figure(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rungs = shift_summary.get("rungs") or {}
    x_labels = [_RUNG_SHORT[key] for key in _RUNG_KEYS]
    plddt_vals: list[float] = []
    true_vals: list[float] = []
    share_vals: list[float] = []
    for key in _RUNG_KEYS:
        sf1 = _plddt_rung_block(diag, key, "sf1")
        has_truth = bool((rungs.get(key) or {}).get("has_truth"))
        plddt_vals.append(number(sf1.get("mean_plddt_protein")))
        true_vals.append(
            number(sf1.get("mean_true_lddt_protein"))
            if has_truth else float("nan"))
        share_block = get_path(
            rungs, key, "uncertainty", "epistemic_share") or {}
        share_vals.append(number(share_block.get("median")))
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.14,
        specs=[[{"secondary_y": True}, {}]],
        subplot_titles=(
            "2a · Shift ladder: quality & epistemic share",
            "2b · OOD AUROC (decisive shift pairs)",
        ),
    )
    fig.add_trace(go.Bar(
        x=x_labels, y=share_vals, name="Deep Epistemic Share (%)",
        marker_color="rgba(43,108,176,0.28)",
        marker_line_color="#2b6cb0", marker_line_width=1,
        hovertemplate=(
            "Epistemic share<br>%{x}<br>%{y:.1f}%<extra></extra>"),
    ), row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(
        x=x_labels, y=plddt_vals, mode="lines+markers",
        name="pLDDT SF1 (predicted)",
        line=dict(color="#805ad5", width=2.4),
        marker=dict(size=8, color="#805ad5"),
        hovertemplate=(
            "pLDDT SF1<br>%{x}<br>%{y:.3f}<extra></extra>"),
    ), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(
        x=x_labels, y=true_vals, mode="lines+markers",
        name="True Hard lDDT",
        line=dict(color="#2f855a", width=2.4),
        marker=dict(size=8, color="#2f855a"),
        hovertemplate=(
            "True Hard lDDT<br>%{x}<br>%{y:.3f}<extra></extra>"),
    ), row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="pLDDT / Hard lDDT", range=[0.0, 1.05],
        row=1, col=1, secondary_y=False)
    fig.update_yaxes(
        title_text="Epistemic share (%)", range=[0.0, 100.0],
        row=1, col=1, secondary_y=True)

    pairs = _ood_pair_map(shift_summary)
    subsets = get_path(shift_summary, "ood_auroc", "near_ood_subsets") or {}
    diag_auroc = get_path(
        diag, "shift_ladder", "ood_auroc", "id_all") or {}
    plddt_keys = (
        "ID_vs_NearOOD_Solved", "ID_vs_NearOOD", "ID_vs_DeNovo",
        "ID_vs_Shuffled",
    )
    pair_labels = (
        "ID vs.<br>Solved Near-OOD", "ID vs.<br>Near-OOD",
        "ID vs.<br>De Novo", "ID vs.<br>Shuffled",
    )

    def _score_block(which: str) -> Mapping[str, Any]:
        if which == "solved":
            block = subsets.get("near_ood_solved") or {}
            return block.get("scores") or {}
        if which == "near":
            item = pairs.get(("id", "near_ood")) or {}
            return item.get("scores") or {}
        if which == "denovo":
            item = pairs.get(("id", "denovo")) or {}
            return item.get("scores") or {}
        item = pairs.get(("id", "shuffled")) or {}
        return item.get("scores") or {}

    blocks = [
        _score_block(k) for k in ("solved", "near", "denovo", "shuffled")
    ]
    plddt_series = [
        number((diag_auroc.get("plddt_sf1") or {}).get(key))
        for key in plddt_keys
    ]
    for score_key, name, color in (
        ("epistemic_share", "Deep Epi Share", "#2b6cb0"),
        ("global_epistemic", "Deep Global Epi", "#63b3ed"),
        ("global_aleatoric", "Deep Global Ale", "#e67e22"),
        ("plddt_sf1", "pLDDT SF1", "#805ad5"),
    ):
        if score_key == "plddt_sf1":
            values = plddt_series
        else:
            values = [
                number((block.get(score_key) or {}).get("auroc"))
                for block in blocks
            ]
        error_y = None
        if score_key != "plddt_sf1":
            plus: list[float] = []
            minus: list[float] = []
            for block, value in zip(blocks, values, strict=True):
                ci = (block.get(score_key) or {}).get("ci") or []
                if isinstance(ci, (list, tuple)) and len(ci) >= 2:
                    lo, hi = number(ci[0]), number(ci[1])
                    plus.append(max(hi - value, 0.0))
                    minus.append(max(value - lo, 0.0))
                else:
                    plus.append(0.0)
                    minus.append(0.0)
            error_y = dict(
                type="data", array=plus, arrayminus=minus,
                color="#4a5568", thickness=1.2, width=3)
        fig.add_trace(go.Bar(
            x=pair_labels, y=values, name=name, marker_color=color,
            error_y=error_y,
            hovertemplate=(
                f"{name}<br>%{{x}}<br>AUROC=%{{y:.3f}}<extra></extra>"),
        ), row=1, col=2)
    fig.add_hline(
        y=0.5, line=dict(color="#8b95a3", width=1.2, dash="dash"),
        row=1, col=2)
    fig.update_yaxes(
        title_text="OOD AUROC", range=[0.0, 1.05], row=1, col=2)
    fig.update_xaxes(
        tickangle=0, tickfont=dict(size=10), row=1, col=2)
    _base_layout(fig, height=520, legend_y=-0.28)
    fig.update_layout(
        barmode="group",
        margin=dict(l=62, r=22, t=72, b=124),
        legend=dict(
            orientation="h", yanchor="top", y=-0.22,
            xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    return fig


def _shift_summary_table(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
) -> str:
    rungs = shift_summary.get("rungs") or {}
    rows: list[list[str]] = []
    for key in _RUNG_KEYS:
        profile = rungs.get(key) or {}
        has_truth = bool(profile.get("has_truth"))
        acc = profile.get("accuracy") or {}
        unc = profile.get("uncertainty") or {}
        cal = profile.get("error_calibration") or {}
        epi = number(get_path(unc, "global_epistemic", "median"))
        ale = number(get_path(unc, "global_aleatoric", "median"))
        share = number(get_path(unc, "epistemic_share", "median"))
        sf1 = _plddt_rung_block(diag, key, "sf1")
        plddt_mean = number(sf1.get("mean_plddt_protein"))
        bias = number(sf1.get("signed_bias_residue"))
        if np.isfinite(bias) and np.isfinite(plddt_mean):
            plddt_cell = (
                f"{fmt(plddt_mean, 3)} ({signed(bias, 3)})")
        else:
            plddt_cell = fmt(plddt_mean, 3)
        rows.append([
            f"{_RUNG_LABELS[key]} ({profile.get('n', '—')})",
            fmt(acc.get("tm_ens_medoid"), 3) if has_truth else "—",
            fmt(acc.get("lddt_ca_hard_mean"), 3) if has_truth else "—",
            f"{fmt(epi, 3)} / {fmt(ale, 3)}",
            f"{fmt(share, 1)}%" if np.isfinite(share) else "—",
            (f"{fmt(cal.get('across_protein_rho_epi_vs_tm_err'), 3)} / "
             f"{fmt(cal.get('pooled_residue_rho_local_epi_vs_lddt_err'), 3)}"
             if has_truth else "—"),
            plddt_cell,
        ])
    id_ece = number(
        _plddt_rung_block(diag, "id", "sf1").get("ece10_residue"))
    near_ece = number(
        _plddt_rung_block(diag, "near_ood", "sf1").get("ece10_residue"))
    denovo_ece = number(
        _plddt_rung_block(diag, "denovo", "sf1").get("ece10_residue"))
    return render_summary_table(
        "Table 3 — Compact 4-Rung Shift & pLDDT Bias Summary",
        [
            "Rung (N)", "TM Medoid", "Hard lDDT-Cα",
            "Global Epi / Ale (Å²)", "Epi Share (%)",
            "Error ρ (Prot / Res)", "pLDDT SF1 (Bias)",
        ],
        rows,
        note=(
            "Rungs: length-matched ID train subset, Near-OOD valid, "
            "Post-2023 De Novo far-OOD and the unphysical shuffled "
            "control (ground-truth-free). Global variances are per-protein "
            "medians of unbiased estimators (Å²); pLDDT SF1 entries show "
            "the protein-level mean and residue-level signed bias. "
            "pLDDT SF1 overconfidence on OOD is one-sided: 10-bin ECE "
            f"{fmt(id_ece, 3)} / {fmt(near_ece, 3)} / "
            f"{fmt(denovo_ece, 3)} on ID / Near-OOD / De Novo matches the "
            "signed bias. Full Local NLL and AUROC remain in "
            "shift_ladder_summary.json."),
    )


def _build_section_three(
    shift_summary: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
) -> str:
    figure = _shift_contrast_figure(shift_summary, diag)
    table = _shift_summary_table(shift_summary, diag)
    return render_section(
        "shift-disentanglement",
        "3 · Distribution-Shift Disentanglement (τ = 1.0)",
        figure_card(
            figure, div_id="fig-shift-contrast",
            note=(
                "Panel 2a contrasts rising deep-ensemble epistemic share "
                "against a flat, overconfident pLDDT SF1 profile while "
                "true Hard lDDT falls on Near-OOD and De Novo chains "
                "(pLDDT only drops on the unphysical shuffled control). "
                "Panel 2b reports AUROC with 95% bootstrap CIs on the "
                "four decisive shift pairs."),
        ) + table,
    )


# ---------------------------------------------------------------------------
# Section 4 — UQ baselines benchmark & shift overconfidence
# ---------------------------------------------------------------------------


def _baseline_summary(
    summary: Mapping[str, Any], key: str
) -> Mapping[str, Any]:
    entry = get_path(summary, "methods", key)
    if not isinstance(entry, Mapping):
        return {}
    block = entry.get("summary")
    return block if isinstance(block, Mapping) else {}


def _oracle_from_csv(path: Path) -> float:
    if not path.is_file():
        return float("nan")
    values: list[float] = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            raw = row.get("tm_oracle")
            if raw is None:
                continue
            value = number(raw)
            if np.isfinite(value):
                values.append(value)
    return float(np.mean(values)) if values else float("nan")


def _baseline_calibration_cell(
    summary: Mapping[str, Any], key: str
) -> str:
    entry = get_path(summary, "methods", key) or {}
    family = entry.get("family")
    s = _baseline_summary(summary, key)
    if family == "plddt":
        ece = number(s.get("plddt_residue_ece"))
        return f"ECE {fmt(ece, 3)}" if np.isfinite(ece) else "—"
    nll = number(s.get("local_nll"))
    if not np.isfinite(nll):
        return "—"
    pi95 = number(s.get("local_nll_pi95"))
    if np.isfinite(pi95):
        return f"{fmt(nll, 3)} [{100.0 * pi95:.1f}%]"
    return fmt(nll, 3)


def _master_benchmark_table(
    comparison: Mapping[str, Any],
    *,
    deep_oracle: float,
    mc_oracle: float,
    sm_std: Mapping[str, Any],
) -> str:
    rows: list[list[str]] = []
    for key, label in _BASELINE_ROWS:
        entry = get_path(comparison, "methods", key)
        if not isinstance(entry, Mapping):
            continue
        s = _baseline_summary(comparison, key)
        oracle = float("nan")
        if key == "deep_ensemble":
            oracle = deep_oracle
        elif key == "single_model":
            oracle = number(sm_std.get("tm_oracle_250"))
        elif key == "mc_dropout":
            oracle = mc_oracle
        selected = fmt(s.get("tm_selected"), 3)
        tm_cell = (
            f"{selected} ({fmt(oracle, 3)})"
            if np.isfinite(oracle) else selected)
        rows.append([
            label,
            tm_cell,
            fmt(s.get("across_protein_rho"), 3),
            fmt(s.get("pooled_residue_rho"), 3),
            fmt(s.get("retained_tm_80"), 3),
            fmt(s.get("auroc_tm50"), 3),
            _baseline_calibration_cell(comparison, key),
        ])
    k1 = _baseline_summary(comparison, "plddt_sf1_k1")
    deep = _baseline_summary(comparison, "deep_ensemble")
    single = _baseline_summary(comparison, "single_model")
    mc = _baseline_summary(comparison, "mc_dropout")
    sf1 = _baseline_summary(comparison, "plddt_sf1_k25")
    within = np.asarray([
        number(single.get("within_chain_median_rho")),
        number(mc.get("within_chain_median_rho")),
        number(sf1.get("within_chain_median_rho")),
    ], dtype=np.float64)
    within = within[np.isfinite(within)]
    if within.size:
        within_text = f"{fmt(within.min(), 3)}–{fmt(within.max(), 3)}"
    else:
        within_text = "—"
    tm_pool = np.asarray([
        number(deep.get("tm_mean")),
        number(single.get("tm_mean")),
        number(sf1.get("tm_mean")),
    ], dtype=np.float64)
    tm_pool = tm_pool[np.isfinite(tm_pool)]
    if tm_pool.size:
        tm_range = f"{fmt(tm_pool.min(), 3)}–{fmt(tm_pool.max(), 3)}"
    else:
        tm_range = "—"
    return render_summary_table(
        "Table 4 — Master UQ Benchmark (valid, τ = 1.0, N = 174)",
        [
            "Method", "TM Selected (Oracle-250)", "Protein ρ",
            "Pooled Res ρ", "Retained TM @ 80%", "AUROC (TM < 0.5)",
            "Calibration",
        ],
        rows,
        note=(
            "TM Selected is the ensemble/medoid or pLDDT-selected draw; "
            "Oracle-250 appears in parentheses where available. "
            "Calibration column: distance-UQ rows show Local Gaussian NLL "
            "[95% PI coverage]; pLDDT rows show 10-bin residue ECE. "
            "pLDDT SF1 (K=1) single-shot: Protein ρ "
            f"{fmt(k1.get('across_protein_rho'), 3)}, Pooled Res ρ "
            f"{fmt(k1.get('pooled_residue_rho'), 3)}, AUROC "
            f"{fmt(k1.get('auroc_tm50'), 3)}, ECE "
            f"{fmt(k1.get('plddt_residue_ece'), 3)}. Within-Chain ρ "
            "tracks Pooled Res ρ identically ("
            f"{fmt(deep.get('within_chain_median_rho'), 3)} Deep Ensemble "
            f"vs. {within_text} baselines); MC Dropout shows a slight "
            "accuracy dip (TM Mean "
            f"{fmt(mc.get('tm_mean'), 3)} vs. {tm_range})."),
    )


def _baseline_callout_bullets(
    comparison: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
) -> list[str]:
    paired = comparison.get("paired_bootstrap") or {}
    parts: list[str] = []
    for key, label in (
        ("deep_vs_single_model", "Single-Model"),
        ("deep_vs_mc_dropout", "MC Dropout"),
        ("deep_vs_plddt_sf1_k25", "pLDDT SF1 K=25"),
        ("deep_vs_plddt_sf2_k25", "pLDDT SF2 K=25"),
    ):
        item = (paired.get(key) or {}).get("metrics") or {}
        rho = item.get("across_protein_rho") or {}
        pooled = item.get("pooled_residue_rho") or {}
        parts.append(
            f"{label}: Δ protein ρ {signed(rho.get('delta'), 3)} "
            f"[{_ci_text(rho.get('ci'))}], Δ pooled ρ "
            f"{signed(pooled.get('delta'), 3)} "
            f"[{_ci_text(pooled.get('ci'))}]")
    bullet_a = (
        "Paired protein bootstrap vs Deep Ensemble — " + "; ".join(parts)
        + "."
    )
    rerank = get_path(
        diag, "reranking", "within_protein_rank_correlations") or {}

    def _rho(head: str, setting: str) -> float:
        return number(get_path(
            rerank, head, setting, "rho_tm", "mean"))

    bullet_b = (
        "Same-model K=250 vs cross-member reranking rules out latent "
        "mismatch: within-protein ρ(TM) "
        f"{fmt(_rho('sf1', 'single_model_k250'), 3)} (SF1 own draws) vs "
        f"{fmt(_rho('sf1', 'deep_ensemble_250'), 3)} cross-member "
        f"(SF2 {fmt(_rho('sf2', 'single_model_k250'), 3)} vs "
        f"{fmt(_rho('sf2', 'deep_ensemble_250'), 3)})."
    )
    ablations = get_path(
        diag, "sf2_ablations", "valid_k25_metrics") or {}
    pair = ablations.get("sf2_pair") or {}
    flow = ablations.get("sf2_flow_only") or {}
    bullet_c = (
        "SF2 h_enc-removal ablation (sf2_flow_only) confirms sequence-"
        "memorization shortcut overfitting: protein ρ "
        f"{fmt(pair.get('protein_rho'), 3)} → "
        f"{fmt(flow.get('protein_rho'), 3)}, AUROC(TM<0.5) "
        f"{fmt(pair.get('auroc_tm50'), 3)} → "
        f"{fmt(flow.get('auroc_tm50'), 3)}."
    )
    return [bullet_a, bullet_b, bullet_c]


def _baseline_utility_figure(
    comparison: Mapping[str, Any],
    reliability: Sequence[Mapping[str, Any]],
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.11,
        subplot_titles=(
            "3a · Protein risk–coverage (τ = 1.0)",
            "3b · pLDDT SF1 reliability across shift regimes",
        ),
    )
    for key, label, color in _RISK_METHODS:
        curves = get_path(
            comparison, "methods", key, "curves", "protein")
        cov, risk = _pair_curve(curves)
        if not cov:
            continue
        fig.add_trace(go.Scatter(
            x=cov, y=risk, mode="lines", name=label,
            line=dict(color=color, width=2.2),
            hovertemplate=(
                f"{label}<br>coverage=%{{x:.2f}}"
                "<br>selective risk=%{y:.3f}<extra></extra>"),
        ), row=1, col=1)
    random_oracle = comparison.get("random_oracle_curves") or {}
    for kind, label, color, dash in (
        ("random", "Random", "#a0aec0", "dot"),
        ("oracle", "Oracle", "#1a202c", "dash"),
    ):
        cov, risk = _pair_curve(
            (random_oracle.get("protein") or {}).get(kind))
        if not cov:
            continue
        fig.add_trace(go.Scatter(
            x=cov, y=risk, mode="lines", name=label,
            line=dict(color=color, width=1.7, dash=dash),
            hovertemplate=(
                f"{label}<br>coverage=%{{x:.2f}}"
                "<br>selective risk=%{y:.3f}<extra></extra>"),
        ), row=1, col=1)
    fig.update_xaxes(
        title_text="Coverage", range=[0.0, 1.0], row=1, col=1)
    fig.update_yaxes(
        title_text="Selective risk (1 − TM Mean, lower is better)",
        row=1, col=1)

    colors = {
        "ID": "#2b6cb0", "Near-OOD": "#dd6b20", "De Novo": "#805ad5",
    }
    ann_lines: list[str] = []
    for regime in reliability:
        label = str(regime["label"])
        color = colors.get(label, "#4a5568")
        pred = np.asarray(regime["pred"], dtype=np.float64)
        true = np.asarray(regime["true"], dtype=np.float64)
        keep = np.isfinite(pred) & np.isfinite(true)
        pred = pred[keep]
        true = true[keep]
        if pred.size == 0:
            continue
        fig.add_trace(go.Scatter(
            x=pred, y=true, mode="markers", showlegend=False,
            marker=dict(size=4.5, color=color, opacity=0.35),
            hovertemplate=(
                f"{label}<br>predicted pLDDT=%{{x:.3f}}"
                "<br>observed Hard lDDT=%{y:.3f}<extra></extra>"),
        ), row=1, col=2)
        edges = np.linspace(0.0, 1.0, 11)
        bx: list[float] = []
        by: list[float] = []
        for idx in range(10):
            lo, hi = edges[idx], edges[idx + 1]
            sel = (
                (pred >= lo) & (pred <= hi) if idx == 9
                else (pred >= lo) & (pred < hi)
            )
            if int(sel.sum()) == 0:
                continue
            bx.append(float(pred[sel].mean()))
            by.append(float(true[sel].mean()))
        if bx:
            fig.add_trace(go.Scatter(
                x=bx, y=by, mode="lines+markers", name=label,
                line=dict(color=color, width=2.2),
                marker=dict(size=6, color=color),
                hovertemplate=(
                    f"{label}<br>bin pred=%{{x:.3f}}"
                    "<br>bin observed=%{y:.3f}<extra></extra>"),
            ), row=1, col=2)
        ann_lines.append(
            f"{label} (n={regime['n']}): "
            f"bias {signed(regime.get('bias'), 3)} · "
            f"ECE {fmt(regime.get('ece'), 3)}")
    fig.add_trace(go.Scatter(
        x=[0.0, 1.0], y=[0.0, 1.0], mode="lines", name="Identity",
        showlegend=False, hoverinfo="skip",
        line=dict(color="#1a202c", width=1.3, dash="dash"),
    ), row=1, col=2)
    if ann_lines:
        fig.add_annotation(
            x=0.02, y=0.98, xref="x2 domain", yref="y2 domain",
            xanchor="left", yanchor="top", showarrow=False,
            align="left", text="<br>".join(ann_lines),
            font=dict(size=9.5, color="#3b4252"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#d8dee9", borderwidth=1, borderpad=4)
    fig.update_xaxes(
        title_text="Predicted pLDDT SF1", range=[0.0, 1.05],
        row=1, col=2)
    fig.update_yaxes(
        title_text="Observed Hard lDDT-Cα", range=[0.0, 1.05],
        row=1, col=2)
    _base_layout(fig, height=500, legend_y=-0.26)
    fig.update_layout(
        margin=dict(l=62, r=22, t=56, b=120),
        legend=dict(
            orientation="h", yanchor="top", y=-0.20,
            xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    return fig


def _build_section_four(
    comparison: Mapping[str, Any],
    diag: Mapping[str, Any] | None,
    reliability: Sequence[Mapping[str, Any]],
    *,
    deep_oracle: float,
    mc_oracle: float,
    sm_std: Mapping[str, Any],
) -> str:
    table = _master_benchmark_table(
        comparison,
        deep_oracle=deep_oracle,
        mc_oracle=mc_oracle,
        sm_std=sm_std,
    )
    callout = render_callout(
        "Baselines — key statistical checks",
        _baseline_callout_bullets(comparison, diag),
    )
    figure = _baseline_utility_figure(comparison, reliability)
    return render_section(
        "uq-baselines",
        "4 · UQ Baselines Benchmark & Shift Overconfidence (valid, τ = 1.0)",
        table + callout + figure_card(
            figure, div_id="fig-baseline-utility",
            note=(
                "Panel 3a overlays protein risk–coverage curves for all "
                "baselines against random and oracle sortings. Panel 3b "
                "plots per-protein predicted pLDDT SF1 against observed "
                "Hard lDDT-Cα with 10-bin binned means per shift regime; "
                "annotation values are canonical residue-level signed bias "
                "and 10-bin ECE."),
        ),
    )


# ---------------------------------------------------------------------------
# Section 5 — Physical manifestation, SUMO-1 & locality blind spot
# ---------------------------------------------------------------------------


def _contiguous_runs(mask: Sequence[bool]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _mechanistic_figure(
    autopsy: Mapping[str, Any],
    sumo_doc: Mapping[str, Any],
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.16,
        subplot_titles=(
            "4a · Locality blind spot (τ = 1.0)",
            "4b · SUMO-1 (1A5R) flexibility profile (τ = 1.0)",
        ),
    )
    proteins = list(autopsy.get("proteins") or [])
    xs = np.array([number(p.get("rg_over_L13")) for p in proteins])
    ys = np.array([1.0 - number(p.get("tm_mean")) for p in proteins])
    colors = np.array([number(p.get("hard_lddt")) for p in proteins])
    keep = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(colors)
    hover = []
    for p in proteins:
        stem = Path(str(p.get("id", ""))).stem
        hover.append(
            f"{stem} · Chain {p.get('chain', '')} · L={p.get('L', '')}"
            f"<br>TM Mean {fmt(p.get('tm_mean'), 3)} · Hard lDDT "
            f"{fmt(p.get('hard_lddt'), 3)}"
            f"<br>Global Epi {fmt(p.get('global_epi'), 3)} Å² · "
            f"Within-chain ρ {fmt(p.get('within_chain_rho_lddt'), 3)}"
            f"<br>Rg/L^(1/3) {fmt(p.get('rg_over_L13'), 2)} Å"
            "<extra></extra>")
    fig.add_trace(go.Scatter(
        x=xs[keep], y=ys[keep], mode="markers", name="Valid chains",
        text=[hover[i] for i in range(len(proteins)) if keep[i]],
        hovertemplate="%{text}",
        marker=dict(
            size=7, color=colors[keep], colorscale="Viridis",
            cmin=0.0, cmax=1.0, showscale=True,
            colorbar=dict(
                title=dict(text="Hard lDDT", side="top"),
                x=0.425, xanchor="left", len=0.70, thickness=10),
            line=dict(color="white", width=0.5), opacity=0.85),
    ), row=1, col=1)
    median = number(get_path(autopsy, "medians", "median_rg_over_L13"))
    if np.isfinite(median):
        fig.add_vline(
            x=median,
            line=dict(color="#8b95a3", width=1.5, dash="dash"),
            row=1, col=1)
    for i, rec in enumerate(proteins):
        if not keep[i]:
            continue
        stem = Path(str(rec.get("id", ""))).stem
        if stem in ("3g2b-1", "7vz2-1"):
            ax = 26 if stem == "3g2b-1" else -58
            ay = -24 if stem == "3g2b-1" else 26
            fig.add_annotation(
                x=xs[i], y=ys[i], text=stem, showarrow=True,
                arrowhead=2, arrowwidth=1, arrowcolor="#1c2430",
                ax=ax, ay=ay, font=dict(size=10, color="#1c2430"),
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor="#cbd5e1", borderwidth=1,
                row=1, col=1)
    fig.update_xaxes(
        title_text="Compactness Rg / L^(1/3) (Å)", row=1, col=1)
    fig.update_yaxes(
        title_text="Global fold error (1 − TM Mean)",
        range=[-0.02, 1.02], row=1, col=1)

    conditions = sumo_doc.get("tau_conditions") or {}
    cond = conditions.get("1") or conditions.get("1.0") or {}
    if not cond and conditions:
        key = sorted(conditions, key=lambda item: float(item))[0]
        cond = conditions.get(key) or {}
    profiles = cond.get("profiles") or {}
    residue_ids = np.asarray(
        sumo_doc.get("residue_index") or [], dtype=np.float64)
    nmr_var = np.asarray(
        sumo_doc.get("nmr_local_variance") or [], dtype=np.float64)
    ale = np.asarray(
        profiles.get("local_aleatoric") or [], dtype=np.float64)
    epi = np.asarray(
        profiles.get("local_epistemic") or [], dtype=np.float64)
    if residue_ids.size == 0:
        residue_ids = np.arange(1, nmr_var.size + 1, dtype=np.float64)
    for vals, label, color, dash in (
        (nmr_var, "NMR local variance", "#2b6cb0", "dot"),
        (ale, "Local Aleatoric (U)", "#dd6b20", "solid"),
        (epi, "Local Epistemic (U)", "#805ad5", "solid"),
    ):
        if vals.size != residue_ids.size:
            continue
        ys_log = np.where(vals > 0, vals, np.nan)
        fig.add_trace(go.Scatter(
            x=residue_ids, y=ys_log, mode="lines", name=label,
            line=dict(color=color, width=1.9, dash=dash),
            hovertemplate=(
                f"{label}<br>residue %{{x}}<br>%{{y:.4f}} Å²"
                "<extra></extra>"),
        ), row=1, col=2)
    rigid = [bool(v) for v in (sumo_doc.get("rigid_core_mask") or [])]
    flex = [bool(v) for v in (sumo_doc.get("flexible_mask") or [])]
    for mask, color in (
        (rigid, "rgba(43,108,176,0.25)"),
        (flex, "rgba(221,107,32,0.30)"),
    ):
        for start, end in _contiguous_runs(mask):
            if start >= residue_ids.size or end >= residue_ids.size:
                continue
            fig.add_vrect(
                x0=float(residue_ids[start]) - 0.5,
                x1=float(residue_ids[end]) + 0.5,
                fillcolor=color, line_width=0, layer="below",
                row=1, col=2)
    fig.update_xaxes(title_text="Residue index", row=1, col=2)
    sumo_ticks = _log_tick_values(
        list(nmr_var) + list(ale) + list(epi), factor=1.8)
    sumo_yaxis: dict[str, Any] = {
        "type": "log", "title_text": "Local variance (Å², log)",
    }
    if sumo_ticks:
        sumo_yaxis.update({
            "tickmode": "array", "tickvals": sumo_ticks,
            "ticktext": [f"{t:g}" for t in sumo_ticks],
        })
    fig.update_yaxes(row=1, col=2, **sumo_yaxis)
    _base_layout(fig, height=520, legend_y=-0.26)
    fig.update_layout(
        margin=dict(l=62, r=22, t=72, b=120),
        legend=dict(
            orientation="h", yanchor="top", y=-0.20,
            xanchor="left", x=0.0, font=dict(size=10.5)),
    )
    return fig


def _stem_key(value: Any) -> str:
    return Path(str(value)).stem.lower()


def _rank_percentile(values: Any, value: Any) -> float:
    raw = [] if values is None else values
    arr = np.asarray(
        [number(item) for item in raw], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    target = number(value)
    if arr.size == 0 or not np.isfinite(target):
        return float("nan")
    return float((arr <= target).mean())


def _load_single_spreads(
    baselines_dir: Path,
) -> tuple[dict[str, float], np.ndarray]:
    path = baselines_dir / "single_model_k250" / "samples.npz"
    empty = np.zeros(0, dtype=np.float64)
    if not path.is_file():
        return {}, empty
    from .protein_viewer import _single_model_uncertainty

    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        if not {"coords", "valid", "ids"} <= files:
            return {}, empty
        coords = np.asarray(data["coords"], dtype=np.float64)
        valid = np.asarray(data["valid"]) > 0
        ids = [str(item) for item in data["ids"]]
    by_stem: dict[str, float] = {}
    ordered: list[float] = []
    for idx, ident in enumerate(ids):
        mask = valid[idx]
        if not bool(mask.any()):
            value = float("nan")
        else:
            _, global_ale = _single_model_uncertainty(
                coords[idx][:, mask])
            value = float(global_ale)
        by_stem[_stem_key(ident)] = value
        ordered.append(value)
    return by_stem, np.asarray(ordered, dtype=np.float64)


def _load_mc_values(
    baselines_dir: Path,
) -> tuple[dict[str, float], np.ndarray]:
    path = (
        baselines_dir / "mc_dropout_m10_k25"
        / "ensemble_per_protein.csv")
    empty = np.zeros(0, dtype=np.float64)
    if not path.is_file():
        return {}, empty
    by_stem: dict[str, float] = {}
    ordered: list[float] = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or [])
        if not {"id", "epistemic_global_unbiased"} <= fields:
            return {}, empty
        for row in reader:
            stem = _stem_key(row.get("id", ""))
            if not stem:
                continue
            value = number(row.get("epistemic_global_unbiased"))
            by_stem[stem] = value
            ordered.append(value)
    return by_stem, np.asarray(ordered, dtype=np.float64)


def _load_plddt_proteins(
    plddt_dir: Path | None, baselines_dir: Path
) -> tuple[dict[str, tuple[float, float]], np.ndarray, np.ndarray]:
    empty = np.zeros(0, dtype=np.float64)
    path = _find_plddt_valid(plddt_dir, baselines_dir)
    if path is None or not path.is_file():
        return {}, empty, empty
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        if "ids" not in files:
            return {}, empty, empty
        ids = [str(item) for item in data["ids"]]
        sf1 = (
            np.asarray(data["sf1_plddt_prot_k25"], dtype=np.float64)
            if "sf1_plddt_prot_k25" in files else None)
        sf2 = (
            np.asarray(data["sf2_plddt_prot_k25"], dtype=np.float64)
            if "sf2_plddt_prot_k25" in files else None)
    by_stem: dict[str, tuple[float, float]] = {}
    for idx, ident in enumerate(ids):
        value1 = (
            float(sf1[idx])
            if sf1 is not None and idx < sf1.size else float("nan"))
        value2 = (
            float(sf2[idx])
            if sf2 is not None and idx < sf2.size else float("nan"))
        by_stem[_stem_key(ident)] = (value1, value2)
    sf1_unc = (
        1.0 - sf1 if sf1 is not None else np.full(len(ids), np.nan))
    sf2_unc = (
        1.0 - sf2 if sf2 is not None else np.full(len(ids), np.nan))
    return by_stem, sf1_unc, sf2_unc


def _pick_compact_globular_failure(
    autopsy: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    proteins = [
        item for item in (autopsy.get("proteins") or [])
        if isinstance(item, Mapping)
    ]
    median_rg = number(get_path(
        autopsy, "medians", "median_rg_over_L13"))
    if not proteins or not np.isfinite(median_rg):
        return None
    deep_epi = np.asarray([
        number(item.get("global_epi")) for item in proteins
    ], dtype=np.float64)
    candidates: list[tuple[float, str, Mapping[str, Any]]] = []
    for item in proteins:
        stem = _stem_key(item.get("id", ""))
        tm = number(item.get("tm_mean"))
        rg = number(item.get("rg_over_L13"))
        if not np.isfinite(tm) or tm >= 0.50:
            continue
        if not np.isfinite(rg) or abs(rg - median_rg) > 0.50:
            continue
        if stem == "4x8w-3":
            continue
        pct = _rank_percentile(deep_epi, item.get("global_epi"))
        if not np.isfinite(pct) or pct < 0.75:
            continue
        candidates.append((tm, stem, item))
    if not candidates:
        return None
    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    return candidates[0][2]


def _failure_table(
    autopsy: Mapping[str, Any],
    comparison: Mapping[str, Any],
    *,
    baselines_dir: Path,
    plddt_dir: Path | None,
) -> str:
    failure_block = comparison.get("failures") or {}
    failure_rows: dict[str, Mapping[str, Any]] = {}
    for row in failure_block.get("rows") or []:
        if isinstance(row, Mapping):
            failure_rows[_stem_key(row.get("id", ""))] = row
    autopsy_rows: dict[str, Mapping[str, Any]] = {}
    for item in autopsy.get("proteins") or []:
        if isinstance(item, Mapping):
            autopsy_rows[_stem_key(item.get("id", ""))] = item
    deep_vals = np.asarray([
        number(item.get("global_epi"))
        for item in autopsy_rows.values()
    ], dtype=np.float64)
    single_map, single_vals = _load_single_spreads(baselines_dir)
    mc_map, mc_vals = _load_mc_values(baselines_dir)
    plddt_map, sf1_unc, sf2_unc = _load_plddt_proteins(
        plddt_dir, baselines_dir)
    candidate = _pick_compact_globular_failure(autopsy)
    targets: list[tuple[str, str]] = [
        ("3g2b-1", "extended blind spot"),
        ("7vz2-1", "extended blind spot"),
        ("4x8w-3", "globular failure"),
    ]
    candidate_stem = ""
    if candidate is not None:
        candidate_stem = _stem_key(candidate.get("id", ""))
        if candidate_stem:
            targets.append((candidate_stem, "globular failure"))

    def _first(*values: Any) -> float:
        for value in values:
            numeric = number(value)
            if np.isfinite(numeric):
                return numeric
        return float("nan")

    def _method(row: Mapping[str, Any] | None, key: str) -> Mapping[str, Any]:
        if row is None:
            return {}
        entry = get_path(row, "methods", key)
        return entry if isinstance(entry, Mapping) else {}

    rows: list[list[str]] = []
    for stem, type_label in targets:
        rec = autopsy_rows.get(stem)
        frow = failure_rows.get(stem)
        if rec is None and frow is None:
            continue
        tm = _first(
            rec.get("tm_mean") if rec else None,
            frow.get("tm_mean") if frow else None)
        hard = _first(
            rec.get("hard_lddt") if rec else None,
            frow.get("hard_lddt") if frow else None)
        chain = (
            str(rec.get("chain")) if rec is not None
            else str(frow.get("chain", "")) if frow is not None else "")
        length = _first(
            rec.get("L") if rec else None,
            frow.get("length") if frow else None)
        length_text = f"{int(length)}" if np.isfinite(length) else "—"
        deep_epi = _first(
            rec.get("global_epi") if rec else None,
            _method(frow, "deep_ensemble").get("global_epistemic"))
        deep_ale = _first(
            rec.get("global_ale") if rec else None,
            _method(frow, "deep_ensemble").get("global_aleatoric"))
        single_val = _first(
            single_map.get(stem),
            _method(frow, "single_model").get("uncertainty"))
        sf1, sf2 = plddt_map.get(stem, (float("nan"), float("nan")))
        if not np.isfinite(sf1):
            sf1 = _first(_method(frow, "plddt_sf1_k25").get("plddt_protein"))
        if not np.isfinite(sf2):
            sf2 = _first(_method(frow, "plddt_sf2_k25").get("plddt_protein"))
        mc_val = _first(
            mc_map.get(stem),
            _method(frow, "mc_dropout").get("uncertainty"))

        def _flagged(
            key: str, values: np.ndarray, value: float,
        ) -> bool:
            entry = _method(frow, key)
            if "flagged" in entry:
                return bool(entry.get("flagged"))
            pct = _rank_percentile(values, value)
            return bool(np.isfinite(pct) and pct >= 0.75)

        flags: list[str] = []
        if _flagged("deep_ensemble", deep_vals, deep_epi):
            flags.append("Deep")
        if _flagged("single_model", single_vals, single_val):
            flags.append("Single")
        if _flagged("mc_dropout", mc_vals, mc_val):
            flags.append("MC")
        if _flagged("plddt_sf1_k25", sf1_unc, 1.0 - sf1):
            flags.append("SF1")
        if _flagged("plddt_sf2_k25", sf2_unc, 1.0 - sf2):
            flags.append("SF2")
        rows.append([
            f"{stem} · {chain} (L={length_text}, {type_label})",
            _cell_pair(tm, hard),
            _cell_pair(deep_epi, deep_ale),
            fmt(single_val, 3),
            _cell_pair(sf1, sf2),
            ", ".join(flags) if flags else "—",
        ])
    globular_names = "4x8w-3"
    if candidate_stem:
        globular_names += f" and {candidate_stem}"
    return render_summary_table(
        "Table 5a — Extended-Chain Blind Spot vs. Flagged Globular "
        "Failures (τ = 1.0)",
        [
            "Protein (L, Type)", "TM / Hard lDDT-Cα",
            "Deep Epi / Ale", "Single Spread",
            "pLDDT SF1 / SF2", "Flagged (Top-25% Unc.)",
        ],
        rows,
        note=(
            "3g2b-1 and 7vz2-1 are extended-chain blind spots (low TM, "
            "high Hard lDDT-Cα, compactness beyond the median); "
            f"{globular_names} are compact globular failures (TM < 0.50) "
            "correctly flagged by Deep Ensemble and pLDDT. The additional "
            "failure is the lowest-TM compact candidate "
            "(|Rg/L^(1/3) − median| ≤ 0.5 Å) flagged by Deep Ensemble. "
            "Flagged = protein uncertainty in the top quartile "
            "(≥ 75th percentile) of the 174 valid proteins; labels list "
            "Deep / Single / MC / SF1 / SF2. Locked-Mask MC Dropout "
            "(column omitted) shows the same pattern, missing both "
            "extended blind spots while flagging the globular failures."),
    )


def _sumo_table(sumo_doc: Mapping[str, Any]) -> str:
    conditions = sumo_doc.get("tau_conditions") or {}
    keys = sorted(conditions, key=lambda item: float(item))
    ordered = [conditions.get(key) or {} for key in keys]
    first = ordered[0] if ordered else {}
    flex_ref = number(
        (first.get("flexible_tails") or {}).get("nmr_local_var_mean"))
    rigid_ref = number(
        (first.get("rigid_core") or {}).get("nmr_local_var_mean"))
    headers = [
        "τ", "ρ(NMR var, Ale)", "ρ(NMR var, Epi)",
        f"Flexible Tails Ale / Epi (NMR {fmt(flex_ref, 2)})",
        f"Rigid Core Ale / Epi (NMR {fmt(rigid_ref, 2)})",
        "Tail Epi Share",
    ]
    rows: list[list[str]] = []
    for cond in ordered:
        corr = cond.get("correlations") or {}
        flex = cond.get("flexible_tails") or {}
        rigid = cond.get("rigid_core") or {}
        rows.append([
            _tau_text(cond.get("tau")),
            fmt(corr.get("nmr_local_var_vs_local_aleatoric"), 3),
            fmt(corr.get("nmr_local_var_vs_local_epistemic"), 3),
            f"{fmt(flex.get('local_aleatoric_mean'), 3)} / "
            f"{fmt(flex.get('local_epistemic_mean'), 3)}",
            f"{fmt(rigid.get('local_aleatoric_mean'), 3)} / "
            f"{fmt(rigid.get('local_epistemic_mean'), 3)}",
            f"{fmt(flex.get('epistemic_share_pct'), 1)}%",
        ])
    mid = (
        conditions.get("1") or conditions.get("1.0")
        or (ordered[len(ordered) // 2] if ordered else {})
    )
    mid_corr = mid.get("correlations") or {}
    mid_flex = mid.get("flexible_tails") or {}
    tail_epi_seq = " → ".join(
        fmt((cond.get("flexible_tails") or {}).get(
            "local_epistemic_mean"), 3)
        for cond in ordered
    )
    share_seq = " → ".join(
        f"{fmt((cond.get('flexible_tails') or {}).get(
            'epistemic_share_pct'), 1)}%"
        for cond in ordered
    )
    return render_summary_table(
        "Table 5b — SUMO-1 (1A5R) Flexibility Summary — "
        "τ ∈ {0.01, 1.0, 1.5}",
        headers,
        rows,
        note=(
            "Flexible tails = top-25% experimental NMR RMSF residues; "
            "rigid core = bottom-50% iterative rigid-core residues. The "
            "80-residue rigid core of sf2_mini's SUMO-1 prediction matches "
            "its crystallographic training homolog 1tgz-B at TM ≈ 0.88, "
            "while the ~23 disordered N/C-terminal residues are unresolved "
            "in crystal structures and mobile in NMR. "
            "ρ(NMR RMSF, Ale / Epi) mirrors ρ(NMR var) "
            f"({fmt(mid_corr.get('nmr_rmsf_vs_local_aleatoric'), 3)} / "
            f"{fmt(mid_corr.get('nmr_rmsf_vs_local_epistemic'), 3)} at "
            "τ = 1.0). Warming from 0.01 → 1.0 → 1.5 unfreezes cold static "
            f"tail modes (tail epistemic {tail_epi_seq} Å², share "
            f"{share_seq}) into physical aleatoric motion "
            f"({fmt(mid_flex.get('local_aleatoric_mean'), 3)} vs. "
            f"experimental {fmt(mid_flex.get('nmr_local_var_mean'), 3)} "
            "Å² at τ = 1.0)."),
    )


def _case_links_html(cases_dir: Path, out_dir: Path) -> str:
    entries: list[tuple[str, str, str]] = []
    manifest = cases_dir / "manifest.json"
    if manifest.is_file():
        payload = read_json(manifest)
        for item in payload.get("cases") or []:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("href") or item.get("file") or "")
            if not name:
                continue
            label = str(item.get("label") or Path(name).stem)
            desc = str(item.get("description") or "")
            entries.append((label, name, desc))
    elif cases_dir.is_dir():
        for path in sorted(cases_dir.glob("*.html")):
            entries.append((path.stem, path.name, ""))
    if not entries:
        return (
            '<div class="card"><h3>Case-Study Viewers</h3>'
            '<p class="note">No case-study viewers generated yet.</p></div>'
        )
    links: list[str] = []
    for label, name, desc in entries:
        href = os.path.relpath(cases_dir / name, out_dir)
        desc_html = f" — {desc}" if desc else ""
        links.append(f'<li><a href="{href}">{label}</a>{desc_html}</li>')
    return (
        '<div class="card"><h3>Case-Study Viewers</h3>'
        '<ul class="case-links">' + "".join(links) + "</ul>"
        '<div class="note">Interactive per-protein pages generated by '
        'foldit.protein_viewer (3D superposition toggles and synchronized '
        '1D per-residue diagnostics).</div></div>'
    )


def _build_section_five(
    *,
    autopsy: Mapping[str, Any],
    sumo_doc: Mapping[str, Any],
    comparison: Mapping[str, Any],
    baselines_dir: Path,
    plddt_dir: Path | None,
    cases_dir: Path,
    out_dir: Path,
) -> str:
    figure = _mechanistic_figure(autopsy, sumo_doc)
    body = (
        figure_card(
            figure, div_id="fig-mechanistic",
            note=(
                "Panel 4a: chain compactness versus global fold error at "
                "τ = 1.0, colored by Hard lDDT-Cα; 3g2b-1 and 7vz2-1 mark "
                "the shared uncaptured-failure blind spot. Panel 4b: "
                "SUMO-1 (1A5R) experimental NMR local variance against "
                "predicted local aleatoric and epistemic profiles, with "
                "shaded rigid-core (blue) and flexible-tail (orange) "
                "regions."),
        )
        + _failure_table(
            autopsy,
            comparison,
            baselines_dir=baselines_dir,
            plddt_dir=plddt_dir,
        )
        + _sumo_table(sumo_doc)
        + _case_links_html(cases_dir, out_dir)
    )
    return render_section(
        "physical-locality",
        "5 · Physical Manifestation, SUMO-1 Flexibility & Shared Locality "
        "Blind Spot (τ = 1.0)",
        body,
    )


# ---------------------------------------------------------------------------
# Reliability data for Section 4 panel 3b
# ---------------------------------------------------------------------------


def _find_plddt_valid(
    plddt_dir: Path | None, baselines_dir: Path
) -> Path | None:
    candidates: list[Path] = []
    if plddt_dir is not None:
        candidates.extend([
            plddt_dir / "eval_valid" / "plddt_valid.npz",
            plddt_dir / "plddt_valid.npz",
        ])
    candidates.append(
        baselines_dir / "plddt_diagnostics"
        / "single_model_k250_eval" / "plddt_valid.npz")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _true_lddt_lookup(run_dir: Path) -> tuple[
    dict[tuple[str, str], float], dict[str, float], list[float]
]:
    path = run_dir / "model_00" / "samples.npz"
    if not path.is_file():
        return {}, {}, []
    with np.load(path, allow_pickle=False) as data:
        ids = [str(x) for x in data["ids"]]
        chains = [str(x) for x in data["chains"]]
        valid = np.asarray(data["valid"]) > 0
        lddt = np.asarray(data["lddt_hard"], dtype=np.float64)
    by_key: dict[tuple[str, str], float] = {}
    by_stem: dict[str, float] = {}
    ordered: list[float] = []
    for idx in range(len(ids)):
        mask = valid[idx]
        value = (
            float(np.nanmean(lddt[idx][:, mask]))
            if bool(mask.any()) else float("nan")
        )
        ordered.append(value)
        stem = Path(ids[idx]).stem.lower()
        by_key[(stem, chains[idx].upper())] = value
        by_stem.setdefault(stem, value)
    return by_key, by_stem, ordered


def _map_true_values(
    ids: Sequence[str],
    chains: Sequence[str],
    by_key: Mapping[tuple[str, str], float],
    by_stem: Mapping[str, float],
    ordered: Sequence[float],
) -> np.ndarray:
    out: list[float] = []
    for idx, pid in enumerate(ids):
        stem = Path(pid).stem.lower()
        chain = str(chains[idx]).upper() if idx < len(chains) else ""
        value = by_key.get((stem, chain))
        if value is None:
            value = by_stem.get(stem)
        if value is None and len(ordered) == len(ids):
            value = float(ordered[idx])
        out.append(float("nan") if value is None else float(value))
    return np.asarray(out, dtype=np.float64)


def _plddt_reliability(
    *,
    shift_dir: Path,
    baselines_dir: Path,
    plddt_dir: Path | None,
    diag: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    arrays_path = (
        baselines_dir / "plddt_diagnostics"
        / "inquiry1_shift_ladder_plddt_arrays.npz"
    )
    plddt_npz = _find_plddt_valid(plddt_dir, baselines_dir)
    if not arrays_path.is_file() or plddt_npz is None:
        return []
    regimes: list[dict[str, Any]] = []
    with np.load(arrays_path, allow_pickle=False) as arrays:
        id_ids = [str(x) for x in arrays["id_ids"]]
        id_chains = [str(x) for x in arrays["id_chains"]]
        id_pred = np.asarray(arrays["id_sf1_plddt_prot"], dtype=np.float64)
        mask = np.asarray(arrays["id_overlap_mask"], dtype=bool)
        n_overlap = int(number(get_path(
            diag, "shift_ladder", "id_overlap_with_4000_cache",
            "n_overlap"), 98))
        if int(mask.sum()) != n_overlap:
            mask = ~mask
        keep = ~mask
        by_key, by_stem, ordered = _true_lddt_lookup(
            shift_dir / "id_train_174")
        id_true = _map_true_values(
            id_ids, id_chains, by_key, by_stem, ordered)
        id_block = _id_disjoint_plddt(diag, "sf1")
        regimes.append({
            "label": "ID",
            "n": int(keep.sum()),
            "pred": id_pred[keep],
            "true": id_true[keep],
            "bias": number(id_block.get("signed_bias_residue")),
            "ece": number(id_block.get("ece10_residue")),
        })
        den_ids = [str(x) for x in arrays["den_ids"]]
        den_pred = np.asarray(
            arrays["den_sf1_plddt_prot"], dtype=np.float64)
        by_key, by_stem, ordered = _true_lddt_lookup(
            shift_dir / "denovo_far_ood")
        den_true = _map_true_values(
            den_ids, [""] * len(den_ids), by_key, by_stem, ordered)
        den_block = _plddt_rung_block(diag, "denovo", "sf1")
        regimes.append({
            "label": "De Novo",
            "n": int(len(den_ids)),
            "pred": den_pred,
            "true": den_true,
            "bias": number(den_block.get("signed_bias_residue")),
            "ece": number(den_block.get("ece10_residue")),
        })
    with np.load(plddt_npz, allow_pickle=False) as pe:
        files = set(pe.files)
        if "sf1_plddt_prot_k25" in files and "hard_lddt_prot_k25" in files:
            near_pred = np.asarray(
                pe["sf1_plddt_prot_k25"], dtype=np.float64)
            near_true = np.asarray(
                pe["hard_lddt_prot_k25"], dtype=np.float64)
            near_block = _plddt_rung_block(diag, "near_ood", "sf1")
            regimes.append({
                "label": "Near-OOD",
                "n": int(near_pred.size),
                "pred": near_pred,
                "true": near_true,
                "bias": number(near_block.get("signed_bias_residue")),
                "ece": number(near_block.get("ece10_residue")),
            })
    order = {"ID": 0, "Near-OOD": 1, "De Novo": 2}
    regimes.sort(key=lambda item: order.get(str(item["label"]), 99))
    return regimes


# ---------------------------------------------------------------------------
# Summary bundle and report assembly
# ---------------------------------------------------------------------------


def _condition_summary(
    analysis: ConditionAnalysis, study_root: Path
) -> dict[str, Any]:
    try:
        rel = str(
            analysis.path.resolve().relative_to(study_root.resolve()))
    except ValueError:
        rel = str(analysis.path)
    return {
        "condition": analysis.ref.condition,
        "run": analysis.ref.run_name,
        "run_dir": rel,
        "sampler": analysis.ref.sampler,
        "tau": analysis.ref.tau,
        "M": analysis.M,
        "K": analysis.K,
        "N": analysis.N,
        "steps": analysis.meta.get("steps"),
        "quality": dict(analysis.quality),
        "anova": dict(analysis.anova),
        "collinearity": dict(analysis.collinearity),
        "ranking": dict(analysis.ranking),
        "single_model_baseline": dict(analysis.baseline),
    }


def _write_summary_csv(
    out_dir: Path, analyses: Sequence[ConditionAnalysis]
) -> Path:
    csv_path = out_dir / "study_summary.csv"
    rows: list[dict[str, Any]] = []
    for a in analyses:
        g = get_path(a.anova, "global") or {}
        row: dict[str, Any] = {
            "condition": a.ref.condition,
            "run": a.ref.run_name,
            "sampler": a.ref.sampler,
            "tau": a.ref.tau,
            "M": a.M,
            "K": a.K,
            "N": a.N,
            "steps": a.meta.get("steps"),
        }
        for key, value in a.quality.items():
            row[f"quality_{key}"] = value
        for key in (
            "aleatoric_unbiased", "epistemic_unbiased", "total_unbiased",
            "epistemic_share_mean_of_ratios_pct",
            "zero_clipped_pairs_pct",
        ):
            row[f"global_{key}"] = g.get(key)
        for key in (
            "across_protein_global", "across_protein_local",
            "pooled_residue", "within_chain_median",
        ):
            row[f"collinear_{key}"] = a.collinearity.get(key)
        for key in (
            "protein_spearman_vs_tm", "residue_spearman_vs_lddt",
            "within_chain_median_rho", "protein_aurc_tm",
            "protein_e_aurc_tm", "retained_tm_80", "auroc_protein_tm50",
            "auroc_protein_lddt60",
        ):
            row[f"rank_{key}"] = a.ranking.get(key)
        for region in ("local", "global"):
            for model in (
                NLL_ENSEMBLE, NLL_SINGLE, NLL_HOMOSCEDASTIC,
            ):
                for field in (
                    "nll", "cal_nll", "rms_z", "pi95_coverage",
                    "cal_pi95_coverage", "alpha_mean",
                ):
                    row[f"nll_{region}_{model}_{field}"] = a.nll(
                        region, model, field)
        rows.append(row)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def _parse_refs(conditions: Sequence[str]) -> list[Any]:
    refs = [parse_condition_ref(spec) for spec in conditions]
    return [ref for ref in refs if not ref.is_ode]


def build_study_report(
    *,
    study_root: Path | str,
    out_dir: Path | str,
    conditions: Sequence[str] = STUDY_CONDITIONS,
    locked_tau: float = LOCKED_TAU,
    shift_dir: Path | str | None = None,
    baselines_dir: Path | str | None = None,
    plddt_dir: Path | str | None = None,
    cases_dir: Path | str | None = None,
    plotly_js: str = "directory",
) -> dict[str, Path]:
    """Regenerate the condensed five-section report from completed artifacts."""
    study_root_path = Path(study_root)
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    shift_path = _find_optional_dir(
        shift_dir, study_root_path, "shift_ladder_k25_tau1.0")
    baselines_path = _find_optional_dir(
        baselines_dir, study_root_path, "baselines_valid_k25_tau1.0")
    plddt_path = (
        Path(plddt_dir) if plddt_dir is not None
        else study_root_path.parent / "plddt_head_m00_tau1.0"
    )
    plddt_opt = plddt_path if plddt_path.is_dir() else None
    cases_path = (
        Path(cases_dir) if cases_dir is not None
        else out_dir_path / "cases"
    )
    refs = _parse_refs(conditions)
    analyses = load_study_conditions(study_root_path, refs)
    if not analyses:
        raise ValueError("No completed SDE conditions available")
    lock = next(
        (a for a in analyses if abs(a.ref.tau - locked_tau) <= _LOCK_TOL),
        analyses[0],
    )
    shift_summary = read_json(shift_path / "shift_ladder_summary.json")
    sumo_doc = read_json(shift_path / "sumo1_flexibility.json")
    comparison = read_json(baselines_path / "comparison_summary.json")
    diag_path = baselines_path / "plddt_diagnostics" / "summary.json"
    if not diag_path.is_file():
        diag_path = baselines_path / "plddt_diagnostics_summary.json"
    diag = read_json(diag_path) if diag_path.is_file() else None
    sm_std_path = (
        baselines_path / "single_model_standardized_metrics.json")
    sm_std = read_json(sm_std_path) if sm_std_path.is_file() else {}
    autopsy = compute_failure_autopsy(lock.path)
    write_failure_autopsy_files(out_dir_path, autopsy)
    reliability = _plddt_reliability(
        shift_dir=shift_path,
        baselines_dir=baselines_path,
        plddt_dir=plddt_opt,
        diag=diag,
    )
    deep_oracle = number(lock.quality.get("tm_oracle"))
    mc_oracle = _oracle_from_csv(
        baselines_path / "mc_dropout_m10_k25"
        / "ensemble_per_protein.csv")

    section_one = _build_section_one(
        shift_dir=shift_path,
        baselines_dir=baselines_path,
        diag=diag,
    )
    section_two = _build_section_two(analyses, locked_tau)
    section_three = _build_section_three(shift_summary, diag)
    section_four = _build_section_four(
        comparison, diag, reliability,
        deep_oracle=deep_oracle, mc_oracle=mc_oracle, sm_std=sm_std,
    )
    section_five = _build_section_five(
        autopsy=autopsy,
        sumo_doc=sumo_doc,
        comparison=comparison,
        baselines_dir=baselines_path,
        plddt_dir=plddt_opt,
        cases_dir=cases_path,
        out_dir=out_dir_path,
    )
    scope = analyses[0]
    subtitle = (
        f"M={scope.M} · K={scope.K} · N={scope.N} · "
        f"S={scope.meta.get('steps')} · split={scope.meta.get('split')} · "
        f"8 SDE τ · locked τ*={_tau_text(locked_tau)}"
    )
    js_src = resolve_plotlyjs(out_dir_path, plotly_js, depth=0)
    nav = [
        ("backbone-transfer", "1 · Backbone"),
        ("sde-dynamics", "2 · SDE Dynamics"),
        ("shift-disentanglement", "3 · Shift"),
        ("uq-baselines", "4 · Baselines"),
        ("physical-locality", "5 · Physical & SUMO-1"),
    ]
    page = render_html_page(
        "SSY317 Study Report — Headline Findings",
        subtitle,
        [section_one, section_two, section_three, section_four,
         section_five],
        plotly_js_src=js_src,
        nav=nav,
    )
    report_path = out_dir_path / "study_report.html"
    report_path.write_text(page, encoding="utf-8")
    summary_doc = {
        "format": "foldit-study-report-v1",
        "study": {
            "M": scope.M,
            "K": scope.K,
            "N": scope.N,
            "steps": scope.meta.get("steps"),
            "split": str(scope.meta.get("split") or "valid"),
            "locked_tau": float(locked_tau),
            "conditions": [a.ref.condition for a in analyses],
        },
        "sections": [
            "Single-Model Backbone & SimpleFold2 Transferability",
            "SDE Temperature Dynamics",
            "Distribution-Shift Disentanglement",
            "UQ Baselines Benchmark & Shift Overconfidence",
            "Physical Manifestation, SUMO-1 Flexibility & Shared Locality "
            "Blind Spot",
        ],
        "conditions": [
            _condition_summary(a, study_root_path) for a in analyses
        ],
        "failure_autopsy": autopsy,
        "reliability": [
            {
                "label": item["label"],
                "n": item["n"],
                "bias": item["bias"],
                "ece": item["ece"],
            }
            for item in reliability
        ],
        "shift": {
            "rungs": {
                key: {
                    field: value
                    for field, value in (profile or {}).items()
                    if field != "per_protein"
                }
                for key, profile in (
                    shift_summary.get("rungs") or {}).items()
            },
            "ood_auroc": shift_summary.get("ood_auroc"),
        },
        "baselines": {
            "methods": {
                key: {
                    "label": entry.get("label"),
                    "family": entry.get("family"),
                    "n_draws": entry.get("n_draws"),
                    "summary": entry.get("summary"),
                }
                for key, entry in (
                    comparison.get("methods") or {}).items()
                if isinstance(entry, Mapping)
            },
            "paired_bootstrap": comparison.get("paired_bootstrap"),
            "failures": comparison.get("failures"),
        },
    }
    summary_json = out_dir_path / "study_summary.json"
    write_json(summary_json, summary_doc)
    summary_csv = _write_summary_csv(out_dir_path, analyses)
    return {
        "report": report_path,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "plotly_js": out_dir_path / "plotly.min.js",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_report_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--conditions", nargs="+", default=list(STUDY_CONDITIONS))
    parser.add_argument("--locked-tau", type=float, default=LOCKED_TAU)
    parser.add_argument("--shift-dir", type=Path, default=None)
    parser.add_argument("--baselines-dir", type=Path, default=None)
    parser.add_argument("--plddt-dir", type=Path, default=None)
    parser.add_argument("--cases-dir", type=Path, default=None)
    parser.add_argument(
        "--plotly-js", default="directory",
        choices=["directory", "cdn", "inline"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run", help="Execute or reuse SDE conditions, then build report")
    _add_report_arguments(run_p)
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--num-samples", type=int, default=25)
    run_p.add_argument("--max-proteins", type=int, default=174)
    run_p.add_argument("--steps", type=int, default=200)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--cutoff", type=float, default=15.0)
    run_p.add_argument("--n-boot", type=int, default=500)
    run_p.add_argument("--m-ablation", type=int, default=10)
    run_p.add_argument("--force", action="store_true")

    report_p = sub.add_parser(
        "report", help="Regenerate the report on CPU from completed artifacts")
    _add_report_arguments(report_p)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        refs = _parse_refs(args.conditions)
        run_study_conditions(
            manifest=args.manifest,
            study_root=args.study_root,
            out_dir=args.out,
            conditions=[ref.condition for ref in refs],
            num_samples=args.num_samples,
            max_proteins=args.max_proteins,
            steps=args.steps,
            seed=args.seed,
            cutoff=args.cutoff,
            n_boot=args.n_boot,
            m_ablation=args.m_ablation,
            force=args.force,
        )
    outputs = build_study_report(
        study_root=args.study_root,
        out_dir=args.out,
        conditions=args.conditions,
        locked_tau=args.locked_tau,
        shift_dir=args.shift_dir,
        baselines_dir=args.baselines_dir,
        plddt_dir=args.plddt_dir,
        cases_dir=args.cases_dir,
        plotly_js=args.plotly_js,
    )
    print(
        f"[STUDY] wrote {outputs['report']}, {outputs['summary_json']}, "
        f"{outputs['summary_csv']}")


if __name__ == "__main__":
    main()
