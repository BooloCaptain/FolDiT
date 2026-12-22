"""Visualization smoke tests: figure construction and HTML output."""

from __future__ import annotations

import re

import numpy as np

from foldit.visualize import (
    protein_figure,
    render_html_page,
    render_summary_table,
    resolve_plotlyjs,
    select_indices,
    write_protein_html,
)

from conftest import make_protein
from report_helpers import headline_aux_labels


def test_select_indices():
    assert select_indices(10, 0) == []
    assert select_indices(10, 1) == [5]
    assert select_indices(10, 5) == [0, 2, 4, 7, 9]
    assert select_indices(3, 5) == [0, 1, 2]


def test_protein_figure_and_html(tmp_path):
    true, mask = make_protein(40, seed=0)
    rng = np.random.RandomState(0)
    coords = np.stack([true + 0.2 * rng.randn(40, 3) for _ in range(4)])
    lddt = np.clip(rng.rand(4, 40), 0.0, 1.0)
    rmsf = rng.rand(40).astype(np.float32) * 2.0
    fig = protein_figure(coords, true, mask, lddt=lddt, lddt_hard=lddt,
                         rmsf=rmsf, medoid=1, title="test")
    assert len(fig.data) > 0
    assert fig.layout.title.text == "test"
    menus = fig.layout.updatemenus
    assert menus and len(menus) == 1
    labels = [b.label for b in menus[0].buttons]
    assert labels == [
        "Plain", "Hard lDDT-Cα", "Cα Error (Å)", "RMSF (Å)",
        "Residue Index"]
    assert len([b.args[0]["visible"] for b in menus[0].buttons]) == 5
    texts = [annotation.text for annotation in fig.layout.annotations]
    assert texts == [
        "Ground Truth vs. Medoid",
        "All K Samples (K=4)",
    ]
    assert not any("TM mean" in text for text in texts)
    assert fig.layout.height == 620
    assert fig.layout.title.xref == "paper"
    assert fig.layout.title.xanchor == "left"
    lddt_tr = next(t for t in fig.data if t.name == "lddt")
    names = [t.name for t in fig.data]
    assert names.index("lddt_line") < names.index("lddt")
    assert lddt_tr.marker.colorbar.orientation == "h"
    assert lddt_tr.marker.colorbar.title.side == "top"
    assert lddt_tr.marker.colorbar.y == -0.06
    assert lddt_tr.marker.colorbar.len == 0.38
    assert np.corrcoef(lddt_tr.marker.size, lddt[1])[0, 1] < -0.99
    for name in ("error", "rmsf"):
        tr = next(t for t in fig.data if t.name == name)
        assert np.corrcoef(tr.marker.size, tr.marker.color)[0, 1] > 0.99
    fig_plain = protein_figure(coords, true, mask, medoid=1)
    assert len(fig_plain.layout.updatemenus[0].buttons) == 3
    path = write_protein_html(tmp_path / "p.html", coords, true, mask,
                              lddt=lddt, rmsf=rmsf, medoid=1,
                              title="test")
    assert path.exists() and path.stat().st_size > 1000
    text = path.read_text(errors="ignore")
    plain = re.sub(r"<[^>]+>", "", text)
    assert "plotly" in text.lower()
    assert "<table" in text
    assert "TM Mean / Medoid / Oracle" in plain
    assert "plotly.min.js" in text
    assert "max-width: 1240px" in text
    assert '<details class="aux"' in text
    assert "Headline Summary" in plain
    assert "Additional Metrics (not shown above)" in plain
    assert "Full Metric Table" not in plain
    assert "Per-Residue Profile" in plain
    assert "Residue Index" in plain
    assert "ground-truth Cα trace" in plain
    assert 'class="tip"' in text
    assert 'id="glossary"' not in text
    assert 'href="../evaluation_report.html#glossary"' in text
    headline_labels, aux_labels = headline_aux_labels(text)
    assert headline_labels and aux_labels
    assert not (set(headline_labels) & set(aux_labels))
    assert "<h1>test</h1>" in text
    assert '<p class="sub">Per-protein diagnostic view</p>' in text


def test_plotlyjs_directory_mode_is_compact(tmp_path):
    true, mask = make_protein(30, seed=1)
    rng = np.random.RandomState(1)
    coords = np.stack([true + 0.1 * rng.randn(30, 3) for _ in range(3)])
    assert resolve_plotlyjs(tmp_path, "directory", depth=0) == "plotly.min.js"
    assert (tmp_path / "plotly.min.js").exists()
    assert resolve_plotlyjs(tmp_path, "directory", depth=1) == \
        "../plotly.min.js"
    assert resolve_plotlyjs(tmp_path, "cdn") == "cdn"
    assert resolve_plotlyjs(tmp_path, "inline") is True
    path = write_protein_html(
        tmp_path / "p.html", coords, true, mask, medoid=0, title="p",
        plotly_js="directory")
    assert path.stat().st_size < 500_000
    text = path.read_text(errors="ignore")
    assert 'src="plotly.min.js"' in text
    assert "<table" in text
    assert "ResizeObserver" in text


def test_protein_figure_truth_free_mode(tmp_path):
    true, mask = make_protein(30, seed=2)
    rng = np.random.RandomState(2)
    coords = np.stack([true + 0.1 * rng.randn(30, 3) for _ in range(3)])
    rmsf = rng.rand(30).astype(np.float32)
    fig = protein_figure(coords, None, mask, rmsf=rmsf, medoid=1)
    labels = [b.label for b in fig.layout.updatemenus[0].buttons]
    assert labels == ["Plain", "RMSF (Å)", "Residue Index"]
    assert all("lDDT" not in label for label in labels)
    path = write_protein_html(
        tmp_path / "p.html", coords, None, mask, rmsf=rmsf, medoid=1,
        title="truth-free", plotly_js="directory")
    text = path.read_text(errors="ignore")
    plain = re.sub(r"<[^>]+>", "", text)
    assert "<table" in text
    assert "Headline Summary" in plain
    assert "truth-free" in text
    assert "Per-Residue Profile — Ensemble RMSF" in plain
    assert '<details class="aux"' in text
    assert 'id="glossary"' not in text


def test_protein_figure_prefers_hard_lddt():
    true, mask = make_protein(20, seed=3)
    coords = np.stack([true.copy() for _ in range(2)])
    hard = np.full((2, 20), 0.5, dtype=np.float32)
    smooth = np.full((2, 20), 0.7, dtype=np.float32)
    fig = protein_figure(coords, true, mask, lddt=smooth, lddt_hard=hard)
    trace = next(t for t in fig.data if t.name == "lddt")
    assert np.allclose(trace.marker.color, 0.5)
    labels = [b.label for b in fig.layout.updatemenus[0].buttons]
    assert any("Hard lDDT" in label for label in labels)
    assert not any("Smooth lDDT" in label for label in labels)
    assert not any(t.name == "lddt_smooth" for t in fig.data)


def test_render_summary_table_and_page_escape_html():
    table = render_summary_table(
        "T", ["Metric", "Value"], [["<b>x</b>", "1.5"]], note="n")
    assert "&lt;b&gt;x&lt;/b&gt;" in table
    assert 'class="num"' in table
    assert 'class="table-wrap"' in table
    assert 'class="card compact"' in table
    page = render_html_page(
        "Title", "sub", [("A", "1", "hint")], [table])
    assert page.startswith("<!DOCTYPE html>")
    assert 'class="page"' in page
    assert "max-width: 1240px" in page
    assert "kpi-grid" in page
    assert "Plotly.newPlot" not in page
    assert "tip-popup" in page


def test_tooltip_and_glossary_rendering():
    table = render_summary_table(
        "T", ["Metric", "Value"],
        [["TM Mean (SO(3))", "0.5"]], note="Hard lDDT-Cα")
    assert 'class="tip"' in table
    assert 'data-tip=' in table
    assert "Hard lDDT-Cα" in table
    assert "TM Mean (SO(3))" in table.replace("</span>", "")
