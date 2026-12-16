"""Visualization smoke tests: figure construction and HTML output."""

from __future__ import annotations

import numpy as np

from foldit.visualize import (
    protein_figure, select_indices, write_protein_html)

from conftest import make_protein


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
    fig = protein_figure(coords, true, mask, lddt=lddt, rmsf=rmsf,
                         medoid=1, title="test")
    assert len(fig.data) > 0
    assert fig.layout.title.text == "test"
    menus = fig.layout.updatemenus
    assert menus and len(menus) == 1
    labels = [b.label for b in menus[0].buttons]
    assert any("lDDT" in l for l in labels)
    assert any("error" in l for l in labels)
    assert any("RMSF" in l for l in labels)
    assert len([b.args[0]["visible"] for b in menus[0].buttons]) == 4
    assert "TM mean" in fig.layout.annotations[0].text
    assert fig.layout.title.xref == "paper"
    assert fig.layout.title.xanchor == "left"
    lddt_tr = next(t for t in fig.data if t.name == "lddt")
    assert lddt_tr.marker.colorbar.orientation == "h"
    assert lddt_tr.marker.colorbar.title.side == "top"
    assert np.corrcoef(lddt_tr.marker.size, lddt[1])[0, 1] < -0.99
    for name in ("error", "rmsf"):
        tr = next(t for t in fig.data if t.name == name)
        assert np.corrcoef(tr.marker.size, tr.marker.color)[0, 1] > 0.99
    fig_plain = protein_figure(coords, true, mask, medoid=1)
    assert len(fig_plain.layout.updatemenus[0].buttons) == 2
    path = write_protein_html(tmp_path / "p.html", coords, true, mask,
                              lddt=lddt, rmsf=rmsf, medoid=1,
                              title="test")
    assert path.exists() and path.stat().st_size > 1000
    assert "plotly" in path.read_text(errors="ignore").lower()
