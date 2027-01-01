"""Tests for the consolidated per-protein case-study viewer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from foldit.protein_viewer import (
    _render_1d_figure,
    _render_3d_figure,
    build_protein_case,
    load_case_data,
    render_case_html,
)

IDS = ["3g2b-1.pickle", "protB-1.pickle", "protC-1.pickle"]
CHAINS = ["A", "B", "A"]
LENGTHS = (8, 8, 8)
LMAX = max(LENGTHS)


def _true_coords(n: int = 3) -> np.ndarray:
    true = np.zeros((n, LMAX, 3), dtype=np.float32)
    t = np.arange(LMAX, dtype=np.float64)
    for i in range(n):
        true[i] = np.stack(
            [0.8 * t, 0.1 * i * t, np.sin(t + i)], axis=-1
        ).astype(np.float32)
    return true


def _write_ensemble_dir(
    root: Path, *, m: int = 2, k: int = 3, seed: int = 0
) -> Path:
    rng = np.random.default_rng(seed)
    true = _true_coords()
    valid = np.ones((len(IDS), LMAX), dtype=np.float32)
    root.mkdir(parents=True, exist_ok=True)
    for model in range(m):
        coords = np.zeros((len(IDS), k, LMAX, 3), dtype=np.float32)
        for i in range(len(IDS)):
            noise = rng.normal(scale=0.12, size=(k, LMAX, 3))
            coords[i] = true[i][None] + noise
        lddt = np.full((len(IDS), k, LMAX), 0.8, dtype=np.float32)
        tm = np.full((len(IDS), k), 0.75, dtype=np.float32)
        mdir = root / f"model_{model:02d}"
        mdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            mdir / "samples.npz",
            coords=coords,
            valid=valid,
            true=true,
            medoid=np.zeros(len(IDS), dtype=np.int32),
            ids=np.array(IDS),
            chains=np.array(CHAINS),
            lengths=np.array(LENGTHS, dtype=np.int64),
            lddt_hard=lddt,
            tm_vs_true=tm,
        )
    return root


def _write_single_dir(root: Path, *, k: int = 4, seed: int = 3) -> Path:
    rng = np.random.default_rng(seed)
    true = _true_coords()
    valid = np.ones((len(IDS), LMAX), dtype=np.float32)
    coords = np.zeros((len(IDS), k, LMAX, 3), dtype=np.float32)
    for i in range(len(IDS)):
        coords[i] = true[i][None] + rng.normal(
            scale=0.15, size=(k, LMAX, 3))
    lddt_row = np.linspace(0.6, 0.9, LMAX, dtype=np.float32)
    lddt_hard = np.broadcast_to(
        lddt_row, (len(IDS), k, LMAX)).astype(np.float32).copy()
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / "samples.npz",
        coords=coords,
        valid=valid,
        true=true,
        medoid=np.zeros(len(IDS), dtype=np.int32),
        ids=np.array(IDS),
        chains=np.array(CHAINS),
        lengths=np.array(LENGTHS, dtype=np.int64),
        lddt_hard=lddt_hard,
        tm_vs_true=np.full((len(IDS), k), 0.75, dtype=np.float32),
    )
    return root


def _write_plddt_dir(root: Path, *, k: int = 2) -> Path:
    eval_dir = root / "eval_valid"
    eval_dir.mkdir(parents=True, exist_ok=True)
    valid = np.ones((len(IDS), LMAX), dtype=np.uint8)
    rng = np.random.default_rng(5)
    plddt_res = np.clip(
        rng.uniform(0.5, 0.95, size=(len(IDS), k, LMAX)), 0.0, 1.0)
    np.savez_compressed(
        eval_dir / "plddt_valid.npz",
        ids=np.array(IDS),
        chains=np.array(CHAINS),
        lengths=np.array(LENGTHS, dtype=np.int64),
        valid=valid,
        sf1_plddt_res_k25=plddt_res.astype(np.float32),
        sf1_plddt_prot_k25=np.full(len(IDS), 0.8, dtype=np.float32),
        hard_lddt_res_k25=np.full(
            (len(IDS), k, LMAX), 0.75, dtype=np.float32),
    )
    return root


def _write_nmr_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    models = np.zeros((4, LMAX, 3), dtype=np.float32)
    base = _true_coords(1)[0]
    for i in range(4):
        models[i] = base + rng.normal(scale=0.1, size=(LMAX, 3))
    np.savez_compressed(
        root / "nmr_models.npz",
        models=models,
        residue_ids=np.arange(1, LMAX + 1, dtype=np.int64),
        nmr_medoid_index=np.array([0], dtype=np.int64),
        seq=np.array(["ACDEFGHI"]),
    )
    return root


def _make_case_data(tmp_path: Path) -> dict[str, Path]:
    return {
        "deep_ensemble": _write_ensemble_dir(tmp_path / "deep", seed=0),
        "single_model": _write_single_dir(tmp_path / "single", seed=3),
        "mc_dropout": _write_ensemble_dir(
            tmp_path / "mc", seed=1, m=2, k=2),
        "plddt": _write_plddt_dir(tmp_path / "plddt"),
        "nmr": _write_nmr_dir(tmp_path / "nmr"),
    }


def test_load_case_data_full_multimethod(tmp_path: Path) -> None:
    paths = _make_case_data(tmp_path)
    case = load_case_data(
        "3g2b-1",
        chain="A",
        deep_ensemble=paths["deep_ensemble"],
        single_model=paths["single_model"],
        mc_dropout=paths["mc_dropout"],
        plddt=paths["plddt"],
        nmr=paths["nmr"],
        split="valid",
    )
    assert set(case.methods) == {
        "deep_ensemble", "single_model", "mc_dropout", "nmr"}
    assert case.protein == "3g2b-1"
    assert case.chain == "A"
    assert case.length == LMAX
    deep = case.methods["deep_ensemble"]
    assert deep.medoid.shape == (case.length, 3)
    assert deep.local_epi is not None and deep.local_ale is not None
    assert deep.true_error is not None and deep.ca_error is not None
    assert np.isfinite(deep.summary["tm_mean"])
    single = case.methods["single_model"]
    assert single.local_epi is None
    assert single.local_ale is not None
    assert case.plddt_sf1 is not None
    assert not hasattr(case, "plddt_sf2")
    assert np.isfinite(case.plddt_summary["sf1_mean"])
    assert case.nmr_local_var is not None
    assert case.nmr_local_var.shape == (LMAX,)
    assert case.rigid_core_mask is not None


def test_load_case_data_partial_and_nmr_only(tmp_path: Path) -> None:
    paths = _make_case_data(tmp_path)
    partial = load_case_data(
        "protB-1",
        single_model=paths["single_model"],
        plddt=paths["plddt"],
    )
    assert set(partial.methods) == {"single_model"}
    assert partial.chain == "B"
    assert partial.plddt_sf1 is not None
    assert np.isfinite(
        partial.methods["single_model"].summary["within_rho"])
    nmr_only = load_case_data("1A5R", nmr=paths["nmr"])
    assert set(nmr_only.methods) == {"nmr"}
    assert nmr_only.truth is not None
    assert nmr_only.chain == "A"
    assert nmr_only.nmr_rmsf is not None
    assert nmr_only.flexible_mask is not None
    assert nmr_only.nmr_models == 4


def test_render_3d_and_1d_toggles(tmp_path: Path) -> None:
    paths = _make_case_data(tmp_path)
    case = load_case_data(
        "3g2b-1",
        chain="A",
        deep_ensemble=paths["deep_ensemble"],
        single_model=paths["single_model"],
        mc_dropout=paths["mc_dropout"],
        plddt=paths["plddt"],
        nmr=paths["nmr"],
    )
    fig3d, state3d = _render_3d_figure(case)
    assert len(fig3d.data) == state3d["trace_count"]
    assert state3d["gt_trace"] >= 0
    for key in ("deep_ensemble", "single_model", "mc_dropout", "nmr"):
        info = state3d["methods"][key]
        assert info["sequence_traces"]
        assert info["color_traces"]
        assert info["default_color"] in info["color_traces"]
        colors = {pair[0] for pair in info["colors"]}
        assert "sequence" in colors
        member_trace = fig3d.data[info["sequence_traces"][0]]
        assert member_trace.mode == "lines"
        assert not member_trace.marker.size
    deep = state3d["methods"]["deep_ensemble"]
    deep_colors = {pair[0] for pair in deep["colors"]}
    assert {"true_error", "local_epistemic", "local_aleatoric",
            "epi_share", "plddt_sf1"} <= deep_colors
    seq_trace = fig3d.data[deep["color_traces"]["sequence"]]
    assert seq_trace.mode == "lines+markers"
    assert seq_trace.marker.showscale is True
    fig1d, state1d = _render_1d_figure(case)
    assert len(fig1d.data) == state1d["trace_count"]
    names = {trace["name"] for trace in fig1d.data}
    assert names == {
        "True Error (1 − Hard lDDT)",
        "Aligned Cα Error (Å)",
        "NMR Local Variance",
        "NMR RMSF (Å)",
        "Deep Local Epi",
        "Deep Local Ale",
    }
    assert {trace.line.color for trace in fig1d.data} == {
        "#1c2430", "#2f855a", "#2b6cb0"}
    assert state1d["presets"]
    assert "All three groups" in state1d["presets"]
    html = render_case_html(case)
    assert "<!DOCTYPE html>" in html
    assert html.count("Plotly.newPlot") == 2
    for marker in (
        "fig-case-3d", "fig-case-1d", "method-select", "color-select",
        "truth-toggle", "preset-select", "CASE_STATE",
    ):
        assert marker in html
    # Quantitative metadata chips only; identifiers stay in title/subtitle.
    assert "ID <b>" not in html
    assert "Chain <b>" not in html
    assert "L = <b>" not in html
    assert "Split/rung <b>" not in html
    assert "Rg/L^(1/3) = <b>" in html
    assert "TM Medoid = <b>" in html
    assert "Hard lDDT-Cα = <b>" in html
    assert "NMR models = <b>4</b>" in html
    # NMR target uses experimental NMR variance rho and clean placeholders.
    assert "Within-Chain ρ (vs. NMR var)" in html
    assert "Within-Chain ρ (vs. 1−lDDT)" not in html
    deep_summary = case.methods["deep_ensemble"].summary
    rho_text = (
        f"{deep_summary['within_rho_ale']:.3f} / "
        f"{deep_summary['within_rho_epi']:.3f}")
    assert rho_text in html
    assert "Mean pLDDT" in html
    assert "— / —" not in html
    assert "—%" not in html
    nmr_summary = case.methods["nmr"].summary
    assert np.isfinite(nmr_summary["global_ale"])
    assert np.isfinite(nmr_summary["local_ale"])
    assert nmr_summary["tm_medoid"] != nmr_summary["tm_medoid"]

    nmr_only = load_case_data("1A5R", nmr=paths["nmr"])
    nmr_html = render_case_html(nmr_only)
    assert "NMR models = <b>4</b>" in nmr_html
    assert "NMR Bundle" in nmr_html
    assert "Mean pLDDT" not in nmr_html
    assert "TM Mean / Medoid / Oracle" not in nmr_html
    assert "Hard lDDT" not in nmr_html
    assert "— / —" not in nmr_html
    assert "—%" not in nmr_html


def test_build_protein_case_writes_standalone_html(tmp_path: Path) -> None:
    paths = _make_case_data(tmp_path)
    out_path = tmp_path / "cases" / "3g2b-1.html"
    path = build_protein_case(
        "3g2b-1",
        out_path=out_path,
        deep_ensemble=paths["deep_ensemble"],
        single_model=paths["single_model"],
        mc_dropout=paths["mc_dropout"],
        plddt=paths["plddt"],
        split="valid",
    )
    assert path == out_path
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "3g2b-1" in text
    assert "plotly.min.js" in text
    assert (tmp_path / "cases" / "plotly.min.js").is_file()
    assert "toImageButtonOptions" in text
    assert "Within-Chain ρ (vs. 1−lDDT)" in text
    assert "Within-Chain ρ (vs. NMR var)" not in text
    assert "— / —" not in text
    assert "—%" not in text


def test_build_protein_case_upserts_manifest(tmp_path: Path) -> None:
    paths = _make_case_data(tmp_path)
    out_path = tmp_path / "cases" / "3g2b-1.html"
    manifest = tmp_path / "cases" / "manifest.json"
    build_protein_case(
        "3g2b-1",
        out_path=out_path,
        deep_ensemble=paths["deep_ensemble"],
        single_model=paths["single_model"],
        mc_dropout=paths["mc_dropout"],
        plddt=paths["plddt"],
        split="valid",
        title="3g2b-1 case",
        description="all four methods",
        manifest=manifest,
    )
    payload = json.loads(manifest.read_text())
    assert payload["format"] == "foldit-cases-v1"
    assert payload["cases"] == [{
        "label": "3g2b-1 case",
        "href": "3g2b-1.html",
        "description": "all four methods",
        "protein": "3g2b-1",
    }]
    build_protein_case(
        "3g2b-1",
        out_path=out_path,
        deep_ensemble=paths["deep_ensemble"],
        split="valid",
        title="Updated label",
        description="updated description",
        manifest=manifest,
    )
    payload = json.loads(manifest.read_text())
    assert len(payload["cases"]) == 1
    assert payload["cases"][0]["label"] == "Updated label"
    assert payload["cases"][0]["description"] == "updated description"
