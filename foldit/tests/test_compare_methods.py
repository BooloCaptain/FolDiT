"""Tests for the reusable comparison engine and study report wiring."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np

from foldit.compare_methods import (
    METHOD_KEYS,
    build_plddt_diagnostics_summary,
    compare_methods,
    load_distance_method,
    load_plddt_diagnostics_summary,
    paired_bootstrap,
)
from foldit.study_report import build_baselines_section, build_study_report

IDS = [
    "3g2b-1.pickle", "7vz2-1.pickle", "prot2-1.pickle",
    "prot3-1.pickle", "prot4-1.pickle", "prot5-1.pickle",
]
LENGTHS = [12, 14, 16, 12, 15, 13]
LMAX = max(LENGTHS)


def _make_archive_set(
    root: Path, name: str, *, m: int, k: int, seed: int = 0
) -> Path:
    rng = np.random.default_rng(seed)
    n = len(IDS)
    valid = np.zeros((n, LMAX), dtype=np.float32)
    true = np.zeros((n, LMAX, 3), dtype=np.float32)
    for i, length in enumerate(LENGTHS):
        valid[i, :length] = 1.0
        t = np.arange(length, dtype=np.float64)
        scale = 0.6 + 0.15 * i
        true[i, :length] = np.stack(
            [scale * t, np.zeros(length), np.zeros(length)], axis=-1
        ).astype(np.float32)
    dir_path = root / name
    for model in range(m):
        coords = np.zeros((n, k, LMAX, 3), dtype=np.float32)
        for i, length in enumerate(LENGTHS):
            offset = rng.normal(scale=0.8, size=(length, 3))
            noise = rng.normal(scale=0.15, size=(k, length, 3))
            coords[i, :, :length] = (
                true[i, :length][None] + offset[None] + noise)
        model_dir = dir_path / f"model_{model:02d}"
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            model_dir / "samples.npz",
            coords=coords.astype(np.float32),
            valid=valid,
            true=true,
            medoid=np.zeros(n, dtype=np.int32),
            ids=np.array(IDS),
            chains=np.array(["A"] * n),
            lengths=np.array(LENGTHS, dtype=np.int64),
        )
    return dir_path


def _make_single_archive(root: Path, seed: int = 3) -> Path:
    rng = np.random.default_rng(seed)
    n = len(IDS)
    valid = np.zeros((n, LMAX), dtype=np.float32)
    true = np.zeros((n, LMAX, 3), dtype=np.float32)
    for i, length in enumerate(LENGTHS):
        valid[i, :length] = 1.0
        t = np.arange(length, dtype=np.float64)
        true[i, :length] = np.stack(
            [0.7 * t, np.zeros(length), np.zeros(length)], axis=-1
        ).astype(np.float32)
    k = 6
    coords = np.zeros((n, k, LMAX, 3), dtype=np.float32)
    for i, length in enumerate(LENGTHS):
        offset = rng.normal(scale=0.8, size=(length, 3))
        noise = rng.normal(scale=0.15, size=(k, length, 3))
        coords[i, :, :length] = (
            true[i, :length][None] + offset[None] + noise)
    out = root / "single_model"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "samples.npz",
        coords=coords.astype(np.float32),
        valid=valid,
        true=true,
        medoid=np.zeros(n, dtype=np.int32),
        ids=np.array(IDS),
        chains=np.array(["A"] * n),
        lengths=np.array(LENGTHS, dtype=np.int64),
    )
    (out / "summary.json").write_text(json.dumps({
        "bond_len_err_angstrom": 0.04,
        "clash_excess_per_res_angstrom": 0.002,
    }))
    return out


def _make_plddt_dir(
    root: Path, ref_archive_dir: Path
) -> Path:
    with np.load(
        next(iter(sorted(ref_archive_dir.glob("model_*/samples.npz"))))
    ) as data:
        valid = np.asarray(data["valid"], dtype=bool)
    n = len(IDS)
    rng = np.random.default_rng(11)
    lddt_res = rng.uniform(0.3, 0.95, size=(n, LMAX)).astype(np.float32)
    lddt_res = np.where(valid, lddt_res, 0.0)
    lddt_prot = np.array([
        lddt_res[i, valid[i]].mean() for i in range(n)],
        dtype=np.float32)
    tm = rng.uniform(0.3, 0.85, size=n).astype(np.float32)
    arrays: dict[str, np.ndarray] = {
        "ids": np.array(IDS),
        "chains": np.array(["A"] * n),
        "lengths": np.array(LENGTHS, dtype=np.int64),
        "valid": valid.astype(np.uint8),
        "hard_lddt_res_k1": lddt_res,
        "hard_lddt_res_k25": lddt_res,
        "hard_lddt_prot_k1": lddt_prot,
        "hard_lddt_prot_k25": lddt_prot,
        "tm_k1": tm,
        "tm_k25": tm,
        "tm_mean_250": tm,
        "tm_ens_medoid": tm + 0.02,
        "tm_oracle_250": tm + 0.05,
        "hard_lddt_mean_250": lddt_prot,
        "ens_medoid_idx": np.zeros(n, dtype=np.int32),
    }
    for head in ("sf1", "sf2"):
        base = lddt_res + rng.normal(scale=0.1, size=lddt_res.shape)
        base = np.clip(base, 0.0, 1.0).astype(np.float32)
        base = np.where(valid, base, 0.0)
        prot = np.array(
            [base[i, valid[i]].mean() for i in range(n)],
            dtype=np.float32)
        arrays[f"{head}_plddt_res_k1"] = base
        arrays[f"{head}_plddt_res_k25"] = base
        arrays[f"{head}_plddt_prot_k1"] = prot
        arrays[f"{head}_plddt_prot_k25"] = prot
        arrays[f"{head}_ce50_k1"] = rng.uniform(
            1.5, 3.0, size=n).astype(np.float32)
        arrays[f"{head}_ce50_k25"] = rng.uniform(
            1.5, 3.0, size=n).astype(np.float32)
        arrays[f"{head}_rerank_idx"] = np.zeros(n, dtype=np.int32)
        arrays[f"{head}_rerank_tm"] = tm + 0.01
        arrays[f"{head}_rerank_hard_lddt"] = lddt_prot
        arrays[f"{head}_k25_selected_idx"] = np.zeros(n, dtype=np.int32)
        arrays[f"{head}_k25_selected_tm"] = tm + 0.005
        arrays[f"{head}_k25_selected_hard_lddt"] = lddt_prot
        arrays[f"{head}_rank_rho_tm"] = np.full(n, 0.4, dtype=np.float32)
        arrays[f"{head}_rank_rho_lddt"] = np.full(
            n, 0.35, dtype=np.float32)
        arrays[f"{head}_plddt250"] = rng.uniform(
            0.3, 0.9, size=(n, 250)).astype(np.float32)
    out_dir = root / "plddt_head"
    eval_dir = out_dir / "eval_valid"
    eval_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(eval_dir / "plddt_valid.npz", **arrays)

    def _bins(ece: float) -> list[dict[str, float]]:
        return [
            {
                "bin": b + 1, "lower": 0.1 * b, "upper": 0.1 * (b + 1),
                "count": 10, "mean_pred": 0.05 + 0.1 * b,
                "mean_true": 0.05 + 0.1 * b + 0.01, "mae": 0.05,
            }
            for b in range(10)
        ]

    summary = {
        "format": "foldit-plddt-eval-v2",
        "N": n, "M": 2, "K": 3,
        "shared": {
            "tm_mean_250": 0.62, "tm_ens_medoid": 0.68,
            "tm_oracle_250": 0.80,
        },
        "reranking": {
            "sf1": {"tm_reranked_mean": 0.70},
            "sf2": {"tm_reranked_mean": 0.74},
        },
        "calibration": {
            "sf1": {
                "k1": {
                    "residue": {
                        "bins": _bins(0.05), "ece": 0.05, "mae": 0.1,
                        "rmse": 0.15, "n": 60},
                    "protein": {
                        "bins": _bins(0.06), "ece": 0.06, "mae": 0.1,
                        "rmse": 0.15, "n": n},
                    "ce50_nats_mean": 2.5,
                },
                "k25": {
                    "residue": {
                        "bins": _bins(0.04), "ece": 0.04, "mae": 0.09,
                        "rmse": 0.14, "n": 60},
                    "protein": {
                        "bins": _bins(0.05), "ece": 0.05, "mae": 0.09,
                        "rmse": 0.14, "n": n},
                    "ce50_nats_mean": 2.4,
                },
            },
            "sf2": {
                "k1": {
                    "residue": {
                        "bins": _bins(0.03), "ece": 0.03, "mae": 0.08,
                        "rmse": 0.13, "n": 60},
                    "protein": {
                        "bins": _bins(0.04), "ece": 0.04, "mae": 0.08,
                        "rmse": 0.13, "n": n},
                    "ce50_nats_mean": 2.2,
                },
                "k25": {
                    "residue": {
                        "bins": _bins(0.02), "ece": 0.02, "mae": 0.07,
                        "rmse": 0.12, "n": 60},
                    "protein": {
                        "bins": _bins(0.03), "ece": 0.03, "mae": 0.07,
                        "rmse": 0.12, "n": n},
                    "ce50_nats_mean": 2.1,
                },
            },
        },
        "heads": {"sf1": {"n_params": 10}, "sf2": {"n_params": 20}},
    }
    (eval_dir / "plddt_eval_summary.json").write_text(json.dumps(summary))
    return out_dir


def _write_all(tmp_path: Path):
    deep = _make_archive_set(tmp_path, "deep", m=3, k=3, seed=1)
    mc = _make_archive_set(tmp_path, "mc", m=3, k=3, seed=2)
    single = _make_single_archive(tmp_path)
    plddt = _make_plddt_dir(tmp_path, deep)
    return deep, single, mc, plddt


def test_compare_methods_end_to_end_and_outputs(tmp_path: Path) -> None:
    deep, single, mc, plddt = _write_all(tmp_path)
    out = tmp_path / "out"
    summary = compare_methods(
        deep, single, mc, plddt, out, n_boot=50, seed=42)
    assert summary["format"] == "foldit-compare-methods-v2"
    assert summary["scope"]["N"] == len(IDS)
    for key in METHOD_KEYS:
        assert key in summary["methods"]
        entry = summary["methods"][key]
        assert "summary" in entry and "curves" in entry and "roc" in entry
        assert entry["summary"]["n_proteins"] == len(IDS)
        assert len(entry["curves"]["protein"]["coverage"]) > 0
        assert len(entry["roc"]["tm50"]["fpr"]) > 0
    # Both pLDDT heads appear in the comparison and calibrated entries.
    assert "plddt_sf1_k1" in summary["methods"]
    assert "plddt_sf2_k25" in summary["methods"]
    sf1 = summary["methods"]["plddt_sf1_k25"]["summary"]
    sf2 = summary["methods"]["plddt_sf2_k25"]["summary"]
    assert np.isfinite(sf1["plddt_residue_ece"])
    assert np.isfinite(sf2["plddt_residue_mae"])
    assert sf2["plddt_residue_ece"] < sf1["plddt_residue_ece"]
    # Paired bootstrap comparisons vs deep and SF2 vs SF1 are present.
    for comp in (
        "deep_vs_single_model", "deep_vs_mc_dropout",
        "deep_vs_plddt_sf1_k1", "deep_vs_plddt_sf1_k25",
        "deep_vs_plddt_sf2_k1", "deep_vs_plddt_sf2_k25",
        "plddt_sf2_vs_sf1_k1", "plddt_sf2_vs_sf1_k25",
    ):
        assert comp in summary["paired_bootstrap"]
    pair = summary["paired_bootstrap"]["deep_vs_single_model"]["metrics"]
    assert "across_protein_rho" in pair
    assert "local_nll" in pair
    assert len(pair["across_protein_rho"]["ci"]) == 2
    # pLDDT comparisons have no distance NLL.
    assert "local_nll" not in summary["paired_bootstrap"][
        "deep_vs_plddt_sf1_k25"]["metrics"]
    # Single-model standardized metrics persisted in both locations.
    assert (out / "comparison_summary.json").is_file()
    assert (out / "comparison_summary.csv").is_file()
    assert (out / "single_model_standardized_metrics.json").is_file()
    assert (single / "standardized_metrics.json").is_file()
    std = json.loads((single / "standardized_metrics.json").read_text())
    assert "tm_mean" in std and "nll" in std
    assert "regions" in std["nll"]
    # Failure rows contain both named targets plus fill to five.
    rows = summary["failures"]["rows"]
    assert len(rows) == 5
    found_ids = {str(r["id"]) for r in rows}
    assert "3g2b-1.pickle" in found_ids
    assert "7vz2-1.pickle" in found_ids
    for row in rows:
        assert "deep_ensemble" in row["methods"]
        assert "plddt_sf2_k25" in row["methods"]
        assert "flagged" in row["methods"]["deep_ensemble"]
    # CSV has one row per method and includes both pLDDT heads.
    import csv

    with open(out / "comparison_summary.csv", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(METHOD_KEYS)
    methods = {r["method"] for r in csv_rows}
    assert "plddt_sf1_k25" in methods and "plddt_sf2_k25" in methods
    assert any(r["delta_vs_deep"] for r in csv_rows)
    assert any(r["delta_sf2_vs_sf1"] for r in csv_rows)


def test_paired_bootstrap_delta_direction(tmp_path: Path) -> None:
    deep, single, mc, plddt = _write_all(tmp_path)
    out = tmp_path / "out"
    summary = compare_methods(
        deep, single, mc, plddt, out, n_boot=20, seed=7)
    block = summary["paired_bootstrap"]["deep_vs_single_model"]["metrics"]
    deep_s = summary["methods"]["deep_ensemble"]["summary"]
    single_s = summary["methods"]["single_model"]["summary"]
    item = block["across_protein_rho"]
    assert np.isclose(
        item["delta"],
        deep_s["across_protein_rho"] - single_s["across_protein_rho"],
        atol=1e-9)
    item = block["protein_e_aurc"]
    assert np.isclose(
        item["delta"],
        single_s["protein_e_aurc"] - deep_s["protein_e_aurc"],
        atol=1e-9)
    sf2_vs_sf1 = summary["paired_bootstrap"][
        "plddt_sf2_vs_sf1_k25"]["metrics"]["protein_e_aurc"]
    sf1 = summary["methods"]["plddt_sf1_k25"]["summary"]
    sf2 = summary["methods"]["plddt_sf2_k25"]["summary"]
    assert np.isclose(
        sf2_vs_sf1["delta"],
        sf1["protein_e_aurc"] - sf2["protein_e_aurc"], atol=1e-9)


def _visible_text(page: str) -> str:
    return re.sub(
        r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", page)))


def _write_plddt_diag_sources(diag: Path) -> None:
    diag.mkdir(parents=True, exist_ok=True)
    (diag / "inquiry1_shift_ladder_plddt.json").write_text(json.dumps({
        "rungs": {
            "id": {"n": 4, "sf1": {}, "sf2": {}},
            "near_ood": {
                "n": 4,
                "sf1": {
                    "signed_bias_residue": 0.1112,
                    "ece10_residue": 0.1112},
                "sf2": {
                    "signed_bias_residue": 0.1381,
                    "ece10_residue": 0.1381},
            },
            "denovo": {
                "n": 2,
                "sf1": {
                    "signed_bias_residue": 0.1695,
                    "ece10_residue": 0.1695},
                "sf2": {
                    "signed_bias_residue": 0.1719,
                    "ece10_residue": 0.1719},
            },
            "shuffled": {"n": 3, "sf1": {}, "sf2": {}},
        },
        "id_overlap_with_4000_cache": {
            "n_overlap": 2, "n_disjoint": 2,
            "sf1": {"disjoint": {
                "signed_bias_residue": 0.0084,
                "ece10_residue": 0.0086}},
            "sf2": {"disjoint": {
                "signed_bias_residue": 0.0108,
                "ece10_residue": 0.0108}},
        },
        "near_ood_solved_n": 2,
        "near_ood_failed_n": 1,
        "ood_auroc": {},
        "ood_auroc_full": {
            "plddt_sf1": {
                "ID_vs_NearOOD": 0.615,
                "ID_vs_NearOOD_Solved": 0.551,
                "ID_vs_NearOOD_Failed": 0.810,
                "ID_vs_DeNovo": 0.500,
                "ID_vs_Shuffled": 0.998,
                "NearOOD_vs_DeNovo": 0.400,
                "NearOOD_vs_Shuffled": 0.981,
                "DeNovo_vs_Shuffled": 0.997,
            },
            "plddt_sf2": {
                "ID_vs_NearOOD": 0.505,
                "ID_vs_NearOOD_Solved": 0.451,
                "ID_vs_NearOOD_Failed": 0.650,
                "ID_vs_DeNovo": 0.508,
                "ID_vs_Shuffled": 0.967,
                "NearOOD_vs_DeNovo": 0.497,
                "NearOOD_vs_Shuffled": 0.968,
                "DeNovo_vs_Shuffled": 0.963,
            },
        },
    }))
    (diag / "inquiry2_same_vs_cross_reranking.json").write_text(json.dumps({
        "within_protein_rank_correlations": {
            "sf1": {
                "single_model_k250": {"rho_tm": {"mean": 0.050}},
                "deep_ensemble_250": {"rho_tm": {"mean": 0.091}},
            },
            "sf2": {
                "single_model_k250": {"rho_tm": {"mean": 0.027}},
                "deep_ensemble_250": {"rho_tm": {"mean": 0.055}},
            },
        },
    }))
    (diag / "inquiry3_sf2_ablations.json").write_text(json.dumps({
        "valid_k25_metrics": {
            "sf2_pair": {
                "protein_rho": 0.251, "auroc_tm50": 0.682},
            "sf2_flow_only": {
                "protein_rho": 0.333, "auroc_tm50": 0.772},
        },
        "ablation_history_summary": {},
    }))
    (diag / "inquiry3_sf2_audit.json").write_text(json.dumps({
        "sf2_pair_best_epoch": 5,
        "sf2_pair_best_row": {},
        "sf2_pair_epoch_30": {},
        "numerical_audit": {},
    }))


def test_build_plddt_diagnostics_summary_artifact(
    tmp_path: Path,
) -> None:
    baselines = tmp_path / "baselines"
    diag = baselines / "plddt_diagnostics"
    _write_plddt_diag_sources(diag)
    summary = build_plddt_diagnostics_summary(diag)
    assert summary["format"] == "foldit-plddt-diagnostics-summary-v1"
    assert set(summary) == {
        "format", "created_at", "shift_ladder", "reranking",
        "sf2_ablations"}
    assert (diag / "summary.json").is_file()
    assert (diag / "plddt_diagnostics_summary.json").is_file()
    assert summary["shift_ladder"]["ood_auroc_full"]["plddt_sf1"][
        "ID_vs_Shuffled"] == 0.998
    assert summary["sf2_ablations"]["valid_k25_metrics"][
        "sf2_flow_only"]["protein_rho"] == 0.333
    assert load_plddt_diagnostics_summary(baselines) == summary


def test_study_report_renders_baselines_section(tmp_path: Path) -> None:
    deep, single, mc, plddt = _write_all(tmp_path)
    out = tmp_path / "baselines"
    compare_methods(deep, single, mc, plddt, out, n_boot=20, seed=42)
    _write_plddt_diag_sources(out / "plddt_diagnostics")
    build_plddt_diagnostics_summary(out / "plddt_diagnostics")
    section = build_baselines_section(out)
    assert "Four-Way UQ Baselines" in section.headline_html
    assert section.headline_html.count("Plotly.newPlot") == 3
    assert "pLDDT SF1" in section.headline_html
    assert "pLDDT SF2" in section.headline_html
    assert "3g2b-1" in section.headline_html
    assert "7vz2-1" in section.headline_html
    assert "clamp" not in section.headline_html.lower()
    section_visible = _visible_text(section.headline_html)
    assert "pLDDT Diagnostics" in section_visible
    assert "cross-member latent mismatch" in section_visible
    assert "sf2_flow_only" in section_visible
    # Render the full study page with --shift-dir and --baselines-dir.
    from test_shift_ladder import _make_shift_dir
    from test_study_report import _make_study_condition

    study_root = tmp_path / "study"
    _make_study_condition(
        study_root, "sde_tau0.01", "sde", 0.01, seed=2)
    shift = _make_shift_dir(tmp_path)
    report_out = tmp_path / "report"
    outputs = build_study_report(
        study_root=study_root, out_dir=report_out,
        cold_ref="sde:0.01", conditions=["sde:0.01"],
        shift_dir=shift, baselines_dir=out)
    text = outputs["report"].read_text(encoding="utf-8")
    visible = _visible_text(text)
    assert "Four-Way UQ Baselines" in text
    assert "Baselines — Selective Prediction" in text
    assert "Baselines — Failure Detection" in text
    assert "Baselines — Deep Ensemble Reranking" in text
    assert "fig-baselines-selective" in text
    assert "fig-baselines-failure" in text
    assert "fig-baselines-rerank" in text
    assert "pLDDT SF1" in visible
    assert "pLDDT SF2" in visible
    assert "pLDDT Shift Calibration" in visible
    assert "pLDDT Diagnostics" in visible
    assert "cross-member latent mismatch" in visible
    assert "sf2_flow_only" in visible
    assert "0.998" in visible and "0.615" in visible
    assert "+0.008 / 0.009" in visible
    assert "+0.111 / 0.111" in visible
    assert text.count("Plotly.newPlot") >= 9
    # Deterministic regeneration.
    outputs2 = build_study_report(
        study_root=study_root, out_dir=tmp_path / "report2",
        cold_ref="sde:0.01", conditions=["sde:0.01"],
        shift_dir=shift, baselines_dir=out)
    assert outputs["report"].read_text() == outputs2["report"].read_text()


def test_load_distance_method_computes_nll_and_unbiased_fields(
    tmp_path: Path,
) -> None:
    deep = _make_archive_set(tmp_path, "deep", m=3, k=3, seed=5)
    paths = sorted(deep.glob("model_*/samples.npz"))
    method = load_distance_method(
        paths, key="deep_ensemble", label="Deep",
        short_label="Deep", cutoff=15.0,
        thresholds=(0.5, 1.0, 2.0, 4.0), seed=42)
    assert method.n_draws == 9
    assert method.nll_summary is not None
    for region in ("global", "local"):
        block = method.nll_summary["regions"][region]
        assert np.isfinite(block["nll"])
        assert "cal_nll" in block and "alpha_mean" in block
    assert method.local_nll_protein is not None
    assert np.isfinite(method.protein_unc).any()
    assert np.isfinite(method.residue_unc[method.valid]).any()
