"""Tests for the reusable comparison engine and study report wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from foldit.calibration import run_calibration
from foldit.compare_methods import (
    METHOD_KEYS,
    compare_methods,
    load_distance_method,
    paired_bootstrap,
)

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
    root: Path,
    ref_archive_dir: Path,
    *,
    m: int = 2,
    k: int = 3,
    total_draws: int = 250,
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
    for head in ("sf1",):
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
            0.3, 0.9, size=(n, total_draws)).astype(np.float32)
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
        "format": "foldit-plddt-eval-v3",
        "N": n, "M": int(m), "K": int(k),
        "total_draws": int(total_draws),
        "shared": {
            "tm_mean_250": 0.62, "tm_ens_medoid": 0.68,
            "tm_oracle_250": 0.80,
        },
        "reranking": {
            "sf1": {"tm_reranked_mean": 0.70},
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
        },
        "heads": {"sf1": {"n_params": 10}},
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
    # SF1 pLDDT entries appear in the comparison and calibrated entries.
    assert "plddt_sf1_k1" in summary["methods"]
    assert "plddt_sf1_k25" in summary["methods"]
    sf1 = summary["methods"]["plddt_sf1_k25"]["summary"]
    assert np.isfinite(sf1["plddt_residue_ece"])
    assert np.isfinite(sf1["plddt_residue_mae"])
    # Dynamic draw-budget metadata and MC Dropout oracle/source are stored.
    deep_entry = summary["methods"]["deep_ensemble"]
    assert (deep_entry["M"], deep_entry["K"], deep_entry["n_samples"]) == (
        3, 3, 9)
    assert deep_entry["label"] == "Deep Ensemble (M=3×K=3)"
    single_entry = summary["methods"]["single_model"]
    assert single_entry["K"] == 6
    assert single_entry["label"] == "Single-Model Spread (K=6)"
    mc_entry = summary["methods"]["mc_dropout"]
    assert (mc_entry["M"], mc_entry["K"]) == (3, 3)
    assert mc_entry["label"] == "Locked-Mask MC Dropout (M=3×K=3)"
    assert np.isfinite(mc_entry["tm_oracle"])
    assert mc_entry["source_dir"] == str(mc)
    plddt_entry = summary["methods"]["plddt_sf1_k25"]
    assert plddt_entry["K"] == 3
    assert "K = 3" in plddt_entry["label"]
    assert plddt_entry["selection"] == "Argmax mean pLDDT"
    assert plddt_entry["selection_rule"] == "Argmax mean pLDDT"
    assert "mean pLDDT" in plddt_entry["uncertainty_rule"]
    assert summary["plddt"]["selection_rule"] == "Argmax mean pLDDT"
    assert "mean pLDDT" in summary["plddt"]["uncertainty_rule"]
    assert summary["plddt"]["K"] == 3
    assert summary["plddt"]["n_samples"] == 250
    # Paired bootstrap comparisons vs deep are present.
    for comp in (
        "deep_vs_single_model", "deep_vs_mc_dropout",
        "deep_vs_plddt_sf1_k1", "deep_vs_plddt_sf1_k25",
    ):
        assert comp in summary["paired_bootstrap"]
    pair = summary["paired_bootstrap"]["deep_vs_single_model"]["metrics"]
    for key in (
        "tm_selected", "protein_rho", "across_protein_rho",
        "within_res_rho_all", "res_spearman_within_mean",
        "within_res_rho_solved", "all_res_rho",
        "pooled_residue_rho", "retained_tm_at_80",
        "failure_rate_at_80", "auroc_tm50", "local_nll",
    ):
        assert key in pair
    assert len(pair["across_protein_rho"]["ci"]) == 2
    assert len(pair["res_spearman_within_mean"]["ci"]) == 2
    assert len(pair["retained_tm_at_80"]["ci"]) == 2
    assert len(pair["failure_rate_at_80"]["ci"]) == 2
    assert len(pair["tm_selected"]["ci"]) == 2
    deep_s = summary["methods"]["deep_ensemble"]["summary"]
    single_s = summary["methods"]["single_model"]["summary"]
    for key in (
        "res_spearman_within_mean", "within_res_rho_all",
        "within_res_rho_solved", "within_res_rho_unsolved",
        "pooled_res_rho_solved", "pooled_res_rho_unsolved",
        "pooled_residue_rho", "all_res_rho", "protein_rho",
        "retained_tm_at_80", "failure_rate_at_80",
        "n_solved", "n_unsolved",
    ):
        assert key in deep_s
    assert deep_s["n_solved"] + deep_s["n_unsolved"] == len(IDS)
    assert deep_s["n_solved"] == single_s["n_solved"]
    assert deep_s["n_unsolved"] == single_s["n_unsolved"]
    # pLDDT comparisons have null distance NLL.
    plddt_vs_deep = summary["paired_bootstrap"][
        "deep_vs_plddt_sf1_k25"]["metrics"]
    assert "local_nll" in plddt_vs_deep
    assert plddt_vs_deep["local_nll"] is None
    # Single-model standardized metrics persisted in both locations.
    assert (out / "comparison_summary.json").is_file()
    assert (out / "comparison_summary.csv").is_file()
    assert (out / "single_model_standardized_metrics.json").is_file()
    assert (single / "standardized_metrics.json").is_file()
    std = json.loads((single / "standardized_metrics.json").read_text())
    assert "tm_mean" in std and "nll" in std
    assert "regions" in std["nll"]
    assert std["K"] == 6
    assert np.isfinite(std["tm_oracle"])
    # CSV has one row per method and includes the SF1 pLDDT entries.
    import csv

    with open(out / "comparison_summary.csv", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(METHOD_KEYS)
    methods = {r["method"] for r in csv_rows}
    assert "plddt_sf1_k25" in methods
    assert "res_spearman_within_mean" in csv_rows[0]
    assert "within_res_rho_solved" in csv_rows[0]
    assert "delta_sf2_vs_sf1" not in csv_rows[0]
    assert any(r["delta_vs_deep"] for r in csv_rows)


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
    item = block["res_spearman_within_mean"]
    if np.isfinite(deep_s["res_spearman_within_mean"]):
        assert np.isclose(
            item["delta"],
            deep_s["res_spearman_within_mean"]
            - single_s["res_spearman_within_mean"],
            atol=1e-9)
    item = block["protein_e_aurc"]
    assert np.isclose(
        item["delta"],
        deep_s["protein_e_aurc"] - single_s["protein_e_aurc"],
        atol=1e-9)
    for key in (
        "tm_selected", "protein_rho", "within_res_rho_all",
        "within_res_rho_solved", "all_res_rho",
        "retained_tm_at_80", "failure_rate_at_80", "auroc_tm50",
        "local_nll",
    ):
        expected = deep_s[key] - single_s[key]
        if not np.isfinite(expected):
            continue
        assert np.isclose(block[key]["delta"], expected, atol=1e-9)
    plddt_vs_deep = summary["paired_bootstrap"][
        "deep_vs_plddt_sf1_k25"]["metrics"]["protein_e_aurc"]
    sf1 = summary["methods"]["plddt_sf1_k25"]["summary"]
    deep = summary["methods"]["deep_ensemble"]["summary"]
    assert np.isclose(
        plddt_vs_deep["delta"],
        deep["protein_e_aurc"] - sf1["protein_e_aurc"], atol=1e-9)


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


def test_local_nll_parity_with_calibration(tmp_path: Path) -> None:
    """Regression: compare_methods NLL/PI95 must match calibration."""
    deep = _make_archive_set(tmp_path, "deep", m=3, k=4, seed=9)
    paths = sorted(deep.glob("model_*/samples.npz"))
    floor = 1e-2
    method = load_distance_method(
        paths, key="deep_ensemble", label="Deep",
        short_label="Deep", cutoff=15.0,
        thresholds=(0.5, 1.0, 2.0, 4.0), var_floor=floor, seed=42)
    cal_dir = tmp_path / "cal"
    run_calibration(
        paths, cal_dir, cutoff=15.0,
        thresholds=(0.5, 1.0, 2.0, 4.0), m_ablation=(),
        m_repeats=1, n_boot=10, seed=42)
    cal = json.loads(
        (cal_dir / "calibration_summary.json").read_text())
    for region in ("global", "local"):
        cmp_block = method.nll_summary["regions"][region]
        cal_block = cal["pairwise_nll"]["regions"][region][
            "ensemble_total_unbiased"]
        assert np.isclose(cmp_block["nll"], cal_block["nll"], atol=1e-9)
        assert np.isclose(
            cmp_block["pi95_coverage"], cal_block["pi95_coverage"],
            atol=1e-9)
        assert np.isclose(
            cmp_block["n_pairs_mean"], cal_block["n_pairs_mean"],
            atol=1e-9)


def test_retained_and_failure_curves_invariants(tmp_path: Path) -> None:
    deep, single, mc, plddt = _write_all(tmp_path)
    out = tmp_path / "out"
    summary = compare_methods(
        deep, single, mc, plddt, out, n_boot=20, seed=42)
    for key in METHOD_KEYS:
        entry = summary["methods"][key]
        curves = entry["curves"]
        retained = curves["retained_tm_curve"]
        fail = curves["failure_rate_curve"]
        assert len(retained["coverage"]) == len(retained["retained_tm"]) > 0
        assert len(fail["coverage"]) == len(fail["failure_rate"]) > 0
        assert retained["coverage"][0] > 0.0
        assert retained["coverage"][-1] <= 1.0 + 1e-9
        assert fail["coverage"][0] > 0.0
        assert fail["coverage"][-1] <= 1.0 + 1e-9
        for value in retained["retained_tm"]:
            assert -1e-9 <= value <= 1.0 + 1e-9
        for value in fail["failure_rate"]:
            assert -1e-9 <= value <= 1.0 + 1e-9
        s = entry["summary"]
        assert np.isclose(
            s["retained_tm_at_80"], s["retained_tm_80"], atol=1e-12)
        assert 0.0 <= s["failure_rate_at_80"] <= 1.0
        assert np.isclose(
            s["protein_rho"], s["across_protein_rho"], atol=1e-12)
        assert np.isclose(
            s["within_res_rho_all"], s["res_spearman_within_mean"],
            atol=1e-12)
        assert np.isclose(
            s["all_res_rho"], s["pooled_residue_rho"], atol=1e-12)
    random_oracle = summary["random_oracle_curves"]["protein"]
    for kind in ("random", "oracle"):
        block = random_oracle[kind]
        assert "retained_tm_curve" in block
        assert "failure_rate_curve" in block
        assert np.isfinite(block["failure_rate_at_80"])
        assert 0.0 <= block["failure_rate_at_80"] <= 1.0


def test_plddt_k250_compute_matched_loading(tmp_path: Path) -> None:
    deep = _make_archive_set(tmp_path, "deep", m=3, k=3, seed=1)
    mc = _make_archive_set(tmp_path, "mc", m=3, k=3, seed=2)
    single = _make_single_archive(tmp_path)
    plddt = _make_plddt_dir(
        tmp_path, deep, m=1, k=250, total_draws=250)
    out = tmp_path / "out"
    summary = compare_methods(
        deep, single, mc, plddt, out, n_boot=20, seed=42)
    entry = summary["methods"]["plddt_sf1_k25"]
    assert (entry["M"], entry["K"], entry["n_samples"]) == (
        1, 250, 250)
    assert "K = 250" in entry["label"]
    assert entry["selection"] == "Argmax mean pLDDT"
    assert entry["selection_rule"] == "Argmax mean pLDDT"
    assert entry["uncertainty_rule"] == (
        "1 \u2212 mean pLDDT averaged across the K draws")
    assert summary["plddt"]["selection_rule"] == "Argmax mean pLDDT"
    assert summary["plddt"]["uncertainty_rule"] == (
        "1 \u2212 mean pLDDT averaged across the K draws")
    assert summary["plddt"]["K"] == 250
    assert summary["plddt"]["n_samples"] == 250
    s = entry["summary"]
    assert np.isfinite(s["plddt_residue_signed_bias"])
    assert np.isfinite(s["tm_selected"])
    assert 0.0 <= s["failure_rate_at_80"] <= 1.0
    metrics = summary["paired_bootstrap"][
        "deep_vs_plddt_sf1_k25"]["metrics"]
    assert metrics["local_nll"] is None
    for key in (
        "tm_selected", "protein_rho", "within_res_rho_all",
        "within_res_rho_solved", "all_res_rho",
        "retained_tm_at_80", "failure_rate_at_80", "auroc_tm50",
    ):
        assert key in metrics
        assert len(metrics[key]["ci"]) == 2
