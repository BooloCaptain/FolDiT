"""Tests for the multi-tau sweep analysis and HTML report."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from foldit.schema import off_diagonal_upper_mean
from foldit.tau_sweep import (
    compute_failure_autopsy,
    compute_finite_k_bias,
    discover_conditions,
    load_condition,
    parse_condition_spec,
    run_sweep_conditions,
    run_tau_sweep,
)
from foldit.uncertainty import decompose_uncertainty
from report_helpers import (
    find_aux_details,
    find_glossary,
    glossary_groups_nonempty,
    glossary_summary_count,
    norm_text,
    table_row_counts,
    unused_glossary_terms,
)


def test_finite_k_bias_matches_full_decomposition(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    M, K, N, L = 3, 6, 3, 8
    base = rng.normal(scale=3.0, size=(N, L, 3))
    model_offsets = rng.normal(scale=0.6, size=(M, N, L, 3))
    draw_noise = rng.normal(scale=0.8, size=(M, N, K, L, 3))
    coords = (base[None, :, None] + model_offsets[:, :, None]
              + draw_noise).astype(np.float32)
    valid = np.ones((N, L), dtype=np.float32)
    for m in range(M):
        mdir = tmp_path / f"model_{m:02d}"
        mdir.mkdir()
        np.savez(mdir / "samples.npz", coords=coords[m], valid=valid)
    out = compute_finite_k_bias(
        tmp_path, k_values=[2, 4, 6], repeats=3, seed=2, cutoff=15.0)
    assert out["k_values"] == [2, 4, 6]
    assert out["regions"]["global"]["6"]["n_subsets"] == 1
    assert out["regions"]["global"]["2"]["n_subsets"] == 3
    g_unb = []
    l_unb = []
    for i in range(N):
        stack = np.stack(
            [coords[m, i].astype(np.float64) for m in range(M)])
        scores = decompose_uncertainty(stack, cutoff=15.0)
        g_unb.append(off_diagonal_upper_mean(scores["between_unbiased"]))
        l_unb.append(float(np.nanmean(scores["local_between_unbiased"])))
    assert np.isclose(
        out["regions"]["global"]["6"]["epistemic_unbiased_mean"],
        float(np.mean(g_unb)), atol=1e-6)
    assert np.isclose(
        out["regions"]["local"]["6"]["epistemic_unbiased_mean"],
        float(np.mean(l_unb)), atol=1e-6)
    for region in ("global", "local"):
        plugin_small = out["regions"][region]["2"][
            "epistemic_plugin_mean"]
        plugin_full = out["regions"][region]["6"][
            "epistemic_plugin_mean"]
        assert plugin_small > plugin_full


def _make_condition(
    root: Path, name: str, sampler: str, tau: float, seed: int
) -> Path:
    rng = np.random.default_rng(seed)
    M, K, N, L = 2, 4, 2, 6
    valid = np.ones((N, L), dtype=np.float32)
    base = rng.normal(scale=3.0, size=(N, L, 3))
    true = base.astype(np.float32)
    coords = (
        base[None, :, None]
        + rng.normal(scale=0.5, size=(M, N, 1, L, 3))
        + rng.normal(scale=0.4, size=(M, N, K, L, 3))
    ).astype(np.float32)
    run_dir = root / name
    cal_dir = run_dir / "calibration_report"
    cal_dir.mkdir(parents=True)
    rows = []
    for i in range(N):
        stack = np.stack(
            [coords[m, i].astype(np.float64) for m in range(M)])
        scores = decompose_uncertainty(stack, cutoff=15.0)
        rows.append({
            "id": f"prot{i}-1.pickle", "chain": "A", "length": L,
            "global_epistemic_unbiased":
                off_diagonal_upper_mean(scores["between_unbiased"]),
            "global_epistemic_plugin":
                off_diagonal_upper_mean(scores["between"]),
            "global_aleatoric_unbiased":
                off_diagonal_upper_mean(scores["within_unbiased"]),
            "global_aleatoric_plugin":
                off_diagonal_upper_mean(scores["within"]),
            "global_total_unbiased":
                off_diagonal_upper_mean(scores["total_unbiased"]),
            "global_total_plugin":
                off_diagonal_upper_mean(scores["total"]),
            "local_epistemic_unbiased":
                float(np.nanmean(scores["local_between_unbiased"])),
            "local_epistemic_plugin":
                float(np.nanmean(scores["local_between"])),
            "local_aleatoric_unbiased":
                float(np.nanmean(scores["local_within_unbiased"])),
            "local_aleatoric_plugin":
                float(np.nanmean(scores["local_within"])),
            "local_total_unbiased":
                float(np.nanmean(scores["local_total_unbiased"])),
            "local_total_plugin":
                float(np.nanmean(scores["local_total"])),
            "epistemic_fraction_global_unbiased_pct": 30.0,
            "tm_mean": 0.70 + 0.05 * i,
            "tm_ens_medoid": 0.72 + 0.02 * i,
            "lddt_ca_hard_mean": 0.75 - 0.02 * i,
            "rmsd_angstrom": 2.0 + 0.1 * i,
            "tm_mirror_inv_mean": 0.68 + 0.05 * i,
            "prot_mirror_flip_rate_pct": 5.0 + 0.5 * i,
            "within_spearman_epistemic_lddt": 0.30 + 0.10 * i,
            "index": i,
        })
        np.savez(
            cal_dir.parent / f"protein_{i:04d}.npz",
            between_unbiased=scores["between_unbiased"],
            mean_distance=scores["mean_distance"],
            local_between_unbiased=scores["local_between_unbiased"],
            local_within_unbiased=scores["local_within_unbiased"],
        )
    header = list(rows[0].keys())
    with open(cal_dir / "calibration_per_protein.csv", "w",
              newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    ids = np.array([f"prot{i}-1.pickle" for i in range(N)])
    chains = np.array(["A"] * N)
    lengths = np.array([L] * N, dtype=np.int64)
    for m in range(M):
        mdir = run_dir / f"model_{m:02d}"
        mdir.mkdir()
        np.savez(
            mdir / "samples.npz",
            coords=coords[m], valid=valid,
            tm_vs_true=np.full((N, K), 0.70 + 0.01 * m, dtype=np.float32),
            true=true, ids=ids, chains=chains, lengths=lengths,
            medoid=np.zeros(N, dtype=np.int32),
            lddt_hard=np.full(
                (N, K, L), 0.60 + 0.05 * m, dtype=np.float32),
        )
        pp = []
        for i in range(N):
            pp.append({
                "id": f"prot{i}-1.pickle", "chain": "A", "length": L,
                "bond_len_err_angstrom": 0.04 + 0.01 * m,
                "clash_excess_per_res_angstrom": 0.002 + 0.001 * i,
                "chirality_right_pct": 100.0 - 5.0 * m,
            })
        (mdir / "per_protein.json").write_text(json.dumps(pp))
    nll_items = {
        "single_model_aleatoric": {
            "nll": 5.0 + tau, "nll_ci": [4.0, 6.0],
            "cal_nll": 2.5, "rms_z": 4.0, "pi95_coverage": 0.4,
            "alpha_mean": 12.0, "alpha_std": 1.0,
        },
        "single_model_aleatoric_model_00": {
            "nll": 5.5 + tau, "nll_ci": [4.2, 6.4],
            "cal_nll": 2.6, "rms_z": 4.4, "pi95_coverage": 0.37,
            "alpha_mean": 14.0, "alpha_std": 1.2,
        },
        "ensemble_aleatoric_only": {
            "nll": 4.0 + tau, "nll_ci": [3.4, 4.8],
            "cal_nll": 2.4, "rms_z": 3.4, "pi95_coverage": 0.48,
            "alpha_mean": 8.0, "alpha_std": 0.5,
        },
        "ensemble_total_unbiased": {
            "nll": 3.0 + 0.5 * tau, "nll_ci": [2.7, 3.4],
            "cal_nll": 2.2, "rms_z": 1.2, "pi95_coverage": 0.90,
            "cal_pi95_coverage": 0.94, "alpha_mean": 1.2,
            "alpha_std": 0.1,
        },
        "ensemble_total_plugin": {
            "nll": 3.1 + 0.5 * tau, "nll_ci": [2.8, 3.5],
            "cal_nll": 2.2, "rms_z": 1.3, "pi95_coverage": 0.88,
            "alpha_mean": 1.3, "alpha_std": 0.1,
        },
        "homoscedastic_baseline": {
            "nll": 2.8, "nll_ci": [2.5, 3.1],
            "cal_nll": 2.8, "rms_z": 0.9, "pi95_coverage": 0.95,
            "alpha_mean": 1.0, "alpha_std": 0.0,
        },
    }
    cal_summary = {
        "M": M, "K": K, "N": N, "cutoff": 15.0,
        "protein_corr": {
            "global_epistemic": {
                "prot_err_tm_mean": {
                    "spearman": 0.50, "spearman_ci": [0.2, 0.7]},
                "prot_err_lddt_hard_mean": {
                    "spearman": 0.60, "spearman_ci": [0.3, 0.8]},
            },
        },
        "pooled_residue": {
            "local_epistemic": {
                "res_err_lddt_hard": {
                    "spearman": 0.55, "spearman_ci": [0.3, 0.7]},
            },
        },
        "within_protein": {
            "local_epistemic": {
                "res_err_lddt_hard": {
                    "median": 0.40, "fraction_positive": 0.90},
            },
        },
        "selective_protein": {
            "1 - tm_mean": {
                "global_epistemic": {
                    "aurc": 0.20, "e_aurc": 0.06,
                    "value_at_coverage": {"80%": 0.80},
                },
            },
            "1 - lddt_ca_hard_mean": {
                "global_epistemic": {"aurc": 0.25, "e_aurc": 0.08},
            },
        },
        "selective_residue": {
            "1 - lddt_ca_hard": {
                "local_epistemic": {"aurc": 0.15, "e_aurc": 0.05},
            },
        },
        "auroc_protein": {
            "global_epistemic": {
                "tm_mean < 0.50": {"auroc": 0.85},
            },
            "local_epistemic_mean": {
                "lddt_ca_hard_mean < 0.60": {"auroc": 0.90},
            },
        },
        "auroc_residue": {
            "local_epistemic": {
                "lddt_ca_hard < 0.60": {"auroc": 0.88},
            },
        },
        "pairwise_nll": {
            "regions": {
                "global": dict(nll_items),
                "local": dict(nll_items),
            },
        },
        "single_model_baseline": {
            "n_models": M,
            "predictors": ["model_global_within_unbiased"],
            "residue_predictors": ["model_local_within_unbiased"],
            "aggregate": {
                "proteins": {
                    "model_global_within_unbiased": {
                        "spearman_vs_tm_err": {
                            "mean": 0.40 + 0.05 * tau, "std": 0.02},
                        "spearman_vs_lddt_err": {
                            "mean": 0.50, "std": 0.02},
                        "aurc_tm": {"mean": 0.25, "std": 0.01},
                        "e_aurc_tm": {"mean": 0.07, "std": 0.01},
                        "retained_tm_80": {"mean": 0.78, "std": 0.01},
                        "auroc_tm50": {"mean": 0.82, "std": 0.01},
                        "auroc_lddt60": {"mean": 0.85, "std": 0.01},
                    },
                },
                "residues": {
                    "model_local_within_unbiased": {
                        "spearman_lddt": {
                            "mean": 0.45, "std": 0.01},
                        "within_chain_median_rho": {
                            "mean": 0.20, "std": 0.01},
                        "within_chain_fraction_positive": {
                            "mean": 0.90, "std": 0.01},
                        "auroc_lddt60": {"mean": 0.80, "std": 0.01},
                    },
                },
                "nll_global": {
                    "nll": {"mean": 6.0, "std": 0.5},
                    "rms_z": {"mean": 5.0, "std": 0.2},
                    "pi95_coverage": {"mean": 0.30, "std": 0.02},
                },
                "nll_local": {
                    "nll": {"mean": 4.0, "std": 0.3},
                    "rms_z": {"mean": 4.0, "std": 0.2},
                    "pi95_coverage": {"mean": 0.35, "std": 0.02},
                },
            },
        },
    }
    for region in ("global", "local"):
        cal_summary["pairwise_nll"]["regions"][region][
            "floor_sensitivity"] = {
            "0.0001": {
                name: item["nll"] * 2.0
                for name, item in nll_items.items()},
            "0.01": {
                name: item["nll"] for name, item in nll_items.items()},
            "0.1": {
                name: item["nll"] * 0.5
                for name, item in nll_items.items()},
        }
    (cal_dir / "calibration_summary.json").write_text(
        json.dumps(cal_summary))
    ens_summary = {
        "M": M, "K": K, "N": N, "sampler": sampler, "tau": tau,
        "steps": 10, "eta": 0.05, "seed": 42,
    }
    (run_dir / "ensemble_summary.json").write_text(
        json.dumps(ens_summary))
    return run_dir


def test_tau_sweep_end_to_end_report(tmp_path: Path) -> None:
    root = tmp_path / "sweep"
    _make_condition(root, "sde_tau0.3", "sde", 0.3, seed=1)
    _make_condition(root, "ode_tau0.0", "ode", 0.0, seed=2)
    paths = discover_conditions([root])
    assert {p.name for p in paths} == {"ode_tau0.0", "sde_tau0.3"}
    cond = load_condition(root / "ode_tau0.0")
    assert cond["sampler"] == "ode" and cond["tau"] == 0.0
    out = tmp_path / "report"
    (tmp_path / "sweep_manifest.json").write_text(
        json.dumps({"format": "test"}))
    report = run_tau_sweep(
        [root], out, k_values=[2, 4], k_repeats=2, seed=1,
        plotly_js="directory")
    assert report.exists()
    summary = json.loads((out / "tau_sweep_summary.json").read_text())
    assert summary["format"] == "foldit-tau-sweep-v1"
    assert summary["failure_autopsy"]["n_proteins"] == 2
    assert summary["failure_autopsy"]["medians"]["median_rg"] > 0
    conditions = summary["conditions"]
    assert [c["run"] for c in conditions] == ["ode_tau0.0", "sde_tau0.3"]
    first = conditions[0]
    for key in (
        "quality", "anova", "collinearity", "ranking", "finite_k",
        "single_model_baseline",
    ):
        assert key in first
    assert first["quality"]["tm_mean"] > 0
    assert "tm_member_medoid_mean" in first["quality"]
    assert first["anova"]["global"]["epistemic_unbiased"] >= 0
    assert 0.0 <= first["anova"]["global"]["zero_clipped_pairs_pct"] <= 100
    assert "protein_spearman_vs_tm" in first["ranking"]
    assert "nll" in first["ranking"]
    assert "nll_floor_sensitivity" in first["ranking"]
    assert (out / "tau_sweep_summary.csv").exists()
    assert (out / "failure_autopsy.json").exists()
    assert (out / "failure_autopsy.csv").exists()
    assert (out / "plotly.min.js").exists()
    text = report.read_text(errors="ignore")
    plain = norm_text(text)
    assert "max-width: 1240px" in text
    assert '<details class="aux"' in text
    assert "Core Temperature Dynamics" in plain
    assert "Structural Quality vs. τ" in plain
    assert "ANOVA Variance Decomposition vs. τ" in plain
    assert "Probabilistic Calibration vs. τ" in plain
    assert "Disentanglement & Error Ranking vs. τ" in plain
    assert "Headline Tables" in plain
    assert "Multi-τ Headline Summary" in plain
    assert "Deep Ensemble vs. Single-Model Spread (Baseline 1)" in plain
    assert "Overconfident Failure Autopsy" in plain
    assert "Top Overconfident Failures" in plain
    assert text.count('<div class="kpi">') == 5
    assert "Sweep Scope" in plain
    assert "Peak Fold Quality" in plain
    assert "Best Local NLL Calibration" in plain
    assert "Disentanglement Shift" in plain
    assert "Deep Ensemble vs. Single-Model (" in plain
    headline_html = text.split('<details class="aux"', 1)[0]
    assert headline_html.count("Plotly.newPlot") == 5
    assert "Finite-K" not in norm_text(headline_html)
    aux = find_aux_details(text)
    assert "Finite-K Estimator Sanity Check" in norm_text(aux)
    assert aux.count("Plotly.newPlot") == 1
    assert text.count("Plotly.newPlot") == 6
    assert "failure_autopsy.json" in text
    assert "failure_autopsy.csv" in text
    assert "sweep_manifest.json" in text
    assert max(table_row_counts(text)) < 174
    glossary = find_glossary(text)
    assert glossary and glossary_groups_nonempty(glossary)
    assert glossary_summary_count(glossary) is not None
    assert not unused_glossary_terms(text)


def _make_autopsy_condition(tmp_path: Path) -> Path:
    run_dir = tmp_path / "sde_tau0.01"
    cal_dir = run_dir / "calibration_report"
    cal_dir.mkdir(parents=True)
    ids = [
        "3g2b-1.pickle", "7vz2-1.pickle", "good-1.pickle",
        "near-1.pickle",
    ]
    chains = ["A"] * len(ids)
    L = 6
    scalings = [3.0, 2.6, 1.5, 1.4]
    true = np.zeros((len(ids), L, 3), dtype=np.float32)
    t = np.arange(L, dtype=np.float64)
    for i, scale in enumerate(scalings):
        true[i] = np.stack(
            [scale * t, np.zeros(L), np.zeros(L)], axis=-1)
    specs = [
        (0.10, 0.10, 0.88, 0.50),
        (0.20, 0.09, 0.90, 0.08),
        (0.85, 2.00, 0.80, 0.95),
        (0.80, 2.40, 0.78, -0.20),
    ]
    rows = []
    for i, (tm, epi, hard, rho) in enumerate(specs):
        rows.append({
            "id": ids[i], "chain": chains[i], "length": L,
            "tm_mean": tm, "tm_ens_medoid": tm,
            "tm_mirror_inv_mean": tm,
            "lddt_ca_hard_mean": hard,
            "rmsd_angstrom": 2.0 + i,
            "global_epistemic_unbiased": epi,
            "global_aleatoric_unbiased": 0.05,
            "prot_mirror_flip_rate_pct": 4.0 * i,
            "within_spearman_epistemic_lddt": rho,
            "global_epistemic_plugin": epi,
            "local_epistemic_unbiased": epi / 10.0,
            "local_aleatoric_unbiased": 0.02,
            "index": i,
        })
    with open(cal_dir / "calibration_per_protein.csv", "w",
              newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    valid = np.ones((len(ids), L), dtype=np.float32)
    for m in range(2):
        mdir = run_dir / f"model_{m:02d}"
        mdir.mkdir()
        np.savez(
            mdir / "samples.npz",
            coords=np.repeat(true[:, None], 3, axis=1),
            valid=valid,
            true=true,
            ids=np.array(ids),
            chains=np.array(chains),
            lengths=np.full(len(ids), L, dtype=np.int64),
            lddt_hard=np.full(
                (len(ids), 3, L), 0.80 + 0.01 * m,
                dtype=np.float32),
        )
    (run_dir / "ensemble_summary.json").write_text(json.dumps({
        "M": 2, "K": 3, "N": len(ids), "sampler": "sde",
        "tau": 0.01, "steps": 10, "eta": 0.05, "seed": 42,
    }))
    return run_dir


def test_compute_failure_autopsy_geometry(tmp_path: Path) -> None:
    run_dir = _make_autopsy_condition(tmp_path)
    autopsy = compute_failure_autopsy(run_dir)
    L = 6
    expected_rg = 3.0 * math.sqrt((L * L - 1) / 12.0)
    expected_dnc = 3.0 * (L - 1)
    record = next(
        r for r in autopsy["proteins"] if r["id"] == "3g2b-1.pickle")
    assert math.isclose(record["rg"], expected_rg, rel_tol=1e-5)
    assert math.isclose(record["d_nc"], expected_dnc, rel_tol=1e-5)
    assert math.isclose(
        record["rg_over_L13"], expected_rg / (L ** (1.0 / 3.0)),
        rel_tol=1e-5)
    assert autopsy["n_proteins"] == 4
    assert autopsy["medians"]["median_rg"] > 0
    assert autopsy["medians"]["median_d_nc"] > 0
    assert (
        autopsy["top_overconfident_low_tm"][0]["id"]
        == "3g2b-1.pickle")
    assert (
        autopsy["top_underconfident"][0]["id"] == "near-1.pickle")
    assert (
        autopsy["bottom_within_chain_rho"][0]["id"]
        == "near-1.pickle")
    assert autopsy["bottom_within_chain_rho"][0][
        "res_hard_lddt_iqr"] == 0.0
    diag = autopsy["compactness_diagnostic"]
    assert diag["n_chains"] == 4
    for key in (
        "spearman_rg_vs_tm_err", "spearman_rg_vs_rank_gap",
        "pearson_rg_vs_tm_err", "pearson_rg_vs_rank_gap",
    ):
        assert key in diag
    assert compute_failure_autopsy(run_dir) == autopsy


def test_run_sweep_conditions_skip_and_force(tmp_path: Path) -> None:
    assert parse_condition_spec("sde:0.7") == ("sde", "0.7", 0.7)
    assert parse_condition_spec("ode:0.0") == ("ode", "0.0", 0.0)
    root = tmp_path / "sweep"
    existing = root / "sde_tau0.01"
    cal_dir = existing / "calibration_report"
    cal_dir.mkdir(parents=True)
    ens_path = existing / "ensemble_summary.json"
    cal_path = cal_dir / "calibration_summary.json"
    ens_path.write_text('{"keep": "ensemble"}')
    cal_path.write_text('{"keep": "calibration"}')
    calls: list[tuple[str, str, float]] = []

    def stub(manifest, run_dir, sampler, tau, params):
        calls.append((Path(run_dir).name, sampler, tau))
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "ensemble_summary.json").write_text("{}")
        out_cal = run_dir / "calibration_report"
        out_cal.mkdir(exist_ok=True)
        (out_cal / "calibration_summary.json").write_text("{}")

    manifest = run_sweep_conditions(
        None, root, ["sde:0.01", "sde:0.7"],
        execute_condition=stub, build_report=False)
    assert ens_path.read_text() == '{"keep": "ensemble"}'
    assert cal_path.read_text() == '{"keep": "calibration"}'
    assert calls == [("sde_tau0.7", "sde", 0.7)]
    statuses = [c["status"] for c in manifest["conditions"]]
    assert statuses == ["skipped", "ran"]
    assert [c["condition"] for c in manifest["conditions"]] == [
        "sde:0.01", "sde:0.7"]
    assert manifest["format"] == "foldit-tau-sweep-run-manifest-v1"
    assert "git_commit" in manifest and "args" in manifest
    assert manifest["args"]["num_samples"] == 25
    assert (root / "sweep_manifest.json").exists()
    forced = run_sweep_conditions(
        None, root, ["sde:0.01"], force=True,
        execute_condition=stub, build_report=False)
    assert forced["conditions"][0]["status"] == "ran"
    assert calls[-1] == ("sde_tau0.01", "sde", 0.01)
