"""Tests for the multi-tau sweep analysis and HTML report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from foldit.schema import off_diagonal_upper_mean
from foldit.tau_sweep import (
    compute_finite_k_bias,
    discover_conditions,
    load_condition,
    run_tau_sweep,
)
from foldit.uncertainty import decompose_uncertainty
from report_helpers import (
    find_glossary,
    glossary_groups_nonempty,
    norm_text,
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
            "prot_mirror_flip_rate_pct": 5.0 + 0.5 * i,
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
    for m in range(M):
        mdir = run_dir / f"model_{m:02d}"
        mdir.mkdir()
        np.savez(
            mdir / "samples.npz",
            coords=coords[m], valid=valid,
            tm_vs_true=np.full((N, K), 0.70 + 0.01 * m, dtype=np.float32),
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
                "global": nll_items,
                "local": nll_items,
            },
        },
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
    report = run_tau_sweep(
        [root], out, k_values=[2, 4], k_repeats=2, seed=1,
        plotly_js="directory")
    assert report.exists()
    summary = json.loads((out / "tau_sweep_summary.json").read_text())
    assert summary["format"] == "foldit-tau-sweep-v1"
    conditions = summary["conditions"]
    assert [c["run"] for c in conditions] == ["ode_tau0.0", "sde_tau0.3"]
    first = conditions[0]
    for key in ("quality", "anova", "collinearity", "ranking", "finite_k"):
        assert key in first
    assert first["quality"]["tm_mean"] > 0
    assert first["anova"]["global"]["epistemic_unbiased"] >= 0
    assert 0.0 <= first["anova"]["global"]["zero_clipped_pairs_pct"] <= 100
    assert "protein_spearman_vs_tm" in first["ranking"]
    assert "nll" in first["ranking"]
    assert (out / "tau_sweep_summary.csv").exists()
    assert (out / "plotly.min.js").exists()
    text = report.read_text(errors="ignore")
    plain = norm_text(text)
    assert "max-width: 1240px" in text
    assert '<details class="aux"' in text
    assert "Global & Local Variance vs. τ" in plain
    assert "Finite-K Bias" in plain
    assert "Structural Quality vs. τ" in plain
    assert "Probabilistic Calibration vs. τ" in plain
    assert "Aleatoric–Epistemic Collinearity vs. τ" in plain
    assert "Error Ranking" in plain
    assert text.count("Plotly.newPlot") >= 6
    glossary = find_glossary(text)
    assert glossary and glossary_groups_nonempty(glossary)
    assert not unused_glossary_terms(text)
