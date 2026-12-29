"""Tests for the reproducible study report module and CLI artifacts."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from foldit.schema import off_diagonal_upper_mean
from foldit.study_report import (
    DEFAULT_COLD_REF,
    STUDY_CONDITIONS,
    build_study_report,
    compute_failure_autopsy,
    condition_is_ready,
    parse_condition_ref,
    run_study,
    validate_prerequisites,
)
from foldit.uncertainty import decompose_uncertainty
from report_helpers import (
    find_details,
    find_glossary,
    glossary_groups_nonempty,
    glossary_summary_count,
    norm_text,
    table_row_counts,
    unused_glossary_terms,
)

DEFAULT_LENGTHS = (40, 45, 50, 65, 70, 75, 95, 100, 105)


def _curve(base: float) -> dict[str, list[float]]:
    return {
        "coverage": [0.0, 0.5, 0.8, 1.0],
        "risk": [base * 0.5, base * 0.7, base * 0.85, base],
    }


def _selective_block(risk: float) -> dict[str, object]:
    return {
        "aurc": risk * 0.9,
        "oracle_aurc": risk * 0.8,
        "e_aurc": risk * 0.1,
        "random_aurc": risk,
        "risk_at_coverage": {"50%": risk * 0.9, "80%": risk},
        "value_at_coverage": {
            "50%": 1.0 - risk * 0.9,
            "80%": 1.0 - risk,
            "100%": 1.0 - risk * 1.1,
        },
        "curve": _curve(risk),
    }


def _nll_item(scale: float, tau: float) -> dict[str, object]:
    return {
        "nll": scale + tau,
        "nll_ci": [scale - 0.2, scale + 0.2],
        "median_nll": scale,
        "cal_nll": 1.0 + 0.1 * tau,
        "rms_z": 1.2,
        "pi95_coverage": 0.90,
        "cal_pi95_coverage": 0.95,
        "cal_rms_z": 1.0,
        "alpha_mean": 1.1,
        "alpha_std": 0.05,
        "n_proteins": 9,
        "n_pairs_mean": 100.0,
    }


def _write_calibration_summary(
    cal_dir: Path, *, m: int, k: int, n: int, tau: float
) -> None:
    nll_items = {
        "single_model_aleatoric": _nll_item(5.0, tau),
        "single_model_aleatoric_model_00": _nll_item(5.5, tau),
        "ensemble_aleatoric_only": _nll_item(4.0, tau),
        "ensemble_total_unbiased": _nll_item(3.0 + 0.5 * tau, tau),
        "ensemble_total_plugin": _nll_item(3.1 + 0.5 * tau, tau),
        "homoscedastic_baseline": _nll_item(2.8, 0.0),
    }
    floor_sensitivity = {
        "0.0001": {name: item["nll"] * 1.2
                   for name, item in nll_items.items()},
        "0.01": {name: item["nll"] for name, item in nll_items.items()},
        "0.1": {name: item["nll"] * 0.8
                for name, item in nll_items.items()},
    }
    regions = {
        region: {**nll_items, "floor_sensitivity": floor_sensitivity}
        for region in ("global", "local")
    }
    predictor_block = {
        "spearman_vs_tm_err": {"mean": 0.40 + 0.05 * tau, "std": 0.02},
        "spearman_vs_lddt_err": {"mean": 0.50, "std": 0.02},
        "aurc_tm": {"mean": 0.25, "std": 0.01},
        "e_aurc_tm": {"mean": 0.07, "std": 0.01},
        "retained_tm_80": {"mean": 0.78, "std": 0.01},
        "auroc_tm50": {"mean": 0.82, "std": 0.01},
        "auroc_lddt60": {"mean": 0.85, "std": 0.01},
    }
    residue_block = {
        "spearman_lddt": {"mean": 0.65, "std": 0.01},
        "within_chain_median_rho": {"mean": 0.40, "std": 0.01},
        "within_chain_fraction_positive": {"mean": 0.95, "std": 0.01},
        "auroc_lddt60": {"mean": 0.90, "std": 0.01},
    }
    summary = {
        "format": "foldit-calibration-report-v1",
        "M": m,
        "K": k,
        "N": n,
        "cutoff": 15.0,
        "estimator": "unbiased",
        "seed": 42,
        "protein_corr": {
            "global_epistemic": {
                "prot_err_tm_mean": {
                    "spearman": 0.50 + 0.05 * tau,
                    "spearman_ci": [0.2, 0.7],
                },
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
                    "median": 0.50, "fraction_positive": 0.90},
            },
        },
        "selective_protein": {
            "1 - tm_mean": {
                "global_epistemic": _selective_block(0.20),
                "local_epistemic_mean": _selective_block(0.22),
                "random": _selective_block(0.28),
                "oracle": _selective_block(0.16),
            },
            "1 - lddt_ca_hard_mean": {
                "global_epistemic": _selective_block(0.25),
            },
        },
        "selective_residue": {
            "1 - lddt_ca_hard": {
                "local_epistemic": _selective_block(0.15),
                "random": _selective_block(0.24),
                "oracle": _selective_block(0.12),
            },
        },
        "auroc_protein": {
            "global_epistemic": {
                "tm_mean < 0.50": {
                    "auroc": 0.85, "ci": [0.7, 0.95]},
                "lddt_ca_hard_mean < 0.60": {"auroc": 0.73},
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
        "pairwise_nll": {"regions": regions},
        "single_model_baseline": {
            "n_models": m,
            "predictors": ["model_global_within_unbiased"],
            "residue_predictors": ["model_local_within_unbiased"],
            "aggregate": {
                "proteins": {
                    "model_global_within_unbiased": predictor_block,
                },
                "residues": {
                    "model_local_within_unbiased": residue_block,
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
    (cal_dir / "calibration_summary.json").write_text(
        json.dumps(summary))


def _make_study_condition(
    root: Path,
    name: str,
    sampler: str,
    tau: float,
    *,
    seed: int,
    m: int = 3,
    k: int = 4,
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    steps: int = 10,
) -> Path:
    rng = np.random.default_rng(seed)
    n = len(lengths)
    lmax = max(lengths)
    valid = np.zeros((n, lmax), dtype=np.float32)
    true = np.zeros((n, lmax, 3), dtype=np.float32)
    scales = np.linspace(0.4, 1.6, n)
    for i, length in enumerate(lengths):
        valid[i, :length] = 1.0
        t = np.arange(length, dtype=np.float64)
        true[i, :length] = np.stack(
            [scales[i] * t, np.zeros(length), np.zeros(length)],
            axis=-1,
        ).astype(np.float32)
    coords = (
        true.astype(np.float64)[None, :, None]
        + rng.normal(scale=0.35, size=(m, 1, k, lmax, 3))
        + rng.normal(scale=0.05, size=(m, 1, 1, lmax, 3))
    ).astype(np.float32)
    run_dir = root / name
    cal_dir = run_dir / "calibration_report"
    cal_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for i in range(n):
        length = int(lengths[i])
        stack = np.stack([
            coords[mm, i][:, :length].astype(np.float64)
            for mm in range(m)
        ])
        scores = decompose_uncertainty(stack, cutoff=15.0)
        tm = float(0.70 + 0.02 * i)
        rows.append({
            "id": f"prot{i}-1.pickle",
            "chain": "A",
            "length": length,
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
            "tm_mean": tm,
            "tm_ens_medoid": tm + 0.02,
            "lddt_ca_hard_mean": 0.80 - 0.02 * i,
            "rmsd_angstrom": 2.0 + 0.1 * i,
            "tm_mirror_inv_mean": tm,
            "prot_mirror_flip_rate_pct": 5.0 + 0.5 * i,
            "within_spearman_epistemic_lddt": 0.30 + 0.05 * i,
            "index": i,
        })
        np.savez(
            run_dir / f"protein_{i:04d}.npz",
            between_unbiased=scores["between_unbiased"],
            mean_distance=scores["mean_distance"],
            local_between_unbiased=scores["local_between_unbiased"],
            local_within_unbiased=scores["local_within_unbiased"],
        )
    with open(cal_dir / "calibration_per_protein.csv", "w",
              newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    ids = np.array([f"prot{i}-1.pickle" for i in range(n)])
    chains = np.array(["A"] * n)
    lengths_arr = np.array(lengths, dtype=np.int64)
    for mm in range(m):
        mdir = run_dir / f"model_{mm:02d}"
        mdir.mkdir(exist_ok=True)
        tm_table = np.clip(
            0.75 - 0.03 * np.arange(n)[:, None] + 0.02 * mm,
            0.05, 0.99,
        )
        tm_table = np.repeat(tm_table, k, axis=1)
        lddt = np.zeros((n, k, lmax), dtype=np.float32)
        for i, length in enumerate(lengths):
            lddt[i, :, :length] = 0.60 + 0.01 * mm + 0.002 * i
        np.savez(
            mdir / "samples.npz",
            coords=coords[mm],
            valid=valid,
            tm_vs_true=tm_table.astype(np.float32),
            true=true,
            ids=ids,
            chains=chains,
            lengths=lengths_arr,
            medoid=np.zeros(n, dtype=np.int32),
            lddt_hard=lddt,
        )
        per_protein = [
            {
                "id": f"prot{i}-1.pickle",
                "chain": "A",
                "length": int(lengths[i]),
                "bond_len_err_angstrom": 0.04 + 0.01 * mm,
                "clash_excess_per_res_angstrom": 0.002 + 0.001 * i,
                "chirality_right_pct": 100.0 - 5.0 * mm,
            }
            for i in range(n)
        ]
        (mdir / "per_protein.json").write_text(json.dumps(per_protein))
    ens_summary = {
        "M": m,
        "K": k,
        "N": n,
        "sampler": sampler,
        "tau": tau,
        "steps": steps,
        "eta": 0.05,
        "seed": 42,
    }
    (run_dir / "ensemble_summary.json").write_text(
        json.dumps(ens_summary))
    (run_dir / "ensemble_report.html").write_text("<html>stub</html>")
    (cal_dir / "calibration_report.html").write_text("<html>stub</html>")
    _write_calibration_summary(cal_dir, m=m, k=k, n=n, tau=tau)
    return run_dir


def _make_manifest(root: Path, n_members: int = 3) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    members = []
    for i in range(n_members):
        folder = root / f"member_{i:02d}"
        folder.mkdir(exist_ok=True)
        (folder / "best.pt").write_bytes(b"stub")
        members.append({
            "dir": folder.name,
            "index": i,
            "status": "completed",
        })
    path = root / "manifest.json"
    path.write_text(json.dumps({
        "format": "foldit-ensemble-manifest-v1",
        "config_snapshot": "config.yaml",
        "config_hash": "stub",
        "members": members,
    }))
    return path


def test_parse_condition_ref_accepts_both_forms() -> None:
    colon = parse_condition_ref("sde:0.01")
    underscore = parse_condition_ref("sde_tau0.01")
    assert colon == underscore
    assert colon.run_name == "sde_tau0.01"
    assert colon.condition == "sde:0.01"
    assert colon.label == "SDE τ = 0.01"
    assert parse_condition_ref("ode:0.0").is_ode
    assert parse_condition_ref("sde:1.0").tau_label == "1"
    assert DEFAULT_COLD_REF == "sde:0.01"
    assert len(STUDY_CONDITIONS) == 9
    with pytest.raises(ValueError):
        parse_condition_ref("zzz:1.0")
    with pytest.raises(ValueError):
        parse_condition_ref("sde")
    with pytest.raises(ValueError):
        parse_condition_ref("sde:-1")


def test_validate_prerequisites(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_prerequisites(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "wrong"}))
    with pytest.raises(ValueError):
        validate_prerequisites(bad)
    manifest = _make_manifest(tmp_path)
    info = validate_prerequisites(manifest)
    assert info["n_members"] == 3
    assert len(info["checkpoints"]) == 3
    assert info["config_hash"] == "stub"
    incomplete = json.loads(manifest.read_text())
    incomplete["members"][1]["status"] = "running"
    bad_member = tmp_path / "incomplete.json"
    bad_member.write_text(json.dumps(incomplete))
    with pytest.raises(ValueError):
        validate_prerequisites(bad_member)


def test_condition_is_ready_matches_metadata(tmp_path: Path) -> None:
    root = tmp_path / "study"
    run_dir = _make_study_condition(
        root, "sde_tau0.01", "sde", 0.01, seed=1)
    ref = parse_condition_ref("sde:0.01")
    assert condition_is_ready(
        run_dir, ref, M=3, K=4, N=len(DEFAULT_LENGTHS), steps=10)
    assert not condition_is_ready(
        run_dir, ref, M=3, K=5, N=len(DEFAULT_LENGTHS), steps=10)
    assert not condition_is_ready(
        run_dir, ref, M=3, K=4, N=len(DEFAULT_LENGTHS), steps=20)
    assert not condition_is_ready(
        run_dir, parse_condition_ref("sde:0.3"),
        M=3, K=4, N=len(DEFAULT_LENGTHS), steps=10)
    assert not condition_is_ready(
        tmp_path / "missing", ref, M=3, K=4,
        N=len(DEFAULT_LENGTHS), steps=10)


def test_run_study_reuses_and_forces(tmp_path: Path) -> None:
    root = tmp_path / "study"
    manifest = _make_manifest(root)
    _make_study_condition(root, "sde_tau0.01", "sde", 0.01, seed=1)
    calls: list[tuple[str, str, float]] = []

    def stub(_manifest, run_dir, sampler, tau, _params):
        calls.append((Path(run_dir).name, sampler, tau))
        _make_study_condition(
            root, Path(run_dir).name, sampler, tau, seed=7)
        assert _manifest is not None

    out_dir = tmp_path / "out"
    doc = run_study(
        manifest=manifest,
        study_root=root,
        out_dir=out_dir,
        conditions=["sde:0.01", "sde:0.1"],
        cold_ref="sde:0.01",
        num_samples=4,
        max_proteins=len(DEFAULT_LENGTHS),
        steps=10,
        seed=42,
        execute_condition=stub,
        build_report=False,
    )
    assert calls == [("sde_tau0.1", "sde", 0.1)]
    assert [c["status"] for c in doc["conditions"]] == ["reused", "ran"]
    assert doc["format"] == "foldit-study-report-run-manifest-v1"
    assert doc["args"]["num_samples"] == 4
    assert doc["prerequisites"]["n_members"] == 3
    assert "git_commit" in doc and "args" in doc
    manifest_path = out_dir / "study_manifest.json"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text())["conditions"][0][
        "status"] == "reused"

    forced = run_study(
        manifest=manifest,
        study_root=root,
        out_dir=out_dir,
        conditions=["sde:0.01"],
        cold_ref="sde:0.01",
        num_samples=4,
        max_proteins=len(DEFAULT_LENGTHS),
        steps=10,
        seed=42,
        force=True,
        execute_condition=stub,
        build_report=False,
    )
    assert [c["status"] for c in forced["conditions"]] == ["ran"]
    assert calls[-1] == ("sde_tau0.01", "sde", 0.01)


def test_compute_failure_autopsy_geometry_and_bins(tmp_path: Path) -> None:
    root = tmp_path / "study"
    lengths = (40, 45, 50, 65, 70, 75, 95, 100, 105)
    run_dir = _make_study_condition(
        root, "sde_tau0.01", "sde", 0.01, seed=3, lengths=lengths)
    autopsy = compute_failure_autopsy(run_dir)
    assert autopsy["source_run"] == "sde_tau0.01"
    assert autopsy["n_proteins"] == len(lengths)
    scales = np.linspace(0.4, 1.6, len(lengths))
    record = next(
        r for r in autopsy["proteins"] if r["id"] == "prot0-1.pickle")
    length = lengths[0]
    expected_rg = scales[0] * math.sqrt((length * length - 1) / 12.0)
    expected_dnc = scales[0] * (length - 1)
    assert math.isclose(record["rg"], expected_rg, rel_tol=1e-4)
    assert math.isclose(record["d_nc"], expected_dnc, rel_tol=1e-4)
    assert math.isclose(
        record["rg_over_L13"], expected_rg / (length ** (1.0 / 3.0)),
        rel_tol=1e-4)
    assert autopsy["medians"]["median_rg"] > 0
    assert autopsy["medians"]["median_d_nc"] > 0
    assert autopsy["medians"]["median_rg_over_L13"] > 0
    bins = autopsy["length_stratification"]
    assert [b["label"] for b in bins] == ["30–59", "60–89", "90–128"]
    assert [b["n"] for b in bins] == [3, 3, 3]
    for block in bins:
        assert math.isfinite(block["tm_mean"])
        assert math.isfinite(block["spearman_epi_vs_tm_err"])
        assert math.isfinite(
            block["spearman_local_epi_vs_hard_lddt_err"])
    assert len(autopsy["top_overconfident_failures"]) == 5
    top = autopsy["top_overconfident_failures"][0]
    for key in ("id", "L", "tm_mean", "hard_lddt", "global_epi",
                "rg_over_L13", "within_chain_rho", "rank_gap"):
        assert key in top
    assert compute_failure_autopsy(run_dir) == autopsy


def test_study_report_headline_purity(tmp_path: Path) -> None:
    root = tmp_path / "study"
    specs = (
        ("ode_tau0.0", "ode", 0.0, 1),
        ("sde_tau0.01", "sde", 0.01, 2),
        ("sde_tau0.3", "sde", 0.3, 3),
    )
    for name, sampler, tau, seed in specs:
        _make_study_condition(
            root, name, sampler, tau, seed=seed)
    out = tmp_path / "report"
    outputs = build_study_report(
        study_root=root,
        out_dir=out,
        cold_ref="sde_tau0.01",
        conditions=["ode:0.0", "sde:0.01", "sde:0.3"],
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = norm_text(text)
    assert "max-width: 1240px" in text
    assert "SSY317 Study Report" in plain
    assert text.count('<div class="kpi">') == 5
    for label in (
        "Evaluation Scope", "Selective Prediction",
        "Peak Raw Local NLL Calibration", "Collinearity Broken by τ",
    ):
        assert label in plain
    headline = text.split('<details class="aux"', 1)[0]
    assert headline.count("Plotly.newPlot") == 6
    assert text.count("Plotly.newPlot") == 6
    appendix = find_details(text, "appendix")
    assert appendix and appendix.count("Plotly.newPlot") == 0
    assert "Finite-K" not in norm_text(headline)
    assert "Finite-K" in norm_text(appendix)
    assert max(table_row_counts(headline)) <= 10
    assert "coming soon" not in plain.lower()
    for heading in (
        "Cold Collinearity & Temperature-Driven Disentanglement",
        "ODE vs. SDE Dynamics & The Accuracy–Calibration Tradeoff",
        "Near-Oracle Selective Prediction & Failure Detection",
        "Extended-Chain / Global-Hinge Failure Autopsy",
    ):
        assert heading in plain
    assert len(_section_ids(headline)) == 4
    glossary = find_glossary(text)
    assert glossary and glossary_groups_nonempty(glossary)
    assert glossary_summary_count(glossary) is not None
    assert not unused_glossary_terms(text)
    summary = json.loads(outputs["summary_json"].read_text())
    assert summary["format"] == "foldit-study-report-v1"
    assert summary["study"]["cold_ref"] == "sde:0.01"
    assert len(summary["conditions"]) == 3
    assert summary["headline"]["scope"]["n_conditions"] == 3
    assert summary["failure_autopsy"]["n_proteins"] == len(
        DEFAULT_LENGTHS)
    assert summary["method_sanity"]["mirror_flip"]["n_chains"] == len(
        DEFAULT_LENGTHS)
    with open(outputs["summary_csv"], newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3
    assert csv_rows[0]["condition"] == "ode:0.0"
    autopsy_json = json.loads((out / "failure_autopsy.json").read_text())
    assert autopsy_json["n_proteins"] == len(DEFAULT_LENGTHS)
    with open(out / "failure_autopsy.csv", newline="") as fh:
        autopsy_rows = list(csv.DictReader(fh))
    assert len(autopsy_rows) == len(DEFAULT_LENGTHS)
    assert (out / "plotly.min.js").is_file()
    assert "study_summary.json" in text
    assert "failure_autopsy.csv" in text
    assert "sde_tau0.01" in text


def _section_ids(html_text: str) -> list[str]:
    return re.findall(r'<section id="[^"]+">', html_text)


def test_study_report_is_reproducible_and_skips_optional(tmp_path: Path) -> None:
    root = tmp_path / "study"
    _make_study_condition(root, "sde_tau0.01", "sde", 0.01, seed=2)
    _make_study_condition(root, "sde_tau1.5", "sde", 1.5, seed=4)
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    for out in (out_a, out_b):
        build_study_report(
            study_root=root, out_dir=out, cold_ref="sde:0.01",
            conditions=["sde:0.01", "sde:1.5"])
    first = (out_a / "study_report.html").read_text(encoding="utf-8")
    second = (out_b / "study_report.html").read_text(encoding="utf-8")
    assert first == second
    assert json.loads(
        (out_a / "study_summary.json").read_text()) == json.loads(
        (out_b / "study_summary.json").read_text())
    plain = norm_text(first)
    assert "Distribution Shift" not in plain
    assert "Four-Way UQ Baselines" not in plain
    assert "Held-Out Test Evaluation" not in plain
    with pytest.raises(NotImplementedError):
        build_study_report(
            study_root=root, out_dir=tmp_path / "c", cold_ref="sde:0.01",
            conditions=["sde:0.01", "sde:1.5"],
            baselines_dir=tmp_path / "baselines")
