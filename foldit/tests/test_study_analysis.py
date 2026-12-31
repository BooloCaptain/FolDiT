"""Tests for the multi-tau compute analysis (study_analysis)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from foldit import study_analysis as sa
from foldit.schema import off_diagonal_upper_mean
from foldit.study_analysis import (
    canonical_run_name,
    condition_is_ready,
    discover_condition_specs,
    discover_condition_dirs,
    load_condition,
    parse_condition_ref,
    resolve_condition_dir,
    run_study_conditions,
    validate_prerequisites,
)
from foldit.uncertainty import decompose_uncertainty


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


def test_discover_and_load_conditions(tmp_path: Path) -> None:
    root = tmp_path / "sweep"
    _make_condition(root, "sde_tau0.3", "sde", 0.3, seed=1)
    _make_condition(root, "sde_tau1.0", "sde", 1.0, seed=2)
    available = discover_condition_dirs(root)
    ref = parse_condition_ref("sde:0.3")
    path = resolve_condition_dir(available, ref)
    assert path == root / "sde_tau0.3"
    cond_sde = load_condition(root / "sde_tau0.3")
    assert cond_sde["sampler"] == "sde"
    assert cond_sde["tau"] == 0.3
    assert cond_sde["M"] == 2 and cond_sde["K"] == 4
    cond_full = load_condition(root / "sde_tau1.0")
    assert cond_full["sampler"] == "sde" and cond_full["tau"] == 1.0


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


def _write_run_condition(
    root: Path,
    name: str,
    sampler: str,
    tau: float,
    *,
    m: int = 2,
    k: int = 2,
    n: int = 2,
    steps: int = 10,
    split: str = "valid",
) -> Path:
    run_dir = root / name
    cal_dir = run_dir / "calibration_report"
    cal_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ensemble_summary.json").write_text(json.dumps({
        "M": m, "K": k, "N": n, "sampler": sampler, "tau": tau,
        "steps": steps, "split": split,
    }))
    (cal_dir / "calibration_summary.json").write_text(json.dumps({
        "M": m, "K": k, "N": n,
    }))
    return run_dir


def test_parse_condition_ref_accepts_both_forms() -> None:
    colon = parse_condition_ref("sde:0.01")
    underscore = parse_condition_ref("sde_tau0.01")
    assert colon == underscore
    assert colon.run_name == "sde_tau0.01"
    assert colon.condition == "sde:0.01"
    assert colon.label == "SDE τ = 0.01"
    assert parse_condition_ref("sde:1.0").tau_label == "1"
    assert len(sa.STUDY_CONDITIONS) == 9
    assert sa.SDE_TEMPERATURES == (
        0.01, 0.1, 0.3, 0.7, 1.0, 1.25, 1.5, 2.0, 3.0)
    assert all(
        parse_condition_ref(spec).sampler == "sde"
        for spec in sa.STUDY_CONDITIONS)
    with pytest.raises(ValueError):
        parse_condition_ref("zzz:1.0")
    with pytest.raises(ValueError):
        parse_condition_ref("ode:0.0")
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
    run_dir = _write_run_condition(root, "sde_tau0.01", "sde", 0.01)
    ref = parse_condition_ref("sde:0.01")
    assert condition_is_ready(
        run_dir, ref, M=2, K=2, N=2, steps=10, split="valid")
    assert not condition_is_ready(
        run_dir, ref, M=2, K=3, N=2, steps=10)
    assert not condition_is_ready(
        run_dir, ref, M=2, K=2, N=2, steps=20)
    assert not condition_is_ready(
        run_dir, parse_condition_ref("sde:0.3"),
        M=2, K=2, N=2, steps=10)
    assert not condition_is_ready(
        run_dir, ref, M=2, K=2, N=2, steps=10, split="test")
    assert not condition_is_ready(
        tmp_path / "missing", ref, M=2, K=2, N=2, steps=10)


def test_run_study_conditions_reuses_and_forces(tmp_path: Path) -> None:
    root = tmp_path / "study"
    manifest = _make_manifest(root, n_members=2)
    _write_run_condition(root, "sde_tau0.01", "sde", 0.01)
    calls: list[tuple[str, str, float]] = []

    def stub(_manifest, run_dir, sampler, tau, _params):
        name = Path(run_dir).name
        calls.append((name, sampler, tau))
        _write_run_condition(root, name, sampler, tau, split="valid")
        assert _manifest is not None

    out_dir = tmp_path / "out"
    doc = run_study_conditions(
        manifest=manifest,
        study_root=root,
        out_dir=out_dir,
        conditions=["sde:0.01", "sde:0.1"],
        num_samples=2,
        max_proteins=2,
        steps=10,
        split="valid",
        seed=42,
        execute=stub,
    )
    assert calls == [("sde_tau0.1", "sde", 0.1)]
    assert [c["status"] for c in doc["conditions"]] == ["reused", "ran"]
    assert doc["format"] == "foldit-study-report-run-manifest-v1"
    assert doc["args"]["num_samples"] == 2
    assert doc["args"]["split"] == "valid"
    assert doc["prerequisites"]["n_members"] == 2
    assert "git_commit" in doc and "args" in doc
    manifest_path = out_dir / "study_manifest.json"
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text())["conditions"][0][
        "status"] == "reused"

    forced = run_study_conditions(
        manifest=manifest,
        study_root=root,
        out_dir=out_dir,
        conditions=["sde:0.01"],
        num_samples=2,
        max_proteins=2,
        steps=10,
        split="valid",
        seed=42,
        force=True,
        execute=stub,
    )
    assert [c["status"] for c in forced["conditions"]] == ["ran"]
    assert calls[-1] == ("sde_tau0.01", "sde", 0.01)


def test_conditions_for_taus() -> None:
    assert sa.conditions_for_taus([0.01, 0.5, 1.0, 1.5]) == [
        "sde:0.01", "sde:0.5", "sde:1", "sde:1.5"]
    with pytest.raises(ValueError):
        sa.conditions_for_taus([])
    with pytest.raises(ValueError):
        sa.conditions_for_taus([-1.0])


def test_study_analysis_run_cli_forwards_taus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake_run(**kwargs):
        seen.update(kwargs)
        return {"format": "stub"}

    monkeypatch.setattr(sa, "run_study_conditions", fake_run)
    manifest = tmp_path / "manifest.json"
    study_root = tmp_path / "study"
    sa.main([
        "run", "--manifest", str(manifest),
        "--study-root", str(study_root),
        "--taus", "0.01", "0.5", "1.0", "1.5",
        "--num-samples", "4", "--max-proteins", "12",
    ])
    assert seen["conditions"] == [
        "sde:0.01", "sde:0.5", "sde:1", "sde:1.5"]
    assert seen["split"] == "valid"
    assert seen["num_samples"] == 4
    assert seen["max_proteins"] == 12
    assert seen["manifest"] == manifest
    assert seen["study_root"] == study_root


def test_canonical_run_name_and_legacy_condition_resolution(
    tmp_path: Path,
) -> None:
    assert canonical_run_name("sde", 1.0) == "sde_tau1.0"
    assert canonical_run_name("sde", 0.01) == "sde_tau0.01"
    root = tmp_path / "sweep"
    legacy = _write_run_condition(
        root, "sde_tau1", "sde", 1.0, split="valid")
    available = discover_condition_dirs(root)
    for spec in ("sde:1", "sde:1.0"):
        resolved = resolve_condition_dir(
            available, parse_condition_ref(spec))
        assert resolved == legacy
    assert discover_condition_specs(root) == ["sde:1"]


def test_run_study_conditions_writes_canonical_tau_directory(
    tmp_path: Path,
) -> None:
    root = tmp_path / "study"
    manifest = _make_manifest(root, n_members=2)
    calls: list[str] = []

    def stub(_manifest, run_dir, sampler, tau, _params):
        name = Path(run_dir).name
        calls.append(name)
        _write_run_condition(
            root, name, sampler, tau, split="valid")

    run_study_conditions(
        manifest=manifest,
        study_root=root,
        out_dir=tmp_path / "out",
        conditions=["sde:1.0"],
        num_samples=2,
        max_proteins=2,
        steps=10,
        split="valid",
        execute=stub,
    )
    assert calls == ["sde_tau1.0"]
    assert (root / "sde_tau1.0").is_dir()


def _write_length_extrap_fixture(
    tmp_path: Path,
) -> tuple[Path, Path]:
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    records = [
        {"file": "a-1.pickle", "chain": "A", "seq": "A" * 100,
         "length": 100, "offset": 0},
        {"file": "b-1.pickle", "chain": "A", "seq": "A" * 100,
         "length": 100, "offset": 100},
        {"file": "c-1.pickle", "chain": "A", "seq": "C" * 100,
         "length": 100, "offset": 200},
        {"file": "d-1.pickle", "chain": "A", "seq": "D" * 150,
         "length": 150, "offset": 300},
        {"file": "e-1.pickle", "chain": "A", "seq": "E" * 200,
         "length": 200, "offset": 450},
        {"file": "f-1.pickle", "chain": "A", "seq": "F" * 300,
         "length": 300, "offset": 650},
        {"file": "g-1.pickle", "chain": "A", "seq": "G" * 400,
         "length": 400, "offset": 950},
    ]
    (parsed_dir / "valid_meta.json").write_text(json.dumps({
        "format": "mini-simplefold-parsed-sidecar-v1",
        "split": "valid",
        "store_max_len": 512,
        "records": records,
    }))
    tm_values = [0.60, 0.80, 0.90, 0.85, 0.70, 0.40, 0.30]
    hard_values = [0.70, 0.80, 0.90, 0.85, 0.70, 0.40, 0.30]
    k_total = 2
    l_max = 400
    n_total = len(records)
    coords = np.zeros((n_total, k_total, l_max, 3), dtype=np.float32)
    true = np.zeros((n_total, l_max, 3), dtype=np.float32)
    valid = np.zeros((n_total, l_max), dtype=np.float32)
    lddt_hard = np.zeros(
        (n_total, k_total, l_max), dtype=np.float32)
    rmsf = np.zeros((n_total, l_max), dtype=np.float32)
    tm = np.zeros((n_total, k_total), dtype=np.float32)
    for idx, rec in enumerate(records):
        length = int(rec["length"])
        xs = np.arange(length, dtype=np.float32)[:, None]
        pts = np.concatenate(
            [xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
        true[idx, :length] = pts
        coords[idx, :, :length] = pts[None]
        valid[idx, :length] = 1.0
        lddt_hard[idx, :, :length] = hard_values[idx]
        rmsf[idx, :length] = 1.0
        tm[idx, :] = tm_values[idx]
    np.savez(
        eval_dir / "samples.npz",
        coords=coords, valid=valid, true=true, lddt_hard=lddt_hard,
        rmsf=rmsf, tm_vs_true=tm,
        medoid=np.zeros(n_total, dtype=np.int32),
        ids=np.array([r["file"] for r in records]),
        chains=np.array([r["chain"] for r in records]),
        lengths=np.array(
            [r["length"] for r in records], dtype=np.int64),
        checkpoint="member_00/best.pt", seed=np.int64(42),
    )
    (eval_dir / "summary.json").write_text(json.dumps({
        "K": k_total, "tau": 1.0, "eta": 0.05, "steps": 200,
        "seed": 42, "split": "valid",
        "checkpoint": "member_00/best.pt",
    }))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"data:\n  parsed_dir: {parsed_dir}\n")
    return cfg_path, eval_dir


def test_length_extrap_analyze_only_dedups_and_writes(
    tmp_path: Path,
) -> None:
    cfg_path, eval_dir = _write_length_extrap_fixture(tmp_path)
    out_dir = tmp_path / "out"
    sa.main([
        "length-extrap", "--analyze-only",
        "--config", str(cfg_path),
        "--checkpoint", "member_00/best.pt",
        "--eval-dir", str(eval_dir),
        "--out-dir", str(out_dir),
        "--max-len", "512",
    ])
    doc = json.loads(
        (out_dir / "length_stratified_summary.json").read_text())
    assert doc["format"] == "foldit-length-extrapolation-v1"
    assert doc["split"] == "valid"
    assert doc["checkpoint"] == "member_00/best.pt"
    assert doc["max_len"] == 512
    assert doc["store_max_len_cap"] == 512
    assert doc["num_samples"] == 2
    assert doc["tau"] == 1.0
    assert doc["eta"] == 0.05
    assert doc["steps"] == 200
    assert doc["seed"] == 42
    assert doc["n_all_chains"] == 7
    assert doc["n_unique_sequences"] == 6
    unique = doc["views"]["unique_sequences"]
    all_chains = doc["views"]["all_chains"]
    assert unique["n"] == 6 and all_chains["n"] == 7
    u_bins = {row["bin"]: row for row in unique["bins"]}
    a_bins = {row["bin"]: row for row in all_chains["bins"]}
    assert list(u_bins) == [
        "30-128", "129-192", "193-256", "257-384", "385-512"]
    assert [u_bins[b]["n"] for b in u_bins] == [2, 1, 1, 1, 1]
    assert [a_bins[b]["n"] for b in a_bins] == [3, 1, 1, 1, 1]
    # Lexicographically first (protein_id, chain) represents the duplicate
    # sequence: "a-1.pickle" (TM 0.60) wins over "b-1.pickle" (TM 0.80).
    assert u_bins["30-128"]["tm_medoid_mean"] == pytest.approx(0.75)
    assert u_bins["30-128"]["hard_lddt_mean"] == pytest.approx(0.80)
    assert a_bins["30-128"]["tm_medoid_mean"] == pytest.approx(
        (0.60 + 0.80 + 0.90) / 3.0)
    assert u_bins["30-128"]["solved_rate"] == pytest.approx(1.0)
    assert u_bins["129-192"]["solved_rate"] == pytest.approx(1.0)
    assert u_bins["257-384"]["solved_rate"] == pytest.approx(0.0)
    ps_bins = {
        row["bin"]: row
        for row in doc["per_sequence_mean"]["bins"]
    }
    ps = ps_bins["30-128"]
    assert ps["n_sequences"] == 2
    assert ps["tm_medoid_mean"] == pytest.approx(
        ((0.60 + 0.80) / 2.0 + 0.90) / 2.0)
    assert ps["hard_lddt_mean"] == pytest.approx(
        ((0.70 + 0.80) / 2.0 + 0.90) / 2.0)
    assert ps["solved_rate"] == pytest.approx(1.0)
    with open(
        out_dir / "length_stratified_summary.csv", newline=""
    ) as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 10
    assert {row["view"] for row in csv_rows} == {
        "unique_sequences", "all_chains"}
    assert [row["view"] for row in csv_rows[:5]] == [
        "unique_sequences"] * 5
    assert csv_rows[0]["bin"] == "30-128"
    assert int(csv_rows[0]["n"]) == 2


def test_length_extrap_analyze_only_requires_samples(
    tmp_path: Path,
) -> None:
    cfg_path, _eval_dir = _write_length_extrap_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        sa.main([
            "length-extrap", "--analyze-only",
            "--config", str(cfg_path),
            "--checkpoint", "member_00/best.pt",
            "--eval-dir", str(tmp_path / "missing_eval"),
            "--out-dir", str(tmp_path / "out"),
        ])


def test_length_extrap_medoid_representative_selected(
    tmp_path: Path,
) -> None:
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    length = 30
    base = np.zeros((length, 3), dtype=np.float32)
    base[:, 0] = np.arange(length, dtype=np.float32)
    outlier = base.copy()
    outlier[0] += np.array([5.0, 5.0, 5.0], dtype=np.float32)
    coords_list = [outlier, base, base]
    coords_rows = np.concatenate(
        [c.reshape(-1, 3) for c in coords_list], axis=0)
    coords_rows.tofile(parsed_dir / "valid_coords.bin")
    np.ones(len(coords_rows), dtype=np.uint8).tofile(
        parsed_dir / "valid_mask.bin")
    records = [
        {"file": f"{name}-1.pickle", "chain": "A", "seq": "A" * length,
         "length": length, "missing_frac": 0.0, "offset": idx * length,
         "finite": True, "n_chains_biounit": 1}
        for idx, name in enumerate(("a", "b", "c"))
    ]
    (parsed_dir / "valid_meta.json").write_text(json.dumps({
        "format": "mini-simplefold-parsed-sidecar-v1",
        "split": "valid", "store_max_len": 512, "records": records,
    }))
    eval_dir = tmp_path / "eval_medoid"
    eval_dir.mkdir()
    n_total, k_total = 3, 1
    coords = np.stack([c[None] for c in coords_list], axis=0)
    true = np.stack(coords_list, axis=0)
    tm = np.array([[0.2], [0.9], [0.8]], dtype=np.float32)
    np.savez(
        eval_dir / "samples.npz",
        coords=coords, valid=np.ones((n_total, length), dtype=np.float32),
        true=true,
        lddt_hard=np.ones((n_total, k_total, length), dtype=np.float32),
        rmsf=np.ones((n_total, length), dtype=np.float32),
        tm_vs_true=tm, medoid=np.zeros(n_total, dtype=np.int32),
        ids=np.array([r["file"] for r in records]),
        chains=np.array([r["chain"] for r in records]),
        lengths=np.array([length] * n_total, dtype=np.int64),
        checkpoint="member_00/best.pt", seed=np.int64(42),
    )
    (eval_dir / "summary.json").write_text(json.dumps({
        "K": k_total, "tau": 1.0, "eta": 0.05, "steps": 200, "seed": 42,
        "split": "valid", "checkpoint": "member_00/best.pt",
    }))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"data:\n  parsed_dir: {parsed_dir}\n")
    out_dir = tmp_path / "out_medoid"
    sa.main([
        "length-extrap", "--analyze-only", "--config", str(cfg_path),
        "--checkpoint", "member_00/best.pt", "--eval-dir", str(eval_dir),
        "--out-dir", str(out_dir), "--max-len", "512",
    ])
    doc = json.loads(
        (out_dir / "length_stratified_summary.json").read_text())
    assert doc["n_all_chains"] == 3
    assert doc["n_unique_sequences"] == 1
    unique = doc["views"]["unique_sequences"]
    assert unique["n"] == 1
    row = unique["bins"][0]
    # Geometric medoid ties on the two base conformations (b, c) and breaks
    # lexicographically to b-1.pickle (TM 0.9), not the lex-first outlier a.
    assert row["tm_medoid_mean"] == pytest.approx(0.9)
    all_row = doc["views"]["all_chains"]["bins"][0]
    assert all_row["tm_medoid_mean"] == pytest.approx((0.2 + 0.9 + 0.8) / 3.0)
