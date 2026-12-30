"""Tests for the condensed five-section study report and study analysis."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from foldit.schema import off_diagonal_upper_mean
from foldit.study_analysis import (
    DEFAULT_COLD_REF,
    STUDY_CONDITIONS,
    condition_is_ready,
    parse_condition_ref,
    run_study_conditions,
    validate_prerequisites,
)
from foldit.study_report import (
    _pick_compact_globular_failure,
    build_study_report,
)
from foldit.uncertainty import decompose_uncertainty

DEFAULT_LENGTHS = (8, 10, 12)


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
        "n_proteins": 3,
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
    m: int = 2,
    k: int = 2,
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
        "split": "valid",
    }
    (run_dir / "ensemble_summary.json").write_text(
        json.dumps(ens_summary))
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


def _make_shift_fixture(shift_dir: Path) -> None:
    shift_dir.mkdir(parents=True, exist_ok=True)
    shares = {"id": 20.8, "near_ood": 35.4, "denovo": 37.2,
              "shuffled": 39.6}
    rungs: dict[str, object] = {}
    for key in ("id", "near_ood", "denovo", "shuffled"):
        has_truth = key != "shuffled"
        rungs[key] = {
            "key": key,
            "label": key,
            "has_truth": has_truth,
            "n": 4,
            "accuracy": (
                {"tm_mean": 0.70, "tm_ens_medoid": 0.72,
                 "lddt_ca_hard_mean": 0.75} if has_truth else {}),
            "uncertainty": {
                "global_epistemic": {"median": 0.40},
                "global_aleatoric": {"median": 0.60},
                "local_epistemic": {"median": 0.10},
                "local_aleatoric": {"median": 0.20},
                "epistemic_share": {"median": shares[key]},
            },
            "collinearity": {"across_protein_global": 0.7,
                             "pooled_residue": 0.8},
            "error_calibration": (
                {
                    "across_protein_rho_epi_vs_tm_err": 0.70,
                    "pooled_residue_rho_local_epi_vs_lddt_err": 0.80,
                    "auroc_tm50": 0.85,
                    "local_nll": 1.3,
                    "local_pi95_coverage": 0.886,
                } if has_truth else {}),
        }
    scores = {
        "global_epistemic": {"auroc": 0.75, "ci": [0.70, 0.80]},
        "local_epistemic": {"auroc": 0.78, "ci": [0.73, 0.83]},
        "global_aleatoric": {"auroc": 0.61, "ci": [0.55, 0.67]},
        "global_total": {"auroc": 0.66, "ci": [0.61, 0.72]},
        "epistemic_share": {"auroc": 0.84, "ci": [0.79, 0.88]},
    }
    pairs = [
        {
            "reference": ref,
            "other": other,
            "label": f"{ref} vs {other}",
            "scores": scores,
        }
        for ref, other in (
            ("id", "near_ood"), ("id", "denovo"), ("id", "shuffled"),
            ("near_ood", "denovo"), ("near_ood", "shuffled"),
            ("denovo", "shuffled"),
        )
    ]
    summary = {
        "format": "foldit-shift-ladder-summary-v1",
        "rungs": rungs,
        "ood_auroc": {
            "pairs": pairs,
            "near_ood_subsets": {
                "near_ood_solved": {
                    "label": "Near-OOD Solved",
                    "n_other": 120,
                    "scores": {
                        "global_epistemic": {
                            "auroc": 0.69, "ci": [0.63, 0.75]},
                        "global_aleatoric": {
                            "auroc": 0.52, "ci": [0.45, 0.58]},
                        "epistemic_share": {
                            "auroc": 0.82, "ci": [0.77, 0.86]},
                    },
                },
            },
        },
    }
    (shift_dir / "shift_ladder_summary.json").write_text(json.dumps(summary))
    tau_cond = {
        "tau": 1.0,
        "accuracy": {"tm_mean": 0.8, "tm_ens_medoid": 0.82,
                     "lddt_ca_hard_mean": 0.85},
        "correlations": {
            "nmr_local_var_vs_local_aleatoric": 0.80,
            "nmr_local_var_vs_local_epistemic": 0.73,
            "nmr_rmsf_vs_local_aleatoric": 0.81,
            "nmr_rmsf_vs_local_epistemic": 0.74,
        },
        "flexible_tails": {
            "nmr_local_var_mean": 1.2, "local_aleatoric_mean": 0.8,
            "local_epistemic_mean": 0.3, "epistemic_share_pct": 27.0,
        },
        "rigid_core": {
            "nmr_local_var_mean": 0.2, "local_aleatoric_mean": 0.1,
            "local_epistemic_mean": 0.05, "epistemic_share_pct": 33.0,
        },
        "profiles": {
            "local_aleatoric": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "local_epistemic": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        },
    }
    sumo = {
        "format": "foldit-sumo1-flexibility-v1",
        "protein": {"pdb_id": "1A5R", "chain": "A", "length": 6,
                    "n_models": 4},
        "residue_index": [1, 2, 3, 4, 5, 6],
        "nmr_rmsf": [0.1, 0.15, 0.2, 0.3, 0.5, 0.7],
        "nmr_local_variance": [0.2, 0.3, 0.4, 0.6, 0.9, 1.2],
        "rigid_core_mask": [True, True, True, False, False, False],
        "flexible_mask": [False, False, False, False, True, True],
        "tau_conditions": {
            "0.01": {**tau_cond, "tau": 0.01},
            "1": tau_cond,
            "1.5": {**tau_cond, "tau": 1.5},
        },
    }
    (shift_dir / "sumo1_flexibility.json").write_text(json.dumps(sumo))
    (shift_dir / "id_train_174" / "model_00").mkdir(parents=True)
    ids = np.array(["p0", "p1", "p2", "p3"])
    np.savez(
        shift_dir / "id_train_174" / "model_00" / "samples.npz",
        ids=ids,
        chains=np.array(["A"] * 4),
        valid=np.ones((4, 6), dtype=np.float32),
        lddt_hard=np.stack([
            np.full((2, 6), value, dtype=np.float32)
            for value in (0.90, 0.85, 0.70, 0.80)
        ]),
    )
    (shift_dir / "id_train_174" / "model_00" / "summary.json").write_text(
        json.dumps({
            "tm_mean": 0.883,
            "tm_medoid": 0.900,
            "lddt_ca_hard_mean": 0.871,
            "bond_len_err_angstrom": 0.053,
            "clash_excess_per_res_angstrom": 0.0009,
        }))
    (shift_dir / "denovo_far_ood" / "model_00").mkdir(parents=True)
    den_ids = np.array(["d0", "d1"])
    np.savez(
        shift_dir / "denovo_far_ood" / "model_00" / "samples.npz",
        ids=den_ids,
        chains=np.array(["A", "A"]),
        valid=np.ones((2, 6), dtype=np.float32),
        lddt_hard=np.stack([
            np.full((2, 6), value, dtype=np.float32)
            for value in (0.7, 0.6)
        ]),
    )
    # Provide diag values for the reliability annotations.
    diag_dir = shift_dir.parent / "baselines_valid_k25_tau1.0" \
        / "plddt_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        diag_dir / "inquiry1_shift_ladder_plddt_arrays.npz",
        id_ids=ids,
        id_chains=np.array(["A"] * 4),
        id_sf1_plddt_prot=np.array([0.90, 0.86, 0.72, 0.81]),
        id_overlap_mask=np.array([True, True, False, False]),
        den_ids=den_ids,
        den_sf1_plddt_prot=np.array([0.75, 0.65]),
    )
    plddt_dir = (shift_dir.parent / "plddt_head_m00_tau1.0"
                 / "eval_valid")
    plddt_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        plddt_dir / "plddt_valid.npz",
        ids=np.array(["v0", "v1"]),
        chains=np.array(["A", "A"]),
        valid=np.ones((2, 6), dtype=np.float64),
        sf1_plddt_prot_k25=np.array([0.80, 0.60]),
        hard_lddt_prot_k25=np.array([0.70, 0.50]),
    )


def _make_baselines_fixture(baselines_dir: Path) -> None:
    baselines_dir.mkdir(parents=True, exist_ok=True)
    method_keys = (
        "deep_ensemble", "single_model", "mc_dropout",
        "plddt_sf1_k1", "plddt_sf1_k25", "plddt_sf2_k25",
    )
    methods: dict[str, object] = {}
    for idx, key in enumerate(method_keys):
        family = "plddt" if key.startswith("plddt") else "distance"
        summary = {
            "tm_mean": 0.69 + 0.002 * idx,
            "tm_selected": 0.70 + 0.002 * idx,
            "hard_lddt_mean": 0.74,
            "across_protein_rho": 0.60 - 0.03 * idx,
            "pooled_residue_rho": 0.75 - 0.02 * idx,
            "within_chain_median_rho": 0.65 - 0.02 * idx,
            "retained_tm_80": 0.77,
            "protein_e_aurc": 0.05 + 0.01 * idx,
            "residue_e_aurc": 0.02 + 0.005 * idx,
            "auroc_tm50": 0.90 - 0.02 * idx,
            "auroc_res_lddt60": 0.92 - 0.01 * idx,
            "local_nll": 1.5 + 0.1 * idx,
            "local_nll_pi95": 0.90,
            "local_nll_cal": 1.0 + 0.05 * idx,
            "plddt_residue_mae": 0.12,
            "plddt_residue_ece": 0.11,
        }
        methods[key] = {
            "key": key,
            "label": key,
            "short_label": key,
            "family": family,
            "n_draws": 25,
            "summary": summary,
            "curves": {
                "protein": _curve(0.25 + 0.02 * idx),
                "residue": _curve(0.20),
            },
            "roc": {
                "tm50": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                         "auc": 0.9},
                "res_lddt60": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0],
                               "auc": 0.9},
            },
        }
    paired = {}
    for comp, other in (
        ("deep_vs_single_model", "single_model"),
        ("deep_vs_mc_dropout", "mc_dropout"),
        ("deep_vs_plddt_sf1_k25", "plddt_sf1_k25"),
        ("deep_vs_plddt_sf2_k25", "plddt_sf2_k25"),
    ):
        paired[comp] = {
            "reference": "deep_ensemble",
            "other": other,
            "metrics": {
                "across_protein_rho": {
                    "delta": 0.10, "ci": [0.03, 0.17]},
                "pooled_residue_rho": {
                    "delta": 0.07, "ci": [0.03, 0.11]},
            },
        }
    failure_specs = (
        ("3g2b-1.pickle", "A", 20, 0.2, 0.8, set()),
        ("7vz2-1.pickle", "A", 22, 0.21, 0.81, {"single_model"}),
        (
            "4x8w-3.pickle", "H", 18, 0.03, 0.25,
            set(method_keys),
        ),
    )
    failure_rows = []
    for ident, chain, length, tm, hard, flagged_keys in failure_specs:
        failure_rows.append({
            "id": ident,
            "chain": chain,
            "length": length,
            "tm_mean": tm,
            "hard_lddt": hard,
            "methods": {
                key: {
                    "global_epistemic": 0.2,
                    "global_aleatoric": 0.3,
                    "uncertainty": 0.2,
                    "plddt_protein": 0.8,
                    "flagged": key in flagged_keys,
                }
                for key in method_keys
            },
        })
    comparison = {
        "format": "foldit-comparison-summary-v1",
        "methods": methods,
        "random_oracle_curves": {
            "protein": {
                "random": _curve(0.30),
                "oracle": _curve(0.05),
            },
            "residue": {
                "random": _curve(0.25),
                "oracle": _curve(0.05),
            },
        },
        "paired_bootstrap": paired,
        "failures": {
            "rows": failure_rows,
            "targets": ["3g2b-1", "7vz2-1"],
        },
        "plddt": {},
    }
    (baselines_dir / "comparison_summary.json").write_text(
        json.dumps(comparison))
    (baselines_dir / "single_model_standardized_metrics.json").write_text(
        json.dumps({
            "tm_mean": 0.692,
            "tm_medoid": 0.702,
            "tm_oracle_250": 0.763,
            "hard_lddt_ca_mean": 0.742,
            "bond_len_err_angstrom": 0.054,
            "clash_excess_per_res_angstrom": 0.0035,
        }))
    mc_dir = baselines_dir / "mc_dropout_m10_k25"
    mc_dir.mkdir(parents=True, exist_ok=True)
    with open(mc_dir / "ensemble_per_protein.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["tm_oracle", "id"])
        writer.writeheader()
        writer.writerow({"tm_oracle": "0.75", "id": "prot0"})
        writer.writerow({"tm_oracle": "0.77", "id": "prot1"})
    diag_dir = baselines_dir / "plddt_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag = {
        "format": "foldit-plddt-diagnostics-summary-v1",
        "shift_ladder": {
            "rungs": {
                key: {
                    "n": 4,
                    "has_truth": key != "shuffled",
                    "sf1": {
                        "mean_plddt_protein":
                            0.88 if key == "id" else 0.86,
                        "mean_true_lddt_protein": 0.87,
                        "signed_bias_residue": 0.01,
                        "ece10_residue": 0.009,
                        "mae_residue": 0.04,
                        "pooled_residue_rho_vs_1mLDdt": 0.80,
                    },
                    "sf2": {
                        "mean_plddt_protein": 0.88,
                        "mean_true_lddt_protein": 0.87,
                        "signed_bias_residue": 0.01,
                        "ece10_residue": 0.013,
                        "mae_residue": 0.04,
                        "pooled_residue_rho_vs_1mLDdt": 0.77,
                    },
                }
                for key in ("id", "near_ood", "denovo", "shuffled")
            },
            "id_overlap_with_4000_cache": {
                "n_overlap": 2,
                "n_disjoint": 2,
                "sf1": {
                    "all": {"ece10_residue": 0.0098},
                    "disjoint": {"ece10_residue": 0.0086,
                                 "signed_bias_residue": 0.0084},
                },
                "sf2": {"all": {"ece10_residue": 0.013}},
            },
            "ood_auroc": {
                "id_all": {
                    "plddt_sf1": {
                        "ID_vs_NearOOD_Solved": 0.55,
                        "ID_vs_NearOOD": 0.62,
                        "ID_vs_DeNovo": 0.50,
                        "ID_vs_Shuffled": 0.998,
                    },
                },
            },
        },
        "reranking": {
            "single_model_reranking": {
                "sf1": {"tm_reranked": 0.691, "tm_medoid": 0.702,
                        "tm_oracle_250": 0.763},
                "sf2": {"tm_reranked": 0.693, "tm_medoid": 0.702,
                        "tm_oracle_250": 0.763},
            },
            "within_protein_rank_correlations": {
                "sf1": {
                    "single_model_k250": {"rho_tm": {"mean": 0.05}},
                    "deep_ensemble_250": {"rho_tm": {"mean": 0.091}},
                },
                "sf2": {
                    "single_model_k250": {"rho_tm": {"mean": 0.051}},
                    "deep_ensemble_250": {"rho_tm": {"mean": 0.055}},
                },
            },
        },
        "sf2_ablations": {
            "valid_k25_metrics": {
                "sf2_pair": {"protein_rho": 0.251,
                             "auroc_tm50": 0.682},
                "sf2_flow_only": {"protein_rho": 0.333,
                                  "auroc_tm50": 0.772},
            },
        },
    }
    (diag_dir / "summary.json").write_text(json.dumps(diag))
    (diag_dir / "plddt_diagnostics_summary.json").write_text(
        json.dumps(diag))


def _build_fixture_tree(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    study_root = tmp_path / "tau_sweep_valid_k25"
    for idx, spec in enumerate(STUDY_CONDITIONS):
        tau = parse_condition_ref(spec).tau
        name = f"sde_tau{tau:g}"
        _make_study_condition(
            study_root, name, "sde", tau, seed=idx + 1)
    shift_dir = tmp_path / "shift_ladder_k25_tau1.0"
    _make_shift_fixture(shift_dir)
    baselines_dir = tmp_path / "baselines_valid_k25_tau1.0"
    _make_baselines_fixture(baselines_dir)
    plddt_dir = tmp_path / "plddt_head_m00_tau1.0"
    return study_root, shift_dir, baselines_dir, plddt_dir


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
    assert len(STUDY_CONDITIONS) == 8
    assert all(
        parse_condition_ref(spec).sampler == "sde"
        for spec in STUDY_CONDITIONS)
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
        run_dir, ref, M=2, K=2, N=len(DEFAULT_LENGTHS), steps=10)
    assert not condition_is_ready(
        run_dir, ref, M=2, K=3, N=len(DEFAULT_LENGTHS), steps=10)
    assert not condition_is_ready(
        run_dir, ref, M=2, K=2, N=len(DEFAULT_LENGTHS), steps=20)
    assert not condition_is_ready(
        run_dir, parse_condition_ref("sde:0.3"),
        M=2, K=2, N=len(DEFAULT_LENGTHS), steps=10)
    assert not condition_is_ready(
        tmp_path / "missing", ref, M=2, K=2,
        N=len(DEFAULT_LENGTHS), steps=10)


def test_run_study_conditions_reuses_and_forces(tmp_path: Path) -> None:
    root = tmp_path / "study"
    manifest = _make_manifest(root, n_members=2)
    _make_study_condition(root, "sde_tau0.01", "sde", 0.01, seed=1)
    calls: list[tuple[str, str, float]] = []

    def stub(_manifest, run_dir, sampler, tau, _params):
        calls.append((Path(run_dir).name, sampler, tau))
        _make_study_condition(
            root, Path(run_dir).name, sampler, tau, seed=7)
        assert _manifest is not None

    out_dir = tmp_path / "out"
    doc = run_study_conditions(
        manifest=manifest,
        study_root=root,
        out_dir=out_dir,
        conditions=["sde:0.01", "sde:0.1"],
        num_samples=2,
        max_proteins=len(DEFAULT_LENGTHS),
        steps=10,
        seed=42,
        execute=stub,
    )
    assert calls == [("sde_tau0.1", "sde", 0.1)]
    assert [c["status"] for c in doc["conditions"]] == ["reused", "ran"]
    assert doc["format"] == "foldit-study-report-run-manifest-v1"
    assert doc["args"]["num_samples"] == 2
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
        max_proteins=len(DEFAULT_LENGTHS),
        steps=10,
        seed=42,
        force=True,
        execute=stub,
    )
    assert [c["status"] for c in forced["conditions"]] == ["ran"]
    assert calls[-1] == ("sde_tau0.01", "sde", 0.01)


def _section_ids(html_text: str) -> list[str]:
    return re.findall(r'<section id="([^"]+)">', html_text)


def test_study_report_five_sections_and_eight_sde(tmp_path: Path) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    out = tmp_path / "report"
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True)
    (cases_dir / "manifest.json").write_text(json.dumps({
        "cases": [{
            "label": "3g2b-1",
            "href": "3g2b-1.html",
            "description": "extended chain",
        }],
    }))
    (cases_dir / "3g2b-1.html").write_text("<html>case</html>")
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=cases_dir,
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = re.sub(r"<[^>]+>", " ", text)
    assert "max-width: 1240px" in text
    assert text.count("Plotly.newPlot") == 4
    assert _section_ids(text) == [
        "backbone-transfer", "sde-dynamics", "shift-disentanglement",
        "uq-baselines", "physical-locality",
    ]
    assert "ODE" not in plain
    assert "glossary" not in text.lower()
    assert "<details" not in text.lower()
    assert 'id="appendix"' not in text
    assert 'class="kpi"' not in text
    assert 'id="fig-sde-composite"' in text
    assert 'id="fig-shift-contrast"' in text
    assert 'id="fig-baseline-utility"' in text
    assert 'id="fig-mechanistic"' in text
    assert "Table 1" in plain and "Table 2" in plain
    assert "Table 3" in plain and "Table 4" in plain
    assert "Table 5a" in plain and "Table 5b" in plain
    assert "8-Row SDE" in plain and "★" in plain
    assert "pLDDT-reranked" in plain
    assert "3g2b-1" in plain and "7vz2-1" in plain
    assert "1A5R" in plain
    assert "cases/3g2b-1.html" in text
    assert "plotly.min.js" in text
    # Table 1 is model_00-only and drops Cold SDE / SF2 rows.
    assert "ID train (model_00, τ = 1.0)" in plain
    assert "Near-OOD valid (model_00, τ = 1.0)" in plain
    assert "Cold SDE valid" not in plain
    assert "Clash Excess (Å/res)" not in plain
    assert "0.883 / 0.900" in plain
    assert "pLDDT SF2 — Mean" not in plain
    assert "Clash excess (" in plain
    assert "0.003 Å/res across both splits)" in plain
    assert "SF1 0.691 / SF2 0.693" in plain
    # Slimmed Tables 2-4 schemas and captions.
    assert "Collinearity ρ (pooled res)" in plain
    assert "Residue ρ / Protein ρ / AUROC" not in plain
    assert "Rung (N)" in plain
    assert "Global Epi / Ale (Å²)" in plain
    assert "Epi Share (%)" in plain
    assert "pLDDT SF1 (Bias)" in plain
    assert "AUROC (TM<0.5)" not in plain
    assert "TM Selected (Oracle-250)" in plain
    assert "Retained TM @ 80%" in plain
    assert "TM Selected is the ensemble/medoid or pLDDT-selected draw" in plain
    assert "pLDDT SF1 (K=1) single-shot" in plain
    assert "Within-Chain ρ tracks Pooled Res ρ identically" in plain
    assert "E-AURC (Prot / Res)" not in plain
    # Table 5a true failures only; Table 5b slimmed columns + caption.
    assert "Protein (L, Type)" in plain
    assert "Flagged (Top-25% Unc.)" in plain
    assert "MC Epi / Ale" not in plain
    assert "4x8w-3" in plain
    assert "4e83-1" not in plain
    assert "4rbx-1" not in plain
    assert "3ghd-3" not in plain
    assert "Flexible Tails Ale / Epi" in plain
    assert "Rigid Core Ale / Epi" in plain
    assert "Tail Epi Share" in plain
    assert "1tgz-B" in plain
    assert "unfreezes cold static tail modes" in plain
    assert "TM Mean / Medoid / Hard lDDT-Cα" not in plain
    summary = json.loads(outputs["summary_json"].read_text())
    assert summary["format"] == "foldit-study-report-v1"
    assert summary["study"]["locked_tau"] == 1.0
    assert len(summary["study"]["conditions"]) == 8
    assert all(
        cond.startswith("sde:")
        for cond in summary["study"]["conditions"])
    assert len(summary["conditions"]) == 8
    assert summary["conditions"][0]["condition"] == "sde:0.01"
    assert summary["failure_autopsy"]["n_proteins"] == len(
        DEFAULT_LENGTHS)
    rel = {item["label"]: item for item in summary["reliability"]}
    assert set(rel) == {"ID", "Near-OOD", "De Novo"}
    assert rel["ID"]["n"] == 2
    assert rel["Near-OOD"]["n"] == 2
    assert rel["De Novo"]["n"] == 2
    assert abs(rel["ID"]["ece"] - 0.0086) < 1e-9
    with open(outputs["summary_csv"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8
    assert rows[0]["condition"] == "sde:0.01"
    autopsy_json = json.loads(
        (out / "failure_autopsy.json").read_text())
    assert autopsy_json["n_proteins"] == len(DEFAULT_LENGTHS)
    assert (out / "failure_autopsy.csv").is_file()
    assert outputs["plotly_js"].is_file()


def test_pick_compact_globular_failure_is_deterministic() -> None:
    autopsy = {
        "medians": {"median_rg_over_L13": 2.75},
        "proteins": [
            {"id": "4x8w-3.pickle", "tm_mean": 0.03,
             "rg_over_L13": 3.0, "global_epi": 30.0},
            {"id": "3g2b-1.pickle", "tm_mean": 0.10,
             "rg_over_L13": 4.2, "global_epi": 0.1},
            {"id": "6jd7-2.pickle", "tm_mean": 0.12,
             "rg_over_L13": 2.8, "global_epi": 10.0},
            {"id": "3jto-1.pickle", "tm_mean": 0.15,
             "rg_over_L13": 2.7, "global_epi": 0.2},
        ],
    }
    picked = _pick_compact_globular_failure(autopsy)
    assert picked is not None
    assert picked["id"] == "6jd7-2.pickle"


def test_study_report_is_reproducible(tmp_path: Path) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    for out in (out_a, out_b):
        build_study_report(
            study_root=study_root,
            out_dir=out,
            shift_dir=shift_dir,
            baselines_dir=baselines_dir,
            plddt_dir=plddt_dir,
            cases_dir=tmp_path / "missing_cases",
        )
    first = (out_a / "study_report.html").read_text(encoding="utf-8")
    second = (out_b / "study_report.html").read_text(encoding="utf-8")
    assert first == second
    assert json.loads(
        (out_a / "study_summary.json").read_text()) == json.loads(
        (out_b / "study_summary.json").read_text())
    assert "No case-study viewers generated yet" in first
    with pytest.raises(FileNotFoundError):
        build_study_report(
            study_root=study_root,
            out_dir=tmp_path / "c",
            shift_dir=shift_dir,
            baselines_dir=tmp_path / "missing_baselines",
        )
