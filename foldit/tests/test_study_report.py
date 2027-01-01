"""Tests for the condensed five-section study report and study analysis."""

from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path

import numpy as np
import pytest

from foldit.schema import off_diagonal_upper_mean
from foldit.study_analysis import (
    STUDY_CONDITIONS,
    parse_condition_ref,
)
from foldit.study_report import _shift_contrast_figure, build_study_report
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
        (mdir / "summary.json").write_text(json.dumps({
            "tm_mean": 0.70 - 0.01 * mm,
            "tm_medoid": 0.71 - 0.01 * mm,
        }))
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
        id_internal_val_mask=np.array([True, True, False, False]),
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
        "plddt_sf1_k1", "plddt_sf1_k25",
    )
    methods: dict[str, object] = {}
    for idx, key in enumerate(method_keys):
        family = "plddt" if key.startswith("plddt") else "distance"
        summary = {
            "tm_mean": 0.69 + 0.002 * idx,
            "tm_selected": 0.70 + 0.002 * idx,
            "hard_lddt_mean": 0.74,
            "across_protein_rho": 0.60 - 0.03 * idx,
            "protein_rho": 0.60 - 0.03 * idx,
            "pooled_residue_rho": 0.75 - 0.02 * idx,
            "all_res_rho": 0.75 - 0.02 * idx,
            "res_spearman_within_mean": 0.64 - 0.02 * idx,
            "within_res_rho_all": 0.64 - 0.02 * idx,
            "within_chain_median_rho": 0.65 - 0.02 * idx,
            "within_res_rho_solved": 0.58 - 0.01 * idx,
            "within_res_rho_unsolved": 0.22 + 0.01 * idx,
            "pooled_res_rho_solved": 0.72 - 0.01 * idx,
            "pooled_res_rho_unsolved": 0.50 + 0.01 * idx,
            "n_solved": 3,
            "n_unsolved": 1,
            "retained_tm_80": 0.77,
            "retained_tm_at_80": 0.77,
            "failure_rate_at_80": 0.20 + 0.02 * idx,
            "protein_e_aurc": 0.05 + 0.01 * idx,
            "residue_e_aurc": 0.02 + 0.005 * idx,
            "auroc_tm50": 0.90 - 0.02 * idx,
            "auroc_res_lddt60": 0.92 - 0.01 * idx,
            "local_nll": 1.5 + 0.1 * idx,
            "local_nll_pi95": 0.90,
            "local_nll_cal": 1.0 + 0.05 * idx,
            "plddt_residue_mae": 0.12,
            "plddt_residue_ece": 0.11,
            "plddt_residue_signed_bias": 0.02,
        }
        meta: dict[str, object] = {}
        if key == "deep_ensemble":
            meta = {"M": 10, "K": 25, "n_samples": 250}
        elif key == "single_model":
            meta = {"M": 1, "K": 250, "n_samples": 250}
        elif key == "mc_dropout":
            meta = {
                "M": 10, "K": 25, "n_samples": 250,
                "tm_oracle": 0.76,
                "source_dir": str(baselines_dir / "mc_dropout_m10_k25"),
            }
        elif key == "plddt_sf1_k25":
            meta = {"M": 1, "K": 250, "n_samples": 250,
                    "selection": "Argmax pLDDT"}
        methods[key] = {
            "key": key,
            "label": key,
            "short_label": key,
            "family": family,
            "n_draws": 250,
            **meta,
            "summary": summary,
            "curves": {
                "protein": _curve(0.25 + 0.02 * idx),
                "residue": _curve(0.20),
                "retained_tm_curve": {
                    "coverage": [0.2, 0.5, 0.8, 1.0],
                    "retained_tm": [0.79, 0.77, 0.75, 0.70],
                },
                "failure_rate_curve": {
                    "coverage": [0.2, 0.5, 0.8, 1.0],
                    "failure_rate": [0.10, 0.15, 0.20, 0.28],
                },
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
    ):
        paired[comp] = {
            "reference": "deep_ensemble",
            "other": other,
            "metrics": {
                "tm_selected": {"delta": 0.01, "ci": [0.0, 0.02]},
                "protein_rho": {
                    "delta": 0.10, "ci": [0.03, 0.17]},
                "across_protein_rho": {
                    "delta": 0.10, "ci": [0.03, 0.17]},
                "within_res_rho_all": {
                    "delta": 0.05, "ci": [0.01, 0.09]},
                "pooled_residue_rho": {
                    "delta": 0.07, "ci": [0.03, 0.11]},
                "all_res_rho": {
                    "delta": 0.07, "ci": [0.03, 0.11]},
                "res_spearman_within_mean": {
                    "delta": 0.05, "ci": [0.01, 0.09]},
                "within_res_rho_solved": {
                    "delta": 0.04, "ci": [0.01, 0.08]},
                "retained_tm_at_80": {
                    "delta": 0.02, "ci": [0.0, 0.04]},
                "failure_rate_at_80": {
                    "delta": -0.03, "ci": [-0.05, -0.01]},
                "auroc_tm50": {
                    "delta": 0.03, "ci": [0.01, 0.05]},
                "local_nll": (
                    None if comp == "deep_vs_plddt_sf1_k25"
                    else {"delta": 0.12, "ci": [0.05, 0.19]}),
            },
        }
    comparison = {
        "format": "foldit-comparison-summary-v1",
        "methods": methods,
        "random_oracle_curves": {
            "protein": {
                "random": {
                    **_curve(0.30),
                    "retained_tm_curve": {
                        "coverage": [0.2, 0.5, 0.8, 1.0],
                        "retained_tm": [0.74, 0.72, 0.70, 0.69],
                    },
                    "failure_rate_curve": {
                        "coverage": [0.2, 0.5, 0.8, 1.0],
                        "failure_rate": [0.18, 0.22, 0.25, 0.30],
                    },
                    "failure_rate_at_80": 0.25,
                },
                "oracle": {
                    **_curve(0.05),
                    "retained_tm_curve": {
                        "coverage": [0.2, 0.5, 0.8, 1.0],
                        "retained_tm": [0.90, 0.88, 0.85, 0.70],
                    },
                    "failure_rate_curve": {
                        "coverage": [0.2, 0.5, 0.8, 1.0],
                        "failure_rate": [0.0, 0.0, 0.02, 0.25],
                    },
                    "failure_rate_at_80": 0.02,
                },
            },
            "residue": {
                "random": _curve(0.25),
                "oracle": _curve(0.05),
            },
        },
        "paired_bootstrap": paired,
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
                        "mean_plddt_residue":
                            0.88 if key == "id" else 0.86,
                        "mean_plddt_res":
                            0.88 if key == "id" else 0.86,
                        "mean_true_lddt_protein": 0.87,
                        "mean_true_lddt_res": (
                            0.87 if key != "shuffled" else None),
                        "signed_bias_residue": 0.009,
                        "signed_bias_res": (
                            0.009 if key != "shuffled" else None),
                        "ece10_residue": 0.009,
                        "ece_10bin_res": (
                            0.009 if key != "shuffled" else None),
                        "mae_residue": 0.04,
                        "protein_error_rho": (
                            0.40 if key != "shuffled" else None),
                        "pooled_residue_rho_vs_1mLDdt": 0.80,
                        "all_residue_error_rho": (
                            0.80 if key != "shuffled" else None),
                    },
                }
                for key in ("id", "near_ood", "denovo", "shuffled")
            },
            "reliability_residue_10bin": {
                rung_key: {
                    "label": label,
                    "n_residues": 10,
                    "signed_bias_res": 0.009,
                    "ece_10bin_res": 0.009,
                    "bins": [
                        {
                            "bin": b + 1,
                            "lower": 0.1 * b,
                            "upper": 0.1 * (b + 1),
                            "bin_count": 1,
                            "bin_frac": 0.1,
                            "mean_pred_plddt": 0.05 + 0.1 * b,
                            "mean_obs_lddt": 0.041 + 0.1 * b,
                        }
                        for b in range(10)
                    ],
                }
                for rung_key, label in (
                    ("id", "ID Train"),
                    ("near_ood", "ID Valid"),
                    ("denovo", "OOD De Novo"),
                )
            },
            "id_overlap_with_train_split": {
                "n_total": 174,
                "n_internal_val": 2,
                "n_plddt_train": 0,
                "n_disjoint": 2,
                "sf1": {
                    "all": {"ece10_residue": 0.0098},
                    "internal_val": {"ece10_residue": 0.0086,
                                     "signed_bias_residue": 0.0084},
                    "plddt_train": {"ece10_residue": 0.009},
                },
            },
            "ood_auroc": {
                "id_all": {
                    "plddt_sf1": {
                        "ID_vs_NearOOD": 0.62,
                        "ID_vs_NearOOD_Solved": 0.55,
                        "ID_vs_NearOOD_Failed": 0.79,
                        "ID_vs_DeNovo": 0.50,
                        "ID_vs_Shuffled": 0.998,
                    },
                },
                "valid_all": {
                    "plddt_sf1": {
                        "valid_vs_denovo": 0.47,
                        "valid_solved_vs_denovo_solved": 0.49,
                        "valid_vs_shuffled": 0.90,
                    },
                    "epistemic_share": {
                        "valid_vs_denovo": 0.51,
                        "valid_solved_vs_denovo_solved": 0.50,
                        "valid_vs_shuffled": 0.88,
                    },
                    "global_epistemic": {
                        "valid_vs_denovo": 0.55,
                        "valid_solved_vs_denovo_solved": 0.52,
                        "valid_vs_shuffled": 0.95,
                    },
                },
            },
            "ood_auroc_ci": {
                "id_all": {
                    "plddt_sf1": {
                        "ID_vs_NearOOD_Solved": {
                            "auroc": 0.55, "ci": [0.48, 0.62]},
                        "ID_vs_NearOOD": {
                            "auroc": 0.62, "ci": [0.54, 0.70]},
                        "ID_vs_DeNovo": {
                            "auroc": 0.50, "ci": [0.42, 0.58]},
                        "ID_vs_Shuffled": {
                            "auroc": 0.998, "ci": [0.995, 1.0]},
                    },
                },
                "valid_all": {
                    "plddt_sf1": {
                        "valid_vs_denovo": {
                            "auroc": 0.47, "ci": [0.40, 0.54]},
                        "valid_solved_vs_denovo_solved": {
                            "auroc": 0.49, "ci": [0.41, 0.57]},
                        "valid_vs_shuffled": {
                            "auroc": 0.90, "ci": [0.85, 0.95]},
                    },
                },
            },
        },
        "reranking": {
            "single_model_reranking": {
                "sf1": {"tm_reranked": 0.691, "tm_medoid": 0.702,
                        "tm_oracle_250": 0.763},
            },
            "within_protein_rank_correlations": {
                "sf1": {
                    "single_model_k250": {"rho_tm": {"mean": 0.05}},
                    "deep_ensemble_250": {"rho_tm": {"mean": 0.091}},
                },
            },
        },
    }
    (diag_dir / "summary.json").write_text(json.dumps(diag))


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


def _section_ids(html_text: str) -> list[str]:
    return re.findall(r'<section id="([^"]+)">', html_text)


def _table_schema(
    html_text: str,
) -> dict[str, tuple[list[str], int]]:
    schema: dict[str, tuple[list[str], int]] = {}
    pattern = re.compile(
        r"<h3>([^<]*)</h3><div class=\"table-wrap\">"
        r"<table><thead><tr>(.*?)</tr></thead>"
        r"<tbody>(.*?)</tbody></table>", re.S)
    for title, head, body in pattern.findall(html_text):
        headers = [
            html.unescape(re.sub(r"<[^>]+>", "", cell))
            for cell in re.findall(r"<th>(.*?)</th>", head, re.S)
        ]
        rows = re.findall(r"<tr[^>]*>", body)
        schema[html.unescape(title)] = (headers, len(rows))
    return schema


def test_study_report_five_sections_and_eight_sde(tmp_path: Path) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    out = tmp_path / "report"
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True)
    showcase = (
        ("1a5r", "SUMO-1 (1A5R) NMR flexibility",
         "Deep Ensemble + NMR bundle at τ = 1.0"),
        ("3i35-1", "3i35-1 high-confidence monomer",
         "High-confidence well-folded monomer"),
        ("4x8w-3", "4x8w-3 high-uncertainty OOD failure",
         "High-uncertainty OOD failure correctly flagged"),
    )
    (cases_dir / "manifest.json").write_text(json.dumps({
        "cases": [
            {"label": label, "href": f"{stem}.html",
             "description": desc}
            for stem, label, desc in showcase
        ],
    }))
    for stem, _label, _desc in showcase:
        (cases_dir / f"{stem}.html").write_text("<html>case</html>")
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=cases_dir,
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = html.unescape(re.sub(r"<[^>]+>", " ", text))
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
    assert "Table 4b" in plain and "Table 4c" in plain
    assert "Table 5" in plain
    assert "Table 5a" not in plain and "Table 5b" not in plain
    assert "★" in plain
    assert "3g2b-1" not in plain and "7vz2-1" not in plain
    assert "1A5R" in plain
    assert "cases/1a5r.html" in text
    assert "cases/3i35-1.html" in text
    assert "cases/4x8w-3.html" in text
    assert "Figure 4" in plain
    assert "SUMO-1 (1A5R) 1D Flexibility Profile" in plain
    assert "Panel 4a" not in plain
    assert "plotly.min.js" in text
    # Table 1: four-row backbone/pLDDT summary + geometry bullet.
    assert "Table 1 — Single-Model Backbone & pLDDT Summary" in plain
    assert "ID Training (model_00, K = 25)" in plain
    assert "ID Validation (model_00, K = 250)" in plain
    assert "TM (Mean / Medoid)" in plain
    assert "Hard lDDT-Cα (res)" in plain
    assert "pLDDT SF1 Mean (res)" in plain
    assert "pLDDT SF1 Signed Bias / 10-bin ECE (res)" in plain
    assert "Cα Bond-Length Error (Å)" not in plain
    assert "pLDDT SF1 All-Res ρ" not in plain
    assert "Model & Scope Context" in plain
    assert "51M DiT encoder–decoder trunk over frozen ESM-C 600M" in plain
    assert "No pair track" in plain
    assert "Langevin SDE sampler" in plain
    assert "model_00 rank 1/2 by TM Medoid" in plain
    assert "exact-sequence medoid deduplication" in plain
    assert "id_diag: 2/174 ID chains disjoint from pLDDT-train" in plain
    assert "0 of 174 ID proteins in pLDDT-train" in plain
    assert "0.883 / 0.900" in plain
    assert (
        "Flat geometry check: Cα bond-length error 0.054 Å"
        in plain)
    assert "clash excess < 0.003 Å/res across both splits." in plain
    assert "Clash excess (" not in plain
    assert "Post-hoc pLDDT reranking on valid" in plain
    assert "ID held-out pLDDT SF1 calibration" in plain
    assert "SF1 0.691 vs. Medoid 0.702 vs. Oracle-250 0.763" in plain
    assert "pLDDT SF2 — Mean" not in plain
    assert "sf2" not in plain.lower()
    assert "typical backbone" not in plain
    assert "bottleneck" not in plain
    assert "Cold SDE valid" not in plain
    assert "Clash Excess (Å/res)" not in plain
    # Table 2 schema and descriptive caption.
    assert "Table 2 — Deep Ensemble SDE τ-Sweep" in plain
    assert "TM (Ens-Medoid)" in plain
    assert "TM (Mean / Ens-Medoid)" not in plain
    assert "Collinearity ρ (All-Res)" in plain
    assert "All-Res ρ" in plain
    assert "Local NLL [PI95]" in plain
    # Table 3 lean error-rho and bias schema.
    assert "Table 3 — 4-Rung Distribution-Shift Summary" in plain
    assert "Rung (N)" in plain
    assert "Deep TM (Ens-Medoid)" in plain
    assert "Deep Hard lDDT-Cα" in plain
    assert "Global Epi / Ale (Å²)" in plain
    assert "Epi Share (%)" in plain
    assert "Protein Error ρ (Deep / pLDDT)" in plain
    assert "pLDDT Bias (res)" in plain
    assert "Deep Error ρ (Prot / All-Res)" not in plain
    assert "pLDDT Error ρ (Prot / All-Res)" not in plain
    assert "pLDDT / True lDDT (res)" not in plain
    assert "pLDDT Bias / ECE (res)" not in plain
    assert "Residue-level 10-bin ECE" in plain
    assert "shift_ladder_summary.json" in plain
    assert "plddt_diagnostics/summary.json" in plain
    assert "AUROC (TM<0.5)" not in plain
    assert "pLDDT SF1 (Bias)" not in plain
    assert "ID Training (4)" in plain
    assert "ID Validation (4)" in plain
    assert "OOD De Novo (4)" in plain
    assert "OOD Shuffled (4)" in plain
    assert "pLDDT inverts below 0.50" not in plain
    assert "step-change" not in plain
    assert "warranted because" not in plain
    assert "decisive shift pairs" not in plain
    assert "valid_vs_denovo" in plain
    assert "#008080" in text
    # Table 4 compute-matched benchmark schema + Table 4b/4c.
    assert "Table 4 — Master UQ Benchmark — Compute-Matched 250 Draws" in plain
    assert "Method (Selection)" in plain
    assert "Deep Ensemble (M = 10 × K = 25 · Ens-Medoid)" in plain
    assert "Single-Model Spread (K = 250 · Medoid)" in plain
    assert (
        "Locked-Mask MC Dropout (M = 10 × K = 25 · Ens-Medoid)"
        in plain)
    assert "pLDDT SF1 (K = 250 · Argmax pLDDT)" in plain
    assert "TM Selected (Oracle-250)" in plain
    assert "Protein ρ" in plain
    assert "Res ρ (Per-Prot / All-Res)" in plain
    assert "Retained TM @ 80%" in plain
    assert "Fail Rate @ 80%" in plain
    assert "AUROC (TM < 0.5)" in plain
    assert "pLDDT SF1 (K = 25)" not in plain
    assert "pLDDT SF1 (K = 1)" not in plain
    assert "Within-Prot" not in plain and "Within-Chain" not in plain
    assert "Within / Pooled" not in plain
    assert "Res ρ (Within / Pooled)" not in plain
    assert "Table 4b — Residue-ρ Stratification — Solved TM ≥ 0.5 vs. " in plain
    assert "Solved Per-Prot Res ρ (n=3)" in plain
    assert "Unsolved Per-Prot Res ρ (n=1)" in plain
    assert "Solved Per-Prot / All-Res ρ" not in plain
    assert "rules out Simpson" not in plain
    assert "simpson" not in plain.lower()
    assert "Table 4c — Paired-Bootstrap Deltas vs. Deep Ensemble" in plain
    assert "Δ TM Selected" in plain
    assert "Δ Per-Prot Res ρ (Solved)" in plain
    assert "Δ Local NLL" in plain
    assert "Δ Per-Prot Res ρ (All)" in plain
    assert "comparison_summary.json" in plain
    assert "vs. Single-Model K = 250" in plain
    assert "vs. MC Dropout M = 10 × K = 25" in plain
    assert "vs. pLDDT SF1 K = 250" in plain
    assert "Baselines — key statistical checks" not in plain
    tables = _table_schema(text)
    expected_tables = {
        "Table 1 — ": (
            ["Metric", "ID Training (model_00, K = 25)",
             "ID Validation (model_00, K = 250)"], 4),
        "Table 2 — ": (
            ["τ", "TM (Ens-Medoid)", "Hard lDDT-Cα",
             "Global Ale (Å²)", "Global Epi (Å²)",
             "Collinearity ρ (All-Res)", "All-Res ρ",
             "Local NLL [PI95]"], 9),
        "Table 3 — ": (
            ["Rung (N)", "Deep TM (Ens-Medoid)",
             "Deep Hard lDDT-Cα", "Global Epi / Ale (Å²)",
             "Epi Share (%)", "Protein Error ρ (Deep / pLDDT)",
             "pLDDT Bias (res)"], 4),
        "Table 4 — ": (
            ["Method (Selection)", "TM Selected (Oracle-250)",
             "Protein ρ", "AUROC (TM < 0.5)",
             "Retained TM @ 80%", "Fail Rate @ 80%",
             "Res ρ (Per-Prot / All-Res)", "Calibration"], 4),
        "Table 4b — ": (
            ["Method", "Solved Per-Prot Res ρ (n=3)",
             "Unsolved Per-Prot Res ρ (n=1)"], 4),
        "Table 4c — ": (
            ["Baseline", "Δ TM Selected", "Δ Protein ρ",
             "Δ AUROC (TM < 0.5)", "Δ Per-Prot Res ρ (Solved)",
             "Δ Local NLL"], 3),
    }
    for prefix, expected in expected_tables.items():
        match = next(
            value for key, value in tables.items()
            if key.startswith(prefix))
        assert match == expected, prefix
    # Figure 3 2x2 titles and grouped legend.
    assert "3a · Mean Retained TM-score vs. coverage" in plain
    assert "3b · Fold-failure rate" in plain
    assert "3c · Residue-level pLDDT SF1 reliability" in plain
    assert "3a–3b · Selective prediction" in plain
    assert "3c · Shift regime" in plain
    assert "leaflet" not in text.lower()
    assert "legendgroup" in text
    assert "legendgrouptitle" in text
    assert "tracegroupgap" in text
    for group_id in ("grp1a", "grp1b", "grp1c", "grp3ab", "grp3c"):
        assert group_id in text
    # Table 5 SUMO-1 factual framing and methodological context.
    assert "Flexible Tails Ale / Epi" in plain
    assert "Rigid Core Ale / Epi" in plain
    assert "Tail Epi Share" in plain
    assert "1tgz-B" in plain
    assert "N = 1 case study" in plain
    assert "unfreezes cold static tail modes" not in plain
    assert "physical aleatoric motion" not in plain
    assert "corroborating" not in plain
    assert "Methodological Context" in plain
    assert "Distance-UQ locality" in plain
    assert "Frozen ESM-C 600M sequence encodings" in plain
    assert "Exact-sequence medoid deduplication" in plain
    assert "Frozen PLM pretraining overlap" not in plain
    assert "Composite local NLL and exact-sequence deduplication" not in plain
    assert "TM Mean / Medoid / Hard lDDT-Cα" not in plain
    summary = json.loads(outputs["summary_json"].read_text())
    assert summary["format"] == "foldit-study-report-v1"
    assert summary["study"]["locked_tau"] == 1.0
    assert len(summary["study"]["conditions"]) == 9
    assert all(
        cond.startswith("sde:")
        for cond in summary["study"]["conditions"])
    assert len(summary["conditions"]) == 9
    assert summary["conditions"][0]["condition"] == "sde:0.01"
    assert "failure_autopsy" not in summary
    assert "failures" not in summary["baselines"]
    rel = {item["label"]: item for item in summary["reliability"]}
    assert set(rel) == {"ID Train", "ID Valid", "OOD De Novo"}
    assert rel["ID Train"]["n"] == 4
    assert rel["ID Valid"]["n"] == 4
    assert rel["OOD De Novo"]["n"] == 4
    assert rel["ID Train"]["n_residues"] == 10
    assert abs(rel["ID Train"]["ece"] - 0.009) < 1e-9
    with open(outputs["summary_csv"], newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 9
    assert rows[0]["condition"] == "sde:0.01"
    assert not (out / "failure_autopsy.json").exists()
    assert not (out / "failure_autopsy.csv").exists()
    assert outputs["plotly_js"].is_file()


def test_shift_contrast_plddt_bars_have_error_ci(
    tmp_path: Path,
) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    del study_root, plddt_dir
    shift_summary = json.loads(
        (shift_dir / "shift_ladder_summary.json").read_text())
    diag = json.loads(
        (baselines_dir / "plddt_diagnostics" / "summary.json").read_text())
    fig = _shift_contrast_figure(shift_summary, diag)
    plddt_trace = next(t for t in fig.data if t.name == "pLDDT SF1")
    assert plddt_trace.error_y is not None
    assert plddt_trace.error_y.array is not None
    assert any(float(v) > 0.0 for v in plddt_trace.error_y.array)
    assert list(plddt_trace.x) == [
        "Train vs.<br>Solved Valid",
        "Train vs.<br>De Novo",
        "Valid vs.<br>De Novo",
        "Valid vs.<br>Shuffled",
    ]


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


def test_study_report_renders_four_tau_mini_grid(tmp_path: Path) -> None:
    study_root = tmp_path / "tau_sweep_mini"
    conditions = ["sde:0.01", "sde:0.5", "sde:1", "sde:1.5"]
    for idx, spec in enumerate(conditions):
        tau = parse_condition_ref(spec).tau
        _make_study_condition(
            study_root, f"sde_tau{tau:g}", "sde", tau, seed=idx + 1)
    shift_dir = tmp_path / "shift_ladder_k25_tau1.0"
    _make_shift_fixture(shift_dir)
    baselines_dir = tmp_path / "baselines_valid_k25_tau1.0"
    _make_baselines_fixture(baselines_dir)
    plddt_dir = tmp_path / "plddt_head_m00_tau1.0"
    out = tmp_path / "report_mini"
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        conditions=conditions,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=tmp_path / "missing_cases",
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = re.sub(r"<[^>]+>", " ", text)
    assert _section_ids(text) == [
        "backbone-transfer", "sde-dynamics", "shift-disentanglement",
        "uq-baselines", "physical-locality",
    ]
    assert "Table 2 — Deep Ensemble SDE τ-Sweep" in plain
    assert "4 SDE temperatures" in plain
    assert "4 SDE τ" in plain
    assert "9-Row SDE" not in plain
    summary = json.loads(outputs["summary_json"].read_text())
    assert len(summary["study"]["conditions"]) == 4
    assert summary["study"]["conditions"] == conditions
    assert len(summary["conditions"]) == 4


def test_study_report_cli_is_report_only() -> None:
    from foldit.study_report import main as report_main

    with pytest.raises(SystemExit):
        report_main(["run", "--study-root", "x", "--out-dir", "y"])


def test_study_report_auto_discovers_four_taus_and_dynamic_labels(
    tmp_path: Path,
) -> None:
    study_root = tmp_path / "tau_sweep_valid_k15"
    for idx, (tau, name) in enumerate((
        (0.01, "sde_tau0.01"),
        (0.5, "sde_tau0.5"),
        (1.0, "sde_tau1.0"),
        (1.5, "sde_tau1.5"),
    )):
        _make_study_condition(
            study_root, name, "sde", tau, seed=idx + 1, m=3, k=15)
    shift_dir = tmp_path / "shift_ladder_k15_tau1.0"
    _make_shift_fixture(shift_dir)
    baselines_dir = tmp_path / "baselines_valid_k15_tau1.0"
    _make_baselines_fixture(baselines_dir)
    plddt_dir = tmp_path / "plddt_head_m00_tau1.0"
    comparison_path = baselines_dir / "comparison_summary.json"
    comparison = json.loads(comparison_path.read_text())
    comparison["methods"]["deep_ensemble"].update({
        "M": 3, "K": 15, "n_samples": 45,
        "label": "Deep Ensemble (M=10×K=25)",
    })
    comparison["methods"]["single_model"].update({
        "M": 1, "K": 45, "n_samples": 45,
        "label": "Single-Model Spread (K=250)",
    })
    comparison["methods"]["mc_dropout"].update({
        "M": 3, "K": 15, "n_samples": 45,
        "tm_oracle": 0.747, "source_dir": str(baselines_dir / "mc_dropout_m3_k15"),
        "label": "Locked-Mask MC Dropout (M=10×K=25)",
    })
    comparison["methods"]["plddt_sf1_k25"].update({
        "M": 3, "K": 15, "n_samples": 25,
    })
    comparison["plddt"] = {"summary": {"M": 3, "K": 15}}
    comparison_path.write_text(json.dumps(comparison))
    out = tmp_path / "report_k15"
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=tmp_path / "missing_cases",
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = re.sub(r"<[^>]+>", " ", text)
    assert "M = 3 × K = 15" in plain
    assert "Single-Model Spread (K = 45)" in plain
    assert "Locked-Mask MC Dropout (M = 3 × K = 15)" in plain
    assert "pLDDT SF1 (K = 15)" in plain
    assert "M = 10 × K = 25" not in plain
    assert "K = 250" not in plain
    assert "Oracle-45" in plain
    assert "0.704 (0.747)" in plain
    summary = json.loads(outputs["summary_json"].read_text())
    assert summary["study"]["conditions"] == [
        "sde:0.01", "sde:0.5", "sde:1", "sde:1.5"]


def test_mc_dropout_oracle_falls_back_to_source_csv(tmp_path: Path) -> None:
    from foldit.study_report import _mc_dropout_oracle

    mc_dir = tmp_path / "mc_dropout_m3_k15"
    mc_dir.mkdir()
    with open(mc_dir / "ensemble_per_protein.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["tm_oracle", "id"])
        writer.writeheader()
        writer.writerow({"tm_oracle": "0.70", "id": "a"})
        writer.writerow({"tm_oracle": "0.80", "id": "b"})
    comparison = {
        "methods": {"mc_dropout": {"summary": {}}},
        "source_dirs": {"mc_dropout": str(mc_dir)},
    }
    assert abs(_mc_dropout_oracle(comparison, None) - 0.75) < 1e-9
    comparison["methods"]["mc_dropout"]["tm_oracle"] = 0.71
    assert abs(_mc_dropout_oracle(comparison, None) - 0.71) < 1e-9


def _write_length_extrap_fixture(base: Path) -> Path:
    ext_dir = base / "length_extrapolation_valid"
    ext_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("30-128", 134, 174, 100.0, 0.784, 0.674, 0.783, 0.742, 0.781,
         2.45, 0.696),
        ("129-192", 644, 1014, 164.0, 0.952, 0.806, 0.844, 0.806, 0.862,
         2.26, 0.839),
        ("193-256", 240, 355, 212.0, 0.846, 0.727, 0.800, 0.668, 0.697,
         3.53, 0.753),
        ("257-384", 517, 1589, 308.0, 0.536, 0.507, 0.510, 0.565, 0.567,
         9.22, 0.541),
        ("385-512", 321, 723, 420.0, 0.084, 0.339, 0.341, 0.447, 0.443,
         14.44, 0.375),
    ]

    def _rows(count_index: int) -> list[dict[str, object]]:
        rows = []
        for spec in specs:
            rows.append({
                "bin": spec[0],
                "n": spec[count_index],
                "median_len": spec[3],
                "solved_rate": spec[4],
                "tm_medoid_mean": spec[5],
                "tm_medoid_median": spec[6],
                "tm_k1_mean": spec[5],
                "tm_oracle_mean": spec[10],
                "hard_lddt_mean": spec[7],
                "hard_lddt_median": spec[8],
                "rmsd_median": spec[9],
                "pairwise_rmsd_mean": 2.0,
                "rmsf_mean": 1.0,
            })
        return rows

    doc = {
        "format": "foldit-length-extrapolation-v1",
        "split": "valid",
        "checkpoint": "member_00/best.pt",
        "max_len": 512,
        "store_max_len_cap": 512,
        "num_samples": 5,
        "tau": 1.0,
        "eta": 0.05,
        "steps": 200,
        "seed": 42,
        "n_all_chains": 3855,
        "n_unique_sequences": 1856,
        "views": {
            "unique_sequences": {
                "view": "unique_sequences",
                "n": 1856,
                "bins": _rows(1),
                "global": {},
            },
            "all_chains": {
                "view": "all_chains",
                "n": 3855,
                "bins": _rows(2),
                "global": {},
            },
        },
        "per_sequence_mean": {"bins": []},
    }
    path = ext_dir / "length_stratified_summary.json"
    path.write_text(json.dumps(doc))
    return path


def test_section_one_renders_length_extrapolation_when_present(
    tmp_path: Path,
) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    _write_length_extrap_fixture(tmp_path)
    out = tmp_path / "report_len_extrap"
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=tmp_path / "missing_cases",
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = re.sub(r"<[^>]+>", " ", text)
    assert "Table 1b — Length-Extrapolation Scope — model_00" in plain
    assert "K = 5, τ = 1.0, valid monomers" in plain
    assert "Length-extrapolation scope boundary" not in plain
    assert "N_uniq (N_all)" in plain
    assert "134 (174)" in plain
    assert "517 (1589)" in plain
    assert "Solved (TM ≥ 0.5)" in plain
    assert "Mean TM (Oracle-5)" in plain
    assert "0.674 (0.696)" in plain
    assert "Mean Hard lDDT-Cα" in plain
    assert "Median RMSD (Å)" in plain
    assert "Median L" not in plain
    assert "Length Bin" not in plain
    assert "Mean / Median TM" not in plain
    assert "Mean / Median Hard lDDT-Cα" not in plain
    assert "Oracle-5 TM" not in plain
    tables = _table_schema(text)
    match = next(
        value for key, value in tables.items()
        if key.startswith("Table 1b — "))
    assert match == (
        ["Bin", "N_uniq (N_all)", "Solved (TM ≥ 0.5)",
         "Mean TM (Oracle-5)", "Mean Hard lDDT-Cα",
         "Median RMSD (Å)"], 5)
    assert "store_max_len = 512" in plain
    assert "TM Medoid (Mean / Med)" not in plain
    assert "Med L" not in plain
    assert text.index("Length-Extrapolation Scope") < text.index(
        'id="sde-dynamics"')
    summary = json.loads(outputs["summary_json"].read_text())
    assert "length_extrapolation" in summary
    assert summary["length_extrapolation"][
        "n_unique_sequences"] == 1856
    out_explicit = tmp_path / "report_len_extrap_explicit"
    explicit = build_study_report(
        study_root=study_root,
        out_dir=out_explicit,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=tmp_path / "missing_cases",
        length_extrap_dir=tmp_path / "length_extrapolation_valid",
    )
    assert explicit["report"].read_text(encoding="utf-8") == text


def test_section_one_omits_length_extrapolation_without_summary(
    tmp_path: Path,
) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    out = tmp_path / "report_plain"
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=tmp_path / "missing_cases",
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = re.sub(r"<[^>]+>", " ", text)
    assert "Length-Extrapolation Scope Check" not in plain
    assert "Table 1b" not in plain
    assert "length_extrapolation" not in text
    summary = json.loads(outputs["summary_json"].read_text())
    assert "length_extrapolation" not in summary
    with pytest.raises(FileNotFoundError):
        build_study_report(
            study_root=study_root,
            out_dir=tmp_path / "report_missing",
            shift_dir=shift_dir,
            baselines_dir=baselines_dir,
            plddt_dir=plddt_dir,
            cases_dir=tmp_path / "missing_cases",
            length_extrap_dir=tmp_path / "missing_len_extrap",
        )


def test_valid_homology_cluster_span_counts_clusters(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import foldit.config as config_mod
    from foldit.study_report import _provenance_notes
    from foldit.study_report import _valid_homology_cluster_span

    run_root = tmp_path / "run"
    study_root = run_root / "tau_sweep"
    study_root.mkdir(parents=True)
    (run_root / "config.yaml").write_text("data: {}\n")
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    (parsed / "valid_meta.json").write_text(json.dumps({
        "records": [
            {"file": "a.pickle", "chain": "A", "cluster": "c1"},
            {"file": "b.pickle", "chain": "A", "cluster": "c1"},
            {"file": "c.pickle", "chain": "A", "cluster": "c2"},
        ],
    }))
    fake_cfg = SimpleNamespace(
        data=SimpleNamespace(parsed_dir=str(parsed)))
    monkeypatch.setattr(
        config_mod, "load_config", lambda _path: fake_cfg)
    shift_summary = {
        "rungs": {
            "near_ood": {
                "per_protein": [
                    {"id": "a.pickle", "chain": "A"},
                    {"id": "b.pickle", "chain": "A"},
                    {"id": "c.pickle", "chain": "A"},
                ],
            },
        },
    }
    span = _valid_homology_cluster_span(
        study_root, "valid", shift_summary)
    assert span == {
        "n_sequences": 3,
        "n_clusters": 2,
        "max_cluster_size": 2,
    }
    notes = _provenance_notes(
        {"valid_homology_clusters": span}, 3)
    assert any("2 homology clusters" in note for note in notes)
    assert any("max 2 sequences/cluster" in note for note in notes)


def test_numeric_cell_detection_and_right_alignment_css() -> None:
    from foldit.presentation import is_numeric_cell, render_summary_table

    assert is_numeric_cell("0.863")
    assert is_numeric_cell("0.863 / 0.873 · 0.004")
    assert is_numeric_cell("+0.061 [0.034, 0.092]")
    assert is_numeric_cell("0.700 (0.763)")
    assert is_numeric_cell("—")
    assert not is_numeric_cell("Ens-Medoid")
    html = render_summary_table(
        "T",
        ["Metric", "A", "B"],
        [[
            "pLDDT SF1 Mean (res)",
            "0.863",
            "0.88 / 0.87 · 0.009",
        ]],
    )
    assert "<td>pLDDT SF1 Mean (res)</td>" in html
    assert '<td class="num">0.863</td>' in html
    assert '<td class="num">0.88 / 0.87 · 0.009</td>' in html
    compact = render_summary_table(
        "T", ["Method", "Selection"], [["M", "Ens-Medoid"]],
        compact=True,
    )
    assert "card compact" in compact
    assert 'class="num"' not in compact


def test_old_diagnostics_summary_falls_back_cleanly(
    tmp_path: Path,
) -> None:
    study_root, shift_dir, baselines_dir, plddt_dir = (
        _build_fixture_tree(tmp_path))
    diag_path = baselines_dir / "plddt_diagnostics" / "summary.json"
    diag = json.loads(diag_path.read_text())
    shift = diag["shift_ladder"]
    shift.pop("reliability_residue_10bin", None)
    for rung in shift["rungs"].values():
        sf1 = rung["sf1"]
        for key in (
            "mean_plddt_res", "mean_true_lddt_res", "signed_bias_res",
            "ece_10bin_res", "protein_error_rho",
            "all_residue_error_rho",
        ):
            sf1.pop(key, None)
    diag_path.write_text(json.dumps(diag))
    out = tmp_path / "old_report"
    outputs = build_study_report(
        study_root=study_root,
        out_dir=out,
        shift_dir=shift_dir,
        baselines_dir=baselines_dir,
        plddt_dir=plddt_dir,
        cases_dir=tmp_path / "missing_cases",
    )
    text = outputs["report"].read_text(encoding="utf-8")
    plain = re.sub(r"<[^>]+>", " ", text)
    assert "NaN" not in plain
    assert "Table 3 — 4-Rung Distribution-Shift Summary" in plain
    assert "3c · Residue-level pLDDT SF1 reliability" in plain
