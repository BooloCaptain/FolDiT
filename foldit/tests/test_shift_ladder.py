"""Tests for the 4-rung distribution-shift ladder and SUMO-1 analysis."""

from __future__ import annotations

import html
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from foldit import shift_cohorts as sc
from foldit import shift_ladder as sh


def _record(
    file: str,
    length: int,
    *,
    chain: str = "A",
    seq: str | None = None,
    missing_frac: float = 0.0,
    n_chains_biounit: int = 1,
    finite: bool = True,
) -> dict:
    return {
        "file": file,
        "chain": chain,
        "length": int(length),
        "missing_frac": float(missing_frac),
        "n_chains_biounit": int(n_chains_biounit),
        "finite": bool(finite),
        "offset": 0,
        "seq": seq if seq is not None else ("A" * int(length)),
        "cluster": "c",
    }


def _make_cif(
    seq: str,
    *,
    gap_indices: tuple[int, ...] = (),
    model: int = 1,
    chain: str = "A",
) -> str:
    aa3 = {v: k for k, v in sc.AA3_TO_1.items()}
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_id = 1
    for idx, aa in enumerate(seq, start=1):
        if idx in gap_indices:
            continue
        comp = aa3[aa]
        x = 3.8 * (idx - 1)
        lines.append(
            f"ATOM {atom_id} C CA . {comp} {chain} 1 {idx} "
            f"{x:.3f} 0.000 0.000 {chain} CA {model}")
        atom_id += 1
    return "\n".join(lines) + "\n"


def test_blosum62_identity_and_internal_dedup() -> None:
    rng = np.random.default_rng(7)
    alphabet = list(sc.STANDARD_AA)
    s1 = "".join(rng.choice(alphabet, size=90))
    mutated = list(s1)
    for pos in (5, 20, 35, 50):
        mutated[pos] = alphabet[(alphabet.index(mutated[pos]) + 1) % 20]
    s2 = "".join(mutated)
    s3 = "".join(rng.choice(alphabet, size=90))
    assert sc.local_alignment_identity(s1, s1) == pytest.approx(1.0)
    assert sc.local_alignment_identity(s1, s2) >= 0.80
    assert sc.local_alignment_identity(s1, s3) < 0.30
    items = [
        {"id": "a", "seq": s1},
        {"id": "b", "seq": s2},
        {"id": "c", "seq": s3},
    ]
    kept = sc.deduplicate_by_identity(
        items, lambda r: str(r["seq"]), max_identity=0.30)
    assert [r["id"] for r in kept] == ["a", "c"]


def test_stratified_train_subset_matches_length_distribution() -> None:
    valid_lengths = [30, 31, 45, 60, 60, 127]
    valid = [
        _record(f"v{i}-1.pickle", length) for i, length in enumerate(
            valid_lengths)
    ]
    train: list[dict] = []
    for blob in (0, 1):
        for i, length in enumerate(valid_lengths):
            train.append(_record(f"t{blob}_{i}-1.pickle", length))
    train.append(_record("v0-1.pickle", 30))
    train.append(_record("short-1.pickle", 25))
    train.append(_record("bad-1.pickle", 60, missing_frac=0.2))
    train.append(_record("multi-1.pickle", 60, n_chains_biounit=2))

    first = sc.stratified_train_subset(
        train, valid, seed=42, is_present=lambda _rec: True)
    second = sc.stratified_train_subset(
        train, valid, seed=42, is_present=lambda _rec: True)
    assert len(first) == len(valid)
    assert Counter(r["length"] for r in first) == Counter(valid_lengths)
    valid_ids = {(r["file"], r["chain"]) for r in valid}
    assert all((r["file"], r["chain"]) not in valid_ids for r in first)
    assert [r["file"] for r in first] == [r["file"] for r in second]
    assert all(sc.record_passes_monomer_filter(r) for r in first)


def test_shuffle_sequence_preserves_composition_and_identity() -> None:
    rng = np.random.default_rng(11)
    seq = "".join(rng.choice(list(sc.STANDARD_AA), size=120))
    out1 = sc.shuffle_sequence(seq, np.random.default_rng(42))
    out2 = sc.shuffle_sequence(seq, np.random.default_rng(42))
    assert out1 == out2
    assert len(out1) == len(seq)
    assert Counter(out1) == Counter(seq)
    assert sc._positional_identity(seq, out1) < 0.25
    with pytest.raises(ValueError):
        sc.shuffle_sequence("A" * 50, np.random.default_rng(42))


def test_build_shuffled_controls_length_stratified() -> None:
    rng = np.random.default_rng(13)
    records = []
    lengths = [30 + i for i in range(30)] + [60, 61, 62, 90, 91, 92, 120]
    for i, length in enumerate(lengths):
        seq = "".join(rng.choice(list(sc.STANDARD_AA), size=length))
        records.append(_record(f"p{i}-1.pickle", length, seq=seq))
    controls = sc.build_shuffled_controls(records, n=20, seed=42)
    assert len(controls) == 20
    for item in controls:
        original = str(item["seq"])
        shuffled = str(item["shuffled_seq"])
        assert len(shuffled) == len(original)
        assert Counter(shuffled) == Counter(original)
        assert float(item["identity_to_original"]) < 0.25
    again = sc.build_shuffled_controls(records, n=20, seed=42)
    assert [c["shuffled_seq"] for c in controls] == [
        c["shuffled_seq"] for c in again]


def test_mmcif_parser_resolved_sequence_one_to_one() -> None:
    seq = "ACDEFGHILK"
    models = sc.parse_mmcif_models(_make_cif(seq))
    assert set(models) == {1}
    rec = models[1]["A"]
    assert rec["seq"] == seq
    assert rec["coords"].shape == (len(seq), 3)
    assert int(rec["mask"].sum()) == len(seq)
    assert rec["missing_frac"] == 0.0
    assert rec["n_breaks"] == 0
    assert int(rec["residue_ids"][0]) == 1
    gapped = sc.parse_mmcif_models(_make_cif(seq, gap_indices=(4,)))
    rec_g = gapped[1]["A"]
    assert rec_g["seq"] == "ACDFGHILK"
    assert rec_g["coords"].shape == (len(rec_g["seq"]), 3)
    assert rec_g["missing_frac"] > 0.0
    assert rec_g["n_breaks"] >= 1


def test_nmr_local_variance_and_rigid_core_rmsf() -> None:
    rng = np.random.default_rng(3)
    length, n_models = 40, 8
    base = np.zeros((length, 3), dtype=np.float64)
    base[:, 0] = np.arange(length, dtype=np.float64) * 3.8
    models = np.repeat(base[None], n_models, axis=0)
    for k in range(n_models):
        models[k, :10] += rng.normal(0.0, 1.0, size=(10, 3))
        models[k, 30:] += rng.normal(0.0, 1.5, size=(10, 3))
    scores = sc.nmr_local_variance(models, cutoff=15.0)
    local = scores["local_variance"]
    assert local.shape == (length,)
    tail = np.concatenate([local[:8], local[32:]])
    core = local[12:28]
    assert np.nanmean(tail) > np.nanmean(core)
    rmsf, core_mask, aligned = sc.rigid_core_rmsf(models, ref_index=0)
    assert rmsf.shape == (length,)
    assert aligned.shape == models.shape
    assert core_mask.dtype == bool
    assert np.mean(rmsf[core_mask]) < np.mean(rmsf[~core_mask])


def test_bootstrap_auroc_ci_separation() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=40)
    other = rng.normal(3.0, 1.0, size=30)
    result = sh.bootstrap_auroc_ci(ref, other, n_boot=200, seed=1)
    assert result["auroc"] > 0.90
    assert 0.0 < result["ci"][0] <= result["ci"][1] <= 1.0
    reversed_result = sh.bootstrap_auroc_ci(
        other, ref, n_boot=200, seed=1)
    assert reversed_result["auroc"] < 0.10
    empty = sh.bootstrap_auroc_ci([], [1.0], n_boot=10)
    assert math.isnan(empty["auroc"])


def _study_helpers() -> object:
    path = Path(__file__).with_name("test_study_report.py")
    spec = importlib.util.spec_from_file_location("_study_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_shift_dir(tmp_path: Path) -> Path:
    shift = tmp_path / "shift_ladder"
    shift.mkdir()
    rungs: dict[str, dict] = {}
    labels = {
        "id": "ID (train subset)",
        "near_ood": "Near-OOD (valid)",
        "denovo": "Post-2023 De Novo (Far-OOD)",
        "shuffled": "Shuffled (unphysical control)",
    }
    for key in ("id", "near_ood", "denovo", "shuffled"):
        has_truth = key != "shuffled"
        per = []
        for i in range(4):
            per.append({
                "id": f"{key}{i}-1.pickle",
                "chain": "A",
                "length": 60 + i,
                "global_epistemic": 0.04 + 0.02 * i
                + (0.2 if not has_truth else 0.0),
                "global_aleatoric": 0.30 + 0.02 * i,
                "global_total": 0.34 + 0.04 * i,
                "local_epistemic": 0.02 + 0.01 * i,
                "local_aleatoric": 0.15 + 0.01 * i,
                "epistemic_share": 15.0 + 2.0 * i,
                "tm_mean": 0.60 + 0.05 * i if has_truth else None,
                "lddt_ca_hard_mean": 0.55 + 0.05 * i if has_truth else None,
            })
        unc = {}
        for field in (
            "global_epistemic", "global_aleatoric", "global_total",
            "local_epistemic", "local_aleatoric", "epistemic_share",
        ):
            vals = np.asarray([p[field] for p in per], dtype=float)
            q25, med, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
            unc[field] = {
                "median": float(med), "iqr": [float(q25), float(q75)],
                "q25": float(q25), "q75": float(q75),
                "mean": float(vals.mean()), "n": 4,
            }
        accuracy = {
            "tm_mean": 0.68, "tm_ens_medoid": 0.70,
            "lddt_ca_hard_mean": 0.64,
        } if has_truth else {}
        error_cal = {
            "across_protein_rho_epi_vs_tm_err": 0.5,
            "pooled_residue_rho_local_epi_vs_lddt_err": 0.7,
            "auroc_tm50": 0.8, "auroc_tm50_ci": [0.7, 0.9],
            "local_nll": 1.2, "local_nll_ci": [1.0, 1.4],
            "local_pi95_coverage": 0.9,
        } if has_truth else {}
        rungs[key] = {
            "key": key, "label": labels[key],
            "run_dir": str(shift / key), "has_truth": has_truth,
            "n": len(per), "median_length": 61.5,
            "params": {
                "M": 10, "K": 25, "sampler": "sde", "tau": 1.0,
                "eta": 0.05, "steps": 200, "seed": 42,
                "has_ground_truth": has_truth,
            },
            "accuracy": accuracy, "uncertainty": unc,
            "collinearity": {
                "across_protein_global": 0.2, "pooled_residue": 0.15,
            },
            "error_calibration": error_cal, "per_protein": per,
        }
    score_keys = (
        "global_epistemic", "local_epistemic", "global_aleatoric",
        "global_total", "epistemic_share",
    )
    pairs = []
    for a_key, b_key, label in (
        ("id", "near_ood", "ID vs. Near-OOD"),
        ("id", "denovo", "ID vs. De Novo"),
        ("id", "shuffled", "ID vs. Shuffled"),
        ("near_ood", "denovo", "Near-OOD vs. De Novo"),
        ("near_ood", "shuffled", "Near-OOD vs. Shuffled"),
        ("denovo", "shuffled", "De Novo vs. Shuffled"),
    ):
        pairs.append({
            "reference": a_key, "other": b_key, "label": label,
            "scores": {
                key: {"auroc": 0.85, "ci": [0.75, 0.95]}
                for key in score_keys
            },
        })
    subsets = {}
    for key, label in (
        ("near_ood_solved", "Near-OOD Solved (TM >= 0.70) vs. ID"),
        ("near_ood_failed", "Near-OOD Failed (TM < 0.50) vs. ID"),
    ):
        subsets[key] = {
            "label": label, "n_other": 2,
            "scores": {
                sk: {"auroc": 0.9, "ci": [0.8, 0.99]}
                for sk in score_keys
            },
        }
    summary = {
        "format": "foldit-shift-ladder-summary-v1",
        "params": {"M": 10, "K": 25, "tau": 1.0},
        "rungs": rungs,
        "ood_auroc": {"pairs": pairs, "near_ood_subsets": subsets},
    }
    (shift / "shift_ladder_summary.json").write_text(
        json.dumps(summary), encoding="utf-8")

    def cond(tau: float) -> dict:
        return {
            "tau": tau, "dir": f"sumo1_nmr/tau_{tau:g}",
            "M": 10, "K": 25,
            "accuracy": {
                "tm_mean": 0.80, "tm_ens_medoid": 0.82,
                "lddt_ca_hard_mean": 0.75,
            },
            "correlations": {
                "nmr_local_var_vs_local_aleatoric": 0.5,
                "nmr_local_var_vs_local_epistemic": 0.2,
                "nmr_rmsf_vs_local_aleatoric": 0.45,
                "nmr_rmsf_vs_local_epistemic": 0.15,
                "nmr_rmsf_vs_within_model_rmsf": 0.3,
                "nmr_local_var_vs_within_model_rmsf": 0.4,
                "nmr_rmsf_vs_nmr_local_var": 0.6,
            },
            "flexible_tails": {
                "n_residues": 3, "nmr_rmsf_mean": 1.27,
                "nmr_local_var_mean": 0.85, "local_aleatoric_mean": 0.4,
                "local_epistemic_mean": 0.2, "local_total_mean": 0.6,
                "epistemic_share_pct": 33.0,
                "epistemic_share_ratio_pct": 33.0,
            },
            "rigid_core": {
                "n_residues": 5, "nmr_rmsf_mean": 0.3,
                "nmr_local_var_mean": 0.15, "local_aleatoric_mean": 0.2,
                "local_epistemic_mean": 0.1, "local_total_mean": 0.3,
                "epistemic_share_pct": 33.0,
                "epistemic_share_ratio_pct": 33.0,
            },
            "profiles": {
                "local_aleatoric": [0.1] * 8,
                "local_epistemic": [0.05] * 8,
                "local_total": [0.15] * 8,
                "within_model_rmsf": [0.1] * 8,
                "epistemic_share_pct": [33.0] * 8,
            },
        }

    sumo = {
        "format": "foldit-sumo1-flexibility-v1",
        "protein": {
            "pdb_id": "1A5R", "chain": "A", "length": 8,
            "n_models": 10, "nmr_medoid_index": 0,
            "release_date": "1998-01-01", "exp_method": "SOLUTION NMR",
            "sequence": "GSMSDQEA", "max_seq_id_to_train": 1.0,
            "max_seq_id_to_train_id": "train:1tgz-1.pickle:B",
        },
        "residue_index": list(range(1, 9)),
        "nmr_rmsf": [0.2, 0.25, 0.3, 0.35, 0.4, 0.6, 1.2, 2.0],
        "nmr_local_variance": [0.1, 0.12, 0.15, 0.18, 0.2, 0.35, 0.8, 1.4],
        "rigid_core_mask": [True] * 5 + [False] * 3,
        "flexible_mask": [False] * 5 + [False, True, True],
        "tau_conditions": {
            "0.01": cond(0.01), "1": cond(1.0), "1.5": cond(1.5),
        },
    }
    (shift / "sumo1_flexibility.json").write_text(
        json.dumps(sumo), encoding="utf-8")
    (shift / "sumo1_3d.html").write_text("<html>stub</html>")
    return shift



def _rung_profile(
    key: str = "id",
    *,
    m: int = 3,
    k: int = 25,
    tau: float = 1.0,
    n: int = 174,
    has_truth: bool = True,
) -> dict:
    return {
        "key": key,
        "n": int(n),
        "params": {
            "M": int(m),
            "K": int(k),
            "tau": float(tau),
            "steps": 200,
            "sampler": "sde",
            "eta": 0.05,
            "has_ground_truth": bool(has_truth),
        },
    }


def test_verify_rung_params_supports_three_members_and_rejects_mismatch() -> None:
    profile = _rung_profile("id", m=3, n=60)
    sh._verify_rung_params(
        profile,
        expected_n=60,
        require_truth=True,
        expected_m=3,
        expected_k=25,
        expected_tau=1.0,
    )
    with pytest.raises(ValueError):
        sh._verify_rung_params(
            profile, expected_n=60, require_truth=True, expected_m=4)
    with pytest.raises(ValueError):
        sh._verify_rung_params(
            profile, expected_n=60, require_truth=True, expected_k=10)
    with pytest.raises(ValueError):
        sh._verify_rung_params(
            profile, expected_n=60, require_truth=True, expected_tau=0.5)
    with pytest.raises(ValueError):
        sh._verify_rung_params(
            profile, expected_n=59, require_truth=True, expected_m=3)
    too_small = _rung_profile("id", m=1, n=60)
    with pytest.raises(ValueError):
        sh._verify_rung_params(
            too_small, expected_n=60, require_truth=True)


def test_import_frozen_cohorts_copies_inputs_read_only(tmp_path: Path) -> None:
    source = tmp_path / "source_shift"
    out_root = tmp_path / "new_shift"
    source.mkdir()
    (source / "denovo_manifest.json").write_text('{"n": 2}')
    (source / "denovo_candidates.json").write_text('{"candidates": []}')
    (source / "denovo_parsed").mkdir()
    (source / "denovo_parsed" / "x.npz").write_bytes(b"parsed")
    (source / "denovo_pdbs").mkdir()
    (source / "denovo_pdbs" / "x.cif.gz").write_bytes(b"cif")
    (source / "shuffled_50.json").write_text('{"records": []}')
    (source / "id_subset_60.json").write_text('{"n": 60}')
    sumo = source / "sumo1_nmr"
    sumo.mkdir()
    for name in ("1a5r.cif.gz", "sumo1_manifest.json", "nmr_models.npz"):
        (sumo / name).write_bytes(b"sumo")
    out_root.mkdir()
    sc.import_frozen_cohorts(
        source, out_root, id_size=60,
        stages=("id", "denovo", "shuffled", "sumo"))
    assert (out_root / "denovo_manifest.json").read_text() == '{"n": 2}'
    assert (out_root / "denovo_parsed" / "x.npz").read_bytes() == b"parsed"
    assert (out_root / "denovo_pdbs" / "x.cif.gz").read_bytes() == b"cif"
    assert (out_root / "shuffled_50.json").is_file()
    assert (out_root / "id_subset_60.json").is_file()
    for name in ("1a5r.cif.gz", "sumo1_manifest.json", "nmr_models.npz"):
        assert (out_root / "sumo1_nmr" / name).read_bytes() == b"sumo"
    assert not (out_root / "sumo1_nmr" / "esm_cache").exists()


def test_import_frozen_cohorts_skips_mismatched_id_size(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source_shift"
    out_root = tmp_path / "new_shift"
    source.mkdir()
    out_root.mkdir()
    (source / "denovo_manifest.json").write_text('{"n": 2}')
    (source / "denovo_candidates.json").write_text('{"candidates": []}')
    (source / "shuffled_50.json").write_text('{"records": []}')
    # Archived legacy subset has a different id_size than requested.
    (source / "id_subset_174.json").write_text('{"n": 174}')
    sumo = source / "sumo1_nmr"
    sumo.mkdir()
    for name in ("1a5r.cif.gz", "sumo1_manifest.json", "nmr_models.npz"):
        (sumo / name).write_bytes(b"sumo")
    sc.import_frozen_cohorts(
        source, out_root, id_size=134,
        stages=("id", "denovo", "shuffled", "sumo"))
    assert not (out_root / "id_subset_134.json").exists()
    assert not (out_root / "id_subset_174.json").exists()
    assert (out_root / "denovo_manifest.json").is_file()
    assert (out_root / "shuffled_50.json").is_file()
    assert (out_root / "sumo1_nmr" / "nmr_models.npz").is_file()


def _write_coord_split(
    parsed: Path, split: str, lengths: list[int]
) -> None:
    from conftest import make_protein

    coord_blocks, mask_blocks = [], []
    for length in lengths:
        coords, mask = make_protein(length, seed=0)
        coord_blocks.append(coords.reshape(-1, 3))
        mask_blocks.append(mask.astype(np.uint8).reshape(-1))
    parsed.mkdir(parents=True, exist_ok=True)
    np.concatenate(coord_blocks).tofile(parsed / f"{split}_coords.bin")
    np.concatenate(mask_blocks).tofile(parsed / f"{split}_mask.bin")


def test_prepare_id_subset_deduplicates_and_matches_valid(
    tmp_path: Path,
) -> None:
    import torch

    from foldit.cache import (
        DedupESMCacheWriter, cache_pool_name, sequence_checksum,
    )
    from conftest import make_cfg

    cfg = make_cfg()
    cfg.data.min_len, cfg.data.max_len = 30, 128
    parsed = tmp_path / "parsed"

    valid_records = [
        _record("v0-1.pickle", 30, seq="A" * 30),
        _record("v1-1.pickle", 30, seq="A" * 30),
        _record("v2-1.pickle", 40, seq="C" * 40),
        _record("v3-1.pickle", 40, seq="D" * 40),
    ]
    train_records = [
        _record("t0-1.pickle", 30, seq="E" * 30),
        _record("t1-1.pickle", 30, seq="F" * 30),
        _record("t2-1.pickle", 40, seq="G" * 40),
        _record("t3-1.pickle", 40, seq="H" * 40),
        _record("t4-1.pickle", 30, seq="E" * 30),
    ]
    for split, records in (("valid", valid_records),
                           ("train", train_records)):
        cursor = 0
        for rec in records:
            rec["offset"] = cursor
            cursor += int(rec["length"])
        _write_coord_split(
            parsed, split, [int(r["length"]) for r in records])

    cache_dir = tmp_path / "cache"
    pool = cache_pool_name(cfg, "train")
    writer = DedupESMCacheWriter(str(cache_dir), pool, embed_dim=8)
    seen = set()
    for rec in train_records:
        sha = sequence_checksum(str(rec["seq"]))
        if sha in seen:
            continue
        seen.add(sha)
        writer.append(sha, torch.zeros(int(rec["length"]), 8))
    writer.finalize()

    out_root = tmp_path / "out_root"
    out_root.mkdir()
    specs = sc.prepare_id_subset(
        cfg=cfg, parsed_dir=parsed, esm_cache_dir=cache_dir,
        out_root=out_root,
        train_meta={"records": train_records},
        valid_meta={"records": valid_records},
        seed=42, force=False, id_size=3)
    assert len(specs) == 3
    assert len({s.seq for s in specs}) == 3
    assert Counter(len(s.seq) for s in specs) == Counter({30: 1, 40: 2})
    valid_seqs = {"A" * 30, "C" * 40, "D" * 40}
    assert not ({s.seq for s in specs} & valid_seqs)
    manifest = json.loads((out_root / "id_subset_3.json").read_text())
    assert manifest["n"] == 3
    assert manifest["n_valid_unique"] == 3
    assert manifest["deduplication"] == "exact_sequence_medoid_v1"
