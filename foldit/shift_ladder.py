"""Four-rung distribution-shift ladder and SUMO-1 flexibility analysis.

Locked operating parameters (Step 1):
``M = 10`` ensemble members, ``K = 25`` draws, ``S = 200`` sampling steps,
``sampler = sde``, ``tau = 1.0``, ``eta = 0.05``, ``seed = 42``.

Rungs
-----
1. ``ID`` (train subset, N=174, ground truth): exact-length-matched
   monomers sampled from ``parsed/train_meta.json`` with the existing
   ESM-C 600M train cache (zero embedding cost).
2. ``Near-OOD`` (valid, N=174, ground truth): the completed
   ``tau_sweep_valid_k25/sde_tau1.0`` run reused strictly read-only.
3. ``De Novo`` (post-2023 experimental de novo monomers, target N=50,
   ground truth): RCSB PDB entries released >= 2023-01-03 with a
   single protein polymer entity, sequence/geometry filtered and
   deduplicated (<30% internal and vs train/valid), embedded with
   ESM-C 600M and evaluated.
4. ``Shuffled`` (N=50, ground-truth-free): length-stratified valid
   sequences with residues randomly permuted at fixed composition,
   embedded with ESM-C 600M and run through ``foldit.ensemble`` only.

Plus a single-protein case study: human SUMO-1 (``1A5R``, L=103, 10 NMR
models) comparing experimental NMR flexibility against the predicted
aleatoric/epistemic profile at ``tau in {0.01, 1.0, 1.5}``.

Two CLI modes share the same helpers:

* ``run``    - resumable GPU execution of rung construction, embeddings
               and evaluations (``foldit.ensemble`` + ``foldit.calibration``).
* ``report`` - pure-CPU regeneration of ``shift_ladder_summary.json/.csv``,
               ``sumo1_flexibility.json`` and ``sumo1_3d.html``.

The held-out ``test`` split is never read, embedded, cached or evaluated.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import (
    auroc,
    calculate_tm_score,
    kabsch_align,
    pairwise_tm,
    per_residue_lddt_hard,
    spearman,
)
from .uncertainty import decompose_uncertainty

# ---------------------------------------------------------------------------
# Locked operating parameters and constants
# ---------------------------------------------------------------------------

LADDER_TAU = 1.0
LADDER_K = 25
LADDER_STEPS = 200
LADDER_ETA = 0.05
LADDER_SEED = 42
LADDER_CUTOFF = 15.0
LADDER_N_BOOT = 500

ID_SUBSET_SIZE = 174
DENOVO_TARGET_N = 50
DENOVO_MIN_N = 25
DENOVO_MAX_N = 60
SHUFFLED_N = 50
SUMO1_TAUS: tuple[float, ...] = (0.01, 1.0, 1.5)
SUMO1_PDB_ID = "1A5R"
SUMO1_CHAIN = "A"
SUMO1_LENGTH = 103

DENOVO_RELEASE_CUTOFF = "2023-01-03"
DENOVO_IDENTITY_MAX = 0.30
SHUFFLE_IDENTITY_MAX = 0.25
DENOVO_MIN_LEN = 30
DENOVO_MAX_LEN = 128
DENOVO_MAX_MISSING = 0.10

RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL_URL = "https://data.rcsb.org/graphql"
RCSB_FILES_URL = "https://files.rcsb.org/download"
USER_AGENT = "FolDiT-shift-ladder/1.0"

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

ENSEMBLE_SCORE_COLUMNS: dict[str, str] = {
    "global_epistemic": "epistemic_global_unbiased",
    "global_aleatoric": "aleatoric_global_unbiased",
    "global_total": "total_global_unbiased",
    "local_epistemic": "epistemic_local_unbiased",
    "local_aleatoric": "aleatoric_local_unbiased",
    "local_total": "total_local_unbiased",
    "epistemic_share": "epistemic_fraction_global_unbiased_pct",
}
OOD_SCORE_KEYS: tuple[str, ...] = (
    "global_epistemic", "local_epistemic", "global_aleatoric",
    "global_total", "epistemic_share",
)
RUNGS: tuple[tuple[str, str, bool], ...] = (
    ("id", "ID (train subset)", True),
    ("near_ood", "Near-OOD (valid)", True),
    ("denovo", "Post-2023 De Novo (Far-OOD)", True),
    ("shuffled", "Shuffled (unphysical control)", False),
)

_AA_CODE_LUT = np.zeros(256, dtype=np.uint32)
for _idx, _char in enumerate(STANDARD_AA.encode("ascii"), start=1):
    _AA_CODE_LUT[_char] = _idx


# ---------------------------------------------------------------------------
# Small I/O and numeric helpers
# ---------------------------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read_json(path: Path | str) -> dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)


def _write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), indent=2), encoding="utf-8")


def _read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _flt(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _finite_values(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def _nanmean(values: Any) -> float:
    arr = _finite_values(values)
    return float(arr.mean()) if arr.size else float("nan")


def _nanmedian(values: Any) -> float:
    arr = _finite_values(values)
    return float(np.median(arr)) if arr.size else float("nan")


def _nanquantile(values: Any, q: float) -> float:
    arr = _finite_values(values)
    return float(np.quantile(arr, q)) if arr.size else float("nan")


def _summary_stats(values: Any) -> dict[str, Any]:
    arr = _finite_values(values)
    if not arr.size:
        return {
            "median": float("nan"),
            "iqr": [float("nan"), float("nan")],
            "q25": float("nan"),
            "q75": float("nan"),
            "mean": float("nan"),
            "n": 0,
        }
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
    return {
        "median": float(med),
        "iqr": [float(q25), float(q75)],
        "q25": float(q25),
        "q75": float(q75),
        "mean": float(arr.mean()),
        "n": int(arr.size),
    }


# ---------------------------------------------------------------------------
# Sequence utilities: k-mers, identity, shuffling, stratification
# ---------------------------------------------------------------------------


def kmer_codes(seq: str, k: int = 5) -> np.ndarray:
    """Encode overlapping k-mers of a protein sequence as uint32 codes."""
    if k < 1 or len(seq) < k:
        return np.zeros(0, dtype=np.uint32)
    raw = np.frombuffer(
        seq.upper().encode("ascii", "ignore"), dtype=np.uint8)
    arr = _AA_CODE_LUT[raw]
    windows = np.lib.stride_tricks.sliding_window_view(arr, k)
    weights = (32 ** np.arange(k - 1, -1, -1)).astype(np.uint32)
    return np.ascontiguousarray(windows @ weights)


_BLOSUM62_ALPHABET = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_SCORES: tuple[tuple[int, ...], ...] = (
    (4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0),
    (-1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3),
    (-2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3),
    (-2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3),
    (0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1),
    (-1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2),
    (-1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2),
    (0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3),
    (-2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3),
    (-1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3),
    (-1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1),
    (-1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2),
    (-1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1),
    (-2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1),
    (-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2),
    (1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2),
    (0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0),
    (-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3),
    (-2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1),
    (0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4),
)
_BLOSUM62_LUT: list[list[int]] = [[-1] * 26 for _ in range(26)]
for _bi, _ba in enumerate(_BLOSUM62_ALPHABET):
    for _bj, _bb in enumerate(_BLOSUM62_ALPHABET):
        _BLOSUM62_LUT[ord(_ba) - 65][ord(_bb) - 65] = int(
            _BLOSUM62_SCORES[_bi][_bj])


def sliding_identity(
    a: str,
    b: str,
    min_overlap: int | None = None,
) -> float:
    """Best ungapped sliding-window sequence identity between ``a`` and ``b``.

    All diagonal offsets are scanned and the overlap must cover the full
    shorter sequence by default (a sliding window of the shorter sequence
    across the longer one).
    """
    a_arr = np.frombuffer(
        str(a).upper().encode("ascii", "ignore"), dtype=np.uint8)
    b_arr = np.frombuffer(
        str(b).upper().encode("ascii", "ignore"), dtype=np.uint8)
    la, lb = len(a_arr), len(b_arr)
    if la == 0 or lb == 0:
        return 0.0
    if la > lb:
        a_arr, b_arr = b_arr, a_arr
        la, lb = lb, la
    if min_overlap is None:
        min_overlap = la
    best = 0.0
    for offset in range(-(la - 1), lb):
        b0 = max(0, offset)
        a0 = max(0, -offset)
        overlap = min(la - a0, lb - b0)
        if overlap < int(min_overlap):
            continue
        matches = int(np.count_nonzero(
            a_arr[a0:a0 + overlap] == b_arr[b0:b0 + overlap]))
        ident = matches / float(overlap)
        if ident > best:
            best = ident
    return float(best)


def local_alignment_identity(
    a: str,
    b: str,
    *,
    gap_open: int = 11,
    gap_extend: int = 1,
) -> float:
    """BLOSUM62 affine-gap Smith-Waterman identity over shorter sequence.

    Mirrors ProteinFlow's clustering basis (``mmseqs easy-cluster
    --min-seq-id 0.3``): BLOSUM62 with affine gaps (open 11, extend 1) is
    used to obtain the optimal local alignment, and the reported identity
    is exact identical matches divided by the shorter sequence length.
    """
    sa = str(a).upper()
    sb = str(b).upper()
    if not sa or not sb:
        return 0.0
    if len(sa) > len(sb):
        sa, sb = sb, sa
    n, m = len(sa), len(sb)
    ca = [ord(ch) - 65 for ch in sa]
    cb = [ord(ch) - 65 for ch in sb]
    neg = -10 ** 7
    m_mat = [[0] * (m + 1) for _ in range(n + 1)]
    x_mat = [[neg] * (m + 1) for _ in range(n + 1)]
    y_mat = [[neg] * (m + 1) for _ in range(n + 1)]
    tm = [bytearray(m + 1) for _ in range(n + 1)]
    tx = [bytearray(m + 1) for _ in range(n + 1)]
    ty = [bytearray(m + 1) for _ in range(n + 1)]
    best_score = 0
    best_state = 0
    best_i = 0
    best_j = 0
    for i in range(1, n + 1):
        ai = ca[i - 1]
        lut = _BLOSUM62_LUT[ai]
        pm, px, py = m_mat[i - 1], x_mat[i - 1], y_mat[i - 1]
        rm, rx, ry = m_mat[i], x_mat[i], y_mat[i]
        rtm, rtx, rty = tm[i], tx[i], ty[i]
        for j in range(1, m + 1):
            score = lut[cb[j - 1]]
            bm = pm[j - 1]
            src = 1
            if px[j - 1] > bm:
                bm = px[j - 1]
                src = 2
            if py[j - 1] > bm:
                bm = py[j - 1]
                src = 3
            vm = bm + score
            if vm > 0:
                rm[j] = vm
                rtm[j] = src
                if vm > best_score:
                    best_score = vm
                    best_state = 1
                    best_i = i
                    best_j = j
            c1 = pm[j] - gap_open
            c2 = px[j] - gap_extend
            c3 = py[j] - gap_open
            bx = c1
            src = 1
            if c2 > bx:
                bx = c2
                src = 2
            if c3 > bx:
                bx = c3
                src = 3
            if bx > 0:
                rx[j] = bx
                rtx[j] = src
                if bx > best_score:
                    best_score = bx
                    best_state = 2
                    best_i = i
                    best_j = j
            c1 = rm[j - 1] - gap_open
            c2 = ry[j - 1] - gap_extend
            c3 = rx[j - 1] - gap_open
            by = c1
            src = 1
            if c2 > by:
                by = c2
                src = 2
            if c3 > by:
                by = c3
                src = 3
            if by > 0:
                ry[j] = by
                rty[j] = src
                if by > best_score:
                    best_score = by
                    best_state = 3
                    best_i = i
                    best_j = j
    if best_score <= 0:
        return 0.0
    i, j, state = best_i, best_j, best_state
    matches = 0
    while state:
        if state == 1:
            if i <= 0 or j <= 0 or m_mat[i][j] <= 0:
                break
            matches += int(ca[i - 1] == cb[j - 1])
            src = tm[i][j]
            i -= 1
            j -= 1
            state = int(src)
        elif state == 2:
            if i <= 0 or x_mat[i][j] <= 0:
                break
            src = tx[i][j]
            i -= 1
            state = int(src)
        else:
            if j <= 0 or y_mat[i][j] <= 0:
                break
            src = ty[i][j]
            j -= 1
            state = int(src)
    return float(matches) / float(n)


def query_max_identity(
    queries: Sequence[str],
    targets: Sequence[tuple[str, str, str]],
    *,
    k: int = 5,
    min_shared: int = 3,
) -> list[dict[str, tuple[float, str]]]:
    """Max sequence identity per query against grouped ``targets``.

    ``targets`` entries are ``(group, target_id, sequence)``.  A fast k-mer
    prefilter narrows BLOSUM62 Smith-Waterman identity to candidate targets.
    Returns, per query, ``{group: (max_identity, best_target_id)}``.
    """
    n_query = len(queries)
    n_query = len(queries)
    results: list[dict[str, tuple[float, str]]] = [
        {} for _ in range(n_query)]
    if n_query == 0:
        return results
    q_codes = [kmer_codes(q, k) for q in queries]
    nonempty = [c for c in q_codes if c.size]
    if not nonempty:
        return results
    q_sorted = np.unique(np.concatenate(nonempty))
    kmer_to_queries: dict[int, list[int]] = defaultdict(list)
    for qi, codes in enumerate(q_codes):
        if codes.size:
            for code in np.unique(codes):
                kmer_to_queries[int(code)].append(qi)
    unique_targets: dict[str, dict[str, str]] = {}
    for group, tid, seq in targets:
        seq = str(seq).upper()
        if not seq:
            continue
        slot = unique_targets.setdefault(seq, {})
        slot.setdefault(str(group), str(tid))
    target_seqs = list(unique_targets.keys())
    target_groups = [unique_targets[s] for s in target_seqs]
    hits: list[dict[int, int]] = [defaultdict(int) for _ in range(n_query)]
    q_size = int(q_sorted.size)
    for ti, tseq in enumerate(target_seqs):
        codes = kmer_codes(tseq, k)
        if not codes.size or q_size == 0:
            continue
        pos = np.searchsorted(q_sorted, codes)
        in_range = pos < q_size
        pos_clip = np.minimum(pos, q_size - 1)
        matched = codes[in_range & (q_sorted[pos_clip] == codes)]
        if not matched.size:
            continue
        for code in np.unique(matched):
            for qi in kmer_to_queries.get(int(code), ()):
                hits[qi][ti] += 1
    for qi in range(n_query):
        qseq = str(queries[qi]).upper()
        candidates = [
            ti for ti, count in hits[qi].items() if count >= int(min_shared)
        ]
        best: dict[str, tuple[float, str]] = {}
        for ti in candidates:
            ident = local_alignment_identity(qseq, target_seqs[ti])
            if ident <= 0.0:
                continue
            for group, tid in target_groups[ti].items():
                prev = best.get(group)
                if prev is None or ident > prev[0]:
                    best[group] = (float(ident), str(tid))
        results[qi] = best
    return results


def _positional_identity(a: str, b: str) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("positional identity requires equal lengths")
    matches = sum(1 for x, y in zip(a, b) if x == y)
    return matches / float(len(a))


def shuffle_sequence(
    seq: str,
    rng: np.random.Generator,
    *,
    max_identity: float = SHUFFLE_IDENTITY_MAX,
    max_tries: int = 2000,
) -> str:
    """Randomly permute residues preserving length and composition."""
    chars = list(seq)
    length = len(chars)
    if length < 2:
        raise ValueError("Sequence too short to shuffle")
    best_ident = 1.0
    for _ in range(int(max_tries)):
        perm = rng.permutation(length)
        candidate = "".join(chars[int(i)] for i in perm)
        ident = _positional_identity(seq, candidate)
        if ident < max_identity:
            if sorted(candidate) != sorted(seq):
                raise RuntimeError("shuffle broke composition")
            return candidate
        best_ident = min(best_ident, ident)
    raise ValueError(
        f"Could not reach <{max_identity:.0%} positional identity in "
        f"{max_tries} tries (best {best_ident:.2%})")


def length_bin(length: int, origin: int = 30, width: int = 10) -> int:
    return max(0, (int(length) - int(origin)) // int(width))


def _record_passes_monomer_filter(
    rec: Mapping[str, Any],
    *,
    min_len: int = DENOVO_MIN_LEN,
    max_len: int = DENOVO_MAX_LEN,
    max_missing: float = DENOVO_MAX_MISSING,
) -> bool:
    try:
        length = int(rec["length"])
        missing = float(rec["missing_frac"])
        n_chains = int(rec.get("n_chains_biounit", 0))
    except (KeyError, TypeError, ValueError):
        return False
    return (
        bool(rec.get("finite"))
        and rec.get("offset") is not None
        and n_chains == 1
        and min_len <= length <= max_len
        and missing <= max_missing
    )


def stratified_train_subset(
    train_records: Sequence[Mapping[str, Any]],
    valid_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = LADDER_SEED,
    exclude_ids: set[tuple[str, str]] | None = None,
    is_present: Callable[[Mapping[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    """Sample train monomers matching the valid exact length distribution."""
    exclude: set[tuple[str, str]] = set(exclude_ids or ())
    valid = [dict(r) for r in valid_records
             if _record_passes_monomer_filter(r)]
    for rec in valid:
        exclude.add((str(rec["file"]), str(rec.get("chain", ""))))
    by_length: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in train_records:
        if not _record_passes_monomer_filter(rec):
            continue
        key = (str(rec["file"]), str(rec.get("chain", "")))
        if key in exclude:
            continue
        if is_present is not None and not is_present(rec):
            continue
        by_length[int(rec["length"])].append(rec)
    wanted = Counter(int(r["length"]) for r in valid)
    rng = np.random.default_rng(int(seed))
    selected: list[dict[str, Any]] = []
    used: set[tuple[str, str]] = set()
    deficits: list[tuple[int, int]] = []
    for length in sorted(wanted):
        pool = sorted(
            by_length.get(length, []),
            key=lambda r: (str(r["file"]), str(r.get("chain", ""))),
        )
        want = int(wanted[length])
        take = min(want, len(pool))
        if take < want:
            deficits.append((length, want - take))
        if take <= 0:
            continue
        order = rng.permutation(len(pool))[:take]
        for idx in order:
            rec = dict(pool[int(idx)])
            selected.append(rec)
            used.add((str(rec["file"]), str(rec.get("chain", ""))))
    for length, need in deficits:
        b = length_bin(length)
        fallback = [
            dict(r) for r in train_records
            if _record_passes_monomer_filter(r)
            and length_bin(int(r["length"])) == b
            and (str(r["file"]), str(r.get("chain", ""))) not in exclude
            and (str(r["file"]), str(r.get("chain", ""))) not in used
            and (is_present is None or is_present(r))
        ]
        fallback.sort(
            key=lambda r: (str(r["file"]), str(r.get("chain", ""))))
        for rec in fallback[:need]:
            selected.append(rec)
            used.add((str(rec["file"]), str(rec.get("chain", ""))))
    selected.sort(
        key=lambda r: (
            int(r["length"]), str(r["file"]), str(r.get("chain", ""))))
    if len(selected) != len(valid):
        raise ValueError(
            f"Stratified subset produced {len(selected)} records, "
            f"expected {len(valid)}")
    return selected


def allocate_quotas(counts: Mapping[int, int], total: int) -> dict[int, int]:
    """Hamilton largest-remainder apportionment of ``total`` across bins."""
    base_total = sum(int(v) for v in counts.values())
    if base_total <= 0:
        return {int(k): 0 for k in counts}
    raw = {
        int(k): float(total) * int(v) / float(base_total)
        for k, v in counts.items()
    }
    quotas = {k: int(math.floor(v)) for k, v in raw.items()}
    remaining = int(total) - sum(quotas.values())
    order = sorted(
        raw, key=lambda k: (raw[k] - quotas[k], -k), reverse=True)
    for key in order[:max(0, remaining)]:
        quotas[key] += 1
    return quotas


def build_shuffled_controls(
    valid_records: Sequence[Mapping[str, Any]],
    *,
    n: int = SHUFFLED_N,
    seed: int = LADDER_SEED,
    max_identity: float = SHUFFLE_IDENTITY_MAX,
) -> list[dict[str, Any]]:
    """Length-stratified valid sequences with composition-preserving shuffles."""
    records = [
        dict(r) for r in valid_records if _record_passes_monomer_filter(r)
    ]
    bins = Counter(length_bin(int(r["length"])) for r in records)
    quotas = allocate_quotas(bins, int(n))
    by_bin: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_bin[length_bin(int(rec["length"]))].append(rec)
    rng = np.random.default_rng(int(seed))
    out: list[dict[str, Any]] = []
    for b in sorted(quotas):
        need = int(quotas[b])
        if need <= 0:
            continue
        pool = sorted(
            by_bin[b],
            key=lambda r: (str(r["file"]), str(r.get("chain", ""))))
        order = rng.permutation(len(pool))
        taken = 0
        for idx in order:
            if taken >= need:
                break
            rec = pool[int(idx)]
            seq = str(rec["seq"])
            try:
                shuffled = shuffle_sequence(
                    seq, rng, max_identity=max_identity)
            except ValueError:
                continue
            out.append({
                "id": str(rec["file"]),
                "chain": str(rec.get("chain", "")),
                "length": int(rec["length"]),
                "length_bin": int(b),
                "cluster": rec.get("cluster"),
                "seq": seq,
                "shuffled_seq": shuffled,
                "identity_to_original": float(
                    _positional_identity(seq, shuffled)),
            })
            taken += 1
        if taken < need:
            raise ValueError(
                f"Could not fill shuffle quota for bin {b}: "
                f"{taken}/{need}")
    out.sort(key=lambda r: (int(r["length"]), str(r["id"])))
    return out


def deduplicate_by_identity(
    items: Sequence[Mapping[str, Any]],
    seq_of: Callable[[Mapping[str, Any]], str],
    *,
    max_identity: float = DENOVO_IDENTITY_MAX,
) -> list[dict[str, Any]]:
    """Greedy non-redundant selection with pairwise identity ``< max_identity``."""
    selected: list[dict[str, Any]] = []
    kept_seqs: list[str] = []
    for item in items:
        seq = str(seq_of(item)).upper()
        ok = True
        for kept in kept_seqs:
            if local_alignment_identity(seq, kept) >= max_identity:
                ok = False
                break
        if ok:
            selected.append(dict(item))
            kept_seqs.append(seq)
    return selected


# ---------------------------------------------------------------------------
# mmCIF parsing (standard 20 amino acids, C-alpha, multi-model)
# ---------------------------------------------------------------------------


def iter_mmcif_loops(text: str):
    """Yield ``(columns, row_strings)`` for each ``loop_`` block."""
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        cols: list[str] = []
        while i < n and lines[i].strip().startswith("_"):
            cols.append(lines[i].strip())
            i += 1
        rows: list[str] = []
        while i < n:
            stripped = lines[i].strip()
            if (
                not stripped
                or stripped.startswith("#")
                or stripped == "loop_"
                or stripped.startswith("_")
                or stripped.startswith("data_")
            ):
                break
            rows.append(stripped)
            i += 1
        yield cols, rows


def _find_mmcif_loop(
    loops: Sequence[tuple[list[str], list[str]]],
    prefix: str,
) -> tuple[list[str], list[str]] | None:
    for cols, rows in loops:
        if cols and all(c.startswith(prefix) for c in cols):
            return cols, rows
    return None


def parse_mmcif_models(text: str) -> dict[int, dict[str, dict[str, Any]]]:
    """Parse resolved C-alpha atoms (standard 20) from an mmCIF string.

    Each record's ``seq`` is built directly from observed ATOM/CA records so
    it matches ``coords`` one-to-one (``len(seq) == len(coords)``); unresolved
    expression tags are therefore excluded.  ``missing_frac`` is the fraction
    of unresolved residues inside the observed sequential span and
    ``n_breaks`` counts sequential gaps plus abnormal adjacent C-alpha bonds.
    """
    loops = list(iter_mmcif_loops(text))
    atom_loop = _find_mmcif_loop(loops, "_atom_site.")
    if atom_loop is None:
        raise ValueError("mmCIF text contains no _atom_site loop")
    cols, rows = atom_loop
    names = [c.split(".", 1)[1].lower() for c in cols]
    idx = {name: k for k, name in enumerate(names)}
    required = (
        "group_pdb", "label_atom_id", "label_comp_id", "label_asym_id",
        "label_seq_id", "cartn_x", "cartn_y", "cartn_z")
    for key in required:
        if key not in idx:
            raise ValueError(f"mmCIF _atom_site loop missing '{key}'")
    has_model = "pdbx_pdb_model_num" in idx
    has_alt = "label_alt_id" in idx
    has_auth_chain = "auth_asym_id" in idx
    raw: dict[int, dict[str, dict[int, tuple[str, float, float, float]]]] = (
        defaultdict(lambda: defaultdict(dict)))
    label_chains: dict[str, str] = {}
    for row in rows:
        parts = row.split()
        if len(parts) != len(cols):
            continue
        if parts[idx["group_pdb"]] != "ATOM":
            continue
        if parts[idx["label_atom_id"]] != "CA":
            continue
        alt = parts[idx["label_alt_id"]] if has_alt else "."
        if alt not in (".", "?", "", "A"):
            continue
        aa = AA3_TO_1.get(parts[idx["label_comp_id"]].upper())
        if aa is None:
            continue
        seqid_s = parts[idx["label_seq_id"]]
        if not seqid_s.isdigit():
            continue
        model = int(parts[idx["pdbx_pdb_model_num"]]) if has_model else 1
        label_chain = parts[idx["label_asym_id"]]
        chain = label_chain
        if has_auth_chain:
            auth = parts[idx["auth_asym_id"]]
            if auth not in (".", "?"):
                chain = auth
        try:
            x = float(parts[idx["cartn_x"]])
            y = float(parts[idx["cartn_y"]])
            z = float(parts[idx["cartn_z"]])
        except ValueError:
            continue
        resid = int(seqid_s)
        label_chains.setdefault(chain, label_chain)
        bucket = raw[model][chain]
        if resid not in bucket or alt == "A":
            bucket[resid] = (aa, x, y, z)
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for model, chains in raw.items():
        out[model] = {}
        for chain, resid_map in chains.items():
            if not resid_map:
                continue
            ids = sorted(resid_map)
            span = ids[-1] - ids[0] + 1
            seq = "".join(resid_map[rid][0] for rid in ids)
            coords = np.asarray(
                [[resid_map[rid][1], resid_map[rid][2], resid_map[rid][3]]
                 for rid in ids], dtype=np.float32)
            mask = np.ones(len(ids), dtype=np.uint8)
            missing_frac = float(span - len(ids)) / float(span)
            n_breaks = 0
            for k in range(1, len(ids)):
                if ids[k] - ids[k - 1] > 1:
                    n_breaks += 1
                    continue
                dist = float(np.linalg.norm(coords[k] - coords[k - 1]))
                if dist < 2.0 or dist > 4.5:
                    n_breaks += 1
            out[model][chain] = {
                "chain": str(chain),
                "label_chain": str(label_chains.get(chain, chain)),
                "seq": seq,
                "coords": coords,
                "mask": mask,
                "missing_frac": missing_frac,
                "n_breaks": int(n_breaks),
                "residue_ids": np.asarray(ids, dtype=np.int64),
            }
    return out


def helix_fraction(coords: np.ndarray) -> float:
    """Fraction of C-alpha positions with helix-like i,i+3 and i,i+4 spans."""
    x = np.asarray(coords, dtype=np.float64)
    if x.shape[0] < 5:
        return 0.0
    d3 = np.linalg.norm(x[3:] - x[:-3], axis=-1)
    d4 = np.linalg.norm(x[4:] - x[:-4], axis=-1)
    n = min(len(d3), len(d4))
    hit = (
        (d3[:n] >= 4.5) & (d3[:n] <= 6.0)
        & (d4[:n] >= 5.5) & (d4[:n] <= 7.2)
    )
    return float(hit.sum() / max(n, 1))


def classify_secondary_structure(coords: np.ndarray) -> tuple[float, str]:
    frac = helix_fraction(coords)
    if frac >= 0.50:
        return frac, "all_alpha"
    if frac <= 0.15:
        return frac, "non_helical"
    return frac, "mixed"


# ---------------------------------------------------------------------------
# NMR flexibility helpers
# ---------------------------------------------------------------------------


def nmr_local_variance(
    models: np.ndarray,
    cutoff: float = LADDER_CUTOFF,
) -> dict[str, np.ndarray]:
    """Per-residue NMR local distance variance using foldit.ensemble cutoff."""
    arr = np.asarray(models, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("models must have shape (K, L, 3)")
    scores = decompose_uncertainty(arr[None], cutoff=float(cutoff))
    return {
        "local_variance": np.asarray(
            scores["local_within"], dtype=np.float64),
        "pairwise_variance": np.asarray(
            scores["within"], dtype=np.float64),
        "mean_distance": np.asarray(
            scores["mean_distance"], dtype=np.float64),
    }


def _fit_rigid(
    moving: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    moving = np.asarray(moving, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    m_mean = moving.mean(axis=0)
    t_mean = target.mean(axis=0)
    mc = moving - m_mean
    tc = target - t_mean
    u, _, vh = np.linalg.svd(mc.T @ tc)
    rot = u @ vh
    if np.linalg.det(rot) < 0:
        vh[-1, :] *= -1.0
        rot = u @ vh
    trans = t_mean - m_mean @ rot
    return rot, trans


def rigid_core_rmsf(
    models: np.ndarray,
    *,
    core_fraction: float = 0.5,
    iterations: int = 10,
    ref_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iteratively align on the rigid core and return per-residue RMSF (Å).

    Starts with all residues as the alignment core, computes per-residue
    RMSF across models, selects the lowest ``core_fraction`` of residues
    and re-aligns on that core until the core stabilises.
    """
    arr = np.asarray(models, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError("models must have shape (K, L, 3)")
    k, length, _ = arr.shape
    if k < 2 or length < 2:
        raise ValueError("Need at least two models and two residues")
    if ref_index is None:
        tms = pairwise_tm([arr[i] for i in range(k)])
        ref_index = int(np.argmax(tms.sum(axis=1)))
    ref = arr[int(ref_index)]
    core = np.ones(length, dtype=bool)
    rmsf = np.zeros(length, dtype=np.float64)
    aligned = arr.copy()
    for _ in range(max(1, int(iterations))):
        if int(core.sum()) < 3:
            core = np.ones(length, dtype=bool)
        new_aligned = np.empty_like(arr)
        for idx in range(k):
            rot, trans = _fit_rigid(arr[idx][core], ref[core])
            new_aligned[idx] = arr[idx] @ rot + trans
        aligned = new_aligned
        mean = aligned.mean(axis=0)
        rmsf = np.sqrt(
            ((aligned - mean[None]) ** 2).sum(axis=-1).mean(axis=0))
        threshold = float(np.quantile(rmsf, core_fraction))
        new_core = rmsf <= threshold
        if int(new_core.sum()) < 3:
            break
        if np.array_equal(new_core, core):
            core = new_core
            break
        core = new_core
    return rmsf, core, aligned


def select_model_medoid(models: np.ndarray) -> int:
    arr = np.asarray(models, dtype=np.float64)
    tms = pairwise_tm([arr[i] for i in range(arr.shape[0])])
    return int(np.argmax(tms.sum(axis=1)))


# ---------------------------------------------------------------------------
# RCSB PDB fetching (stdlib urllib / json / gzip only)
# ---------------------------------------------------------------------------


def _http_json(
    url: str,
    payload: Mapping[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    data = None
    headers = {"User-Agent": USER_AGENT}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(
        url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def rcsb_denovo_query_ids() -> list[str]:
    """Query RCSB Search API v2 for post-2023 de novo monomeric entries."""
    nodes: list[dict[str, Any]] = [
        {
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": "rcsb_accession_info.initial_release_date",
                "operator": "greater_or_equal",
                "value": DENOVO_RELEASE_CUTOFF,
            },
        },
        {
            "type": "group", "logical_operator": "or",
            "nodes": [
                {
                    "type": "terminal", "service": "text",
                    "parameters": {
                        "attribute": "struct_keywords.pdbx_keywords",
                        "operator": "contains_phrase",
                        "value": "DE NOVO PROTEIN",
                    },
                },
                {
                    "type": "terminal", "service": "text",
                    "parameters": {
                        "attribute": "struct_keywords.text",
                        "operator": "contains_phrase",
                        "value": "de novo",
                    },
                },
            ],
        },
        {
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "equals", "value": 1,
            },
        },
        {
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": (
                    "rcsb_entry_info.polymer_entity_count_nucleic_acid"),
                "operator": "equals", "value": 0,
            },
        },
        {
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": (
                    "rcsb_entry_info.deposited_polymer_entity_"
                    "instance_count"),
                "operator": "equals", "value": 1,
            },
        },
        {
            "type": "terminal", "service": "text",
            "parameters": {
                "attribute": "entity_poly.rcsb_sample_sequence_length",
                "operator": "range",
                "value": {
                    "from": DENOVO_MIN_LEN, "to": DENOVO_MAX_LEN,
                    "include_lower": True, "include_upper": True,
                },
            },
        },
    ]
    ids: list[str] = []
    start = 0
    rows = 1000
    while True:
        payload = {
            "query": {
                "type": "group", "logical_operator": "and", "nodes": nodes},
            "return_type": "entry",
            "request_options": {"paginate": {"start": start, "rows": rows}},
        }
        resp = _http_json(RCSB_SEARCH_URL, payload)
        batch = [str(x["identifier"]) for x in resp.get("result_set") or []]
        ids.extend(batch)
        if len(batch) < rows:
            break
        start += rows
    return ids


_DENOVO_GRAPHQL = (
    "query($ids: [String!]!) {"
    " entries(entry_ids: $ids) {"
    "  rcsb_id"
    "  rcsb_accession_info { initial_release_date }"
    "  struct_keywords { pdbx_keywords text }"
    "  exptl { method }"
    "  rcsb_entry_info { resolution_combined"
    "   polymer_entity_count_protein"
    "   polymer_entity_count_nucleic_acid"
    "   deposited_polymer_entity_instance_count }"
    "  polymer_entities {"
    "   entity_poly { pdbx_seq_one_letter_code_can"
    "    rcsb_sample_sequence_length }"
    "   rcsb_polymer_entity_container_identifiers { auth_asym_ids }"
    "  }"
    " }"
    "}"
)


def fetch_rcsb_metadata(ids: Sequence[str]) -> list[dict[str, Any]]:
    """Batch-fetch entry metadata from the RCSB GraphQL endpoint."""
    entries: list[dict[str, Any]] = []
    id_list = [str(i) for i in ids]
    for start in range(0, len(id_list), 100):
        chunk = id_list[start:start + 100]
        resp = _http_json(
            RCSB_GRAPHQL_URL,
            {"query": _DENOVO_GRAPHQL, "variables": {"ids": chunk}},
        )
        batch = (resp.get("data") or {}).get("entries") or []
        entries.extend(e for e in batch if isinstance(e, Mapping))
    by_id = {str(e.get("rcsb_id")): e for e in entries}
    return [by_id[i] for i in id_list if i in by_id]


def download_pdb_cif(pdb_id: str, out_dir: Path) -> Path:
    """Download ``<PDB>.cif.gz`` into ``out_dir`` (cached on disk)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{str(pdb_id).lower()}.cif.gz"
    if target.is_file() and target.stat().st_size > 0:
        return target
    url = f"{RCSB_FILES_URL}/{str(pdb_id).upper()}.cif.gz"
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return target


def read_gzip_text(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _filter_denovo_metadata(
    entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for entry in entries:
        acc = entry.get("rcsb_accession_info") or {}
        release = str(acc.get("initial_release_date") or "")[:10]
        if release < DENOVO_RELEASE_CUTOFF:
            continue
        methods = [
            str(m.get("method") or "")
            for m in (entry.get("exptl") or [])
            if isinstance(m, Mapping)
        ]
        method = methods[0] if methods else ""
        is_xray = method == "X-RAY DIFFRACTION"
        is_nmr = "NMR" in method
        is_em = method == "ELECTRON MICROSCOPY"
        if not (is_xray or is_nmr or is_em):
            continue
        info = entry.get("rcsb_entry_info") or {}
        res_list = info.get("resolution_combined") or []
        resolution = None
        if res_list and res_list[0] is not None:
            try:
                resolution = float(res_list[0])
            except (TypeError, ValueError):
                resolution = None
        if is_xray and (resolution is None or resolution > 3.0):
            continue
        if is_em and (resolution is None or resolution > 3.5):
            continue
        entities = entry.get("polymer_entities") or []
        if len(entities) != 1 or not isinstance(entities[0], Mapping):
            continue
        ent = entities[0]
        ident = ent.get(
            "rcsb_polymer_entity_container_identifiers") or {}
        auth_ids = list(ident.get("auth_asym_ids") or [])
        if len(auth_ids) != 1:
            continue
        poly = ent.get("entity_poly") or {}
        seq = str(poly.get("pdbx_seq_one_letter_code_can") or "").upper()
        seq = seq.replace("\n", "").replace(" ", "")
        if not seq:
            continue
        length = len(seq)
        if not (DENOVO_MIN_LEN <= length <= DENOVO_MAX_LEN):
            continue
        if any(ch not in STANDARD_AA for ch in seq):
            continue
        keywords = entry.get("struct_keywords") or {}
        kw_text = " ".join([
            str(keywords.get("pdbx_keywords") or ""),
            str(keywords.get("text") or ""),
        ]).lower()
        if "de novo" not in kw_text:
            continue
        kept.append({
            "pdb_id": str(entry.get("rcsb_id") or ""),
            "chain": str(auth_ids[0]),
            "release_date": release,
            "exp_method": method,
            "resolution": resolution,
            "sequence": seq,
            "length": int(length),
        })
    kept.sort(key=lambda r: (r["release_date"], r["pdb_id"]))
    return kept


def _default_split_filters(split: str) -> dict[str, Any]:
    if split == "valid":
        return {
            "monomers_only": True, "min_len": 30, "max_len": 128,
            "max_missing_frac": 0.10,
        }
    return {
        "monomers_only": False, "min_len": 30, "max_len": 512,
        "max_missing_frac": 0.10,
    }


def _build_identity_targets(
    parsed_dir: Path,
    splits: Sequence[str] = ("train", "valid"),
    *,
    cfg: Any | None = None,
) -> list[tuple[str, str, str]]:
    """Return model-visible split sequences as ``(split, id, seq)`` targets."""
    targets: list[tuple[str, str, str]] = []
    for split in splits:
        meta_path = Path(parsed_dir) / f"{split}_meta.json"
        if not meta_path.is_file():
            continue
        if cfg is not None:
            from .config import resolve_split_filters

            flt = resolve_split_filters(cfg, split)
        else:
            flt = _default_split_filters(split)
        meta = _read_json(meta_path)
        for rec in meta.get("records", []):
            if not rec.get("finite") or rec.get("offset") is None:
                continue
            length = int(rec.get("length", 0))
            if not (
                int(flt["min_len"]) <= length <= int(flt["max_len"])
            ):
                continue
            if float(rec.get("missing_frac", 1.0)) > float(
                flt["max_missing_frac"]
            ):
                continue
            if bool(flt["monomers_only"]) and int(
                rec.get("n_chains_biounit", 0)
            ) != 1:
                continue
            seq = str(rec.get("seq") or "").upper()
            if not seq:
                continue
            target_id = (
                f"{split}:{rec.get('file')}:{rec.get('chain', '')}")
            targets.append((split, target_id, seq))
    return targets


# ---------------------------------------------------------------------------
# Embedding cache helper
# ---------------------------------------------------------------------------


def _resolve_hf_home() -> None:
    home_cache = Path.home() / ".cache" / "huggingface"
    cached = home_cache / "hub" / "models--biohub--ESMC-600M-hf"
    current = os.environ.get("HF_HOME")
    current_ok = bool(current) and (
        Path(current) / "hub" / "models--biohub--ESMC-600M-hf").is_dir()
    if not current_ok and cached.is_dir():
        os.environ["HF_HOME"] = str(home_cache)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


def embed_sequences_to_cache(
    seqs: Sequence[str],
    cache_dir: Path | str,
    pool: str,
    *,
    cfg: Any,
    batch_size: int = 16,
    overwrite: bool = False,
) -> Path:
    """Ensure every sequence is embedded in a deduplicated ESM-C cache pool."""
    from .cache import (
        DedupESMCacheReader,
        DedupESMCacheWriter,
        pool_exists,
        sequence_checksum,
    )
    from .embedders import load_embedder, resolve_embedder_spec

    cache_dir = Path(cache_dir)
    spec = resolve_embedder_spec(cfg)
    unique = list(dict.fromkeys(str(s) for s in seqs if str(s)))
    shas = [sequence_checksum(s) for s in unique]
    if not overwrite and pool_exists(str(cache_dir), pool):
        reader = DedupESMCacheReader(
            str(cache_dir), pool, drop_pages=False)
        if all(sha in reader for sha in shas):
            return cache_dir
    import torch

    writer = DedupESMCacheWriter(
        str(cache_dir), pool, embed_dim=int(spec.embed_dim), resume=False)
    if unique:
        _resolve_hf_home()
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        embedder = load_embedder(cfg, device)
        order = sorted(
            range(len(unique)), key=lambda i: len(unique[i]))
        try:
            for start in range(0, len(order), int(batch_size)):
                batch_idx = order[start:start + int(batch_size)]
                batch_seqs = [unique[i] for i in batch_idx]
                hiddens = embedder.embed_batch(batch_seqs)
                for idx, hidden in zip(batch_idx, hiddens, strict=True):
                    writer.append(shas[idx], hidden)
                writer.checkpoint()
        finally:
            del embedder
            if device.type == "cuda":
                torch.cuda.empty_cache()
    writer.finalize(extra_meta={
        "split": str(pool),
        "embedder": spec.name,
        "layer": int(spec.repr_layer),
        "model": spec.model_id,
    })
    return cache_dir


# ---------------------------------------------------------------------------
# Custom-dataset evaluation (mirrors foldit.evaluate for arbitrary chains)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProteinSpec:
    """One chain to evaluate with the ensemble checkpoints."""

    protein_id: str
    chain: str
    seq: str
    coords: np.ndarray
    mask: np.ndarray
    has_truth: bool
    segment_ids: np.ndarray | None = None


def _collate_specs(
    specs: Sequence[ProteinSpec],
    rows_by_index: Sequence[np.ndarray],
    pad_multiple: int,
) -> dict[str, Any]:
    from .data import collate_fn

    items: list[dict[str, Any]] = []
    for spec, rows in zip(specs, rows_by_index, strict=True):
        coords = np.nan_to_num(
            np.asarray(spec.coords, dtype=np.float32),
            nan=0.0, posinf=0.0, neginf=0.0)
        length = int(coords.shape[0])
        seg = (
            np.zeros(length, dtype=np.int64)
            if spec.segment_ids is None
            else np.asarray(spec.segment_ids, dtype=np.int64)
        )
        items.append({
            "coords": coords,
            "mask_1d": np.asarray(spec.mask, dtype=np.float32),
            "segment_ids": seg,
            "length": length,
            "esm_emb": rows,
        })
    return collate_fn(items, int(pad_multiple))


def evaluate_proteins(
    *,
    cfg: Any,
    checkpoints: Sequence[Path],
    specs: Sequence[ProteinSpec],
    esm_reader: Any,
    out_dir: Path,
    num_samples: int = LADDER_K,
    sampler: str = "sde",
    tau: float = LADDER_TAU,
    eta: float = LADDER_ETA,
    steps: int = LADDER_STEPS,
    seed: int = LADDER_SEED,
    split: str = "shift",
    batch_size: int = 8,
    device: Any = None,
) -> list[Path]:
    """Evaluate M checkpoints x K draws on a custom chain list."""
    import torch

    from .cache import sequence_checksum
    from .evaluate import _protein_metrics, load_model_from_checkpoint
    from .flow import sample

    if not specs:
        raise ValueError("No protein specs supplied")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    K = int(num_samples)
    cutoff = float(cfg.flow.lddt_cutoff)
    thresholds = tuple(float(c) for c in cfg.flow.lddt_thresholds)
    pad_multiple = int(cfg.data.pad_multiple)
    rows_all = [
        esm_reader.rows(sequence_checksum(spec.seq)) for spec in specs
    ]
    all_have_truth = all(spec.has_truth for spec in specs)
    archives: list[Path] = []
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else None)
    try:
        for model_idx, ckpt in enumerate(checkpoints):
            model_dir = out_dir / f"model_{model_idx:02d}"
            model_dir.mkdir(parents=True, exist_ok=True)
            np.random.seed(int(seed))
            torch.manual_seed(int(seed) + int(model_idx))
            model = load_model_from_checkpoint(
                cfg, str(ckpt), device)
            records: list[dict[str, Any]] = []
            pred_list: list[np.ndarray] = []
            valid_list: list[np.ndarray] = []
            truth_list: list[np.ndarray] = []
            lddt_s_list: list[np.ndarray] = []
            lddt_h_list: list[np.ndarray] = []
            rmsf_list: list[np.ndarray] = []
            tm_list: list[np.ndarray] = []
            medoid_list: list[int] = []
            with torch.inference_mode():
                for start in range(0, len(specs), int(batch_size)):
                    batch_specs = specs[start:start + int(batch_size)]
                    batch_rows = rows_all[start:start + int(batch_size)]
                    batch = _collate_specs(
                        batch_specs, batch_rows, pad_multiple)
                    esm_emb = batch["esm_emb"].view(
                        torch.bfloat16).to(device)
                    valid_t = batch["mask_1d"].to(device)
                    use_amp = (
                        device.type == "cuda"
                        and bool(cfg.training.amp))
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp,
                    ):
                        tokens = model.encode_sequence(esm_emb, valid_t)
                    pred = sample(
                        model, tokens, valid_t, cfg,
                        num_samples=K, sampler=sampler, tau=float(tau),
                        eta=float(eta), steps=int(steps))
                    pred_np = pred.float().cpu().numpy()
                    for b, spec in enumerate(batch_specs):
                        length = int(batch["lengths"][b])
                        v = batch["mask_1d"][b, :length].numpy()
                        true = batch["coords"][b, :length].numpy()
                        true = np.where(v[:, None] > 0, true, 0.0)
                        samples_full = [
                            pred_np[b, k, :length] for k in range(K)]
                        if spec.has_truth:
                            metric, extras = _protein_metrics(
                                samples_full, true, v, cutoff=cutoff,
                                thresholds=thresholds)
                            metric["id"] = spec.protein_id
                            metric["chain"] = spec.chain
                            metric["length"] = int(length)
                            metric["medoid"] = int(extras["medoid"])
                            records.append(metric)
                            truth_list.append(
                                true.astype(np.float32))
                            lddt_s_list.append(np.asarray(
                                extras["lddt_smooth"], dtype=np.float32))
                            lddt_h_list.append(np.asarray(
                                extras["lddt_hard"], dtype=np.float32))
                            rmsf_list.append(np.asarray(
                                extras["rmsf"], dtype=np.float32))
                            tm_list.append(np.asarray(
                                extras["tms"], dtype=np.float32))
                            medoid_list.append(int(extras["medoid"]))
                        else:
                            tm_mat = pairwise_tm(samples_full)
                            medoid = int(np.argmax(tm_mat.sum(axis=1)))
                            records.append({
                                "id": spec.protein_id,
                                "chain": spec.chain,
                                "length": int(length),
                                "medoid": medoid,
                            })
                            medoid_list.append(medoid)
                        pred_list.append(
                            pred_np[b, :, :length].astype(np.float32))
                        valid_list.append(v.astype(np.float32))
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            l_max = max(int(r["length"]) for r in records)
            n_rec = len(records)
            coords_arr = np.zeros(
                (n_rec, K, l_max, 3), dtype=np.float32)
            valid_arr = np.zeros((n_rec, l_max), dtype=np.float32)
            for i in range(n_rec):
                length = int(records[i]["length"])
                coords_arr[i, :, :length] = pred_list[i]
                valid_arr[i, :length] = valid_list[i]
            arrays: dict[str, Any] = {
                "coords": coords_arr,
                "valid": valid_arr,
                "medoid": np.asarray(medoid_list, dtype=np.int32),
                "ids": np.array([r["id"] for r in records]),
                "chains": np.array([r["chain"] for r in records]),
                "lengths": np.array(
                    [r["length"] for r in records], dtype=np.int64),
                "checkpoint": str(ckpt),
                "seed": np.int64(seed),
            }
            if all_have_truth:
                true_arr = np.zeros(
                    (n_rec, l_max, 3), dtype=np.float32)
                lddt_smooth_arr = np.zeros(
                    (n_rec, K, l_max), dtype=np.float32)
                lddt_hard_arr = np.zeros(
                    (n_rec, K, l_max), dtype=np.float32)
                rmsf_arr = np.zeros((n_rec, l_max), dtype=np.float32)
                tm_arr = np.zeros((n_rec, K), dtype=np.float32)
                for i in range(n_rec):
                    length = int(records[i]["length"])
                    true_arr[i, :length] = truth_list[i]
                    lddt_smooth_arr[i, :, :length] = lddt_s_list[i]
                    lddt_hard_arr[i, :, :length] = lddt_h_list[i]
                    rmsf_arr[i, :length] = rmsf_list[i]
                    tm_arr[i] = tm_list[i]
                arrays.update({
                    "true": true_arr,
                    "lddt_smooth": lddt_smooth_arr,
                    "lddt_hard": lddt_hard_arr,
                    "rmsf": rmsf_arr,
                    "tm_vs_true": tm_arr,
                })
            archive_path = model_dir / "samples.npz"
            np.savez_compressed(archive_path, **arrays)
            archives.append(archive_path)
            if all_have_truth:
                meta_keys = {"id", "chain", "length", "medoid"}
                numeric_keys = sorted(
                    k for k in records[0]
                    if k not in meta_keys
                    and isinstance(records[0][k], (int, float)))
                summary: dict[str, Any] = {
                    key: float(np.nanmean([
                        float(r.get(key, np.nan)) for r in records
                    ]))
                    for key in numeric_keys
                }
            else:
                summary = {}
            summary.update({
                "n_proteins": n_rec,
                "sampler": str(sampler),
                "tau": float(tau),
                "eta": float(eta),
                "K": K,
                "steps": int(steps),
                "split": str(split),
                "checkpoint": str(ckpt),
                "seed": int(seed),
            })
            (model_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
            (model_dir / "per_protein.json").write_text(
                json.dumps(records, indent=2), encoding="utf-8")
            print(
                f"[SHIFT:EVAL] {out_dir.name} model_{model_idx:02d} "
                f"done ({n_rec} proteins, K={K}, tau={float(tau):g})")
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return archives


def _run_subprocess(cmd: Sequence[str]) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("TMPDIR", "/dev/shm/foldit_tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    print("[SHIFT:CMD] " + " ".join(str(c) for c in cmd[:7]) + " ...")
    subprocess.run(cmd, check=True, cwd=str(repo_root), env=env)


def run_ensemble_analysis(
    run_dir: Path,
    archives: Sequence[Path],
    *,
    manifest: Path | None,
    split: str,
    plots: int = 0,
    plotly_js: str = "directory",
) -> None:
    cmd = [
        sys.executable, "-m", "foldit.ensemble",
        "--archives", *[str(p) for p in archives],
        "--out", str(run_dir),
        "--plots", str(int(plots)),
        "--cutoff", str(LADDER_CUTOFF),
        "--plotly-js", str(plotly_js),
        "--split", str(split),
    ]
    if manifest is not None:
        cmd.extend(["--manifest", str(manifest)])
    _run_subprocess(cmd)


def run_calibration(
    run_dir: Path,
    *,
    manifest: Path | None,
    n_boot: int = LADDER_N_BOOT,
    m_ablation: int = 10,
    examples: int = 6,
    seed: int = LADDER_SEED,
    plotly_js: str = "directory",
) -> None:
    cmd = [
        sys.executable, "-m", "foldit.calibration",
        "--ensemble-dir", str(run_dir),
        "--out", str(Path(run_dir) / "calibration_report"),
        "--estimator", "unbiased",
        "--cutoff", str(LADDER_CUTOFF),
        "--n-boot", str(int(n_boot)),
        "--m-ablation", str(int(m_ablation)),
        "--examples", str(int(examples)),
        "--seed", str(int(seed)),
        "--plotly-js", str(plotly_js),
    ]
    if manifest is not None:
        cmd.extend(["--manifest", str(manifest)])
    _run_subprocess(cmd)


# ---------------------------------------------------------------------------
# Rung construction helpers
# ---------------------------------------------------------------------------


def _load_parsed_meta(parsed_dir: Path, split: str) -> dict[str, Any]:
    return _read_json(Path(parsed_dir) / f"{split}_meta.json")


def _read_sidecar_coords_mask(
    parsed_dir: Path,
    split: str,
    record: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    offset = int(record["offset"])
    length = int(record["length"])
    coords_mm = np.memmap(
        Path(parsed_dir) / f"{split}_coords.bin",
        dtype=np.float32, mode="r")
    mask_mm = np.memmap(
        Path(parsed_dir) / f"{split}_mask.bin",
        dtype=np.uint8, mode="r")
    ca = np.array(
        coords_mm[offset * 3:(offset + length) * 3],
        dtype=np.float32).reshape(length, 3)
    msk = np.array(
        mask_mm[offset:offset + length], dtype=np.uint8)
    return ca, msk


def _spec_from_sidecar_record(
    cfg: Any,
    parsed_dir: Path,
    split: str,
    record: Mapping[str, Any],
) -> ProteinSpec:
    from .data import compute_masks_and_segments

    ca, msk = _read_sidecar_coords_mask(parsed_dir, split, record)
    mask_1d, segment_ids = compute_masks_and_segments(
        ca, msk.astype(np.float32),
        float(cfg.data.min_bond_len), float(cfg.data.max_bond_len))
    return ProteinSpec(
        protein_id=str(record["file"]),
        chain=str(record.get("chain", "")),
        seq=str(record["seq"]),
        coords=ca,
        mask=mask_1d,
        has_truth=True,
        segment_ids=segment_ids,
    )


def _npz_scalar_str(value: Any) -> str:
    arr = np.asarray(value).reshape(-1)
    return str(arr[0]) if arr.size else ""


def _spec_from_parsed_npz(path: Path) -> ProteinSpec:
    with np.load(path, allow_pickle=False) as data:
        return ProteinSpec(
            protein_id=_npz_scalar_str(data["pdb_id"]),
            chain=_npz_scalar_str(data["chain"]),
            seq=_npz_scalar_str(data["seq"]),
            coords=np.asarray(data["coords"], dtype=np.float32),
            mask=np.asarray(data["mask"], dtype=np.float32),
            has_truth=True,
        )


def _prepare_id_subset(
    *,
    cfg: Any,
    parsed_dir: Path,
    esm_cache_dir: Path,
    out_root: Path,
    train_meta: Mapping[str, Any],
    valid_meta: Mapping[str, Any],
    seed: int,
    force: bool,
) -> list[ProteinSpec]:
    from .cache import DedupESMCacheReader, cache_pool_name, sequence_checksum

    train_records = train_meta["records"]
    valid_records = [
        r for r in valid_meta["records"]
        if _record_passes_monomer_filter(r)
    ]
    if len(valid_records) != ID_SUBSET_SIZE:
        raise ValueError(
            f"Expected {ID_SUBSET_SIZE} valid monomers, got "
            f"{len(valid_records)}")
    train_pool = cache_pool_name(cfg, "train")
    reader = DedupESMCacheReader(
        str(esm_cache_dir), train_pool, drop_pages=False)
    selected = stratified_train_subset(
        train_records,
        valid_records,
        seed=seed,
        is_present=lambda rec: sequence_checksum(
            str(rec["seq"])) in reader,
    )
    valid_ids = {
        (str(r["file"]), str(r.get("chain", ""))) for r in valid_records
    }
    selected_ids = {
        (str(r["file"]), str(r.get("chain", ""))) for r in selected
    }
    overlap = valid_ids & selected_ids
    if overlap:
        raise ValueError(f"ID subset overlaps valid IDs: {sorted(overlap)[:3]}")
    valid_len = Counter(int(r["length"]) for r in valid_records)
    sel_len = Counter(int(r["length"]) for r in selected)
    if valid_len != sel_len:
        raise ValueError("ID subset length distribution does not match valid")
    manifest = {
        "format": "foldit-shift-id-subset-v1",
        "created_at": _utcnow(),
        "seed": int(seed),
        "n": len(selected),
        "filters": {
            "n_chains_biounit": 1,
            "min_len": DENOVO_MIN_LEN,
            "max_len": DENOVO_MAX_LEN,
            "max_missing_frac": DENOVO_MAX_MISSING,
            "cache_pool": train_pool,
        },
        "valid_length_histogram": {
            str(k): int(v) for k, v in sorted(valid_len.items())},
        "selected_length_histogram": {
            str(k): int(v) for k, v in sorted(sel_len.items())},
        "valid_bin_counts": {
            str(b): int(sum(
                1 for r in valid_records if length_bin(int(r["length"])) == b
            )) for b in sorted({
                length_bin(int(r["length"])) for r in valid_records
            })
        },
        "selected_bin_counts": {
            str(b): int(sum(
                1 for r in selected if length_bin(int(r["length"])) == b
            )) for b in sorted({
                length_bin(int(r["length"])) for r in selected
            })
        },
        "overlap_with_valid": 0,
        "test_split_read": False,
        "records": [
            {
                "file": str(r["file"]),
                "chain": str(r.get("chain", "")),
                "length": int(r["length"]),
                "cluster": r.get("cluster"),
                "missing_frac": float(r["missing_frac"]),
                "n_chains_biounit": int(r["n_chains_biounit"]),
                "offset": int(r["offset"]),
                "seq": str(r["seq"]),
            }
            for r in selected
        ],
    }
    _write_json(out_root / "id_subset_174.json", manifest)
    print(
        f"[SHIFT:ID] selected {len(selected)} train monomers matching "
        f"valid length distribution")
    return [
        _spec_from_sidecar_record(cfg, parsed_dir, "train", rec)
        for rec in selected
    ]


def _construct_denovo_cohort(
    *,
    out_root: Path,
    parsed_dir: Path,
    cfg: Any,
    target_n: int,
    force: bool,
) -> dict[str, Any]:
    manifest_path = out_root / "denovo_manifest.json"
    parsed_dir_out = out_root / "denovo_parsed"
    pdb_dir = out_root / "denovo_pdbs"
    if not force and manifest_path.is_file() and parsed_dir_out.is_dir():
        manifest = _read_json(manifest_path)
        if len(manifest.get("records") or []) >= DENOVO_MIN_N:
            print(
                f"[SHIFT:DENOVO] reusing manifest with "
                f"{len(manifest['records'])} structures")
            return manifest
    raw_targets = _build_identity_targets(
        parsed_dir, ("train", "valid"), cfg=cfg)
    targets = list(raw_targets)
    raw_ids = rcsb_denovo_query_ids()
    print(f"[SHIFT:DENOVO] RCSB search returned {len(raw_ids)} entries")
    entries = fetch_rcsb_metadata(raw_ids)
    candidates = _filter_denovo_metadata(entries)
    print(
        f"[SHIFT:DENOVO] {len(candidates)} metadata-passing candidates")
    _write_json(out_root / "denovo_candidates.json", {
        "format": "foldit-shift-denovo-candidates-v1",
        "release_cutoff": DENOVO_RELEASE_CUTOFF,
        "n_search": len(raw_ids),
        "n_metadata": len(candidates),
        "candidates": candidates,
    })
    if len(candidates) < DENOVO_MIN_N:
        raise RuntimeError(
            f"Only {len(candidates)} post-2023 de novo candidates found; "
            f"cannot build a {DENOVO_MIN_N}-{DENOVO_MAX_N} cohort")
    parsed_dir_out.mkdir(parents=True, exist_ok=True)
    parsed_pool: list[dict[str, Any]] = []
    geometry_rejected = 0
    processed = 0
    for meta in candidates:
        pdb_id = str(meta["pdb_id"])
        try:
            cif_path = download_pdb_cif(pdb_id, pdb_dir)
            text = read_gzip_text(cif_path)
            models = parse_mmcif_models(text)
        except Exception as exc:  # pragma: no cover - network/IO guard
            print(f"[SHIFT:DENOVO] skip {pdb_id}: {exc}")
            geometry_rejected += 1
            continue
        processed += 1
        if not models:
            geometry_rejected += 1
            continue
        model_num = min(models)
        chains = models[model_num]
        chain_rec = None
        if meta["chain"] in chains:
            chain_rec = chains[meta["chain"]]
        elif len(chains) == 1:
            chain_rec = next(iter(chains.values()))
        else:
            chain_rec = max(
                chains.values(), key=lambda c: int(c["coords"].shape[0]))
        length = int(chain_rec["coords"].shape[0])
        if not (DENOVO_MIN_LEN <= length <= DENOVO_MAX_LEN):
            geometry_rejected += 1
            continue
        if float(chain_rec["missing_frac"]) > DENOVO_MAX_MISSING:
            geometry_rejected += 1
            continue
        if int(chain_rec["n_breaks"]) > 0:
            geometry_rejected += 1
            continue
        if any(ch not in STANDARD_AA for ch in chain_rec["seq"]):
            geometry_rejected += 1
            continue
        parsed_pool.append({
            **meta,
            "chain": str(chain_rec["chain"]),
            "length": int(length),
            "seq": str(chain_rec["seq"]),
            "coords": np.asarray(
                chain_rec["coords"], dtype=np.float32),
            "mask": np.asarray(chain_rec["mask"], dtype=np.uint8),
            "residue_ids": np.asarray(
                chain_rec["residue_ids"], dtype=np.int64),
            "missing_frac": float(chain_rec["missing_frac"]),
            "n_breaks": int(chain_rec["n_breaks"]),
        })
    resolved_seqs = [str(rec["seq"]) for rec in parsed_pool]
    hits = query_max_identity(resolved_seqs, targets)
    eligible: list[dict[str, Any]] = []
    rejected_identity = 0
    for rec, hit in zip(parsed_pool, hits, strict=True):
        train_hit = hit.get("train", (0.0, ""))
        valid_hit = hit.get("valid", (0.0, ""))
        rec["max_seq_id_to_train"] = float(train_hit[0])
        rec["max_seq_id_to_train_id"] = str(train_hit[1])
        rec["max_seq_id_to_valid"] = float(valid_hit[0])
        rec["max_seq_id_to_valid_id"] = str(valid_hit[1])
        if train_hit[0] >= DENOVO_IDENTITY_MAX:
            rejected_identity += 1
            continue
        if valid_hit[0] >= DENOVO_IDENTITY_MAX:
            rejected_identity += 1
            continue
        eligible.append(rec)
    deduped = deduplicate_by_identity(
        eligible, lambda r: str(r["seq"]),
        max_identity=DENOVO_IDENTITY_MAX)
    selected_records = deduped[:int(target_n)]
    print(
        f"[SHIFT:DENOVO] {len(parsed_pool)}/{processed} parsed chains "
        f"passed geometry; {len(eligible)} passed <30% vs train/valid "
        f"({rejected_identity} rejected); {len(deduped)} unique chains")
    if not (DENOVO_MIN_N <= len(selected_records) <= DENOVO_MAX_N):
        raise RuntimeError(
            f"De novo cohort size {len(selected_records)} outside "
            f"{DENOVO_MIN_N}-{DENOVO_MAX_N}")
    for stale in parsed_dir_out.glob("*.npz"):
        stale.unlink()
    manifest_records: list[dict[str, Any]] = []
    for rec in selected_records:
        helix, ss_class = classify_secondary_structure(rec["coords"])
        parsed_path = parsed_dir_out / f"{rec['pdb_id']}.npz"
        np.savez_compressed(
            parsed_path,
            coords=np.asarray(rec["coords"], dtype=np.float32),
            mask=np.asarray(rec["mask"], dtype=np.uint8),
            seq=np.array([rec["seq"]]),
            residue_ids=np.asarray(rec["residue_ids"], dtype=np.int64),
            pdb_id=np.array([rec["pdb_id"]]),
            chain=np.array([rec["chain"]]),
        )
        manifest_records.append({
            "pdb_id": rec["pdb_id"],
            "chain": rec["chain"],
            "release_date": rec["release_date"],
            "exp_method": rec["exp_method"],
            "resolution": rec["resolution"],
            "length": int(rec["length"]),
            "missing_frac": float(rec["missing_frac"]),
            "max_seq_id_to_train": float(rec["max_seq_id_to_train"]),
            "max_seq_id_to_train_id": rec.get(
                "max_seq_id_to_train_id", ""),
            "max_seq_id_to_valid": float(rec["max_seq_id_to_valid"]),
            "sequence": str(rec["seq"]),
            "helix_fraction": float(helix),
            "ss_class": ss_class,
            "parsed_path": str(parsed_path.relative_to(out_root)),
        })
    releases = [r["release_date"] for r in manifest_records]
    methods = Counter(r["exp_method"] for r in manifest_records)
    helical = Counter(r["ss_class"] for r in manifest_records)
    resolutions = [
        float(r["resolution"]) for r in manifest_records
        if r["resolution"] is not None
    ]
    manifest = {
        "format": "foldit-shift-denovo-manifest-v1",
        "created_at": _utcnow(),
        "query": {
            "release_cutoff": DENOVO_RELEASE_CUTOFF,
            "keyword": "DE NOVO PROTEIN / de novo",
            "monomer_constraints": True,
            "length_range": [DENOVO_MIN_LEN, DENOVO_MAX_LEN],
            "xray_max_resolution": 3.0,
            "em_max_resolution": 3.5,
        },
        "identity_filter": {
            "max_identity": DENOVO_IDENTITY_MAX,
            "method": (
                "k-mer prefilter + BLOSUM62 affine-gap (open 11, extend 1) "
                "Smith-Waterman on resolved C-alpha sequences; identity = "
                "exact identical matches / shorter resolved sequence; "
                "chains with >=30% identity are excluded"),
            "resolved_sequence_note": (
                "Query sequences are built directly from resolved ATOM/CA "
                "records (standard 20 residues) so they match coordinates "
                "and ESM-C tokens 1-to-1; unresolved expression tags are "
                "not included"),
            "threshold": (
                "exclude >=0.30 vs train/valid; greedy internal dedup <0.30"),
            "train_targets": sum(
                1 for g, _, _ in raw_targets if g == "train"),
            "valid_targets": sum(
                1 for g, _, _ in raw_targets if g == "valid"),
            "train_target_filters": (
                "finite, 30<=L<=512, missing_frac<=0.1 "
                "(training dataset filters)"),
            "valid_target_filters": (
                "finite, 30<=L<=128, missing_frac<=0.1, monomer "
                "(174 eval monomers)"),
        },
        "n": len(manifest_records),
        "n_search": len(raw_ids),
        "n_metadata_candidates": len(candidates),
        "n_processed_cifs": int(processed),
        "n_geometry_pass": len(parsed_pool),
        "n_geometry_rejected": int(geometry_rejected),
        "n_identity_rejected": int(rejected_identity),
        "n_after_seq_identity_filter": len(eligible),
        "n_after_internal_dedup": len(deduped),
        "release_date_range": [min(releases), max(releases)],
        "exp_method_counts": dict(methods),
        "helical_breakdown": {
            "all_alpha": int(helical.get("all_alpha", 0)),
            "mixed": int(helical.get("mixed", 0)),
            "non_helical": int(helical.get("non_helical", 0)),
        },
        "max_seq_id_to_train": float(max(
            r["max_seq_id_to_train"] for r in manifest_records)),
        "max_seq_id_to_valid": float(max(
            r["max_seq_id_to_valid"] for r in manifest_records)),
        "median_resolution": (
            float(np.median(resolutions)) if resolutions else None),
        "records": manifest_records,
    }
    _write_json(manifest_path, manifest)
    print(
        f"[SHIFT:DENOVO] selected {manifest['n']} de novo structures "
        f"({manifest['release_date_range'][0]}.."
        f"{manifest['release_date_range'][1]})")
    return manifest


def _prepare_sumo_nmr(
    *,
    out_root: Path,
    parsed_dir: Path,
    cfg: Any,
    force: bool,
) -> dict[str, Any]:
    sumo_dir = out_root / "sumo1_nmr"
    sumo_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = sumo_dir / "sumo1_manifest.json"
    nmr_path = sumo_dir / "nmr_models.npz"
    if not force and manifest_path.is_file() and nmr_path.is_file():
        manifest = _read_json(manifest_path)
        print(
            f"[SHIFT:SUMO] reusing 1A5R NMR models "
            f"({manifest.get('n_models')} models, L={manifest.get('length')})")
        return manifest
    cif_path = download_pdb_cif(SUMO1_PDB_ID, sumo_dir)
    text = read_gzip_text(cif_path)
    models_dict = parse_mmcif_models(text)
    model_nums = sorted(models_dict)
    if len(model_nums) != 10:
        raise RuntimeError(
            f"Expected 10 NMR models for {SUMO1_PDB_ID}, got "
            f"{len(model_nums)}")
    coords_list: list[np.ndarray] = []
    seq_ref: str | None = None
    residue_ids_ref: np.ndarray | None = None
    for mnum in model_nums:
        chains = models_dict[mnum]
        chain_rec = chains.get(SUMO1_CHAIN)
        if chain_rec is None and len(chains) == 1:
            chain_rec = next(iter(chains.values()))
        if chain_rec is None:
            raise RuntimeError(
                f"Chain {SUMO1_CHAIN} missing from model {mnum}")
        if int(chain_rec["coords"].shape[0]) != SUMO1_LENGTH:
            raise RuntimeError(
                f"Model {mnum} chain length "
                f"{chain_rec['coords'].shape[0]} != {SUMO1_LENGTH}")
        if int(chain_rec["mask"].sum()) != SUMO1_LENGTH:
            raise RuntimeError(f"Model {mnum} has missing residues")
        if seq_ref is None:
            seq_ref = str(chain_rec["seq"])
            residue_ids_ref = np.asarray(
                chain_rec["residue_ids"], dtype=np.int64)
        elif str(chain_rec["seq"]) != seq_ref:
            raise RuntimeError("NMR models have differing sequences")
        coords_list.append(
            np.asarray(chain_rec["coords"], dtype=np.float32))
    models = np.stack(coords_list, axis=0)
    medoid_index = select_model_medoid(models)
    np.savez_compressed(
        nmr_path,
        models=models,
        seq=np.array([seq_ref or ""]),
        residue_ids=residue_ids_ref,
        model_nums=np.asarray(model_nums, dtype=np.int64),
        nmr_medoid_index=np.array([medoid_index], dtype=np.int64),
    )
    meta_entries = fetch_rcsb_metadata([SUMO1_PDB_ID])
    release = ""
    method = ""
    if meta_entries:
        entry = meta_entries[0]
        release = str(
            (entry.get("rcsb_accession_info") or {}).get(
                "initial_release_date") or "")[:10]
        exptl = entry.get("exptl") or []
        if exptl:
            method = str(exptl[0].get("method") or "")
    targets = _build_identity_targets(parsed_dir, ("train",), cfg=cfg)
    ident = query_max_identity([str(seq_ref or "")], targets)
    train_hit = ident[0].get("train", (0.0, "")) if ident else (0.0, "")
    manifest = {
        "format": "foldit-shift-sumo1-manifest-v1",
        "created_at": _utcnow(),
        "pdb_id": SUMO1_PDB_ID,
        "chain": SUMO1_CHAIN,
        "length": SUMO1_LENGTH,
        "n_models": len(model_nums),
        "nmr_medoid_index": int(medoid_index),
        "release_date": release,
        "exp_method": method,
        "sequence": str(seq_ref),
        "max_seq_id_to_train": float(train_hit[0]),
        "max_seq_id_to_train_id": str(train_hit[1]),
    }
    _write_json(manifest_path, manifest)
    print(
        f"[SHIFT:SUMO] parsed 1A5R: {len(model_nums)} models, "
        f"L={SUMO1_LENGTH}, max seq-id to train="
        f"{manifest['max_seq_id_to_train']:.3f}")
    return manifest


# ---------------------------------------------------------------------------
# SUMO-1 flexibility analysis + 3D page
# ---------------------------------------------------------------------------


def _load_tau_draws(
    tau_dir: Path,
) -> tuple[np.ndarray, list[int]]:
    model_dirs = sorted(
        p for p in Path(tau_dir).glob("model_*")
        if (p / "samples.npz").is_file())
    if not model_dirs:
        raise FileNotFoundError(f"No model_*/samples.npz in {tau_dir}")
    coords: list[np.ndarray] = []
    medoids: list[int] = []
    for mdir in model_dirs:
        with np.load(mdir / "samples.npz", allow_pickle=False) as data:
            c = np.asarray(data["coords"], dtype=np.float64)
            lengths = np.asarray(data["lengths"], dtype=np.int64)
            length = int(lengths[0])
            coords.append(c[0, :, :length, :])
            medoids.append(int(np.asarray(data["medoid"])[0]))
    return np.stack(coords, axis=0), medoids


def analyze_sumo(
    out_root: Path | str,
    *,
    tau_values: Sequence[float] = SUMO1_TAUS,
) -> dict[str, Any]:
    out_root = Path(out_root)
    sumo_dir = out_root / "sumo1_nmr"
    manifest = _read_json(sumo_dir / "sumo1_manifest.json")
    with np.load(sumo_dir / "nmr_models.npz", allow_pickle=False) as data:
        models = np.asarray(data["models"], dtype=np.float64)
        seq = str(np.asarray(data["seq"]).reshape(-1)[0])
        residue_ids = np.asarray(
            data["residue_ids"], dtype=np.int64).reshape(-1)
        medoid_idx = int(
            np.asarray(data["nmr_medoid_index"]).reshape(-1)[0])
    gt = models[medoid_idx]
    length = int(gt.shape[0])
    mask_ones = np.ones(length, dtype=np.float64)
    nmr_scores = nmr_local_variance(models, cutoff=LADDER_CUTOFF)
    nmr_local_var = np.asarray(
        nmr_scores["local_variance"], dtype=np.float64)
    nmr_rmsf, rigid_core_mask, _ = rigid_core_rmsf(
        models, ref_index=medoid_idx)
    flexible_mask = nmr_rmsf >= float(np.quantile(nmr_rmsf, 0.75))
    tau_conditions: dict[str, Any] = {}
    for tau in tau_values:
        tau_dir = sumo_dir / f"tau_{float(tau):g}"
        draws, medoids = _load_tau_draws(tau_dir)
        n_models, n_draws = draws.shape[0], draws.shape[1]
        scores = decompose_uncertainty(draws, cutoff=LADDER_CUTOFF)
        ale = np.asarray(scores["local_within_unbiased"], dtype=np.float64)
        epi = np.asarray(scores["local_between_unbiased"], dtype=np.float64)
        tot = np.asarray(scores["local_total_unbiased"], dtype=np.float64)
        within_models: list[np.ndarray] = []
        for mi in range(n_models):
            medoid_draw = draws[mi, medoids[mi]]
            aligned = np.stack([
                kabsch_align(medoid_draw, draws[mi, ki])
                for ki in range(n_draws)
            ], axis=0)
            mean = aligned.mean(axis=0)
            within_models.append(np.sqrt(
                ((aligned - mean[None]) ** 2).sum(axis=-1).mean(axis=0)))
        within_rmsf = np.mean(np.stack(within_models, axis=0), axis=0)
        tm_grid = np.zeros((n_models, n_draws), dtype=np.float64)
        for mi in range(n_models):
            for ki in range(n_draws):
                tm_grid[mi, ki] = calculate_tm_score(
                    kabsch_align(gt, draws[mi, ki]), gt)
        tm_mean = float(tm_grid.mean())
        member_medoids = np.stack([
            draws[mi, medoids[mi]] for mi in range(n_models)], axis=0)
        member_tm_medoid = np.array([
            tm_grid[mi, medoids[mi]] for mi in range(n_models)])
        medoid_tm_mat = pairwise_tm([
            member_medoids[mi] for mi in range(n_models)])
        best_member = int(np.argmax(medoid_tm_mat.sum(axis=1)))
        tm_ens_medoid = float(member_tm_medoid[best_member])
        hard = per_residue_lddt_hard(
            draws, gt, mask_ones, cutoff=LADDER_CUTOFF)
        lddt_mean = float(np.nanmean(hard))

        def corr(a: np.ndarray, b: np.ndarray) -> float:
            return float(spearman(
                np.asarray(a, dtype=np.float64),
                np.asarray(b, dtype=np.float64)))

        share = np.where(
            np.isfinite(tot) & (tot > 0), 100.0 * epi / tot, np.nan)

        def subset_stats(mask: np.ndarray) -> dict[str, Any]:
            m = np.asarray(mask, dtype=bool)
            total_sum = float(np.nansum(tot[m]))
            return {
                "n_residues": int(m.sum()),
                "nmr_rmsf_mean": _nanmean(nmr_rmsf[m]),
                "nmr_local_var_mean": _nanmean(nmr_local_var[m]),
                "local_aleatoric_mean": _nanmean(ale[m]),
                "local_epistemic_mean": _nanmean(epi[m]),
                "local_total_mean": _nanmean(tot[m]),
                "epistemic_share_pct": _nanmean(share[m]),
                "epistemic_share_ratio_pct": (
                    100.0 * float(np.nansum(epi[m])) / total_sum
                    if total_sum > 0 else float("nan")),
            }

        tau_conditions[f"{float(tau):g}"] = {
            "tau": float(tau),
            "dir": f"sumo1_nmr/tau_{float(tau):g}",
            "M": int(n_models),
            "K": int(n_draws),
            "accuracy": {
                "tm_mean": tm_mean,
                "tm_ens_medoid": tm_ens_medoid,
                "lddt_ca_hard_mean": lddt_mean,
            },
            "correlations": {
                "nmr_local_var_vs_local_aleatoric": corr(
                    nmr_local_var, ale),
                "nmr_local_var_vs_local_epistemic": corr(
                    nmr_local_var, epi),
                "nmr_local_var_vs_within_model_rmsf": corr(
                    nmr_local_var, within_rmsf),
                "nmr_rmsf_vs_local_aleatoric": corr(nmr_rmsf, ale),
                "nmr_rmsf_vs_local_epistemic": corr(nmr_rmsf, epi),
                "nmr_rmsf_vs_within_model_rmsf": corr(
                    nmr_rmsf, within_rmsf),
                "nmr_rmsf_vs_nmr_local_var": corr(
                    nmr_rmsf, nmr_local_var),
            },
            "flexible_tails": subset_stats(flexible_mask),
            "rigid_core": subset_stats(rigid_core_mask),
            "profiles": {
                "local_aleatoric": ale.tolist(),
                "local_epistemic": epi.tolist(),
                "local_total": tot.tolist(),
                "within_model_rmsf": within_rmsf.tolist(),
                "epistemic_share_pct": share.tolist(),
            },
        }
    doc = {
        "format": "foldit-sumo1-flexibility-v1",
        "created_at": _utcnow(),
        "protein": {
            "pdb_id": manifest.get("pdb_id", SUMO1_PDB_ID),
            "chain": manifest.get("chain", SUMO1_CHAIN),
            "length": length,
            "n_models": int(models.shape[0]),
            "nmr_medoid_index": int(medoid_idx),
            "release_date": manifest.get("release_date"),
            "exp_method": manifest.get("exp_method"),
            "sequence": seq,
            "max_seq_id_to_train": manifest.get("max_seq_id_to_train"),
            "max_seq_id_to_train_id": manifest.get(
                "max_seq_id_to_train_id"),
        },
        "residue_index": residue_ids.tolist(),
        "nmr_rmsf": nmr_rmsf.tolist(),
        "nmr_local_variance": nmr_local_var.tolist(),
        "rigid_core_mask": rigid_core_mask.astype(bool).tolist(),
        "flexible_mask": flexible_mask.astype(bool).tolist(),
        "tau_conditions": tau_conditions,
    }
    _write_json(out_root / "sumo1_flexibility.json", doc)
    write_sumo1_3d_html(out_root, doc, tau=1.0)
    return doc


def _write_sumo_3d_figure(
    nmr_models: np.ndarray,
    pred_draws: np.ndarray,
    pred_medoids: Sequence[int],
    aleatoric: np.ndarray,
    epistemic: np.ndarray,
    *,
    title: str,
) -> Any:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n_models = nmr_models.shape[0]
    tms = pairwise_tm([nmr_models[i] for i in range(n_models)])
    nmr_medoid_idx = int(np.argmax(tms.sum(axis=1)))
    gt = nmr_models[nmr_medoid_idx]
    aligned_nmr = np.stack([
        kabsch_align(gt, nmr_models[i]) for i in range(n_models)], axis=0)
    m_pred = pred_draws.shape[0]
    member_medoids = np.stack([
        pred_draws[mi, int(pred_medoids[mi])] for mi in range(m_pred)],
        axis=0)
    tm_pred = pairwise_tm([member_medoids[i] for i in range(m_pred)])
    ens_idx = int(np.argmax(tm_pred.sum(axis=1)))
    pred_med_aligned = kabsch_align(gt, member_medoids[ens_idx])
    member_aligned = [
        kabsch_align(gt, member_medoids[i]) for i in range(m_pred)]
    shared_max = max(
        float(np.nanmax(aleatoric)) if np.isfinite(aleatoric).any() else 0.0,
        float(np.nanmax(epistemic)) if np.isfinite(epistemic).any() else 0.0,
        1e-10,
    )
    fig = make_subplots(
        rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=(
            "Local Aleatoric variance (Å²)",
            "Local Epistemic variance (Å²)"),
        horizontal_spacing=0.03,
    )
    labels = ("Experimental NMR bundle (10 models)",
              "Predicted ensemble members",
              "Predicted ensemble medoid")
    for col, values, trace_name in (
        (1, aleatoric, "Predicted medoid — local aleatoric"),
        (2, epistemic, "Predicted medoid — local epistemic"),
    ):
        for k in range(aligned_nmr.shape[0]):
            fig.add_trace(go.Scatter3d(
                x=aligned_nmr[k, :, 0], y=aligned_nmr[k, :, 1],
                z=aligned_nmr[k, :, 2], mode="lines",
                line=dict(color="rgba(150,150,150,0.28)", width=2),
                name=labels[0] if (col == 1 and k == 0) else None,
                showlegend=(col == 1 and k == 0),
                hoverinfo="skip"), row=1, col=col)
        for mi in range(len(member_aligned)):
            al = member_aligned[mi]
            fig.add_trace(go.Scatter3d(
                x=al[:, 0], y=al[:, 1], z=al[:, 2], mode="lines",
                line=dict(color="rgba(60,60,60,0.20)", width=2),
                name=labels[1] if (col == 1 and mi == 0) else None,
                showlegend=(col == 1 and mi == 0),
                hoverinfo="skip"), row=1, col=col)
        fig.add_trace(go.Scatter3d(
            x=pred_med_aligned[:, 0], y=pred_med_aligned[:, 1],
            z=pred_med_aligned[:, 2], mode="markers",
            marker=dict(
                size=5.5, color=np.asarray(values, dtype=float),
                colorscale="Magma", cmin=0.0, cmax=shared_max,
                colorbar=dict(
                    title=dict(text="Local variance (Å²)", side="top"),
                    orientation="h", x=0.5, xanchor="center",
                    y=-0.08, yanchor="top", len=0.55, thickness=11,
                    thicknessmode="pixels"),
                showscale=(col == 2)),
            name=trace_name,
            showlegend=(col == 1),
            hovertemplate=(
                f"{trace_name}<br>residue=%{{pointNumber}}"
                "<br>variance=%{marker.color:.4f} Å²<extra></extra>"),
        ), row=1, col=col)
    fig.update_scenes(
        xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        aspectmode="data", camera=dict(eye=dict(x=1.1, y=1.0, z=1.0)))
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        height=640, margin=dict(l=10, r=10, t=80, b=145),
        paper_bgcolor="white",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.24),
    )
    return fig


def write_sumo1_3d_html(
    out_root: Path | str,
    doc: Mapping[str, Any],
    *,
    tau: float = 1.0,
) -> Path:
    """Write a standalone 3D page comparing NMR bundle vs predicted ensemble."""
    from .reporting import (
        _decorate_text,
        render_html_page,
        resolve_plotlyjs,
    )

    out_root = Path(out_root)
    sumo_dir = out_root / "sumo1_nmr"
    with np.load(sumo_dir / "nmr_models.npz", allow_pickle=False) as data:
        models = np.asarray(data["models"], dtype=np.float64)
    tau_key = f"{float(tau):g}"
    condition = (doc.get("tau_conditions") or {}).get(tau_key)
    if condition is None:
        raise ValueError(f"Missing SUMO-1 tau={tau:g} condition")
    profiles = condition["profiles"]
    draws, medoids = _load_tau_draws(sumo_dir / f"tau_{tau_key}")
    fig = _write_sumo_3d_figure(
        models, draws, medoids,
        np.asarray(profiles["local_aleatoric"], dtype=np.float64),
        np.asarray(profiles["local_epistemic"], dtype=np.float64),
        title=(
            f"SUMO-1 (1A5R) — Experimental NMR bundle vs predicted "
            f"ensemble (τ = {float(tau):g})"),
    )
    note = (
        "Light-gray traces: the 10 experimental NMR models rigidly aligned "
        "to the NMR medoid. Dark thin traces: predicted ensemble member "
        "medoids aligned to the same frame. Filled markers: predicted "
        "ensemble medoid colored by per-residue local variance (Å², "
        "shared 15 Å neighborhood scale).")
    fig_html = fig.to_html(
        include_plotlyjs=False, full_html=False,
        div_id="fig-sumo1-3d", config={"displaylogo": False})
    body = (
        '<div class="card fig"><h3>'
        + _decorate_text("NMR Bundle vs. Predicted Ensemble — 3D Superposition")
        + f"</h3>{fig_html}"
        + f'<div class="note">{_decorate_text(note)}</div></div>')
    js_src = resolve_plotlyjs(out_root, "directory", depth=0)
    prot = doc.get("protein") or {}
    subtitle = (
        f"1A5R chain {prot.get('chain', 'A')} · L={prot.get('length')} · "
        f"{prot.get('n_models')} NMR models · τ={float(tau):g} · "
        f"max seq-id to train={_fmt_num(prot.get('max_seq_id_to_train'))}")
    page = render_html_page(
        f"SUMO-1 (1A5R) — NMR vs Predicted Ensemble (τ = {float(tau):g})",
        subtitle,
        [],
        [body],
        plotly_js_src=js_src,
    )
    path = out_root / "sumo1_3d.html"
    path.write_text(page, encoding="utf-8")
    return path


def _fmt_num(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}"


# ---------------------------------------------------------------------------
# Shift-ladder summary and OOD-detection AUROC
# ---------------------------------------------------------------------------


def bootstrap_auroc_ci(
    reference_scores: Sequence[float],
    other_scores: Sequence[float],
    *,
    n_boot: int = LADDER_N_BOOT,
    seed: int = LADDER_SEED,
) -> dict[str, Any]:
    """AUROC for separating ``other`` (label 1) from ``reference`` (label 0).

    Higher scores are interpreted as more likely to be ``other`` (OOD).
    """
    ref = _finite_values(reference_scores)
    oth = _finite_values(other_scores)
    if not ref.size or not oth.size:
        return {
            "auroc": float("nan"), "ci": [float("nan"), float("nan")],
            "n_reference": int(ref.size), "n_other": int(oth.size),
        }
    scores = np.concatenate([ref, oth])
    labels = np.concatenate([
        np.zeros(ref.size, dtype=np.float64),
        np.ones(oth.size, dtype=np.float64),
    ])
    point = float(auroc(scores, labels))
    rng = np.random.default_rng(int(seed))
    boots: list[float] = []
    for _ in range(int(n_boot)):
        sample_ref = rng.choice(ref, size=ref.size, replace=True)
        sample_oth = rng.choice(oth, size=oth.size, replace=True)
        val = auroc(
            np.concatenate([sample_ref, sample_oth]),
            np.concatenate([
                np.zeros(sample_ref.size, dtype=np.float64),
                np.ones(sample_oth.size, dtype=np.float64),
            ]),
        )
        if math.isfinite(float(val)):
            boots.append(float(val))
    if boots:
        lo, hi = np.quantile(np.asarray(boots), [0.025, 0.975])
        ci = [float(lo), float(hi)]
    else:
        ci = [float("nan"), float("nan")]
    return {
        "auroc": point,
        "ci": ci,
        "n_reference": int(ref.size),
        "n_other": int(oth.size),
    }


def _pooled_residue_collinearity(run_dir: Path, n_rows: int) -> float:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for i in range(int(n_rows)):
        path = Path(run_dir) / f"protein_{i:04d}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            if (
                "local_between_unbiased" not in files
                or "local_within_unbiased" not in files
            ):
                continue
            epi = np.asarray(
                data["local_between_unbiased"], dtype=np.float64)
            ale = np.asarray(
                data["local_within_unbiased"], dtype=np.float64)
        keep = np.isfinite(epi) & np.isfinite(ale)
        if int(keep.sum()) < 3:
            continue
        xs.append(epi[keep])
        ys.append(ale[keep])
    if not xs:
        return float("nan")
    return float(spearman(np.concatenate(xs), np.concatenate(ys)))


def _extract_calibration_blocks(
    cal_dir: Path,
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = _read_csv_rows(cal_dir / "calibration_per_protein.csv")
    accuracy = {
        "tm_mean": _nanmean([
            _flt(r.get("tm_mean")) for r in rows]),
        "tm_ens_medoid": _nanmean([
            _flt(r.get("tm_ens_medoid")) for r in rows]),
        "lddt_ca_hard_mean": _nanmean([
            _flt(r.get("lddt_ca_hard_mean")) for r in rows]),
    }
    cal_path = cal_dir / "calibration_summary.json"
    if not cal_path.is_file():
        return accuracy, {}
    cal = _read_json(cal_path)
    prot = (((cal.get("protein_corr") or {}).get("global_epistemic") or {})
            .get("prot_err_tm_mean") or {})
    res = (((cal.get("pooled_residue") or {}).get("local_epistemic") or {})
           .get("res_err_lddt_hard") or {})
    au = (((cal.get("auroc_protein") or {}).get("global_epistemic") or {})
          .get("tm_mean < 0.50") or {})
    nll = (((cal.get("pairwise_nll") or {}).get("regions") or {})
           .get("local") or {}).get("ensemble_total_unbiased") or {}
    error_cal = {
        "across_protein_rho_epi_vs_tm_err": prot.get("spearman"),
        "across_protein_rho_epi_vs_tm_err_ci": prot.get("spearman_ci"),
        "pooled_residue_rho_local_epi_vs_lddt_err": res.get("spearman"),
        "pooled_residue_rho_local_epi_vs_lddt_err_ci": res.get(
            "spearman_ci"),
        "auroc_tm50": au.get("auroc"),
        "auroc_tm50_ci": au.get("ci"),
        "local_nll": nll.get("nll"),
        "local_nll_ci": nll.get("nll_ci"),
        "local_pi95_coverage": nll.get("pi95_coverage"),
        "n_proteins": len(rows),
    }
    return accuracy, error_cal


def _build_rung_profile(
    key: str,
    label: str,
    run_dir: Path,
    *,
    has_truth: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, str]]]:
    ens_path = run_dir / "ensemble_per_protein.csv"
    if not ens_path.is_file():
        raise FileNotFoundError(
            f"Missing ensemble_per_protein.csv in {run_dir}")
    ens_rows = _read_csv_rows(ens_path)
    ens_summary_path = run_dir / "ensemble_summary.json"
    ens_summary = (
        _read_json(ens_summary_path)
        if ens_summary_path.is_file() else {})
    score_arrays: dict[str, np.ndarray] = {}
    for key_name, col in ENSEMBLE_SCORE_COLUMNS.items():
        score_arrays[key_name] = np.asarray(
            [_flt(r.get(col)) for r in ens_rows], dtype=np.float64)
    uncertainty = {
        name: _summary_stats(arr) for name, arr in score_arrays.items()
    }
    collinearity = {
        "across_protein_global": float(spearman(
            score_arrays["global_epistemic"],
            score_arrays["global_aleatoric"])),
        "pooled_residue": _pooled_residue_collinearity(
            run_dir, len(ens_rows)),
    }
    lengths = [_flt(r.get("length")) for r in ens_rows]
    per_protein: list[dict[str, Any]] = []
    for i, row in enumerate(ens_rows):
        per_protein.append({
            "id": str(row.get("id", "")),
            "chain": str(row.get("chain", "")),
            "length": int(_flt(row.get("length"), 0.0)),
            "global_epistemic": float(score_arrays["global_epistemic"][i]),
            "global_aleatoric": float(score_arrays["global_aleatoric"][i]),
            "global_total": float(score_arrays["global_total"][i]),
            "local_epistemic": float(score_arrays["local_epistemic"][i]),
            "local_aleatoric": float(score_arrays["local_aleatoric"][i]),
            "epistemic_share": float(score_arrays["epistemic_share"][i]),
            "tm_mean": _flt(row.get("tm_mean")),
            "lddt_ca_hard_mean": _flt(row.get("lddt_ca_hard_mean")),
        })
    accuracy: dict[str, Any] = {}
    error_cal: dict[str, Any] = {}
    if has_truth:
        cal_dir = run_dir / "calibration_report"
        accuracy, error_cal = _extract_calibration_blocks(
            cal_dir, run_dir)
    profile: dict[str, Any] = {
        "key": key,
        "label": label,
        "run_dir": str(run_dir),
        "has_truth": bool(has_truth),
        "n": int(len(ens_rows)),
        "median_length": _nanmedian(lengths),
        "params": {
            "M": ens_summary.get("M"),
            "K": ens_summary.get("K"),
            "sampler": ens_summary.get("sampler"),
            "tau": ens_summary.get("tau"),
            "eta": ens_summary.get("eta"),
            "steps": ens_summary.get("steps"),
            "seed": ens_summary.get("seed"),
            "has_ground_truth": ens_summary.get("has_ground_truth"),
        },
        "accuracy": accuracy,
        "uncertainty": uncertainty,
        "collinearity": collinearity,
        "error_calibration": error_cal,
        "per_protein": per_protein,
    }
    return profile, score_arrays, [dict(r) for r in ens_rows]


def _verify_rung_params(
    profile: Mapping[str, Any],
    *,
    expected_n: int | None,
    min_n: int | None = None,
    max_n: int | None = None,
    require_truth: bool,
) -> None:
    params = profile.get("params") or {}
    n = int(profile.get("n") or 0)
    if int(params.get("M") or -1) != 10:
        raise ValueError(
            f"Rung {profile['key']} M={params.get('M')} != 10")
    if int(params.get("K") or -1) != LADDER_K:
        raise ValueError(
            f"Rung {profile['key']} K={params.get('K')} != {LADDER_K}")
    tau = _flt(params.get("tau"))
    if not math.isclose(tau, LADDER_TAU, abs_tol=1e-9):
        raise ValueError(
            f"Rung {profile['key']} tau={tau} != {LADDER_TAU}")
    if expected_n is not None and n != expected_n:
        raise ValueError(
            f"Rung {profile['key']} N={n} != {expected_n}")
    if min_n is not None and n < min_n:
        raise ValueError(f"Rung {profile['key']} N={n} < {min_n}")
    if max_n is not None and n > max_n:
        raise ValueError(f"Rung {profile['key']} N={n} > {max_n}")
    if require_truth and params.get("has_ground_truth") is False:
        raise ValueError(f"Rung {profile['key']} lacks ground truth")


def summarize_shift_ladder(
    *,
    out_root: Path | str,
    valid_ref: Path | str,
    n_boot: int = LADDER_N_BOOT,
    seed: int = LADDER_SEED,
) -> dict[str, Any]:
    """Compute all rung profiles, OOD AUROCs and write summary files."""
    out_root = Path(out_root)
    run_dirs: dict[str, Path] = {
        "id": out_root / "id_train_174",
        "near_ood": Path(valid_ref),
        "denovo": out_root / "denovo_far_ood",
        "shuffled": out_root / "shuffled_controls",
    }
    profiles: dict[str, dict[str, Any]] = {}
    scores: dict[str, dict[str, np.ndarray]] = {}
    rows: dict[str, list[dict[str, str]]] = {}
    for key, label, has_truth in RUNGS:
        profile, score_arrays, ens_rows = _build_rung_profile(
            key, label, run_dirs[key], has_truth=has_truth)
        if key == "denovo":
            expected_n = None
            min_n, max_n = DENOVO_MIN_N, DENOVO_MAX_N
            if (out_root / "denovo_manifest.json").is_file():
                dm = _read_json(out_root / "denovo_manifest.json")
                expected_n = int(dm.get("n") or 0) or None
        elif key == "shuffled":
            expected_n = SHUFFLED_N
            min_n, max_n = None, None
        else:
            expected_n = ID_SUBSET_SIZE if key == "id" else 174
            min_n, max_n = None, None
        _verify_rung_params(
            profile, expected_n=expected_n, min_n=min_n, max_n=max_n,
            require_truth=has_truth)
        profiles[key] = profile
        scores[key] = score_arrays
        rows[key] = ens_rows
    pairs: list[tuple[str, str, str]] = [
        ("id", "near_ood", "ID vs. Near-OOD"),
        ("id", "denovo", "ID vs. De Novo"),
        ("id", "shuffled", "ID vs. Shuffled"),
        ("near_ood", "denovo", "Near-OOD vs. De Novo"),
        ("near_ood", "shuffled", "Near-OOD vs. Shuffled"),
        ("denovo", "shuffled", "De Novo vs. Shuffled"),
    ]
    ood_pairs: list[dict[str, Any]] = []
    for a_key, b_key, label in pairs:
        score_block: dict[str, Any] = {}
        for score_key in OOD_SCORE_KEYS:
            score_block[score_key] = bootstrap_auroc_ci(
                scores[a_key][score_key], scores[b_key][score_key],
                n_boot=n_boot, seed=seed)
        ood_pairs.append({
            "reference": a_key,
            "other": b_key,
            "label": label,
            "scores": score_block,
        })
    # Near-OOD difficulty split versus ID.
    near_tm = np.asarray(
        [_flt(r.get("tm_mean")) for r in rows["near_ood"]],
        dtype=np.float64)
    near_subsets: dict[str, Any] = {}
    for subset_key, subset_label, mask in (
        ("near_ood_solved", "Near-OOD Solved (TM >= 0.70) vs. ID",
         near_tm >= 0.70),
        ("near_ood_failed", "Near-OOD Failed (TM < 0.50) vs. ID",
         near_tm < 0.50),
    ):
        subset_scores = {
            score_key: scores["near_ood"][score_key][mask]
            for score_key in OOD_SCORE_KEYS
        }
        block: dict[str, Any] = {
            "label": subset_label,
            "n_other": int(mask.sum()),
            "scores": {},
        }
        for score_key in OOD_SCORE_KEYS:
            block["scores"][score_key] = bootstrap_auroc_ci(
                scores["id"][score_key], subset_scores[score_key],
                n_boot=n_boot, seed=seed)
        near_subsets[subset_key] = block
    summary = {
        "format": "foldit-shift-ladder-summary-v1",
        "created_at": _utcnow(),
        "params": {
            "M": 10, "K": LADDER_K, "steps": LADDER_STEPS,
            "sampler": "sde", "tau": LADDER_TAU, "eta": LADDER_ETA,
            "seed": LADDER_SEED, "cutoff": LADDER_CUTOFF,
            "n_boot": int(n_boot),
        },
        "valid_reference": str(valid_ref),
        "rungs": profiles,
        "ood_auroc": {
            "pairs": ood_pairs,
            "near_ood_subsets": near_subsets,
        },
    }
    sumo_path = out_root / "sumo1_flexibility.json"
    if sumo_path.is_file():
        summary["sumo1"] = _read_json(sumo_path)
    _write_json(out_root / "shift_ladder_summary.json", summary)
    _write_shift_summary_csv(out_root / "shift_ladder_summary.csv", profiles)
    return summary


def _write_shift_summary_csv(
    path: Path, profiles: Mapping[str, Mapping[str, Any]]
) -> None:
    fieldnames: list[str] = [
        "rung", "label", "run_dir", "n", "median_length",
        "tm_mean", "tm_ens_medoid", "lddt_ca_hard_mean",
        "across_protein_rho_epi_vs_tm_err",
        "pooled_residue_rho_local_epi_vs_lddt_err",
        "auroc_tm50", "local_nll", "local_pi95_coverage",
        "collinearity_across_protein_global",
        "collinearity_pooled_residue",
    ]
    for name in ENSEMBLE_SCORE_COLUMNS:
        for suffix in ("median", "q25", "q75", "mean"):
            fieldnames.append(f"{name}_{suffix}")
    out_rows: list[dict[str, Any]] = []
    for key, _label, _has_truth in RUNGS:
        profile = profiles.get(key)
        if profile is None:
            continue
        row: dict[str, Any] = {
            "rung": key,
            "label": profile.get("label"),
            "run_dir": profile.get("run_dir"),
            "n": profile.get("n"),
            "median_length": profile.get("median_length"),
        }
        accuracy = profile.get("accuracy") or {}
        for field in ("tm_mean", "tm_ens_medoid", "lddt_ca_hard_mean"):
            row[field] = accuracy.get(field)
        cal = profile.get("error_calibration") or {}
        row["across_protein_rho_epi_vs_tm_err"] = cal.get(
            "across_protein_rho_epi_vs_tm_err")
        row["pooled_residue_rho_local_epi_vs_lddt_err"] = cal.get(
            "pooled_residue_rho_local_epi_vs_lddt_err")
        row["auroc_tm50"] = cal.get("auroc_tm50")
        row["local_nll"] = cal.get("local_nll")
        row["local_pi95_coverage"] = cal.get("local_pi95_coverage")
        coll = profile.get("collinearity") or {}
        row["collinearity_across_protein_global"] = coll.get(
            "across_protein_global")
        row["collinearity_pooled_residue"] = coll.get("pooled_residue")
        unc = profile.get("uncertainty") or {}
        for name in ENSEMBLE_SCORE_COLUMNS:
            block = unc.get(name) or {}
            row[f"{name}_median"] = block.get("median")
            row[f"{name}_q25"] = (block.get("iqr") or [None, None])[0]
            row[f"{name}_q75"] = (block.get("iqr") or [None, None])[1]
            row[f"{name}_mean"] = block.get("mean")
        out_rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)


# ---------------------------------------------------------------------------
# Run orchestrator
# ---------------------------------------------------------------------------


def _run_ready(
    run_dir: Path,
    *,
    need_calibration: bool,
    expected_n: int | None,
    M: int,
    K: int,
    tau: float,
) -> bool:
    ens_path = Path(run_dir) / "ensemble_summary.json"
    if not ens_path.is_file():
        return False
    try:
        ens = _read_json(ens_path)
    except (OSError, json.JSONDecodeError):
        return False
    if int(ens.get("M", -1)) != int(M):
        return False
    if int(ens.get("K", -1)) != int(K):
        return False
    if not math.isclose(_flt(ens.get("tau"), -99.0), float(tau),
                        abs_tol=1e-9):
        return False
    if expected_n is not None and int(ens.get("N", -1)) != int(expected_n):
        return False
    if need_calibration and not (
        Path(run_dir) / "calibration_report" / "calibration_summary.json"
    ).is_file():
        return False
    return True


def _sumo_tau_ready(tau_dir: Path, M: int) -> bool:
    for idx in range(M):
        if not (Path(tau_dir) / f"model_{idx:02d}" /
                "samples.npz").is_file():
            return False
    return True


def run_shift_ladder(
    *,
    manifest: Path | str,
    out_root: Path | str,
    valid_ref: Path | str | None = None,
    parsed_dir: Path | str | None = None,
    esm_cache_dir: Path | str | None = None,
    stages: Sequence[str] = ("id", "denovo", "shuffled", "sumo"),
    force: bool = False,
    plots: int = 0,
    plotly_js: str = "directory",
    build_report: bool = True,
    num_samples: int = LADDER_K,
    steps: int = LADDER_STEPS,
    tau: float = LADDER_TAU,
    eta: float = LADDER_ETA,
    seed: int = LADDER_SEED,
    id_size: int = ID_SUBSET_SIZE,
    denovo_n: int = DENOVO_TARGET_N,
    shuffled_n: int = SHUFFLED_N,
    tau_values: Sequence[float] = SUMO1_TAUS,
    n_boot: int = LADDER_N_BOOT,
) -> dict[str, Any]:
    """Resumable ``run`` mode: build rungs, evaluate, then report."""
    from .cache import DedupESMCacheReader, cache_pool_name, sequence_checksum
    from .config import load_config
    from .ensemble import resolve_manifest_checkpoints

    manifest = Path(manifest)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    checkpoints, snapshot, _config_hash = resolve_manifest_checkpoints(
        manifest)
    cfg = load_config(str(snapshot))
    parsed_root = Path(parsed_dir or cfg.data.parsed_dir)
    esm_root = Path(esm_cache_dir or cfg.cache.dir)
    if valid_ref is None:
        valid_ref = manifest.parent / "tau_sweep_valid_k25" / "sde_tau1.0"
    valid_ref = Path(valid_ref)
    selected_stages = [str(s) for s in stages]
    M = len(checkpoints)
    if int(num_samples) != LADDER_K or int(steps) != LADDER_STEPS:
        pass
    statuses: dict[str, Any] = {}
    train_meta: dict[str, Any] | None = None
    valid_meta: dict[str, Any] | None = None
    if "id" in selected_stages or "denovo" in selected_stages or (
        "sumo" in selected_stages
    ):
        train_meta = _load_parsed_meta(parsed_root, "train")
        valid_meta = _load_parsed_meta(parsed_root, "valid")

    # ---- Rung 1: ID train subset -------------------------------------
    if "id" in selected_stages:
        assert train_meta is not None and valid_meta is not None
        run_dir = out_root / "id_train_174"
        if not force and _run_ready(
            run_dir, need_calibration=True, expected_n=id_size,
            M=M, K=int(num_samples), tau=float(tau),
        ):
            statuses["id"] = "reused"
            print("[SHIFT:run] REUSE id_train_174")
        else:
            specs = _prepare_id_subset(
                cfg=cfg, parsed_dir=parsed_root, esm_cache_dir=esm_root,
                out_root=out_root, train_meta=train_meta,
                valid_meta=valid_meta, seed=int(seed), force=force)
            if len(specs) != int(id_size):
                raise RuntimeError(
                    f"ID subset has {len(specs)} chains, expected "
                    f"{id_size}")
            train_pool = cache_pool_name(cfg, "train")
            reader = DedupESMCacheReader(
                str(esm_root), train_pool, drop_pages=False)
            archives = evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=specs,
                esm_reader=reader, out_dir=run_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(tau), eta=float(eta), steps=int(steps),
                seed=int(seed), split="id_train")
            run_ensemble_analysis(
                run_dir, archives, manifest=manifest, split="id_train",
                plots=int(plots), plotly_js=plotly_js)
            run_calibration(
                run_dir, manifest=manifest, n_boot=int(n_boot),
                seed=int(seed), plotly_js=plotly_js)
            statuses["id"] = "ran"

    # ---- Rung 3: post-2023 de novo cohort ----------------------------
    if "denovo" in selected_stages:
        assert train_meta is not None and valid_meta is not None
        run_dir = out_root / "denovo_far_ood"
        manifest_doc = _construct_denovo_cohort(
            out_root=out_root, parsed_dir=parsed_root, cfg=cfg,
            target_n=int(denovo_n), force=force)
        n_denovo = int(manifest_doc.get("n") or 0)
        if not force and _run_ready(
            run_dir, need_calibration=True, expected_n=n_denovo,
            M=M, K=int(num_samples), tau=float(tau),
        ):
            statuses["denovo"] = "reused"
            print("[SHIFT:run] REUSE denovo_far_ood")
        else:
            records = list(manifest_doc.get("records") or [])
            seqs = [str(r["sequence"]) for r in records]
            cache_pool = "denovo_mono_L30-128_mf0.1"
            cache_dir = out_root / "denovo_esm_cache"
            embed_sequences_to_cache(
                seqs, cache_dir, cache_pool, cfg=cfg, overwrite=force)
            reader = DedupESMCacheReader(
                str(cache_dir), cache_pool, drop_pages=False)
            specs = [
                _spec_from_parsed_npz(out_root / str(r["parsed_path"]))
                for r in records
            ]
            missing = [
                s.protein_id for s in specs
                if sequence_checksum(s.seq) not in reader
            ]
            if missing:
                raise RuntimeError(
                    f"Missing de novo embeddings for {missing[:3]}")
            archives = evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=specs,
                esm_reader=reader, out_dir=run_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(tau), eta=float(eta), steps=int(steps),
                seed=int(seed), split="denovo")
            run_ensemble_analysis(
                run_dir, archives, manifest=manifest, split="denovo",
                plots=int(plots), plotly_js=plotly_js)
            run_calibration(
                run_dir, manifest=manifest, n_boot=int(n_boot),
                seed=int(seed), plotly_js=plotly_js)
            statuses["denovo"] = "ran"

    # ---- Rung 4: shuffled control ------------------------------------
    if "shuffled" in selected_stages:
        assert valid_meta is not None
        run_dir = out_root / "shuffled_controls"
        manifest_path = out_root / "shuffled_50.json"
        if force or not manifest_path.is_file():
            valid_records = [
                r for r in valid_meta["records"]
                if _record_passes_monomer_filter(r)
            ]
            controls = build_shuffled_controls(
                valid_records, n=int(shuffled_n), seed=int(seed))
            _write_json(manifest_path, {
                "format": "foldit-shift-shuffled-v1",
                "created_at": _utcnow(),
                "seed": int(seed),
                "n": len(controls),
                "max_identity_to_original": float(max(
                    c["identity_to_original"] for c in controls)),
                "records": controls,
            })
        else:
            controls = list(
                _read_json(manifest_path).get("records") or [])
        if not force and _run_ready(
            run_dir, need_calibration=False,
            expected_n=len(controls), M=M, K=int(num_samples),
            tau=float(tau),
        ):
            statuses["shuffled"] = "reused"
            print("[SHIFT:run] REUSE shuffled_controls")
        else:
            seqs = [str(c["shuffled_seq"]) for c in controls]
            cache_pool = "shuffled_mono_L30-128_mf0.1"
            cache_dir = out_root / "shuffled_esm_cache"
            embed_sequences_to_cache(
                seqs, cache_dir, cache_pool, cfg=cfg, overwrite=force)
            reader = DedupESMCacheReader(
                str(cache_dir), cache_pool, drop_pages=False)
            specs: list[ProteinSpec] = []
            for c in controls:
                length = int(c["length"])
                specs.append(ProteinSpec(
                    protein_id=str(c["id"]),
                    chain=str(c.get("chain", "")),
                    seq=str(c["shuffled_seq"]),
                    coords=np.zeros((length, 3), dtype=np.float32),
                    mask=np.ones(length, dtype=np.float32),
                    has_truth=False,
                ))
            missing = [
                s.protein_id for s in specs
                if sequence_checksum(s.seq) not in reader
            ]
            if missing:
                raise RuntimeError(
                    f"Missing shuffled embeddings for {missing[:3]}")
            archives = evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=specs,
                esm_reader=reader, out_dir=run_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(tau), eta=float(eta), steps=int(steps),
                seed=int(seed), split="shuffled")
            run_ensemble_analysis(
                run_dir, archives, manifest=manifest, split="shuffled",
                plots=int(plots), plotly_js=plotly_js)
            statuses["shuffled"] = "ran"

    # ---- SUMO-1 flexibility case study -------------------------------
    if "sumo" in selected_stages:
        assert train_meta is not None and valid_meta is not None
        sumo_manifest = _prepare_sumo_nmr(
            out_root=out_root, parsed_dir=parsed_root, cfg=cfg,
            force=force)
        seq = str(sumo_manifest["sequence"])
        cache_pool = "sumo1_mono_L30-128_mf0.1"
        cache_dir = out_root / "sumo1_nmr" / "esm_cache"
        embed_sequences_to_cache(
            [seq], cache_dir, cache_pool, cfg=cfg, overwrite=force)
        reader = DedupESMCacheReader(
            str(cache_dir), cache_pool, drop_pages=False)
        with np.load(
            out_root / "sumo1_nmr" / "nmr_models.npz",
            allow_pickle=False,
        ) as data:
            nmr_models = np.asarray(data["models"], dtype=np.float32)
            medoid_idx = int(
                np.asarray(data["nmr_medoid_index"]).reshape(-1)[0])
        gt = nmr_models[medoid_idx]
        spec = ProteinSpec(
            protein_id=SUMO1_PDB_ID,
            chain=SUMO1_CHAIN,
            seq=seq,
            coords=np.asarray(gt, dtype=np.float32),
            mask=np.ones(int(gt.shape[0]), dtype=np.float32),
            has_truth=True,
        )
        sumo_status: dict[str, str] = {}
        for t_val in tau_values:
            tau_dir = (
                out_root / "sumo1_nmr" / f"tau_{float(t_val):g}")
            if not force and _sumo_tau_ready(tau_dir, M):
                sumo_status[f"{float(t_val):g}"] = "reused"
                print(
                    f"[SHIFT:run] REUSE sumo1 tau={float(t_val):g}")
                continue
            evaluate_proteins(
                cfg=cfg, checkpoints=checkpoints, specs=[spec],
                esm_reader=reader, out_dir=tau_dir,
                num_samples=int(num_samples), sampler="sde",
                tau=float(t_val), eta=float(eta), steps=int(steps),
                seed=int(seed), split=f"sumo1_tau{float(t_val):g}")
            sumo_status[f"{float(t_val):g}"] = "ran"
        analyze_sumo(out_root, tau_values=tau_values)
        statuses["sumo"] = sumo_status

    run_manifest = {
        "format": "foldit-shift-ladder-run-manifest-v1",
        "created_at": _utcnow(),
        "finished_at": _utcnow(),
        "manifest": str(manifest),
        "out_root": str(out_root),
        "valid_ref": str(valid_ref),
        "parsed_dir": str(parsed_root),
        "esm_cache_dir": str(esm_root),
        "params": {
            "M": M, "K": int(num_samples), "steps": int(steps),
            "sampler": "sde", "tau": float(tau), "eta": float(eta),
            "seed": int(seed), "cutoff": LADDER_CUTOFF,
            "id_size": int(id_size), "denovo_n": int(denovo_n),
            "shuffled_n": int(shuffled_n),
            "sumo1_taus": [float(t) for t in tau_values],
        },
        "stages": statuses,
    }
    _write_json(out_root / "shift_manifest.json", run_manifest)
    summary: dict[str, Any] = {}
    if build_report:
        summary = build_shift_ladder_report(
            out_root=out_root, valid_ref=valid_ref,
            n_boot=int(n_boot), seed=int(seed))
    return summary if summary else run_manifest


def build_shift_ladder_report(
    *,
    out_root: Path | str,
    valid_ref: Path | str | None = None,
    n_boot: int = LADDER_N_BOOT,
    seed: int = LADDER_SEED,
) -> dict[str, Any]:
    """``report`` mode: regenerate summary artifacts and SUMO 3D page."""
    out_root = Path(out_root)
    if valid_ref is None:
        valid_ref = (
            out_root.parent / "tau_sweep_valid_k25" / "sde_tau1.0")
    if (out_root / "sumo1_nmr" / "nmr_models.npz").is_file():
        analyze_sumo(out_root)
    else:
        print(
            "[SHIFT:report] warning: SUMO-1 NMR models missing; skipping "
            "sumo1_flexibility.json and sumo1_3d.html")
    summary = summarize_shift_ladder(
        out_root=out_root, valid_ref=Path(valid_ref),
        n_boot=int(n_boot), seed=int(seed))
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run", help="Build rungs, run evaluations, then report")
    run_p.add_argument("--manifest", type=Path, required=True)
    run_p.add_argument("--out-root", type=Path, required=True)
    run_p.add_argument("--valid-ref", type=Path, default=None)
    run_p.add_argument("--parsed-dir", type=Path, default=None)
    run_p.add_argument("--esm-cache-dir", type=Path, default=None)
    run_p.add_argument(
        "--stages", nargs="+",
        default=["id", "denovo", "shuffled", "sumo"],
        choices=["id", "denovo", "shuffled", "sumo"])
    run_p.add_argument("--force", action="store_true")
    run_p.add_argument("--plots", type=int, default=0)
    run_p.add_argument(
        "--plotly-js", default="directory",
        choices=["directory", "cdn", "inline"])
    run_p.add_argument(
        "--no-report", action="store_true", default=False)
    run_p.add_argument("--num-samples", type=int, default=LADDER_K)
    run_p.add_argument("--steps", type=int, default=LADDER_STEPS)
    run_p.add_argument("--tau", type=float, default=LADDER_TAU)
    run_p.add_argument("--eta", type=float, default=LADDER_ETA)
    run_p.add_argument("--seed", type=int, default=LADDER_SEED)
    run_p.add_argument("--id-size", type=int, default=ID_SUBSET_SIZE)
    run_p.add_argument("--denovo-n", type=int, default=DENOVO_TARGET_N)
    run_p.add_argument("--shuffled-n", type=int, default=SHUFFLED_N)
    run_p.add_argument(
        "--sumo-taus", type=float, nargs="+",
        default=list(SUMO1_TAUS))
    run_p.add_argument("--n-boot", type=int, default=LADDER_N_BOOT)

    rep_p = sub.add_parser(
        "report", help="Regenerate summary artifacts on CPU")
    rep_p.add_argument("--out-root", type=Path, required=True)
    rep_p.add_argument("--valid-ref", type=Path, default=None)
    rep_p.add_argument("--n-boot", type=int, default=LADDER_N_BOOT)
    rep_p.add_argument("--seed", type=int, default=LADDER_SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "run":
        run_shift_ladder(
            manifest=args.manifest,
            out_root=args.out_root,
            valid_ref=args.valid_ref,
            parsed_dir=args.parsed_dir,
            esm_cache_dir=args.esm_cache_dir,
            stages=args.stages,
            force=args.force,
            plots=args.plots,
            plotly_js=args.plotly_js,
            build_report=not args.no_report,
            num_samples=args.num_samples,
            steps=args.steps,
            tau=args.tau,
            eta=args.eta,
            seed=args.seed,
            id_size=args.id_size,
            denovo_n=args.denovo_n,
            shuffled_n=args.shuffled_n,
            tau_values=args.sumo_taus,
            n_boot=args.n_boot,
        )
    elif args.command == "report":
        summary = build_shift_ladder_report(
            out_root=args.out_root,
            valid_ref=args.valid_ref,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        print(
            f"[SHIFT:report] wrote summary for "
            f"{len(summary.get('rungs') or {})} rungs to {args.out_root}")


if __name__ == "__main__":
    main()
