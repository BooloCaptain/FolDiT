"""Bioinformatics, cohort construction, and NMR helpers for the shift ladder.

This module belongs to the compute layer. It builds the ID, de novo, shuffled,
and SUMO-1 inputs from local sidecars or RCSB, with no study-report or HTML
dependencies.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import shutil
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .uncertainty import decompose_uncertainty
from .utils import read_json as _read_json
from .utils import utcnow as _utcnow
from .utils import write_json as _write_json

DEFAULT_SEED = 42
DEFAULT_CUTOFF = 15.0

ID_SUBSET_SIZE = 134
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

_AA_CODE_LUT = np.zeros(256, dtype=np.uint32)
for _idx, _char in enumerate(STANDARD_AA.encode("ascii"), start=1):
    _AA_CODE_LUT[_char] = _idx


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

def record_passes_monomer_filter(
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
    seed: int = DEFAULT_SEED,
    exclude_ids: set[tuple[str, str]] | None = None,
    is_present: Callable[[Mapping[str, Any]], bool] | None = None,
    total: int | None = None,
) -> list[dict[str, Any]]:
    """Sample train monomers matching the valid length distribution."""
    exclude: set[tuple[str, str]] = set(exclude_ids or ())
    valid = [dict(r) for r in valid_records
             if record_passes_monomer_filter(r)]
    target = len(valid) if total is None else int(total)
    if target <= 0:
        return []
    for rec in valid:
        exclude.add((str(rec["file"]), str(rec.get("chain", ""))))
    by_length: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in train_records:
        if not record_passes_monomer_filter(rec):
            continue
        key = (str(rec["file"]), str(rec.get("chain", "")))
        if key in exclude:
            continue
        if is_present is not None and not is_present(rec):
            continue
        by_length[int(rec["length"])].append(rec)
    valid_counts = Counter(int(r["length"]) for r in valid)
    if target == len(valid):
        wanted = valid_counts
    else:
        quotas = allocate_quotas(valid_counts, target)
        wanted = Counter({
            int(k): int(v) for k, v in quotas.items() if int(v) > 0
        })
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
            if record_passes_monomer_filter(r)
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
    if len(selected) != target:
        raise ValueError(
            f"Stratified subset produced {len(selected)} records, "
            f"expected {target}")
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
    seed: int = DEFAULT_SEED,
    max_identity: float = SHUFFLE_IDENTITY_MAX,
) -> list[dict[str, Any]]:
    """Length-stratified valid sequences with composition-preserving shuffles."""
    records = [
        dict(r) for r in valid_records if record_passes_monomer_filter(r)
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

def nmr_local_variance(
    models: np.ndarray,
    cutoff: float = DEFAULT_CUTOFF,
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


@dataclass
class ProteinSpec:
    """One chain to evaluate with the ensemble checkpoints."""

    protein_id: str
    chain: str
    seq: str
    coords: np.ndarray
    mask: np.ndarray
    has_truth: bool
    segment_ids: np.ndarray | None = None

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

def import_frozen_cohorts(
    source: Path | str,
    out_root: Path | str,
    *,
    id_size: int,
    stages: Sequence[str],
) -> None:
    source = Path(source)
    out_root = Path(out_root)
    if not source.is_dir():
        raise FileNotFoundError(f"Frozen cohort directory not found: {source}")
    if source.resolve() == out_root.resolve():
        return

    def _copy(src: Path, dst: Path) -> None:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    if "denovo" in stages:
        manifest = source / "denovo_manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"Missing frozen de novo manifest: {manifest}")
        _copy(manifest, out_root / "denovo_manifest.json")
        _copy(
            source / "denovo_candidates.json",
            out_root / "denovo_candidates.json")
        for sub in ("denovo_parsed", "denovo_pdbs"):
            src_dir = source / sub
            if not src_dir.is_dir():
                continue
            dst_dir = out_root / sub
            dst_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(src_dir.iterdir()):
                if item.is_file():
                    shutil.copy2(item, dst_dir / item.name)
    if "shuffled" in stages:
        _copy(
            source / "shuffled_50.json", out_root / "shuffled_50.json")
    if "sumo" in stages:
        src_sumo = source / "sumo1_nmr"
        if not (src_sumo / "nmr_models.npz").is_file() or not (
            src_sumo / "sumo1_manifest.json"
        ).is_file():
            raise FileNotFoundError(
                f"Missing frozen SUMO-1 inputs under {src_sumo}")
        for name in (
            "1a5r.cif.gz", "sumo1_manifest.json", "nmr_models.npz",
        ):
            _copy(src_sumo / name, out_root / "sumo1_nmr" / name)
    # Only reuse the ID subset when the archived file matches the requested
    # ``id_size``; otherwise let ``prepare_id_subset`` freshly sample a
    # deduplicated subset under ``out_root``.
    id_source = source / id_subset_filename(id_size)
    if id_source.is_file():
        _copy(id_source, out_root / id_subset_filename(id_size))

def prepare_id_subset(
    *,
    cfg: Any,
    parsed_dir: Path,
    esm_cache_dir: Path,
    out_root: Path,
    train_meta: Mapping[str, Any],
    valid_meta: Mapping[str, Any],
    seed: int,
    force: bool,
    id_size: int = ID_SUBSET_SIZE,
) -> list[ProteinSpec]:
    from .cache import DedupESMCacheReader, cache_pool_name, sequence_checksum
    from .data import deduplicate_records_by_sequence

    del force  # deterministic rebuild unless the caller forces evaluation
    train_records = train_meta["records"]
    valid_candidates = [
        r for r in valid_meta["records"]
        if record_passes_monomer_filter(r)
    ]
    valid_records = deduplicate_records_by_sequence(
        valid_candidates, parsed_dir, split="valid")
    id_size = int(id_size)
    if id_size > len(valid_records):
        raise ValueError(
            f"id_size {id_size} exceeds {len(valid_records)} unique "
            f"valid sequences")
    train_pool = cache_pool_name(cfg, "train")
    reader = DedupESMCacheReader(
        str(esm_cache_dir), train_pool, drop_pages=False)

    def _present(rec: Mapping[str, Any]) -> bool:
        return sequence_checksum(str(rec["seq"])) in reader

    valid_seqs = {str(r["seq"]) for r in valid_records}
    train_candidates = [
        r for r in train_records
        if record_passes_monomer_filter(r)
        and _present(r)
        and str(r["seq"]) not in valid_seqs
    ]
    train_unique = deduplicate_records_by_sequence(
        train_candidates, parsed_dir, split="train")
    selected = stratified_train_subset(
        train_unique,
        valid_records,
        seed=seed,
        is_present=_present,
        total=id_size,
    )
    if len({str(r["seq"]) for r in selected}) != len(selected):
        raise ValueError("ID subset contains duplicate sequences")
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
    if id_size == len(valid_records) and valid_len != sel_len:
        raise ValueError("ID subset length distribution does not match valid")
    if len(selected) != id_size:
        raise ValueError(
            f"ID subset has {len(selected)} records, expected {id_size}")
    manifest = {
        "format": "foldit-shift-id-subset-v1",
        "created_at": _utcnow(),
        "seed": int(seed),
        "n": len(selected),
        "deduplication": "exact_sequence_medoid_v1",
        "n_valid_unique": len(valid_records),
        "n_train_unique": len(train_unique),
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
    manifest["id_size"] = id_size
    _write_json(out_root / id_subset_filename(id_size), manifest)
    print(
        f"[SHIFT:ID] selected {len(selected)} train monomers matching "
        f"valid length distribution")
    return [
        _spec_from_sidecar_record(cfg, parsed_dir, "train", rec)
        for rec in selected
    ]

def construct_denovo_cohort(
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
                "(deduplicated valid eval monomers)"),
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

def prepare_sumo_nmr(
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

def id_subset_filename(id_size: int) -> str:
    """Return the frozen ID-subset manifest filename for ``id_size``."""
    return f"id_subset_{int(id_size)}.json"


def denovo_specs(
    out_root: Path | str,
    records: Sequence[Mapping[str, Any]],
) -> list[ProteinSpec]:
    """Load de novo parsed NPZ records into evaluation protein specs."""
    root = Path(out_root)
    return [
        _spec_from_parsed_npz(root / str(record["parsed_path"]))
        for record in records
    ]
