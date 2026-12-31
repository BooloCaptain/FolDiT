"""ProteinFlow sidecar dataset, collate, sampler, and data loaders."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .cache import DedupESMCacheReader, sequence_checksum
from .config import is_eval_split, resolve_split_filters
from .embedders import DEFAULT_EMBED_DIM
from .metrics import kabsch_align, rmsd_after_alignment

BOND_MIN, BOND_MAX = 2.0, 4.5


def _record_key(record: Mapping[str, Any]) -> tuple[str, str]:
    """Lexicographic ``(protein_id, chain)`` key for a sidecar record."""
    protein_id = ""
    for field in ("file", "protein_id", "id"):
        value = record.get(field)
        if value is not None:
            protein_id = str(value)
            break
    return protein_id, str(record.get("chain", ""))


def _record_missing_frac(record: Mapping[str, Any]) -> float:
    try:
        return float(record.get("missing_frac", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _load_ca_and_finite_mask(
    coords_mmap: np.ndarray,
    mask_mmap: np.ndarray,
    record: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    offset = int(record["offset"])
    length = int(record["length"])
    ca = np.asarray(
        coords_mmap[offset * 3: (offset + length) * 3],
        dtype=np.float32,
    ).reshape(length, 3)
    raw_mask = np.asarray(mask_mmap[offset: offset + length], dtype=np.uint8)
    finite = np.isfinite(ca).all(axis=-1)
    return ca, (raw_mask > 0) & finite


def _pairwise_rmsd(
    coords_a: np.ndarray,
    mask_a: np.ndarray,
    coords_b: np.ndarray,
    mask_b: np.ndarray,
) -> float:
    """Proper-rotation Kabsch C-alpha RMSD on the shared finite mask."""
    shared = mask_a & mask_b
    if int(shared.sum()) < 3:
        return float("inf")
    reference = coords_a[shared]
    aligned = kabsch_align(reference, coords_b[shared])
    return float(rmsd_after_alignment(aligned, reference))


def deduplicate_records_by_sequence(
    records: Sequence[Mapping[str, Any]],
    parsed_dir: Path | str,
    *,
    split: str = "valid",
    tie_tol: float = 1e-9,
) -> list[dict[str, Any]]:
    """Keep one deterministic representative per exact amino-acid sequence.

    * ``n == 1``: keep the singleton.
    * ``n == 2``: lowest ``missing_frac``, breaking ties by the
      lexicographically first ``(protein_id, chain)``.
    * ``n >= 3``: geometric medoid minimising the mean pairwise Kabsch
      C-alpha RMSD over the shared finite mask (``mask_i & mask_j``);
      ties within ``tie_tol`` break by lowest ``missing_frac``, then
      lexicographic ``(protein_id, chain)``.

    Retained representatives preserve the original input order (for filtered
    sidecar records this is sidecar order).
    """
    groups: dict[str, list[int]] = {}
    for pos, record in enumerate(records):
        groups.setdefault(str(record["seq"]), []).append(pos)
    if not groups:
        return []
    needs_geometry = any(
        len(members) >= 3 for members in groups.values())
    coords_mmap = mask_mmap = None
    if needs_geometry:
        root = Path(parsed_dir)
        coords_mmap = np.memmap(
            root / f"{split}_coords.bin", dtype=np.float32, mode="r")
        mask_mmap = np.memmap(
            root / f"{split}_mask.bin", dtype=np.uint8, mode="r")
    selected_positions: list[int] = []
    for members in groups.values():
        if len(members) == 1:
            selected_positions.append(members[0])
            continue
        if len(members) == 2:
            selected_positions.append(min(
                members,
                key=lambda pos: (
                    _record_missing_frac(records[pos]),
                    _record_key(records[pos]),
                ),
            ))
            continue
        coords: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for pos in members:
            ca, mask = _load_ca_and_finite_mask(
                coords_mmap, mask_mmap, records[pos])
            coords.append(ca)
            masks.append(mask)
        count = len(members)
        dist = np.zeros((count, count), dtype=np.float64)
        for i in range(count):
            for j in range(i + 1, count):
                value = _pairwise_rmsd(
                    coords[i], masks[i], coords[j], masks[j])
                dist[i, j] = dist[j, i] = value
        mean = dist.sum(axis=1) / max(count - 1, 1)
        finite = np.isfinite(mean)
        if bool(finite.any()):
            best = float(mean[finite].min())
            tied = [
                i for i in range(count)
                if np.isfinite(mean[i]) and mean[i] <= best + tie_tol
            ]
        else:
            tied = list(range(count))
        best_idx = min(
            tied,
            key=lambda idx: (
                _record_missing_frac(records[members[idx]]),
                _record_key(records[members[idx]]),
            ),
        )
        selected_positions.append(members[best_idx])
    selected_positions.sort()
    return [dict(records[pos]) for pos in selected_positions]


def compute_masks_and_segments(coords: np.ndarray, raw_mask: np.ndarray,
                               bond_min: float = BOND_MIN,
                               bond_max: float = BOND_MAX):
    """Return (mask_1d [L], segment_ids [L]) with breaks at gaps/bad bonds."""
    L = coords.shape[0]
    finite = np.isfinite(coords).all(axis=-1).astype(np.float32)
    mask_1d = raw_mask.astype(np.float32) * finite
    if L > 1:
        d = np.linalg.norm(coords[1:] - coords[:-1], axis=-1)
        bad_bond = (~np.isfinite(d)) | (d > bond_max) | (d < bond_min)
    else:
        bad_bond = np.zeros(0, dtype=bool)
    break_flags = np.zeros(L, dtype=np.int64)
    if L > 1:
        cur = (mask_1d[1:] == 0) | (mask_1d[:-1] == 0) | bad_bond
        break_flags[1:] = cur.astype(np.int64)
    return mask_1d, np.cumsum(break_flags).astype(np.int64)


class ProteinFlowMonomerDataset(Dataset):
    """Sidecar-backed dataset of C-alpha chains."""

    def __init__(self, cfg, split: str, cache_reader=None,
                 deterministic_crops: bool = False,
                 deduplicate: Optional[bool] = None):
        self.cfg = cfg
        self.split = split
        d = cfg.data
        filters = resolve_split_filters(cfg, split)
        min_len, max_len = filters["min_len"], filters["max_len"]
        monomers_only = filters["monomers_only"]
        if deduplicate is None:
            deduplicate = bool(filters.get(
                "deduplicate_sequences", is_eval_split(cfg, split)))
        self.deduplicate = bool(deduplicate)
        crop_len = int(d.crop_len) if getattr(d, "crop_len", None) else 0
        if is_eval_split(cfg, split) and d.val_crop_len is not None:
            crop_len = int(d.val_crop_len) or 0
        self.min_len, self.max_len = min_len, max_len
        self.max_missing_frac = filters["max_missing_frac"]
        self.monomers_only = monomers_only
        self.cache = cache_reader
        self.crop_len = crop_len
        self.deterministic_crops = bool(deterministic_crops)

        parsed_dir = Path(d.parsed_dir)
        meta_path = parsed_dir / f"{split}_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing parsed sidecar {meta_path}. Run "
                f"`python -m foldit.prepare_data --config <config>` (or no "
                f"arguments to use the default config).")
        with open(meta_path) as fh:
            meta = json.load(fh)
        if meta.get("format") != "mini-simplefold-parsed-sidecar-v1":
            raise ValueError(f"Unexpected sidecar format in {meta_path}")
        records = meta["records"]
        keep = []
        for i, r in enumerate(records):
            if not r["finite"]:
                continue
            if not (self.min_len <= r["length"] <= self.max_len):
                continue
            if r["missing_frac"] > self.max_missing_frac:
                continue
            if r["offset"] is None:
                continue
            if self.monomers_only and r["n_chains_biounit"] != 1:
                continue
            keep.append(i)
        self.records = [records[i] for i in keep]
        self._coords_mmap = np.memmap(parsed_dir / f"{split}_coords.bin",
                                      dtype=np.float32, mode="r")
        self._mask_mmap = np.memmap(parsed_dir / f"{split}_mask.bin",
                                    dtype=np.uint8, mode="r")
        if self.deduplicate:
            before = len(self.records)
            self.records = deduplicate_records_by_sequence(
                self.records, parsed_dir, split=split)
            print(f"[DATA] {split.upper()}: exact-sequence medoid dedup "
                  f"{before} -> {len(self.records)} chains.")
        print(f"[DATA] {split.upper()}: {len(self.records)}/{len(records)} "
              f"chains kept (monomers_only={monomers_only}, "
              f"{self.min_len} <= L <= {self.max_len}, "
              f"deduplicate={self.deduplicate}).")

    def __len__(self) -> int:
        return len(self.records)

    def get_length(self, idx: int) -> int:
        return int(self.records[idx]["length"])

    def sequence(self, idx: int) -> str:
        return str(self.records[idx]["seq"])

    def _slice(self, idx: int):
        r = self.records[idx]
        off, L = int(r["offset"]), int(r["length"])
        ca = np.array(self._coords_mmap[off * 3: (off + L) * 3],
                      copy=True).reshape(L, 3)
        msk = np.array(self._mask_mmap[off: off + L], copy=True)
        return ca, msk

    def _crop_start(self, idx: int, mask_1d: np.ndarray, crop_len: int) -> int:
        L = len(mask_1d)
        cum = np.concatenate([[0.0], np.cumsum(mask_1d)])
        starts = np.arange(L - crop_len + 1)
        cov = cum[starts + crop_len] - cum[starts]
        ok = (1.0 - cov / crop_len) <= self.max_missing_frac
        rng = np.random.RandomState(int(idx)) if self.deterministic_crops \
            else np.random
        if ok.any():
            return int(rng.choice(np.flatnonzero(ok)))
        return int(starts[np.argmax(cov)])

    def __getitem__(self, idx: int) -> Dict:
        ca, msk = self._slice(idx)
        mask_1d, segment_ids = compute_masks_and_segments(
            ca, msk, self.cfg.data.min_bond_len, self.cfg.data.max_bond_len)
        sel = None
        if self.crop_len and ca.shape[0] > self.crop_len:
            start = self._crop_start(idx, mask_1d, self.crop_len)
            ca = ca[start: start + self.crop_len]
            mask_1d = mask_1d[start: start + self.crop_len]
            segment_ids = segment_ids[start: start + self.crop_len]
            sel = np.arange(start, start + self.crop_len, dtype=np.int64)
        ca = np.where(np.isfinite(ca), ca, 0.0).astype(np.float32)
        if sel is None:
            sel = np.arange(ca.shape[0], dtype=np.int64)
        item = {"coords": ca, "mask_1d": mask_1d,
                "segment_ids": segment_ids.astype(np.int64),
                "length": int(ca.shape[0])}
        if self.cache is not None:
            sha = sequence_checksum(self.sequence(idx))
            item["esm_emb"] = np.array(self.cache.rows(sha)[sel], copy=True)
        return item


def collate_fn(batch: List[Dict], pad_multiple: int = 32,
               pad_to_len: Optional[int] = None) -> Dict:
    B = len(batch)
    lengths = [item["coords"].shape[0] for item in batch]
    if pad_to_len is not None:
        L_max = ((int(pad_to_len) + pad_multiple - 1) // pad_multiple) \
            * pad_multiple
        L_max = max(L_max, max(lengths))
    else:
        L_max = ((max(lengths) + pad_multiple - 1) // pad_multiple) \
            * pad_multiple
    coords = torch.zeros((B, L_max, 3), dtype=torch.float32)
    mask_1d = torch.zeros((B, L_max), dtype=torch.float32)
    segment_ids = torch.zeros((B, L_max), dtype=torch.long)
    has_emb = any("esm_emb" in item for item in batch)
    esm_dim = next((item["esm_emb"].shape[1] for item in batch
                    if "esm_emb" in item), DEFAULT_EMBED_DIM)
    esm_emb = torch.zeros((B, L_max, esm_dim), dtype=torch.uint16)
    for i, item in enumerate(batch):
        L = lengths[i]
        coords[i, :L] = torch.from_numpy(item["coords"]).float()
        mask_1d[i, :L] = torch.from_numpy(item["mask_1d"]).float()
        segment_ids[i, :L] = torch.from_numpy(item["segment_ids"]).long()
        if has_emb and "esm_emb" in item:
            esm_emb[i, :L] = torch.from_numpy(np.array(item["esm_emb"],
                                                       copy=True))
    coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    out = {"coords": coords, "mask_1d": mask_1d, "segment_ids": segment_ids,
           "lengths": lengths}
    if has_emb:
        out["esm_emb"] = esm_emb
    return out


class ClusterBalancedSampler(Sampler):
    """Uniform over clusters, then uniform within each cluster."""

    def __init__(self, dataset: ProteinFlowMonomerDataset, seed: int = 42):
        clusters: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(dataset.records):
            clusters[str(r["cluster"])].append(i)
        self._members = list(clusters.values())
        self.n_clusters = len(self._members)
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self) -> Iterator[int]:
        # Mix seed and epoch so epoch k of one seed cannot collide with
        # epoch 0 of a nearby seed (e.g. seeds 42 and 43).
        rng = np.random.RandomState([self.seed, self._epoch])
        self._epoch += 1
        for c in rng.permutation(self.n_clusters):
            members = self._members[c]
            yield members[rng.randint(len(members))]

    def __len__(self) -> int:
        return self.n_clusters


def build_train_loader(dataset, cfg, collate_with=None) -> DataLoader:
    sampler = None
    if getattr(cfg.data, "cluster_balanced", False):
        sampler = ClusterBalancedSampler(dataset, seed=cfg.training.seed)
        print(f"[DATA] ClusterBalancedSampler: {sampler.n_clusters} clusters.")
    pad_to_len = None
    if getattr(cfg.data, "pad_to_max_len", False):
        pad_to_len = int(getattr(cfg.data, "crop_len", None) or cfg.data.max_len)
        print(f"[DATA] pad_to_max_len: fixed batch length L={pad_to_len}.")
    generator = torch.Generator()
    generator.manual_seed(int(cfg.training.seed))
    common = dict(
        num_workers=int(cfg.data.num_workers),
        collate_fn=collate_with or (
            lambda b: collate_fn(b, cfg.data.pad_multiple, pad_to_len)),
        pin_memory=bool(getattr(cfg.data, "pin_memory", True)),
        persistent_workers=int(cfg.data.num_workers) > 0,
        prefetch_factor=(4 if int(cfg.data.num_workers) > 0 else None))
    return DataLoader(dataset, batch_size=int(cfg.training.batch_size),
                      shuffle=sampler is None, sampler=sampler,
                      drop_last=True, generator=generator, **common)


def build_val_loader(dataset: ProteinFlowMonomerDataset, cfg,
                     batch_size: Optional[int] = None) -> DataLoader:
    lengths = [dataset.get_length(i) for i in range(len(dataset))]
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    max_tokens = int(cfg.data.max_len) * max(
        8, int(batch_size or cfg.training.batch_size))
    batches, cur, cur_max = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and max(cur_max, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, cur_max = [i], L
        else:
            cur.append(i)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    return DataLoader(dataset, batch_sampler=batches,
                      num_workers=int(cfg.data.num_workers),
                      collate_fn=lambda b: collate_fn(b, cfg.data.pad_multiple),
                      pin_memory=bool(getattr(cfg.data, "pin_memory", True)))
