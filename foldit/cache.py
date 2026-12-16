"""Frozen ESM-2 sequence-embedding cache (sequence-deduplicated memmap)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

EMBED_DIM = 2560
REPR_LAYER = 36
CACHE_FORMAT = "esm-dedup-v1"
LEGACY_FORMAT = "esm2-3b-layer36-bf16-int16-dedup-apc-uint8-v1"


def sequence_checksum(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8", errors="replace")).hexdigest()


def _is_wsl() -> bool:
    try:
        with open("/proc/version") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def effective_disk_path(cache_dir: str) -> str:
    if _is_wsl() and os.path.isdir("/mnt/c"):
        return cache_dir if os.path.abspath(cache_dir).startswith("/mnt/") \
            else "/mnt/c"
    return cache_dir


def check_disk_space(cache_dir: str, needed_bytes: int,
                     min_free_gb: float) -> None:
    path = effective_disk_path(cache_dir)
    free = shutil.disk_usage(path).free
    if free - needed_bytes < min_free_gb * 2 ** 30:
        raise RuntimeError(
            f"Refusing to write cache: needs {needed_bytes / 2**30:.2f} GiB, "
            f"'{path}' has {free / 2**30:.2f} GiB free.")


class DedupESMCacheWriter:
    def __init__(self, cache_dir: str, pool: str):
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        self._tmp = self.cache_dir / f"{pool}.bin.tmp"
        self._fh = open(self._tmp, "wb")
        self._row_cursor = 0
        self._entries: Dict[str, list] = {}

    def append(self, sha1: str, hidden: torch.Tensor) -> None:
        if sha1 in self._entries:
            raise ValueError(f"duplicate sequence {sha1[:8]}")
        if hidden.ndim != 2 or hidden.shape[1] != EMBED_DIM:
            raise ValueError(f"hidden must be [L, {EMBED_DIM}]")
        rows = hidden.detach().to(torch.bfloat16).contiguous().view(torch.int16)
        self._fh.write(rows.cpu().numpy().tobytes())
        self._entries[sha1] = [self._row_cursor, int(hidden.shape[0])]
        self._row_cursor += int(hidden.shape[0])

    def finalize(self, extra_meta: Optional[dict] = None) -> None:
        self._fh.close()
        os.replace(self._tmp, self.bin_path)
        meta = {"format": CACHE_FORMAT, "embed_dim": EMBED_DIM,
                "dtype": "bfloat16", "storage": "int16-memmap",
                "layer": REPR_LAYER, "pool": self.pool,
                "num_unique": len(self._entries),
                "total_rows": self._row_cursor, "entries": self._entries}
        if extra_meta:
            meta.update(extra_meta)
        tmp = self.cache_dir / f"{self.pool}.meta.json.tmp"
        with open(tmp, "w") as fh:
            json.dump(meta, fh)
        os.replace(tmp, self.meta_path)


class DedupESMCacheReader:
    def __init__(self, cache_dir: str, pool: str, drop_pages: bool = True):
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        if not self.bin_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"ESM cache '{pool}' not found in '{cache_dir}'. Run "
                f"python -m foldit.cache --pool {pool} "
                f"--split <split> --cache-dir {cache_dir}")
        with open(self.meta_path) as fh:
            self.meta = json.load(fh)
        if self.meta.get("format") not in (CACHE_FORMAT, LEGACY_FORMAT):
            raise ValueError(f"Unsupported cache format {self.meta.get('format')}")
        self._entries = self.meta["entries"]
        self.embed_dim = int(self.meta["embed_dim"])
        self.num_unique = int(self.meta.get("num_unique", 0))
        self._fd: Optional[int] = None
        self.drop_pages = bool(drop_pages)

    def __contains__(self, sha1: str) -> bool:
        return sha1 in self._entries

    def _open(self) -> int:
        """Own file descriptor; never mmap (mapped pages cannot be evicted)."""
        if self._fd is None:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
        return self._fd

    def rows(self, sha1: str) -> np.ndarray:
        """[L, embed_dim] bf16-bit rows for the unique sequence ``sha1``."""
        entry = self._entries.get(sha1)
        if entry is None:
            raise KeyError(f"sequence {sha1[:8]} not in cache '{self.pool}'")
        offset, length = int(entry[0]), int(entry[1])
        byte_off = offset * self.embed_dim * 2
        nbytes = length * self.embed_dim * 2
        buf = os.pread(self._open(), nbytes, byte_off)
        if len(buf) != nbytes:
            raise IOError(f"short read for {sha1[:8]} in '{self.pool}'")
        if self.drop_pages and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(self._fd, byte_off, nbytes,
                                 os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        arr = np.frombuffer(buf, dtype=np.int16).reshape(length,
                                                         self.embed_dim)
        return arr.view(np.uint16)


def open_cache_reader(cache_dir: str, name: str,
                      drop_pages: bool = True) -> DedupESMCacheReader:
    return DedupESMCacheReader(cache_dir, name, drop_pages=drop_pages)


def load_esm2_3b(device: torch.device):
    import esm
    model, alphabet = esm.pretrained.esm2_t36_3B_UR50D()
    model = model.eval().to(device=device, dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, alphabet


@torch.inference_mode()
def _extract_batch(model, seqs: List[str], device: torch.device
                   ) -> List[torch.Tensor]:
    bc = model.alphabet.get_batch_converter()
    _, _, tokens = bc([("p", s) for s in seqs])
    tokens = tokens.to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda"):
        out = model(tokens, repr_layers=[REPR_LAYER], return_contacts=False)
    reps = out["representations"][REPR_LAYER].float()
    return [reps[b, 1: 1 + len(s)] for b, s in enumerate(seqs)]


def _pack_batches(lengths: List[int], max_batch_tokens: int,
                  max_attn_elems: int) -> List[List[int]]:
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    pad_multiple, batches, cur, cur_tokens, cur_max = 64, [], [], 0, 0
    for i in order:
        L = lengths[i]
        l_pad = ((max(L, cur_max) + pad_multiple - 1) // pad_multiple) * pad_multiple
        new_tokens = (len(cur) + 1) * l_pad
        new_attn = (len(cur) + 1) * l_pad * l_pad
        if cur and (new_tokens > max_batch_tokens or new_attn > max_attn_elems):
            batches.append(cur)
            cur, cur_max = [i], L
        else:
            cur.append(i)
            cur_max = max(cur_max, L)
    if cur:
        batches.append(cur)
    return batches


def extract_pool(model, cfg, split: str, pool: str, device: torch.device,
                 cache_dir: Optional[str] = None, overwrite: bool = False,
                 max_batch_tokens: int = 16384,
                 max_attn_elems: int = 20_000_000) -> None:
    from .data import ProteinFlowMonomerDataset

    ds = ProteinFlowMonomerDataset(cfg, split)
    if not len(ds):
        print(f"[CACHE] pool '{pool}': nothing to extract.")
        return
    unique: Dict[str, int] = {}
    for i in range(len(ds)):
        unique.setdefault(sequence_checksum(ds.sequence(i)), i)
    indices = list(unique.values())
    lengths = [ds.get_length(i) for i in indices]
    out_dir = cache_dir or cfg.cache.dir
    if (Path(out_dir) / f"{pool}.bin").exists() and not overwrite:
        print(f"[CACHE] pool '{pool}' exists; skipping (use --overwrite).")
        return
    total_rows = sum(lengths)
    needed = total_rows * EMBED_DIM * 2
    print(f"[CACHE] pool '{pool}' (split '{split}'): {len(ds)} chains -> "
          f"{len(indices)} unique, {needed / 2**30:.2f} GiB.")
    check_disk_space(out_dir, needed, cfg.cache.min_free_gb)
    writer = DedupESMCacheWriter(out_dir, pool)
    batches = _pack_batches(lengths, max_batch_tokens, max_attn_elems)
    t0, done = time.time(), 0
    for batch in batches:
        seqs = [ds.sequence(indices[i]) for i in batch]
        shas = [sequence_checksum(s) for s in seqs]
        for sha, hidden in zip(shas, _extract_batch(model, seqs, device)):
            writer.append(sha, hidden)
        done += len(batch)
        if done % 500 < len(batch):
            print(f"[CACHE] pool '{pool}': {done}/{len(indices)} unique "
                  f"({time.time() - t0:.0f}s)")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    writer.finalize(extra_meta={
        "split": split, "num_chains": len(ds),
        "filters": {"monomers_only": bool(cfg.data.monomers_only),
                    "min_len": int(cfg.data.min_len),
                    "max_len": int(cfg.data.max_len),
                    "max_missing_frac": float(cfg.data.max_missing_frac)}})
    print(f"[CACHE] pool '{pool}' done: {len(indices)} unique "
          f"({time.time() - t0:.0f}s).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    args = parser.parse_args()
    from .config import load_config
    cfg = load_config(args.config)
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")
    print(f"[CACHE] loading frozen ESM-2 3B on {device} ...")
    model, _ = load_esm2_3b(device)
    extract_pool(model, cfg, args.split, args.pool, device,
                 cache_dir=args.cache_dir, overwrite=args.overwrite,
                 max_batch_tokens=args.max_batch_tokens)


if __name__ == "__main__":
    main()
