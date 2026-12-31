"""Frozen protein-language-model embedding cache (sequence-deduplicated)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import torch

from .config import (DEFAULT_CONFIG_PATH, Config, load_config,
                     resolve_split_filters)
from .embedders import (DEFAULT_EMBED_DIM, EmbedderSpec, ProteinEmbedder,
                        load_embedder, resolve_embedder_spec)

if TYPE_CHECKING:
    from .data import ProteinFlowMonomerDataset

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
    def __init__(self, cache_dir: str, pool: str,
                 embed_dim: int = DEFAULT_EMBED_DIM, resume: bool = True):
        if int(embed_dim) <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        self.embed_dim = int(embed_dim)
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        self._tmp = self.cache_dir / f"{pool}.bin.tmp"
        self._partial = self.cache_dir / f"{pool}.partial.json"
        self._row_cursor = 0
        self._entries: Dict[str, list] = {}
        resumed = False
        if resume and self._tmp.exists() and self._partial.exists():
            try:
                with open(self._partial) as fh:
                    entries = json.load(fh)["entries"]
                entries = {str(k): [int(v[0]), int(v[1])]
                           for k, v in entries.items()}
                rows = sum(v[1] for v in entries.values())
                if self._tmp.stat().st_size >= rows * self.embed_dim * 2:
                    self._entries, self._row_cursor = entries, rows
                    resumed = True
            except (OSError, KeyError, TypeError, ValueError):
                pass
        if resumed:
            self._fh = open(self._tmp, "r+b")
            self._fh.truncate(self._row_cursor * self.embed_dim * 2)
            self._fh.seek(0, os.SEEK_END)
        else:
            self._fh = open(self._tmp, "wb")
            self._partial.unlink(missing_ok=True)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, sha1: str) -> bool:
        return sha1 in self._entries

    def append(self, sha1: str, hidden: torch.Tensor) -> None:
        if sha1 in self._entries:
            raise ValueError(f"duplicate sequence {sha1[:8]}")
        if hidden.ndim != 2 or hidden.shape[1] != self.embed_dim:
            raise ValueError(f"hidden must be [L, {self.embed_dim}]")
        rows = hidden.detach().to(torch.bfloat16).contiguous().view(torch.int16)
        self._fh.write(rows.cpu().numpy().tobytes())
        self._entries[sha1] = [self._row_cursor, int(hidden.shape[0])]
        self._row_cursor += int(hidden.shape[0])

    def checkpoint(self) -> None:
        self._fh.flush()
        tmp = self._partial.with_name(self._partial.name + ".tmp")
        with open(tmp, "w") as fh:
            json.dump({"format": CACHE_FORMAT, "entries": self._entries}, fh)
        os.replace(tmp, self._partial)

    def finalize(self, extra_meta: Optional[dict] = None) -> None:
        self._fh.flush()
        self._fh.close()
        meta = {"format": CACHE_FORMAT, "embed_dim": self.embed_dim,
                "dtype": "bfloat16", "storage": "int16-memmap",
                "pool": self.pool, "num_unique": len(self._entries),
                "total_rows": self._row_cursor, "entries": self._entries}
        if extra_meta:
            meta.update(extra_meta)
        tmp = self.cache_dir / f"{self.pool}.meta.json.tmp"
        with open(tmp, "w") as fh:
            json.dump(meta, fh)
        os.replace(self._tmp, self.bin_path)
        os.replace(tmp, self.meta_path)
        self._partial.unlink(missing_ok=True)


def pool_exists(cache_dir: str, pool: str) -> bool:
    d = Path(cache_dir)
    return ((d / f"{pool}.bin").exists()
            and (d / f"{pool}.meta.json").exists())


class DedupESMCacheReader:
    def __init__(self, cache_dir: str, pool: str, drop_pages: bool = True):
        self.cache_dir = Path(cache_dir)
        self.pool = pool
        self.bin_path = self.cache_dir / f"{pool}.bin"
        self.meta_path = self.cache_dir / f"{pool}.meta.json"
        if not self.bin_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"ESM cache '{pool}' not found in '{cache_dir}'. Run "
                f"`python -m foldit.cache --config <config>` (or no "
                f"arguments to use the default config) to extract it.")
        with open(self.meta_path) as fh:
            self.meta = json.load(fh)
        if self.meta.get("format") not in (CACHE_FORMAT, LEGACY_FORMAT):
            raise ValueError(f"Unsupported cache format {self.meta.get('format')}")
        self._entries = self.meta["entries"]
        self.embed_dim = int(self.meta["embed_dim"])
        self.num_unique = int(self.meta.get("num_unique", 0))
        self._fd: Optional[int] = None
        self._read_lock = threading.Lock()
        self.drop_pages = bool(drop_pages)

    def __contains__(self, sha1: str) -> bool:
        return sha1 in self._entries

    def _open(self) -> int:
        """Own file descriptor; never mmap (mapped pages cannot be evicted)."""
        if self._fd is None:
            with self._read_lock:
                if self._fd is None:
                    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                    self._fd = os.open(self.bin_path, flags)
        return self._fd

    def rows(self, sha1: str) -> np.ndarray:
        """[L, embed_dim] bf16-bit rows for the unique sequence ``sha1``."""
        entry = self._entries.get(sha1)
        if entry is None:
            raise KeyError(f"sequence {sha1[:8]} not in cache '{self.pool}'")
        offset, length = int(entry[0]), int(entry[1])
        byte_off = offset * self.embed_dim * 2
        nbytes = length * self.embed_dim * 2
        fd = self._open()
        if hasattr(os, "pread"):
            buf = os.pread(fd, nbytes, byte_off)
        else:
            with self._read_lock:
                os.lseek(fd, byte_off, os.SEEK_SET)
                buf = os.read(fd, nbytes)
        if len(buf) != nbytes:
            raise IOError(f"short read for {sha1[:8]} in '{self.pool}'")
        if self.drop_pages and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, byte_off, nbytes,
                                 os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        arr = np.frombuffer(buf, dtype=np.int16).reshape(length,
                                                         self.embed_dim)
        return arr.view(np.uint16)


def open_cache_reader(cache_dir: str, name: str,
                      drop_pages: bool = True) -> DedupESMCacheReader:
    return DedupESMCacheReader(cache_dir, name, drop_pages=drop_pages)



def attach_cache(
    dataset: "ProteinFlowMonomerDataset",
    cfg: Config,
    split: str,
    cache_dir: Optional[str] = None,
) -> "ProteinFlowMonomerDataset":
    """Attach a signature-validated deduplicated ESM cache to ``dataset``."""
    if not cfg.cache.enabled:
        raise RuntimeError(
            "ESM cache is disabled in config; set cache.enabled: true and "
            "extract it with `python -m foldit.cache`.")
    name = cache_pool_name(cfg, split)
    reader = open_cache_reader(
        cache_dir or cfg.cache.dir, name,
        drop_pages=bool(getattr(cfg.cache, "drop_pages", True)))
    if not isinstance(reader, DedupESMCacheReader):
        raise RuntimeError("Expected a deduplicated ESM cache.")
    expected_sig = cache_signature_hash(cfg, split)
    stored_sig = reader.meta.get("signature")
    if stored_sig != expected_sig:
        raise ValueError(
            f"ESM cache '{name}' does not match config for split '{split}': "
            f"expected signature {expected_sig[:8]}, found "
            f"{str(stored_sig)[:8] if stored_sig else 'none'}. Re-extract "
            f"with `python -m foldit.cache --config <config> --split "
            f"{split} --overwrite`.")
    spec = resolve_embedder_spec(cfg)
    if reader.embed_dim != spec.embed_dim:
        raise ValueError(
            f"ESM cache '{name}' embed_dim ({reader.embed_dim}) does not "
            f"match cache.embedder '{spec.name}' ({spec.embed_dim}). "
            f"Re-extract with `python -m foldit.cache --config <config> "
            f"--split {split} --overwrite`.")
    missing = [
        i for i in range(len(dataset))
        if sequence_checksum(dataset.sequence(i)) not in reader
    ]
    if missing:
        raise RuntimeError(
            f"Cache '{name}' missing {len(missing)}/{len(dataset)} sequences "
            f"(first at {missing[0]}).")
    dataset.cache = reader
    return dataset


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


def cache_signature_for_spec(spec: EmbedderSpec, cfg, split: str) -> Dict:
    """Canonical description of the embedder + filters for cached rows."""
    # ``deduplicate_sequences`` only changes which chains are evaluated; the
    # frozen sequence pool is sequence-deduplicated already, so it must not
    # alter the cache signature or pool name.
    filters = dict(resolve_split_filters(cfg, split))
    filters.pop("deduplicate_sequences", None)
    return {"format": CACHE_FORMAT, "model": spec.model_id,
            "layer": spec.repr_layer, "embed_dim": spec.embed_dim,
            "split": split, **filters}


def cache_signature(cfg, split: str) -> Dict:
    """Canonical description of the config that determines cached rows."""
    return cache_signature_for_spec(resolve_embedder_spec(cfg), cfg, split)


def _signature_digest(sig: Dict) -> str:
    blob = json.dumps(sig, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def cache_signature_hash(cfg, split: str) -> str:
    return _signature_digest(cache_signature(cfg, split))


def cache_signature_hash_for_spec(spec: EmbedderSpec, cfg,
                                  split: str) -> str:
    return _signature_digest(cache_signature_for_spec(spec, cfg, split))


def cache_pool_name(cfg, split: str) -> str:
    sig = cache_signature(cfg, split)
    digest = _signature_digest(sig)[:8]
    mono = "mono" if sig["monomers_only"] else "multi"
    mf = f"{sig['max_missing_frac']:g}"
    return (f"{split}_{mono}_L{sig['min_len']}-{sig['max_len']}"
            f"_mf{mf}_{digest}")


def extract_pool(embedder: ProteinEmbedder, cfg, split: str,
                 pool: Optional[str] = None,
                 cache_dir: Optional[str] = None, overwrite: bool = False,
                 max_batch_tokens: int = 16384,
                 max_attn_elems: int = 20_000_000) -> None:
    from .data import ProteinFlowMonomerDataset

    spec = embedder.spec
    if pool is None:
        pool = cache_pool_name(cfg, split)
    device = embedder.device
    ds = ProteinFlowMonomerDataset(cfg, split)
    if not len(ds):
        print(f"[CACHE] pool '{pool}': nothing to extract.")
        return
    out_dir = cache_dir or cfg.cache.dir
    if not overwrite and pool_exists(out_dir, pool):
        print(f"[CACHE] pool '{pool}' exists; skipping (use --overwrite).")
        return
    unique: Dict[str, int] = {}
    for i in range(len(ds)):
        unique.setdefault(sequence_checksum(ds.sequence(i)), i)
    total = len(unique)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    writer = DedupESMCacheWriter(out_dir, pool, embed_dim=spec.embed_dim,
                                 resume=not overwrite)
    todo = [(sha, idx) for sha, idx in unique.items()
            if sha not in writer]
    rows_left = sum(ds.get_length(idx) for _, idx in todo)
    needed = rows_left * spec.embed_dim * 2
    resume_note = (f", resuming at {len(writer)}" if len(writer) else "")
    print(f"[CACHE] pool '{pool}' (split '{split}'): {len(ds)} chains -> "
          f"{total} unique{resume_note}, {len(todo)} to extract, "
          f"{needed / 2**30:.2f} GiB to write.")
    if rows_left:
        check_disk_space(out_dir, needed, cfg.cache.min_free_gb)
    lengths = [ds.get_length(idx) for _, idx in todo]
    batches = _pack_batches(lengths, max_batch_tokens, max_attn_elems)
    t0, last_log = time.time(), time.time()
    for batch in batches:
        seqs = [ds.sequence(todo[i][1]) for i in batch]
        shas = [todo[i][0] for i in batch]
        for sha, hidden in zip(shas, embedder.embed_batch(seqs)):
            writer.append(sha, hidden)
        if time.time() - last_log >= 30.0:
            writer.checkpoint()
            done = len(writer)
            elapsed = time.time() - t0
            frac = 100.0 * done / max(total, 1)
            print(f"[CACHE] pool '{pool}': {done}/{total} unique "
                  f"({frac:.1f}%), {elapsed:.0f}s elapsed")
            last_log = time.time()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    writer.finalize(extra_meta={
        "split": split, "num_chains": len(ds),
        "filters": resolve_split_filters(cfg, split),
        "layer": spec.repr_layer, "model": spec.model_id,
        "embedder": spec.name,
        "signature": cache_signature_hash_for_spec(spec, cfg, split)})
    print(f"[CACHE] pool '{pool}' done: {total} unique "
          f"({time.time() - t0:.0f}s).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--split", default=None,
                        help="split to extract (default: train and val "
                             "splits from config)")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-batch-tokens", type=int, default=16384)
    args = parser.parse_args()
    cfg = load_config(args.config)
    splits = ([args.split] if args.split else
              [cfg.data.train_split, cfg.data.val_split])
    out_dir = args.cache_dir or cfg.cache.dir
    jobs = []
    for split in splits:
        pool = cache_pool_name(cfg, split)
        if not args.overwrite and pool_exists(out_dir, pool):
            print(f"[CACHE] pool '{pool}' exists; skipping (use --overwrite).")
            continue
        jobs.append((split, pool))
    if not jobs:
        return
    device = torch.device(cfg.device if torch.cuda.is_available()
                          or cfg.device == "cpu" else "cpu")
    embedder = load_embedder(cfg, device)
    for split, pool in jobs:
        extract_pool(embedder, cfg, split, pool=pool,
                     cache_dir=args.cache_dir, overwrite=args.overwrite,
                     max_batch_tokens=args.max_batch_tokens)


if __name__ == "__main__":
    main()
