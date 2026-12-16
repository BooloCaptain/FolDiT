"""Frozen ESM-2 sequence-embedding cache (sequence-deduplicated memmap)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import (DEFAULT_CONFIG_PATH, load_config,
                     resolve_split_filters)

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
    def __init__(self, cache_dir: str, pool: str, resume: bool = True):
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
                if self._tmp.stat().st_size >= rows * EMBED_DIM * 2:
                    self._entries, self._row_cursor = entries, rows
                    resumed = True
            except (OSError, KeyError, TypeError, ValueError):
                pass
        if resumed:
            self._fh = open(self._tmp, "r+b")
            self._fh.truncate(self._row_cursor * EMBED_DIM * 2)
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
        if hidden.ndim != 2 or hidden.shape[1] != EMBED_DIM:
            raise ValueError(f"hidden must be [L, {EMBED_DIM}]")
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


ESM2_3B_NAME = "esm2_t36_3B_UR50D"
ESM2_3B_URL = (
    "https://dl.fbaipublicfiles.com/fair-esm/models/"
    f"{ESM2_3B_NAME}.pt"
)


def _esm2_3b_checkpoint_path() -> Path:
    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    path = ckpt_dir / f"{ESM2_3B_NAME}.pt"
    if not path.exists():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[CACHE] downloading ESM-2 3B weights -> {path}")
        torch.hub.download_url_to_file(ESM2_3B_URL, str(path),
                                       progress=False)
    return path


def _materialize_meta_tensors(module: torch.nn.Module) -> None:
    """Replace leftover meta parameters/buffers (unused contact head)
    with real zero tensors so the model can move to the target device.
    """
    for sub in module.modules():
        for name, p in list(sub._parameters.items()):
            if p is not None and p.is_meta:
                sub._parameters[name] = torch.nn.Parameter(
                    torch.zeros(p.shape, dtype=torch.float32),
                    requires_grad=False)
        for name, b in list(sub._buffers.items()):
            if b is not None and b.is_meta:
                sub._buffers[name] = torch.zeros(b.shape,
                                                 dtype=torch.float32)


def load_esm2_3b(device: torch.device):
    """Load ESM-2 3B directly into bf16 without an fp32 CPU model.

    The default fair-esm path builds the model in fp32 on CPU (~12 GiB) and
    then loads a ~5.3 GiB fp16 checkpoint on top, which OOMs a 16-23 GiB
    WSL VM. Instead, build the model on the meta device, assign the mmap'd
    checkpoint tensors, and convert straight to bf16 on ``device``.
    """
    from esm.data import Alphabet
    from esm.model.esm2 import ESM2

    ckpt_path = _esm2_3b_checkpoint_path()
    try:
        model_data = torch.load(ckpt_path, map_location="cpu", mmap=True,
                                weights_only=False)
    except RuntimeError:
        model_data = torch.load(ckpt_path, map_location="cpu",
                                weights_only=False)
    cfg = model_data["cfg"]["model"]
    prefix = re.compile(r"^encoder\.sentence_encoder\.|^encoder\.")
    state = {prefix.sub("", k): v for k, v in model_data["model"].items()}
    alphabet = Alphabet.from_architecture("ESM-1b")
    with torch.device("meta"):
        model = ESM2(
            num_layers=cfg.encoder_layers,
            embed_dim=cfg.encoder_embed_dim,
            attention_heads=cfg.encoder_attention_heads,
            alphabet=alphabet,
            token_dropout=cfg.token_dropout,
        )
    allowed_missing = {
        "contact_head.regression.weight",
        "contact_head.regression.bias",
    }
    expected = set(model.state_dict().keys())
    found = set(state.keys())
    unexpected = found - expected
    missing = expected - found - allowed_missing
    if unexpected or missing:
        raise RuntimeError(
            f"Unexpected ESM-2 state_dict keys: missing={sorted(missing)[:5]} "
            f"unexpected={sorted(unexpected)[:5]}")
    model.load_state_dict(state, strict=False, assign=True)
    del model_data, state
    gc.collect()
    _materialize_meta_tensors(model)
    model = model.eval().to(device=device, dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    gc.collect()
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


def cache_signature(cfg, split: str) -> Dict:
    """Canonical description of the config that determines cached rows."""
    return {"format": CACHE_FORMAT, "model": ESM2_3B_NAME,
            "layer": REPR_LAYER, "embed_dim": EMBED_DIM,
            "split": split, **resolve_split_filters(cfg, split)}


def _signature_digest(sig: Dict) -> str:
    blob = json.dumps(sig, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def cache_signature_hash(cfg, split: str) -> str:
    return _signature_digest(cache_signature(cfg, split))


def cache_pool_name(cfg, split: str) -> str:
    sig = cache_signature(cfg, split)
    digest = _signature_digest(sig)[:8]
    mono = "mono" if sig["monomers_only"] else "multi"
    mf = f"{sig['max_missing_frac']:g}"
    return (f"{split}_{mono}_L{sig['min_len']}-{sig['max_len']}"
            f"_mf{mf}_{digest}")


def extract_pool(model, cfg, split: str, pool: Optional[str] = None,
                 device: Optional[torch.device] = None,
                 cache_dir: Optional[str] = None, overwrite: bool = False,
                 max_batch_tokens: int = 16384,
                 max_attn_elems: int = 20_000_000) -> None:
    from .data import ProteinFlowMonomerDataset

    if pool is None:
        pool = cache_pool_name(cfg, split)
    if device is None:
        device = torch.device(cfg.device if torch.cuda.is_available()
                              or cfg.device == "cpu" else "cpu")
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
    writer = DedupESMCacheWriter(out_dir, pool, resume=not overwrite)
    todo = [(sha, idx) for sha, idx in unique.items()
            if sha not in writer]
    rows_left = sum(ds.get_length(idx) for _, idx in todo)
    needed = rows_left * EMBED_DIM * 2
    resume_note = (f", resuming at {len(writer)}" if len(writer) else "")
    print(f"[CACHE] pool '{pool}' (split '{split}'): {len(ds)} chains -> "
          f"{total} unique{resume_note}, {len(todo)} to extract, "
          f"{needed / 2**30:.2f} GiB to write.")
    if rows_left:
        check_disk_space(out_dir, needed, cfg.cache.min_free_gb)
    lengths = [ds.get_length(idx) for _, idx in todo]
    batches = _pack_batches(lengths, max_batch_tokens, max_attn_elems)
    t0, last_log = time.time(), time.time()
    start_done = len(writer)
    for batch in batches:
        seqs = [ds.sequence(todo[i][1]) for i in batch]
        shas = [todo[i][0] for i in batch]
        for sha, hidden in zip(shas, _extract_batch(model, seqs, device)):
            writer.append(sha, hidden)
        if time.time() - last_log >= 30.0:
            writer.checkpoint()
            done = len(writer)
            elapsed = time.time() - t0
            frac = 100.0 * done / max(total, 1)
            eta = elapsed * (total - done) / max(done - start_done, 1)
            print(f"[CACHE] pool '{pool}': {done}/{total} unique "
                  f"({frac:.1f}%), {elapsed:.0f}s elapsed, ETA {eta:.0f}s")
            last_log = time.time()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    writer.finalize(extra_meta={
        "split": split, "num_chains": len(ds),
        "filters": resolve_split_filters(cfg, split),
        "signature": cache_signature_hash(cfg, split)})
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
    print(f"[CACHE] loading frozen ESM-2 3B on {device} ...")
    model, _ = load_esm2_3b(device)
    for split, pool in jobs:
        extract_pool(model, cfg, split, pool=pool, device=device,
                     cache_dir=args.cache_dir, overwrite=args.overwrite,
                     max_batch_tokens=args.max_batch_tokens)


if __name__ == "__main__":
    main()
