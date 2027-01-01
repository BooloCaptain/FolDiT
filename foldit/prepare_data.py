"""One-time ProteinFlow parse -> compact sidecar arrays."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import DEFAULT_CONFIG_PATH, Config, load_config
from .data import CA_BOND_MAX, CA_BOND_MIN

CA_IDX = 2
STORE_MIN_LEN = 10


def _load_split_refs(dataset_dir: str, split: str):
    base = Path(dataset_dir)
    with open(base / "splits_dict" / f"{split}.pickle", "rb") as f:
        clusters = pickle.load(f)
    with open(base / "splits_dict" / "classes.pickle", "rb") as f:
        classes = pickle.load(f)
    cluster_class = {}
    for cls, cls_clusters in classes.items():
        for cid in cls_clusters:
            cluster_class[cid] = cls
    refs: Dict[str, Dict[str, str]] = defaultdict(dict)
    for cid, pairs in clusters.items():
        for fname, chain in pairs:
            refs[str(fname)][str(chain)] = cid
    return refs, cluster_class


def _parse_one(args):
    fname, path, chains_wanted, store_max_len = args
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        return fname, -1, [{"error": repr(e)}]
    n_chains = sum(1 for k in data if k != "protein_id")
    out = []
    for chain in chains_wanted:
        if chain not in data:
            out.append({"error": f"chain {chain} absent"})
            continue
        rec = data[chain]
        seq = str(rec["seq"])
        crd_bb = np.asarray(rec["crd_bb"], dtype=np.float32)
        msk = np.asarray(rec["msk"], dtype=np.uint8)
        L = min(len(seq), crd_bb.shape[0], len(msk))
        seq, crd_bb, msk = seq[:L], crd_bb[:L], msk[:L]
        ca = crd_bb[:, CA_IDX, :]
        finite = bool(np.isfinite(ca).all())
        n_missing = int((msk == 0).sum())
        missing_frac = n_missing / max(L, 1)
        if L > 1 and finite:
            d = np.linalg.norm(ca[1:] - ca[:-1], axis=-1)
            bad = (
                ~np.isfinite(d) | (d > CA_BOND_MAX) | (d < CA_BOND_MIN))
        else:
            bad = np.zeros(max(L - 1, 0), dtype=bool)
        entry = {
            "chain": chain, "seq": seq, "length": int(L),
            "missing": n_missing,
            "missing_frac": round(float(missing_frac), 6),
            "finite": finite,
            "unbroken": bool(n_missing == 0 and not bad.any()),
        }
        if STORE_MIN_LEN <= L <= store_max_len:
            entry["_ca"] = ca
            entry["_msk"] = msk
        out.append(entry)
    return fname, n_chains, out


def prepare_split(dataset_dir: str, split: str, parsed_dir: str,
                  store_max_len: int = 256, workers: int = 8) -> Path:
    refs, cluster_class = _load_split_refs(dataset_dir, split)
    files = sorted(refs.keys())
    print(f"[PARSE] split '{split}': {len(files)} biounits.")
    from joblib import Parallel, delayed
    jobs = [(fname, os.path.join(dataset_dir, split, fname),
             sorted(refs[fname]), store_max_len) for fname in files]
    t0 = time.time()
    results = Parallel(n_jobs=workers, verbose=1)(
        delayed(_parse_one)(j) for j in jobs)
    print(f"[PARSE] split '{split}': parsed in {time.time() - t0:.0f}s.")

    out_dir = Path(parsed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_records, coord_blocks, mask_blocks = [], [], []
    row_cursor, n_err = 0, 0
    for fname, n_chains, chains in results:
        if n_chains < 0:
            n_err += len(chains)
            continue
        for entry in chains:
            if "error" in entry:
                n_err += 1
                continue
            ca = entry.pop("_ca", None)
            msk = entry.pop("_msk", None)
            chain = entry["chain"]
            cid = refs[fname][chain]
            rec = {"file": fname, "chain": chain,
                   "n_chains_biounit": int(n_chains),
                   "class": cluster_class.get(cid, "unknown"), "cluster": cid,
                   **entry}
            if ca is not None:
                rec["offset"] = row_cursor
                coord_blocks.append(ca.astype(np.float32).reshape(-1, 3))
                mask_blocks.append(msk.astype(np.uint8).reshape(-1))
                row_cursor += entry["length"]
            else:
                rec["offset"] = None
            meta_records.append(rec)

    coords_path = out_dir / f"{split}_coords.bin"
    mask_path = out_dir / f"{split}_mask.bin"
    if coord_blocks:
        np.concatenate(coord_blocks, axis=0).tofile(coords_path)
        np.concatenate(mask_blocks, axis=0).tofile(mask_path)
    else:
        np.zeros((0, 3), dtype=np.float32).tofile(coords_path)
        np.zeros((0,), dtype=np.uint8).tofile(mask_path)
    meta = {"format": "mini-simplefold-parsed-sidecar-v1", "split": split,
            "store_min_len": STORE_MIN_LEN, "store_max_len": int(store_max_len),
            "bond_min": CA_BOND_MIN, "bond_max": CA_BOND_MAX,
            "num_chains": len(meta_records), "total_rows": row_cursor,
            "records": meta_records}
    tmp = out_dir / f"{split}_meta.json.tmp"
    with open(tmp, "w") as fh:
        json.dump(meta, fh)
    os.replace(tmp, out_dir / f"{split}_meta.json")
    print(f"[PARSE] split '{split}': {len(meta_records)} records "
          f"({n_err} errors), {row_cursor} rows -> {out_dir}")
    return out_dir


def resolve_prepare_splits(cfg: Config) -> List[str]:
    if cfg.data.prepare_splits:
        return list(cfg.data.prepare_splits)
    splits = [cfg.data.train_split, cfg.data.val_split]
    if "test" not in splits:
        splits.append("test")
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--parsed-dir", default=None)
    parser.add_argument("--store-max-len", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    dataset_dir = args.dataset_dir or cfg.data.dataset_dir
    parsed_dir = args.parsed_dir or cfg.data.parsed_dir
    splits = list(args.splits) if args.splits else resolve_prepare_splits(cfg)
    store_max_len = (args.store_max_len if args.store_max_len is not None
                     else (cfg.data.store_max_len
                           if cfg.data.store_max_len is not None
                           else cfg.data.max_len))
    workers = (args.workers if args.workers is not None
               else cfg.data.prepare_workers)
    for split in splits:
        prepare_split(dataset_dir, split, parsed_dir,
                      store_max_len=store_max_len, workers=workers)


if __name__ == "__main__":
    main()
