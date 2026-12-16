"""Dataset filters, collate, cleaning, and ESM cache round-trip."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from foldit.cache import (
    EMBED_DIM, DedupESMCacheReader, DedupESMCacheWriter, extract_pool,
    open_cache_reader, sequence_checksum,
)
from foldit.data import (
    ProteinFlowMonomerDataset, collate_fn, compute_masks_and_segments,
)
from foldit.prepare_data import prepare_split

from conftest import make_cfg, make_protein, write_sidecar


@pytest.fixture()
def sidecar(tmp_path):
    return write_sidecar(tmp_path, "train", [8, 40, 64, 300])


def _cfg(tmp_path):
    cfg = make_cfg()
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.min_len, cfg.data.max_len = 30, 128
    return cfg


def test_dataset_filters(sidecar, tmp_path):
    ds = ProteinFlowMonomerDataset(_cfg(tmp_path), "train")
    assert len(ds) == 2
    assert ds.get_length(0) == 40 and ds.get_length(1) == 64


def test_dataset_item_contract(sidecar, tmp_path):
    ds = ProteinFlowMonomerDataset(_cfg(tmp_path), "train")
    item = ds[0]
    L = item["coords"].shape[0]
    assert item["coords"].shape == (L, 3)
    assert item["mask_1d"].shape == (L,)
    assert item["segment_ids"].shape == (L,)
    assert np.isfinite(item["coords"]).all()
    assert (item["mask_1d"] == 1).all()
    assert (item["segment_ids"] == 0).all()


def test_collate_pads_to_grid(sidecar, tmp_path):
    ds = ProteinFlowMonomerDataset(_cfg(tmp_path), "train")
    batch = collate_fn([ds[0], ds[1]], pad_multiple=16)
    assert batch["coords"].shape == (2, 64, 3)
    assert (batch["mask_1d"][0, 40:] == 0).all()
    assert (batch["coords"][0, 40:] == 0).all()


def test_compute_masks_and_segments_gap_cascade():
    coords = np.random.RandomState(0).randn(10, 3).astype(np.float32)
    coords[4] = 0.0
    raw = np.ones(10, dtype=np.float32)
    raw[4] = 0.0
    coords[8] = coords[7] + np.array([50.0, 0, 0])
    mask, seg = compute_masks_and_segments(coords, raw)
    assert mask[4] == 0.0 and mask[7] == 1.0 and mask[8] == 1.0
    assert seg[4] > seg[3] and seg[5] > seg[4] and seg[8] > seg[7]
    assert (np.diff(seg) >= 0).all()


def test_dedup_cache_roundtrip(tmp_path):
    writer = DedupESMCacheWriter(str(tmp_path), "pool")
    seqs, hiddens = [], []
    for i in range(3):
        L = 8 + 4 * i
        seq = ("ACDEFGHIKLMNPQRSTVWY" * 10)[:L]
        seqs.append(seq)
        hiddens.append(torch.randn(L, EMBED_DIM))
        writer.append(sequence_checksum(seq), hiddens[-1])
    writer.finalize()
    reader = DedupESMCacheReader(str(tmp_path), "pool")
    for seq, ref in zip(seqs, hiddens):
        rows = reader.rows(sequence_checksum(seq))
        back = torch.from_numpy(np.array(rows, copy=True)).view(torch.bfloat16)
        assert torch.equal(back, ref.to(torch.bfloat16))
    with pytest.raises(KeyError):
        reader.rows(sequence_checksum("WWWWWWWW"))


def test_extract_pool_with_mock_model(sidecar, tmp_path):
    cfg = _cfg(tmp_path)
    cache_dir = tmp_path / "cache"

    class _Alphabet:
        def get_batch_converter(self):
            def convert(data):
                L = max(len(s) for _, s in data)
                return None, None, torch.zeros(len(data), L + 2,
                                               dtype=torch.long)
            return convert

    class _MockESM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alphabet = _Alphabet()

        def forward(self, tokens, repr_layers, return_contacts):
            B, T = tokens.shape
            return {"representations": {36: torch.randn(B, T, EMBED_DIM)}}

    extract_pool(_MockESM(), cfg, "train", "pool", torch.device("cpu"),
                 cache_dir=str(cache_dir))
    reader = open_cache_reader(str(cache_dir), "pool")
    ds = ProteinFlowMonomerDataset(cfg, "train")
    for i in range(len(ds)):
        rows = reader.rows(sequence_checksum(ds.sequence(i)))
        assert rows.shape == (ds.get_length(i), EMBED_DIM)


def test_prepare_data_roundtrip(tmp_path):
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "splits_dict").mkdir(parents=True)
    (dataset_dir / "train").mkdir(parents=True)
    coords, mask = make_protein(40, seed=0)
    crd_bb = np.zeros((40, 4, 3), dtype=np.float32)
    crd_bb[:, 2, :] = coords
    chain = {"seq": "ACDEFGHIKLMNPQRSTVWY" * 2, "crd_bb": crd_bb,
             "msk": mask.astype(np.uint8), "crd_sc": None}
    with open(dataset_dir / "train" / "1abc-1.pickle", "wb") as fh:
        pickle.dump({"protein_id": "1abc", "A": chain}, fh)
    with open(dataset_dir / "splits_dict" / "train.pickle", "wb") as fh:
        pickle.dump({"c1": [("1abc-1.pickle", "A")]}, fh)
    with open(dataset_dir / "splits_dict" / "classes.pickle", "wb") as fh:
        pickle.dump({"single_chains": ["c1"]}, fh)
    parsed = tmp_path / "parsed"
    prepare_split(str(dataset_dir), "train", str(parsed), store_max_len=64,
                  workers=1)
    cfg = make_cfg()
    cfg.data.parsed_dir = str(parsed)
    cfg.data.min_len, cfg.data.max_len = 30, 48
    ds = ProteinFlowMonomerDataset(cfg, "train")
    assert len(ds) == 1 and ds.get_length(0) == 40
    assert ds[0]["coords"].shape == (40, 3)
