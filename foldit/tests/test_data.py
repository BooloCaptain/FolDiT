"""Dataset filters, collate, cleaning, and ESM cache round-trip."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import torch

from foldit.cache import (
    DedupESMCacheReader, DedupESMCacheWriter, extract_pool,
    open_cache_reader, sequence_checksum,
)
from foldit.data import (
    ProteinFlowMonomerDataset, collate_fn, compute_masks_and_segments,
)
from foldit.config import Config, is_eval_split, resolve_split_filters
from foldit.embedders import EmbedderSpec, ProteinEmbedder
from foldit.prepare_data import prepare_split

from conftest import make_cfg, make_protein, write_sidecar


@pytest.fixture()
def sidecar(tmp_path):
    return write_sidecar(tmp_path, "train", [8, 40, 64, 300])


def _cfg(tmp_path):
    cfg = make_cfg()
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.min_len, cfg.data.max_len = 30, 128
    # Mock-cache extraction writes only a few KB; do not gate it on host
    # free-space thresholds in low-disk test environments.
    cfg.cache.min_free_gb = 0.0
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
    embed_dim = 24
    writer = DedupESMCacheWriter(str(tmp_path), "pool",
                                 embed_dim=embed_dim)
    seqs, hiddens = [], []
    for i in range(3):
        L = 8 + 4 * i
        seq = ("ACDEFGHIKLMNPQRSTVWY" * 10)[:L]
        seqs.append(seq)
        hiddens.append(torch.randn(L, embed_dim))
        writer.append(sequence_checksum(seq), hiddens[-1])
    writer.finalize()
    reader = DedupESMCacheReader(str(tmp_path), "pool")
    assert reader.embed_dim == embed_dim
    for seq, ref in zip(seqs, hiddens):
        rows = reader.rows(sequence_checksum(seq))
        back = torch.from_numpy(np.array(rows, copy=True)).view(torch.bfloat16)
        assert torch.equal(back, ref.to(torch.bfloat16))
    with pytest.raises(KeyError):
        reader.rows(sequence_checksum("WWWWWWWW"))


def test_extract_pool_with_mock_model(sidecar, tmp_path):
    cfg = _cfg(tmp_path)
    cache_dir = tmp_path / "cache"
    embed_dim = 24
    spec = EmbedderSpec(name="fake", model_id="fake-embedder",
                        embed_dim=embed_dim, repr_layer=2, backend="fake")

    class _FakeEmbedder(ProteinEmbedder):
        def __init__(self, spec):
            super().__init__(spec, torch.device("cpu"))

        def embed_batch(self, seqs):
            return [torch.randn(len(s), self.embed_dim) for s in seqs]

    extract_pool(_FakeEmbedder(spec), cfg, "train", "pool",
                 cache_dir=str(cache_dir))
    reader = open_cache_reader(str(cache_dir), "pool")
    assert reader.embed_dim == embed_dim
    assert reader.meta["layer"] == 2
    assert reader.meta["model"] == "fake-embedder"
    ds = ProteinFlowMonomerDataset(cfg, "train")
    for i in range(len(ds)):
        rows = reader.rows(sequence_checksum(ds.sequence(i)))
        assert rows.shape == (ds.get_length(i), embed_dim)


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


def test_resolve_split_filters_uses_eval_filters_for_test() -> None:
    cfg = Config()
    cfg.data.max_len = 512
    cfg.data.min_len = 30
    cfg.data.monomers_only = False
    cfg.data.val_monomers_only = True
    cfg.data.val_max_len = 128
    cfg.data.max_missing_frac = 0.1
    valid = resolve_split_filters(cfg, "valid")
    test = resolve_split_filters(cfg, "test")
    train = resolve_split_filters(cfg, "train")
    assert valid == test
    assert test["monomers_only"] is True
    assert test["max_len"] == 128
    assert test["min_len"] == 30
    assert train["monomers_only"] is False
    assert train["max_len"] == 512
    assert is_eval_split(cfg, "valid") and is_eval_split(cfg, "test")
    assert not is_eval_split(cfg, "train")
