"""Embedder registry, cache signatures, and ESMC adapter smoke tests."""

from __future__ import annotations

import pytest
import torch

from foldit.cache import cache_pool_name, cache_signature
from foldit.config import CacheConfig
from foldit.embedders import (
    EMBEDDER_SPECS, EmbedderSpec, ESMCEmbedder, resolve_embedder_spec,
)
from foldit.model import MiniSimpleFoldDiT

from conftest import make_cfg


def test_registry_specs():
    assert EMBEDDER_SPECS["esm2_3b"].embed_dim == 2560
    assert EMBEDDER_SPECS["esm2_3b"].repr_layer == 36
    assert EMBEDDER_SPECS["esmc_300m"].embed_dim == 960
    assert EMBEDDER_SPECS["esmc_300m"].repr_layer == 30
    assert EMBEDDER_SPECS["esmc_600m"].embed_dim == 1152
    assert EMBEDDER_SPECS["esmc_600m"].repr_layer == 36
    assert EMBEDDER_SPECS["esmc_6b"].embed_dim == 2560
    assert EMBEDDER_SPECS["esmc_6b"].repr_layer == 80


def test_unknown_embedder_rejected():
    with pytest.raises(ValueError):
        CacheConfig(embedder="does_not_exist")
    cfg = make_cfg()
    cfg.cache.embedder = "does_not_exist"
    with pytest.raises(ValueError):
        resolve_embedder_spec(cfg)


def test_embedder_selection_changes_cache_pool_name():
    cfg = make_cfg()
    default_name = cache_pool_name(cfg, "train")
    default_sig = cache_signature(cfg, "train")
    assert default_sig["model"] == "esm2_t36_3B_UR50D"
    assert default_sig["embed_dim"] == 2560
    cfg.cache.embedder = "esmc_300m"
    assert cache_pool_name(cfg, "train") != default_name
    sig = cache_signature(cfg, "train")
    assert sig["model"] == "biohub/ESMC-300M-hf"
    assert sig["embed_dim"] == 960 and sig["layer"] == 30


def test_model_esm_width_follows_embedder_selection():
    cfg = make_cfg()
    assert MiniSimpleFoldDiT(cfg).esm_dim == 2560
    cfg.cache.embedder = "esmc_300m"
    assert MiniSimpleFoldDiT(cfg).esm_dim == 960


def test_esmc_embed_batch_slices_special_tokens():
    pytest.importorskip("transformers")
    from transformers import EsmcConfig, EsmcModel, EsmcTokenizer

    hidden = 32
    model = EsmcModel(EsmcConfig(
        vocab_size=64, hidden_size=hidden, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64)).eval()
    embedder = object.__new__(ESMCEmbedder)
    embedder.spec = EmbedderSpec(
        name="esmc_test", model_id="esmc_test", embed_dim=hidden,
        repr_layer=2, backend="esmc")
    embedder.device = torch.device("cpu")
    embedder.model = model
    embedder.tokenizer = EsmcTokenizer()
    seqs = ["ACDEFG", "MKLV"]
    out = embedder.embed_batch(seqs)
    assert [tuple(t.shape) for t in out] == [(6, hidden), (4, hidden)]
