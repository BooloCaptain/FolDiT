"""Tests for locked-mask MC Dropout context and deterministic virtual masks."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from foldit import config as config_module
from foldit import mc_dropout as mc
from foldit.mc_dropout import (
    LockedMCDropoutContext,
    _build_parser,
    audit_dropout,
    dropout_modules,
)
from foldit.model import MiniSimpleFoldDiT

from conftest import esm_dim_for, make_cfg


def _dropout_cfg(p: float = 0.5) -> object:
    cfg = make_cfg()
    cfg.model.dropout = p
    cfg.model.esm_dropout = p
    return cfg


def _eval_inputs(cfg, seed: int = 0):
    torch.manual_seed(seed)
    B, L = 2, 16
    valid = torch.ones(B, L)
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    x_t = torch.randn(B, L, 3)
    t = torch.rand(B) * 0.8 + 0.1
    return esm, x_t, t, valid


def test_same_seed_is_bit_identical_and_different_seed_differs() -> None:
    cfg = _dropout_cfg(0.5)
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    esm, x_t, t, valid = _eval_inputs(cfg)
    with torch.no_grad():
        with LockedMCDropoutContext(model, 123):
            enc_a = model.encode_sequence(esm, valid)
            lat_a = model(enc_a, x_t, t, valid)["latents"]
            enc_b = model.encode_sequence(esm, valid)
            lat_b = model(enc_b, x_t, t, valid)["latents"]
        assert torch.equal(enc_a, enc_b)
        assert torch.equal(lat_a, lat_b)
        with LockedMCDropoutContext(model, 124):
            enc_c = model.encode_sequence(esm, valid)
            lat_c = model(enc_c, x_t, t, valid)["latents"]
        assert not torch.equal(lat_a, lat_c)


def test_all_batch_rows_share_exact_locked_mask() -> None:
    class DropOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.drop(x)

    model = DropOnly().eval()
    K, D = 8, 32
    x = torch.ones(K, D)
    with LockedMCDropoutContext(model, 7) as ctx:
        y1 = model(x)
        y2 = model(x)
    assert torch.equal(y1, y2)
    # Broadcast over the batch axis: every row receives the same mask.
    assert torch.equal(y1[0].expand_as(y1), y1)
    assert torch.equal(y1, y1[0].expand_as(y1))
    # Inverted dropout scaling preserves the expectation (mask is 0 or 2).
    assert set(torch.unique(y1).tolist()).issubset({0.0, 2.0})
    mask_keys = list(ctx.masks.keys())
    assert len(mask_keys) == 1
    _, shape = mask_keys[0]
    assert shape == (D,)


def test_context_keeps_eval_and_restores_state_without_hooks() -> None:
    cfg = _dropout_cfg(0.5)
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg)
    esm, x_t, t, valid = _eval_inputs(cfg)
    model.eval()
    with torch.no_grad():
        baseline = model(model.encode_sequence(esm, valid), x_t, t,
                         valid)["velocity"]
    model.train()
    assert all(module.training for module in model.modules())
    with LockedMCDropoutContext(model, 99):
        assert not any(module.training for module in model.modules())
        # Dropout sites are the only layers receiving locked masks.
        assert len(dropout_modules(model)) == (
            cfg.model.n_enc_layers + cfg.model.n_dec_layers + 1)
    assert all(module.training for module in model.modules())
    model.eval()
    assert not any(module.training for module in model.modules())
    with torch.no_grad():
        restored = model(model.encode_sequence(esm, valid), x_t, t,
                         valid)["velocity"]
    assert torch.equal(baseline, restored)
    for module in model.modules():
        assert len(module._forward_hooks) == 0


def test_audit_covers_esm_and_block_dropouts() -> None:
    cfg = _dropout_cfg(0.05)
    cfg.model.esm_dropout = 0.1
    model = MiniSimpleFoldDiT(cfg)
    audit = audit_dropout(model)
    paths = {item["path"] for item in audit["modules"]}
    assert "esm_drop" in paths
    assert audit["n_dropout_modules"] == (
        cfg.model.n_enc_layers + cfg.model.n_dec_layers + 1)
    assert any(item["p"] == 0.1 for item in audit["modules"])
    expected = cfg.model.n_enc_layers + cfg.model.n_dec_layers
    assert sum(1 for item in audit["modules"]
               if item["p"] == 0.05) == expected
    assert isinstance(model.esm_drop, nn.Dropout)
    assert model.esm_drop.p == 0.1


def test_mc_dropout_parser_uses_normalized_flags() -> None:
    args = _build_parser().parse_args([
        "--config", "cfg.yaml", "--checkpoint", "best.pt",
        "--out-dir", "out", "--num-members", "3",
        "--num-samples", "15", "--skip-analysis",
    ])
    assert args.out_dir == Path("out")
    assert args.num_members == 3
    assert args.num_samples == 15
    assert args.skip_analysis is True
    assert args.batch_size == 8
    assert args.max_batch_sequences == 500


def test_mc_dropout_cli_runs_analysis_unless_skipped(
    tmp_path, monkeypatch
) -> None:
    cfg = make_cfg()
    monkeypatch.setattr(config_module, "load_config", lambda _: cfg)
    archives = [tmp_path / "out" / "model_00" / "samples.npz"]
    monkeypatch.setattr(mc, "run_mc_dropout_eval", lambda *a, **k: archives)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        mc.subprocess, "run", lambda cmd, **kw: calls.append(list(cmd)))
    out_dir = tmp_path / "out"
    mc.main([
        "--config", "cfg.yaml", "--checkpoint", "best.pt",
        "--out-dir", str(out_dir), "--num-members", "3",
        "--num-samples", "15", "--split", "valid",
    ])
    assert len(calls) == 2
    ens_cmd, cal_cmd = calls
    assert ens_cmd[:3] == [mc.sys.executable, "-m", "foldit.ensemble"]
    assert "--report-only" in ens_cmd
    assert "--out-dir" in ens_cmd
    assert cal_cmd[:3] == [mc.sys.executable, "-m", "foldit.calibration"]
    assert "--out-dir" in cal_cmd
    assert "--manifest" not in cal_cmd
    calls.clear()
    mc.main([
        "--config", "cfg.yaml", "--checkpoint", "best.pt",
        "--out-dir", str(out_dir), "--skip-analysis",
    ])
    assert calls == []
