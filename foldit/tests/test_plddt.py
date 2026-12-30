"""Tests for the reference-parity SF1 pLDDT head and training utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from foldit.cache import (
    DedupESMCacheWriter,
    cache_pool_name,
    open_cache_reader,
    sequence_checksum,
)
from foldit.metrics import per_residue_lddt_hard
from foldit.model import MiniSimpleFoldDiT
from foldit.plddt import (
    N_PLDDT_BINS,
    NDimRoPE,
    PlddtHeadSF1,
    RMSNorm,
    ReplayBuffer,
    _StandardTransformerBlock,
    _apply_ndim_rope,
    _lr_for_step,
    _rollout_batch_data,
    calibration_stats,
    evaluate_rollout_set,
    expected_plddt,
    finite_lddt_mask,
    lddt_to_bin,
    load_rollout_cache,
    masked_bin_cross_entropy,
    plddt_bin_centers,
    select_best_history_row,
    select_cohort_records,
    select_onthefly_records,
    select_replay_records,
    swiglu_hidden_dim,
)

from conftest import esm_dim_for, make_cfg, write_sidecar


def _small_sf1() -> PlddtHeadSF1:
    return PlddtHeadSF1(
        flow_dim=32, d_model=64, n_heads=4, n_layers=4, ffn_hidden=128)


def test_plddt_bin_centers_and_expected_value() -> None:
    centers = plddt_bin_centers()
    assert centers.shape == (N_PLDDT_BINS,)
    np.testing.assert_allclose(
        centers[:3].numpy(), [0.01, 0.03, 0.05], atol=1e-6)
    np.testing.assert_allclose(centers[-1].item(), 0.99, atol=1e-6)
    logits = torch.zeros(2, 5, N_PLDDT_BINS)
    logits[0, 0, 32] = 50.0
    plddt = expected_plddt(logits)
    assert torch.isclose(plddt[0, 0], centers[32], atol=1e-6)
    assert torch.isclose(plddt[1, 2], torch.tensor(0.5), atol=1e-6)


def test_pure_masked_bin_cross_entropy() -> None:
    logits = torch.randn(2, 6, N_PLDDT_BINS, requires_grad=True)
    target = torch.rand(2, 6)
    valid = torch.ones(2, 6)
    valid[1, 4:] = 0.0
    loss = masked_bin_cross_entropy(logits, target, valid)
    bins = lddt_to_bin(target)
    log_probs = torch.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(-1, bins[..., None]).squeeze(-1)
    mask = valid > 0
    # Reference per-protein reduction (equal weight per protein).
    expected = torch.stack([
        nll[0][mask[0]].mean(),
        nll[1][mask[1]].mean(),
    ]).mean()
    assert torch.isclose(loss, expected, atol=1e-6)
    loss.backward()
    assert logits.grad is not None
    assert (logits.grad[1, 4:] == 0).all()


def test_sf1_architecture_is_four_standard_transformer_blocks() -> None:
    head = _small_sf1()
    assert head.n_layers == 4
    assert len(head.blocks) == 4
    assert all(isinstance(b, _StandardTransformerBlock)
               for b in head.blocks)
    for block in head.blocks:
        names = {name for name, _ in block.named_modules()}
        assert not any("ada" in name for name in names)
        # Reference SimpleFold v1 TransformerBlock / attention details.
        assert isinstance(block.norm1, torch.nn.LayerNorm)
        assert isinstance(block.norm2, torch.nn.LayerNorm)
        assert block.norm1.elementwise_affine is False
        assert block.norm2.elementwise_affine is False
        assert block.norm1.eps == 1e-6
        assert block.qkv.bias is None
        assert block.attn_out.bias is not None
        assert isinstance(block.q_norm, RMSNorm)
        assert isinstance(block.k_norm, RMSNorm)
        assert block.ff_down.bias is not None
    head_layers = list(head.to_plddt_logits)
    assert isinstance(head_layers[0], torch.nn.Linear)
    assert isinstance(head_layers[1], torch.nn.LayerNorm)
    assert isinstance(head_layers[2], torch.nn.SiLU)
    assert isinstance(head_layers[3], torch.nn.Linear)
    valid = torch.ones(2, 12)
    valid[1, 9:] = 0
    h_flow = torch.randn(2, 12, 32)
    logits = head(h_flow, valid)
    assert logits.shape == (2, 12, N_PLDDT_BINS)
    assert (logits[1, 9:] == 0).all()
    assert torch.isfinite(logits).all()


def test_default_ffn_width_matches_reference_swiglu() -> None:
    assert swiglu_hidden_dim(64) == 256
    assert swiglu_hidden_dim(256) == 768
    assert swiglu_hidden_dim(1536) == 4096
    sf1 = PlddtHeadSF1(flow_dim=32, d_model=64, n_heads=4, n_layers=1)
    assert sf1.ffn_hidden == 256


def test_ndim_rope_matches_reference_complex_rotation() -> None:
    torch.manual_seed(0)
    N, H, L, D = 2, 3, 7, 16
    A = 4
    bases = [2000.0, 10.0, 10.0, 10.0]
    rope = NDimRoPE(D, A, bases)
    pos = torch.stack(
        [torch.arange(L).float()] + [torch.ones(L)] * 3, dim=-1)
    xq = torch.randn(N, H, L, D)
    cos, sin = rope.cos_sin(pos, xq.dtype)
    got = _apply_ndim_rope(xq, cos, sin)
    # Apple reference: 1-D RoPE frequency schedule per axis, complex pairs.
    dims_per_axis = D // A
    exps = torch.arange(0, dims_per_axis, 2).float() / dims_per_axis
    freqs = 1.0 / (torch.tensor(bases)[:, None] ** exps[None, :])
    parts = []
    for a in range(A):
        angles = pos[:, a][:, None] * freqs[a][None, :]
        fc = torch.polar(torch.ones_like(angles), angles)
        parts.append(fc.view(1, L, -1))
    fc = torch.cat(parts, dim=-1).repeat(N, 1, 1).unsqueeze(1)
    q_c = torch.view_as_complex(xq.reshape(N, H, L, D // 2, 2))
    expected = torch.view_as_real(q_c * fc).flatten(-2)
    assert torch.allclose(got, expected, atol=1e-6)


def test_calibration_stats_and_ece() -> None:
    pred = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
    target = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
    mask = np.ones(5)
    stats = calibration_stats(pred, target, mask, n_bins=10)
    assert stats["n"] == 5
    assert stats["mae"] == 0.0
    assert stats["rmse"] == 0.0
    assert stats["ece"] == 0.0
    assert len(stats["bins"]) == 10
    pred2 = np.array([0.2, 0.8])
    target2 = np.array([0.5, 0.5])
    stats2 = calibration_stats(pred2, target2, n_bins=10)
    assert abs(stats2["ece"] - 0.3) < 1e-9
    assert abs(stats2["mae"] - 0.3) < 1e-9


def test_return_latents_returns_enc_and_flow_dict() -> None:
    cfg = make_cfg()
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    B, L = 2, 16
    valid = torch.ones(B, L)
    valid[1, 12:] = 0.0
    esm = torch.randn(B, L, esm_dim_for(cfg)).to(torch.bfloat16)
    enc = model.encode_sequence(esm, valid)
    x_t = torch.randn(B, L, 3)
    t = torch.rand(B) * 0.9 + 0.05
    with torch.no_grad():
        out = model(enc, x_t, t, valid)
        out2, latents = model(
            enc, x_t, t, valid, return_latents=True)
    assert torch.equal(out["velocity"], out2["velocity"])
    assert torch.equal(out["latents"], out2["latents"])
    assert set(latents) == {"enc", "flow"}
    assert latents["enc"].shape == enc.shape
    assert latents["flow"].shape == enc.shape
    assert torch.equal(latents["flow"], out["latents"])
    assert (latents["enc"][1, 12:] == 0).all()


def _synthetic_train_records(n: int = 30) -> list[dict]:
    records = []
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    for i in range(n):
        length = 30 + (i % 5)
        seq = (alphabet * ((length // 20) + 1))[:length]
        records.append({
            "file": f"tr{i}-1.pickle",
            "chain": "A",
            "n_chains_biounit": 1,
            "class": "x",
            "cluster": f"c{i}",
            "seq": seq,
            "length": length,
            "missing": 0,
            "missing_frac": 0.0,
            "finite": True,
            "unbroken": True,
            "offset": i * 100,
        })
    return records


def test_cohort_selection_is_cluster_disjoint_and_leak_free() -> None:
    train = _synthetic_train_records(30)
    # Add a multi-member cluster and a record duplicating a valid sequence.
    train[0]["cluster"] = "multi"
    train[1]["cluster"] = "multi"
    valid = [{
        "file": "va0-1.pickle",
        "chain": "A",
        "n_chains_biounit": 1,
        "class": "x",
        "cluster": "vc0",
        "seq": train[2]["seq"],
        "length": train[2]["length"],
        "missing": 0,
        "missing_frac": 0.0,
        "finite": True,
        "unbroken": True,
        "offset": 0,
    }]
    from foldit.plddt import _sequence_hash

    present = {_sequence_hash(r["seq"]) for r in train}
    tr_split, val_split, stats = select_cohort_records(
        train, valid, present, seed=42, n_total=12, n_val=4)
    assert len(tr_split) == 8
    assert len(val_split) == 4
    assert stats["n_train"] == 8
    assert stats["n_internal_val"] == 4
    assert stats["cluster_overlap_count"] == 0
    assert stats["valid_id_overlap"] == 0
    assert stats["valid_sequence_overlap"] == 0
    assert stats["test_split_read"] is False
    tr_clusters = {r["cluster"] for r in tr_split}
    va_clusters = {r["cluster"] for r in val_split}
    assert not (tr_clusters & va_clusters)
    valid_seqs = {r["seq"] for r in valid}
    valid_ids = {(r["file"], r["chain"]) for r in valid}
    for rec in tr_split + val_split:
        assert rec["seq"] not in valid_seqs
        assert (rec["file"], rec["chain"]) not in valid_ids
    again_tr, again_val, again_stats = select_cohort_records(
        train, valid, present, seed=42, n_total=12, n_val=4)
    assert [r["file"] for r in again_tr] == [
        r["file"] for r in tr_split]
    assert [r["file"] for r in again_val] == [
        r["file"] for r in val_split]
    assert again_stats == stats


def test_rollout_cache_batching_roundtrip(tmp_path: Path) -> None:
    total = 5
    dim = 8
    cache_dir = tmp_path / "rollout_cache"
    cache_dir.mkdir(parents=True)
    coords = np.arange(total * 3, dtype=np.float32).reshape(total, 3)
    lddt = np.linspace(0.1, 0.9, total).astype(np.float32)
    valid = np.ones(total, dtype=np.uint8)
    h_enc = np.ones((total, dim), dtype=np.float16) * 2.0
    h_flow = np.ones((total, dim), dtype=np.float16) * 3.0
    coords.tofile(cache_dir / "coords_pred.bin")
    lddt.tofile(cache_dir / "lddt_true.bin")
    valid.tofile(cache_dir / "valid.bin")
    h_enc.tofile(cache_dir / "h_enc.bin")
    h_flow.tofile(cache_dir / "h_flow.bin")
    records = [
        {"index": 0, "split": "train", "offset": 0, "length": 2},
        {"index": 1, "split": "train", "offset": 2, "length": 3},
        {"index": 2, "split": "internal_val", "offset": 0, "length": 2},
        {"index": 3, "split": "internal_val", "offset": 2, "length": 3},
    ]
    manifest = {
        "total_rows": total,
        "files": {
            "coords_pred": "coords_pred.bin",
            "lddt_true": "lddt_true.bin",
            "valid": "valid.bin",
            "h_enc": "h_enc.bin",
            "h_flow": "h_flow.bin",
        },
        "dtypes": {
            "coords_pred": "float32", "lddt_true": "float32",
            "valid": "uint8", "h_enc": "float16", "h_flow": "float16",
        },
        "records": records,
    }
    (cache_dir / "rollout_manifest.json").write_text(json.dumps(manifest))
    data = load_rollout_cache(cache_dir)
    assert data["enc_dim"] == dim and data["flow_dim"] == dim
    assert len(data["splits"]["train"]) == 2
    assert len(data["splits"]["internal_val"]) == 2
    from foldit.plddt import collide_rollout_batch

    batch = collide_rollout_batch(
        data, data["splits"]["train"], [0, 1])
    assert batch["coords"].shape == (2, 3, 3)
    assert batch["valid"].shape == (2, 3)
    assert batch["h_enc"].shape == (2, 3, dim)
    assert torch.allclose(batch["coords"][0, :2],
                          torch.from_numpy(coords[:2]))
    assert torch.allclose(batch["h_flow"][1, :3].float(),
                          torch.from_numpy(h_flow[2:5].astype(
                              np.float32)))


def test_no_rbf_geometry_or_mse_term_in_heads() -> None:
    # The updated heads use pure 50-bin CE and no explicit RBF features.
    import foldit.plddt as plddt_mod

    source = Path(plddt_mod.__file__).read_text()
    assert "rbf" not in source.lower()
    assert "0.1 * mse" not in source.lower()
    assert "masked_bin_cross_entropy" in source


def test_local_lddt_truth_compat_helper() -> None:
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(8, 3))
    true = rng.normal(size=(8, 3))
    valid = np.ones(8, dtype=np.float32)
    lddt = per_residue_lddt_hard(pred, true, valid)
    assert lddt.shape == (8,)
    assert np.isfinite(lddt).all()


def test_masked_bin_cross_entropy_excludes_nonfinite_targets() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, N_PLDDT_BINS, requires_grad=True)
    target = torch.rand(2, 5)
    target[0, 2] = float("nan")
    valid = torch.ones(2, 5)
    mask = finite_lddt_mask(valid, target)
    assert not bool(mask[0, 2])
    assert int(mask.sum()) == 9
    loss = masked_bin_cross_entropy(logits, target, valid)
    safe = torch.nan_to_num(target, nan=0.0)
    bins = lddt_to_bin(safe)
    log_probs = torch.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(-1, bins[..., None]).squeeze(-1)
    per_row = torch.stack([
        nll[0][mask[0]].mean(), nll[1][mask[1]].mean()])
    assert torch.isclose(loss, per_row.mean(), atol=1e-6)
    loss.backward()
    assert logits.grad is not None
    assert (logits.grad[0, 2] == 0).all()


def test_select_onthefly_records_reuses_prior_internal_val() -> None:
    train = _synthetic_train_records(420)
    prior = [
        {"file": r["file"], "chain": r["chain"],
         "length": r["length"]}
        for r in train[:400]
    ]
    train_split, val_split, stats = select_onthefly_records(
        train, [], None, prior, seed=42)
    assert len(val_split) == 400
    assert len(train_split) == 20
    assert stats["n_train"] == 20
    assert stats["n_internal_val"] == 400
    assert stats["test_split_read"] is False
    assert {r["file"] for r in val_split} == {
        r["file"] for r in prior}
    assert not (
        {r["file"] for r in train_split}
        & {r["file"] for r in val_split})


def test_rollout_step_shapes_and_determinism(
    tmp_path: Path, monkeypatch
) -> None:
    import foldit.plddt as plddt_mod

    cfg = make_cfg()
    cfg.data.parsed_dir = str(tmp_path / "parsed")
    cfg.data.min_len = 30
    cfg.data.max_len = 48
    cfg.cache.dir = str(tmp_path / "cache")
    cfg.cache.min_free_gb = 0.0
    cfg.training.amp = False
    parsed = write_sidecar(tmp_path, "train", [40, 48])
    meta = json.loads((parsed / "train_meta.json").read_text())
    records = meta["records"]
    embed_dim = esm_dim_for(cfg)
    pool = cache_pool_name(cfg, "train")
    writer = DedupESMCacheWriter(
        str(tmp_path / "cache"), pool, embed_dim=embed_dim)
    for rec in records:
        writer.append(
            sequence_checksum(rec["seq"]),
            torch.zeros(int(rec["length"]), embed_dim))
    writer.finalize()
    reader = open_cache_reader(str(tmp_path / "cache"), pool)
    torch.manual_seed(0)
    model = MiniSimpleFoldDiT(cfg).eval()
    device = torch.device("cpu")
    monkeypatch.setattr(plddt_mod, "ROLLOUT_STEPS", 2)

    def _run(seed: int) -> dict:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        return _rollout_batch_data(
            cfg, model, records, parsed_root=parsed, reader=reader,
            num_samples=2, generator=gen, device=device)

    out_a = _run(7)
    out_b = _run(7)
    assert out_a["h_flow"].shape == (2, 2, 48, cfg.model.d_model)
    assert out_a["lddt"].shape == (2, 2, 48)
    assert out_a["valid"].shape == (2, 2, 48)
    assert np.array_equal(out_a["h_flow"], out_b["h_flow"])
    assert np.array_equal(out_a["lddt"], out_b["lddt"])
    assert out_a["valid"].sum() > 0
    assert np.isfinite(out_a["h_flow"]).all()
    assert out_a["mask_no_match_nan_count"] >= 0


def test_evaluate_rollout_set_excludes_nan_targets() -> None:
    head = _small_sf1()
    h_flow = torch.randn(2, 6, 32).numpy()
    lddt = torch.rand(2, 6).numpy()
    valid = np.ones((2, 6), dtype=np.uint8)
    lddt[0, 2] = np.nan
    res = evaluate_rollout_set(
        head,
        {"h_flow": h_flow, "lddt": lddt, "valid": valid},
        device=torch.device("cpu"))
    assert res["n_residues"] == 11
    for key in ("ce_nats", "mae", "rmse", "ece", "spearman"):
        assert np.isfinite(res[key])
    assert "protein_rho" in res


def test_replay_buffer_fifo_eviction_and_sampling() -> None:
    buf = ReplayBuffer(3, max_len=5, d_model=2)
    assert len(buf) == 0
    assert buf.memory_bytes > 0
    first = np.ones((2, 5, 2), dtype=np.float32)
    lddt1 = np.full((2, 5), 0.25, dtype=np.float32)
    valid1 = np.ones((2, 5), dtype=np.uint8)
    valid1[1, 3] = 0
    buf.add_batch(first, lddt1, valid1, lengths=[3, 4])
    assert len(buf) == 2
    assert buf.residue_index[0].tolist() == [0, 1, 2, -1, -1]
    assert buf.residue_index[1].tolist() == [0, 1, 2, 3, -1]
    assert not bool(buf.valid[1, 3])
    second = np.full((2, 5, 2), 7.0, dtype=np.float32)
    buf.add_batch(
        second, np.full((2, 5), 0.75, dtype=np.float32),
        np.ones((2, 5), dtype=bool), lengths=[2, 2])
    # FIFO: slot 0 held the oldest rollout and is overwritten first.
    assert len(buf) == 3
    assert torch.allclose(
        buf.h_flow[0][:2].float(), torch.full((2, 2), 7.0))
    assert buf.residue_index[0].tolist() == [0, 1, -1, -1, -1]
    assert float(buf.lddt[0, 0]) == np.float16(0.75)
    g1 = torch.Generator().manual_seed(3)
    g2 = torch.Generator().manual_seed(3)
    out_a = buf.sample_batch(4, generator=g1)
    out_b = buf.sample_batch(4, generator=g2)
    assert out_a["h_flow"].shape == (4, 5, 2)
    assert out_a["lddt"].shape == (4, 5)
    assert out_a["valid"].shape == (4, 5)
    assert out_a["residue_index"].shape == (4, 5)
    assert torch.equal(out_a["residue_index"], out_b["residue_index"])


def test_select_replay_records_excludes_id_clusters() -> None:
    train = _synthetic_train_records(12)
    train[0]["cluster"] = "idc"
    train[1]["cluster"] = "idc"
    id_records = [dict(train[0]), dict(train[2])]
    train_split, valid_split, id_split, stats = select_replay_records(
        train, [], id_records, None, seed=1)
    assert len(id_split) == 2
    assert len(valid_split) == 0
    kept = {r["file"] for r in train_split}
    for rec in train[:3]:
        assert rec["file"] not in kept
    assert stats["n_train"] == len(train_split)
    assert stats["n_train_excluded_by_id_cluster"] == 3
    assert stats["id_id_overlap"] == 0
    assert stats["id_sequence_overlap"] == 0
    assert stats["id_cluster_overlap"] == 0
    assert stats["test_split_read"] is False
    train_clusters = {r["cluster"] for r in train_split}
    id_clusters = {r["cluster"] for r in id_split}
    assert not (train_clusters & id_clusters)
    id_seqs = {r["seq"] for r in id_split}
    assert not ({r["seq"] for r in train_split} & id_seqs)


def test_post_warmup_checkpoint_selection_gating() -> None:
    history = [
        {"step": 250, "valid_ce": 0.5, "id_ce": 1.9},
        {"step": 500, "valid_ce": 1.2, "id_ce": 2.8},
        {"step": 750, "valid_ce": 2.0, "id_ce": 2.2},
        {"step": 1000, "valid_ce": 1.8, "id_ce": 2.0},
    ]
    # Default selection uses disjoint id_diag CE, never OOD valid CE.
    row = select_best_history_row(history, min_step=500)
    assert row is not None and row["step"] == 1000
    assert row["id_ce"] == 2.0
    early = select_best_history_row(history, min_step=250)
    assert early is not None and early["step"] == 250
    legacy = select_best_history_row(
        history, min_step=500, metric="valid_ce")
    assert legacy is not None and legacy["step"] == 500


def test_lr_schedule_warmup_and_cosine_endpoints() -> None:
    base, total, warmup = 1e-4, 4500, 300
    kwargs = {"warmup_steps": warmup, "min_lr_ratio": 0.01}
    assert np.isclose(
        _lr_for_step(0, total, base, **kwargs), 1e-6)
    assert np.isclose(
        _lr_for_step(warmup, total, base, **kwargs), base)
    assert np.isclose(
        _lr_for_step(total, total, base, **kwargs), 1e-6)
