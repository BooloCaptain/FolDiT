"""Tests for the paper-parity pLDDT heads and train-only cohort split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from foldit.metrics import per_residue_lddt_hard
from foldit.model import MiniSimpleFoldDiT
from foldit.plddt import (
    DIST_BIN_MAX,
    DIST_BIN_MIN,
    DIST_BIN_STEP,
    N_DIST_BINS,
    N_DIST_CLASSES,
    N_PLDDT_BINS,
    NDimRoPE,
    PlddtHeadSF1,
    PlddtHeadSF2,
    RMSNorm,
    _PairTransition,
    _StandardTransformerBlock,
    _TriangleMultiplication,
    _apply_ndim_rope,
    calibration_stats,
    expected_plddt,
    lddt_to_bin,
    load_rollout_cache,
    masked_bin_cross_entropy,
    pair_distance_onehot,
    plddt_bin_centers,
    select_cohort_records,
    swiglu_hidden_dim,
)

from conftest import esm_dim_for, make_cfg


def _small_sf1() -> PlddtHeadSF1:
    return PlddtHeadSF1(
        flow_dim=32, d_model=64, n_heads=4, n_layers=4, ffn_hidden=128)


def _small_sf2() -> PlddtHeadSF2:
    return PlddtHeadSF2(
        enc_dim=32, flow_dim=32, d_s=64, c_z=64, n_heads=4, n_layers=4,
        ffn_hidden=128)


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
    sf2 = PlddtHeadSF2(
        enc_dim=32, flow_dim=32, d_s=64, c_z=64, n_heads=4, n_layers=1)
    assert sf2.ffn_hidden == 256


def test_pair_distance_onehot_bins_and_mask() -> None:
    coords = torch.zeros(1, 4, 3)
    coords[0, 1] = torch.tensor([5.0, 0.0, 0.0])
    coords[0, 2] = torch.tensor([0.0, 60.0, 0.0])
    valid = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    onehot, pair_mask = pair_distance_onehot(coords, valid)
    assert onehot.shape == (1, 4, 4, N_DIST_CLASSES)
    assert pair_mask.shape == (1, 4, 4)
    assert not pair_mask[0, :, 3].any()
    assert not pair_mask[0, 3, :].any()
    thresholds = torch.arange(DIST_BIN_MIN, DIST_BIN_MAX, DIST_BIN_STEP)
    assert thresholds.numel() == N_DIST_BINS
    expected_bin = int((torch.tensor(5.0) > thresholds).sum())
    assert onehot[0, 0, 1].argmax().item() == expected_bin
    assert onehot[0, 0, 1].sum().item() == 1.0
    # Distance above the upper edge lands in the final class.
    assert onehot[0, 0, 2].argmax().item() == N_DIST_CLASSES - 1
    assert (onehot[0, :, 3] == 0).all()


def test_sf2_pair_track_outer_sum_triangle_and_invariance() -> None:
    torch.manual_seed(0)
    head = _small_sf2()
    assert head.c_z == 64
    assert head.dist_proj.in_features == N_DIST_CLASSES
    assert head.n_layers == 4
    assert len(head.blocks) == 4
    for block in head.blocks:
        assert hasattr(block, "tri_out")
        assert hasattr(block, "tri_in")
        assert hasattr(block.tri_out, "gate_a")
        assert hasattr(block.tri_out, "gate_b")
        assert hasattr(block.tri_out, "norm_out")
        assert block.tri_out.gate_a.bias is None
        assert block.tri_out.proj_a.bias is None
        assert block.tri_out.proj_out.bias is None
        assert block.q_norm.__class__ is RMSNorm
        assert block.pair_bias.bias is None
        assert block.s_norm1.elementwise_affine is False
        assert isinstance(block.pair_transition, _PairTransition)
    B, L, D = 2, 10, 32
    h_enc = torch.randn(B, L, D)
    h_flow = torch.randn(B, L, D)
    coords = torch.randn(B, L, 3) * 4.0
    valid = torch.ones(B, L)
    valid[1, 8:] = 0.0

    s = head.build_sequence_state(h_enc, h_flow, valid)
    z = head.build_pair_representation(s, coords, valid)
    assert z.shape == (B, L, L, 64)
    pair_mask = valid[:, :, None] > 0
    pair_mask = pair_mask & (valid[:, None, :] > 0)
    assert (z[~pair_mask] == 0).all()
    # Rotation / reflection invariance of the pair representation.
    Q, _ = torch.linalg.qr(torch.randn(3, 3))
    z_rot = head.build_pair_representation(s, coords @ Q.T, valid)
    assert torch.allclose(z, z_rot, atol=1e-5)
    # Rank-64 outer sum structure when the distance projection is zero.
    with torch.no_grad():
        head.dist_proj.weight.zero_()
    z_rank = head.build_pair_representation(s, coords, valid)
    expected_rank = (
        head.pair_sum_a(s)[:, :, None, :]
        + head.pair_sum_b(s)[:, None, :, :])
    expected_rank = expected_rank * pair_mask[..., None].float()
    assert torch.allclose(z_rank, expected_rank, atol=1e-6)
    # Mask invariance: padding with junk residues leaves valid logits intact.
    logits = head(h_enc, h_flow, coords, valid)
    extra = 6
    h_enc_pad = torch.cat(
        [h_enc, torch.randn(B, extra, D)], dim=1)
    h_flow_pad = torch.cat(
        [h_flow, torch.randn(B, extra, D)], dim=1)
    coords_pad = torch.cat(
        [coords, torch.randn(B, extra, 3) * 6.0], dim=1)
    valid_pad = torch.cat(
        [valid, torch.zeros(B, extra)], dim=1)
    logits_pad = head(h_enc_pad, h_flow_pad, coords_pad, valid_pad)
    assert torch.allclose(logits, logits_pad[:, :L], atol=1e-5)
    assert (logits_pad[1, 8:] == 0).all()
    assert torch.isfinite(logits).all()
    # Triangle update produces a finite masked delta.
    z_before = z.clone()
    zm = head.build_pair_representation(s, coords, valid)
    m = pair_mask
    delta = head.blocks[0].tri_out(zm, m)
    assert delta.shape == zm.shape
    assert torch.isfinite(delta).all()
    assert (delta[~m] == 0).all()
    assert z_before.shape == delta.shape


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


def test_triangle_multiplication_matches_reference_formula() -> None:
    torch.manual_seed(0)
    c_z = 8
    tri = _TriangleMultiplication(c_z, outgoing=True)
    z = torch.randn(2, 5, 5, c_z)
    mask = torch.ones(2, 5, 5, dtype=torch.bool)
    got = tri(z, mask)
    z_in = tri.norm_in(z)
    a = torch.sigmoid(tri.gate_a(z_in)) * tri.proj_a(z_in)
    b = torch.sigmoid(tri.gate_b(z_in)) * tri.proj_b(z_in)
    out = torch.einsum("bikc,bjkc->bijc", a, b)
    expected = torch.sigmoid(tri.gate_out(z_in)) * tri.proj_out(
        tri.norm_out(out))
    assert torch.allclose(got, expected, atol=1e-6)


def test_sf2_block_order_is_sequence_then_pair_update_then_triangles() -> None:
    torch.manual_seed(0)
    head = _small_sf2()
    block = head.blocks[0]
    order: list[str] = []
    block.s2z_proj.register_forward_hook(lambda *a: order.append("s2z"))
    block.tri_out.register_forward_hook(lambda *a: order.append("tri_out"))
    block.tri_in.register_forward_hook(lambda *a: order.append("tri_in"))
    block.pair_transition.register_forward_hook(
        lambda *a: order.append("pair_transition"))
    B, L, D = 2, 8, 32
    h_enc = torch.randn(B, L, D)
    h_flow = torch.randn(B, L, D)
    coords = torch.randn(B, L, 3) * 4.0
    valid = torch.ones(B, L)
    head(h_enc, h_flow, coords, valid)
    assert order[:4] == [
        "s2z", "tri_out", "tri_in", "pair_transition"]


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
