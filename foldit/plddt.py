"""Reference-parity SimpleFold v1 pLDDT head (``ConfidenceModule``) and tools.

The sole pLDDT head (``PlddtHeadSF1``) follows the released SimpleFold
``simplefold1`` branch ``ConfidenceModule``: 4 pre-LN Transformer blocks over
the frozen flow-trunk latent ``h_flow`` at ``t = 1`` with non-affine
LayerNorm, RMSNorm on q/k after a 4-axis axial RoPE (base 100), ``qkv`` without
bias, and a SwiGLU MLP (``w2`` with bias). Logits are produced by
``Linear -> LayerNorm -> SiLU -> Linear`` into 50 equal-width lDDT bins
(centres 0.01, 0.03, ..., 0.99).

Training supports both a fixed train-only rollout cache (``train``) and
on-the-fly rollouts from the frozen trunk (``train-onthefly``) with a rolling
FIFO replay buffer (``plddt_sf1_replay``). Both use pure per-protein mean
50-bin cross-entropy with the SimpleFold ``mask_no_match`` validity filter
(residues without a neighbour within 15 A are excluded through
``valid & isfinite(lddt_true)``). The ``test`` split is never read, cached or
evaluated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import per_residue_lddt_hard, spearman
from .utils import read_json as _read_json
from .utils import utcnow as _utcnow
from .utils import write_json as _write_json

N_PLDDT_BINS = 50
DEFAULT_D_MODEL = 256
DEFAULT_N_HEADS = 4
DEFAULT_N_LAYERS = 4
MLP_RATIO = 4.0
FFN_MULTIPLE = 256
DEFAULT_FFN_HIDDEN: int | None = None
DEFAULT_ROPE_AXES = 4
SF1_ROPE_BASE = 100.0
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-2
DEFAULT_SEED = 42
COHORT_SIZE = 4000
INTERNAL_VAL_SIZE = 400
MIN_LEN = 30
MAX_LEN = 128
MAX_MISSING_FRAC = 0.10
# Locked sampling settings shared with evaluation (zero train/eval mismatch).
ROLLOUT_STEPS = 200
ROLLOUT_TAU = 1.0
ROLLOUT_ETA = 0.05
ROLLOUT_SAMPLER = "sde"
REPLAY_BUFFER_CAPACITY = 2048
REPLAY_PREFILL_BATCHES = 8
REPLAY_ROLLOUT_BATCHES = 450
REPLAY_STEPS_PER_BATCH = 10
REPLAY_EVAL_EVERY = 250
REPLAY_WARMUP_STEPS = 300
REPLAY_MIN_SELECT_STEP = 500
REPLAY_GRAD_CLIP = 2.0
REPLAY_SELECTION_METRIC = "id_ce"
REPLAY_SELECTION_LABELS = {
    "id_ce": "id_diag_ce50_nats",
    "valid_ce": "valid_ce50_nats",
}
VALID_SPLIT_SIZE = 174
ID_SUBSET_SIZE = 174


def swiglu_hidden_dim(
    d_model: int,
    mlp_ratio: float = MLP_RATIO,
    multiple_of: int = FFN_MULTIPLE,
) -> int:
    """Reference SwiGLU hidden width: 2/3 of the MLP expansion, rounded up."""
    hidden = int(2 * int(d_model * float(mlp_ratio)) / 3)
    return int(multiple_of) * (
        (hidden + int(multiple_of) - 1) // int(multiple_of))


# ---------------------------------------------------------------------------
# Distributional pLDDT math
# ---------------------------------------------------------------------------


def plddt_bin_centers(
    n_bins: int = N_PLDDT_BINS,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    centers = (torch.arange(n_bins, dtype=torch.float64) + 0.5) / n_bins
    return centers.to(device=device, dtype=dtype)


def lddt_to_bin(lddt: torch.Tensor, n_bins: int = N_PLDDT_BINS
                ) -> torch.Tensor:
    idx = torch.floor(lddt.float() * float(n_bins)).long()
    return idx.clamp(0, n_bins - 1)


def expected_plddt(
    logits: torch.Tensor,
    centers: torch.Tensor | None = None,
) -> torch.Tensor:
    if centers is None:
        centers = plddt_bin_centers(
            int(logits.shape[-1]), device=logits.device,
            dtype=logits.dtype)
    probs = torch.softmax(logits.float(), dim=-1)
    return (probs * centers.float()).sum(dim=-1)


def finite_lddt_mask(
    valid: torch.Tensor, lddt: torch.Tensor
) -> torch.Tensor:
    """SimpleFold ``mask_no_match`` filter: valid residues with finite lDDT."""
    return (valid > 0) & torch.isfinite(lddt)


def masked_bin_cross_entropy(
    logits: torch.Tensor,
    target_lddt: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Per-protein masked 50-bin cross-entropy (reference reduction).

    Residues whose canonical hard lDDT is unavailable (no neighbour within the
    15 A cutoff -> ``nan``) are excluded through ``finite_lddt_mask``. The
    SimpleFold reference divides each protein's NLL by its number of valid
    residues and then averages over the batch (equal protein weighting rather
    than pooling every residue).
    """
    mask = finite_lddt_mask(valid, target_lddt)
    if not mask.any():
        return logits.sum() * 0.0
    targets = lddt_to_bin(torch.nan_to_num(target_lddt, nan=0.0))
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    nll = -log_probs.gather(-1, targets[..., None]).squeeze(-1)
    mask_f = mask.to(nll.dtype)
    per_protein = (nll * mask_f).sum(dim=1) / mask_f.sum(
        dim=1).clamp_min(1.0)
    has_valid = mask.any(dim=1)
    return per_protein[has_valid].mean()


def cross_entropy_per_residue(
    logits: torch.Tensor,
    target_lddt: torch.Tensor,
) -> torch.Tensor:
    targets = lddt_to_bin(torch.nan_to_num(target_lddt, nan=0.0))
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    nll = -log_probs.gather(-1, targets[..., None]).squeeze(-1)
    return nll


def calibration_stats(
    pred: Any,
    target: Any,
    mask: Any = None,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """MAE, RMSE, 10-bin ECE and reliability-diagram bin statistics."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    if mask is not None:
        keep_mask = np.asarray(mask).reshape(-1) > 0
        p = p[keep_mask]
        t = t[keep_mask]
    keep = np.isfinite(p) & np.isfinite(t)
    p = np.clip(p[keep], 0.0, 1.0)
    t = t[keep]
    nan = float("nan")
    if p.size == 0:
        return {
            "n": 0, "mae": nan, "rmse": nan, "ece": nan, "bins": [],
        }
    err = p - t
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == int(n_bins) - 1:
            sel = (p >= lo) & (p <= hi)
        else:
            sel = (p >= lo) & (p < hi)
        count = int(sel.sum())
        if count == 0:
            bins.append({
                "bin": b + 1, "lower": lo, "upper": hi, "count": 0,
                "mean_pred": nan, "mean_true": nan, "mae": nan,
            })
            continue
        mean_pred = float(p[sel].mean())
        mean_true = float(t[sel].mean())
        ece += (count / p.size) * abs(mean_pred - mean_true)
        bins.append({
            "bin": b + 1,
            "lower": lo,
            "upper": hi,
            "count": count,
            "mean_pred": mean_pred,
            "mean_true": mean_true,
            "mae": float(np.abs(p[sel] - t[sel]).mean()),
        })
    return {
        "n": int(p.size),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "ece": float(ece),
        "bins": bins,
    }


# ---------------------------------------------------------------------------
# Transformer blocks and pLDDT head
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Reference SimpleFold RMSNorm (eps=1e-8, learnable per-dim scale)."""

    def __init__(self, d: int, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)
        self.d = int(d)
        self.scale = nn.Parameter(torch.ones(self.d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = xf.norm(2, dim=-1, keepdim=True) * self.d ** (-1.0 / 2.0)
        x_normed = xf / (rms + self.eps)
        return (self.scale * x_normed).to(x.dtype)


def monomer_pos(length: int, device: torch.device) -> torch.Tensor:
    """(residue_index, entity_id, asym_id, sym_id) for a single-chain monomer."""
    idx = torch.arange(length, device=device, dtype=torch.float32)
    ones = torch.ones(length, device=device, dtype=torch.float32)
    return torch.stack([idx, ones, ones, ones], dim=-1)


class NDimRoPE(nn.Module):
    """Multi-axis rotary position encoding (reference ``NDimRoPE``).

    The per-head dimension is split evenly across ``num_axes`` axes; each axis
    uses its own base (or one shared base) and complex pairs are adjacent
    (``view_as_complex`` semantics), matching Apple's implementation.
    """

    def __init__(
        self,
        head_dim: int,
        num_axes: int = DEFAULT_ROPE_AXES,
        base: float | Sequence[float] = SF1_ROPE_BASE,
    ):
        super().__init__()
        if head_dim % (2 * int(num_axes)) != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be divisible by 2*num_axes "
                f"({2 * int(num_axes)})")
        self.head_dim = int(head_dim)
        self.num_axes = int(num_axes)
        self.dims_per_axis = self.head_dim // self.num_axes
        if isinstance(base, (int, float)):
            bases = [float(base)] * self.num_axes
        else:
            bases = [float(b) for b in base]
            if len(bases) != self.num_axes:
                raise ValueError(
                    "base must be a scalar or one value per axis")
        self.register_buffer("bases", torch.tensor(bases, dtype=torch.float32))

    def _freq_schedule(self) -> torch.Tensor:
        d = self.dims_per_axis
        exponents = torch.arange(
            0, d, 2, device=self.bases.device, dtype=torch.float32) / float(d)
        return 1.0 / (self.bases[:, None] ** exponents[None, :])

    def cos_sin(
        self, pos: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) of shape (L, head_dim // 2) for ``pos`` (L, A)."""
        if pos.ndim == 1:
            pos = pos[:, None]
        if pos.shape[-1] != self.num_axes:
            raise ValueError(
                f"pos last dim {pos.shape[-1]} != num_axes {self.num_axes}")
        freqs = self._freq_schedule().to(device=pos.device)
        angles = pos.float()[:, :, None] * freqs[None, :, :]
        angles = angles.reshape(pos.shape[0], -1)
        return angles.cos().to(dtype), angles.sin().to(dtype)


def _apply_ndim_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply interleaved complex rotary rotation to ``x`` (B, H, L, D)."""
    xp = x.float().reshape(*x.shape[:-1], -1, 2)
    x0 = xp[..., 0]
    x1 = xp[..., 1]
    c = cos[None, None].float()
    s = sin[None, None].float()
    out0 = x0 * c - x1 * s
    out1 = x0 * s + x1 * c
    return torch.stack([out0, out1], dim=-1).reshape(*x.shape).to(x.dtype)


class _StandardTransformerBlock(nn.Module):
    """Reference SimpleFold v1 TransformerBlock.

    Non-affine pre-LN (eps=1e-6), q/k RMSNorm applied after 4-axis axial RoPE
    (base 100), qkv without bias, output projection with bias, SwiGLU MLP
    (w1/w3 without bias, w2 with bias). Padding is masked (the reference runs
    unpadded sequences).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        rope_base: float = SF1_ROPE_BASE,
        num_axes: int = DEFAULT_ROPE_AXES,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.rope_base = float(rope_base)
        self.norm1 = nn.LayerNorm(
            d_model, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(
            d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_out = nn.Linear(d_model, d_model, bias=True)
        self.ff_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_model, bias=True)

    def forward(self, h: torch.Tensor, valid: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, _ = h.shape
        v = valid[..., None].to(h.dtype)
        valid_bool = valid > 0
        x = self.norm1(h)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, val = qkv.permute(2, 0, 3, 1, 4)
        q = _apply_ndim_rope(q, cos, sin)
        k = _apply_ndim_rope(k, cos, sin)
        q = self.q_norm(q)
        k = self.k_norm(k)
        scores = torch.einsum("bhid,bhjd->bhij", q, k)
        scores = scores / math.sqrt(self.head_dim)
        key_mask = (~valid_bool)[:, None, None, :]
        scores = scores.masked_fill(key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * valid_bool[:, None, :, None].to(attn.dtype)
        out = torch.einsum("bhij,bhjd->bhid", attn, val)
        out = out.transpose(1, 2).reshape(B, L, -1)
        out = self.attn_out(out) * v
        h = (h + out) * v
        x = self.norm2(h)
        ff = self.ff_down(
            F.silu(self.ff_gate(x)) * self.ff_up(x)) * v
        return (h + ff) * v


class PlddtHeadSF1(nn.Module):
    """SimpleFold v1 parity: sequence-only 4-layer Transformer pLDDT head."""

    def __init__(
        self,
        flow_dim: int = 512,
        d_model: int = DEFAULT_D_MODEL,
        n_heads: int = DEFAULT_N_HEADS,
        n_layers: int = DEFAULT_N_LAYERS,
        ffn_hidden: int | None = None,
        n_bins: int = N_PLDDT_BINS,
        rope_base: float = SF1_ROPE_BASE,
        num_axes: int = DEFAULT_ROPE_AXES,
    ):
        super().__init__()
        self.flow_dim = int(flow_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ffn_hidden = int(
            swiglu_hidden_dim(self.d_model) if ffn_hidden is None
            else int(ffn_hidden))
        self.n_bins = int(n_bins)
        self.rope_base = float(rope_base)
        self.num_axes = int(num_axes)
        self.head_dim = self.d_model // self.n_heads
        self.rope = NDimRoPE(self.head_dim, self.num_axes, self.rope_base)
        self.in_proj = (
            nn.Linear(self.flow_dim, self.d_model, bias=False)
            if self.flow_dim != self.d_model else None)
        self.blocks = nn.ModuleList([
            _StandardTransformerBlock(
                self.d_model, self.n_heads, self.ffn_hidden,
                self.rope_base, self.num_axes)
            for _ in range(self.n_layers)
        ])
        self.to_plddt_logits = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.n_bins),
        )
        self.register_buffer(
            "bin_centers", plddt_bin_centers(self.n_bins))

    def forward(self, h_flow: torch.Tensor, valid: torch.Tensor,
                pos: torch.Tensor | None = None) -> torch.Tensor:
        h = h_flow.float()
        if self.in_proj is not None:
            h = self.in_proj(h)
        h = h * valid[..., None].to(h.dtype)
        if pos is None:
            pos = monomer_pos(h.shape[1], h.device)
        cos, sin = self.rope.cos_sin(pos, h.dtype)
        for block in self.blocks:
            h = block(h, valid, cos, sin)
        logits = self.to_plddt_logits(h)
        return logits * valid[..., None].to(logits.dtype)

    def plddt(self, h_flow: torch.Tensor, valid: torch.Tensor,
              pos: torch.Tensor | None = None) -> torch.Tensor:
        return expected_plddt(self(h_flow, valid, pos), self.bin_centers)


def resolve_head_dir(head_dir: Path | str) -> Path:
    """Resolve a head directory (direct or legacy ``sf1_seq`` subdirectory)."""
    root = Path(head_dir)
    if (root / "config.json").is_file() and (root / "best.pt").is_file():
        return root
    candidate = root / "sf1_seq"
    if (candidate / "config.json").is_file():
        return candidate
    return root


def build_plddt_head(config: Mapping[str, Any]) -> nn.Module:
    kind = str(config.get("head", "sf1")).lower()
    if kind != "sf1":
        raise ValueError(f"Unknown pLDDT head kind: {kind!r}")
    ffn_hidden = config.get("ffn_hidden")
    return PlddtHeadSF1(
        flow_dim=int(config.get("flow_dim", 512)),
        d_model=int(config.get("d_model", DEFAULT_D_MODEL)),
        n_heads=int(config.get("n_heads", DEFAULT_N_HEADS)),
        n_layers=int(config.get("n_layers", DEFAULT_N_LAYERS)),
        ffn_hidden=(None if ffn_hidden is None else int(ffn_hidden)),
        n_bins=int(config.get("n_bins", N_PLDDT_BINS)),
        rope_base=float(config.get("rope_base", SF1_ROPE_BASE)),
        num_axes=int(config.get("num_axes", DEFAULT_ROPE_AXES)),
    )


def load_plddt_head(
    head_dir: Path | str,
    device: torch.device,
    *,
    checkpoint: Path | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    resolve = resolve_head_dir(head_dir)
    with open(resolve / "config.json") as fh:
        config = json.load(fh)
    head = build_plddt_head(config)
    state_path = (
        Path(checkpoint) if checkpoint is not None
        else resolve / "best.pt")
    state = torch.load(
        state_path, map_location="cpu", weights_only=False)
    if isinstance(state, Mapping) and "state_dict" in state:
        state = state["state_dict"]
    head.load_state_dict(state, strict=True)
    head.eval()
    return head.to(device), config


def count_parameters(head: nn.Module) -> int:
    return sum(p.numel() for p in head.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Train-only cohort selection (zero valid/test leakage)
# ---------------------------------------------------------------------------


def _passes_monomer_filters(rec: Mapping[str, Any]) -> bool:
    try:
        length = int(rec["length"])
        missing = float(rec["missing_frac"])
        n_chains = int(rec.get("n_chains_biounit", 0))
    except (KeyError, TypeError, ValueError):
        return False
    return (
        bool(rec.get("finite", False))
        and rec.get("offset") is not None
        and n_chains == 1
        and MIN_LEN <= length <= MAX_LEN
        and missing <= MAX_MISSING_FRAC
    )


def _sequence_hash(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8", errors="replace")).hexdigest()


def select_cohort_records(
    train_records: Sequence[Mapping[str, Any]],
    valid_records: Sequence[Mapping[str, Any]],
    present_hashes: set[str] | None,
    *,
    seed: int = DEFAULT_SEED,
    n_total: int = COHORT_SIZE,
    n_val: int = INTERNAL_VAL_SIZE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Split train monomers into cluster-disjoint internal train/val sets."""
    valid_kept = [r for r in valid_records if _passes_monomer_filters(r)]
    valid_ids = {
        (str(r["file"]), str(r.get("chain", ""))) for r in valid_kept
    }
    valid_seqs = {str(r["seq"]) for r in valid_kept}
    candidates: list[dict[str, Any]] = []
    for raw in train_records:
        if not _passes_monomer_filters(raw):
            continue
        rec = dict(raw)
        key = (str(rec["file"]), str(rec.get("chain", "")))
        seq = str(rec["seq"])
        if key in valid_ids or seq in valid_seqs:
            continue
        if present_hashes is not None and _sequence_hash(seq) not in (
            present_hashes
        ):
            continue
        candidates.append(rec)
    candidates.sort(key=lambda r: (
        str(r["file"]), str(r.get("chain", ""))))
    if len(candidates) < int(n_total):
        raise ValueError(
            f"Only {len(candidates)} train monomers pass filters; need "
            f"{n_total}")

    def cluster_key(rec: Mapping[str, Any]) -> str:
        return str(
            rec.get("cluster") or f"{rec['file']}|{rec.get('chain', '')}")

    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in candidates:
        groups.setdefault(cluster_key(rec), []).append(rec)
    cluster_names = sorted(groups)
    singletons = [
        c for c in cluster_names if len(groups[c]) == 1]
    if len(singletons) < int(n_val):
        raise ValueError(
            f"Only {len(singletons)} singleton clusters; need {n_val}")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(singletons))
    val_clusters = [singletons[int(i)] for i in order[:int(n_val)]]
    val_cluster_set = set(val_clusters)
    val_records_selected = sorted(
        [groups[c][0] for c in val_clusters],
        key=lambda r: (str(r["file"]), str(r.get("chain", ""))),
    )
    train_pool = [
        r for r in candidates if cluster_key(r) not in val_cluster_set]
    n_train = int(n_total) - int(n_val)
    if len(train_pool) < n_train:
        raise ValueError(
            f"Train pool {len(train_pool)} < requested {n_train}")
    train_order = rng.permutation(len(train_pool))
    train_records_selected = sorted(
        [train_pool[int(i)] for i in train_order[:n_train]],
        key=lambda r: (str(r["file"]), str(r.get("chain", ""))),
    )
    train_clusters = {cluster_key(r) for r in train_records_selected}
    overlap_clusters = train_clusters & val_cluster_set
    if overlap_clusters:
        raise ValueError(
            f"Cluster overlap between internal train/val: "
            f"{sorted(overlap_clusters)[:3]}")
    for split_name, selected in (
        ("internal_val", val_records_selected),
        ("train", train_records_selected),
    ):
        ids = {
            (str(r["file"]), str(r.get("chain", ""))) for r in selected}
        seqs = {str(r["seq"]) for r in selected}
        if (ids & valid_ids) or (seqs & valid_seqs):
            raise ValueError(
                f"{split_name} cohort overlaps valid ids/sequences")
    stats = {
        "n_candidates": len(candidates),
        "n_singleton_clusters": len(singletons),
        "n_total": len(train_records_selected) + len(val_records_selected),
        "n_train": len(train_records_selected),
        "n_internal_val": len(val_records_selected),
        "n_unique_clusters_train": len(train_clusters),
        "n_unique_clusters_internal_val": len(val_cluster_set),
        "cluster_overlap_count": 0,
        "valid_id_overlap": 0,
        "valid_sequence_overlap": 0,
        "test_split_read": False,
        "seed": int(seed),
        "length_histogram_train": dict(sorted(Counter(
            int(r["length"]) for r in train_records_selected).items())),
        "length_histogram_internal_val": dict(sorted(Counter(
            int(r["length"]) for r in val_records_selected).items())),
    }
    return train_records_selected, val_records_selected, stats


def _cluster_key(rec: Mapping[str, Any]) -> str:
    return str(rec.get("cluster") or f"{rec['file']}|{rec.get('chain', '')}")


def _candidate_train_pool(
    train_records: Sequence[Mapping[str, Any]],
    valid_records: Sequence[Mapping[str, Any]],
    present_hashes: set[str] | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Filter train monomers and drop valid ID/sequence overlap."""
    valid_kept = [
        r for r in valid_records if _passes_monomer_filters(r)]
    valid_ids = {
        (str(r["file"]), str(r.get("chain", ""))) for r in valid_kept}
    valid_seqs = {str(r["seq"]) for r in valid_kept}
    candidates: list[dict[str, Any]] = []
    for raw in train_records:
        if not _passes_monomer_filters(raw):
            continue
        rec = dict(raw)
        key = (str(rec["file"]), str(rec.get("chain", "")))
        seq = str(rec["seq"])
        if key in valid_ids or seq in valid_seqs:
            continue
        if present_hashes is not None:
            if _sequence_hash(seq) not in present_hashes:
                continue
        candidates.append(rec)
    candidates.sort(key=lambda r: (
        str(r["file"]), str(r.get("chain", ""))))
    return candidates, valid_seqs


def select_replay_records(
    train_records: Sequence[Mapping[str, Any]],
    valid_records: Sequence[Mapping[str, Any]],
    id_records: Sequence[Mapping[str, Any]],
    present_hashes: set[str] | None,
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Build disjoint replay splits: train, valid and ``id_diag``.

    ``plddt_train`` is every filtered train monomer except all train
    monomers sharing an ID, sequence or cluster with ``id_records``
    (``id_train_174``).  ``valid`` and ``id_diag`` are fixed evaluation
    cohorts and never contribute gradient updates.
    """
    if not id_records:
        raise ValueError("id_records must not be empty")
    id_selected = [dict(r) for r in id_records]
    candidates, valid_seqs = _candidate_train_pool(
        train_records, valid_records, present_hashes)
    valid_kept = [
        dict(r) for r in valid_records if _passes_monomer_filters(r)]
    valid_ids = {
        (str(r["file"]), str(r.get("chain", ""))) for r in valid_kept}
    valid_clusters = {_cluster_key(r) for r in valid_kept}
    id_keys = {
        (str(r["file"]), str(r.get("chain", ""))) for r in id_selected}
    id_seqs = {str(r["seq"]) for r in id_selected}
    id_clusters = {_cluster_key(r) for r in id_selected}
    for rec in id_selected:
        for field in ("file", "chain", "length", "seq", "offset"):
            if field not in rec:
                raise ValueError(
                    f"id_diag record missing required field {field!r}")
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in candidates:
        groups.setdefault(_cluster_key(rec), []).append(rec)
    excluded_cluster_members = sum(
        len(groups[c]) for c in id_clusters if c in groups)
    train_selected = sorted(
        [
            r for r in candidates
            if _cluster_key(r) not in id_clusters
            and (str(r["file"]), str(r.get("chain", ""))) not in id_keys
            and str(r["seq"]) not in id_seqs
        ],
        key=lambda r: (str(r["file"]), str(r.get("chain", ""))),
    )
    train_keys = {
        (str(r["file"]), str(r.get("chain", ""))) for r in train_selected}
    train_seqs = {str(r["seq"]) for r in train_selected}
    train_clusters = {_cluster_key(r) for r in train_selected}
    if train_keys & id_keys:
        raise ValueError("plddt_train overlaps id_diag IDs")
    if train_seqs & id_seqs:
        raise ValueError("plddt_train overlaps id_diag sequences")
    if train_clusters & id_clusters:
        raise ValueError("plddt_train overlaps id_diag clusters")
    if (train_keys | id_keys) & valid_ids:
        raise ValueError("replay train/id splits overlap valid IDs")
    if (train_seqs | id_seqs) & valid_seqs:
        raise ValueError("replay train/id splits overlap valid sequences")
    if (train_clusters | id_clusters) & valid_clusters:
        raise ValueError("replay train/id splits overlap valid clusters")
    stats = {
        "n_train_candidates": len(candidates),
        "n_train": len(train_selected),
        "n_valid": len(valid_kept),
        "n_id_diag": len(id_selected),
        "n_id_excluded_ids": len(id_keys),
        "n_id_excluded_clusters": len(id_clusters),
        "n_train_excluded_by_id_cluster": int(excluded_cluster_members),
        "n_train_excluded_total": (
            len(candidates) - len(train_selected)),
        "n_unique_clusters_train": len(train_clusters),
        "n_unique_clusters_valid": len(valid_clusters),
        "n_unique_clusters_id_diag": len(id_clusters),
        "id_id_overlap": 0,
        "id_sequence_overlap": 0,
        "id_cluster_overlap": 0,
        "valid_id_overlap": 0,
        "valid_sequence_overlap": 0,
        "valid_cluster_overlap": 0,
        "test_split_read": False,
        "seed": int(seed),
        "length_histogram_train": dict(sorted(Counter(
            int(r["length"]) for r in train_selected).items())),
        "length_histogram_valid": dict(sorted(Counter(
            int(r["length"]) for r in valid_kept).items())),
        "length_histogram_id_diag": dict(sorted(Counter(
            int(r["length"]) for r in id_selected).items())),
    }
    return train_selected, valid_kept, id_selected, stats


def select_onthefly_records(
    train_records: Sequence[Mapping[str, Any]],
    valid_records: Sequence[Mapping[str, Any]],
    present_hashes: set[str] | None,
    prior_val_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reuse the prior 400 internal-val monomers; use all remaining train."""
    candidates, valid_seqs = _candidate_train_pool(
        train_records, valid_records, present_hashes)
    by_key = {
        (str(r["file"]), str(r.get("chain", ""))): r for r in candidates}
    val_records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for raw in prior_val_records:
        key = (str(raw["file"]), str(raw.get("chain", "")))
        if key in seen:
            continue
        seen.add(key)
        rec = by_key.get(key)
        if rec is None:
            raise ValueError(
                f"Prior internal-val monomer {key} is missing from the "
                "current train candidate pool")
        if "length" in raw and int(raw["length"]) != int(rec["length"]):
            raise ValueError(
                f"Length mismatch for prior internal-val {key}: "
                f"{raw['length']} vs {rec['length']}")
        val_records.append(rec)
    if len(val_records) != INTERNAL_VAL_SIZE:
        raise ValueError(
            f"Expected {INTERNAL_VAL_SIZE} prior internal-val monomers, "
            f"got {len(val_records)}")
    val_clusters = {_cluster_key(r) for r in val_records}
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in candidates:
        groups.setdefault(_cluster_key(rec), []).append(rec)
    for cluster in val_clusters:
        if len(groups.get(cluster, [])) != 1:
            raise ValueError(
                f"Prior internal-val cluster {cluster} is not singleton")
    train_records = sorted(
        [r for r in candidates if _cluster_key(r) not in val_clusters],
        key=lambda r: (str(r["file"]), str(r.get("chain", ""))),
    )
    val_keys = {
        (str(r["file"]), str(r.get("chain", ""))) for r in val_records}
    train_keys = {
        (str(r["file"]), str(r.get("chain", ""))) for r in train_records}
    if train_keys & val_keys:
        raise ValueError("Train and internal-val keys overlap")
    valid_kept = [
        r for r in valid_records if _passes_monomer_filters(r)]
    valid_ids = {
        (str(r["file"]), str(r.get("chain", ""))) for r in valid_kept}
    train_seqs = {str(r["seq"]) for r in train_records}
    val_seqs = {str(r["seq"]) for r in val_records}
    if (
        (train_keys | val_keys) & valid_ids
        or (train_seqs | val_seqs) & valid_seqs
    ):
        raise ValueError("On-the-fly split overlaps valid ids/sequences")
    stats = {
        "n_candidates": len(candidates),
        "n_train": len(train_records),
        "n_internal_val": len(val_records),
        "n_unique_clusters_train": len({
            _cluster_key(r) for r in train_records}),
        "n_unique_clusters_internal_val": len(val_clusters),
        "cluster_overlap_count": 0,
        "train_val_id_overlap": 0,
        "train_val_sequence_overlap": 0,
        "valid_id_overlap": 0,
        "valid_sequence_overlap": 0,
        "test_split_read": False,
        "seed": int(seed),
        "length_histogram_train": dict(sorted(Counter(
            int(r["length"]) for r in train_records).items())),
        "length_histogram_internal_val": dict(sorted(Counter(
            int(r["length"]) for r in val_records).items())),
    }
    return train_records, val_records, stats


# ---------------------------------------------------------------------------
# Rollout cache (train-only, K=1 rollouts + t=1 trunk latents)
# ---------------------------------------------------------------------------


def _sidecar_coords_mask(
    parsed_dir: Path, split: str, record: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    offset = int(record["offset"])
    length = int(record["length"])
    coords_mm = np.memmap(
        parsed_dir / f"{split}_coords.bin", dtype=np.float32, mode="r")
    mask_mm = np.memmap(
        parsed_dir / f"{split}_mask.bin", dtype=np.uint8, mode="r")
    coords = np.array(
        coords_mm[offset * 3:(offset + length) * 3],
        dtype=np.float32).reshape(length, 3)
    mask = np.array(mask_mm[offset:offset + length], dtype=np.uint8)
    return coords, mask


def _build_cache_batch_items(
    cfg: Any,
    parsed_dir: Path,
    split: str,
    records: Sequence[Mapping[str, Any]],
    reader: Any,
) -> list[dict[str, Any]]:
    from .cache import sequence_checksum
    from .data import compute_masks_and_segments

    items: list[dict[str, Any]] = []
    for rec in records:
        ca, msk = _sidecar_coords_mask(parsed_dir, split, rec)
        mask_1d, seg = compute_masks_and_segments(
            ca, msk.astype(np.float32),
            float(cfg.data.min_bond_len), float(cfg.data.max_bond_len))
        rows = reader.rows(sequence_checksum(str(rec["seq"])))
        items.append({
            "coords": np.nan_to_num(ca, nan=0.0).astype(np.float32),
            "mask_1d": mask_1d.astype(np.float32),
            "segment_ids": seg.astype(np.int64),
            "length": int(rec["length"]),
            "esm_emb": np.asarray(rows, copy=True),
        })
    return items


def build_rollout_cache(
    cfg: Any,
    checkpoint_path: Path | str,
    out_root: Path | str,
    *,
    parsed_dir: Path | str | None = None,
    esm_cache_dir: Path | str | None = None,
    seed: int = DEFAULT_SEED,
    n_total: int = COHORT_SIZE,
    n_val: int = INTERNAL_VAL_SIZE,
    batch_size: int = 32,
    force: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Generate/refresh the train-only rollout cache (coords + h_enc/h_flow)."""
    from .cache import cache_pool_name, open_cache_reader
    from .data import collate_fn
    from .evaluate import load_model_from_checkpoint
    from .flow import sample, zero_com

    out_root = Path(out_root)
    cache_dir = out_root / "rollout_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    parsed_root = Path(parsed_dir or cfg.data.parsed_dir)
    esm_root = Path(esm_cache_dir or cfg.cache.dir)
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    train_pool = cache_pool_name(cfg, "train")
    reader = open_cache_reader(str(esm_root), train_pool, drop_pages=False)
    present = set(reader.meta.get("entries", {}).keys())
    train_meta = _read_json(parsed_root / "train_meta.json")
    valid_meta = _read_json(parsed_root / "valid_meta.json")
    train_recs, val_recs, stats = select_cohort_records(
        train_meta["records"], valid_meta["records"], present,
        seed=int(seed), n_total=int(n_total), n_val=int(n_val))
    selected = [
        (rec, "internal_val") for rec in val_recs
    ] + [(rec, "train") for rec in train_recs]
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for rec, _split in selected:
        length = int(rec["length"])
        offsets.append((cursor, length))
        cursor += length
    total_rows = cursor
    records_manifest: list[dict[str, Any]] = []
    for idx, ((rec, split_name), (off, length)) in enumerate(
        zip(selected, offsets, strict=True)
    ):
        records_manifest.append({
            "index": idx,
            "file": str(rec["file"]),
            "chain": str(rec.get("chain", "")),
            "split": split_name,
            "length": int(length),
            "offset": int(off),
            "cluster": rec.get("cluster"),
            "missing_frac": float(rec["missing_frac"]),
            "n_chains_biounit": int(rec["n_chains_biounit"]),
            "offset_parsed": int(rec["offset"]),
        })
    manifest_path = cache_dir / "rollout_manifest.json"
    manifest = {
        "format": "foldit-plddt-rollout-cache-v2",
        "created_at": _utcnow(),
        "checkpoint": str(checkpoint_path),
        "split": "train",
        "cache_pool": train_pool,
        "seed": int(seed),
        "n_total": len(records_manifest),
        "total_rows": int(total_rows),
        "t_eps": None,
        "selection_stats": stats,
        "files": {
            "coords_pred": "coords_pred.bin",
            "lddt_true": "lddt_true.bin",
            "valid": "valid.bin",
            "h_enc": "h_enc.bin",
            "h_flow": "h_flow.bin",
        },
        "dtypes": {
            "coords_pred": "float32",
            "lddt_true": "float32",
            "valid": "uint8",
            "h_enc": "float16",
            "h_flow": "float16",
        },
        "stages": {"coords": False, "latents": False},
        "records": records_manifest,
    }
    _write_json(manifest_path, manifest)
    coords_path = cache_dir / "coords_pred.bin"
    lddt_path = cache_dir / "lddt_true.bin"
    valid_path = cache_dir / "valid.bin"
    enc_path = cache_dir / "h_enc.bin"
    flow_path = cache_dir / "h_flow.bin"

    def _complete(path: Path, bytes_expected: int) -> bool:
        return path.is_file() and path.stat().st_size == bytes_expected

    coords_bytes = total_rows * 3 * 4
    lddt_bytes = total_rows * 4
    valid_bytes = total_rows
    stage_coords_ok = (
        not force
        and _complete(coords_path, coords_bytes)
        and _complete(lddt_path, lddt_bytes)
        and _complete(valid_path, valid_bytes))
    if not stage_coords_ok:
        print("[PLDDT:cache] stage A: K=1 rollouts (200-step SDE, τ=1.0)")
        torch.manual_seed(int(seed))
        model = load_model_from_checkpoint(
            cfg, str(checkpoint_path), device)
        use_amp = (
            device.type == "cuda" and bool(cfg.training.amp))
        coords_tmp = coords_path.with_suffix(".bin.tmp")
        lddt_tmp = lddt_path.with_suffix(".bin.tmp")
        valid_tmp = valid_path.with_suffix(".bin.tmp")
        with open(coords_tmp, "wb") as f_coords, \
                open(lddt_tmp, "wb") as f_lddt, \
                open(valid_tmp, "wb") as f_valid:
            with torch.no_grad():
                for start in range(0, len(selected), int(batch_size)):
                    batch_slice = selected[start:start + int(batch_size)]
                    batch_recs = [r for r, _ in batch_slice]
                    items = _build_cache_batch_items(
                        cfg, parsed_root, "train", batch_recs, reader)
                    batch = collate_fn(items, cfg.data.pad_multiple)
                    esm_emb = batch["esm_emb"].view(
                        torch.bfloat16).to(device)
                    valid = batch["mask_1d"].to(device)
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp,
                    ):
                        tokens = model.encode_sequence(esm_emb, valid)
                    pred = sample(
                        model, tokens, valid, cfg, num_samples=1,
                        sampler="sde", tau=1.0, eta=0.05, steps=200)
                    pred_np = pred.float().cpu().numpy()[:, 0]
                    for b, rec in enumerate(batch_recs):
                        length = int(rec["length"])
                        cp = pred_np[b, :length].astype(np.float32)
                        mask = batch["mask_1d"][b, :length].numpy()
                        cp = np.where(mask[:, None] > 0, cp, 0.0)
                        true = batch["coords"][b, :length].numpy()
                        lddt_raw = np.asarray(
                            per_residue_lddt_hard(
                                cp, true, mask,
                                cutoff=float(cfg.flow.lddt_cutoff),
                                thresholds=tuple(
                                    float(c)
                                    for c in cfg.flow.lddt_thresholds)),
                            dtype=np.float64)
                        valid_lddt = (mask > 0) & np.isfinite(lddt_raw)
                        lddt = np.where(
                            valid_lddt, lddt_raw, 0.0).astype(np.float32)
                        f_coords.write(
                            cp.astype("<f4", copy=False).tobytes())
                        f_lddt.write(
                            lddt.astype("<f4", copy=False).tobytes())
                        f_valid.write(
                            valid_lddt.astype(np.uint8).tobytes())
                    print(
                        f"[PLDDT:cache] rollouts "
                        f"{min(start + int(batch_size), len(selected))}"
                        f"/{len(selected)}")
        coords_tmp.replace(coords_path)
        lddt_tmp.replace(lddt_path)
        valid_tmp.replace(valid_path)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    dim = int(cfg.model.d_model)
    enc_bytes = total_rows * dim * 2
    flow_bytes = total_rows * dim * 2
    stage_latents_ok = (
        not force
        and _complete(enc_path, enc_bytes)
        and _complete(flow_path, flow_bytes))
    if not stage_latents_ok:
        print("[PLDDT:cache] stage B: t=1.0 latent forward pass")
        model = load_model_from_checkpoint(
            cfg, str(checkpoint_path), device)
        use_amp = (
            device.type == "cuda" and bool(cfg.training.amp))
        enc_tmp = enc_path.with_suffix(".bin.tmp")
        flow_tmp = flow_path.with_suffix(".bin.tmp")
        with open(coords_path, "rb") as f_cp, \
                open(valid_path, "rb") as f_v, \
                open(enc_tmp, "wb") as f_enc, \
                open(flow_tmp, "wb") as f_flow:
            with torch.no_grad():
                for start in range(0, len(selected), int(batch_size)):
                    batch_slice = selected[start:start + int(batch_size)]
                    batch_recs = [r for r, _ in batch_slice]
                    offs = [
                        offsets[start + j] for j in range(len(batch_recs))]
                    lengths = [length for _off, length in offs]
                    items = []
                    for (off, length), rec in zip(
                        offs, batch_recs, strict=True):
                        f_cp.seek(off * 3 * 4)
                        cp = np.frombuffer(
                            f_cp.read(length * 3 * 4), dtype=np.float32
                        ).reshape(length, 3).copy()
                        f_v.seek(off)
                        v = np.frombuffer(
                            f_v.read(length), dtype=np.uint8).copy()
                        rows = reader.rows(_sequence_hash_rec(rec))
                        items.append({
                            "coords": cp,
                            "mask_1d": v.astype(np.float32),
                            "segment_ids": np.zeros(length, dtype=np.int64),
                            "length": length,
                            "esm_emb": np.asarray(rows, copy=True),
                        })
                    batch = collate_fn(items, cfg.data.pad_multiple)
                    esm_emb = batch["esm_emb"].view(
                        torch.bfloat16).to(device)
                    valid = batch["mask_1d"].to(device)
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp,
                    ):
                        tokens = model.encode_sequence(esm_emb, valid)
                    cp_t = batch["coords"].to(device)
                    x1 = zero_com(
                        cp_t.float().nan_to_num(0.0), valid) / \
                        float(cfg.data.coord_scale)
                    t_ones = torch.ones(
                        len(batch_recs), device=device)
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp,
                    ):
                        _out, lat = model(
                            tokens, x1, t_ones, valid,
                            return_latents=True)
                    h_enc = lat["enc"].float().cpu().numpy()
                    h_flow = lat["flow"].float().cpu().numpy()
                    for b, length in enumerate(lengths):
                        f_enc.write(
                            h_enc[b, :length].astype(
                                np.float16).tobytes())
                        f_flow.write(
                            h_flow[b, :length].astype(
                                np.float16).tobytes())
                    print(
                        f"[PLDDT:cache] latents "
                        f"{min(start + int(batch_size), len(selected))}"
                        f"/{len(selected)}")
        enc_tmp.replace(enc_path)
        flow_tmp.replace(flow_path)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    manifest["stages"] = {"coords": True, "latents": True}
    manifest["finished_at"] = _utcnow()
    _write_json(manifest_path, manifest)
    print(f"[PLDDT:cache] wrote cache to {cache_dir}")
    return manifest


def _sequence_hash_rec(rec: Mapping[str, Any]) -> str:
    return _sequence_hash(str(rec["seq"]))


# ---------------------------------------------------------------------------
# Rollout cache loading and batching
# ---------------------------------------------------------------------------


def load_rollout_cache(cache_dir: Path | str) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    meta = _read_json(cache_dir / "rollout_manifest.json")
    total = int(meta["total_rows"])
    files = meta["files"]
    dtypes = meta["dtypes"]
    enc_path = cache_dir / files["h_enc"]
    flow_path = cache_dir / files["h_flow"]
    enc_dim = int(enc_path.stat().st_size // (max(total, 1) * 2))
    flow_dim = int(flow_path.stat().st_size // (max(total, 1) * 2))
    arrays = {
        "coords_pred": np.memmap(
            cache_dir / files["coords_pred"], dtype=np.float32, mode="r",
            shape=(total, 3)),
        "lddt_true": np.memmap(
            cache_dir / files["lddt_true"], dtype=np.float32, mode="r",
            shape=(total,)),
        "valid": np.memmap(
            cache_dir / files["valid"], dtype=np.uint8, mode="r",
            shape=(total,)),
        "h_enc": np.memmap(
            cache_dir / files["h_enc"], dtype=np.float16, mode="r",
            shape=(total, enc_dim)),
        "h_flow": np.memmap(
            cache_dir / files["h_flow"], dtype=np.float16, mode="r",
            shape=(total, flow_dim)),
    }
    splits: dict[str, list[dict[str, Any]]] = {}
    for rec in meta.get("records", []):
        splits.setdefault(str(rec["split"]), []).append(rec)
    for recs in splits.values():
        recs.sort(key=lambda r: int(r.get("index", 0)))
    return {
        "dir": cache_dir,
        "meta": meta,
        "arrays": arrays,
        "splits": splits,
        "enc_dim": enc_dim,
        "flow_dim": flow_dim,
        "dtypes": dtypes,
    }


def collide_rollout_batch(
    data: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
) -> dict[str, torch.Tensor]:
    arrays = data["arrays"]
    B = len(indices)
    lengths = [int(records[i]["length"]) for i in indices]
    Lmax = max(lengths) if lengths else 1
    enc_dim = int(data["enc_dim"])
    flow_dim = int(data["flow_dim"])
    coords = np.zeros((B, Lmax, 3), dtype=np.float32)
    lddt = np.zeros((B, Lmax), dtype=np.float32)
    valid = np.zeros((B, Lmax), dtype=np.float32)
    h_enc = np.zeros((B, Lmax, enc_dim), dtype=np.float16)
    h_flow = np.zeros((B, Lmax, flow_dim), dtype=np.float16)
    for b, idx in enumerate(indices):
        rec = records[int(idx)]
        off = int(rec["offset"])
        length = int(rec["length"])
        coords[b, :length] = arrays["coords_pred"][off:off + length]
        lddt[b, :length] = arrays["lddt_true"][off:off + length]
        valid[b, :length] = (
            arrays["valid"][off:off + length].astype(np.float32))
        h_enc[b, :length] = arrays["h_enc"][off:off + length]
        h_flow[b, :length] = arrays["h_flow"][off:off + length]
    return {
        "coords": torch.from_numpy(coords),
        "lddt": torch.from_numpy(lddt),
        "valid": torch.from_numpy(valid),
        "h_enc": torch.from_numpy(h_enc),
        "h_flow": torch.from_numpy(h_flow),
    }


def _head_logits(
    head: nn.Module, batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    valid = batch["valid"].to(device).float()
    h_flow = batch["h_flow"].to(device).float()
    return head(h_flow, valid)


def _evaluate_head_split(
    head: nn.Module,
    data: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    head.eval()
    sum_abs = 0.0
    sum_sq = 0.0
    ce_sum = 0.0
    ce_rows = 0
    n_res = 0
    pred_list: list[np.ndarray] = []
    true_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(records), int(batch_size)):
            idxs = list(range(start, min(start + int(batch_size),
                                          len(records))))
            batch = collide_rollout_batch(data, records, idxs)
            logits = _head_logits(head, batch, device)
            valid = batch["valid"].to(device)
            lddt = batch["lddt"].to(device)
            pred = expected_plddt(logits, head.bin_centers)
            mask = finite_lddt_mask(valid, lddt)
            count = int(mask.sum().item())
            if count == 0:
                continue
            diff = (pred - lddt)[mask]
            sum_abs += float(diff.abs().sum().item())
            sum_sq += float((diff ** 2).sum().item())
            nll = cross_entropy_per_residue(logits, lddt)
            mask_f = mask.to(nll.dtype)
            per_row = (nll * mask_f).sum(dim=1) / mask_f.sum(
                dim=1).clamp_min(1.0)
            has = mask.any(dim=1)
            ce_sum += float(per_row[has].sum().item())
            ce_rows += int(has.sum().item())
            n_res += count
            pred_list.append(pred[mask].detach().cpu().numpy())
            true_list.append(lddt[mask].detach().cpu().numpy())
    if n_res == 0:
        return {
            "ce_nats": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "spearman": float("nan"),
            "n_residues": 0,
        }
    pred_all = np.concatenate(pred_list) if pred_list else np.zeros(0)
    true_all = np.concatenate(true_list) if true_list else np.zeros(0)
    return {
        "ce_nats": ce_sum / max(ce_rows, 1),
        "mae": sum_abs / n_res,
        "rmse": float(math.sqrt(sum_sq / n_res)),
        "spearman": spearman(pred_all, true_all),
        "n_residues": int(n_res),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _head_config(
    flow_dim: int,
    *,
    d_model: int = DEFAULT_D_MODEL,
    n_heads: int = DEFAULT_N_HEADS,
    n_layers: int = DEFAULT_N_LAYERS,
    ffn_hidden: int | None = DEFAULT_FFN_HIDDEN,
) -> dict[str, Any]:
    return {
        "head": "sf1",
        "arch": "simplefold_reference_parity_v1",
        "flow_dim": int(flow_dim),
        "d_model": int(d_model),
        "n_heads": int(n_heads),
        "n_layers": int(n_layers),
        "ffn_hidden": None if ffn_hidden is None else int(ffn_hidden),
        "n_bins": int(N_PLDDT_BINS),
        "bin_centers": [float(v) for v in plddt_bin_centers().tolist()],
        "rope_base": float(SF1_ROPE_BASE),
        "num_axes": int(DEFAULT_ROPE_AXES),
    }


def train_plddt_head(
    cache_dir: Path | str,
    out_dir: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    d_model: int = DEFAULT_D_MODEL,
    n_heads: int = DEFAULT_N_HEADS,
    n_layers: int = DEFAULT_N_LAYERS,
    ffn_hidden: int | None = DEFAULT_FFN_HIDDEN,
    grad_clip: float = 1.0,
    device: torch.device | None = None,
    print_every: int = 1,
) -> dict[str, Any]:
    """Train the SF1 head on a fixed train-only rollout cache."""
    data = load_rollout_cache(cache_dir)
    train_recs = data["splits"].get("train", [])
    val_recs = data["splits"].get("internal_val", [])
    if not train_recs or not val_recs:
        raise ValueError("Rollout cache is missing train/internal_val splits")
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = _head_config(
        int(data["flow_dim"]), d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, ffn_hidden=ffn_hidden)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    head = build_plddt_head(base_cfg).to(device)
    base_cfg["ffn_hidden"] = int(head.ffn_hidden)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(epochs), 1))
    rng = np.random.default_rng(int(seed))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_ce = float("inf")
    best_epoch = -1
    best_row: dict[str, Any] | None = None
    for epoch in range(int(epochs)):
        head.train()
        order = rng.permutation(len(train_recs))
        train_ce_sum = 0.0
        train_n = 0
        for start in range(0, len(order), int(batch_size)):
            idxs = [int(i) for i in order[start:start + int(batch_size)]]
            if not idxs:
                continue
            batch = collide_rollout_batch(data, train_recs, idxs)
            logits = _head_logits(head, batch, device)
            valid = batch["valid"].to(device)
            lddt = batch["lddt"].to(device)
            loss = masked_bin_cross_entropy(logits, lddt, valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
            optimizer.step()
            mask = finite_lddt_mask(valid, lddt)
            n_seq = int(mask.any(dim=1).sum().item())
            train_ce_sum += float(loss.item()) * max(n_seq, 1)
            train_n += max(n_seq, 1)
        scheduler.step()
        train_ce = train_ce_sum / max(train_n, 1)
        val_metrics = _evaluate_head_split(
            head, data, val_recs, device=device,
            batch_size=int(batch_size))
        row: dict[str, Any] = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_ce_nats": train_ce,
        }
        for key, value in val_metrics.items():
            row[f"val_{key}"] = value
        history.append(row)
        if (epoch + 1) % max(int(print_every), 1) == 0 or epoch == 0:
            print(
                f"[PLDDT:sf1] epoch {epoch + 1}/{epochs} "
                f"train_ce={train_ce:.4f} "
                f"val_mae={val_metrics['mae']:.4f} "
                f"val_rho={val_metrics['spearman']:.4f} "
                f"val_ce={val_metrics['ce_nats']:.4f}")
        val_ce = float(val_metrics.get("ce_nats", float("nan")))
        if np.isfinite(val_ce) and val_ce < best_ce - 1e-9:
            best_ce = val_ce
            best_epoch = epoch + 1
            best_row = dict(row)
            torch.save(
                {k: v.detach().cpu() for k, v in head.state_dict().items()},
                out_dir / "best.pt")
    if best_epoch < 0:
        best_epoch = int(epochs)
        best_row = history[-1] if history else None
        torch.save(
            {k: v.detach().cpu() for k, v in head.state_dict().items()},
            out_dir / "best.pt")
    final_cfg = dict(base_cfg)
    final_cfg.update({
        "n_params": int(count_parameters(head)),
        "selection_metric": "internal_val_ce50_nats",
        "best_epoch": int(best_epoch),
        "history_best": best_row,
        "training": {
            "seed": int(seed),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip": float(grad_clip),
            "loss": "per_protein_masked_50bin_cross_entropy",
            "n_train": len(train_recs),
            "n_internal_val": len(val_recs),
        },
        "rollout_cache": str(Path(cache_dir)),
    })
    _write_json(out_dir / "config.json", final_cfg)
    _write_json(out_dir / "train_history.json", {
        "format": "foldit-plddt-train-history-v1",
        "head": "sf1",
        "created_at": _utcnow(),
        "history": history,
        "best_epoch": int(best_epoch),
        "best_row": best_row,
    })
    csv_path = out_dir / "train_history.csv"
    if history:
        fieldnames: list[str] = []
        for row in history:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
    return {
        "config": final_cfg,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_row": best_row,
        "n_params": int(count_parameters(head)),
    }


# ---------------------------------------------------------------------------
# On-the-fly rollout training (frozen trunk S=200, tau=1.0)
# ---------------------------------------------------------------------------


def _lr_for_step(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Linear warmup ``min_lr -> base_lr`` then cosine decay to min_lr."""
    min_lr = float(base_lr) * float(min_lr_ratio)
    warmup = max(int(warmup_steps), 0)
    if warmup > 0 and step < warmup:
        progress = min(max(float(step) / float(warmup), 0.0), 1.0)
        return min_lr + (float(base_lr) - min_lr) * progress
    span = max(int(total_steps) - warmup, 1)
    progress = min(max(float(step - warmup) / float(span), 0.0), 1.0)
    return min_lr + 0.5 * (float(base_lr) - min_lr) * (
        1.0 + math.cos(math.pi * progress))


def _rollout_batch_data(
    cfg: Any,
    model: nn.Module,
    records: Sequence[Mapping[str, Any]],
    *,
    parsed_root: Path,
    reader: Any,
    num_samples: int,
    generator: torch.Generator | None,
    device: torch.device,
    pad_to_len: int | None = None,
    split: str = "train",
) -> dict[str, Any]:
    """Encode, sample SDE rollouts and return t=1 h_flow + hard lDDT."""
    from .data import collate_fn
    from .flow import sample, zero_com

    items = _build_cache_batch_items(
        cfg, parsed_root, split, records, reader)
    batch = collate_fn(
        items, int(cfg.data.pad_multiple), pad_to_len)
    esm_emb = batch["esm_emb"].view(torch.bfloat16).to(device)
    valid = batch["mask_1d"].to(device)
    use_amp = device.type == "cuda" and bool(cfg.training.amp)
    with torch.no_grad():
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            tokens = model.encode_sequence(esm_emb, valid)
        pred = sample(
            model, tokens, valid, cfg, num_samples=int(num_samples),
            sampler=ROLLOUT_SAMPLER, tau=ROLLOUT_TAU, eta=ROLLOUT_ETA,
            steps=ROLLOUT_STEPS, generator=generator)
        B = len(records)
        K = int(num_samples)
        L = int(tokens.shape[1])
        D = int(tokens.shape[-1])
        coords_flat = pred.reshape(B * K, L, 3).float()
        valid_exp = valid.repeat_interleave(K, dim=0)
        tokens_exp = tokens.repeat_interleave(K, dim=0)
        x1 = zero_com(coords_flat, valid_exp) / float(cfg.data.coord_scale)
        t_ones = torch.ones(B * K, device=device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            _out, lat = model(
                tokens_exp, x1, t_ones, valid_exp, return_latents=True)
        h_flow = lat["flow"].float().reshape(B, K, L, D).cpu().numpy()
    pred_np = pred.float().cpu().numpy()
    true_np = batch["coords"].numpy().astype(np.float32)
    mask_np = batch["mask_1d"].numpy().astype(np.float32)
    lddt_out = np.zeros((B, K, L), dtype=np.float32)
    valid_out = np.zeros((B, K, L), dtype=np.uint8)
    nan_count = 0
    for b in range(B):
        raw = np.asarray(per_residue_lddt_hard(
            pred_np[b], true_np[b], mask_np[b],
            cutoff=float(cfg.flow.lddt_cutoff),
            thresholds=tuple(float(c) for c in cfg.flow.lddt_thresholds)),
            dtype=np.float64)
        keep = np.isfinite(raw)
        ok = (mask_np[b] > 0)[None, :] & keep
        nan_count += int(
            ((mask_np[b] > 0)[None, :] & ~keep).sum())
        lddt_out[b] = np.where(ok, raw, 0.0).astype(np.float32)
        valid_out[b] = ok.astype(np.uint8)
    return {
        "h_flow": h_flow.astype(np.float16),
        "lddt": lddt_out,
        "valid": valid_out,
        "lengths": [int(x) for x in batch["lengths"]],
        "mask_no_match_nan_count": nan_count,
    }


def _collect_rollout_set(
    cfg: Any,
    model: nn.Module,
    records: Sequence[Mapping[str, Any]],
    *,
    parsed_root: Path,
    reader: Any,
    num_samples: int,
    seed: int,
    batch_size: int,
    pad_to_len: int,
    device: torch.device,
    label: str = "rollouts",
    split: str = "train",
) -> dict[str, Any]:
    """Generate a fixed deterministic rollout set for ``records``."""
    N = len(records)
    K = int(num_samples)
    L = int(pad_to_len)
    D = int(cfg.model.d_model)
    h_flow = np.zeros((N, K, L, D), dtype=np.float16)
    lddt = np.zeros((N, K, L), dtype=np.float32)
    valid = np.zeros((N, K, L), dtype=np.uint8)
    lengths = np.asarray([int(r["length"]) for r in records], dtype=np.int64)
    files = np.asarray([str(r["file"]) for r in records])
    chains = np.asarray([str(r.get("chain", "")) for r in records])
    nan_count = 0
    t0 = time.time()
    for start in range(0, N, int(batch_size)):
        end = min(start + int(batch_size), N)
        chunk = records[start:end]
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + start // max(int(batch_size), 1))
        out = _rollout_batch_data(
            cfg, model, chunk, parsed_root=parsed_root, reader=reader,
            num_samples=K, generator=gen, device=device,
            pad_to_len=L, split=split)
        B = len(chunk)
        h_flow[start:end] = out["h_flow"]
        lddt[start:end] = out["lddt"]
        valid[start:end] = out["valid"]
        nan_count += int(out["mask_no_match_nan_count"])
        print(
            f"[PLDDT:{label}] {end}/{N} ({time.time() - t0:.1f}s)",
            flush=True)
    return {
        "h_flow": h_flow, "lddt": lddt, "valid": valid,
        "lengths": lengths, "files": files, "chains": chains,
        "K": K, "seed": int(seed),
        "mask_no_match_nan_count": int(nan_count),
    }


def _protein_level_means(
    row_pred: np.ndarray,
    row_true: np.ndarray,
    n_prot: int,
    k_draws: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Average per-row predictions/truths over K draws per protein."""
    if n_prot <= 0 or k_draws <= 0 or row_pred.size != n_prot * k_draws:
        return np.full(n_prot, np.nan), np.full(n_prot, np.nan)
    p_mat = row_pred.reshape(n_prot, k_draws)
    t_mat = row_true.reshape(n_prot, k_draws)
    p_cnt = np.isfinite(p_mat).sum(axis=1)
    t_cnt = np.isfinite(t_mat).sum(axis=1)
    prot_pred = np.where(
        p_cnt > 0,
        np.nansum(p_mat, axis=1) / np.maximum(p_cnt, 1),
        np.nan,
    )
    prot_true = np.where(
        t_cnt > 0,
        np.nansum(t_mat, axis=1) / np.maximum(t_cnt, 1),
        np.nan,
    )
    return prot_pred, prot_true


def evaluate_rollout_set(
    head: nn.Module,
    rollouts: Mapping[str, Any],
    *,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Evaluate ``head`` on fixed rollout arrays with mask_no_match."""
    head.eval()
    h_raw = np.asarray(rollouts["h_flow"])
    lddt_raw = np.asarray(rollouts["lddt"])
    valid_raw = np.asarray(rollouts["valid"])
    if h_raw.ndim == 4:
        n_prot = int(h_raw.shape[0])
        k_draws = int(h_raw.shape[1])
        h_flow = h_raw.reshape(-1, h_raw.shape[-2], h_raw.shape[-1])
        lddt = lddt_raw.reshape(-1, lddt_raw.shape[-1])
        valid = valid_raw.reshape(-1, valid_raw.shape[-1])
    else:
        n_prot = int(h_raw.shape[0])
        k_draws = 1
        h_flow, lddt, valid = h_raw, lddt_raw, valid_raw
    N = h_flow.shape[0]
    row_pred = np.full(N, np.nan, dtype=np.float64)
    row_true = np.full(N, np.nan, dtype=np.float64)
    centers = head.bin_centers
    sum_abs = 0.0
    sum_sq = 0.0
    ce_sum = 0.0
    ce_rows = 0
    n_res = 0
    pred_all: list[np.ndarray] = []
    true_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, N, int(batch_size)):
            end = min(start + int(batch_size), N)
            hf = torch.from_numpy(
                h_flow[start:end].astype(np.float32)).to(device)
            ld = torch.from_numpy(
                lddt[start:end].astype(np.float32)).to(device)
            vd = torch.from_numpy(
                valid[start:end].astype(np.float32)).to(device)
            logits = head(hf, vd)
            pred = expected_plddt(logits, centers)
            mask = finite_lddt_mask(vd, ld)
            mask_p = mask.to(pred.dtype)
            denom = mask_p.sum(dim=1)
            has = denom > 0
            row_pred_t = (
                (pred * mask_p).sum(dim=1) / denom.clamp_min(1.0))
            row_true_t = ((ld * mask_p).sum(dim=1) / denom.clamp_min(1.0))
            rp = row_pred_t.cpu().numpy()
            rt = row_true_t.cpu().numpy()
            hh = has.cpu().numpy()
            row_pred[start:end] = np.where(hh, rp, np.nan)
            row_true[start:end] = np.where(hh, rt, np.nan)
            count = int(mask.sum().item())
            if count == 0:
                continue
            diff = (pred - ld)[mask]
            sum_abs += float(diff.abs().sum().item())
            sum_sq += float((diff ** 2).sum().item())
            nll = cross_entropy_per_residue(logits, ld)
            mask_f = mask.to(nll.dtype)
            per_row = (nll * mask_f).sum(dim=1) / mask_f.sum(
                dim=1).clamp_min(1.0)
            ce_sum += float(per_row[has].sum().item())
            ce_rows += int(has.sum().item())
            n_res += count
            pred_all.append(pred[mask].cpu().numpy())
            true_all.append(ld[mask].cpu().numpy())
    if n_res == 0:
        return {
            "ce_nats": float("nan"), "mae": float("nan"),
            "rmse": float("nan"), "ece": float("nan"),
            "spearman": float("nan"), "protein_rho": float("nan"),
            "n_residues": 0,
        }
    pred_cat = np.concatenate(pred_all)
    true_cat = np.concatenate(true_all)
    ece = float(calibration_stats(
        pred_cat, true_cat, None, n_bins=10)["ece"])
    prot_pred, prot_true = _protein_level_means(
        row_pred, row_true, n_prot, k_draws)
    keep = np.isfinite(prot_pred) & np.isfinite(prot_true)
    protein_rho = (
        spearman(prot_pred[keep], prot_true[keep])
        if int(keep.sum()) >= 2 else float("nan"))
    return {
        "ce_nats": ce_sum / max(ce_rows, 1),
        "mae": sum_abs / n_res,
        "rmse": float(math.sqrt(sum_sq / n_res)),
        "ece": ece,
        "spearman": spearman(pred_cat, true_cat),
        "protein_rho": float(protein_rho),
        "n_residues": int(n_res),
    }


def _save_val_rollouts(path: Path, rollouts: Mapping[str, Any]) -> None:
    np.savez(
        path,
        h_flow=rollouts["h_flow"], lddt=rollouts["lddt"],
        valid=rollouts["valid"], lengths=rollouts["lengths"],
        files=rollouts["files"], chains=rollouts["chains"],
        K=np.int64(int(rollouts["K"])),
        seed=np.int64(int(rollouts["seed"])),
        mask_no_match_nan_count=np.int64(
            int(rollouts["mask_no_match_nan_count"])),
    )


def _load_val_rollouts(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        return {
            "h_flow": np.asarray(data["h_flow"]),
            "lddt": np.asarray(data["lddt"]),
            "valid": np.asarray(data["valid"]),
            "lengths": np.asarray(data["lengths"]),
            "files": np.asarray(data["files"]),
            "chains": np.asarray(data["chains"]),
            "K": int(data["K"]),
            "seed": int(data["seed"]),
            "mask_no_match_nan_count": int(
                data["mask_no_match_nan_count"]),
        }


def _default_id_subset_path(checkpoint_path: Path | str) -> Path:
    return (
        Path(checkpoint_path).parents[1]
        / "shift_ladder_k25_tau1.0" / "id_subset_174.json"
    )


def _load_id_subset_records(
    source: Path | str | None,
    checkpoint_path: Path | str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if source is None:
        path = _default_id_subset_path(checkpoint_path)
    else:
        path = Path(source)
    if path.is_dir():
        path = path / "id_subset_174.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"id_train_174 subset manifest not found: {path}")
    doc = _read_json(path)
    records = [dict(r) for r in (doc.get("records") or [])]
    if not records:
        raise ValueError(f"ID subset manifest has no records: {path}")
    meta = {
        "source": str(path),
        "n": len(records),
        "seed": doc.get("seed"),
        "test_split_read": bool(doc.get("test_split_read", False)),
    }
    return records, meta


class ReplayBuffer:
    """CPU FIFO ring buffer of compact rollout tensors.

    Each slot stores ``h_flow`` (fp16), ``lddt_true`` (fp16),
    ``valid_mask`` (bool) and per-residue ``residue_index`` (int16).
    """

    def __init__(
        self,
        capacity: int,
        *,
        max_len: int,
        d_model: int,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        if int(capacity) < 1 or int(max_len) < 1 or int(d_model) < 1:
            raise ValueError("capacity, max_len and d_model must be > 0")
        self.capacity = int(capacity)
        self.max_len = int(max_len)
        self.d_model = int(d_model)
        self.dtype = dtype
        self.h_flow = torch.zeros(
            (self.capacity, self.max_len, self.d_model), dtype=dtype)
        self.lddt = torch.zeros(
            (self.capacity, self.max_len), dtype=torch.float16)
        self.valid = torch.zeros(
            (self.capacity, self.max_len), dtype=torch.bool)
        self.residue_index = torch.full(
            (self.capacity, self.max_len), -1, dtype=torch.int16)
        self.write_pos = 0
        self.size = 0

    def __len__(self) -> int:
        return int(self.size)

    @property
    def memory_bytes(self) -> int:
        return int(
            self.h_flow.numel() * self.h_flow.element_size()
            + self.lddt.numel() * self.lddt.element_size()
            + self.valid.numel() * self.valid.element_size()
            + self.residue_index.numel()
            * self.residue_index.element_size())

    def add_batch(
        self,
        h_flow: np.ndarray | torch.Tensor,
        lddt: np.ndarray | torch.Tensor,
        valid: np.ndarray | torch.Tensor,
        lengths: Sequence[int] | None = None,
    ) -> None:
        hf = torch.as_tensor(h_flow)
        if hf.ndim == 4 and hf.shape[1] == 1:
            hf = hf[:, 0]
        ld = torch.as_tensor(lddt)
        if ld.ndim == 3 and ld.shape[1] == 1:
            ld = ld[:, 0]
        vd = torch.as_tensor(valid)
        if vd.ndim == 3 and vd.shape[1] == 1:
            vd = vd[:, 0]
        vd = vd.to(torch.bool)
        batch_n = int(hf.shape[0])
        if ld.shape[0] != batch_n or vd.shape[0] != batch_n:
            raise ValueError("Mismatched replay batch dimensions")
        if lengths is None:
            lengths = [int(vd[b].sum().item()) for b in range(batch_n)]
        for b in range(batch_n):
            length = min(max(int(lengths[b]), 0), self.max_len)
            slot = int(self.write_pos)
            self.h_flow[slot].zero_()
            self.lddt[slot].zero_()
            self.valid[slot].zero_()
            self.residue_index[slot].fill_(-1)
            if length > 0:
                self.h_flow[slot, :length] = hf[b, :length].to(
                    self.dtype)
                self.lddt[slot, :length] = ld[b, :length].to(
                    torch.float16)
                self.valid[slot, :length] = vd[b, :length]
                self.residue_index[slot, :length] = torch.arange(
                    length, dtype=torch.int16)
            self.write_pos = (slot + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample_batch(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        idx = torch.randint(
            0, self.size, (int(batch_size),), generator=generator)
        return {
            "h_flow": self.h_flow[idx].to(torch.float32),
            "lddt": self.lddt[idx].to(torch.float32),
            "valid": self.valid[idx].to(torch.float32),
            "residue_index": self.residue_index[idx].clone(),
        }


def select_best_history_row(
    history: Sequence[Mapping[str, Any]],
    *,
    min_step: int = REPLAY_MIN_SELECT_STEP,
    metric: str = REPLAY_SELECTION_METRIC,
) -> dict[str, Any] | None:
    """Select lowest ``metric`` row whose step is >= ``min_step``.

    By default this selects the disjoint ``id_diag`` 50-bin CE, never the
    OOD ``valid`` split.
    """
    eligible = [
        dict(row) for row in history
        if int(row.get("step", -1)) >= int(min_step)
        and np.isfinite(float(row.get(metric, float("nan"))))
    ]
    if eligible:
        return min(
            eligible, key=lambda row: (
                float(row[metric]), int(row["step"])))
    if history:
        return dict(history[-1])
    return None


def train_plddt_head_onthefly(
    cfg: Any,
    checkpoint_path: Path | str,
    out_dir: Path | str,
    *,
    id_subset_source: Path | str | None = None,
    rollout_batches: int = REPLAY_ROLLOUT_BATCHES,
    steps_per_batch: int = REPLAY_STEPS_PER_BATCH,
    prefill_batches: int = REPLAY_PREFILL_BATCHES,
    batch_size: int = 32,
    buffer_capacity: int = REPLAY_BUFFER_CAPACITY,
    lr: float = DEFAULT_LR,
    weight_decay: float = 0.0,
    warmup_steps: int = REPLAY_WARMUP_STEPS,
    min_lr_ratio: float = 0.01,
    grad_clip: float = REPLAY_GRAD_CLIP,
    val_k: int = 2,
    id_k: int = 2,
    eval_every: int = REPLAY_EVAL_EVERY,
    min_select_step: int = REPLAY_MIN_SELECT_STEP,
    selection_metric: str = REPLAY_SELECTION_METRIC,
    seed: int = DEFAULT_SEED,
    d_model: int = DEFAULT_D_MODEL,
    n_heads: int = DEFAULT_N_HEADS,
    n_layers: int = DEFAULT_N_LAYERS,
    ffn_hidden: int | None = DEFAULT_FFN_HIDDEN,
    parsed_dir: Path | str | None = None,
    esm_cache_dir: Path | str | None = None,
    device: torch.device | None = None,
    force_eval_rollouts: bool = False,
    print_every: int = 1,
) -> dict[str, Any]:
    """Converged on-the-fly SF1 rollout training with a replay buffer."""
    from .cache import cache_pool_name, open_cache_reader
    from .evaluate import load_model_from_checkpoint

    if int(rollout_batches) < 1 or int(steps_per_batch) < 1:
        raise ValueError("rollout_batches and steps_per_batch must be > 0")
    if selection_metric not in REPLAY_SELECTION_LABELS:
        raise ValueError(
            f"Unknown selection_metric {selection_metric!r}; expected one "
            f"of {sorted(REPLAY_SELECTION_LABELS)}")
    selection_label = REPLAY_SELECTION_LABELS[selection_metric]
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parsed_root = Path(parsed_dir or cfg.data.parsed_dir)
    esm_root = Path(esm_cache_dir or cfg.cache.dir)
    train_pool = cache_pool_name(cfg, "train")
    reader = open_cache_reader(str(esm_root), train_pool, drop_pages=False)
    present = set(reader.meta.get("entries", {}).keys())
    train_meta = _read_json(parsed_root / "train_meta.json")
    valid_meta = _read_json(parsed_root / "valid_meta.json")
    id_records, id_meta = _load_id_subset_records(
        id_subset_source, checkpoint_path)
    train_recs, valid_recs, id_diag_recs, stats = select_replay_records(
        train_meta["records"], valid_meta["records"], id_records,
        present, seed=seed)

    model = load_model_from_checkpoint(
        cfg, str(checkpoint_path), device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def _eval_rollouts(
        name: str,
        records: Sequence[Mapping[str, Any]],
        *,
        split: str,
        reader_obj: Any,
        k: int,
        rollout_seed: int,
        label: str,
    ) -> tuple[Path, dict[str, Any]]:
        path = out_dir / f"{name}_rollouts.npz"
        if not force_eval_rollouts and path.is_file():
            cached = _load_val_rollouts(path)
            if (
                cached["K"] == int(k)
                and cached["h_flow"].shape[0] == len(records)
                and list(cached["files"]) == [
                    str(r["file"]) for r in records]
            ):
                print(
                    f"[PLDDT:onthefly] reusing fixed {name} rollouts",
                    flush=True)
                return path, cached
        print(
            f"[PLDDT:onthefly] generating fixed {name} rollouts "
            f"(N={len(records)}, K={k})", flush=True)
        rollouts = _collect_rollout_set(
            cfg, model, records, parsed_root=parsed_root,
            reader=reader_obj, num_samples=int(k),
            seed=int(rollout_seed), batch_size=int(batch_size),
            pad_to_len=MAX_LEN, device=device, label=label,
            split=split)
        _save_val_rollouts(path, rollouts)
        return path, rollouts

    valid_reader = open_cache_reader(
        str(esm_root), cache_pool_name(cfg, "valid"), drop_pages=False)
    valid_rollout_path, valid_rollouts = _eval_rollouts(
        "valid", valid_recs, split="valid", reader_obj=valid_reader,
        k=int(val_k), rollout_seed=int(seed) + 1000,
        label="valid-rollouts")
    id_rollout_path, id_rollouts = _eval_rollouts(
        "id_diag", id_diag_recs, split="train", reader_obj=reader,
        k=int(id_k), rollout_seed=int(seed) + 2000,
        label="id-diag-rollouts")

    base_cfg = _head_config(
        int(cfg.model.d_model), d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, ffn_hidden=ffn_hidden)
    torch.manual_seed(int(seed))
    head = build_plddt_head(base_cfg).to(device)
    base_cfg["ffn_hidden"] = int(head.ffn_hidden)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    eval_every = max(1, int(eval_every))
    total_steps = int(rollout_batches) * int(steps_per_batch)
    buffer = ReplayBuffer(
        int(buffer_capacity), max_len=MAX_LEN,
        d_model=int(cfg.model.d_model))

    history: list[dict[str, Any]] = []
    best_ce = float("inf")
    best_step = -1
    best_row: dict[str, Any] | None = None
    train_ce_sum = 0.0
    train_ce_count = 0
    fresh_rollouts = 0
    train_nan_total = 0
    order = np.random.default_rng(int(seed)).permutation(len(train_recs))
    order_pos = 0
    epoch = 0
    fresh_batch_seq = 0

    def _next_fresh_batch() -> list[dict[str, Any]]:
        nonlocal order, order_pos, epoch
        if not train_recs:
            raise ValueError("No plddt_train records available")
        target = min(int(batch_size), len(train_recs))
        picked: list[dict[str, Any]] = []
        while len(picked) < target:
            if order_pos >= len(order):
                epoch += 1
                order = np.random.default_rng(
                    int(seed) + 7919 * epoch).permutation(
                        len(train_recs))
                order_pos = 0
            take = min(target - len(picked), len(order) - order_pos)
            idxs = order[order_pos:order_pos + take]
            order_pos += take
            picked.extend(train_recs[int(i)] for i in idxs)
        return picked

    def _generate_to_buffer(prefix: str) -> None:
        nonlocal fresh_rollouts, train_nan_total, fresh_batch_seq
        batch_recs = _next_fresh_batch()
        gen = torch.Generator(device=device)
        gen.manual_seed(
            int(seed) * 1_000_003 + fresh_batch_seq * 7919 + 17)
        batch = _rollout_batch_data(
            cfg, model, batch_recs, parsed_root=parsed_root,
            reader=reader, num_samples=1, generator=gen,
            device=device)
        buffer.add_batch(
            batch["h_flow"][:, 0], batch["lddt"][:, 0],
            batch["valid"][:, 0], lengths=batch["lengths"])
        fresh_rollouts += len(batch_recs)
        train_nan_total += int(batch["mask_no_match_nan_count"])
        fresh_batch_seq += 1
        if prefix:
            print(
                f"[PLDDT:replay] {prefix} fresh={fresh_rollouts} "
                f"buffer={len(buffer)}", flush=True)

    t0 = time.time()
    for p_idx in range(int(prefill_batches)):
        _generate_to_buffer(
            f"prefill {p_idx + 1}/{int(prefill_batches)}")
    sampler_gen = torch.Generator(device="cpu")
    sampler_gen.manual_seed(int(seed) + 555)
    step = 0
    for _r_idx in range(int(rollout_batches)):
        _generate_to_buffer("")
        for _ in range(int(steps_per_batch)):
            step += 1
            sample = buffer.sample_batch(
                int(batch_size), generator=sampler_gen)
            hf = sample["h_flow"].to(device)
            ld = sample["lddt"].to(device)
            vd = sample["valid"].to(device)
            head.train()
            logits = head(hf, vd)
            loss = masked_bin_cross_entropy(logits, ld, vd)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), float(grad_clip))
            step_lr = _lr_for_step(
                step - 1, total_steps, float(lr),
                warmup_steps=int(warmup_steps),
                min_lr_ratio=float(min_lr_ratio))
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            optimizer.step()
            train_ce_sum += float(loss.item())
            train_ce_count += 1
            is_last = step == total_steps
            if step % eval_every == 0 or is_last:
                val_metrics = evaluate_rollout_set(
                    head, valid_rollouts, device=device)
                id_metrics = evaluate_rollout_set(
                    head, id_rollouts, device=device)
                train_ce = train_ce_sum / max(train_ce_count, 1)
                row: dict[str, Any] = {
                    "step": int(step),
                    "fresh_rollouts_seen": int(fresh_rollouts),
                    "train_ce": float(train_ce),
                    "valid_ce": float(val_metrics["ce_nats"]),
                    "valid_mae": float(val_metrics["mae"]),
                    "valid_ece": float(val_metrics["ece"]),
                    "valid_pooled_rho": float(
                        val_metrics["spearman"]),
                    "valid_prot_rho": float(
                        val_metrics["protein_rho"]),
                    "id_ce": float(id_metrics["ce_nats"]),
                    "id_mae": float(id_metrics["mae"]),
                    "id_ece": float(id_metrics["ece"]),
                    "id_pooled_rho": float(id_metrics["spearman"]),
                    "id_prot_rho": float(id_metrics["protein_rho"]),
                    "lr": float(step_lr),
                    "wall_seconds": float(time.time() - t0),
                    "buffer_size": int(len(buffer)),
                    "mask_no_match_nan_count": int(train_nan_total),
                }
                history.append(row)
                if (
                    len(history) % max(int(print_every), 1) == 0
                    or is_last
                ):
                    print(
                        f"[PLDDT:replay] step {step}/{total_steps} "
                        f"fresh={fresh_rollouts} "
                        f"train_ce={train_ce:.4f} "
                        f"valid_ce={val_metrics['ce_nats']:.4f} "
                        f"valid_mae={val_metrics['mae']:.4f} "
                        f"valid_rho={val_metrics['spearman']:.4f} "
                        f"id_ce={id_metrics['ce_nats']:.4f} "
                        f"id_mae={id_metrics['mae']:.4f}",
                        flush=True)
                select_value = (
                    val_metrics["ce_nats"]
                    if selection_metric == "valid_ce"
                    else id_metrics["ce_nats"])
                if (
                    step >= int(min_select_step)
                    and np.isfinite(select_value)
                    and select_value < best_ce - 1e-9
                ):
                    best_ce = float(select_value)
                    best_step = int(step)
                    best_row = dict(row)
                    torch.save(
                        {k: v.detach().cpu()
                         for k, v in head.state_dict().items()},
                        out_dir / "best.pt")
                train_ce_sum = 0.0
                train_ce_count = 0
    wall_seconds = float(time.time() - t0)
    last_state = {
        k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save(last_state, out_dir / "last.pt")
    if best_step < 0:
        fallback_row = select_best_history_row(
            history, min_step=int(min_select_step),
            metric=selection_metric)
        best_row = fallback_row
        best_step = int(fallback_row["step"]) if fallback_row else total_steps
        best_ce = (
            float(fallback_row[selection_metric])
            if fallback_row and np.isfinite(
                float(fallback_row.get(
                    selection_metric, float("nan"))))
            else float("inf"))
        torch.save(last_state, out_dir / "best.pt")
    final_cfg = dict(base_cfg)
    final_cfg.update({
        "n_params": int(count_parameters(head)),
        "selection_metric": selection_label,
        "selection_metric_key": selection_metric,
        "best_step": int(best_step),
        "history_best": best_row,
        "training": {
            "seed": int(seed),
            "steps": int(total_steps),
            "optimizer_steps": int(total_steps),
            "rollout_batches": int(rollout_batches),
            "steps_per_batch": int(steps_per_batch),
            "prefill_batches": int(prefill_batches),
            "batch_size": int(batch_size),
            "buffer_capacity": int(buffer_capacity),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "warmup_steps": int(warmup_steps),
            "min_lr_ratio": float(min_lr_ratio),
            "grad_clip": float(grad_clip),
            "eval_every": int(eval_every),
            "min_select_step": int(min_select_step),
            "selection_metric": selection_label,
            "loss": "per_protein_masked_50bin_cross_entropy",
            "n_train": len(train_recs),
            "n_valid": len(valid_recs),
            "n_id_diag": len(id_diag_recs),
            "val_k": int(val_k),
            "id_k": int(id_k),
            "fresh_rollouts_seen": int(fresh_rollouts),
            "wall_seconds": wall_seconds,
            "checkpoint": str(checkpoint_path),
        },
        "rollout": {
            "sampler": ROLLOUT_SAMPLER,
            "tau": float(ROLLOUT_TAU),
            "eta": float(ROLLOUT_ETA),
            "steps": int(ROLLOUT_STEPS),
            "num_samples": 1,
        },
        "eval_rollouts": {
            "valid": {
                "path": valid_rollout_path.name,
                "K": int(val_k),
                "seed": int(seed) + 1000,
                "mask_no_match_nan_count": int(
                    valid_rollouts["mask_no_match_nan_count"]),
            },
            "id_diag": {
                "path": id_rollout_path.name,
                "K": int(id_k),
                "seed": int(seed) + 2000,
                "mask_no_match_nan_count": int(
                    id_rollouts["mask_no_match_nan_count"]),
            },
        },
    })
    _write_json(out_dir / "config.json", final_cfg)
    _write_json(out_dir / "train_history.json", {
        "format": "foldit-plddt-replay-train-history-v1",
        "head": "sf1",
        "created_at": _utcnow(),
        "history": history,
        "best_step": int(best_step),
        "best_row": best_row,
        "last_step": int(total_steps),
        "last_row": history[-1] if history else None,
    })
    csv_path = out_dir / "train_history.csv"
    if history:
        fieldnames: list[str] = []
        for row in history:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
    manifest = {
        "format": "foldit-plddt-replay-train-manifest-v1",
        "created_at": _utcnow(),
        "finished_at": _utcnow(),
        "head": "sf1",
        "checkpoint": str(checkpoint_path),
        "rollout_cache": None,
        "cache_pool": train_pool,
        "parsed_dir": str(parsed_root),
        "esm_cache_dir": str(esm_root),
        "split": "train",
        "test_split_read": False,
        "seed": int(seed),
        "selection": {
            "source": id_meta["source"],
            "id_subset_seed": id_meta.get("seed"),
            "id_subset_n": int(id_meta.get("n", len(id_records))),
            "plddt_train_size": len(train_recs),
            "valid_eval_size": len(valid_recs),
            "id_diag_size": len(id_diag_recs),
            "selection_metric": selection_label,
            "selection_metric_key": selection_metric,
            "min_select_step": int(min_select_step),
        },
        "stats": stats,
        "splits": {
            "plddt_train": [
                {
                    "file": str(r["file"]),
                    "chain": str(r.get("chain", "")),
                    "length": int(r["length"]),
                    "cluster": r.get("cluster"),
                }
                for r in train_recs
            ],
            "valid": [
                {
                    "file": str(r["file"]),
                    "chain": str(r.get("chain", "")),
                    "length": int(r["length"]),
                    "cluster": r.get("cluster"),
                }
                for r in valid_recs
            ],
            "id_diag": [
                {
                    "file": str(r["file"]),
                    "chain": str(r.get("chain", "")),
                    "length": int(r["length"]),
                    "cluster": r.get("cluster"),
                }
                for r in id_diag_recs
            ],
        },
        "rollout": {
            "sampler": ROLLOUT_SAMPLER,
            "tau": float(ROLLOUT_TAU),
            "eta": float(ROLLOUT_ETA),
            "steps": int(ROLLOUT_STEPS),
            "samples_per_protein": 1,
        },
        "eval_rollouts": {
            "valid": {
                "path": valid_rollout_path.name,
                "K": int(val_k),
                "seed": int(seed) + 1000,
                "n_rollouts": int(len(valid_recs) * int(val_k)),
                "mask_no_match_nan_count": int(
                    valid_rollouts["mask_no_match_nan_count"]),
            },
            "id_diag": {
                "path": id_rollout_path.name,
                "K": int(id_k),
                "seed": int(seed) + 2000,
                "n_rollouts": int(len(id_diag_recs) * int(id_k)),
                "mask_no_match_nan_count": int(
                    id_rollouts["mask_no_match_nan_count"]),
            },
        },
        "replay_buffer": {
            "capacity": int(buffer_capacity),
            "max_len": int(MAX_LEN),
            "d_model": int(cfg.model.d_model),
            "dtype": "float16",
            "memory_bytes": int(buffer.memory_bytes),
            "prefill_batches": int(prefill_batches),
            "rollout_batches": int(rollout_batches),
            "steps_per_batch": int(steps_per_batch),
            "total_optimizer_steps": int(total_steps),
            "fresh_rollouts_seen": int(fresh_rollouts),
        },
        "training": {
            "steps": int(total_steps),
            "optimizer_steps": int(total_steps),
            "batch_size": int(batch_size),
            "fresh_rollouts_seen": int(fresh_rollouts),
            "wall_seconds": wall_seconds,
            "rollouts_per_second": (
                float(fresh_rollouts) / max(wall_seconds, 1e-9)),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "warmup_steps": int(warmup_steps),
            "min_lr_ratio": float(min_lr_ratio),
            "min_lr": float(lr) * float(min_lr_ratio),
            "grad_clip": float(grad_clip),
            "eval_every": int(eval_every),
            "min_select_step": int(min_select_step),
            "selection_metric": selection_label,
            "loss": "per_protein_masked_50bin_cross_entropy",
            "n_train": len(train_recs),
            "n_valid": len(valid_recs),
            "n_id_diag": len(id_diag_recs),
            "val_k": int(val_k),
            "id_k": int(id_k),
            "seed": int(seed),
        },
        "validation_rollouts": {
            "path": valid_rollout_path.name,
            "K": int(val_k),
            "seed": int(seed) + 1000,
            "n_rollouts": int(len(valid_recs) * int(val_k)),
            "mask_no_match_nan_count": int(
                valid_rollouts["mask_no_match_nan_count"]),
        },
        "mask_no_match_nan_count": {
            "train_rollouts": int(train_nan_total),
            "valid_rollouts": int(
                valid_rollouts["mask_no_match_nan_count"]),
            "id_diag_rollouts": int(
                id_rollouts["mask_no_match_nan_count"]),
        },
        "best_step": int(best_step),
        "best_selection_metric": selection_label,
        "best_selection_ce_nats": float(best_ce),
        "best_id_ce_nats": (
            float(best_row["id_ce"]) if best_row else float("nan")),
        "best_valid_ce_nats": (
            float(best_row["valid_ce"]) if best_row else float("nan")),
        "best_val_ce_nats": (
            float(best_row["valid_ce"]) if best_row else float("nan")),
        "best_valid_row": best_row,
        "best_valid_mae": (
            float(best_row["valid_mae"]) if best_row else float("nan")),
        "best_val_mae_step": int(best_step),
        "best_val_mae": (
            float(best_row["valid_mae"]) if best_row else float("nan")),
        "best_valid_mae_step": int(best_step),
        "best_valid_mae_row": best_row,
    }
    _write_json(out_dir / "train_manifest.json", manifest)
    return {
        "config": final_cfg,
        "manifest": manifest,
        "history": history,
        "best_step": int(best_step),
        "best_row": best_row,
        "best_selection_ce": float(best_ce),
        "best_val_ce": (
            float(best_row["valid_ce"]) if best_row else float("nan")),
        "selection_metric": selection_label,
        "n_params": int(count_parameters(head)),
    }


# ---------------------------------------------------------------------------
# Evaluation on valid (both heads, identical suite + 250-draw reranking)
# ---------------------------------------------------------------------------


def _valid_sequences_for_archives(
    cfg: Any,
    ids: Sequence[str],
    chains: Sequence[str],
    lengths: Sequence[int],
    *,
    split: str = "valid",
) -> list[str]:
    from .data import ProteinFlowMonomerDataset

    ds = ProteinFlowMonomerDataset(cfg, split)
    lookup = {
        (str(r["file"]), str(r.get("chain", ""))): r
        for r in ds.records
    }
    seqs: list[str] = []
    for i, (pid, chain, length) in enumerate(
        zip(ids, chains, lengths, strict=True)
    ):
        rec = lookup.get((str(pid), str(chain)))
        if rec is None:
            raise ValueError(
                f"Valid archive protein {pid} chain {chain} is not in the "
                "filtered valid dataset")
        if int(rec["length"]) != int(length):
            raise ValueError(
                f"Length mismatch for {pid} chain {chain}: archive "
                f"{length} vs dataset {rec['length']}")
        seqs.append(str(rec["seq"]))
    return seqs


def evaluate_plddt_heads(
    cfg: Any,
    plddt_root: Path | str,
    archives_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
    head_checkpoint: Path | str | None = None,
    device: torch.device | None = None,
    chunk_size: int = 25,
    max_proteins: int | None = None,
    split: str = "valid",
) -> dict[str, Any]:
    """Evaluate the SF1 pLDDT head on valid incl. 250-draw reranking."""
    from .cache import (cache_pool_name, open_cache_reader,
                       sequence_checksum)
    from .evaluate import load_model_from_checkpoint
    from .flow import zero_com
    from .metrics import pairwise_tm
    from .schema import load_samples_archive

    plddt_root = Path(plddt_root)
    archives_dir = Path(archives_dir)
    out_dir = (
        Path(out_dir) if out_dir is not None
        else plddt_root / "eval_valid")
    out_dir.mkdir(parents=True, exist_ok=True)
    if int(chunk_size) < 25:
        raise ValueError("chunk_size must be >= 25 for K=25 mean metrics")
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    head, head_cfg = load_plddt_head(
        plddt_root, device, checkpoint=head_checkpoint)
    if checkpoint_path is None:
        for rel in (
            "train_manifest.json",
            "rollout_cache/rollout_manifest.json",
        ):
            path = plddt_root / rel
            if path.is_file():
                checkpoint_path = _read_json(path).get("checkpoint")
                if checkpoint_path:
                    break
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required")
    archive_paths = sorted(
        archives_dir.glob("model_*/samples.npz"),
        key=lambda p: p.parent.name)
    if not archive_paths:
        raise FileNotFoundError(
            f"No model_*/samples.npz archives under {archives_dir}")
    loaded = [
        load_samples_archive(
            path, cutoff=float(cfg.flow.lddt_cutoff),
            thresholds=tuple(
                float(c) for c in cfg.flow.lddt_thresholds))
        for path in archive_paths
    ]
    reference = loaded[0]
    for arch in loaded[1:]:
        if (
            arch["ids"] != reference["ids"]
            or arch["chains"] != reference["chains"]
            or not np.array_equal(arch["valid"], reference["valid"])
        ):
            raise ValueError("Archives do not share the same protein list")
    M = len(loaded)
    K = int(reference["coords"].shape[1])
    N = len(reference["ids"])
    if max_proteins is not None:
        N = min(N, int(max_proteins))
    ids = [str(x) for x in reference["ids"][:N]]
    chains = [str(x) for x in reference["chains"][:N]]
    lengths = [int(x) for x in reference["lengths"][:N]]
    lmax = int(reference["coords"].shape[2])
    for arch in loaded:
        if arch["lddt_hard"] is None or arch["tm_vs_true"] is None:
            raise ValueError(
                "Archives must contain lddt_hard and tm_vs_true for pLDDT "
                "evaluation")
    valid_pad = reference["valid"][:N].astype(bool)
    coords_models = np.stack(
        [a["coords"][:N] for a in loaded], axis=0)
    lddt_models = np.stack(
        [np.asarray(a["lddt_hard"][:N], dtype=np.float32) for a in loaded],
        axis=0)
    tm_models = np.stack(
        [np.asarray(a["tm_vs_true"][:N], dtype=np.float32)
         for a in loaded], axis=0)
    medoids_models = np.stack(
        [np.asarray(a["medoid"][:N], dtype=np.int64) for a in loaded],
        axis=0)
    finite_all = np.isfinite(lddt_models).all(axis=(0, 2))
    valid_all = valid_pad & finite_all
    excluded_no_match = int(valid_pad.sum() - valid_all.sum())
    seqs = _valid_sequences_for_archives(
        cfg, ids, chains, lengths, split=split)
    reader = open_cache_reader(
        cfg.cache.dir, cache_pool_name(cfg, split), drop_pages=False)
    model_00 = load_model_from_checkpoint(
        cfg, str(checkpoint_path), device)
    model_00.eval()
    use_amp = device.type == "cuda" and bool(cfg.training.amp)
    scale = float(cfg.data.coord_scale)
    centers = plddt_bin_centers(
        N_PLDDT_BINS, device=device, dtype=torch.float32)

    shared = {
        "ids": np.array(ids),
        "chains": np.array(chains),
        "lengths": np.array(lengths, dtype=np.int64),
        "valid": valid_all.astype(np.uint8),
        "hard_lddt_res_k1": np.zeros((N, lmax), dtype=np.float32),
        "hard_lddt_res_k25": np.zeros((N, lmax), dtype=np.float32),
        "hard_lddt_prot_k1": np.zeros(N, dtype=np.float32),
        "hard_lddt_prot_k25": np.zeros(N, dtype=np.float32),
        "tm_k1": np.zeros(N, dtype=np.float32),
        "tm_k25": np.zeros(N, dtype=np.float32),
        "tm_mean_250": np.zeros(N, dtype=np.float32),
        "tm_ens_medoid": np.zeros(N, dtype=np.float32),
        "tm_oracle_250": np.zeros(N, dtype=np.float32),
        "hard_lddt_mean_250": np.zeros(N, dtype=np.float32),
        "ens_medoid_idx": np.zeros(N, dtype=np.int32),
    }
    per_head = {
        "plddt_res_k1": np.zeros((N, lmax), dtype=np.float32),
        "plddt_res_k25": np.zeros((N, lmax), dtype=np.float32),
        "plddt_prot_k1": np.zeros(N, dtype=np.float32),
        "plddt_prot_k25": np.zeros(N, dtype=np.float32),
        "ce50_k1": np.zeros(N, dtype=np.float32),
        "ce50_k25": np.zeros(N, dtype=np.float32),
        "rerank_idx": np.zeros(N, dtype=np.int32),
        "rerank_tm": np.zeros(N, dtype=np.float32),
        "rerank_hard_lddt": np.zeros(N, dtype=np.float32),
        "k25_selected_idx": np.zeros(N, dtype=np.int32),
        "k25_selected_tm": np.zeros(N, dtype=np.float32),
        "k25_selected_hard_lddt": np.zeros(N, dtype=np.float32),
        "rank_rho_tm": np.zeros(N, dtype=np.float32),
        "rank_rho_lddt": np.zeros(N, dtype=np.float32),
        "plddt250": np.zeros((N, M * K), dtype=np.float32),
    }
    total_draws = M * K
    with torch.no_grad():
        for i in range(N):
            length = int(lengths[i])
            v_np = valid_all[i, :length]
            v_pad = valid_pad[i, :length]
            c250 = coords_models[:, i].reshape(
                total_draws, lmax, 3)[:, :length, :].astype(np.float32)
            l250 = lddt_models[:, i].reshape(
                total_draws, lmax)[:, :length].astype(np.float32)
            t250 = tm_models[:, i].reshape(total_draws).astype(np.float64)
            m250 = medoids_models[:, i].reshape(M)
            candidates = np.stack([
                coords_models[m, i, int(m250[m]), :length]
                for m in range(M)], axis=0)
            pair_mat = pairwise_tm(candidates)
            best_m = int(np.argmax(pair_mat.sum(axis=1)))
            ens_idx = best_m * K + int(m250[best_m])
            shared["tm_mean_250"][i] = float(t250.mean())
            shared["tm_ens_medoid"][i] = float(t250[ens_idx])
            shared["tm_oracle_250"][i] = float(t250.max())
            shared["hard_lddt_mean_250"][i] = float(
                l250[:, v_np].mean() if v_np.any() else float("nan"))
            shared["ens_medoid_idx"][i] = int(ens_idx)
            shared["tm_k1"][i] = float(t250[0])
            shared["tm_k25"][i] = float(t250[:25].mean())
            shared["hard_lddt_res_k1"][i, :length] = l250[0]
            shared["hard_lddt_res_k25"][i, :length] = l250[:25].mean(
                axis=0)
            shared["hard_lddt_prot_k1"][i] = float(
                l250[0, v_np].mean() if v_np.any() else float("nan"))
            shared["hard_lddt_prot_k25"][i] = float(
                l250[:25].mean(axis=0)[v_np].mean()
                if v_np.any() else float("nan"))
            rows = reader.rows(sequence_checksum(seqs[i]))
            esm_np = np.asarray(rows, copy=True).astype(np.uint16)
            esm_t = torch.from_numpy(esm_np).view(
                torch.bfloat16).to(device)[None]
            valid_1 = torch.from_numpy(
                v_pad.astype(np.float32))[None].to(device)
            valid_score = torch.from_numpy(
                v_np.astype(np.float32))[None].to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                tokens_1 = model_00.encode_sequence(esm_t, valid_1)
            scores_all = np.zeros(total_draws, dtype=np.float32)
            for start in range(0, total_draws, int(chunk_size)):
                end = min(start + int(chunk_size), total_draws)
                B = end - start
                coords_b = torch.from_numpy(
                    c250[start:end]).to(device).float()
                valid_b = valid_1.expand(B, length)
                score_b = valid_score.expand(B, length)
                tokens_b = tokens_1.expand(B, length, tokens_1.shape[-1])
                x1 = zero_com(coords_b, valid_b) / scale
                t_ones = torch.ones(B, device=device)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    _out, lat = model_00(
                        tokens_b, x1, t_ones, valid_b, return_latents=True)
                h_flow = lat["flow"].float()
                logits = head(h_flow, valid_b)
                p_vec = expected_plddt(logits, centers)
                v_sum = score_b.sum(dim=1).clamp(min=1.0)
                scores = (p_vec * score_b).sum(dim=1) / v_sum
                scores_all[start:end] = scores.cpu().numpy()
                if start == 0:
                    m_v = score_b[0] > 0
                    # K=1 single-shot (model_00 draw 0)
                    p0 = p_vec[0]
                    probs0 = torch.softmax(logits[0].float(), dim=-1)
                    lddt0_t = torch.from_numpy(
                        np.nan_to_num(l250[0], nan=0.0)).to(
                        device).float()
                    target0 = lddt_to_bin(lddt0_t)
                    ce0 = -torch.log(
                        probs0.gather(-1, target0[:, None]).squeeze(-1)
                        .clamp_min(1e-12))
                    per_head["plddt_res_k1"][i, :length] = (
                        p0.cpu().numpy())
                    per_head["plddt_prot_k1"][i] = float(
                        p0[m_v].mean().item()
                        if m_v.any() else float("nan"))
                    per_head["ce50_k1"][i] = float(
                        ce0[m_v].mean().item()
                        if m_v.any() else float("nan"))
                    # K=25 mean (draws 0..24)
                    lddt25_np = np.nan_to_num(
                        l250[:25], nan=0.0).mean(axis=0)
                    lddt25_t = torch.from_numpy(
                        lddt25_np).to(device).float()
                    probs = torch.softmax(logits[:25].float(), dim=-1)
                    mean_probs = probs.mean(dim=0)
                    p25_res = (mean_probs * centers.float()).sum(dim=-1)
                    target25 = lddt_to_bin(lddt25_t)
                    ce25 = -torch.log(
                        mean_probs.gather(
                            -1, target25[:, None]).squeeze(-1)
                        .clamp_min(1e-12))
                    per_head["plddt_res_k25"][i, :length] = (
                        p25_res.cpu().numpy())
                    per_head["plddt_prot_k25"][i] = float(
                        p25_res[m_v].mean().item()
                        if m_v.any() else float("nan"))
                    per_head["ce50_k25"][i] = float(
                        ce25[m_v].mean().item()
                        if m_v.any() else float("nan"))
            lddt_mean_draw = (
                l250[:, v_np].mean(axis=1)
                if v_np.any() else np.zeros(total_draws))
            sc = scores_all.astype(np.float64)
            per_head["plddt250"][i] = sc
            idx = int(np.argmax(sc))
            per_head["rerank_idx"][i] = idx
            per_head["rerank_tm"][i] = float(t250[idx])
            per_head["rerank_hard_lddt"][i] = float(
                l250[idx, v_np].mean()
                if v_np.any() else float("nan"))
            idx25 = int(np.argmax(sc[:25]))
            per_head["k25_selected_idx"][i] = idx25
            per_head["k25_selected_tm"][i] = float(t250[idx25])
            per_head["k25_selected_hard_lddt"][i] = float(
                l250[idx25, v_np].mean()
                if v_np.any() else float("nan"))
            per_head["rank_rho_tm"][i] = spearman(sc, t250)
            per_head["rank_rho_lddt"][i] = spearman(sc, lddt_mean_draw)
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[PLDDT:eval] {i + 1}/{N}")
    arrays_out: dict[str, Any] = dict(shared)
    for key, arr in per_head.items():
        arrays_out[f"sf1_{key}"] = arr
    npz_path = out_dir / "plddt_valid.npz"
    np.savez_compressed(npz_path, **arrays_out)
    summary = _summarize_plddt_eval(
        arrays_out, sf1_cfg=head_cfg, archives_dir=archives_dir,
        checkpoint=str(checkpoint_path), M=M, K=K, N=N,
        mask_no_match_excluded_residues=excluded_no_match)
    _write_json(out_dir / "plddt_eval_summary.json", summary)
    return summary


def _calibration_from_npz(
    arrays: Mapping[str, Any], prefix: str, variant: str
) -> dict[str, Any]:
    ids = ["k1", "k25"]
    if variant not in ids:
        raise ValueError(variant)
    mask = np.asarray(arrays["valid"], dtype=bool)
    pred_res = np.asarray(
        arrays[f"{prefix}_plddt_res_{variant}"], dtype=np.float64)
    true_res = np.asarray(
        arrays[f"hard_lddt_res_{variant}"], dtype=np.float64)
    res_stats = calibration_stats(pred_res, true_res, mask, n_bins=10)
    pred_prot = np.asarray(
        arrays[f"{prefix}_plddt_prot_{variant}"], dtype=np.float64)
    true_prot = np.asarray(
        arrays[f"hard_lddt_prot_{variant}"], dtype=np.float64)
    prot_stats = calibration_stats(
        pred_prot, true_prot, np.ones(pred_prot.shape), n_bins=10)
    ce = np.asarray(arrays[f"{prefix}_ce50_{variant}"], dtype=np.float64)
    ce_finite = ce[np.isfinite(ce)]
    return {
        "residue": res_stats,
        "protein": prot_stats,
        "ce50_nats_mean": (
            float(ce_finite.mean()) if ce_finite.size else float("nan")),
        "ce50_nats_median": (
            float(np.median(ce_finite)) if ce_finite.size else float("nan")),
    }


def _summarize_plddt_eval(
    arrays: Mapping[str, Any],
    *,
    sf1_cfg: Mapping[str, Any],
    archives_dir: Path,
    checkpoint: str,
    M: int,
    K: int,
    N: int,
    mask_no_match_excluded_residues: int = 0,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "format": "foldit-plddt-eval-v3",
        "created_at": _utcnow(),
        "N": int(N),
        "M": int(M),
        "K": int(K),
        "total_draws": int(M * K),
        "archives_dir": str(archives_dir),
        "checkpoint": str(checkpoint),
        "mask_no_match_excluded_residues": int(
            mask_no_match_excluded_residues),
        "heads": {
            "sf1": {
                "path": "sf1_head",
                "n_params": sf1_cfg.get("n_params"),
                "best_step": sf1_cfg.get(
                    "best_step", sf1_cfg.get("best_epoch")),
                "config": dict(sf1_cfg),
            },
        },
        "calibration": {},
        "reranking": {},
        "shared": {},
    }
    pref = "sf1"
    summary["calibration"][pref] = {
        "k1": _calibration_from_npz(arrays, pref, "k1"),
        "k25": _calibration_from_npz(arrays, pref, "k25"),
    }
    rerank_tm = np.asarray(arrays[f"{pref}_rerank_tm"], dtype=np.float64)
    rerank_lddt = np.asarray(
        arrays[f"{pref}_rerank_hard_lddt"], dtype=np.float64)
    rho_tm = np.asarray(arrays[f"{pref}_rank_rho_tm"], dtype=np.float64)
    rho_lddt = np.asarray(
        arrays[f"{pref}_rank_rho_lddt"], dtype=np.float64)
    finite_tm = rerank_tm[np.isfinite(rerank_tm)]
    finite_lddt = rerank_lddt[np.isfinite(rerank_lddt)]
    finite_rho_tm = rho_tm[np.isfinite(rho_tm)]
    finite_rho_lddt = rho_lddt[np.isfinite(rho_lddt)]
    summary["reranking"][pref] = {
        "tm_reranked_mean": (
            float(finite_tm.mean()) if finite_tm.size else float("nan")),
        "tm_reranked_median": (
            float(np.median(finite_tm)) if finite_tm.size
            else float("nan")),
        "hard_lddt_reranked_mean": (
            float(finite_lddt.mean()) if finite_lddt.size
            else float("nan")),
        "rank_rho_tm_mean": (
            float(finite_rho_tm.mean()) if finite_rho_tm.size
            else float("nan")),
        "rank_rho_tm_median": (
            float(np.median(finite_rho_tm)) if finite_rho_tm.size
            else float("nan")),
        "rank_rho_tm_fraction_positive": (
            float((finite_rho_tm > 0).mean())
            if finite_rho_tm.size else float("nan")),
        "rank_rho_lddt_mean": (
            float(finite_rho_lddt.mean())
            if finite_rho_lddt.size else float("nan")),
        "rank_rho_lddt_median": (
            float(np.median(finite_rho_lddt))
            if finite_rho_lddt.size else float("nan")),
        "rank_rho_lddt_fraction_positive": (
            float((finite_rho_lddt > 0).mean())
            if finite_rho_lddt.size else float("nan")),
    }
    tm_mean = np.asarray(arrays["tm_mean_250"], dtype=np.float64)
    tm_ens = np.asarray(arrays["tm_ens_medoid"], dtype=np.float64)
    tm_oracle = np.asarray(arrays["tm_oracle_250"], dtype=np.float64)
    lddt_mean = np.asarray(
        arrays["hard_lddt_mean_250"], dtype=np.float64)
    summary["shared"] = {
        "tm_mean_250": float(np.nanmean(tm_mean)),
        "tm_ens_medoid": float(np.nanmean(tm_ens)),
        "tm_oracle_250": float(np.nanmean(tm_oracle)),
        "hard_lddt_mean_250": float(np.nanmean(lddt_mean)),
        "tm_k1": float(np.nanmean(
            np.asarray(arrays["tm_k1"], dtype=np.float64))),
        "tm_k25": float(np.nanmean(
            np.asarray(arrays["tm_k25"], dtype=np.float64))),
    }
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cache_p = sub.add_parser("cache", help="Build train-only rollout cache")
    cache_p.add_argument("--config", required=True)
    cache_p.add_argument("--checkpoint", required=True)
    cache_p.add_argument("--out-root", type=Path, required=True)
    cache_p.add_argument("--parsed-dir", type=Path, default=None)
    cache_p.add_argument("--esm-cache-dir", type=Path, default=None)
    cache_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    cache_p.add_argument("--n-total", type=int, default=COHORT_SIZE)
    cache_p.add_argument("--n-val", type=int, default=INTERNAL_VAL_SIZE)
    cache_p.add_argument("--batch-size", type=int, default=32)
    cache_p.add_argument("--force", action="store_true")

    train_p = sub.add_parser(
        "train", help="Train the SF1 pLDDT head from a rollout cache")
    train_p.add_argument("--out-root", type=Path, required=True)
    train_p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train_p.add_argument("--batch-size", type=int,
                         default=DEFAULT_BATCH_SIZE)
    train_p.add_argument("--lr", type=float, default=DEFAULT_LR)
    train_p.add_argument("--weight-decay", type=float,
                         default=DEFAULT_WEIGHT_DECAY)
    train_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_p.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    train_p.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    train_p.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    train_p.add_argument("--ffn-hidden", type=int, default=None)
    train_p.add_argument("--force", action="store_true")

    otf_p = sub.add_parser(
        "train-onthefly",
        help="Train SF1 on-the-fly with a rolling replay buffer")
    otf_p.add_argument("--config", required=True)
    otf_p.add_argument("--checkpoint", required=True)
    otf_p.add_argument("--out-dir", type=Path, required=True)
    otf_p.add_argument("--id-subset", type=Path, default=None)
    otf_p.add_argument(
        "--rollout-batches", type=int, default=REPLAY_ROLLOUT_BATCHES)
    otf_p.add_argument(
        "--steps-per-batch", type=int, default=REPLAY_STEPS_PER_BATCH)
    otf_p.add_argument(
        "--prefill-batches", type=int, default=REPLAY_PREFILL_BATCHES)
    otf_p.add_argument("--batch-size", type=int, default=32)
    otf_p.add_argument(
        "--buffer-capacity", type=int, default=REPLAY_BUFFER_CAPACITY)
    otf_p.add_argument("--lr", type=float, default=DEFAULT_LR)
    otf_p.add_argument("--weight-decay", type=float, default=0.0)
    otf_p.add_argument(
        "--warmup-steps", type=int, default=REPLAY_WARMUP_STEPS)
    otf_p.add_argument("--min-lr-ratio", type=float, default=0.01)
    otf_p.add_argument("--grad-clip", type=float, default=REPLAY_GRAD_CLIP)
    otf_p.add_argument("--val-k", type=int, default=2)
    otf_p.add_argument("--id-k", type=int, default=2)
    otf_p.add_argument(
        "--eval-every", type=int, default=REPLAY_EVAL_EVERY)
    otf_p.add_argument(
        "--min-select-step", type=int, default=REPLAY_MIN_SELECT_STEP)
    otf_p.add_argument(
        "--selection-metric", choices=tuple(REPLAY_SELECTION_LABELS),
        default=REPLAY_SELECTION_METRIC,
        help="Checkpoint selection metric (default: disjoint id_diag CE)")
    otf_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    otf_p.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    otf_p.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    otf_p.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    otf_p.add_argument("--ffn-hidden", type=int, default=None)
    otf_p.add_argument("--parsed-dir", type=Path, default=None)
    otf_p.add_argument("--esm-cache-dir", type=Path, default=None)
    otf_p.add_argument("--force-eval-rollouts", action="store_true")
    otf_p.add_argument("--print-every", type=int, default=1)

    eval_p = sub.add_parser(
        "eval", help="Evaluate the SF1 pLDDT head on valid")
    eval_p.add_argument("--config", required=True)
    eval_p.add_argument("--out-root", type=Path, required=True)
    eval_p.add_argument("--archives-dir", type=Path, required=True)
    eval_p.add_argument("--out-dir", type=Path, default=None)
    eval_p.add_argument("--checkpoint", type=Path, default=None)
    eval_p.add_argument("--head-checkpoint", type=Path, default=None)
    eval_p.add_argument("--chunk-size", type=int, default=25)
    eval_p.add_argument("--max-proteins", type=int, default=None)
    eval_p.add_argument("--split", default="valid")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    from .config import load_config

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "cache":
        cfg = load_config(args.config)
        manifest = build_rollout_cache(
            cfg, args.checkpoint, args.out_root,
            parsed_dir=args.parsed_dir,
            esm_cache_dir=args.esm_cache_dir,
            seed=args.seed, n_total=args.n_total, n_val=args.n_val,
            batch_size=args.batch_size, force=args.force)
        print(
            f"[PLDDT:cache] {manifest['selection_stats']['n_train']} train "
            f"/ {manifest['selection_stats']['n_internal_val']} internal "
            f"val; total_rows={manifest['total_rows']}")
        return
    if args.command == "train":
        cache_dir = args.out_root / "rollout_cache"
        target = args.out_root / "sf1_seq"
        if (target / "best.pt").is_file() and not args.force:
            print(f"[PLDDT:train] REUSE {target}")
            return
        result = train_plddt_head(
            cache_dir, target, seed=args.seed,
            epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, weight_decay=args.weight_decay,
            d_model=args.d_model, n_heads=args.n_heads,
            n_layers=args.n_layers, ffn_hidden=args.ffn_hidden)
        print(
            f"[PLDDT:train] sf1 best_epoch={result['best_epoch']} "
            f"params={result['n_params']}")
        return
    if args.command == "train-onthefly":
        cfg = load_config(args.config)
        result = train_plddt_head_onthefly(
            cfg, args.checkpoint, args.out_dir,
            id_subset_source=args.id_subset,
            rollout_batches=args.rollout_batches,
            steps_per_batch=args.steps_per_batch,
            prefill_batches=args.prefill_batches,
            batch_size=args.batch_size,
            buffer_capacity=args.buffer_capacity,
            lr=args.lr, weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            min_lr_ratio=args.min_lr_ratio, grad_clip=args.grad_clip,
            val_k=args.val_k, id_k=args.id_k,
            eval_every=args.eval_every,
            min_select_step=args.min_select_step,
            selection_metric=args.selection_metric,
            seed=args.seed, d_model=args.d_model,
            n_heads=args.n_heads, n_layers=args.n_layers,
            ffn_hidden=args.ffn_hidden, parsed_dir=args.parsed_dir,
            esm_cache_dir=args.esm_cache_dir,
            force_eval_rollouts=args.force_eval_rollouts,
            print_every=args.print_every)
        print(
            f"[PLDDT:onthefly] best_step={result['best_step']} "
            f"fresh_rollouts="
            f"{result['manifest']['training']['fresh_rollouts_seen']} "
            f"params={result['n_params']}")
        return
    if args.command == "eval":
        cfg = load_config(args.config)
        summary = evaluate_plddt_heads(
            cfg, args.out_root, args.archives_dir,
            out_dir=args.out_dir, checkpoint_path=args.checkpoint,
            head_checkpoint=args.head_checkpoint,
            chunk_size=args.chunk_size,
            max_proteins=args.max_proteins, split=args.split)
        print(
            f"[PLDDT:eval] N={summary['N']} "
            f"SF1 rerank TM="
            f"{summary['reranking']['sf1']['tm_reranked_mean']:.4f}")
        return


if __name__ == "__main__":
    main()

