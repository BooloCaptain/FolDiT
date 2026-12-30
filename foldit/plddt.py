"""Paper-parity pLDDT confidence heads (SimpleFold v1 & SimpleFold2 monomer).

Two 50-bin distributional lDDT heads are trained on the same frozen-trunk
``model_00`` rollout cache (3,600 pLDDT-train / 400 internal-val monomers
selected strictly from ``train``; the ``test`` split is never read). They
follow the released SimpleFold reference implementations in ``ml-simplefold``
(the ``simplefold1`` branch ``ConfidenceModule`` and the simplefold2 branch
``simplefold2.confidence.head.ConfidenceHead``):

* ``PlddtHeadSF1`` — SimpleFold v1 parity: 4 pre-LN Transformer blocks with
  non-affine LayerNorm, RMSNorm on q/k applied after 4-axis axial RoPE
  (base 100), qkv without bias and SwiGLU MLP (w2 with bias), taking only the
  final flow-trunk latents ``h_flow``; logits from
  ``Linear -> LayerNorm -> SiLU -> Linear``.
* ``PlddtHeadSF2`` — SimpleFold2 monomer parity: clamps and fuses ``h_enc``
  and ``h_flow`` into a sequence state and a 64-channel pair representation
  (rank-64 outer sum + 40-class pairwise distance embedding from 39
  thresholds 3.25..52.0 A), then runs 4 blocks of pair-biased self-attention
  (qk-RMSNorm after 4-axis RoPE with bases [2000, 10, 10, 10]), followed by
  outer-sum pair updates with a sequence LayerNorm, outgoing/incoming
  triangle multiplicative updates (separate a/b gates, output LayerNorm) and
  ReLU pair transitions.

Both heads share the exact distributional pLDDT formulation: 50 bin centres
0.01, 0.03, ..., 0.99 trained with per-protein masked 50-bin cross-entropy
and AdamW (``lr = 1e-4``) + cosine decay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
# Reference distance binning (simplefold2 ConfidenceHead): 39 threshold edges
# arange(3.25, 52.0, 1.25) giving 40 one-hot classes.
N_DIST_BINS = 39
N_DIST_CLASSES = N_DIST_BINS + 1
DIST_BIN_MIN = 3.25
DIST_BIN_MAX = 52.0
DIST_BIN_STEP = 1.25
PAIR_CHANNELS = 64
DEFAULT_D_S = 256
DEFAULT_D_MODEL = 256
DEFAULT_N_HEADS = 4
DEFAULT_N_LAYERS = 4
MLP_RATIO = 4.0
FFN_MULTIPLE = 256
DEFAULT_FFN_HIDDEN: int | None = None
DEFAULT_ROPE_AXES = 4
SF1_ROPE_BASE = 100.0
SF2_ROPE_BASES = (2000.0, 10.0, 10.0, 10.0)
DEFAULT_CLAMP_S_TRUNK = 512.0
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


def masked_bin_cross_entropy(
    logits: torch.Tensor,
    target_lddt: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Per-protein masked 50-bin cross-entropy (reference reduction).

    The SimpleFold reference divides each protein's NLL by its number of valid
    residues and then averages over the batch (equal protein weighting rather
    than pooling every residue).
    """
    mask = valid > 0
    if not mask.any():
        return logits.sum() * 0.0
    targets = lddt_to_bin(target_lddt)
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
    targets = lddt_to_bin(target_lddt)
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
# Pairwise distance bins
# ---------------------------------------------------------------------------


def pair_distance_onehot(
    coords: torch.Tensor,
    valid: torch.Tensor,
    *,
    n_classes: int | None = None,
    d_min: float = DIST_BIN_MIN,
    d_max: float = DIST_BIN_MAX,
    d_step: float = DIST_BIN_STEP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference O(3)-invariant binned Cα distance features and pair mask.

    Matches ``simplefold2.confidence.head.distance_bin_index``: thresholds are
    ``arange(3.25, 52.0, 1.25)`` (39 edges) and the class index is the number
    of thresholds strictly below the distance, giving 40 one-hot classes.
    """
    coords = coords.float()
    dist = torch.cdist(coords, coords)
    thresholds = torch.arange(
        float(d_min), float(d_max), float(d_step),
        device=coords.device, dtype=coords.dtype)
    n_cls = (
        int(thresholds.numel()) + 1 if n_classes is None
        else int(n_classes))
    idx = (dist.unsqueeze(-1) > thresholds).sum(dim=-1).long()
    onehot = F.one_hot(idx, n_cls).float()
    v = valid > 0
    pair_mask = v[:, :, None] & v[:, None, :]
    onehot = onehot * pair_mask[..., None].float()
    return onehot, pair_mask


# ---------------------------------------------------------------------------
# Transformer blocks and pLDDT heads
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Reference RMSNorm (``simplefold2.model.layers.RMSNorm``)."""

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


class _TriangleMultiplication(nn.Module):
    """Reference gated outgoing/incoming triangle multiplicative update."""

    def __init__(self, c_z: int, *, outgoing: bool):
        super().__init__()
        self.outgoing = bool(outgoing)
        self.norm_in = nn.LayerNorm(c_z)
        self.proj_a = nn.Linear(c_z, c_z, bias=False)
        self.proj_b = nn.Linear(c_z, c_z, bias=False)
        self.gate_a = nn.Linear(c_z, c_z, bias=False)
        self.gate_b = nn.Linear(c_z, c_z, bias=False)
        self.norm_out = nn.LayerNorm(c_z)
        self.proj_out = nn.Linear(c_z, c_z, bias=False)
        self.gate_out = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor
                ) -> torch.Tensor:
        mask = pair_mask[..., None].to(z.dtype)
        z_in = self.norm_in(z) * mask
        a = torch.sigmoid(self.gate_a(z_in)) * self.proj_a(z_in)
        b = torch.sigmoid(self.gate_b(z_in)) * self.proj_b(z_in)
        if self.outgoing:
            t = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            t = torch.einsum("bkic,bkjc->bijc", a, b)
        out = self.proj_out(self.norm_out(t))
        return torch.sigmoid(self.gate_out(z_in)) * out * mask


class _PairTransition(nn.Module):
    """Reference pair transition: LN -> Linear(2c) -> ReLU -> Linear(c)."""

    def __init__(self, c_z: int, transition_n: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(c_z)
        self.ff1 = nn.Linear(c_z, int(transition_n) * c_z)
        self.ff2 = nn.Linear(int(transition_n) * c_z, c_z)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor
                ) -> torch.Tensor:
        mask = pair_mask[..., None].to(z.dtype)
        x = self.norm(z) * mask
        return self.ff2(F.relu(self.ff1(x))) * mask


class _SF2Block(nn.Module):
    """Reference SimpleFold2 confidence block.

    Pair-biased sequence TransformerBlock (qk-RMSNorm after 4-axis RoPE, qkv
    and projection without bias, non-affine LN, SwiGLU), then the sequence to
    pair outer-sum update with a sequence LayerNorm, outgoing/incoming
    triangle multiplicative updates and a ReLU pair transition.
    """

    def __init__(self, d_s: int, c_z: int, n_heads: int, ffn_hidden: int,
                 num_axes: int = DEFAULT_ROPE_AXES):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_s // self.n_heads
        self.s_norm1 = nn.LayerNorm(
            d_s, elementwise_affine=False, eps=1e-6)
        self.s_norm2 = nn.LayerNorm(
            d_s, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_s, 3 * d_s, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.attn_out = nn.Linear(d_s, d_s, bias=False)
        self.ff_gate = nn.Linear(d_s, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_s, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_s, bias=False)
        self.z_bias_norm = nn.LayerNorm(c_z)
        self.pair_bias = nn.Linear(c_z, self.n_heads, bias=False)
        self.s2z_norm = nn.LayerNorm(d_s)
        self.s2z_proj = nn.Linear(d_s, 2 * c_z, bias=False)
        self.tri_out = _TriangleMultiplication(c_z, outgoing=True)
        self.tri_in = _TriangleMultiplication(c_z, outgoing=False)
        self.pair_transition = _PairTransition(c_z)

    def forward(self, s: torch.Tensor, z: torch.Tensor,
                valid: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = s.shape
        v = valid[..., None].to(s.dtype)
        v_bool = valid > 0
        pair_mask = v_bool[:, :, None] & v_bool[:, None, :]
        pair_mask_f = pair_mask[..., None].to(s.dtype)

        attn_bias = self.pair_bias(
            self.z_bias_norm(z) * pair_mask_f).permute(0, 3, 1, 2)

        x = self.s_norm1(s)
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, val = qkv.permute(2, 0, 3, 1, 4)
        q = _apply_ndim_rope(q, cos, sin)
        k = _apply_ndim_rope(k, cos, sin)
        q = self.q_norm(q)
        k = self.k_norm(k)
        scores = torch.einsum("bhid,bhjd->bhij", q, k)
        scores = scores / math.sqrt(self.head_dim)
        scores = scores + attn_bias.to(scores.dtype)
        key_mask = (~v_bool)[:, None, None, :]
        scores = scores.masked_fill(key_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * v_bool[:, None, :, None].to(attn.dtype)
        out = torch.einsum("bhij,bhjd->bhid", attn, val)
        out = out.transpose(1, 2).reshape(B, L, -1)
        out = self.attn_out(out) * v
        s = (s + out) * v

        x = self.s_norm2(s)
        ff = self.ff_down(
            F.silu(self.ff_gate(x)) * self.ff_up(x)) * v
        s = (s + ff) * v

        p = self.s2z_proj(self.s2z_norm(s))
        p1, p2 = p.chunk(2, dim=-1)
        z = (z + p1[:, :, None, :] + p2[:, None, :, :]) * pair_mask_f
        z = z + self.tri_out(z, pair_mask)
        z = z + self.tri_in(z, pair_mask)
        z = z + self.pair_transition(z, pair_mask)
        return s * v, z * pair_mask_f


class PlddtHeadSF2(nn.Module):
    """SimpleFold2 monomer parity: 64-ch pair track + triangle updates."""

    def __init__(
        self,
        enc_dim: int = 512,
        flow_dim: int = 512,
        d_s: int = DEFAULT_D_S,
        c_z: int = PAIR_CHANNELS,
        n_heads: int = DEFAULT_N_HEADS,
        n_layers: int = DEFAULT_N_LAYERS,
        ffn_hidden: int | None = None,
        n_bins: int = N_PLDDT_BINS,
        dist_min: float = DIST_BIN_MIN,
        dist_max: float = DIST_BIN_MAX,
        dist_step: float = DIST_BIN_STEP,
        clamp_s_trunk: float = DEFAULT_CLAMP_S_TRUNK,
        rope_bases: Sequence[float] = SF2_ROPE_BASES,
        num_axes: int = DEFAULT_ROPE_AXES,
    ):
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.flow_dim = int(flow_dim)
        self.d_s = int(d_s)
        self.c_z = int(c_z)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.ffn_hidden = int(
            swiglu_hidden_dim(self.d_s) if ffn_hidden is None
            else int(ffn_hidden))
        self.n_bins = int(n_bins)
        self.dist_min = float(dist_min)
        self.dist_max = float(dist_max)
        self.dist_step = float(dist_step)
        self.clamp_s_trunk = float(clamp_s_trunk)
        self.num_axes = int(num_axes)
        self.head_dim = self.d_s // self.n_heads
        self.rope = NDimRoPE(
            self.head_dim, self.num_axes,
            tuple(float(b) for b in rope_bases))
        self.enc_norm = nn.LayerNorm(self.enc_dim)
        self.flow_norm = nn.LayerNorm(self.flow_dim)
        self.seq_proj = nn.Linear(
            self.enc_dim + self.flow_dim, self.d_s, bias=False)
        self.pair_sum_a = nn.Linear(self.d_s, self.c_z, bias=False)
        self.pair_sum_b = nn.Linear(self.d_s, self.c_z, bias=False)
        self.dist_proj = nn.Linear(
            len(torch.arange(
                self.dist_min, self.dist_max, self.dist_step)) + 1,
            self.c_z, bias=False)
        self.blocks = nn.ModuleList([
            _SF2Block(self.d_s, self.c_z, self.n_heads, self.ffn_hidden,
                      self.num_axes)
            for _ in range(self.n_layers)
        ])
        self.norm_out = nn.LayerNorm(self.d_s)
        self.out_proj = nn.Linear(self.d_s, self.n_bins, bias=False)
        self.register_buffer(
            "bin_centers", plddt_bin_centers(self.n_bins))

    def build_sequence_state(
        self, h_enc: torch.Tensor, h_flow: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        e = torch.clamp(
            h_enc.float(), min=-self.clamp_s_trunk, max=self.clamp_s_trunk)
        e = self.enc_norm(e)
        f = self.flow_norm(h_flow.float())
        s = self.seq_proj(torch.cat([e, f], dim=-1))
        return s * valid[..., None].to(s.dtype)

    def build_pair_representation(
        self, s: torch.Tensor, coords: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        v = valid[..., None].to(s.dtype)
        s_masked = s * v
        left = self.pair_sum_a(s_masked)
        right = self.pair_sum_b(s_masked)
        z_rank = left[:, :, None, :] + right[:, None, :, :]
        onehot, pair_mask = pair_distance_onehot(
            coords, valid, d_min=self.dist_min, d_max=self.dist_max,
            d_step=self.dist_step)
        z_dist = self.dist_proj(onehot.to(s.dtype))
        return (z_rank + z_dist) * pair_mask[..., None].to(s.dtype)

    def forward(
        self,
        h_enc: torch.Tensor,
        h_flow: torch.Tensor,
        coords: torch.Tensor,
        valid: torch.Tensor,
        return_z: bool = False,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        s = self.build_sequence_state(h_enc, h_flow, valid)
        z = self.build_pair_representation(s, coords, valid)
        if pos is None:
            pos = monomer_pos(s.shape[1], s.device)
        cos, sin = self.rope.cos_sin(pos, s.dtype)
        for block in self.blocks:
            s, z = block(s, z, valid, cos, sin)
        logits = self.out_proj(self.norm_out(s))
        logits = logits * valid[..., None].to(logits.dtype)
        if return_z:
            return logits, z
        return logits

    def plddt(
        self, h_enc: torch.Tensor, h_flow: torch.Tensor,
        coords: torch.Tensor, valid: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward(h_enc, h_flow, coords, valid)
        return expected_plddt(logits, self.bin_centers)


def build_plddt_head(config: Mapping[str, Any]) -> nn.Module:
    kind = str(config.get("head", "")).lower()
    ffn_hidden = config.get("ffn_hidden")
    if kind == "sf1":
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
    if kind == "sf2":
        rope_bases = config.get("rope_bases", SF2_ROPE_BASES)
        return PlddtHeadSF2(
            enc_dim=int(config.get("enc_dim", 512)),
            flow_dim=int(config.get("flow_dim", 512)),
            d_s=int(config.get("d_s", DEFAULT_D_S)),
            c_z=int(config.get("c_z", PAIR_CHANNELS)),
            n_heads=int(config.get("n_heads", DEFAULT_N_HEADS)),
            n_layers=int(config.get("n_layers", DEFAULT_N_LAYERS)),
            ffn_hidden=(None if ffn_hidden is None else int(ffn_hidden)),
            n_bins=int(config.get("n_bins", N_PLDDT_BINS)),
            dist_min=float(config.get("dist_min", DIST_BIN_MIN)),
            dist_max=float(config.get("dist_max", DIST_BIN_MAX)),
            dist_step=float(config.get("dist_step", DIST_BIN_STEP)),
            clamp_s_trunk=float(
                config.get("clamp_s_trunk", DEFAULT_CLAMP_S_TRUNK)),
            rope_bases=tuple(float(b) for b in rope_bases),
            num_axes=int(config.get("num_axes", DEFAULT_ROPE_AXES)),
        )
    raise ValueError(f"Unknown pLDDT head kind: {kind!r}")


def load_plddt_head(head_dir: Path | str, device: torch.device
                    ) -> tuple[nn.Module, dict[str, Any]]:
    head_dir = Path(head_dir)
    with open(head_dir / "config.json") as fh:
        config = json.load(fh)
    head = build_plddt_head(config)
    state = torch.load(
        head_dir / "best.pt", map_location="cpu", weights_only=False)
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
                        lddt = per_residue_lddt_hard(
                            cp, true, mask,
                            cutoff=float(cfg.flow.lddt_cutoff),
                            thresholds=tuple(
                                float(c) for c in cfg.flow.lddt_thresholds))
                        lddt = np.nan_to_num(
                            np.asarray(lddt, dtype=np.float32), nan=0.0)
                        f_coords.write(
                            cp.astype("<f4", copy=False).tobytes())
                        f_lddt.write(
                            lddt.astype("<f4", copy=False).tobytes())
                        f_valid.write(
                            (mask > 0).astype(np.uint8).tobytes())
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
    head: nn.Module, kind: str, batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    valid = batch["valid"].to(device).float()
    if kind == "sf1":
        h_flow = batch["h_flow"].to(device).float()
        return head(h_flow, valid)
    h_enc = batch["h_enc"].to(device).float()
    h_flow = batch["h_flow"].to(device).float()
    coords = batch["coords"].to(device).float()
    return head(h_enc, h_flow, coords, valid)


def _evaluate_head_split(
    head: nn.Module,
    kind: str,
    data: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 16,
    collect_arrays: bool = True,
) -> dict[str, Any]:
    head.eval()
    sum_abs = 0.0
    sum_sq = 0.0
    sum_ce = 0.0
    n_res = 0
    pred_list: list[np.ndarray] = []
    true_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(records), int(batch_size)):
            idxs = list(range(start, min(start + int(batch_size),
                                          len(records))))
            batch = collide_rollout_batch(data, records, idxs)
            logits = _head_logits(head, kind, batch, device)
            valid = batch["valid"].to(device)
            lddt = batch["lddt"].to(device)
            pred = expected_plddt(logits, head.bin_centers)
            mask = valid > 0
            count = int(mask.sum().item())
            if count == 0:
                continue
            diff = (pred - lddt)[mask]
            sum_abs += float(diff.abs().sum().item())
            sum_sq += float((diff ** 2).sum().item())
            ce_map = cross_entropy_per_residue(logits, lddt)
            sum_ce += float(ce_map[mask].sum().item())
            n_res += count
            if collect_arrays:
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
        "ce_nats": sum_ce / n_res,
        "mae": sum_abs / n_res,
        "rmse": float(math.sqrt(sum_sq / n_res)),
        "spearman": spearman(pred_all, true_all),
        "n_residues": int(n_res),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_plddt_head(
    head_kind: str,
    cache_dir: Path | str,
    out_dir: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    d_model: int = DEFAULT_D_MODEL,
    d_s: int = DEFAULT_D_S,
    c_z: int = PAIR_CHANNELS,
    n_heads: int = DEFAULT_N_HEADS,
    n_layers: int = DEFAULT_N_LAYERS,
    ffn_hidden: int | None = DEFAULT_FFN_HIDDEN,
    grad_clip: float = 1.0,
    device: torch.device | None = None,
    print_every: int = 1,
) -> dict[str, Any]:
    kind = str(head_kind).lower()
    if kind not in ("sf1", "sf2"):
        raise ValueError(f"Unknown plddt head kind: {head_kind!r}")
    data = load_rollout_cache(cache_dir)
    train_recs = data["splits"].get("train", [])
    val_recs = data["splits"].get("internal_val", [])
    if not train_recs or not val_recs:
        raise ValueError("Rollout cache is missing train/internal_val splits")
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    base_cfg: dict[str, Any] = {
        "head": kind,
        "arch": "simplefold_reference_parity_v1",
        "enc_dim": int(data["enc_dim"]),
        "flow_dim": int(data["flow_dim"]),
        "n_heads": int(n_heads),
        "n_layers": int(n_layers),
        "ffn_hidden": (
            None if ffn_hidden is None else int(ffn_hidden)),
        "n_bins": int(N_PLDDT_BINS),
        "bin_centers": [float(v) for v in plddt_bin_centers().tolist()],
    }
    if kind == "sf1":
        base_cfg.update({
            "d_model": int(d_model),
            "rope_base": float(SF1_ROPE_BASE),
            "num_axes": int(DEFAULT_ROPE_AXES),
        })
    else:
        base_cfg.update({
            "d_s": int(d_s),
            "c_z": int(c_z),
            "dist_min": float(DIST_BIN_MIN),
            "dist_max": float(DIST_BIN_MAX),
            "dist_step": float(DIST_BIN_STEP),
            "clamp_s_trunk": float(DEFAULT_CLAMP_S_TRUNK),
            "rope_bases": [float(b) for b in SF2_ROPE_BASES],
            "num_axes": int(DEFAULT_ROPE_AXES),
        })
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
    best_mae = float("inf")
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
            logits = _head_logits(head, kind, batch, device)
            valid = batch["valid"].to(device)
            lddt = batch["lddt"].to(device)
            loss = masked_bin_cross_entropy(logits, lddt, valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
            optimizer.step()
            n_seq = int((valid > 0).any(dim=1).sum().item())
            train_ce_sum += float(loss.item()) * max(n_seq, 1)
            train_n += max(n_seq, 1)
        scheduler.step()
        train_ce = train_ce_sum / max(train_n, 1)
        val_metrics = _evaluate_head_split(
            head, kind, data, val_recs, device=device,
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
                f"[PLDDT:{kind}] epoch {epoch + 1}/{epochs} "
                f"train_ce={train_ce:.4f} "
                f"val_mae={val_metrics['mae']:.4f} "
                f"val_rho={val_metrics['spearman']:.4f} "
                f"val_ce={val_metrics['ce_nats']:.4f}")
        val_mae = float(val_metrics.get("mae", float("nan")))
        if np.isfinite(val_mae) and val_mae < best_mae - 1e-9:
            best_mae = val_mae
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
        "selection_metric": "internal_val_mae",
        "best_epoch": int(best_epoch),
        "history_best": best_row,
        "training": {
            "seed": int(seed),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip": float(grad_clip),
            "loss": "pure_masked_50bin_cross_entropy",
            "n_train": len(train_recs),
            "n_internal_val": len(val_recs),
        },
        "rollout_cache": str(Path(cache_dir)),
    })
    _write_json(out_dir / "config.json", final_cfg)
    _write_json(out_dir / "train_history.json", {
        "format": "foldit-plddt-train-history-v1",
        "head": kind,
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
    device: torch.device | None = None,
    chunk_size: int = 25,
    max_proteins: int | None = None,
    split: str = "valid",
) -> dict[str, Any]:
    """Evaluate SF1/SF2 heads on valid incl. 250-draw reranking."""
    from .cache import (cache_pool_name, open_cache_reader,
                       sequence_checksum)
    from .evaluate import load_model_from_checkpoint
    from .flow import zero_com
    from .metrics import pairwise_tm
    from .schema import load_samples_archive

    plddt_root = Path(plddt_root)
    archives_dir = Path(archives_dir)
    out_dir = Path(out_dir) if out_dir is not None else plddt_root / "eval_valid"
    out_dir.mkdir(parents=True, exist_ok=True)
    if int(chunk_size) < 25:
        raise ValueError("chunk_size must be >= 25 for K=25 mean metrics")
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
    sf1, sf1_cfg = load_plddt_head(plddt_root / "sf1_seq", device)
    sf2, sf2_cfg = load_plddt_head(plddt_root / "sf2_pair", device)
    rollout_manifest_path = (
        plddt_root / "rollout_cache" / "rollout_manifest.json")
    if checkpoint_path is None and rollout_manifest_path.is_file():
        checkpoint_path = _read_json(rollout_manifest_path).get("checkpoint")
    if checkpoint_path is None:
        raise ValueError("checkpoint_path is required")
    archive_paths = sorted(
        (archives_dir).glob("model_*/samples.npz"),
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
        if (arch["ids"] != reference["ids"]
                or arch["chains"] != reference["chains"]
                or not np.array_equal(arch["valid"], reference["valid"])):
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
    if "lddt_hard" in reference and reference["lddt_hard"] is not None:
        pass
    for arch in loaded:
        if arch["lddt_hard"] is None or arch["tm_vs_true"] is None:
            raise ValueError(
                "Archives must contain lddt_hard and tm_vs_true for pLDDT "
                "evaluation")
    valid_all = reference["valid"][:N].astype(bool)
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
    seqs = _valid_sequences_for_archives(
        cfg, ids, chains, lengths, split=split)
    reader = open_cache_reader(
        cfg.cache.dir, cache_pool_name(cfg, split), drop_pages=False)
    model_00 = load_model_from_checkpoint(
        cfg, str(checkpoint_path), device)
    model_00.eval()
    use_amp = (
        device.type == "cuda" and bool(cfg.training.amp))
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
    per_head: dict[str, dict[str, np.ndarray]] = {}
    for prefix in ("sf1", "sf2"):
        per_head[prefix] = {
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
            "k25_selected_hard_lddt": np.zeros(
                N, dtype=np.float32),
            "rank_rho_tm": np.zeros(N, dtype=np.float32),
            "rank_rho_lddt": np.zeros(N, dtype=np.float32),
            "plddt250": np.zeros((N, M * K), dtype=np.float32),
        }
    total_draws = M * K
    with torch.no_grad():
        for i in range(N):
            length = int(lengths[i])
            v_np = valid_all[i, :length]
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
            tm_ens = float(t250[ens_idx])
            shared["tm_mean_250"][i] = float(t250.mean())
            shared["tm_ens_medoid"][i] = tm_ens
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
                v_np.astype(np.float32))[None].to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                tokens_1 = model_00.encode_sequence(esm_t, valid_1)
            plddt250: dict[str, np.ndarray] = {
                "sf1": np.zeros(total_draws, dtype=np.float32),
                "sf2": np.zeros(total_draws, dtype=np.float32),
            }
            for start in range(0, total_draws, int(chunk_size)):
                end = min(start + int(chunk_size), total_draws)
                B = end - start
                coords_b = torch.from_numpy(
                    c250[start:end]).to(device).float()
                valid_b = valid_1.expand(B, length)
                tokens_b = tokens_1.expand(B, length, tokens_1.shape[-1])
                x1 = zero_com(coords_b, valid_b) / scale
                t_ones = torch.ones(B, device=device)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16,
                    enabled=use_amp,
                ):
                    _out, lat = model_00(
                        tokens_b, x1, t_ones, valid_b, return_latents=True)
                h_enc = lat["enc"].float()
                h_flow = lat["flow"].float()
                logits1 = sf1(h_flow, valid_b)
                logits2 = sf2(h_enc, h_flow, coords_b, valid_b)
                p1 = expected_plddt(logits1, centers)
                p2 = expected_plddt(logits2, centers)
                v_sum = valid_b.sum(dim=1).clamp(min=1.0)
                scores1 = (p1 * valid_b).sum(dim=1) / v_sum
                scores2 = (p2 * valid_b).sum(dim=1) / v_sum
                plddt250["sf1"][start:end] = scores1.cpu().numpy()
                plddt250["sf2"][start:end] = scores2.cpu().numpy()
                if start == 0:
                    m_v = valid_b[0] > 0
                    m_np = m_v.cpu().numpy()
                    # K=1 single-shot (model_00 draw 0)
                    for pref, logits, p_vec in (
                        ("sf1", logits1, p1), ("sf2", logits2, p2)):
                        p0 = p_vec[0]
                        probs0 = torch.softmax(logits[0].float(), dim=-1)
                        lddt0_t = torch.from_numpy(
                            l250[0]).to(device).float()
                        target0 = lddt_to_bin(lddt0_t)
                        ce0 = -torch.log(
                            probs0.gather(
                                -1, target0[:, None]).squeeze(-1)
                            .clamp_min(1e-12))
                        per_head[pref]["plddt_res_k1"][i, :length] = (
                            p0.cpu().numpy())
                        per_head[pref]["plddt_prot_k1"][i] = float(
                            p0[m_v].mean().item()
                            if m_v.any() else float("nan"))
                        per_head[pref]["ce50_k1"][i] = float(
                            ce0[m_v].mean().item()
                            if m_v.any() else float("nan"))
                    # K=25 mean (draws 0..24)
                    lddt25_np = l250[:25]
                    lddt25_t = torch.from_numpy(
                        lddt25_np).to(device).float()
                    for pref, logits in (
                        ("sf1", logits1), ("sf2", logits2)):
                        probs = torch.softmax(
                            logits[:25].float(), dim=-1)
                        mean_probs = probs.mean(dim=0)
                        p25_res = (
                            mean_probs * centers.float()).sum(dim=-1)
                        target25 = lddt_to_bin(
                            lddt25_t.mean(dim=0))
                        ce25 = -torch.log(
                            mean_probs.gather(
                                -1, target25[:, None]).squeeze(-1)
                            .clamp_min(1e-12))
                        per_head[pref]["plddt_res_k25"][i, :length] = (
                            p25_res.cpu().numpy())
                        per_head[pref]["plddt_prot_k25"][i] = float(
                            p25_res[m_v].mean().item()
                            if m_v.any() else float("nan"))
                        per_head[pref]["ce50_k25"][i] = float(
                            ce25[m_v].mean().item()
                            if m_v.any() else float("nan"))
            lddt_mean_draw = (
                l250[:, v_np].mean(axis=1)
                if v_np.any() else np.zeros(total_draws))
            for pref in ("sf1", "sf2"):
                sc = plddt250[pref].astype(np.float64)
                per_head[pref]["plddt250"][i] = sc
                idx = int(np.argmax(sc))
                per_head[pref]["rerank_idx"][i] = idx
                per_head[pref]["rerank_tm"][i] = float(t250[idx])
                per_head[pref]["rerank_hard_lddt"][i] = float(
                    l250[idx, v_np].mean()
                    if v_np.any() else float("nan"))
                idx25 = int(np.argmax(sc[:25]))
                per_head[pref]["k25_selected_idx"][i] = idx25
                per_head[pref]["k25_selected_tm"][i] = float(
                    t250[idx25])
                per_head[pref]["k25_selected_hard_lddt"][i] = float(
                    l250[idx25, v_np].mean()
                    if v_np.any() else float("nan"))
                per_head[pref]["rank_rho_tm"][i] = spearman(sc, t250)
                per_head[pref]["rank_rho_lddt"][i] = spearman(
                    sc, lddt_mean_draw)
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[PLDDT:eval] {i + 1}/{N}")
    arrays_out: dict[str, Any] = dict(shared)
    for pref in ("sf1", "sf2"):
        for key, arr in per_head[pref].items():
            arrays_out[f"{pref}_{key}"] = arr
    npz_path = out_dir / "plddt_valid.npz"
    np.savez_compressed(npz_path, **arrays_out)
    summary = _summarize_plddt_eval(
        arrays_out, sf1_cfg=sf1_cfg, sf2_cfg=sf2_cfg,
        archives_dir=archives_dir, checkpoint=str(checkpoint_path),
        M=M, K=K, N=N)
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
    sf2_cfg: Mapping[str, Any],
    archives_dir: Path,
    checkpoint: str,
    M: int,
    K: int,
    N: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "format": "foldit-plddt-eval-v2",
        "created_at": _utcnow(),
        "N": int(N),
        "M": int(M),
        "K": int(K),
        "total_draws": int(M * K),
        "archives_dir": str(archives_dir),
        "checkpoint": str(checkpoint),
        "heads": {
            "sf1": {
                "path": "sf1_seq",
                "n_params": sf1_cfg.get("n_params"),
                "best_epoch": sf1_cfg.get("best_epoch"),
                "config": dict(sf1_cfg),
            },
            "sf2": {
                "path": "sf2_pair",
                "n_params": sf2_cfg.get("n_params"),
                "best_epoch": sf2_cfg.get("best_epoch"),
                "config": dict(sf2_cfg),
            },
        },
        "calibration": {},
        "reranking": {},
        "shared": {},
    }
    for pref in ("sf1", "sf2"):
        summary["calibration"][pref] = {
            "k1": _calibration_from_npz(arrays, pref, "k1"),
            "k25": _calibration_from_npz(arrays, pref, "k25"),
        }
        rerank_tm = np.asarray(
            arrays[f"{pref}_rerank_tm"], dtype=np.float64)
        rerank_lddt = np.asarray(
            arrays[f"{pref}_rerank_hard_lddt"], dtype=np.float64)
        rho_tm = np.asarray(
            arrays[f"{pref}_rank_rho_tm"], dtype=np.float64)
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

    train_p = sub.add_parser("train", help="Train SF1/SF2 pLDDT heads")
    train_p.add_argument("--out-root", type=Path, required=True)
    train_p.add_argument("--heads", nargs="+", default=["sf1", "sf2"],
                         choices=["sf1", "sf2"])
    train_p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train_p.add_argument("--batch-size", type=int,
                         default=DEFAULT_BATCH_SIZE)
    train_p.add_argument("--lr", type=float, default=DEFAULT_LR)
    train_p.add_argument("--weight-decay", type=float,
                         default=DEFAULT_WEIGHT_DECAY)
    train_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_p.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    train_p.add_argument("--d-s", type=int, default=DEFAULT_D_S)
    train_p.add_argument("--c-z", type=int, default=PAIR_CHANNELS)
    train_p.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    train_p.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    train_p.add_argument("--ffn-hidden", type=int,
                         default=None)
    train_p.add_argument("--force", action="store_true")

    eval_p = sub.add_parser("eval", help="Evaluate both heads on valid")
    eval_p.add_argument("--config", required=True)
    eval_p.add_argument("--out-root", type=Path, required=True)
    eval_p.add_argument("--archives-dir", type=Path, required=True)
    eval_p.add_argument("--out-dir", type=Path, default=None)
    eval_p.add_argument("--checkpoint", type=Path, default=None)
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
        subdirs = {"sf1": "sf1_seq", "sf2": "sf2_pair"}
        for kind in args.heads:
            target = args.out_root / subdirs[kind]
            if (target / "best.pt").is_file() and not args.force:
                print(f"[PLDDT:train] REUSE {target}")
                continue
            result = train_plddt_head(
                kind, cache_dir, target, seed=args.seed,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, weight_decay=args.weight_decay,
                d_model=args.d_model, d_s=args.d_s, c_z=args.c_z,
                n_heads=args.n_heads, n_layers=args.n_layers,
                ffn_hidden=args.ffn_hidden)
            print(
                f"[PLDDT:train] {kind} best_epoch="
                f"{result['best_epoch']} params={result['n_params']}")
        return
    if args.command == "eval":
        cfg = load_config(args.config)
        summary = evaluate_plddt_heads(
            cfg, args.out_root, args.archives_dir,
            out_dir=args.out_dir, checkpoint_path=args.checkpoint,
            chunk_size=args.chunk_size,
            max_proteins=args.max_proteins, split=args.split)
        print(
            f"[PLDDT:eval] N={summary['N']} "
            f"SF1 rerank TM={summary['reranking']['sf1']['tm_reranked_mean']:.4f} "
            f"SF2 rerank TM={summary['reranking']['sf2']['tm_reranked_mean']:.4f}")
        return


if __name__ == "__main__":
    main()

