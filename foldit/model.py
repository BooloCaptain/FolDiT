"""Residue-trunk DiT model: AdaLN-Zero, RoPE, SwiGLU, optional pair bias."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedders import resolve_embedder_spec

CHIRAL_STRIDES = (1, 2, 4)


class SinusoidalTimeEmbed(nn.Module):
    def __init__(self, d_model: int, max_period: float = 10000.0,
                 t_scale: float = 1000.0):
        super().__init__()
        self.d_model = d_model
        self.max_period = max_period
        self.t_scale = t_scale
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float() * self.t_scale
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half))
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.d_model % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


def rope_cos_sin(L: int, head_dim: int, base: float, device):
    half = head_dim // 2
    inv = base ** (-torch.arange(0, half, device=device,
                                 dtype=torch.float32) / half)
    angles = torch.arange(L, device=device, dtype=torch.float32)[:, None] * inv
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class FourierCoordEncoder(nn.Module):
    def __init__(self, d_model: int, n_freqs: int = 16):
        super().__init__()
        self.proj = nn.Linear(3 * (1 + 2 * n_freqs), d_model)
        self.register_buffer("freqs",
                             2.0 ** torch.arange(n_freqs, dtype=torch.float32))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = x.float()
        args = x[..., None] * self.freqs.to(x.dtype)
        feats = torch.cat([x[..., None], torch.sin(args), torch.cos(args)],
                          dim=-1).reshape(*x.shape[:2], -1)
        return self.proj(feats) * valid[..., None]


class QKNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return x * rms.to(x.dtype) * self.scale.to(x.dtype)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int,
                 dropout: float = 0.0, use_qk_norm: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.qk_norm = QKNorm(self.head_dim) if use_qk_norm else None
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.ada = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor,
                attn_bias: Optional[torch.Tensor], valid: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(
            t_emb).chunk(6, dim=-1)
        x = self.norm1(h) * (1.0 + scale_a[:, None, :]) + shift_a[:, None, :]
        qkv = self.qkv(x)
        B, L, _ = qkv.shape
        q, k, v = qkv.view(B, L, 3, self.n_heads, self.head_dim).permute(
            2, 0, 3, 1, 4)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q), self.qk_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if attn_bias is None:
            valid_bool = valid > 0
            eye = torch.eye(L, device=h.device, dtype=torch.bool)
            allow = valid_bool[:, None, :] | ((~valid_bool)[:, :, None] & eye[None])
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias.to(q.dtype))
        out = self.attn_out(out.transpose(1, 2).reshape(B, L, -1))
        h = h + self.dropout(gate_a[:, None, :] * out)
        x = self.norm2(h) * (1.0 + scale_m[:, None, :]) + shift_m[:, None, :]
        ff = self.ff_down(self.dropout(F.silu(self.ff_gate(x)) * self.ff_up(x)))
        h = h + self.dropout(gate_m[:, None, :] * ff)
        return h * valid[..., None]


class SeqEncoderBlock(nn.Module):
    """Standard transformer block for the sequence encoder.

    No AdaLN, no timestep, no noisy coordinates. Uses the same nn.Dropout as
    the flow decoder and leaves it active in train() mode for MC dropout.
    """

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int,
                 dropout: float = 0.0, use_qk_norm: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.qk_norm = QKNorm(self.head_dim) if use_qk_norm else None
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, valid: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.norm1(h)
        qkv = self.qkv(x)
        B, L, _ = qkv.shape
        q, k, v = qkv.view(B, L, 3, self.n_heads, self.head_dim).permute(
            2, 0, 3, 1, 4)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q), self.qk_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        valid_bool = valid > 0
        eye = torch.eye(L, device=h.device, dtype=torch.bool)
        allow = valid_bool[:, None, :] | ((~valid_bool)[:, :, None] & eye[None])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
        out = self.attn_out(out.transpose(1, 2).reshape(B, L, -1))
        h = h + self.dropout(out)
        x = self.norm2(h)
        ff = self.ff_down(self.dropout(F.silu(self.ff_gate(x)) * self.ff_up(x)))
        h = h + self.dropout(ff)
        return h * valid[..., None]


def _stride_chirality_parts(coords: torch.Tensor, valid: torch.Tensor,
                            segment_ids: Optional[torch.Tensor], k: int):
    B, L, _ = coords.shape
    device = coords.device
    if segment_ids is None:
        segment_ids = torch.zeros(B, L, dtype=torch.long, device=device)
    valid = valid.float()
    ua = coords[:, k:L - 2 * k] - coords[:, 0:L - 3 * k]
    ub = coords[:, 2 * k:L - k] - coords[:, k:L - 2 * k]
    uc = coords[:, 3 * k:] - coords[:, 2 * k:L - k]
    ua = ua / (ua.norm(dim=-1, keepdim=True) + 1e-4)
    ub = ub / (ub.norm(dim=-1, keepdim=True) + 1e-4)
    uc = uc / (uc.norm(dim=-1, keepdim=True) + 1e-4)
    m = (valid[:, 0:L - 3 * k] * valid[:, k:L - 2 * k]
         * valid[:, 2 * k:L - k] * valid[:, 3 * k:])
    seg_ok = (segment_ids[:, 0:L - 3 * k] == segment_ids[:, 3 * k:]).float()
    return ua, ub, uc, m * seg_ok


def stride_chirality(coords: torch.Tensor, valid: torch.Tensor,
                     segment_ids: Optional[torch.Tensor], k: int):
    B, L, _ = coords.shape
    if L < 3 * k + 1:
        return coords.new_zeros(B, 0), coords.new_zeros(B, 0)
    ua, ub, uc, m = _stride_chirality_parts(coords, valid, segment_ids, k)
    return (torch.cross(ua, ub, dim=-1) * uc).sum(-1), m


def multiscale_chiral_feats(coords: torch.Tensor, valid: torch.Tensor,
                            segment_ids: Optional[torch.Tensor],
                            strides=CHIRAL_STRIDES):
    B, L, _ = coords.shape
    cols, mask_out = [], None
    for k in strides:
        span = 3 * int(k)
        if L < span + 1:
            c_pad = cos_pad = m_pad = coords.new_zeros(B, L)
        else:
            ua, ub, uc, m = _stride_chirality_parts(coords, valid,
                                                    segment_ids, k)
            c_pad = F.pad((torch.cross(ua, ub, dim=-1) * uc).sum(-1) * m,
                          (0, span))
            cos_pad = F.pad((ua * ub).sum(-1) * m, (0, span))
            m_pad = F.pad(m, (0, span))
        cols.extend([c_pad[..., None], cos_pad[..., None]])
        mask_out = m_pad if mask_out is None else torch.maximum(mask_out, m_pad)
    feats = torch.cat(cols, dim=-1) if cols else coords.new_zeros(B, L, 0)
    return feats, (mask_out if mask_out is not None
                   else coords.new_zeros(B, L))


class Chiral1DEncoder(nn.Module):
    def __init__(self, d_model: int, strides=CHIRAL_STRIDES):
        super().__init__()
        self.strides = tuple(strides)
        self.proj = nn.Linear(2 * len(self.strides), d_model)

    def forward(self, x: torch.Tensor, valid: torch.Tensor,
                segment_ids: Optional[torch.Tensor]) -> torch.Tensor:
        feats, _ = multiscale_chiral_feats(x, valid, segment_ids, self.strides)
        return self.proj(feats) * valid[..., None]


class PairBiasEncoder(nn.Module):
    """RBF distances + relative separation (+ signed chiral pair) -> bias."""

    def __init__(self, n_heads: int, rbf_bins: int = 20,
                 rbf_max_dist: float = 30.0, rel_sep_clamp: int = 32,
                 hidden: int = 64, use_chiral: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.use_chiral = bool(use_chiral)
        centers = torch.linspace(0.0, rbf_max_dist, rbf_bins)
        width = rbf_max_dist / rbf_bins
        self.register_buffer("rbf_centers", centers)
        self.register_buffer("rbf_width", torch.tensor(float(width)))
        self._rbf_clamp_max = float(rbf_max_dist + 3 * width)
        self.rel_sep_clamp = rel_sep_clamp
        self.sep_embed = nn.Embedding(rel_sep_clamp + 1, 32)
        in_dim = rbf_bins + 32 + (1 if self.use_chiral else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, n_heads))

    def _rbf(self, D: torch.Tensor) -> torch.Tensor:
        D = D.clamp(min=0.0, max=self._rbf_clamp_max)
        c, w = self.rbf_centers.to(D.dtype), self.rbf_width.to(D.dtype)
        return torch.exp(-((D[..., None] - c) ** 2) / (2.0 * w * w))

    @staticmethod
    def _signed_binormal_pairs(x_t: torch.Tensor, valid: torch.Tensor,
                               segment_ids: Optional[torch.Tensor]) -> torch.Tensor:
        B, L, _ = x_t.shape
        device = x_t.device
        if L < 3:
            return x_t.new_zeros(B, L, L)
        if segment_ids is None:
            segment_ids = torch.zeros(B, L, dtype=torch.long, device=device)
        valid = valid.float()
        u = x_t[:, 1:] - x_t[:, :-1]
        u = u / (u.norm(dim=-1, keepdim=True) + 1e-4)
        n = torch.cross(u[:, :-1], u[:, 1:], dim=-1)
        n = n / (n.norm(dim=-1, keepdim=True) + 1e-4)
        trip = valid[:, :-2] * valid[:, 1:-1] * valid[:, 2:]
        seg_ok = (segment_ids[:, :-2] == segment_ids[:, 2:]).float()
        live = trip * seg_ok
        n_full = F.pad(n * live[..., None], (0, 0, 1, 1))
        live_full = F.pad(live, (1, 1))
        diff = x_t[:, None, :, :] - x_t[:, :, None, :]
        d = diff / (diff.norm(dim=-1, keepdim=True) + 1e-4)
        s = (d * n_full[:, :, None, :]).sum(-1)
        pair_ok = live_full[:, :, None] * valid[:, None, :] * valid[:, :, None]
        eye = torch.eye(L, device=device, dtype=torch.bool)
        return s * pair_ok * (~eye)[None].to(s.dtype)

    def forward(self, D_t: torch.Tensor, valid: torch.Tensor,
                x_t: Optional[torch.Tensor] = None,
                segment_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = D_t.shape
        device = D_t.device
        feats = self._rbf(D_t)
        i = torch.arange(L, device=device)
        sep = (i[None, :] - i[:, None]).abs().clamp(max=self.rel_sep_clamp)
        feats = torch.cat(
            [feats, self.sep_embed(sep).expand(B, L, L, -1)], dim=-1)
        if self.use_chiral:
            s_ij = self._signed_binormal_pairs(x_t.float(), valid.float(),
                                               segment_ids)
            feats = torch.cat([feats, s_ij[..., None]], dim=-1)
        bias = self.net(feats)
        key_mask = valid[:, None, :] <= 0
        bias = bias.masked_fill(key_mask[..., None], float("-inf"))
        pad_q = valid <= 0
        eye = torch.eye(L, device=device, dtype=torch.bool)
        allow_diag = pad_q[:, :, None] & eye[None]
        bias = torch.where(allow_diag[..., None], torch.zeros_like(bias), bias)
        return bias.permute(0, 3, 1, 2)


class MiniSimpleFoldDiT(nn.Module):
    """Residue trunk + zero-CoM velocity head."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        d = m.d_model
        assert d % m.n_heads == 0
        self.d_model = d
        self.head_dim = d // m.n_heads
        self.use_pair_bias = m.use_pair_bias
        self.use_chiral_pair_bias = bool(m.use_chiral_pair_bias)
        self.use_chiral_1d = bool(m.use_chiral_1d)
        self.esm_dim = int(resolve_embedder_spec(cfg).embed_dim)
        self.esm_norm = nn.LayerNorm(self.esm_dim)
        self.esm_proj = nn.Sequential(
            nn.Linear(self.esm_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.esm_dropout = float(m.esm_dropout)
        self.coord_enc = FourierCoordEncoder(d, m.n_freqs)
        if self.use_chiral_1d:
            self.chiral_enc = Chiral1DEncoder(d)
        self.time_embed = SinusoidalTimeEmbed(d)
        if self.use_pair_bias:
            self.pair_bias = PairBiasEncoder(
                m.n_heads, m.rbf_bins, m.rbf_max_dist, m.rel_sep_clamp,
                m.pair_hidden, use_chiral=self.use_chiral_pair_bias)
        self.use_enc_dec = int(m.n_enc_layers) > 0
        ffn_hidden = int(m.ffn_mult * d)
        if self.use_enc_dec:
            self.enc_blocks = nn.ModuleList([
                SeqEncoderBlock(d, m.n_heads, ffn_hidden, m.dropout,
                                use_qk_norm=m.use_qk_norm)
                for _ in range(int(m.n_enc_layers))])
            self.blocks = nn.ModuleList([
                DiTBlock(d, m.n_heads, ffn_hidden, m.dropout,
                         use_qk_norm=m.use_qk_norm)
                for _ in range(int(m.n_dec_layers))])
            self.in_proj = nn.Linear(2 * d, d)
        else:
            self.blocks = nn.ModuleList([
                DiTBlock(d, m.n_heads, ffn_hidden, m.dropout,
                         use_qk_norm=m.use_qk_norm)
                for _ in range(m.n_layers)])
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_out = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)
        self.vel_head = nn.Linear(d, 3)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    def project_esm(self, esm_emb: torch.Tensor) -> torch.Tensor:
        tokens = self.esm_proj(self.esm_norm(esm_emb.float()))
        if self.esm_dropout > 0.0 and self.training:
            tokens = F.dropout(tokens, self.esm_dropout, self.training)
        return tokens

    def encode_sequence(self, esm_emb: torch.Tensor,
                        valid: torch.Tensor) -> torch.Tensor:
        """Project ESM embeddings and (if enabled) run the sequence encoder
        once per unique protein."""
        tokens = self.project_esm(esm_emb)
        if not self.use_enc_dec:
            return tokens
        B, L, _ = tokens.shape
        cos, sin = rope_cos_sin(L, self.head_dim, self.cfg.model.rope_base,
                                tokens.device)
        cos, sin = cos[None, None], sin[None, None]
        h = tokens
        for block in self.enc_blocks:
            h = block(h, valid, cos, sin)
        return h

    def forward(self, esm_tokens: torch.Tensor, x_t: torch.Tensor,
                t: torch.Tensor, valid: torch.Tensor,
                segment_ids: Optional[torch.Tensor] = None
                ) -> Dict[str, torch.Tensor]:
        B, L, _ = x_t.shape
        device = x_t.device
        coord_tokens = self.coord_enc(x_t, valid)
        if self.use_enc_dec:
            tokens = self.in_proj(
                torch.cat([esm_tokens, coord_tokens], dim=-1))
        else:
            tokens = esm_tokens + coord_tokens
        if self.use_chiral_1d:
            with torch.autocast(device_type=device.type, enabled=False):
                tokens = tokens + self.chiral_enc(
                    x_t.float(), valid.float(), segment_ids).to(tokens.dtype)
        attn_bias = None
        if self.use_pair_bias:
            with torch.autocast(device_type=device.type, enabled=False):
                D_t = torch.cdist(x_t.float(), x_t.float()) \
                    * self.cfg.data.coord_scale
                attn_bias = self.pair_bias(
                    D_t, valid.float(),
                    x_t.float() if self.use_chiral_pair_bias else None,
                    segment_ids)
        t_emb = self.time_embed(t)
        cos, sin = rope_cos_sin(L, self.head_dim, self.cfg.model.rope_base,
                                device)
        cos, sin = cos[None, None], sin[None, None]
        h = tokens
        for block in self.blocks:
            h = block(h, t_emb, attn_bias, valid, cos, sin)
        shift, scale = self.ada_out(t_emb).chunk(2, dim=-1)
        h = self.norm_out(h) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        latents = h * valid[..., None]
        with torch.autocast(device_type=device.type, enabled=False):
            v_mask = valid.float()[..., None]
            velocity = self.vel_head(h.float()) * v_mask
            denom = v_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            velocity = (velocity - velocity.sum(dim=1, keepdim=True) / denom) * v_mask
        return {"velocity": velocity, "latents": latents}


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
