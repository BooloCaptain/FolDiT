"""Residue-trunk DiT model: encoder-decoder, AdaLN-Zero, RoPE, SwiGLU."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embedders import resolve_embedder_spec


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
                 dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.qk_norm = QKNorm(self.head_dim)
        self.attn_out = nn.Linear(d_model, d_model)
        self.ff_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ff_down = nn.Linear(ffn_hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.ada = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor,
                valid: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(
            t_emb).chunk(6, dim=-1)
        x = self.norm1(h) * (1.0 + scale_a[:, None, :]) + shift_a[:, None, :]
        qkv = self.qkv(x)
        B, L, _ = qkv.shape
        q, k, v = qkv.view(B, L, 3, self.n_heads, self.head_dim).permute(
            2, 0, 3, 1, 4)
        q, k = self.qk_norm(q), self.qk_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        valid_bool = valid > 0
        eye = torch.eye(L, device=h.device, dtype=torch.bool)
        allow = valid_bool[:, None, :] | ((~valid_bool)[:, :, None] & eye[None])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow[:, None])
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
                 dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.qk_norm = QKNorm(self.head_dim)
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
        self.esm_dim = int(resolve_embedder_spec(cfg).embed_dim)
        self.esm_norm = nn.LayerNorm(self.esm_dim)
        self.esm_proj = nn.Sequential(
            nn.Linear(self.esm_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.esm_dropout = float(m.esm_dropout)
        self.esm_drop = nn.Dropout(p=self.esm_dropout)
        self.coord_enc = FourierCoordEncoder(d, m.n_freqs)
        self.time_embed = SinusoidalTimeEmbed(d)
        ffn_hidden = int(m.ffn_mult * d)
        self.enc_blocks = nn.ModuleList([
            SeqEncoderBlock(d, m.n_heads, ffn_hidden, m.dropout)
            for _ in range(int(m.n_enc_layers))])
        self.blocks = nn.ModuleList([
            DiTBlock(d, m.n_heads, ffn_hidden, m.dropout)
            for _ in range(int(m.n_dec_layers))])
        self.in_proj = nn.Linear(2 * d, d)
        self.norm_out = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_out = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.ada_out.weight)
        nn.init.zeros_(self.ada_out.bias)
        self.vel_head = nn.Linear(d, 3)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

    def project_esm(self, esm_emb: torch.Tensor) -> torch.Tensor:
        tokens = self.esm_proj(self.esm_norm(esm_emb.float()))
        return self.esm_drop(tokens)

    def encode_sequence(self, esm_emb: torch.Tensor,
                        valid: torch.Tensor) -> torch.Tensor:
        """Project ESM embeddings and run the sequence encoder."""
        tokens = self.project_esm(esm_emb)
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
                return_latents: bool = False
                ) -> Dict[str, torch.Tensor] | tuple[
                    Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        B, L, _ = x_t.shape
        device = x_t.device
        coord_tokens = self.coord_enc(x_t, valid)
        tokens = self.in_proj(torch.cat([esm_tokens, coord_tokens], dim=-1))
        t_emb = self.time_embed(t)
        cos, sin = rope_cos_sin(L, self.head_dim, self.cfg.model.rope_base,
                                device)
        cos, sin = cos[None, None], sin[None, None]
        h = tokens
        for block in self.blocks:
            h = block(h, t_emb, valid, cos, sin)
        shift, scale = self.ada_out(t_emb).chunk(2, dim=-1)
        h = self.norm_out(h) * (1.0 + scale[:, None, :]) + shift[:, None, :]
        latents = h * valid[..., None]
        with torch.autocast(device_type=device.type, enabled=False):
            v_mask = valid.float()[..., None]
            velocity = self.vel_head(h.float()) * v_mask
            denom = v_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            velocity = (velocity - velocity.sum(dim=1, keepdim=True) / denom) * v_mask
        out = {"velocity": velocity, "latents": latents}
        if return_latents:
            h_enc = esm_tokens * valid[..., None]
            return out, {"enc": h_enc, "flow": latents}
        return out


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
