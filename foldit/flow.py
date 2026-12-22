"""Flow matching: multi-copy training batches, losses, SDE/ODE sampling."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

from .model import MiniSimpleFoldDiT


def random_proper_rotation(B: int, device, dtype: torch.dtype = torch.float32,
                           generator: Optional[torch.Generator] = None
                           ) -> torch.Tensor:
    g = torch.randn(B, 3, 3, device=device, dtype=dtype, generator=generator)
    q, r = torch.linalg.qr(g)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    d = torch.where(diag >= 0, 1.0, -1.0).to(q.dtype)
    q = q * d[:, None, :]
    det = torch.linalg.det(q)
    sign = torch.where(det < 0, -1.0, 1.0).to(q.dtype)
    return torch.cat([q[..., :1] * sign[:, None, None], q[..., 1:]], dim=-1)


def apply_rotation(x: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bij,blj->bli", R, x)


def zero_com(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    denom = valid.sum(dim=1).clamp(min=1.0)
    mean = (x * valid[..., None]).sum(1) / denom[:, None]
    return (x - mean[:, None, :]) * valid[..., None]


def kabsch_proper_rotation(P: torch.Tensor, Q: torch.Tensor,
                           mask: Optional[torch.Tensor] = None
                           ) -> torch.Tensor:
    P, Q = P.float(), Q.float()
    B = P.shape[0]
    if mask is None:
        mask = P.new_ones(P.shape[:2])
    mask = mask.float()
    denom = mask.sum(dim=1).clamp(min=1.0)
    p_mean = (P * mask[..., None]).sum(1) / denom[:, None]
    q_mean = (Q * mask[..., None]).sum(1) / denom[:, None]
    Pc = (P - p_mean[:, None, :]) * mask[..., None]
    Qc = (Q - q_mean[:, None, :]) * mask[..., None]
    H = torch.einsum("bli,blj->bij", Pc, Qc)
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-1, -2)
    det = torch.linalg.det(V @ U.transpose(-1, -2))
    sign = torch.where(det < 0, -1.0, 1.0).to(V.dtype)
    V = torch.cat([V[..., :-1], V[..., -1:] * sign[:, None, None]], dim=-1)
    R = V @ U.transpose(-1, -2)
    eye = torch.eye(3, device=P.device, dtype=P.dtype).expand(B, 3, 3)
    return torch.where((mask.sum(dim=1) < 3)[:, None, None], eye, R)


@torch.no_grad()
def kabsch_align_proper(src: torch.Tensor, dst: torch.Tensor,
                        mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Rotate src into dst's frame with the best proper rotation."""
    src, dst = src.float(), dst.float()
    B, N, _ = src.shape
    if mask is None:
        mask = src.new_ones(B, N)
    mask = mask.float()
    denom = mask.sum(dim=1).clamp(min=1.0)
    src_mean = (src * mask[..., None]).sum(1) / denom[:, None]
    src_c = (src - src_mean[:, None, :]) * mask[..., None]
    R = kabsch_proper_rotation(src, dst, mask=mask)
    return torch.einsum("bnj,bij->bni", src_c, R) * mask[..., None]


def sample_timesteps(B: int, device, cfg,
                     generator: Optional[torch.Generator] = None
                     ) -> torch.Tensor:
    fl = cfg.flow
    u = torch.rand(B, device=device, generator=generator)
    z = torch.randn(B, device=device, generator=generator)
    core = torch.sigmoid(fl.t_logit_mu + fl.t_logit_sigma * z)
    use_unif = torch.rand(B, device=device, generator=generator) < fl.t_unif_mix
    t = torch.where(use_unif, u, core)
    return t.clamp(fl.t_eps, 1.0 - fl.t_eps).float()


def sampler_grid(K: int, t_eps: float = 1e-4,
                 device=None) -> torch.Tensor:
    """Log grid over the active interval plus one landing step at t = 1."""
    u_min = 0.01
    k = torch.arange(K, device=device, dtype=torch.float64)
    u = (1.0 - t_eps) * (u_min / (1.0 - t_eps)) ** (k / max(K - 1, 1))
    t = 1.0 - u
    t = torch.cat([t, torch.ones(1, dtype=t.dtype, device=t.device)])
    return t.float()


def masked_mean(values: torch.Tensor, mask: torch.Tensor,
                dim: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
    if dim is None:
        return (values * mask).sum() / mask.sum().clamp(min=1.0)
    return (values * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1.0)


def pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    return torch.cdist(x.float(), x.float())


def velocity_mse_loss(v_pred: torch.Tensor, v_target: torch.Tensor,
                      valid: torch.Tensor) -> torch.Tensor:
    sq = ((v_pred.float() - v_target.float()) ** 2).sum(-1)
    return masked_mean(sq, valid, dim=1)


def smooth_lddt_loss(pred_coords: torch.Tensor, true_coords: torch.Tensor,
                     valid: torch.Tensor, cutoff: float = 15.0,
                     thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
                     ) -> torch.Tensor:
    D_hat = pairwise_distances(pred_coords)
    D_true = pairwise_distances(true_coords)
    L = pred_coords.shape[1]
    eye = torch.eye(L, device=pred_coords.device, dtype=torch.bool)
    pair_valid = (valid[:, :, None] * valid[:, None, :]) * (~eye)[None]
    pair_valid = pair_valid * (D_true < cutoff).float()
    delta = (D_hat - D_true).abs()
    score = sum(torch.sigmoid(c - delta) for c in thresholds) / len(thresholds)
    return 1.0 - masked_mean(score, pair_valid, dim=(1, 2))


def per_residue_smooth_lddt(
    pred_coords: torch.Tensor, true_coords: torch.Tensor,
    valid: torch.Tensor, cutoff: float = 15.0,
    thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> torch.Tensor:
    """Differentiable sigmoid-lDDT surrogate, shape [B, L] (0 on invalid)."""
    D_hat = pairwise_distances(pred_coords)
    D_true = pairwise_distances(true_coords)
    L = pred_coords.shape[1]
    eye = torch.eye(L, device=pred_coords.device, dtype=torch.bool)
    pair_valid = (valid[:, :, None] * valid[:, None, :]) * (~eye)[None]
    pair_valid = pair_valid * (D_true < cutoff).float()
    delta = (D_hat - D_true).abs()
    score = sum(torch.sigmoid(c - delta) for c in thresholds) / len(thresholds)
    return masked_mean(score, pair_valid, dim=2) * valid


def build_multicopy_batch(model: MiniSimpleFoldDiT, coords: torch.Tensor,
                          valid: torch.Tensor, esm_emb: torch.Tensor, cfg,
                          generator: Optional[torch.Generator] = None
                          ) -> Dict[str, torch.Tensor]:
    fl = cfg.flow
    device = coords.device
    B_p, L, _ = coords.shape
    B_c = int(cfg.training.num_copies)
    B = B_p * B_c
    use_amp = device.type == "cuda" and cfg.training.amp
    with torch.autocast(device_type=device.type, enabled=False):
        x1 = zero_com(torch.nan_to_num(coords.float()), valid)
        x1 = x1 / cfg.data.coord_scale
        with torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16, enabled=use_amp):
            enc = model.encode_sequence(esm_emb, valid)
        esm_tokens = enc.repeat_interleave(B_c, dim=0)
        valid_exp = valid.float().repeat_interleave(B_c, dim=0)
        x1 = x1.repeat_interleave(B_c, dim=0)
        R = random_proper_rotation(B, device, generator=generator)
        x1 = apply_rotation(x1, R) * valid_exp[..., None]
        eps = zero_com(torch.randn(B, L, 3, device=device,
                                   generator=generator), valid_exp)
        t = sample_timesteps(B, device, cfg, generator=generator)
        t_expand = t[:, None, None]
        x_t = t_expand * x1 + (1.0 - t_expand) * eps
        v_target = x1 - eps
    return {"x1": x1, "eps": eps, "t": t, "x_t": x_t,
            "v_target": v_target, "esm_tokens": esm_tokens,
            "valid": valid_exp}


def training_step(model: MiniSimpleFoldDiT, batch: Dict[str, torch.Tensor],
                  cfg) -> Dict[str, torch.Tensor]:
    fl = cfg.flow
    device = batch["x_t"].device
    valid, t = batch["valid"], batch["t"]
    use_amp = device.type == "cuda" and cfg.training.amp
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=use_amp):
        out = model(batch["esm_tokens"], batch["x_t"], t, valid)
    with torch.autocast(device_type=device.type, enabled=False):
        v_pred = out["velocity"].float()
        t_expand = t[:, None, None]
        x1_hat = batch["x_t"] + (1.0 - t_expand) * v_pred
        with torch.no_grad():
            x1_aligned = kabsch_align_proper(batch["x1"], x1_hat.detach(),
                                             valid)
        v_target = x1_aligned - batch["eps"].float()
        l_vel = velocity_mse_loss(v_pred, v_target, valid)
        tw = t.float()
        l_vel = l_vel * (tw ** 2 + (1.0 - tw) ** 2)
        pred_ang = x1_hat * cfg.data.coord_scale
        # Reuse the sanitized, zero-CoM, multi-copy target; raw coords may
        # contain NaNs on invalid (valid == 0) residues.
        true_ang = batch["x1"] * cfg.data.coord_scale
        l_lddt = smooth_lddt_loss(pred_ang, true_ang, valid,
                                  cutoff=fl.lddt_cutoff,
                                  thresholds=tuple(fl.lddt_thresholds))
        total = l_vel + fl.lambda_lddt * l_lddt
        loss_dict = {"loss": total.mean(), "loss_vel": l_vel.mean().detach(),
                     "loss_lddt": l_lddt.mean().detach(),
                     "t_mean": t.mean().detach()}
    return loss_dict


def stable_sde_coeffs(t_val: float, dt: float, eta: float,
                      w_scale: float = 1.0) -> Tuple[float, float]:
    """Stability-capped Fokker-Planck drift/noise coefficients."""
    if t_val >= 0.99:
        return 0.0, 0.0
    c_raw = w_scale / (2.0 * (t_val + eta))
    c_eff = min(c_raw, 0.5 / dt)
    return c_eff, 2.0 * (1.0 - t_val) * c_eff


def sde_drift(x_t: torch.Tensor, v: torch.Tensor, t: torch.Tensor,
              c_eff: float) -> torch.Tensor:
    return v + c_eff * (t[:, None, None] * v - x_t)


@torch.no_grad()
def sample(model: MiniSimpleFoldDiT, esm_tokens: torch.Tensor,
           valid: torch.Tensor, cfg, num_samples: int = 1,
           sampler: Optional[str] = None, tau: Optional[float] = None,
           steps: Optional[int] = None, eta: Optional[float] = None,
           generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Batched K-sample generation -> [B, K, L, 3] Angstrom coordinates."""
    fl = cfg.flow
    device = esm_tokens.device
    sampler = sampler or fl.sampler
    tau = fl.tau if tau is None else float(tau)
    eta = fl.sde_eta if eta is None else float(eta)
    K_steps = int(steps if steps is not None else fl.sample_steps)
    B_p, L, _ = esm_tokens.shape
    K = int(num_samples)
    B = B_p * K
    tokens = esm_tokens.repeat_interleave(K, dim=0)
    valid_exp = valid.float().repeat_interleave(K, dim=0)
    use_amp = device.type == "cuda" and cfg.training.amp
    with torch.autocast(device_type=device.type, enabled=False):
        x = zero_com(torch.randn(B, L, 3, device=device,
                                 generator=generator), valid_exp)
        grid = sampler_grid(K_steps, fl.t_eps, device=device)
        for k in range(K_steps):
            t_val = float(grid[k])
            t = torch.full((B,), t_val, device=device)
            with torch.autocast(device_type=device.type,
                                dtype=torch.bfloat16, enabled=use_amp):
                out = model(tokens, x, t, valid_exp)
            v = out["velocity"].float()
            dt = float(grid[k + 1] - grid[k])
            if sampler == "ode" or k == K_steps - 1 or t_val >= 0.99:
                x = x + dt * v
            else:
                c_eff, w_eff = stable_sde_coeffs(t_val, dt, eta,
                                                 fl.sde_w_scale)
                xi = zero_com(torch.randn(B, L, 3, device=device,
                                          generator=generator), valid_exp)
                x = x + dt * sde_drift(x, v, t, c_eff) \
                    + math.sqrt(tau * w_eff * dt) * xi
            x = zero_com(x, valid_exp)
        coords = x * cfg.data.coord_scale
    return coords.reshape(B_p, K, L, 3)
