"""Baseline: Preference Flow Matching (PFM).

Reference:
    Minu Kim, Yongsik Lee, Sehyeok Kang, Jihwan Oh, Song Chong, Se-Young Yun.
    "Preference Alignment with Flow Matching."
    NeurIPS 2024 / arXiv:2405.19806 (`papers/2405.19806_Preference_Flow_Matching.pdf`).

Formulation (Eq. 8 & Algorithm 1):
    - Keeps the base generative model pi_ref completely FROZEN (no backbone fine-tuning).
    - Trains a separate add-on Conditional Flow Matching vector field v_theta(t, y | c)
      directly in clean latent space transporting rejected samples y^- -> preferred samples y^+:
          y_t = t * y^+ + (1 - t) * y^- + sigma_cfm * eps,   t ~ U[0, 1], eps ~ N(0, I)
          u_t(y | z) = y^+ - y^-
          L_PFM(theta) = E[ ||v_theta(t, y_t | c) - (y^+ - y^-)||^2 ].
    - Inference (Algorithm 1 + Iterative PFM, Sec. 3.3 / 5.2):
      1. Sample initial clean latent y^(0) ~ pi_ref(. | c) using frozen base SD3.5 ODE.
      2. Integrate dy/dt = v_theta(t, y | c) from t = 0 -> 1 via ODE solver (repeated K >= 1
         times for Iterative PFM) to obtain aligned latent y^(K).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    resolve_offline_pair_tensors,
)
from experiment.core.utils import cleanup_vram, enable_sdpa, resolve_device_and_dtype, seed_all
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "pfm"
REQUIRES_TRAINING = True


class PFMVelocityNet(nn.Module):
    """Lightweight residual U-Net style latent vector field v_theta(t, y | c) for Preference Flow Matching."""

    def __init__(
        self,
        in_channels: int = 16,
        cond_dim: int = 2048,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)

        self.in_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.out_conv = nn.Conv2d(hidden_dim, in_channels, kernel_size=3, padding=1)
        # Zero-init final conv so initial ODE flow is identity y^(1) = y^(0)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        t: Tensor,
        y: Tensor,
        pooled_cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Predicts transport velocity v_theta(t, y | c) from rejected to preferred latent."""
        h = self.in_conv(y.float())
        t_in = t.float().reshape(-1, 1)
        if t_in.shape[0] == 1 and h.shape[0] > 1:
            t_in = t_in.expand(h.shape[0], 1)
        emb = self.time_mlp(t_in)
        if pooled_cond is not None:
            c_in = pooled_cond.float()
            if c_in.ndim > 2:
                c_in = c_in.mean(dim=1)
            if c_in.shape[-1] == self.cond_dim:
                if c_in.shape[0] == 1 and h.shape[0] > 1:
                    c_in = c_in.expand(h.shape[0], -1)
                emb = emb + self.cond_proj(c_in)
        emb_4d = emb[:, :, None, None]
        h = h + self.block1(h + emb_4d)
        h = h + self.block2(h + emb_4d)
        return self.out_conv(h)


def compute_pfm_loss(
    v_pred: Tensor,
    y_pos: Tensor,
    y_neg: Tensor,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes exact PFM Eq. (8) Conditional Flow Matching loss: ||v_theta(t, y_t | c) - (y^+ - y^-)||^2."""
    u_target = y_pos.float() - y_neg.float()
    loss = F.mse_loss(v_pred.float(), u_target)
    return loss, {"loss_pfm": float(loss.detach())}


def integrate_pfm_ode(
    y_init: Tensor,
    velocity_net: PFMVelocityNet,
    pooled_cond: Optional[Tensor] = None,
    *,
    num_steps: int = 10,
    num_iters: int = 1,
    method: str = "rk4",
) -> Tensor:
    """Integrates dy/dt = v_theta(t, y | c) from t=0 to t=1 (Algorithm 1 & Iterative PFM, K >= 1)."""
    y = y_init.float().clone()
    n_steps = max(1, int(num_steps))
    dt = 1.0 / float(n_steps)
    bs = y.shape[0]
    with torch.no_grad():
        for _ in range(max(1, int(num_iters))):
            for k in range(n_steps):
                t0 = torch.full((bs,), k * dt, device=y.device, dtype=torch.float32)
                if method == "rk4":
                    t_mid = torch.full((bs,), (k + 0.5) * dt, device=y.device, dtype=torch.float32)
                    t1 = torch.full((bs,), (k + 1.0) * dt, device=y.device, dtype=torch.float32)
                    k1 = velocity_net(t0, y, pooled_cond)
                    k2 = velocity_net(t_mid, y + 0.5 * dt * k1, pooled_cond)
                    k3 = velocity_net(t_mid, y + 0.5 * dt * k2, pooled_cond)
                    k4 = velocity_net(t1, y + dt * k3, pooled_cond)
                    y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                else:
                    y = y + dt * velocity_net(t0, y, pooled_cond)
    return y.to(y_init.dtype)


class PFMRefinementModel(UnifiedFlowMatchingSteeringInterface):
    """Two-stage PFM inference wrapper: frozen SD3.5 Stage 1 + latent ODE refinement Stage 2."""

    def __init__(
        self,
        velocity_net: Optional[PFMVelocityNet] = None,
        num_ode_steps: int = 10,
        num_iters: int = 1,
    ) -> None:
        super().__init__()
        self.velocity_net = velocity_net
        self.num_ode_steps = max(1, int(num_ode_steps))
        self.num_iters = max(1, int(num_iters))

    def load_pfm_checkpoint(self, checkpoint_path: Union[str, Path], device: Union[str, torch.device]) -> None:
        payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        cfg = payload.get("pfm_config", {})
        net = PFMVelocityNet(
            in_channels=int(cfg.get("in_channels", 16)),
            cond_dim=int(cfg.get("cond_dim", 2048)),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
        )
        net.load_state_dict(payload["pfm_state_dict"])
        net.to(device).eval().requires_grad_(False)
        self.velocity_net = net

    def compute_steering_drift(
        self,
        z_t: Tensor,
        t: Tensor,
        prompt_embeds: Tensor,
        v_base: Tensor,
        **kwargs: Any,
    ) -> Tensor:
        """Stage 1 keeps SD3.5 completely unsteered; preference flow is applied post-ODE via refine_clean_latent."""
        return torch.zeros_like(v_base)

    def refine_clean_latent(
        self,
        z_0: Tensor,
        prompt_embeds: Optional[Tensor] = None,
    ) -> Tensor:
        """Stage 2 (Algorithm 1): Integrates PFM ODE t: 0 -> 1 on the clean Stage-1 latent."""
        if self.velocity_net is None:
            return z_0
        return integrate_pfm_ode(
            z_0,
            self.velocity_net,
            pooled_cond=prompt_embeds,
            num_steps=self.num_ode_steps,
            num_iters=self.num_iters,
            method="rk4",
        )


def train_sd35_pfm(
    output_dir: Union[str, Path],
    *,
    cache_data: Optional[Dict[str, Any]] = None,
    batch: Optional[Dict[str, Any]] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 512,
    batch_size: int = 4,
    lr: float = 1e-4,
    sigma_cfm: float = 0.01,
    hidden_dim: int = 128,
    max_grad_norm: float = 1.0,
    drop_t5: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    step_logger: Optional[StepLogCallback] = None,
    **unused_kwargs: Any,
) -> Dict[str, Any]:
    """Trains the standalone PFM latent flow network v_theta (Eq. 8) without touching SD3.5 weights."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    seed_all(seed)
    enable_sdpa()

    w_all, l_all, pooled_all, _ = resolve_offline_pair_tensors(cache_data, batch, dev)
    n_samples = w_all.shape[0]
    bs = max(1, min(int(batch_size), n_samples))
    in_channels = int(w_all.shape[1])
    cond_dim = int(pooled_all.shape[-1])

    net = PFMVelocityNet(in_channels=in_channels, cond_dim=cond_dim, hidden_dim=int(hidden_dim)).to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    gen = torch.Generator().manual_seed(seed)

    for step in range(1, int(steps) + 1):
        idx = torch.randint(0, n_samples, (bs,), generator=gen).to(w_all.device)
        y_pos = w_all[idx].to(device=dev, dtype=torch.float32)
        y_neg = l_all[idx].to(device=dev, dtype=torch.float32)
        pooled = pooled_all[idx].to(device=dev, dtype=torch.float32)

        t = torch.rand(bs, 1, 1, 1, device=dev, dtype=torch.float32)
        y_t = t * y_pos + (1.0 - t) * y_neg
        if float(sigma_cfm) > 0.0:
            y_t = y_t + float(sigma_cfm) * torch.randn_like(y_t)
        v_pred = net(t.reshape(bs), y_t, pooled)
        loss, _ = compute_pfm_loss(v_pred, y_pos, y_neg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite PFM loss at step {step}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    ckpt_path = out_path / "best.pt"
    out_norm = float(net.out_conv.weight.detach().float().norm().item())
    payload = {
        "schema": "pfm_velocity_net_v1",
        "method": METHOD_NAME,
        "model_id": model_id,
        "pfm_config": {
            "in_channels": in_channels,
            "cond_dim": cond_dim,
            "hidden_dim": int(hidden_dim),
        },
        "pfm_state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
    }
    torch.save(payload, ckpt_path)

    manifest = build_train_manifest(
        method=METHOD_NAME,
        model_id=model_id,
        ckpt_path=ckpt_path,
        t0=t0,
        steps_completed=int(steps),
        trainable_params=sum(p.numel() for p in net.parameters()),
        nonzero_weight_norm=out_norm,
        drop_t5=drop_t5,
        dtype=run_dtype,
        seed=seed,
        final_loss=final_loss,
        configuration={
            "steps": steps,
            "batch_size": bs,
            "lr": lr,
            "sigma_cfm": sigma_cfm,
            "hidden_dim": hidden_dim,
        },
    )
    del optimizer, net
    cleanup_vram()
    return manifest


__all__ = [
    "METHOD_NAME",
    "PFMRefinementModel",
    "PFMVelocityNet",
    "REQUIRES_TRAINING",
    "compute_pfm_loss",
    "integrate_pfm_ode",
    "train_sd35_pfm",
]
