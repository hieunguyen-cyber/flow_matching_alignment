"""Baseline: Linear-DPO (Linear Direct Preference Optimization with EMA Reference).

Reference:
    Kesong Li, Yixuan Xu, Kuo-kun Tseng, Weiyi Lu, Kan Liu, Tao Lan.
    "Linear-DPO: Linear Direct Preference Optimization for Diffusion and Flow-Matching Generative Models."
    arXiv:2605.21123 (2026) (`papers/2605.21123_Linear_DPO.pdf`).

Formulation (Eqs. 12-16 & Algorithm 1, native reverse-sigma Rectified Flow):
    - Per-sample velocity MSE difference against EMA reference theta_ref:
          D_theta(x_sigma, c) = mean(||u - v_theta(x_sigma, sigma, c)||^2)
                                - mean(||u - v_ref(x_sigma, sigma, c)||^2)
          Delta_D_theta = D_theta(x_sigma^w, c) - D_theta(x_sigma^l, c)
    - Clipped linear utility weighting (Eq. 15):
          omega'(Delta_D_theta) = clip(0.2 * beta_bar * Delta_D_theta + 0.5, eta, 1.0)
    - Stop-gradient Linear-DPO loss (Eq. 16):
          L_Linear-DPO(theta) = E[ sg(omega'(Delta_D_theta)) * (L_theta^w - L_theta^l) ]
    - EMA reference update after every optimizer step (Algorithm 1):
          theta_ref <- gamma * theta_ref + (1 - gamma) * theta
"""

from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    load_sd35_transformer,
    resolve_offline_pair_tensors,
)
from experiment.core.lora import (
    SD35_LORA_TARGET_MODULES,
    SD35DenoiserWrapper,
    compute_lora_b_norm,
    enable_grad_checkpointing_for_lora,
    inject_sd35_lora_adapters,
    save_unified_lora_checkpoint,
)
from experiment.core.path import diffusers_target_velocity, interpolate_path
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)

METHOD_NAME = "linear_dpo"
REQUIRES_TRAINING = True


def compute_linear_dpo_weight(
    delta_d: Tensor,
    *,
    beta_bar: float = 500.0,
    slope: float = 0.2,
    intercept: float = 0.5,
    eta: float = 0.01,
) -> Tensor:
    """Computes Linear-DPO clipped linear utility weight omega'(Delta_D) (Eq. 15)."""
    if not (math.isfinite(beta_bar) and beta_bar > 0.0):
        raise ValueError("beta_bar must be finite and positive")
    if not (0.0 < eta <= 1.0):
        raise ValueError("eta must lie in (0, 1]")
    u_lin = float(slope) * float(beta_bar) * delta_d.float() + float(intercept)
    return torch.clamp(u_lin, min=float(eta), max=1.0).detach()


def compute_linear_dpo_loss(
    v_theta_w: Tensor,
    v_theta_l: Tensor,
    v_ref_w: Tensor,
    v_ref_l: Tensor,
    u_target_w: Tensor,
    u_target_l: Tensor,
    *,
    beta_bar: float = 500.0,
    eta: float = 0.01,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes exact Linear-DPO objective (Eq. 16) with detached linear utility weights."""
    dims = tuple(range(1, v_theta_w.ndim))
    l_theta_w = (v_theta_w.float() - u_target_w.float()).square().mean(dim=dims)
    l_theta_l = (v_theta_l.float() - u_target_l.float()).square().mean(dim=dims)
    l_ref_w = (v_ref_w.detach().float() - u_target_w.float()).square().mean(dim=dims)
    l_ref_l = (v_ref_l.detach().float() - u_target_l.float()).square().mean(dim=dims)

    d_w = l_theta_w - l_ref_w
    d_l = l_theta_l - l_ref_l
    delta_d = d_w - d_l
    weight = compute_linear_dpo_weight(delta_d, beta_bar=beta_bar, eta=eta)
    loss = (weight * (l_theta_w - l_theta_l)).mean()
    return loss, {
        "loss_linear_dpo": float(loss.detach()),
        "mean_weight": float(weight.mean().detach()),
        "mean_delta_d": float(delta_d.mean().detach()),
    }


@contextlib.contextmanager
def swap_ema_parameters(params: List[nn.Parameter], ema_buffers: List[Tensor]) -> Iterator[None]:
    """Temporarily swaps live LoRA parameters with their EMA shadow weights for zero-VRAM ref pass."""
    backups = [p.data.clone() for p in params]
    try:
        with torch.no_grad():
            for p, ema in zip(params, ema_buffers):
                p.data.copy_(ema.to(device=p.device, dtype=p.dtype))
        yield
    finally:
        with torch.no_grad():
            for p, b in zip(params, backups):
                p.data.copy_(b)


def update_ema_buffers(params: List[nn.Parameter], ema_buffers: List[Tensor], decay: float = 0.995) -> None:
    """Algorithm 1 EMA reference update: theta_ref <- gamma * theta_ref + (1 - gamma) * theta."""
    gamma = float(decay)
    with torch.no_grad():
        for p, ema in zip(params, ema_buffers):
            ema.mul_(gamma).add_(p.detach().float().to(ema.device), alpha=1.0 - gamma)


def train_sd35_linear_dpo(
    output_dir: Union[str, Path],
    *,
    cache_data: Optional[Dict[str, Any]] = None,
    batch: Optional[Dict[str, Any]] = None,
    transformer: Optional[nn.Module] = None,
    pipe: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 512,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 5e-6,
    beta_bar: float = 500.0,
    eta: float = 0.01,
    ema_decay: float = 0.995,
    rank: int = 8,
    alpha: float = 8.0,
    max_grad_norm: float = 1.0,
    drop_t5: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains Linear-DPO LoRA on SD3.5-Medium with EMA LoRA shadow reference (Algorithm 1)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    seed_all(seed)
    enable_sdpa()

    if transformer is None:
        if pipe is not None and getattr(pipe, "transformer", None) is not None:
            transformer = pipe.transformer
        else:
            transformer = load_sd35_transformer(model_id, dev, run_dtype, hf_token=hf_token)
    transformer = transformer.to(dev)
    transformer.requires_grad_(False)
    enable_grad_checkpointing_for_lora(transformer)
    lora_params = list(inject_sd35_lora_adapters(transformer, rank=rank, alpha=alpha))
    # Initialize EMA reference equal to initial policy theta_0 (zero-init LoRA => exact base SD3.5)
    ema_buffers = [p.detach().float().clone() for p in lora_params]
    wrapper = SD35DenoiserWrapper(transformer, cfg_scale=1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=float(lr), weight_decay=0.0001)

    w_all, l_all, pooled_all, ehs_all = resolve_offline_pair_tensors(cache_data, batch, dev)
    n_samples = w_all.shape[0]
    bs = max(1, min(int(batch_size), n_samples))
    accum = max(1, int(grad_accum))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    gen = torch.Generator().manual_seed(seed)

    for step in range(1, int(steps) + 1):
        idx = torch.randint(0, n_samples, (bs,), generator=gen).to(w_all.device)
        x_w = w_all[idx].to(device=dev, dtype=torch.float32)
        x_l = l_all[idx].to(device=dev, dtype=torch.float32)
        ctx = {
            "encoder_hidden_states": ehs_all[idx].to(device=dev),
            "pooled_projections": pooled_all[idx].to(device=dev),
        }
        x_noise = torch.randn_like(x_w)
        sigma = torch.rand(x_w.shape[0], 1, 1, 1, device=dev, dtype=torch.float32) * 0.998 + 0.001
        sigma_batch = sigma.reshape(x_w.shape[0])
        x_sigma_w = interpolate_path(x_w, x_noise, sigma)
        x_sigma_l = interpolate_path(x_l, x_noise, sigma)
        u_w = diffusers_target_velocity(x_w, x_noise)
        u_l = diffusers_target_velocity(x_l, x_noise)

        v_theta_w = wrapper(x_sigma_w, sigma_batch, ctx)
        v_theta_l = wrapper(x_sigma_l, sigma_batch, ctx)
        with torch.no_grad(), swap_ema_parameters(lora_params, ema_buffers):
            v_ref_w = wrapper(x_sigma_w, sigma_batch, ctx)
            v_ref_l = wrapper(x_sigma_l, sigma_batch, ctx)

        loss, _ = compute_linear_dpo_loss(
            v_theta_w=v_theta_w,
            v_theta_l=v_theta_l,
            v_ref_w=v_ref_w,
            v_ref_l=v_ref_l,
            u_target_w=u_w,
            u_target_l=u_l,
            beta_bar=float(beta_bar),
            eta=float(eta),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Linear-DPO loss at step {step}")
        window_start = (step - 1) // accum * accum
        window_size = min(accum, int(steps) - window_start)
        (loss / float(window_size)).backward()
        if step % accum == 0 or step == int(steps):
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update_ema_buffers(lora_params, ema_buffers, decay=float(ema_decay))
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    assert_nonzero_adapter_or_sidecar(METHOD_NAME, denoiser=transformer)
    ckpt_path = save_unified_lora_checkpoint(
        transformer,
        out_path / "best.pt",
        method=METHOD_NAME,
        model_id=model_id,
        rank=rank,
        alpha=alpha,
        target_modules=SD35_LORA_TARGET_MODULES,
    )
    manifest = build_train_manifest(
        method=METHOD_NAME,
        model_id=model_id,
        ckpt_path=ckpt_path,
        t0=t0,
        steps_completed=int(steps),
        trainable_params=sum(p.numel() for p in lora_params),
        nonzero_weight_norm=compute_lora_b_norm(transformer),
        drop_t5=drop_t5,
        dtype=run_dtype,
        seed=seed,
        final_loss=final_loss,
        configuration={
            "steps": steps,
            "batch_size": bs,
            "grad_accum": accum,
            "lr": lr,
            "beta_bar": beta_bar,
            "eta": eta,
            "ema_decay": ema_decay,
            "rank": rank,
            "alpha": alpha,
        },
    )
    del optimizer, wrapper, transformer, lora_params, ema_buffers
    cleanup_vram()
    return manifest


__all__ = [
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "compute_linear_dpo_loss",
    "compute_linear_dpo_weight",
    "swap_ema_parameters",
    "train_sd35_linear_dpo",
    "update_ema_buffers",
]
