"""Baseline 02: Flow-DPO (Direct Preference Optimization for Flow Matching)."""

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
    load_sd35_transformer,
    resolve_offline_pair_tensors,
)
from experiment.core.lora import (
    SD35_LORA_TARGET_MODULES,
    SD35DenoiserWrapper,
    compute_lora_b_norm,
    disable_lora,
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

METHOD_NAME = "flow_dpo"
REQUIRES_TRAINING = True


def compute_flow_dpo_loss(
    v_theta_w: Tensor,
    v_theta_l: Tensor,
    v_ref_w: Tensor,
    v_ref_l: Tensor,
    u_target_w: Tensor,
    u_target_l: Tensor,
    beta: float = 2000.0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes the Flow-DPO loss and diagnostic statistics."""
    dims = tuple(range(1, v_theta_w.ndim))
    dim_size = math.prod(v_theta_w.shape[1:])
    err_theta_w = torch.sum((v_theta_w.float() - u_target_w.float()) ** 2, dim=dims) / dim_size
    err_theta_l = torch.sum((v_theta_l.float() - u_target_l.float()) ** 2, dim=dims) / dim_size
    err_ref_w = torch.sum((v_ref_w.float() - u_target_w.float()) ** 2, dim=dims) / dim_size
    err_ref_l = torch.sum((v_ref_l.float() - u_target_l.float()) ** 2, dim=dims) / dim_size
    delta_ref = err_ref_w - err_ref_l
    delta_theta = err_theta_w - err_theta_l
    margin = delta_ref - delta_theta
    scaled_margin = beta * margin
    loss = -torch.mean(F.logsigmoid(scaled_margin))
    metrics = {
        "loss_flow_dpo": float(loss.item()),
        "mean_margin": float(margin.mean().item()),
        "err_winner_theta": float(err_theta_w.mean().item()),
        "err_loser_theta": float(err_theta_l.mean().item()),
        "err_winner_ref": float(err_ref_w.mean().item()),
        "err_loser_ref": float(err_ref_l.mean().item()),
    }
    return loss, metrics


def train_sd35_flow_dpo(
    output_dir: Union[str, Path],
    *,
    cache_data: Optional[Dict[str, Any]] = None,
    batch: Optional[Dict[str, Any]] = None,
    transformer: Optional[nn.Module] = None,
    pipe: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 150,
    batch_size: int = 1,
    grad_accum: int = 4,
    lr: float = 5e-5,
    beta: float = 2000.0,
    timestep_sampling: str = "logit_normal",
    rank: int = 16,
    alpha: float = 32.0,
    max_grad_norm: float = 1.0,
    drop_t5: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains Flow-DPO LoRA on SD3.5-Medium using zero-memory `disable_lora` reference."""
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
    lora_params = inject_sd35_lora_adapters(transformer, rank=rank, alpha=alpha)
    wrapper = SD35DenoiserWrapper(transformer, cfg_scale=1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0001)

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
        if timestep_sampling == "logit_normal":
            u_norm = torch.randn(x_w.shape[0], 1, 1, 1, device=dev, dtype=torch.float32)
            sigma = torch.sigmoid(u_norm).clamp(0.001, 0.999)
        elif timestep_sampling == "uniform":
            sigma = torch.rand(x_w.shape[0], 1, 1, 1, device=dev, dtype=torch.float32) * 0.998 + 0.001
        else:
            raise ValueError(f"Unknown timestep_sampling: {timestep_sampling!r}")
        sigma_batch = sigma.reshape(x_w.shape[0])
        x_sigma_w = interpolate_path(x_w, x_noise, sigma)
        x_sigma_l = interpolate_path(x_l, x_noise, sigma)
        u_w = diffusers_target_velocity(x_w, x_noise)
        u_l = diffusers_target_velocity(x_l, x_noise)
        v_theta_w = wrapper(x_sigma_w, sigma_batch, ctx)
        v_theta_l = wrapper(x_sigma_l, sigma_batch, ctx)
        with torch.no_grad():
            with disable_lora(wrapper):
                v_ref_w = wrapper(x_sigma_w, sigma_batch, ctx)
                v_ref_l = wrapper(x_sigma_l, sigma_batch, ctx)
        loss, _ = compute_flow_dpo_loss(
            v_theta_w=v_theta_w,
            v_theta_l=v_theta_l,
            v_ref_w=v_ref_w,
            v_ref_l=v_ref_l,
            u_target_w=u_w,
            u_target_l=u_l,
            beta=beta,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Flow-DPO loss at step {step}")
        window_start = (step - 1) // accum * accum
        window_size = min(accum, int(steps) - window_start)
        (loss / float(window_size)).backward()
        if step % accum == 0 or step == int(steps):
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    assert_nonzero_adapter_or_sidecar("flow_dpo", denoiser=transformer)
    ckpt_path = save_unified_lora_checkpoint(
        transformer,
        out_path / "best.pt",
        method="flow_dpo",
        model_id=model_id,
        rank=rank,
        alpha=alpha,
        target_modules=SD35_LORA_TARGET_MODULES,
    )
    manifest = build_train_manifest(
        method="flow_dpo",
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
            "beta": beta,
            "rank": rank,
            "alpha": alpha,
        },
    )
    del optimizer, wrapper, transformer, lora_params, w_all, l_all, pooled_all, ehs_all
    cleanup_vram()
    return manifest
