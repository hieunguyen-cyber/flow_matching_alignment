"""Baseline 04: DGPO (Direct Group Preference Optimization)."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from experiment.baselines.common import (
    DEFAULT_SD35_MODEL_ID,
    StepLogCallback,
    build_train_manifest,
    default_log_training_step,
    eval_reward_fn,
    make_single_image_vae_decoder,
    prepare_online_prompts_and_pipe,
    rollout_sigmas,
)
from experiment.core.latents import unscale_sd35_latents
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
from experiment.core.rewards import create_reward_function
from experiment.core.solver import apply_cfg, discrete_euler_step
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)

METHOD_NAME = "dgpo"
REQUIRES_TRAINING = True


def compute_weighted_dgpo_loss(
    v_active: Tensor,
    v_ref: Tensor,
    target: Tensor,
    rewards: Tensor,
    beta_dpo: float = 100.0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes advantage-weighted Direct Group Preference Optimization loss."""
    if v_active.shape != v_ref.shape or v_active.shape != target.shape:
        raise ValueError("policy, reference and target shapes must agree")
    if rewards.ndim != 1 or rewards.shape[0] != v_active.shape[0] or rewards.numel() < 2:
        raise ValueError("rewards must have one entry per group member")
    if not torch.isfinite(rewards).all() or not math.isfinite(beta_dpo) or beta_dpo <= 0:
        raise ValueError("DGPO requires finite rewards and positive beta")
    centered = rewards.float() - rewards.float().mean()
    std = rewards.float().std(unbiased=False)
    if std <= 1e-8:
        raise ValueError("All group rewards are tied; no preference signal")
    advantages = (centered / std).detach()
    pos_weights = torch.clamp(advantages, min=0.0)
    neg_weights = torch.clamp(-advantages, min=0.0)
    pos_sum = pos_weights.sum()
    neg_sum = neg_weights.sum()
    if pos_sum <= 1e-8 or neg_sum <= 1e-8:
        raise ValueError("DGPO requires non-empty positive and negative advantage partitions")
    w_pos = pos_weights / pos_sum
    w_neg = neg_weights / neg_sum
    dims = tuple(range(1, v_active.ndim))
    active_error = (v_active.float() - target.float()).square().mean(dim=dims)
    ref_error = (v_ref.detach().float() - target.float()).square().mean(dim=dims)
    delta = active_error - ref_error
    # DGPO Eq. 17 group preference margin over balanced positive (G+) and negative (G-) partitions
    margin = (w_neg * delta).sum() - (w_pos * delta).sum()
    loss = -F.logsigmoid(beta_dpo * margin)
    return loss, {"loss_dgpo": float(loss.detach()), "group_margin": float(margin.detach())}


class DGPOAdapter:
    """Baseline adapter for DGPO deterministic ODE group rollouts."""

    def __init__(
        self,
        group_size: int = 4,
        rollout_cfg_scale: float = 4.5,
        beta_dpo: float = 100.0,
    ) -> None:
        self.group_size = group_size
        self.rollout_cfg_scale = float(rollout_cfg_scale)
        self.beta_dpo = float(beta_dpo)

    def rollout_group_ode(
        self,
        model: nn.Module,
        sigmas: Tensor,
        init_latents: Tensor,
        context: Dict[str, Any],
        null_context: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        """Phase 1: Generates group candidates via fast deterministic ODE with CFG."""
        num_steps = len(sigmas) - 1
        g_size = self.group_size
        device = next(model.parameters()).device
        if init_latents.shape[0] == 1:
            cur_latents = torch.randn(
                g_size, *init_latents.shape[1:], device=device, dtype=init_latents.dtype
            )
            cur_latents[0] = init_latents[0].to(device)
        elif init_latents.shape[0] == g_size:
            cur_latents = init_latents.clone().to(device)
        else:
            cur_latents = torch.randn(
                g_size, *init_latents.shape[1:], device=device, dtype=init_latents.dtype
            )
        with torch.no_grad():
            for k in range(num_steps):
                s_k = float(sigmas[k])
                s_next = float(sigmas[k + 1])
                dt = s_next - s_k
                if self.rollout_cfg_scale > 1.0 and null_context is not None:
                    v_u = model(cur_latents, s_k, null_context)
                    v_c = model(cur_latents, s_k, context)
                    v_step = apply_cfg(v_u, v_c, cfg_scale=self.rollout_cfg_scale)
                else:
                    v_step = model(cur_latents, s_k, context)
                cur_latents = discrete_euler_step(cur_latents, v_step, dt)
        return cur_latents


def train_sd35_dgpo(
    output_dir: Union[str, Path],
    *,
    prompts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    batch: Optional[Dict[str, Any]] = None,
    pipe: Optional[Any] = None,
    transformer: Optional[nn.Module] = None,
    vae: Optional[nn.Module] = None,
    reward_fn: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 20,
    group_size: int = 4,
    rollout_cfg_scale: float = 4.5,
    beta_dpo: float = 100.0,
    rollout_steps: int = 8,
    resolution: int = 512,
    lr: float = 2e-5,
    rank: int = 16,
    alpha: float = 32.0,
    max_grad_norm: float = 1.0,
    sigma_min: float = 0.02,
    drop_t5: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    aux_device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    data_dir: Optional[Union[str, Path]] = None,
    pipe_loader: Optional[Callable[..., Any]] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains DGPO LoRA on SD3.5-Medium (asymmetric ODE CFG rollout + cfg=1.0 Eq. 17 update)."""
    if not 0.0 < sigma_min < 1.0:
        raise ValueError("sigma_min must be in (0, 1)")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev, run_dtype = resolve_device_and_dtype(device, dtype)
    aux_dev = (
        torch.device(aux_device)
        if aux_device is not None
        else torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cpu")
    )
    seed_all(seed)
    enable_sdpa()

    pipe, transformer, vae, encoded_prompts = prepare_online_prompts_and_pipe(
        prompts=prompts,
        batch=batch,
        pipe=pipe,
        transformer=transformer,
        vae=vae,
        model_id=model_id,
        drop_t5=drop_t5,
        dev=dev,
        run_dtype=run_dtype,
        hf_token=hf_token,
        data_dir=data_dir,
        aux_device=aux_dev,
        pipe_loader=pipe_loader,
    )
    transformer.requires_grad_(False)
    enable_grad_checkpointing_for_lora(transformer)
    lora_params = inject_sd35_lora_adapters(transformer, rank=rank, alpha=alpha)
    wrapper = SD35DenoiserWrapper(transformer, cfg_scale=1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.0)

    if reward_fn is None:
        reward_fn = create_reward_function("pickscore", device=dev, dtype=run_dtype)
    if hasattr(reward_fn, "load") and not getattr(reward_fn, "is_loaded", False):
        reward_fn.load(device=dev)

    decode_unscaled = make_single_image_vae_decoder(vae)
    vae_scale_factor = int(getattr(pipe, "vae_scale_factor", 8)) if pipe is not None else 8
    latent_hw = (
        int(batch["latents"].shape[-1])
        if batch is not None and "latents" in batch
        else max(1, int(resolution) // vae_scale_factor)
    )
    in_channels = int(getattr(getattr(transformer, "config", None), "in_channels", 16))
    n_rollout = max(2, int(rollout_steps))
    sigmas = rollout_sigmas(pipe, n_rollout, dev)
    adapter = DGPOAdapter(
        group_size=int(group_size),
        rollout_cfg_scale=float(rollout_cfg_scale),
        beta_dpo=float(beta_dpo),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    rng = random.Random(seed)

    for step in range(1, int(steps) + 1):
        cur_latents = None
        rewards = None
        ctx_cond: Dict[str, Any] = {}
        last_err: Optional[Exception] = None
        for _retry in range(5):
            p_entry = encoded_prompts[rng.randrange(len(encoded_prompts))]
            ctx_cond = {
                "encoder_hidden_states": p_entry["encoder_hidden_states"].to(dev),
                "pooled_projections": p_entry["pooled_projections"].to(dev),
            }
            null_ctx = {
                "encoder_hidden_states": p_entry["uncond_encoder_hidden_states"].to(dev),
                "pooled_projections": p_entry["uncond_pooled_projections"].to(dev),
            }
            init_latent = torch.randn((1, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)
            with torch.no_grad():
                cand_latents = adapter.rollout_group_ode(
                    model=wrapper,
                    sigmas=sigmas,
                    init_latents=init_latent,
                    context=ctx_cond,
                    null_context=null_ctx,
                )
                if dev.type == "cuda" and hasattr(reward_fn, "to"):
                    reward_fn.to(aux_dev)
                rgb = decode_unscaled(unscale_sd35_latents(cand_latents))
                cand_rewards = eval_reward_fn(reward_fn, rgb, p_entry["prompt"], ctx_cond)
                if dev.type == "cuda" and hasattr(reward_fn, "to"):
                    reward_fn.to("cpu")
                    cleanup_vram()
            r_std = float(cand_rewards.float().std(unbiased=False).item())
            if torch.isfinite(cand_rewards).all() and r_std > 1e-8:
                cur_latents = cand_latents
                rewards = cand_rewards
                break
            last_err = ValueError("DGPO group rewards are tied; resample rather than fabricate")
        if cur_latents is None or rewards is None:
            raise last_err or ValueError("DGPO failed to obtain non-tied group rewards")

        shape = (1,) + (1,) * (cur_latents.ndim - 1)
        sigma = sigma_min + (1.0 - sigma_min) * torch.rand(shape, device=dev, dtype=torch.float32)
        noise = torch.randn_like(cur_latents[:1]).expand_as(cur_latents)
        x_sigma = interpolate_path(cur_latents, noise, sigma)
        target = diffusers_target_velocity(cur_latents, noise)
        sigma_batch = sigma.reshape(1).expand(int(group_size))
        v_active = wrapper(x_sigma, sigma_batch, ctx_cond)
        with torch.no_grad():
            with disable_lora(wrapper):
                v_ref = wrapper(x_sigma, sigma_batch, ctx_cond)
        loss, _ = compute_weighted_dgpo_loss(v_active, v_ref, target, rewards, beta_dpo)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    assert_nonzero_adapter_or_sidecar("dgpo", denoiser=transformer)
    ckpt_path = save_unified_lora_checkpoint(
        transformer,
        out_path / "best.pt",
        method="dgpo",
        model_id=model_id,
        rank=rank,
        alpha=alpha,
        target_modules=SD35_LORA_TARGET_MODULES,
    )
    manifest = build_train_manifest(
        method="dgpo",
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
            "group_size": group_size,
            "rollout_cfg_scale": rollout_cfg_scale,
            "beta_dpo": beta_dpo,
            "lr": lr,
            "rank": rank,
            "alpha": alpha,
        },
    )
    del optimizer, wrapper, transformer, vae, pipe, reward_fn, lora_params
    cleanup_vram()
    return manifest
