"""Baseline 03: Flow-GRPO (Group Relative Policy Optimization for Flow Matching)."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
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
from experiment.core.rewards import create_reward_function
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)

METHOD_NAME = "flow_grpo"
REQUIRES_TRAINING = True


def compute_group_advantages(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    """Computes critic-free group-relative advantage normalization: A_i = (r_i - mean(r)) / (std(r) + eps)."""
    if rewards.ndim == 0 or rewards.numel() <= 1:
        return torch.zeros_like(rewards)
    r_mean = torch.mean(rewards)
    r_std = torch.std(rewards, unbiased=False) + eps
    return (rewards - r_mean) / r_std


def compute_gaussian_step_log_ratio(
    mu_active: Tensor,
    mu_old: Tensor,
    xi_k: Tensor,
    sigma_noise: float,
) -> Tensor:
    """Per-element mean log-density difference (dimension-normalized Gaussian step log ratio)."""
    dims = tuple(range(1, mu_active.ndim))
    delta_mu = mu_active.float() - mu_old.float()
    xi_fp = xi_k.float()
    dot_term = torch.mean(xi_fp * delta_mu, dim=dims) / (sigma_noise + 1e-8)
    norm_sq = torch.mean(delta_mu**2, dim=dims) / (2.0 * sigma_noise**2 + 1e-8)
    return dot_term - norm_sq


def compute_gaussian_step_kl(
    mu_active: Tensor,
    mu_ref: Tensor,
    sigma_noise: float,
) -> Tensor:
    """Closed-form per-element dimension-normalized Gaussian KL divergence D_KL(pi_theta || pi_ref).

    Algebraically identical to Flow-GRPO (Liu et al., NeurIPS 2025, Eq. 5 & Sec. 5.3):
        (|dt| / 2) * (sigma_t * (1 - t) / (2t) + 1 / sigma_t)^2 * mean((v_theta - v_ref)^2).
    """
    dims = tuple(range(1, mu_active.ndim))
    diff_sq = (mu_active.float() - mu_ref.detach().float()).square()
    return torch.mean(diff_sq, dim=dims) / (2.0 * sigma_noise**2 + 1e-8)


class FlowGRPOAdapter:
    """Baseline adapter for Flow-GRPO SDE group rollouts."""

    def __init__(
        self,
        group_size: int = 4,
        sde_noise_scale: float = 0.7,
        clip_eps: float = 1e-4,
        subsample_steps: int = 4,
        kl_beta: float = 0.01,
        ppo_epochs: int = 2,
    ) -> None:
        self.group_size = group_size
        self.sde_noise_scale = float(sde_noise_scale)
        self.clip_eps = float(clip_eps)
        self.subsample_steps = int(subsample_steps)
        self.kl_beta = float(kl_beta)
        self.ppo_epochs = max(1, int(ppo_epochs))
        self.rollout_means: List[Tensor] = []

    def generate_group_rollouts(
        self,
        model: nn.Module,
        sigmas: Tensor,
        init_latents: Tensor,
        context: Dict[str, Any],
    ) -> Tuple[List[Tensor], List[Tensor], Tensor]:
        """Phase 1: Generates stochastic SDE group rollouts and records transition latents."""
        num_steps = len(sigmas) - 1
        device = next(model.parameters()).device
        g_size = self.group_size
        if init_latents.shape[0] == 1:
            cur_x = torch.randn(g_size, *init_latents.shape[1:], device=device, dtype=init_latents.dtype)
            cur_x[0] = init_latents[0].to(device)
        elif init_latents.shape[0] == g_size:
            cur_x = init_latents.clone().to(device)
        else:
            cur_x = torch.randn(g_size, *init_latents.shape[1:], device=device, dtype=init_latents.dtype)
        rollout_states: List[Tensor] = []
        rollout_noises: List[Tensor] = []
        self.rollout_means = []
        with torch.no_grad():
            for k in range(num_steps):
                s_k = float(sigmas[k])
                s_next = float(sigmas[k + 1])
                dt = s_next - s_k
                sigma_for_denom = float(sigmas[1]) if s_k == 1.0 else s_k
                std_t = self.sde_noise_scale * math.sqrt(s_k / max(1.0 - sigma_for_denom, 1e-12))
                sigma_noise = std_t * math.sqrt(abs(dt))
                v_k = model(cur_x, s_k, context)
                mu_k = (
                    cur_x * (1.0 + std_t**2 / (2.0 * s_k) * dt)
                    + v_k * (1.0 + std_t**2 * (1.0 - s_k) / (2.0 * s_k)) * dt
                )
                xi_k = torch.randn_like(cur_x)
                x_next = mu_k + sigma_noise * xi_k
                rollout_states.append(cur_x.clone())
                rollout_noises.append(xi_k.clone())
                self.rollout_means.append(mu_k.clone())
                cur_x = x_next
        return rollout_states, rollout_noises, cur_x


def train_sd35_flow_grpo(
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
    sde_noise_scale: float = 0.7,
    clip_eps: float = 1e-4,
    kl_beta: float = 0.01,
    ppo_epochs: int = 2,
    subsample_steps: int = 4,
    rollout_steps: int = 8,
    resolution: int = 512,
    cfg_scale: float = 5.0,
    lr: float = 2e-5,
    rank: int = 16,
    alpha: float = 32.0,
    max_grad_norm: float = 1.0,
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
    """Trains Flow-GRPO LoRA on SD3.5-Medium using SDE group rollouts and micro-batched PPO replay."""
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
    wrapper = SD35DenoiserWrapper(transformer, cfg_scale=cfg_scale)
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
    adapter = FlowGRPOAdapter(
        group_size=int(group_size),
        sde_noise_scale=float(sde_noise_scale),
        clip_eps=float(clip_eps),
        subsample_steps=int(subsample_steps),
        kl_beta=float(kl_beta),
        ppo_epochs=int(ppo_epochs),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    rng = random.Random(seed)
    num_steps = len(sigmas) - 1
    num_train = min(adapter.subsample_steps, num_steps)

    for step in range(1, int(steps) + 1):
        p_entry = encoded_prompts[rng.randrange(len(encoded_prompts))]
        ctx = {
            "encoder_hidden_states": p_entry["encoder_hidden_states"].to(dev),
            "pooled_projections": p_entry["pooled_projections"].to(dev),
            "uncond_encoder_hidden_states": p_entry["uncond_encoder_hidden_states"].to(dev),
            "uncond_pooled_projections": p_entry["uncond_pooled_projections"].to(dev),
        }
        init_latent = torch.randn((1, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)
        with torch.no_grad():
            states, noises, final_latents = adapter.generate_group_rollouts(
                model=wrapper, sigmas=sigmas, init_latents=init_latent, context=ctx
            )
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to(aux_dev)
            rgb = decode_unscaled(unscale_sd35_latents(final_latents))
            rewards = eval_reward_fn(reward_fn, rgb, p_entry["prompt"], ctx)
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to("cpu")
                cleanup_vram()
            advantages = compute_group_advantages(rewards)

        step_indices = torch.randperm(num_steps)[:num_train].tolist()
        ref_means: Dict[int, Tensor] = {}
        if adapter.kl_beta > 0.0:
            with torch.no_grad(), disable_lora(wrapper):
                for k in step_indices:
                    s_k = float(sigmas[k])
                    s_next = float(sigmas[k + 1])
                    dt = s_next - s_k
                    sigma_for_denom = float(sigmas[1]) if s_k == 1.0 else s_k
                    std_t = adapter.sde_noise_scale * math.sqrt(s_k / max(1.0 - sigma_for_denom, 1e-12))
                    x_k = states[k]
                    v_ref = wrapper(x_k, s_k, ctx)
                    ref_means[k] = (
                        x_k * (1.0 + std_t**2 / (2.0 * s_k) * dt)
                        + v_ref * (1.0 + std_t**2 * (1.0 - s_k) / (2.0 * s_k)) * dt
                    ).detach()

        epoch_losses: List[float] = []
        for _epoch in range(adapter.ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            total_loss_val = 0.0
            for k in step_indices:
                s_k = float(sigmas[k])
                s_next = float(sigmas[k + 1])
                dt = s_next - s_k
                sigma_for_denom = float(sigmas[1]) if s_k == 1.0 else s_k
                std_t = adapter.sde_noise_scale * math.sqrt(s_k / max(1.0 - sigma_for_denom, 1e-12))
                sigma_noise = std_t * math.sqrt(abs(dt))
                x_k = states[k]
                xi_k = noises[k]
                mu_old = adapter.rollout_means[k].detach()
                mu_ref_k = ref_means.get(k)
                g_count = x_k.shape[0]
                micro = 1 if dev.type == "cuda" and g_count > 1 else g_count
                for g0 in range(0, g_count, micro):
                    g1 = min(g_count, g0 + micro)
                    v_act = wrapper(x_k[g0:g1], s_k, ctx)
                    mu_act = (
                        x_k[g0:g1] * (1.0 + std_t**2 / (2.0 * s_k) * dt)
                        + v_act * (1.0 + std_t**2 * (1.0 - s_k) / (2.0 * s_k)) * dt
                    )
                    log_ratio = compute_gaussian_step_log_ratio(
                        mu_active=mu_act,
                        mu_old=mu_old[g0:g1],
                        xi_k=xi_k[g0:g1],
                        sigma_noise=sigma_noise,
                    )
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    adv = advantages[g0:g1].to(ratio.device)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - adapter.clip_eps, 1.0 + adapter.clip_eps) * adv
                    ppo_loss = -torch.sum(torch.min(surr1, surr2)) / float(g_count)
                    if adapter.kl_beta > 0.0 and mu_ref_k is not None:
                        kl_loss = torch.sum(
                            compute_gaussian_step_kl(mu_act, mu_ref_k[g0:g1], sigma_noise)
                        ) / float(g_count)
                        micro_loss = ppo_loss + adapter.kl_beta * kl_loss
                    else:
                        micro_loss = ppo_loss
                    (micro_loss / float(num_train)).backward()
                    total_loss_val += float(micro_loss.item()) / float(num_train)

            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            epoch_losses.append(total_loss_val)
        final_loss = float(sum(epoch_losses) / max(1, len(epoch_losses)))
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    assert_nonzero_adapter_or_sidecar("flow_grpo", denoiser=transformer)
    ckpt_path = save_unified_lora_checkpoint(
        transformer,
        out_path / "best.pt",
        method="flow_grpo",
        model_id=model_id,
        rank=rank,
        alpha=alpha,
        target_modules=SD35_LORA_TARGET_MODULES,
    )
    manifest = build_train_manifest(
        method="flow_grpo",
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
            "sde_noise_scale": sde_noise_scale,
            "clip_eps": clip_eps,
            "kl_beta": kl_beta,
            "ppo_epochs": ppo_epochs,
            "subsample_steps": subsample_steps,
            "lr": lr,
            "rank": rank,
            "alpha": alpha,
        },
    )
    del optimizer, wrapper, transformer, vae, pipe, reward_fn, lora_params
    cleanup_vram()
    return manifest
