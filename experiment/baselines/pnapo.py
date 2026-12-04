"""Baseline: PNAPO (Offline Preference Optimization for Rectified Flow with Noise-Tracked Pairs).

Reference:
    Yunhong Lu, Qichao Wang, Hengyuan Cao, Xiaoyin Xu, Min Zhang.
    "Offline Preference Optimization for Rectified Flow with Noise-Tracked Pairs."
    ICML 2026 / arXiv:2605.09433 (`papers/2605.09433_PNAPO_Rectified_Flow.pdf`).

Formulation (Eqs. 10, 11, 14, 15, native reverse-sigma Rectified Flow):
    1. Stage 1 (Sec. 4.1): Generate self-play off-policy pairs (x_0^w, x_0^l) from the frozen
       base RF model p_ref while preserving their EXACT prior noises (x_T^w, x_T^l) ~ N(0, I)
       and reward gap delta_r = r(x_0^w) - r(x_0^l) >= 0.
    2. Stage 2 (Eqs. 10-15): Interpolate along exact noise-tracked straight trajectories:
           x_sigma^* = (1 - sigma) * x_0^* + sigma * x_T^*,   u^* = x_T^* - x_0^*
           s_theta(x_0^*, x_T^*, c) = mean(||u^* - v_theta(x_sigma^*, sigma, c)||^2)
                                      - mean(||u^* - v_ref(x_sigma^*, sigma, c)||^2)
       with dynamic regularization:
           f(delta_r) = 2 * sigmoid(delta_r) - 1 = tanh(delta_r / 2)
           g(n) = 1                                         if n <= n_1
                  0.5 + 0.5 * cos(0.5 * pi * (n-n_1)/(n_2-n_1))  if n_1 < n < n_2
                  0.5                                       if n >= n_2
           beta(delta_r, n) = beta * f(delta_r) * g(n)
           L_PNAPO(theta) = -E[ log sigmoid( -beta(delta_r, n) * (s_theta(w) - s_theta(l)) ) ].
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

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
from experiment.core.solver import discrete_euler_step
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)

METHOD_NAME = "pnapo"
REQUIRES_TRAINING = True


def pnapo_reward_gap_factor(delta_r: Tensor) -> Tensor:
    """Exact PNAPO Eq. (14) reward-gap factor: f(delta_r) = 2 * sigmoid(delta_r) - 1 = tanh(delta_r / 2)."""
    return 2.0 * torch.sigmoid(delta_r.float().clamp(min=0.0)) - 1.0


def pnapo_step_schedule(step: int, n1: int = 1000, n2: int = 2000) -> float:
    """Exact PNAPO Eq. (15) cosine decay schedule g(n) from 1.0 down to 0.5."""
    n = int(step)
    if n2 <= n1:
        return 1.0 if n <= n1 else 0.5
    if n <= n1:
        return 1.0
    if n >= n2:
        return 0.5
    frac = float(n - n1) / float(n2 - n1)
    return 0.5 + 0.5 * math.cos(0.5 * math.pi * frac)


def compute_pnapo_loss(
    v_theta_w: Tensor,
    v_theta_l: Tensor,
    v_ref_w: Tensor,
    v_ref_l: Tensor,
    u_target_w: Tensor,
    u_target_l: Tensor,
    delta_r: Tensor,
    *,
    step: int = 1,
    beta: float = 5000.0,
    n1: int = 1000,
    n2: int = 2000,
    min_f: float = 1e-3,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes exact PNAPO Eq. (10)-(15) loss with dynamic beta(delta_r, n)."""
    dims = tuple(range(1, v_theta_w.ndim))
    s_w = (v_theta_w.float() - u_target_w.float()).square().mean(dim=dims) - (
        v_ref_w.detach().float() - u_target_w.float()
    ).square().mean(dim=dims)
    s_l = (v_theta_l.float() - u_target_l.float()).square().mean(dim=dims) - (
        v_ref_l.detach().float() - u_target_l.float()
    ).square().mean(dim=dims)

    f_val = pnapo_reward_gap_factor(delta_r).to(s_w.device).clamp(min=float(min_f))
    g_val = pnapo_step_schedule(step, n1=n1, n2=n2)
    beta_dyn = float(beta) * f_val * g_val
    margin = -(s_w - s_l)
    loss = -F.logsigmoid(beta_dyn * margin).mean()
    return loss, {
        "loss_pnapo": float(loss.detach()),
        "beta_dyn_mean": float(beta_dyn.mean().detach()),
        "g_step": float(g_val),
        "margin": float(margin.mean().detach()),
    }


def _rollout_base_pair(
    wrapper: nn.Module,
    sigmas: Tensor,
    init_noises: Tensor,
    ctx: Dict[str, Any],
) -> Tensor:
    """Runs deterministic base RF ODE from exact prior noises x_T -> x_0."""
    cur = init_noises.clone()
    with torch.no_grad():
        for k in range(len(sigmas) - 1):
            s_k = float(sigmas[k])
            dt = float(sigmas[k + 1]) - s_k
            v_k = wrapper(cur, s_k, ctx)
            cur = discrete_euler_step(cur, v_k, dt)
    return cur


def train_sd35_pnapo(
    output_dir: Union[str, Path],
    *,
    prompts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    batch: Optional[Dict[str, Any]] = None,
    pipe: Optional[Any] = None,
    transformer: Optional[nn.Module] = None,
    vae: Optional[nn.Module] = None,
    reward_fn: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 100,
    num_offpolicy_pairs: int = 32,
    rollout_steps: int = 8,
    resolution: int = 512,
    cfg_scale: float = 5.0,
    lr: float = 1e-5,
    beta: float = 5000.0,
    n1: int = 50,
    n2: int = 100,
    reward_gap_scale: float = 1.0,
    rank: int = 8,
    alpha: float = 8.0,
    max_grad_norm: float = 1.0,
    drop_t5: bool = False,
    device: Optional[Union[str, torch.device]] = None,
    aux_device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    seed: int = 42,
    hf_token: Optional[str] = None,
    data_dir: Optional[Union[str, Path]] = None,
    pipe_loader: Optional[Callable[..., Any]] = None,
    step_logger: Optional[StepLogCallback] = None,
) -> Dict[str, Any]:
    """Trains PNAPO LoRA on SD3.5-Medium: Stage 1 noise-tracked self-play + Stage 2 dynamic RF-DPO."""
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
    rollout_wrapper = SD35DenoiserWrapper(transformer, cfg_scale=cfg_scale)
    train_wrapper = SD35DenoiserWrapper(transformer, cfg_scale=1.0)
    optimizer = torch.optim.AdamW(lora_params, lr=float(lr), weight_decay=0.0)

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
    sigmas = rollout_sigmas(pipe, max(2, int(rollout_steps)), dev)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Stage 1: Construct off-policy noise-tracked sextuple dataset {(c, x0_w, x0_l, xT_w, xT_l, delta_r)}
    pairs: List[Dict[str, Any]] = []
    n_pairs = max(1, int(num_offpolicy_pairs))
    with torch.no_grad(), disable_lora(rollout_wrapper):
        for _ in range(n_pairs):
            p_entry = encoded_prompts[rng.randrange(len(encoded_prompts))]
            ctx_roll = {
                "encoder_hidden_states": p_entry["encoder_hidden_states"].to(dev),
                "pooled_projections": p_entry["pooled_projections"].to(dev),
                "uncond_encoder_hidden_states": p_entry["uncond_encoder_hidden_states"].to(dev),
                "uncond_pooled_projections": p_entry["uncond_pooled_projections"].to(dev),
            }
            prior_noises = torch.randn((2, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)
            x0_pair = _rollout_base_pair(rollout_wrapper, sigmas, prior_noises, ctx_roll)
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to(aux_dev)
            rgb = decode_unscaled(unscale_sd35_latents(x0_pair))
            scores = eval_reward_fn(reward_fn, rgb, p_entry["prompt"], ctx_roll).float().cpu()
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to("cpu")
                cleanup_vram()
            w_idx = 0 if float(scores[0]) >= float(scores[1]) else 1
            l_idx = 1 - w_idx
            gap = max(0.0, float(scores[w_idx] - scores[l_idx])) * float(reward_gap_scale)
            pairs.append(
                {
                    "x0_w": x0_pair[w_idx : w_idx + 1].cpu(),
                    "x0_l": x0_pair[l_idx : l_idx + 1].cpu(),
                    "xT_w": prior_noises[w_idx : w_idx + 1].cpu(),
                    "xT_l": prior_noises[l_idx : l_idx + 1].cpu(),
                    "delta_r": gap,
                    "encoder_hidden_states": p_entry["encoder_hidden_states"].cpu(),
                    "pooled_projections": p_entry["pooled_projections"].cpu(),
                }
            )

    # Stage 2: Train RF-consistent PNAPO LoRA along exact noise-tracked straight trajectories
    final_loss = 0.0
    for step in range(1, int(steps) + 1):
        rec = pairs[rng.randrange(len(pairs))]
        x0_w = rec["x0_w"].to(device=dev, dtype=torch.float32)
        x0_l = rec["x0_l"].to(device=dev, dtype=torch.float32)
        xT_w = rec["xT_w"].to(device=dev, dtype=torch.float32)
        xT_l = rec["xT_l"].to(device=dev, dtype=torch.float32)
        delta_r = torch.tensor([rec["delta_r"]], device=dev, dtype=torch.float32)
        ctx = {
            "encoder_hidden_states": rec["encoder_hidden_states"].to(dev),
            "pooled_projections": rec["pooled_projections"].to(dev),
        }

        sigma = torch.rand(1, 1, 1, 1, device=dev, dtype=torch.float32) * 0.998 + 0.001
        sigma_batch = sigma.reshape(1)
        x_sigma_w = interpolate_path(x0_w, xT_w, sigma)
        x_sigma_l = interpolate_path(x0_l, xT_l, sigma)
        u_w = diffusers_target_velocity(x0_w, xT_w)
        u_l = diffusers_target_velocity(x0_l, xT_l)

        v_theta_w = train_wrapper(x_sigma_w, sigma_batch, ctx)
        v_theta_l = train_wrapper(x_sigma_l, sigma_batch, ctx)
        with torch.no_grad(), disable_lora(train_wrapper):
            v_ref_w = train_wrapper(x_sigma_w, sigma_batch, ctx)
            v_ref_l = train_wrapper(x_sigma_l, sigma_batch, ctx)

        loss, _ = compute_pnapo_loss(
            v_theta_w=v_theta_w,
            v_theta_l=v_theta_l,
            v_ref_w=v_ref_w,
            v_ref_l=v_ref_l,
            u_target_w=u_w,
            u_target_l=u_l,
            delta_r=delta_r,
            step=step,
            beta=float(beta),
            n1=int(n1),
            n2=int(n2),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite PNAPO loss at step {step}")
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
            "num_offpolicy_pairs": n_pairs,
            "beta": beta,
            "n1": n1,
            "n2": n2,
            "lr": lr,
            "rank": rank,
            "alpha": alpha,
        },
    )
    del optimizer, rollout_wrapper, train_wrapper, transformer, vae, pipe, reward_fn, lora_params, pairs
    cleanup_vram()
    return manifest


__all__ = [
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "compute_pnapo_loss",
    "pnapo_reward_gap_factor",
    "pnapo_step_schedule",
    "train_sd35_pnapo",
]
