"""Baseline 08: ReCT-Flow (Randomized Control-Variate Trajectory Policy Optimization)."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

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

METHOD_NAME = "rect_flow"
REQUIRES_TRAINING = True


@dataclass(frozen=True)
class RectEstimate:
    """Result container for antithetic finite-difference + Bernoulli/IPW action gradient estimate."""

    gradient: Tensor
    short: Tensor
    full: Optional[Tensor]
    corrected: bool
    p: float
    delta: float
    short_rewards: Tuple[float, float]
    full_rewards: Optional[Tuple[float, float]]


def estimate_action_gradient(
    center: Tensor,
    direction: Tensor,
    delta: float,
    probability: float,
    short_reward: Callable[[Tensor], Tensor],
    full_reward: Callable[[Tensor], Tensor],
    *,
    correction: bool,
) -> RectEstimate:
    """Antithetic FD and Bernoulli/IPW correction (caller samples correction)."""
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")
    if not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError("correction probability must lie in (0, 1]")
    if center.shape != direction.shape:
        raise ValueError("direction and center must have equal shape")
    center, direction = center.detach().float(), direction.detach().float()
    plus, minus = center + delta * direction, center - delta * direction
    with torch.no_grad():
        lp, lm = short_reward(plus).reshape(-1), short_reward(minus).reshape(-1)
        if lp.numel() != 1 or lm.numel() != 1:
            raise ValueError("one scalar reward per branch is required")
        low = (lp[0] - lm[0]) / (2 * delta) * direction
        high = None
        scores = None
        if correction:
            hp, hm = full_reward(plus).reshape(-1), full_reward(minus).reshape(-1)
            if hp.numel() != 1 or hm.numel() != 1:
                raise ValueError("one scalar reward per branch is required")
            high = (hp[0] - hm[0]) / (2 * delta) * direction
            result = low + (high - low) / probability
            scores = (float(hp[0]), float(hm[0]))
        else:
            result = low
    if not torch.isfinite(result).all():
        raise FloatingPointError("non-finite ReCT estimator")
    return RectEstimate(
        result, low, high, correction, probability, delta, (float(lp[0]), float(lm[0])), scores
    )


def policy_loss(
    next_state: Tensor,
    action_gradient: Tensor,
    selection_probability: float,
) -> Tensor:
    """Negative VJP surrogate for the actual differentiable solver transition."""
    if not 0 < selection_probability <= 1:
        raise ValueError("selection probability must lie in (0, 1]")
    if next_state.shape != action_gradient.shape:
        raise ValueError("next-state gradient shape mismatch")
    return -(next_state.float() * action_gradient.detach().float()).sum() / selection_probability


def train_sd35_rect_flow(
    output_dir: Union[str, Path],
    *,
    prompts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    batch: Optional[Dict[str, Any]] = None,
    pipe: Optional[Any] = None,
    transformer: Optional[nn.Module] = None,
    vae: Optional[nn.Module] = None,
    reward_fn: Optional[Any] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 25,
    rollout_steps: int = 8,
    resolution: int = 512,
    cfg_scale: float = 5.0,
    lr: float = 1e-5,
    delta: float = 0.05,
    p_full: float = 0.25,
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
    """Trains ReCT-Flow LoRA on SD3.5-Medium using exact `estimate_action_gradient` + `policy_loss`."""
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

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    rng = random.Random(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _transition(x: Tensor, j: int, pred: Tensor) -> Tensor:
        dt = float(sigmas[j + 1] - sigmas[j])
        return x.float() + dt * pred.float()

    def _rollout(x: Tensor, start: int, stop: int, ctx: Dict[str, Any]) -> Tensor:
        with torch.no_grad():
            for j in range(start, stop):
                x = _transition(x, j, wrapper(x, float(sigmas[j]), ctx))
        return x

    def _lookahead(x: Tensor, next_idx: int, ctx: Dict[str, Any]) -> Tensor:
        if next_idx >= n_rollout:
            return x
        with torch.no_grad():
            s_next = float(sigmas[next_idx])
            pred = wrapper(x, s_next, ctx).float()
            return x.float() - s_next * pred

    for step in range(1, int(steps) + 1):
        p_entry = encoded_prompts[rng.randrange(len(encoded_prompts))]
        ctx = {
            "encoder_hidden_states": p_entry["encoder_hidden_states"].to(dev),
            "pooled_projections": p_entry["pooled_projections"].to(dev),
            "uncond_encoder_hidden_states": p_entry["uncond_encoder_hidden_states"].to(dev),
            "uncond_pooled_projections": p_entry["uncond_pooled_projections"].to(dev),
        }
        k = rng.randrange(n_rollout)
        z_init = torch.randn(
            (1, in_channels, latent_hw, latent_hw), generator=gen, device=dev, dtype=torch.float32
        )
        x = _rollout(z_init, 0, k, ctx)
        with torch.no_grad():
            center = _transition(x, k, wrapper(x, float(sigmas[k]), ctx)).detach()
        direction = torch.randn(center.shape, device=dev, generator=gen, dtype=torch.float32)

        def _score_latent(z: Tensor) -> Tensor:
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to(aux_dev)
            img = decode_unscaled(unscale_sd35_latents(z))
            r = eval_reward_fn(reward_fn, img, p_entry["prompt"], ctx)
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to("cpu")
            return r

        est = estimate_action_gradient(
            center,
            direction,
            delta,
            p_full,
            lambda z: _score_latent(_lookahead(z, k + 1, ctx)),
            lambda z: _score_latent(_rollout(z, k + 1, n_rollout, ctx)),
            correction=rng.random() < p_full,
        )
        optimizer.zero_grad(set_to_none=True)
        next_state = _transition(x.detach(), k, wrapper(x.detach(), float(sigmas[k]), ctx))
        loss = policy_loss(next_state, est.gradient, 1.0 / float(n_rollout))
        loss.backward()
        if max_grad_norm > 0:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    lora_params, max_norm=max_grad_norm, error_if_nonfinite=True
                )
            )
            if not math.isfinite(grad_norm):
                raise FloatingPointError("Non-finite ReCT-Flow LoRA gradients")
        optimizer.step()
        final_loss = float(loss.item())
        if step_logger is not None:
            step_logger(out_path, step, final_loss, t0)
        else:
            default_log_training_step(out_path, step, final_loss, t0, method=METHOD_NAME)

    assert_nonzero_adapter_or_sidecar("rect_flow", denoiser=transformer)
    ckpt_path = save_unified_lora_checkpoint(
        transformer,
        out_path / "best.pt",
        method="rect_flow",
        model_id=model_id,
        rank=rank,
        alpha=alpha,
        target_modules=SD35_LORA_TARGET_MODULES,
        fmt="rect_flow_lora_v1",
    )
    manifest = build_train_manifest(
        method="rect_flow",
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
            "rollout_steps": n_rollout,
            "lr": lr,
            "delta": delta,
            "p_full": p_full,
            "rank": rank,
            "alpha": alpha,
        },
    )
    del optimizer, wrapper, transformer, vae, pipe, reward_fn, lora_params
    cleanup_vram()
    return manifest
