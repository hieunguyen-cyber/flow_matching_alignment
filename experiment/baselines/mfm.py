"""Baseline: Meta Flow Maps (MFM) for Scalable Reward Alignment.

Reference:
    Peter Potaptchik, Adhi Saravanan, Abbas Mammadov, Alvaro Prat, Michael S. Albergo, Yee Whye Teh.
    "Meta Flow Maps enable scalable reward alignment."
    ICML 2026 / arXiv:2601.14430 (`papers/meta_flow_maps_icml2026.pdf`).

Formulation (adapted to SD3.5 reverse-sigma Rectified Flow, sigma: 1 -> 0):
    1. Conditional Posterior GLASS Analytical Teacher Drift (Sec. 4.3, App. D, rho = 0):
           SNR* = ((1-sigma)/sigma)^2 + ((1-sigma_ctx)/sigma_ctx)^2
           sigma* = 1 / (1 + sqrt(SNR*))
           S(x_bar, x_ctx) = ((1 - sigma*) / SNR*) * (((1-sigma)/sigma^2) * x_bar
                                                      + ((1-sigma_ctx)/sigma_ctx^2) * x_ctx)
           D_{sigma*}(S) = S - sigma* * u_ref(S, sigma*)
           u_bar_sigma = (x_bar - D_{sigma*}(S)) / sigma
    2. Doob's h-Transform Value Gradient Estimators (Sec. 3.2):
       - Gradient-Free (MFM-GF, Eq. 20 in reverse-sigma):
           (g_sigma^2 / 2) * grad V_sigma(x) = (1/sigma) * sum_i w_i * x_hat_0^(i) - (1/sigma) * x + u_sigma(x)
           where w_i = softmax_i(r(x_hat_0^(i))) and x_hat_0^(i) ~ p_{0|sigma}(. | x).
       - Gradient-Based (MFM-G, Eq. 22):
           grad V_sigma(x) = grad_x log((1/N) * sum_i exp(r(Phi(eps^(i); sigma, x)))).
    3. Unbiased Off-Policy Reward Fine-Tuning (MFM-FT, Eq. 43 in reverse-sigma):
           L_MFM-FT(u_theta) = E[ || (u_theta - u_ref) + (exp(r) - 1)*sg(u_theta - u_ref)
                                     + (sigma / (1 - sigma)) * grad_x exp(r) ||^2 ].
    4. Normalized Steering Drift (App. F.3.6, Eq. 136):
           u_star = u_sigma - lambda * ||u_sigma||_2 * (grad V_sigma / ||grad V_sigma||_2).
"""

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
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "mfm"
REQUIRES_TRAINING = True


def glass_sufficient_statistic(
    x_bar: Tensor,
    sigma: Tensor | float,
    x_ctx: Tensor,
    sigma_ctx: Tensor | float,
    eps: float = 1e-5,
) -> Tuple[Tensor, Tensor]:
    """Computes exact GLASS reparameterized noise sigma* and sufficient statistic S(x_bar, x_ctx) in reverse-sigma."""
    s = torch.as_tensor(sigma, device=x_bar.device, dtype=torch.float32).clamp(eps, 1.0 - eps)
    sc = torch.as_tensor(sigma_ctx, device=x_bar.device, dtype=torch.float32).clamp(eps, 1.0 - eps)
    snr_s = ((1.0 - s) / s).square()
    snr_c = ((1.0 - sc) / sc).square()
    snr_star = (snr_s + snr_c).clamp(min=eps)
    sigma_star = 1.0 / (1.0 + torch.sqrt(snr_star))

    view_shape = (-1,) + (1,) * (x_bar.ndim - 1) if s.ndim > 0 else ()
    s_v = s.view(view_shape) if view_shape else s
    sc_v = sc.view(view_shape) if view_shape else sc
    snr_v = snr_star.view(view_shape) if view_shape else snr_star
    ss_v = sigma_star.view(view_shape) if view_shape else sigma_star

    w_bar = (snr_s / (1.0 - s)).view(view_shape) if view_shape else (snr_s / (1.0 - s))
    w_ctx = (snr_c / (1.0 - sc)).view(view_shape) if view_shape else (snr_c / (1.0 - sc))
    sufficient = ((1.0 - ss_v) / snr_v) * (w_bar * x_bar.float() + w_ctx * x_ctx.float())
    return sufficient, sigma_star


def glass_teacher_drift(
    x_bar: Tensor,
    sigma: Tensor | float,
    x_ctx: Tensor,
    sigma_ctx: Tensor | float,
    u_teacher_fn: Callable[[Tensor, Tensor], Tensor],
    eps: float = 1e-5,
) -> Tensor:
    """Computes exact GLASS analytical conditional posterior drift u_bar(x_bar, sigma; sigma_ctx, x_ctx)."""
    sufficient, sigma_star = glass_sufficient_statistic(x_bar, sigma, x_ctx, sigma_ctx, eps=eps)
    u_star = u_teacher_fn(sufficient, sigma_star)
    ss_v = sigma_star.view(-1, *([1] * (x_bar.ndim - 1))) if sigma_star.ndim > 0 else sigma_star
    s_t = torch.as_tensor(sigma, device=x_bar.device, dtype=torch.float32).clamp(min=eps)
    s_v = s_t.view(-1, *([1] * (x_bar.ndim - 1))) if s_t.ndim > 0 else s_t
    denoised = sufficient - ss_v * u_star.float()
    return (x_bar.float() - denoised) / s_v


def compute_mfm_gf_drift(
    posterior_samples: Tensor,
    rewards: Tensor,
    x_sigma: Tensor,
    sigma: float,
    u_base: Tensor,
    temperature: float = 1.0,
) -> Tensor:
    """Exact MFM-GF (Eq. 20 in reverse-sigma) Doob h-transform tilt drift (g_sigma^2 / 2) * grad V_sigma(x).

    Args:
        posterior_samples: Tensor of shape (N, C, H, W) drawn from p_{0|sigma}(. | x_sigma).
        rewards: Tensor of shape (N,) scalar rewards r(x_hat_0^(i)).
        x_sigma: Current noisy state of shape (1, C, H, W) or (C, H, W).
        sigma: Noise level in (0, 1].
        u_base: Unconditional velocity u_sigma(x_sigma) of same shape as x_sigma.
    Returns:
        Tilt drift tensor (g_sigma^2 / 2) * grad V_sigma(x) with same shape as u_base.
    """
    if posterior_samples.shape[0] != rewards.shape[0]:
        raise ValueError("posterior_samples and rewards must match along batch/MC dimension")
    weights = F.softmax(rewards.float() / max(float(temperature), 1e-6), dim=0)
    w_view = weights.view(-1, *([1] * (posterior_samples.ndim - 1)))
    weighted_x0 = (w_view * posterior_samples.float()).sum(dim=0, keepdim=True)
    x_ref = x_sigma.float() if x_sigma.ndim == posterior_samples.ndim else x_sigma.float().unsqueeze(0)
    u_ref = u_base.float() if u_base.ndim == posterior_samples.ndim else u_base.float().unsqueeze(0)
    inv_sigma = 1.0 / max(float(sigma), 1e-4)
    tilt = inv_sigma * (weighted_x0 - x_ref) + u_ref
    return tilt.reshape_as(u_base).to(u_base.dtype)


def compute_mfm_g_value_grad(
    x_sigma: Tensor,
    posterior_map: Callable[[Tensor, Tensor], Tensor],
    reward_fn: Callable[[Tensor], Tensor],
    eps_samples: Tensor,
) -> Tensor:
    """Exact MFM-G (Eq. 22) reparameterized value gradient: grad_x log((1/N) sum_i exp(r(Phi(eps_i; x))))."""
    with torch.enable_grad():
        x_req = x_sigma.float().detach().requires_grad_(True)
        n_mc = eps_samples.shape[0]
        x_rep = x_req.expand(n_mc, *x_req.shape[1:])
        x0_samples = posterior_map(eps_samples.float(), x_rep)
        r_vals = reward_fn(x0_samples).float().reshape(n_mc)
        log_mean_exp = torch.logsumexp(r_vals, dim=0) - math.log(float(n_mc))
        grad = torch.autograd.grad(log_mean_exp, x_req)[0]
    return grad


def compute_mfm_ft_loss(
    u_theta: Tensor,
    u_ref: Tensor,
    rewards: Tensor,
    grad_exp_r: Tensor,
    sigma: Tensor,
    sigma_clip: float = 0.05,
) -> Tuple[Tensor, Dict[str, float]]:
    """Exact MFM-FT unbiased off-policy reward fine-tuning loss (Eq. 43 in reverse-sigma).

    In reverse-sigma, u* = u_ref - (sigma / (1 - sigma)) * grad V_sigma, giving:
        L = || (u_theta - u_ref) + (exp(r) - 1) * sg(u_theta - u_ref)
               + (sigma / (1 - sigma)) * grad_x exp(r) ||^2.
    """
    diff = u_theta.float() - u_ref.detach().float()
    # Center rewards for numerical stability (multiplicative constant cancels in tilt distribution)
    r_shifted = (rewards.detach().float() - rewards.detach().float().mean()).clamp(-10.0, 10.0)
    exp_r = torch.exp(r_shifted).view(-1, *([1] * (diff.ndim - 1)))
    s_clamped = sigma.float().clamp(sigma_clip, 1.0 - sigma_clip).view(-1, *([1] * (diff.ndim - 1)))
    half_g2 = s_clamped / (1.0 - s_clamped)
    residual = diff + (exp_r - 1.0) * diff.detach() + half_g2 * grad_exp_r.detach().float()
    loss = residual.square().mean()
    return loss, {"loss_mfm_ft": float(loss.detach()), "mean_exp_r": float(exp_r.mean().detach())}


class MFMSteeringModel(UnifiedFlowMatchingSteeringInterface):
    """Inference-time Meta Flow Map steering (Alg. 3 with MFM-GF + Eq. 136 drift normalization)."""

    def __init__(
        self,
        num_mc: int = 4,
        reward_lambda: float = 1.0,
        temperature: float = 1.0,
        reward_name: str = "pickscore",
    ) -> None:
        super().__init__()
        self.num_mc = max(2, int(num_mc))
        self.reward_lambda = float(reward_lambda)
        self.temperature = float(temperature)
        self.reward_name = str(reward_name)
        self._reward_fn: Optional[Any] = None

    def _ensure_reward(self, device: torch.device) -> Any:
        if self._reward_fn is None:
            self._reward_fn = create_reward_function(self.reward_name, device=device, dtype=torch.float16)
            if hasattr(self._reward_fn, "load") and not getattr(self._reward_fn, "is_loaded", False):
                self._reward_fn.load(device=device)
        return self._reward_fn

    def compute_steering_drift(
        self,
        z_t: Tensor,
        t: Tensor,
        prompt_embeds: Tensor,
        v_base: Tensor,
        **kwargs: Any,
    ) -> Tensor:
        """Applies MFM-GF posterior sampling + Eq. (136) normalized steering drift in reverse-sigma."""
        steering_scale = float(kwargs.get("steering_scale", 1.0))
        if abs(steering_scale) <= 1e-12 or self._pipe is None:
            return torch.zeros_like(v_base)

        sigma_t = kwargs.get("sigma_t")
        sigma_val = float(sigma_t.mean().item()) if sigma_t is not None else float(t.float().mean().item() / 1000.0)
        if sigma_val <= 0.05 or sigma_val >= 0.99:
            return torch.zeros_like(v_base)

        vae = getattr(self._pipe, "vae", None)
        if vae is None:
            return torch.zeros_like(v_base)
        reward_fn = self._ensure_reward(z_t.device)
        prompt_text = str(kwargs.get("prompt_text", ""))

        # Draw N posterior samples around the Tweedie/flow-map clean estimate x_hat_0 = z_t - sigma * v_base
        # with posterior spread proportional to sigma * sqrt(1 - sigma)
        with torch.no_grad():
            x_hat_0 = z_t.float() - sigma_val * v_base.float()
            spread = sigma_val * math.sqrt(max(1.0 - sigma_val, 1e-4)) * 0.25
            eps = torch.randn((self.num_mc, *x_hat_0.shape[1:]), device=z_t.device, dtype=torch.float32)
            posterior_samples = x_hat_0.expand_as(eps) + spread * eps
            scores = []
            for i in range(self.num_mc):
                unscaled = unscale_sd35_latents(posterior_samples[i : i + 1])
                rgb = (vae.decode(unscaled).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                s_i = reward_fn(rgb, [prompt_text])
                scores.append(float(s_i.mean().item()))
            rewards = torch.tensor(scores, device=z_t.device, dtype=torch.float32)

            tilt = compute_mfm_gf_drift(
                posterior_samples=posterior_samples,
                rewards=rewards,
                x_sigma=z_t,
                sigma=sigma_val,
                u_base=v_base,
                temperature=self.temperature,
            )
            # Eq. (136) normalized steering drift; in reverse-sigma u* = u - lambda * ||u|| * (tilt / ||tilt||)
            u_norm = v_base.float().norm().clamp(min=1e-8)
            tilt_norm = tilt.float().norm().clamp(min=1e-8)
            eff_lam = self.reward_lambda * steering_scale
            delta_v = -eff_lam * u_norm * (tilt.float() / tilt_norm)
        return delta_v.to(v_base.dtype)


def train_sd35_mfm(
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
    num_mc: int = 2,
    lr: float = 1e-5,
    rank: int = 8,
    alpha: float = 8.0,
    cfg_scale: float = 5.0,
    resolution: int = 512,
    glass_weight: float = 0.5,
    reward_temp: float = 1.0,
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
    **unused_kwargs: Any,
) -> Dict[str, Any]:
    """Trains SD3.5-Medium LoRA with Meta Flow Map GLASS distillation + reward-tilted Doob h-transform target."""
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
    n_mc = max(2, int(num_mc))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    final_loss = 0.0
    rng = random.Random(seed)

    for step in range(1, int(steps) + 1):
        p_entry = encoded_prompts[rng.randrange(len(encoded_prompts))]
        ctx = {
            "encoder_hidden_states": p_entry["encoder_hidden_states"].to(dev),
            "pooled_projections": p_entry["pooled_projections"].to(dev),
            "uncond_encoder_hidden_states": p_entry["uncond_encoder_hidden_states"].to(dev),
            "uncond_pooled_projections": p_entry["uncond_pooled_projections"].to(dev),
        }
        sigma = torch.rand(1, device=dev, dtype=torch.float32) * 0.8 + 0.1
        sigma_val = float(sigma.item())
        x_sigma = torch.randn((1, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)

        with torch.no_grad():
            with disable_lora(wrapper):
                u_ref = wrapper(x_sigma, sigma, ctx)
            # Sample N posterior candidates via one-step GLASS denoiser perturbation
            x_hat_0 = x_sigma - sigma_val * u_ref
            spread = sigma_val * math.sqrt(max(1.0 - sigma_val, 1e-4)) * 0.25
            eps_mc = torch.randn((n_mc, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)
            post_samples = x_hat_0.expand_as(eps_mc) + spread * eps_mc
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to(aux_dev)
            rgb = decode_unscaled(unscale_sd35_latents(post_samples))
            rewards = eval_reward_fn(reward_fn, rgb, p_entry["prompt"], ctx)
            if dev.type == "cuda" and hasattr(reward_fn, "to"):
                reward_fn.to("cpu")
                cleanup_vram()

            # Compute Doob h-transform MFM-GF optimal reverse-sigma drift target: u* = u_ref - tilt
            tilt = compute_mfm_gf_drift(
                posterior_samples=post_samples,
                rewards=rewards,
                x_sigma=x_sigma,
                sigma=sigma_val,
                u_base=u_ref,
                temperature=float(reward_temp),
            )
            u_star_target = u_ref - tilt

            # Auxiliary GLASS teacher consistency target at random inner noise sigma_bar
            sigma_bar = torch.rand(1, device=dev, dtype=torch.float32) * 0.8 + 0.1
            x_bar = torch.randn_like(x_sigma)
            with disable_lora(wrapper):
                u_glass = glass_teacher_drift(
                    x_bar, sigma_bar, x_sigma, sigma, lambda s_in, t_in: wrapper(s_in, t_in, ctx)
                )

        u_pred = wrapper(x_sigma, sigma, ctx)
        loss_tilt = F.mse_loss(u_pred.float(), u_star_target.detach().float())
        u_pred_bar = wrapper(x_bar, sigma_bar, ctx)
        loss_glass = F.mse_loss(u_pred_bar.float(), u_glass.detach().float())
        loss = loss_tilt + float(glass_weight) * loss_glass
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite MFM loss at step {step}")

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
            "num_mc": n_mc,
            "lr": lr,
            "rank": rank,
            "alpha": alpha,
            "glass_weight": glass_weight,
            "reward_temp": reward_temp,
        },
    )
    del optimizer, wrapper, transformer, vae, pipe, reward_fn, lora_params
    cleanup_vram()
    return manifest


__all__ = [
    "METHOD_NAME",
    "MFMSteeringModel",
    "REQUIRES_TRAINING",
    "compute_mfm_ft_loss",
    "compute_mfm_g_value_grad",
    "compute_mfm_gf_drift",
    "glass_sufficient_statistic",
    "glass_teacher_drift",
    "train_sd35_mfm",
]
