"""Baseline: Flow Map Reward Guidance (FMRG).

Reference:
    Jerry Y. Huang, Justin Lin, Sheel Shah, Kartik Nair, Nicholas M. Boffi.
    "How to Guide Your Flow: Few-Step Alignment via Flow Map Reward Guidance."
    ICML 2026 / arXiv:2604.27147 (`papers/flow_map_reward_guidance_icml2026.pdf`).

Formulation (adapted to SD3.5 reverse-sigma Rectified Flow, sigma: 1 -> 0):
    1. Residual Flow Map parameterization:
           X_{sigma, tau}(x) = x + (tau - sigma) * v_theta(x, sigma, tau)
       with tangent condition v_theta(x, sigma, sigma) = u_sigma(x) and clean endpoint
       prediction X_{sigma, 0}(x) = x - sigma * v_theta(x, sigma, 0).
    2. Self-Distillation (LSD / Semigroup, Prop. A.1) to distill a Flow Map LoRA from
       pretrained SD3.5-Medium (which does not ship a native flow map checkpoint):
           L_diag = ||v_theta(x_sigma, sigma, sigma) - u_ref(x_sigma, sigma)||^2
           L_SG   = ||X_{sigma, tau}(x_sigma) - sg(X_{xi, tau}(X_{sigma, xi}(x_sigma)))||^2
    3. Deterministic Optimal Control Guidance (Alg. 5 FMRG-J & Alg. 6 FMRG-E):
       - FMRG-J (Jacobian / tangent-space projected, Eq. 8, Prop. 2.5):
           u^J = grad_x r(X_{sigma, 0}(x)),  u_tilde = (u^J / ||u^J||) * ||v||
           x <- x + (delta_sigma / n_opt) * eta * u_tilde
       - FMRG-E (Euclidean / backprop-free through flow map, Eq. 19):
           u^E = grad_{x_hat_0} r(x_hat_0)|_{x_hat_0 = X_{sigma, 0}(x)}
           lambda_sigma = eta * (1 - sigma) * sigma_next
           x <- x + (delta_sigma / n_opt) * lambda_sigma * u^E
       - Early stopping at sigma_stop (default 0.75, i.e., t_stop = 0.25), followed by
         terminal unguided jump X_{sigma_stop, 0}(x_{sigma_stop}).
"""

from __future__ import annotations

import math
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
from experiment.core.path import interpolate_path
from experiment.core.rewards import create_reward_function
from experiment.core.utils import (
    assert_nonzero_adapter_or_sidecar,
    cleanup_vram,
    enable_sdpa,
    resolve_device_and_dtype,
    seed_all,
)
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "fmrg"
REQUIRES_TRAINING = True


def flow_map_jump(x_sigma: Tensor, v_sigma_tau: Tensor, sigma: Tensor | float, tau: Tensor | float) -> Tensor:
    """Residual Flow Map jump (Eq. 24 in reverse-sigma): X_{sigma, tau}(x) = x + (tau - sigma) * v."""
    return x_sigma + (tau - sigma) * v_sigma_tau


def compute_semigroup_distillation_loss(
    x_sigma: Tensor,
    sigma: Tensor,
    xi: Tensor,
    tau: Tensor,
    flow_map_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
) -> Tensor:
    """Exact Semigroup (PSD/SG) flow map consistency loss (Prop. A.1):
        ||X_{sigma, tau}(x_sigma) - sg(X_{xi, tau}(X_{sigma, xi}(x_sigma)))||^2.
    """
    pred = flow_map_fn(x_sigma, sigma, tau)
    with torch.no_grad():
        mid = flow_map_fn(x_sigma, sigma, xi)
        target = flow_map_fn(mid, xi, tau)
    return F.mse_loss(pred.float(), target.float())


def compute_lsd_loss(
    x_sigma: Tensor,
    sigma: Tensor,
    tau: Tensor,
    v_fn: Callable[[Tensor, Tensor, Tensor], Tensor],
    u_teacher_fn: Callable[[Tensor, Tensor], Tensor],
    eps_fd: float = 1e-3,
) -> Tensor:
    """Lagrangian Self-Distillation (LSD / Teacher-LD) loss in reverse-sigma:
        ||v_theta(x, sigma, tau) - sg(u_teacher(X_{sigma, tau}(x), tau) - (tau - sigma) * d_tau v_theta)||^2.
    """
    v_pred = v_fn(x_sigma, sigma, tau)
    with torch.no_grad():
        x_tau = flow_map_jump(x_sigma, v_pred, sigma.view(-1, 1, 1, 1), tau.view(-1, 1, 1, 1))
        u_tau = u_teacher_fn(x_tau, tau)
        tau_p = (tau + eps_fd).clamp(0.0, 1.0)
        tau_m = (tau - eps_fd).clamp(0.0, 1.0)
        denom = (tau_p - tau_m).clamp(min=1e-6).view(-1, 1, 1, 1)
        dv_dtau = (v_fn(x_sigma, sigma, tau_p) - v_fn(x_sigma, sigma, tau_m)) / denom
        dt_view = (tau - sigma).view(-1, 1, 1, 1)
        target = u_tau - dt_view * dv_dtau
    return F.mse_loss(v_pred.float(), target.detach().float())


def fmrg_guidance_update(
    x: Tensor,
    sigma: float,
    sigma_next: float,
    flow_map_to_clean: Callable[[Tensor], Tensor],
    reward_fn: Callable[[Tensor], Tensor],
    *,
    mode: str = "euclidean",
    eta: float = 0.7,
    n_opt: int = 1,
    v_ref_norm: Optional[Tensor] = None,
    max_grad_norm: float = 10.0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Executes one FMRG inner optimization loop (Alg. 5 FMRG-J or Alg. 6 FMRG-E) in reverse-sigma.

    Args:
        x: Current latent state x_{sigma_next} after flow map step.
        sigma: Previous noise level sigma_k.
        sigma_next: Current noise level sigma_{k+1} < sigma_k.
        flow_map_to_clean: Maps x -> X_{sigma_next, 0}(x) (clean endpoint prediction).
        reward_fn: Differentiable scalar reward r(x_0) to MAXIMIZE.
        mode: "euclidean" (FMRG-E, no backprop through flow map) or "jacobian" (FMRG-J).
        eta: Single tuned guidance strength constant.
        n_opt: Number of inner gradient ascent steps per outer step.
        v_ref_norm: Reference velocity norm ||v_{sigma, sigma_next}|| for FMRG-J normalization.
    """
    delta_sigma = max(1e-6, float(sigma - sigma_next))
    cur = x.detach().clone()
    last_reward = 0.0
    n_inner = max(1, int(n_opt))

    for _ in range(n_inner):
        if mode == "jacobian":
            with torch.enable_grad():
                x_req = cur.float().detach().requires_grad_(True)
                x_hat_0 = flow_map_to_clean(x_req)
                rew = reward_fn(x_hat_0)
                last_reward = float(rew.detach().mean().item())
                grad = torch.autograd.grad(rew.sum(), x_req)[0]
            g_norm = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
            v_norm = (
                v_ref_norm.float().reshape(-1, 1)
                if v_ref_norm is not None
                else torch.ones_like(g_norm)
            )
            u_tilde = (grad / g_norm.view(-1, *([1] * (grad.ndim - 1)))) * v_norm.view(-1, *([1] * (grad.ndim - 1)))
            cur = cur + (delta_sigma / float(n_inner)) * float(eta) * u_tilde.to(cur.dtype)
        elif mode == "euclidean":
            with torch.no_grad():
                x_hat_0_det = flow_map_to_clean(cur.float())
            with torch.enable_grad():
                x0_req = x_hat_0_det.detach().requires_grad_(True)
                rew = reward_fn(x0_req)
                last_reward = float(rew.detach().mean().item())
                grad = torch.autograd.grad(rew.sum(), x0_req)[0]
            if max_grad_norm > 0:
                gn = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
                clip = torch.clamp(max_grad_norm / gn, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
                grad = grad * clip
            # App. E.2 reverse-sigma schedule: lambda_sigma = eta * (1 - sigma) * sigma_next
            lambda_sigma = float(eta) * max(0.0, 1.0 - float(sigma)) * max(0.0, float(sigma_next))
            cur = cur + (delta_sigma / float(n_inner)) * lambda_sigma * grad.to(cur.dtype)
        else:
            raise ValueError(f"Unknown FMRG mode: {mode!r}. Expected 'euclidean' or 'jacobian'.")

    return cur, {"reward": last_reward}


class FMRGSteeringModel(UnifiedFlowMatchingSteeringInterface):
    """Inference-time FMRG-E / FMRG-J reward guidance controller on SD3.5 Flow Map."""

    def __init__(
        self,
        mode: str = "euclidean",
        eta: float = 0.7,
        sigma_stop: float = 0.75,
        n_opt: int = 1,
        reward_name: str = "pickscore",
        max_grad_norm: float = 10.0,
    ) -> None:
        super().__init__()
        self.mode = str(mode)
        self.eta = float(eta)
        self.sigma_stop = float(sigma_stop)
        self.n_opt = max(1, int(n_opt))
        self.reward_name = str(reward_name)
        self.max_grad_norm = float(max_grad_norm)
        self._reward_fn: Optional[Any] = None

    def _ensure_reward(self, device: torch.device) -> Any:
        if self._reward_fn is None:
            self._reward_fn = create_reward_function(self.reward_name, device=device, dtype=torch.float32)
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
        """Applies FMRG guidance during sigma >= sigma_stop (early stopping per Sec. 2.6)."""
        steering_scale = float(kwargs.get("steering_scale", 1.0))
        if abs(steering_scale) <= 1e-12 or self._pipe is None:
            return torch.zeros_like(v_base)

        sigma_t = kwargs.get("sigma_t")
        sigma_val = float(sigma_t.mean().item()) if sigma_t is not None else float(t.float().mean().item() / 1000.0)
        # Early stopping (Sec. 2.6): only guide for sigma >= sigma_stop (t <= t_stop)
        if sigma_val < self.sigma_stop:
            return torch.zeros_like(v_base)

        total_steps = max(1, int(kwargs.get("total_steps", 20)))
        abs_dt = 1.0 / float(total_steps)
        sigma_next = max(0.0, sigma_val - abs_dt)
        prompt_text = str(kwargs.get("prompt_text", ""))
        reward_fn = self._ensure_reward(z_t.device)
        vae = getattr(self._pipe, "vae", None)
        if vae is None:
            return torch.zeros_like(v_base)

        def _decode_reward(x0_lat: Tensor) -> Tensor:
            unscaled = unscale_sd35_latents(x0_lat)
            rgb = (vae.decode(unscaled).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            return reward_fn(rgb, [prompt_text] * rgb.shape[0])

        # Clean endpoint prediction X_{sigma, 0}(z_t) = z_t - sigma * v_base
        x_hat_0 = (z_t.float() - sigma_val * v_base.float()).detach()
        with torch.enable_grad():
            x0_req = x_hat_0.requires_grad_(True)
            rew = _decode_reward(x0_req)
            grad = torch.autograd.grad(rew.sum(), x0_req)[0]

        if self.max_grad_norm > 0:
            gn = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
            clip = torch.clamp(self.max_grad_norm / gn, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
            grad = grad * clip

        eff_eta = self.eta * steering_scale
        lambda_sigma = eff_eta * max(0.0, 1.0 - sigma_val) * max(1e-4, sigma_next)
        # State ascent step is +abs_dt * lambda_sigma * grad -> velocity drift delta_v = -lambda_sigma * grad (since dt = -abs_dt < 0)
        return (-lambda_sigma * grad).to(v_base.dtype)


def train_sd35_fmrg(
    output_dir: Union[str, Path],
    *,
    prompts: Optional[Sequence[Union[str, Dict[str, Any]]]] = None,
    batch: Optional[Dict[str, Any]] = None,
    pipe: Optional[Any] = None,
    transformer: Optional[nn.Module] = None,
    vae: Optional[nn.Module] = None,
    model_id: str = DEFAULT_SD35_MODEL_ID,
    steps: int = 100,
    lr: float = 1e-5,
    rank: int = 8,
    alpha: float = 8.0,
    cfg_scale: float = 5.0,
    resolution: int = 512,
    sg_weight: float = 0.5,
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
    """Distills a Flow Map LoRA from SD3.5-Medium using Diagonal + Semigroup/LSD self-distillation."""
    import random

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

    vae_scale_factor = int(getattr(pipe, "vae_scale_factor", 8)) if pipe is not None else 8
    latent_hw = (
        int(batch["latents"].shape[-1])
        if batch is not None and "latents" in batch
        else max(1, int(resolution) // vae_scale_factor)
    )
    in_channels = int(getattr(getattr(transformer, "config", None), "in_channels", 16))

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
        # Sample ordered times 0 <= tau < xi < sigma <= 1 (reverse-sigma)
        ts = torch.sort(torch.rand(3, device=dev, dtype=torch.float32) * 0.94 + 0.03)[0]
        tau, xi, sigma = ts[0:1], ts[1:2], ts[2:3]
        x_sigma = torch.randn((1, in_channels, latent_hw, latent_hw), device=dev, dtype=torch.float32)

        # Evaluate SD3.5 teacher velocity at sigma (diagonal consistency)
        with torch.no_grad(), disable_lora(wrapper):
            u_teacher = wrapper(x_sigma, sigma, ctx)

        # Midpoint time encoding (sigma + tau) / 2 preserves tangent condition at tau = sigma
        def _v_map(x_in: Tensor, s_in: Tensor, t_in: Tensor) -> Tensor:
            t_mid = 0.5 * (s_in + t_in)
            return wrapper(x_in, t_mid, ctx)

        def _x_map(x_in: Tensor, s_in: Tensor, t_in: Tensor) -> Tensor:
            return flow_map_jump(x_in, _v_map(x_in, s_in, t_in), s_in.view(-1, 1, 1, 1), t_in.view(-1, 1, 1, 1))

        v_diag = _v_map(x_sigma, sigma, sigma)
        loss_diag = F.mse_loss(v_diag.float(), u_teacher.float())
        loss_sg = compute_semigroup_distillation_loss(x_sigma, sigma, xi, tau, _x_map)
        loss = loss_diag + float(sg_weight) * loss_sg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite FMRG distillation loss at step {step}")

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
            "lr": lr,
            "rank": rank,
            "alpha": alpha,
            "sg_weight": sg_weight,
        },
    )
    del optimizer, wrapper, transformer, vae, pipe, lora_params
    cleanup_vram()
    return manifest


__all__ = [
    "FMRGSteeringModel",
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "compute_lsd_loss",
    "compute_semigroup_distillation_loss",
    "flow_map_jump",
    "fmrg_guidance_update",
    "train_sd35_fmrg",
]
