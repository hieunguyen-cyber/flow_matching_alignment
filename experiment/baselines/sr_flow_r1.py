"""Baseline 06: SR-Flow R1 (Training-free test-time Steer-Reward Flow guidance)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn

from experiment.core.rewards import create_reward_function
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "sr_flow_r1"
REQUIRES_TRAINING = False


def hyperbolic_radial_bound(
    raw: torch.Tensor,
    kappa: float = 1.5,
    mode: str = "global",
) -> torch.Tensor:
    """Hyperbolic radial bounding operator: bound(u, kappa) = u * tanh(||u||/kappa) / (||u||/kappa)."""
    if kappa <= 0:
        raise ValueError(f"kappa must be strictly positive, got {kappa}")
    raw_dtype = raw.dtype
    raw_fp = raw.float()
    if mode == "global":
        norm = (raw_fp.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-8).sqrt()
    elif mode == "local":
        norm = (raw_fp.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
    else:
        raise ValueError(f"Unknown radial bound mode: {mode}")
    ratio = (norm / kappa).clamp(min=1e-7)
    scale = torch.tanh(ratio) / ratio
    return (raw_fp * scale).to(raw_dtype)


def sr_temporal_schedule(
    u_t: Union[float, torch.Tensor],
    schedule_name: str = "early_cosine",
    tau_low: float = 0.25,
    tau_high: float = 0.9,
) -> float:
    """Early Stopping Theorem temporal envelope (P-R1.2)."""
    t_val = float(u_t.item()) if isinstance(u_t, torch.Tensor) else float(u_t)
    if t_val < tau_low or t_val > tau_high:
        return 0.0
    progress = (t_val - tau_low) / max(tau_high - tau_low, 1e-6)
    name = schedule_name.strip().lower()
    if name in ("early_cosine", "bell", "sin", "cosine", "late"):
        return float(0.5 * (1.0 - math.cos(2.0 * math.pi * progress)))
    if name == "flat":
        return 1.0
    return float(0.5 * (1.0 - math.cos(2.0 * math.pi * progress)))


def compute_normalized_tau(
    sigma_t: Optional[Union[float, torch.Tensor]],
    t: Union[float, torch.Tensor],
    alpha_bar: Optional[torch.Tensor] = None,
) -> float:
    """Maps scheduler timestep t to normalized linear progress u_t = t / 1000 in [0, 1]."""
    if t is not None:
        t_val = float(t.reshape(-1)[0].item()) if isinstance(t, torch.Tensor) else float(t)
        if t_val > 1.0:
            return float(max(0.0, min(1.0, t_val / 1000.0)))
        return float(max(0.0, min(1.0, t_val)))
    if sigma_t is not None:
        s = float(sigma_t.reshape(-1)[0].item()) if isinstance(sigma_t, torch.Tensor) else float(sigma_t)
        return float(max(0.0, min(1.0, s)))
    return 0.5


def compute_clean_lookahead(
    z_t: torch.Tensor,
    pred_base: torch.Tensor,
    sigma_t: Optional[Union[float, torch.Tensor]] = None,
    alpha_bar: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Computes differentiable clean latent estimate z_0_hat."""
    if alpha_bar is not None:
        ab = alpha_bar.to(device=z_t.device, dtype=torch.float32).view(-1, 1, 1, 1)
        sqrt_ab = ab.clamp(min=0.0001).sqrt()
        sqrt_one_minus_ab = (1.0 - ab).clamp(min=0.0).sqrt()
        z0_hat = (z_t.float() - sqrt_one_minus_ab * pred_base.float()) / sqrt_ab
        return z0_hat.to(z_t.dtype)
    if sigma_t is None:
        sigma = torch.tensor(0.5, device=z_t.device, dtype=torch.float32).view(1, 1, 1, 1)
    elif isinstance(sigma_t, torch.Tensor):
        sigma = sigma_t.to(device=z_t.device, dtype=torch.float32).view(-1, 1, 1, 1)
    else:
        sigma = torch.tensor(float(sigma_t), device=z_t.device, dtype=torch.float32).view(1, 1, 1, 1)
    return (z_t.float() - sigma * pred_base.float()).to(z_t.dtype)


class SRFlowRegime1Model(UnifiedFlowMatchingSteeringInterface):
    """Regime 1: Improved Training-Free Test-Time Steer-Reward Flow (SR-Flow R1 v2)."""

    requires_grad_in_sampling: bool = True

    def __init__(
        self,
        sr_mode: str = "tangent_lookahead",
        reward_type: str = "pickscore",
        kappa_rel: float = 0.35,
        gamma: float = 0.0001,
        tau_low: float = 0.25,
        tau_high: float = 0.9,
        aesthetic_weights_path: Optional[Union[str, Path]] = None,
        w_aesthetic: float = 0.5,
        w_clip: float = 0.5,
        reward_fn: Optional[nn.Module] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.sr_mode = sr_mode.strip().lower()
        if self.sr_mode not in ("exact_vjp", "tangent_lookahead"):
            raise ValueError(
                f"Unknown sr_mode '{sr_mode}'. Expected 'exact_vjp' or 'tangent_lookahead'."
            )
        self.kappa_rel = float(kappa_rel)
        self.gamma = float(gamma)
        self.tau_low = float(tau_low)
        self.tau_high = float(tau_high)
        if reward_fn is not None:
            self.reward_fn = reward_fn
        else:
            self.reward_fn = create_reward_function(
                reward_type=reward_type,
                aesthetic_weights_path=aesthetic_weights_path,
                w_aesthetic=w_aesthetic,
                w_clip=w_clip,
            )

    def prepare_pipeline(
        self,
        pipe: Any,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().prepare_pipeline(pipe, device=device)
        dev = self._device
        if hasattr(self.reward_fn, "load") and not getattr(self.reward_fn, "is_loaded", False):
            if hasattr(pipe, "vae") and (hasattr(pipe, "unet") or hasattr(pipe, "transformer")):
                self.reward_fn.load(device=dev)
        vae = getattr(pipe, "vae", None)
        if vae is not None and hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
        if self.sr_mode == "exact_vjp":
            unet = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
            if unet is not None and hasattr(unet, "enable_gradient_checkpointing"):
                unet.enable_gradient_checkpointing()

    def _decode_latent_to_01(self, z0_hat: torch.Tensor) -> torch.Tensor:
        vae = getattr(self._pipe, "vae", None)
        if vae is None:
            raise RuntimeError("SRFlowRegime1Model requires pipe.vae for differentiable decoding.")
        vae_scale = getattr(vae.config, "scaling_factor", 0.18215) or 0.18215
        shift = getattr(vae.config, "shift_factor", 0.0) or 0.0
        vae_dtype = next(vae.parameters()).dtype
        decoded = vae.decode((z0_hat / vae_scale + shift).to(vae_dtype), return_dict=False)[0]
        img = decoded.float() / 2.0 + 0.5
        return img + (img.clamp(0.0, 1.0) - img).detach()

    def _forward_denoiser_with_grad(
        self,
        z_in: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        cfg_scale: float,
        pooled: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        denoiser = getattr(self._pipe, "unet", None) or getattr(self._pipe, "transformer", None)
        if denoiser is None:
            raise RuntimeError("No denoiser attached to pipeline for Exact VJP.")
        model_dtype = next(denoiser.parameters()).dtype
        z_scaled = z_in.to(model_dtype)
        latent_input = torch.cat([z_scaled, z_scaled], dim=0)
        if hasattr(self._pipe, "scheduler") and hasattr(self._pipe.scheduler, "scale_model_input"):
            latent_input = self._pipe.scheduler.scale_model_input(latent_input, t)
        is_unet = hasattr(denoiser, "config") and denoiser.__class__.__name__ == "UNet2DConditionModel"
        if is_unet:
            pred = denoiser(latent_input, t, encoder_hidden_states=context.to(model_dtype), return_dict=False)[0]
        else:
            if pooled is None:
                raise ValueError("SD3 exact VJP requires pooled_projections")
            pred = denoiser(
                hidden_states=latent_input,
                timestep=t.expand(latent_input.shape[0]),
                encoder_hidden_states=context.to(model_dtype),
                pooled_projections=pooled.to(model_dtype),
                return_dict=False,
            )[0]
        uncond, cond = pred.chunk(2)
        return uncond + float(cfg_scale) * (cond - uncond)

    def compute_reward_gradient(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        v_base: torch.Tensor,
        sigma_t: Optional[Union[float, torch.Tensor]] = None,
        alpha_bar: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        pooled: Optional[torch.Tensor] = None,
        prompt_text: Optional[str] = None,
        cfg_scale: float = 7.5,
    ) -> torch.Tensor:
        if not getattr(self.reward_fn, "is_loaded", False):
            raise RuntimeError("SR-R1 reward model is not loaded")
        if getattr(self._pipe, "vae", None) is None:
            raise RuntimeError("SR-R1 requires a loaded VAE")
        with torch.enable_grad():
            if self.sr_mode == "exact_vjp" and context is not None:
                z_in = z_t.detach().clone().requires_grad_(True)
                pred_v = self._forward_denoiser_with_grad(
                    z_in=z_in, t=t, context=context, cfg_scale=cfg_scale, pooled=pooled
                )
                z0_hat = compute_clean_lookahead(z_in, pred_v, sigma_t=sigma_t, alpha_bar=alpha_bar)
                img_01 = self._decode_latent_to_01(z0_hat)
                reward_val = self.reward_fn(img_01, prompt_text=prompt_text).sum()
                grad_z = torch.autograd.grad(reward_val, z_in, retain_graph=False)[0]
            else:
                z0_hat = compute_clean_lookahead(
                    z_t.detach(), v_base.detach(), sigma_t=sigma_t, alpha_bar=alpha_bar
                )
                z0_in = z0_hat.clone().requires_grad_(True)
                img_01 = self._decode_latent_to_01(z0_in)
                reward_val = self.reward_fn(img_01, prompt_text=prompt_text).sum()
                grad_z = torch.autograd.grad(reward_val, z0_in, retain_graph=False)[0]
        if grad_z.shape != z_t.shape or not torch.isfinite(grad_z).all():
            raise FloatingPointError("SR-R1 returned a malformed/non-finite reward gradient")
        return grad_z.detach()

    def compute_steering_drift(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        v_base: torch.Tensor,
        sigma_t: Optional[Union[float, torch.Tensor]] = None,
        steering_scale: float = 0.5,
        schedule_name: str = "early_cosine",
        alpha_bar: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        pooled: Optional[torch.Tensor] = None,
        prompt_text: Optional[str] = None,
        cfg_scale: float = 7.5,
        **kwargs: Any,
    ) -> torch.Tensor:
        """P-R1.1: Scale-before-bound with ||v_base||_RMS restoration and soft floor gamma."""
        if abs(float(steering_scale)) <= 1e-8:
            return torch.zeros_like(v_base)
        u_t = compute_normalized_tau(sigma_t=sigma_t, t=t, alpha_bar=alpha_bar)
        omega = sr_temporal_schedule(
            u_t, schedule_name=schedule_name, tau_low=self.tau_low, tau_high=self.tau_high
        )
        if omega <= 1e-8:
            return torch.zeros_like(v_base)
        grad_z = self.compute_reward_gradient(
            z_t=z_t,
            t=t,
            v_base=v_base,
            sigma_t=sigma_t,
            alpha_bar=alpha_bar,
            context=context,
            pooled=pooled,
            prompt_text=prompt_text,
            cfg_scale=cfg_scale,
        )
        grad_fp = grad_z.float()
        v_rms = (v_base.float().square().mean(dim=(1, 2, 3), keepdim=True) + 1e-8).sqrt()
        g_rms = (grad_fp.square().mean(dim=(1, 2, 3), keepdim=True) + self.gamma**2).sqrt()
        g_tilde = grad_fp / g_rms * v_rms
        delta_v_raw = float(steering_scale) * omega * g_tilde
        kappa_eff = float(max(self.kappa_rel * float(v_rms.mean().item()), 1e-6))
        delta_v = -hyperbolic_radial_bound(delta_v_raw, kappa=kappa_eff, mode="global")
        return delta_v.to(device=v_base.device, dtype=v_base.dtype)
