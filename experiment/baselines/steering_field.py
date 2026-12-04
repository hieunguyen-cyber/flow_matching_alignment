"""Baseline: Steering Fields (Adaptive Per-Step Vector Fields for Flow Models).

Reference:
    Simone Facchiano, Jan Eric Lenssen, Bernt Schiele, Wolfgang Stammer, Fabio Galasso, Jonas Fischer.
    "Steering Fields: Adaptive Vector Fields for Safe Image Generation and Beyond."
    arXiv:2609.39573 (2026) (`papers/steering_fields_arxiv2026.pdf`).

Formulation (Eqs. 3-8):
    At each ODE integration step on the live noisy latent (z_t, sigma_t), minimize:
        L(v) = ||v - v_src||^2 + mu * ||v - v_tar||^2 - lam * ||v - v_away||^2
    subject to strict convexity 1 + mu - lam > 0 (mu >= 0, lam >= 0).
    Closed-form minimizer (Eq. 4-5):
        v* = (v_src + mu * v_tar - lam * v_away) / (1 + mu - lam)
           = v_src + alpha * (v_tar - v_src) - beta * (v_away - v_src)
    with alpha = mu / (1 + mu - lam), beta = lam / (1 + mu - lam).
    When lam = 0 (pure attraction, Eq. 6-7):
        v* = (1 - alpha) * v_src + alpha * v_tar,  alpha = mu / (1 + mu).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "steering_field"
REQUIRES_TRAINING = False

DEFAULT_TARGET_CONCEPT = "masterpiece, high aesthetic quality, sharp focus, rich lighting, highly detailed"
DEFAULT_AWAY_CONCEPT = "low quality, blurry, distorted, ugly, artifacts, poorly drawn, watermark"


def compute_steering_field_coefficients(mu: float, lam: float) -> Tuple[float, float]:
    """Computes exact Steering Fields Eq. (5) coefficients (alpha, beta) with convexity validation."""
    mu_f = float(mu)
    lam_f = float(lam)
    if not (math.isfinite(mu_f) and math.isfinite(lam_f)):
        raise ValueError("mu and lam must be finite")
    if mu_f < 0.0 or lam_f < 0.0:
        raise ValueError("Steering Fields requires mu >= 0 and lam >= 0")
    denom = 1.0 + mu_f - lam_f
    if denom <= 1e-8:
        raise ValueError(f"Convexity condition violated: 1 + mu - lam = {denom} <= 0")
    return mu_f / denom, lam_f / denom


def compute_steering_field_velocity(
    v_src: Tensor,
    v_tar: Tensor,
    v_away: Optional[Tensor] = None,
    *,
    mu: float = 0.5,
    lam: float = 0.25,
) -> Tuple[Tensor, Dict[str, float]]:
    """Computes exact Steering Fields steered velocity v* (Eqs. 4-7) and drift delta_v = v* - v_src."""
    eff_lam = float(lam) if v_away is not None else 0.0
    alpha, beta = compute_steering_field_coefficients(mu, eff_lam)
    drift = alpha * (v_tar - v_src)
    if v_away is not None and beta > 0.0:
        drift = drift - beta * (v_away - v_src)
    v_star = v_src + drift
    return v_star, {"alpha": alpha, "beta": beta, "mu": float(mu), "lam": eff_lam}


class SteeringFieldsModel(UnifiedFlowMatchingSteeringInterface):
    """Inference-only adaptive Steering Fields controller for SD3.5-Medium."""

    def __init__(
        self,
        mu: float = 0.5,
        lam: float = 0.25,
        target_concept: str = DEFAULT_TARGET_CONCEPT,
        away_concept: Optional[str] = DEFAULT_AWAY_CONCEPT,
    ) -> None:
        super().__init__()
        compute_steering_field_coefficients(mu, lam if away_concept is not None else 0.0)
        self.mu = float(mu)
        self.lam = float(lam)
        self.target_concept = str(target_concept)
        self.away_concept = str(away_concept) if away_concept is not None else None
        self._concept_cache: Dict[str, Tuple[Tensor, Tensor]] = {}

    def _encode_concept(self, prompt_text: str, device: torch.device, dtype: torch.dtype) -> Optional[Tuple[Tensor, Tensor]]:
        if prompt_text in self._concept_cache:
            e, p = self._concept_cache[prompt_text]
            return e.to(device=device, dtype=dtype), p.to(device=device, dtype=dtype)
        if self._pipe is None:
            return None
        try:
            with torch.no_grad():
                pe, ne, pp, npool = self._pipe.encode_prompt(
                    prompt=[prompt_text],
                    prompt_2=[prompt_text],
                    prompt_3=[prompt_text],
                    device=device,
                    do_classifier_free_guidance=True,
                )
            ctx = torch.cat([ne, pe]).detach()
            pooled = torch.cat([npool, pp]).detach()
            self._concept_cache[prompt_text] = (ctx.cpu(), pooled.cpu())
            return ctx.to(device=device, dtype=dtype), pooled.to(device=device, dtype=dtype)
        except Exception:
            return None

    def _predict_concept_velocity(
        self,
        z_t: Tensor,
        t: Tensor,
        ctx: Tensor,
        pooled: Tensor,
        cfg_scale: float,
    ) -> Tensor:
        denoiser = self._transformer or self._denoiser
        if denoiser is None:
            raise RuntimeError("SteeringFieldsModel requires prepare_pipeline(pipe) before sampling")
        model_dtype = next(denoiser.parameters()).dtype
        latent_input = torch.cat([z_t, z_t]).to(model_dtype)
        if self._pipe is not None and hasattr(self._pipe.scheduler, "scale_model_input"):
            latent_input = self._pipe.scheduler.scale_model_input(latent_input, t)
        pred = denoiser(
            hidden_states=latent_input,
            timestep=t.expand(latent_input.shape[0]),
            encoder_hidden_states=ctx.to(model_dtype),
            pooled_projections=pooled.to(model_dtype),
            return_dict=False,
        )[0]
        uncond, cond = pred.chunk(2)
        return (uncond + float(cfg_scale) * (cond - uncond)).to(z_t.dtype)

    def compute_steering_drift(
        self,
        z_t: Tensor,
        t: Tensor,
        prompt_embeds: Tensor,
        v_base: Tensor,
        **kwargs: Any,
    ) -> Tensor:
        """Evaluates adaptive Steering Fields (Eq. 5) at current (z_t, t) and returns delta_v = v* - v_src."""
        steering_scale = float(kwargs.get("steering_scale", 1.0))
        if abs(steering_scale) <= 1e-12:
            return torch.zeros_like(v_base)

        cfg_scale = float(kwargs.get("cfg_scale", 5.0))
        eff_mu = max(0.0, self.mu * steering_scale)
        eff_lam = max(0.0, self.lam * steering_scale) if self.away_concept is not None else 0.0
        # Guarantee strict convexity 1 + mu - lam > 0 even for large steering_scale
        if 1.0 + eff_mu - eff_lam <= 0.05:
            eff_lam = max(0.0, 1.0 + eff_mu - 0.05)

        tar_cond = self._encode_concept(self.target_concept, z_t.device, v_base.dtype)
        if tar_cond is None:
            return torch.zeros_like(v_base)
        with torch.no_grad():
            v_tar = self._predict_concept_velocity(z_t, t, tar_cond[0], tar_cond[1], cfg_scale)
            v_away: Optional[Tensor] = None
            if self.away_concept is not None and eff_lam > 0.0:
                away_cond = self._encode_concept(self.away_concept, z_t.device, v_base.dtype)
                if away_cond is not None:
                    v_away = self._predict_concept_velocity(z_t, t, away_cond[0], away_cond[1], cfg_scale)
            v_star, _ = compute_steering_field_velocity(v_base, v_tar, v_away, mu=eff_mu, lam=eff_lam)
        return (v_star - v_base).to(v_base.dtype)


__all__ = [
    "DEFAULT_AWAY_CONCEPT",
    "DEFAULT_TARGET_CONCEPT",
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "SteeringFieldsModel",
    "compute_steering_field_coefficients",
    "compute_steering_field_velocity",
]
