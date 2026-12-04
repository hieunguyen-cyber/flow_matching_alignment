"""Baseline: On the Guidance of Flow Matching (OGFM).

Reference:
    Ruiqi Feng, Chenglei Yu, Wenhao Deng, Peiyan Hu, Tailin Wu.
    "On the Guidance of Flow Matching."
    ICML 2025 / PMLR 267 / arXiv:2502.02150 (`papers/on_guidance_flow_matching_icml2025.pdf`).

Formulation (Theorem 3.1, Proposition 3.4, Eqs. 5-9 adapted to SD3.5 reverse-sigma RF):
    Under x_sigma = (1 - sigma) * x_0 + sigma * eps, u_theta ~ eps - x_0, x_hat_0 = x_sigma - sigma * u_theta,
    target p'(x_0) propto p(x_0) * exp(-J(x_0)) with J(x_0) = -beta * R(x_0):
    1. Covariance-Weighted Isotropic Guidance g^{cov-A} (Sec. 3.3, Eq. 6, zero backprop through u_theta):
           u_guided = u_theta - lambda_sigma^{cov-A} * grad_{x_hat_0} R(x_hat_0)
    2. Exact Gaussian-Prior Jacobian Trick g^{cov-G} (Prop. 3.4, Eq. 7, WITH backprop through u_theta):
           Sigma_{0|sigma} = (sigma^2 / (1 - sigma)) * (d x_hat_0 / d x_sigma)
           u_guided = u_theta - beta * (sigma / max(1 - sigma, eps)) * grad_{x_sigma} R(x_hat_0)
    3. Derivative-Free Local Gaussian Posterior MC g^{sim-MC} (Sec. 3.4, Eq. 8):
           x_0^(i) = x_hat_0 + r_sigma * eps_i,   w_i = softmax_i(beta * R(x_0^(i)))
           u_guided = u_theta - lambda_sigma * (r_sigma / sigma) * sum_i (w_i - 1/N) * eps_i
    4. Linear Inverse Problem Guidance g^{sim-inv-A} (Sec. 3.4, Eq. 9, sign-corrected per App. A.13):
           u_guided = u_theta - lambda_sigma * ((sigma_y^2 / r_sigma^2) I + H^T H)^{-1} H^T (y - H x_hat_0).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from experiment.core.latents import unscale_sd35_latents
from experiment.core.rewards import create_reward_function
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "ogfm"
REQUIRES_TRAINING = False


def ogfm_schedule_weight(sigma: float, schedule: str = "cosine", base_scale: float = 1.0) -> float:
    """Computes decaying guidance schedule lambda_sigma as sigma -> 0 (App. B.2)."""
    s = max(0.0, min(1.0, float(sigma)))
    if schedule == "constant":
        return float(base_scale)
    if schedule == "linear":
        return float(base_scale) * s
    if schedule == "cosine":
        return float(base_scale) * 0.5 * (1.0 - math.cos(math.pi * s))
    if schedule == "quadratic":
        return float(base_scale) * (s * s)
    raise ValueError(f"Unknown OGFM schedule: {schedule!r}")


def ogfm_cov_a_drift(
    x_sigma: Tensor,
    u_detached: Tensor,
    sigma: float,
    reward_fn: Callable[[Tensor], Tensor],
    *,
    lam_sigma: float = 1.0,
    max_grad_norm: float = 10.0,
) -> Tensor:
    """OGFM g^{cov-A} (Eq. 6): isotropic covariance guidance without backprop through u_theta.

    Returns reverse-sigma velocity drift delta_u = -lam_sigma * grad_{x_hat_0} R(x_hat_0).
    """
    x_hat_0 = (x_sigma.float() - float(sigma) * u_detached.detach().float()).detach()
    with torch.enable_grad():
        x0_req = x_hat_0.requires_grad_(True)
        rew = reward_fn(x0_req)
        grad = torch.autograd.grad(rew.sum(), x0_req)[0]
    if max_grad_norm > 0:
        gn = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
        clip = torch.clamp(max_grad_norm / gn, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
        grad = grad * clip
    return (-float(lam_sigma) * grad).to(u_detached.dtype)


def ogfm_cov_g_drift(
    x_sigma: Tensor,
    u_fn: Callable[[Tensor], Tensor],
    sigma: float,
    reward_fn: Callable[[Tensor], Tensor],
    *,
    beta: float = 1.0,
    eps_denom: float = 0.05,
    max_grad_norm: float = 10.0,
) -> Tensor:
    """OGFM g^{cov-G} (Prop. 3.4, Eq. 7): exact Gaussian-prior Jacobian trick WITH backprop through u_theta.

    Returns reverse-sigma velocity drift delta_u = -beta * (sigma / max(1 - sigma, eps)) * grad_{x_sigma} R(x_hat_0).
    """
    with torch.enable_grad():
        x_req = x_sigma.float().detach().requires_grad_(True)
        u_val = u_fn(x_req).float()
        x_hat_0 = x_req - float(sigma) * u_val
        rew = reward_fn(x_hat_0)
        grad = torch.autograd.grad(rew.sum(), x_req)[0]
    if max_grad_norm > 0:
        gn = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
        clip = torch.clamp(max_grad_norm / gn, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
        grad = grad * clip
    lam_g = float(beta) * float(sigma) / max(1.0 - float(sigma), float(eps_denom))
    return (-lam_g * grad).to(x_sigma.dtype)


def ogfm_sim_mc_drift(
    x_sigma: Tensor,
    u_detached: Tensor,
    sigma: float,
    reward_fn: Callable[[Tensor], Tensor],
    *,
    num_samples: int = 4,
    r_sigma: float = 0.2,
    beta: float = 1.0,
    lam_sigma: float = 1.0,
) -> Tensor:
    """OGFM g^{sim-MC} (Sec. 3.4, Eq. 8): derivative-free local Gaussian posterior MC guidance.

    Returns reverse-sigma velocity drift delta_u = -lam_sigma * (r_sigma / sigma) * sum_i (w_i - 1/N) * eps_i.
    """
    n_mc = max(2, int(num_samples))
    s_safe = max(float(sigma), 1e-4)
    with torch.no_grad():
        x_hat_0 = x_sigma.float() - s_safe * u_detached.detach().float()
        eps = torch.randn((n_mc, *x_hat_0.shape[1:]), device=x_sigma.device, dtype=torch.float32)
        candidates = x_hat_0.expand_as(eps) + float(r_sigma) * eps
        rewards = reward_fn(candidates).float().reshape(n_mc)
        weights = F.softmax(float(beta) * rewards, dim=0)
        centered_w = (weights - 1.0 / float(n_mc)).view(n_mc, *([1] * (eps.ndim - 1)))
        direction = (centered_w * eps).sum(dim=0, keepdim=True)
        delta_u = -float(lam_sigma) * (float(r_sigma) / s_safe) * direction
    return delta_u.to(u_detached.dtype)


class OGFMSteeringModel(UnifiedFlowMatchingSteeringInterface):
    """Training-free OGFM guidance controller (supports 'cov_a', 'sim_mc', 'cov_g') for SD3.5."""

    def __init__(
        self,
        variant: str = "cov_a",
        schedule: str = "cosine",
        base_scale: float = 1.0,
        beta: float = 1.0,
        num_mc: int = 4,
        r_sigma: float = 0.2,
        reward_name: str = "pickscore",
        max_grad_norm: float = 10.0,
    ) -> None:
        super().__init__()
        self.variant = str(variant)
        self.schedule = str(schedule)
        self.base_scale = float(base_scale)
        self.beta = float(beta)
        self.num_mc = max(2, int(num_mc))
        self.r_sigma = float(r_sigma)
        self.reward_name = str(reward_name)
        self.max_grad_norm = float(max_grad_norm)
        self._reward_fn: Optional[Any] = None

    def _ensure_reward(self, device: torch.device) -> Any:
        if self._reward_fn is None:
            dtype = torch.float16 if self.variant == "sim_mc" else torch.float32
            self._reward_fn = create_reward_function(self.reward_name, device=device, dtype=dtype)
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
        """Applies OGFM covariance-weighted or local-MC guidance velocity drift in reverse-sigma."""
        steering_scale = float(kwargs.get("steering_scale", 1.0))
        if abs(steering_scale) <= 1e-12 or self._pipe is None:
            return torch.zeros_like(v_base)

        sigma_t = kwargs.get("sigma_t")
        sigma_val = float(sigma_t.mean().item()) if sigma_t is not None else float(t.float().mean().item() / 1000.0)
        if sigma_val <= 1e-4:
            return torch.zeros_like(v_base)

        vae = getattr(self._pipe, "vae", None)
        if vae is None:
            return torch.zeros_like(v_base)
        reward_fn = self._ensure_reward(z_t.device)
        prompt_text = str(kwargs.get("prompt_text", ""))
        lam_sigma = ogfm_schedule_weight(sigma_val, self.schedule, self.base_scale * steering_scale)

        def _reward_batch(x0_lat: Tensor) -> Tensor:
            if x0_lat.shape[0] == 1:
                unscaled = unscale_sd35_latents(x0_lat)
                rgb = (vae.decode(unscaled).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                return reward_fn(rgb, [prompt_text])
            scores = []
            for i in range(x0_lat.shape[0]):
                unscaled = unscale_sd35_latents(x0_lat[i : i + 1])
                rgb = (vae.decode(unscaled).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                scores.append(reward_fn(rgb, [prompt_text]).reshape(1))
            return torch.cat(scores, dim=0)

        if self.variant == "sim_mc":
            return ogfm_sim_mc_drift(
                x_sigma=z_t,
                u_detached=v_base,
                sigma=sigma_val,
                reward_fn=_reward_batch,
                num_samples=self.num_mc,
                r_sigma=self.r_sigma,
                beta=self.beta,
                lam_sigma=lam_sigma,
            )
        return ogfm_cov_a_drift(
            x_sigma=z_t,
            u_detached=v_base,
            sigma=sigma_val,
            reward_fn=_reward_batch,
            lam_sigma=lam_sigma,
            max_grad_norm=self.max_grad_norm,
        )


__all__ = [
    "METHOD_NAME",
    "OGFMSteeringModel",
    "REQUIRES_TRAINING",
    "ogfm_cov_a_drift",
    "ogfm_cov_g_drift",
    "ogfm_schedule_weight",
    "ogfm_sim_mc_drift",
]
