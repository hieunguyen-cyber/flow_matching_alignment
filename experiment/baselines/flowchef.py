"""Baseline: FlowChef (Steering Rectified Flow Models in the Vector Field).

Reference:
    Maitreya Patel, Song Wen, Dimitris N. Metaxas, Yezhou Yang.
    "Steering Rectified Flow Models in the Vector Field for Controlled Image Generation."
    arXiv:2412.00100 (2024) (`papers/2412.00100_FlowChef.pdf`).

Formulation (Theorem 4.3, Lemma 4.2, Algorithm 1 adapted to SD3.5 reverse-sigma RF):
    Under x_sigma = (1 - sigma) * x_0 + sigma * eps and u_theta(x_sigma, sigma) ~ eps - x_0:
    1. Evaluate u = u_theta(x_sigma, sigma) under torch.no_grad() (detached; NO backprop
       through the MMDiT ODE solver — FlowChef's gradient-skipping principle).
    2. For n = 1..N inner steps (default N = 1):
           x_hat_0 = x_sigma - sigma * u   (exact 1-step clean estimate)
           L(x_hat_0) = -R(D(x_hat_0))     (negative reward / cost function)
           x_sigma <- x_sigma - s' * grad_{x_sigma} L(x_hat_0)
                    = x_sigma + s' * grad_{x_hat_0} R(D(x_hat_0))
    3. Reuse the SAME detached velocity u for the Euler ODE step:
           x_{sigma_next} = x_sigma + (sigma_next - sigma) * u.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch import Tensor

from experiment.core.latents import unscale_sd35_latents
from experiment.core.rewards import create_reward_function
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "flowchef"
REQUIRES_TRAINING = False


def flowchef_step(
    x_sigma: Tensor,
    u_detached: Tensor,
    sigma: float,
    sigma_next: float,
    loss_fn: Callable[[Tensor], Tensor],
    *,
    step_size: float = 0.05,
    inner_steps: int = 1,
    max_grad_norm: float = 10.0,
) -> Tuple[Tensor, Dict[str, float]]:
    """Executes one exact FlowChef Algorithm 1 gradient-skipping step in reverse-sigma.

    Args:
        x_sigma: Current noisy latent state.
        u_detached: Velocity u_theta(x_sigma, sigma) computed without gradient tracking.
        sigma: Current noise level sigma_k in (0, 1].
        sigma_next: Next noise level sigma_{k+1} < sigma_k.
        loss_fn: Differentiable cost L(x_hat_0) to MINIMIZE (for reward R, pass -R).
        step_size: Guidance step size s'.
        inner_steps: Number of inner gradient-skipping updates N (default 1).
    """
    u_det = u_detached.detach()
    cur = x_sigma.detach().float().clone()
    last_loss = 0.0
    for _ in range(max(1, int(inner_steps))):
        with torch.enable_grad():
            x_req = cur.detach().requires_grad_(True)
            x_hat_0 = x_req - float(sigma) * u_det.float()
            loss = loss_fn(x_hat_0)
            last_loss = float(loss.detach().mean().item())
            grad = torch.autograd.grad(loss.sum(), x_req)[0]
        if max_grad_norm > 0:
            gn = grad.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)
            clip = torch.clamp(max_grad_norm / gn, max=1.0).view(-1, *([1] * (grad.ndim - 1)))
            grad = grad * clip
        cur = cur - float(step_size) * grad
    dt = float(sigma_next - sigma)
    x_next = (cur + dt * u_det.float()).to(x_sigma.dtype)
    return x_next, {"flowchef_loss": last_loss}


class FlowChefSteeringModel(UnifiedFlowMatchingSteeringInterface):
    """Training-free FlowChef vector-field steering controller for SD3.5-Medium."""

    def __init__(
        self,
        step_size: float = 0.05,
        inner_steps: int = 1,
        reward_name: str = "pickscore",
        max_grad_norm: float = 10.0,
    ) -> None:
        super().__init__()
        self.step_size = float(step_size)
        self.inner_steps = max(1, int(inner_steps))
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
        """Returns velocity drift equivalent to FlowChef Eq. (9) gradient-skipping state update."""
        steering_scale = float(kwargs.get("steering_scale", 1.0))
        if abs(steering_scale) <= 1e-12 or self._pipe is None:
            return torch.zeros_like(v_base)

        sigma_t = kwargs.get("sigma_t")
        sigma_val = float(sigma_t.mean().item()) if sigma_t is not None else float(t.float().mean().item() / 1000.0)
        if sigma_val <= 1e-4:
            return torch.zeros_like(v_base)

        total_steps = max(1, int(kwargs.get("total_steps", 20)))
        abs_dt = 1.0 / float(total_steps)
        sigma_next = max(0.0, sigma_val - abs_dt)
        prompt_text = str(kwargs.get("prompt_text", ""))
        vae = getattr(self._pipe, "vae", None)
        if vae is None:
            return torch.zeros_like(v_base)
        reward_fn = self._ensure_reward(z_t.device)

        def _neg_reward(x0_lat: Tensor) -> Tensor:
            unscaled = unscale_sd35_latents(x0_lat)
            rgb = (vae.decode(unscaled).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            return -reward_fn(rgb, [prompt_text] * rgb.shape[0])

        eff_step = self.step_size * steering_scale
        x_next_guided, _ = flowchef_step(
            x_sigma=z_t,
            u_detached=v_base,
            sigma=sigma_val,
            sigma_next=sigma_next,
            loss_fn=_neg_reward,
            step_size=eff_step,
            inner_steps=self.inner_steps,
            max_grad_norm=self.max_grad_norm,
        )
        # Convert guided state x_next_guided = z_t - abs_dt*(v_base + delta_v) into delta_v
        x_next_base = z_t.float() - abs_dt * v_base.float()
        state_shift = x_next_guided.float() - x_next_base
        return (-state_shift / abs_dt).to(v_base.dtype)


__all__ = [
    "FlowChefSteeringModel",
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "flowchef_step",
]
