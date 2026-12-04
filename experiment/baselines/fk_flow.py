"""Baseline: Feynman-Kac-Flow (FK-Flow) Inference Steering via SMC Particle Resampling.

Reference:
    Konstantin Mark, Leonard Galustian, Maximilian P.-P. Kovar, Esther Heid.
    "Feynman-Kac-Flow: Inference Steering of Conditional Flow Matching to an Energy-Tilted Posterior."
    arXiv:2509.01543 (2025) (`papers/2509.01543_Feynman_Kac_Flow.pdf`).

Formulation (Theorem 1, Proposition 2, Eq. 11, Eq. 13, Algorithm 1 & Fig. 2 in reverse-sigma):
    Target distribution: p_tilted(x_0) propto p_0(x_0) * exp(-lambda * U(x_0))
    where energy U(x_0) = -R(x_0) for reward maximization.
    1. Marginal-preserving reverse-sigma SDE conversion (Gaussian prior, OT linear path):
           grad_{x_s} log p_s(x_s) = -(x_s + (1 - s) * u_theta(x_s, s)) / s
           u_SDE(x_s, s) = u_theta(x_s, s) + (g(s)^2 / (2 * s)) * (x_s + (1 - s) * u_theta(x_s, s))
           x_{s_next} = x_s + (s_next - s) * u_SDE + sqrt(s - s_next) * g(s) * xi,   xi ~ N(0, I)
       With linear variance decay g(s)^2 = eta_0^2 * s (GoFlow schedule), g(s)^2 / (2s) = eta_0^2 / 2
       is constant and singularity-free for all s in (0, 1].
    2. Zero-extra-NFE one-shot lookahead & Feynman-Kac potential schedules:
           x_hat_0^j = x_s^j - s * u_theta(x_s^j, s)
       - Difference schedule:   log G_i^j = -lambda * (U(x_hat_0^j) - U_prev^j)
       - Harmonic sum schedule: w_l = 1 / ((L + 1 - l) * H_L), log G_l^j = -lambda * w_l * U(x_hat_0^j)
       Resample ancestor indices i_s ~ Multinomial(softmax(log G)) BEFORE the SDE step and
       permute (x_s, u_s, U_prev, cum_log_G) together so duplicated particles diverge via noise.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from experiment.core.latents import unscale_sd35_latents
from experiment.core.rewards import create_reward_function
from experiment.models.base_sd3 import UnifiedFlowMatchingSteeringInterface

METHOD_NAME = "fk_flow"
REQUIRES_TRAINING = False


def fk_reverse_sigma_sde_step(
    x_s: Tensor,
    u_s: Tensor,
    sigma: float,
    sigma_next: float,
    *,
    noise_var_scale: float = 0.3,
    noise: Optional[Tensor] = None,
) -> Tensor:
    """Exact marginal-preserving reverse-sigma SDE step with GoFlow linear variance g(s)^2 = eta_0^2 * s."""
    s = max(float(sigma), 1e-6)
    abs_ds = max(0.0, float(sigma - sigma_next))
    dt = float(sigma_next - sigma)
    # g(s)^2 = noise_var_scale * s => g(s)^2 / (2 * s) = 0.5 * noise_var_scale (no 1/s singularity)
    g_sq = float(noise_var_scale) * s
    coeff = 0.5 * float(noise_var_scale)
    u_sde = u_s.float() + coeff * (x_s.float() + (1.0 - s) * u_s.float())
    xi = torch.randn_like(x_s, dtype=torch.float32) if noise is None else noise.float()
    sigma_step = math.sqrt(max(abs_ds * g_sq, 0.0))
    return (x_s.float() + dt * u_sde + sigma_step * xi).to(x_s.dtype)


def compute_fk_log_weights(
    energies: Tensor,
    prev_energies: Tensor,
    *,
    lam: float = 0.4,
    schedule: str = "harmonic_sum",
    resample_idx: int = 1,
    total_resamples: int = 1,
) -> Tensor:
    """Computes Feynman-Kac potential log-weights log G^s for particle resampling (Eq. 13)."""
    u_curr = energies.float()
    u_prev = prev_energies.float()
    if schedule == "difference":
        return -float(lam) * (u_curr - u_prev)
    if schedule == "harmonic_sum":
        L = max(1, int(total_resamples))
        ell = max(1, min(int(resample_idx), L))
        h_l = sum(1.0 / float(m) for m in range(1, L + 1))
        w_l = 1.0 / (float(L + 1 - ell) * h_l)
        return -float(lam) * w_l * u_curr
    if schedule == "sum":
        return -float(lam) * u_curr
    if schedule == "max":
        return -float(lam) * torch.maximum(u_curr, u_prev)
    raise ValueError(f"Unknown FK-Flow schedule: {schedule!r}")


def sample_fk_flow_particles(
    init_particles: Tensor,
    sigmas: Tensor,
    velocity_fn: Callable[[Tensor, float], Tensor],
    energy_fn: Callable[[Tensor], Tensor],
    *,
    lam: float = 0.4,
    noise_var_scale: float = 0.3,
    resample_every: int = 4,
    schedule: str = "harmonic_sum",
) -> Tuple[Tensor, Tensor]:
    """Runs full Feynman-Kac-Flow SMC inference (Algorithm 1 + Fig. 2) on S particles.

    Returns:
        (final_particles, final_energies) of shapes (S, ...) and (S,).
    """
    x = init_particles.float().clone()
    n_particles = x.shape[0]
    num_steps = len(sigmas) - 1
    resample_steps = [k for k in range(num_steps) if (k + 1) % max(1, int(resample_every)) == 0]
    total_resamples = max(1, len(resample_steps))
    prev_energies = torch.zeros(n_particles, device=x.device, dtype=torch.float32)
    cum_log_g = torch.zeros(n_particles, device=x.device, dtype=torch.float32)
    resample_counter = 0

    with torch.no_grad():
        for k in range(num_steps):
            s_k = float(sigmas[k])
            s_next = float(sigmas[k + 1])
            u_k = velocity_fn(x, s_k)

            if k in resample_steps and n_particles > 1:
                resample_counter += 1
                x_hat_0 = x - s_k * u_k
                energies = energy_fn(x_hat_0).float().reshape(n_particles)
                log_g = compute_fk_log_weights(
                    energies,
                    prev_energies,
                    lam=lam,
                    schedule=schedule,
                    resample_idx=resample_counter,
                    total_resamples=total_resamples,
                )
                probs = F.softmax(log_g, dim=0)
                ancestors = torch.multinomial(probs, num_samples=n_particles, replacement=True)
                x = x[ancestors]
                u_k = u_k[ancestors]
                prev_energies = energies[ancestors]
                cum_log_g = cum_log_g[ancestors] + log_g[ancestors]

            # Propagate via marginal-preserving SDE (after resampling so clones diverge!)
            x = fk_reverse_sigma_sde_step(
                x, u_k, s_k, s_next, noise_var_scale=noise_var_scale
            )

        final_energies = energy_fn(x).float().reshape(n_particles)
        if n_particles > 1:
            if schedule == "difference":
                term_log_g = -float(lam) * (final_energies - prev_energies)
            else:
                term_log_g = -float(lam) * final_energies - cum_log_g
            term_probs = F.softmax(term_log_g, dim=0)
            term_idx = torch.multinomial(term_probs, num_samples=n_particles, replacement=True)
            x = x[term_idx]
            final_energies = final_energies[term_idx]

    return x.to(init_particles.dtype), final_energies


class FKFlowSteeringModel(UnifiedFlowMatchingSteeringInterface):
    """Training-free Feynman-Kac-Flow SMC sampler hooked into SD3.5 generation."""

    def __init__(
        self,
        num_particles: int = 4,
        lam: float = 0.4,
        noise_var_scale: float = 0.3,
        resample_every: int = 5,
        schedule: str = "harmonic_sum",
        reward_name: str = "pickscore",
    ) -> None:
        super().__init__()
        self.num_particles = max(2, int(num_particles))
        self.lam = float(lam)
        self.noise_var_scale = float(noise_var_scale)
        self.resample_every = max(1, int(resample_every))
        self.schedule = str(schedule)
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
        """FK-Flow uses full multi-particle SMC via sample_particles_sd35; single-particle fallback is zero."""
        return torch.zeros_like(v_base)

    def sample_particles_sd35(
        self,
        pipe: Any,
        *,
        z_init: Tensor,
        context: Tensor,
        pooled: Tensor,
        prompt_text: str,
        cfg_scale: float = 5.0,
        steps: int = 20,
    ) -> Tensor:
        """Runs S-particle FK-Flow SMC on SD3.5 and returns the lowest-energy (highest-reward) latent."""
        device = z_init.device
        denoiser = pipe.transformer
        model_dtype = next(denoiser.parameters()).dtype
        pipe.scheduler.set_timesteps(int(steps), device=device)
        sigmas = pipe.scheduler.sigmas.to(device=device, dtype=torch.float32)

        S = self.num_particles
        particles = torch.randn((S, *z_init.shape[1:]), device=device, dtype=torch.float32)
        particles[0] = z_init[0].float()

        reward_fn = self._ensure_reward(device)
        vae = pipe.vae

        def _velocity_fn(x_batch: Tensor, sigma_val: float) -> Tensor:
            ts = torch.full((2,), sigma_val * 1000.0, device=device, dtype=model_dtype)
            outs = []
            for i in range(x_batch.shape[0]):
                xi = x_batch[i : i + 1]
                lat_in = torch.cat([xi, xi]).to(model_dtype)
                pred = denoiser(
                    hidden_states=lat_in,
                    timestep=ts,
                    encoder_hidden_states=context.to(model_dtype),
                    pooled_projections=pooled.to(model_dtype),
                    return_dict=False,
                )[0]
                u_u, u_c = pred.chunk(2)
                outs.append((u_u + float(cfg_scale) * (u_c - u_u)).float())
            return torch.cat(outs, dim=0)

        def _energy_fn(x0_batch: Tensor) -> Tensor:
            vals = []
            for i in range(x0_batch.shape[0]):
                unscaled = unscale_sd35_latents(x0_batch[i : i + 1])
                rgb = (vae.decode(unscaled).sample.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                rew = float(reward_fn(rgb, [prompt_text]).mean().item())
                vals.append(-rew)  # Energy U = -R
            return torch.tensor(vals, device=device, dtype=torch.float32)

        final_x, final_u = sample_fk_flow_particles(
            particles,
            sigmas,
            _velocity_fn,
            _energy_fn,
            lam=self.lam,
            noise_var_scale=self.noise_var_scale,
            resample_every=self.resample_every,
            schedule=self.schedule,
        )
        best_idx = int(torch.argmin(final_u).item())
        return final_x[best_idx : best_idx + 1].to(z_init.dtype)


__all__ = [
    "FKFlowSteeringModel",
    "METHOD_NAME",
    "REQUIRES_TRAINING",
    "compute_fk_log_weights",
    "fk_reverse_sigma_sde_step",
    "sample_fk_flow_particles",
]
