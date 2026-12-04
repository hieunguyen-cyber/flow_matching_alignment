"""Discrete Euler ODE step and Classifier-Free Guidance (CFG) helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from torch import Tensor


def discrete_euler_step(
    x_k: Tensor,
    v_k: Tensor,
    dt: Union[float, Tensor],
) -> Tensor:
    """Computes single discrete forward Euler integration step: x_{k+1} = x_k + dt * v_k.

    In reverse-sigma integration, dt = sigma_{k+1} - sigma_k is strictly negative,
    moving the latent backward along the noise coordinate toward clean data at sigma = 0.
    """
    if isinstance(dt, (float, int)):
        dt_val = float(dt)
        return x_k + dt_val * v_k
    return x_k + dt * v_k


def apply_cfg(
    v_uncond: Tensor,
    v_cond: Tensor,
    cfg_scale: float = 5.0,
) -> Tensor:
    """Applies Classifier-Free Guidance (CFG) in velocity space.

    v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond).
    """
    if cfg_scale == 1.0:
        return v_cond
    return v_uncond + cfg_scale * (v_cond - v_uncond)
