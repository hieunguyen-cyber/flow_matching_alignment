"""Flow Matching reverse-sigma interpolation path and target velocity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from torch import Tensor


def interpolate_path(
    x_data: Tensor,
    x_noise: Tensor,
    sigma: Union[float, Tensor],
) -> Tensor:
    """Diffusers reverse-sigma linear interpolation path.

    x_sigma = (1 - sigma) * x_data + sigma * x_noise.
    - At sigma = 1.0 (start of reverse ODE): x_sigma = x_noise ~ N(0, I).
    - At sigma = 0.0 (end of reverse ODE): x_sigma = x_data ~ p_data.
    """
    if isinstance(sigma, (float, int)):
        s = float(sigma)
        return (1.0 - s) * x_data + s * x_noise
    return (1.0 - sigma) * x_data + sigma * x_noise


def diffusers_target_velocity(x_data: Tensor, x_noise: Tensor) -> Tensor:
    """Target velocity vector field under Diffusers reverse-sigma parameterization.

    v = dx_sigma / dsigma = x_noise - x_data.
    """
    return x_noise - x_data
