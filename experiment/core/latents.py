"""SD3.5 VAE latent scaling/unscaling and auxiliary-GPU VAE wrapper."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor

SD35_VAE_SCALE: float = 1.5305
SD35_VAE_SHIFT: float = 0.0609


def scale_sd35_latents(unscaled_latents: Tensor) -> Tensor:
    """Applies SD3.5 autoencoder normalization after encoding.

    latents = (unscaled_latents - lambda_shift) * lambda_scale.
    """
    return (unscaled_latents - SD35_VAE_SHIFT) * SD35_VAE_SCALE


def unscale_sd35_latents(latents: Tensor) -> Tensor:
    """Inverts the SD3.5 continuous autoencoder normalization before decoding.

    z_unscaled = (latents / lambda_scale) + lambda_shift = (latents / 1.5305) + 0.0609.
    """
    return latents / SD35_VAE_SCALE + SD35_VAE_SHIFT


class AuxiliaryVAE(nn.Module):
    """Keeps the SD3.5 VAE pinned in fp32 on the auxiliary CUDA device."""

    def __init__(
        self,
        vae: nn.Module,
        aux_device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        if aux_device is None:
            dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cpu")
        else:
            dev = torch.device(aux_device)
        self.aux_device = dev
        self.inner = vae.to(self.aux_device, dtype=torch.float32)

    @property
    def config(self) -> Any:
        return self.inner.config

    @property
    def dtype(self) -> torch.dtype:
        return self.inner.dtype

    def enable_slicing(self) -> None:
        self.inner.enable_slicing()

    def enable_tiling(self) -> None:
        self.inner.enable_tiling()

    def to(self, *args: Any, **kwargs: Any) -> "AuxiliaryVAE":
        return self

    def decode(self, z: Tensor, *args: Any, **kwargs: Any) -> Any:
        return self.inner.decode(z.to(self.aux_device, dtype=self.dtype), *args, **kwargs)

    def encode(self, z: Tensor, *args: Any, **kwargs: Any) -> Any:
        return self.inner.encode(z.to(self.aux_device, dtype=self.dtype), *args, **kwargs)
