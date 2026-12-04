"""Base SD3/SD3.5 Flow Matching steering interface, cached conditioning pipeline, and loaders."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment.core.latents import AuxiliaryVAE
from experiment.core.lora import load_unified_lora_checkpoint
from experiment.core.utils import assert_nonzero_adapter_or_sidecar


class UnifiedFlowMatchingSteeringInterface(abc.ABC, nn.Module):
    """Abstract base interface defining the contract for all FM PO baseline and steering models."""

    def __init__(self) -> None:
        super().__init__()
        self._pipe: Optional[Any] = None
        self._transformer: Optional[nn.Module] = None
        self._denoiser: Optional[nn.Module] = None
        self._device: torch.device = torch.device("cpu")

    @abc.abstractmethod
    def compute_steering_drift(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        v_base: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Computes delta_v to be added to base velocity: v_eff = v_base + delta_v."""
        pass

    def step(
        self,
        z_t: torch.Tensor,
        t_curr: Union[float, torch.Tensor],
        t_next: Union[float, torch.Tensor],
        v_eff: torch.Tensor,
    ) -> torch.Tensor:
        """Executes an Euler Flow Matching ODE step from t_curr to t_next."""
        if isinstance(t_curr, torch.Tensor):
            dt: Union[float, torch.Tensor] = (t_next - t_curr).to(device=z_t.device, dtype=z_t.dtype)
        else:
            dt = float(t_next - t_curr)
        return z_t + dt * v_eff

    def compute_base_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        pooled: Optional[torch.Tensor] = None,
        cfg_scale: float = 5.0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Evaluates base denoiser (UNet2DConditionModel or SD3 MMDiT) velocity field under CFG."""
        denoiser = getattr(self, "_denoiser", None) or getattr(self, "_transformer", None)
        if denoiser is None and self._pipe is not None:
            denoiser = getattr(self._pipe, "unet", None) or getattr(self._pipe, "transformer", None)
        if denoiser is None:
            raise RuntimeError(
                "Cannot compute base velocity: no denoiser/transformer attached. "
                "Pass precomputed v_base directly or attach pipeline via prepare_pipeline()."
            )
        model_dtype = next(denoiser.parameters()).dtype
        z_in = z_t.to(model_dtype)
        if z_in.shape[0] * 2 == context.shape[0]:
            latent_input = torch.cat([z_in, z_in], dim=0)
        else:
            latent_input = z_in
        if t.ndim == 0 or t.shape[0] == 1:
            timestep = t.reshape(1).expand(latent_input.shape[0])
        else:
            timestep = t
        is_unet = (
            hasattr(denoiser, "config")
            and getattr(denoiser, "__class__", None).__name__ == "UNet2DConditionModel"
        )
        if not is_unet and (
            hasattr(denoiser, "pooled_projections") or (pooled is not None and pooled.shape[-1] >= 2048)
        ):
            try:
                pred = denoiser(
                    hidden_states=latent_input,
                    timestep=timestep,
                    encoder_hidden_states=context.to(model_dtype),
                    pooled_projections=pooled.to(model_dtype) if pooled is not None else None,
                    return_dict=False,
                )[0]
            except TypeError:
                pred = denoiser(
                    sample=latent_input,
                    timestep=timestep,
                    encoder_hidden_states=context.to(model_dtype),
                    return_dict=False,
                )[0]
        else:
            try:
                pred = denoiser(
                    sample=latent_input,
                    timestep=timestep,
                    encoder_hidden_states=context.to(model_dtype),
                    return_dict=False,
                )[0]
            except TypeError:
                pred = denoiser(
                    hidden_states=latent_input,
                    timestep=timestep,
                    encoder_hidden_states=context.to(model_dtype),
                    pooled_projections=pooled.to(model_dtype) if pooled is not None else None,
                    return_dict=False,
                )[0]
        if latent_input.shape[0] == 2 * z_in.shape[0]:
            uncond, cond = pred.chunk(2, dim=0)
            v_base = uncond + cfg_scale * (cond - uncond)
        else:
            v_base = pred
        return v_base.to(z_t.dtype)

    def compute_steered_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        sigma_t: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        pooled: Optional[torch.Tensor] = None,
        cfg_scale: float = 5.0,
        steering_scale: float = 0.0,
        schedule_name: str = "late",
        v_base: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Computes the effective guided velocity v_eff = v_base + delta_v."""
        if v_base is None:
            if context is None or pooled is None:
                raise ValueError("Must provide either v_base or (context, pooled) to compute velocity.")
            v_base = self.compute_base_velocity(
                z_t=z_t, t=t, context=context, pooled=pooled, cfg_scale=cfg_scale, **kwargs
            )
        kwargs_clean = dict(kwargs)
        if pooled is None:
            pooled = kwargs_clean.pop("prompt_embeds", None)
        else:
            kwargs_clean.pop("prompt_embeds", None)
        if pooled is None:
            prompt_for_drift = torch.zeros((z_t.shape[0], 768), device=z_t.device, dtype=z_t.dtype)
        elif pooled.shape[0] == 2 * z_t.shape[0]:
            prompt_for_drift = pooled.chunk(2, dim=0)[1]
        else:
            prompt_for_drift = pooled
        delta_v = self.compute_steering_drift(
            z_t=z_t,
            t=t,
            prompt_embeds=prompt_for_drift,
            v_base=v_base,
            sigma_t=sigma_t,
            steering_scale=steering_scale,
            schedule_name=schedule_name,
            context=context,
            **kwargs_clean,
        )
        return v_base + delta_v

    def prepare_pipeline(
        self,
        pipe_or_model_id: Any,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Prepares or attaches the base diffusion pipeline and ensures weights are frozen."""
        if device is not None:
            self._device = torch.device(device)
            self.to(self._device)
        if isinstance(pipe_or_model_id, str):
            self.model_id = pipe_or_model_id
        else:
            self._pipe = pipe_or_model_id
            if hasattr(pipe_or_model_id, "unet") and pipe_or_model_id.unet is not None:
                self._denoiser = pipe_or_model_id.unet
                self._transformer = pipe_or_model_id.unet
            elif hasattr(pipe_or_model_id, "transformer") and pipe_or_model_id.transformer is not None:
                self._denoiser = pipe_or_model_id.transformer
                self._transformer = pipe_or_model_id.transformer
        self.freeze_backbone()

    def freeze_backbone(self) -> None:
        """Enforces invariant: Base denoiser parameters are 100% frozen (requires_grad = False)."""
        for d in (self._transformer, self._denoiser):
            if d is not None:
                d.eval()
                for p in d.parameters():
                    p.requires_grad = False
        if self._pipe is not None:
            for component_name in (
                "unet",
                "transformer",
                "vae",
                "text_encoder",
                "text_encoder_2",
                "text_encoder_3",
            ):
                component = getattr(self._pipe, component_name, None)
                if isinstance(component, nn.Module):
                    component.eval()
                    for p in component.parameters():
                        p.requires_grad = False

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Loads trained steering module weights (sidecar or classifier) from checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if any(k.startswith("sidecar.") or k.startswith("classifier.") for k in state_dict):
            target_module: nn.Module = self
        elif hasattr(self, "sidecar") and isinstance(getattr(self, "sidecar"), nn.Module):
            target_module = getattr(self, "sidecar")
        elif hasattr(self, "classifier") and isinstance(getattr(self, "classifier"), nn.Module):
            target_module = getattr(self, "classifier")
        else:
            target_module = self
        target_module.load_state_dict(state_dict, strict=True)
        target_module.eval()
        self.to(self._device)


class BaseSD3Model(UnifiedFlowMatchingSteeringInterface):
    """Base SD3 / SD3.5 Flow Matching model (frozen unsteered reference; delta_v = 0)."""

    MODEL_ID: str = "runwayml/stable-diffusion-v1-5"
    CANONICAL_ID: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    SD3_MODEL_ID: str = "stabilityai/stable-diffusion-3-medium-diffusers"

    def __init__(self, model_id: Optional[str] = None) -> None:
        super().__init__()
        self.model_id = model_id or self.MODEL_ID

    @staticmethod
    def interpolate(x_0: torch.Tensor, x_1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Continuous Rectified Flow linear interpolation: x_t = (1 - t) * x_0 + t * x_1."""
        t_view = t.reshape(-1, *[1] * (x_0.ndim - 1)).to(dtype=x_0.dtype, device=x_0.device)
        return (1.0 - t_view) * x_0 + t_view * x_1

    @staticmethod
    def target_velocity(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
        """Rectified Flow conditional target velocity: u_t = x_1 - x_0."""
        return x_1 - x_0

    @staticmethod
    def compute_flow_matching_loss(
        v_pred: torch.Tensor,
        x_0: torch.Tensor,
        x_1: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the Rectified Flow mean-squared error loss: ||v_pred - (x_1 - x_0)||^2."""
        return F.mse_loss(v_pred, x_1 - x_0)

    def compute_steering_drift(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        prompt_embeds: torch.Tensor,
        v_base: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Base unsteered model produces zero steering drift (identity baseline)."""
        return torch.zeros_like(v_base)


def make_cached_conditioning_sd3_class(
    embedding_loader: Callable[[str], Tuple[torch.Tensor, ...]],
    default_device: Union[str, torch.device],
) -> type:
    """Builds a StableDiffusion3Pipeline subclass backed by precomputed text embeddings."""
    from diffusers import StableDiffusion3Pipeline

    class CachedConditioningSD3(StableDiffusion3Pipeline):
        def encode_prompt(
            self,
            prompt: Any,
            prompt_2: Any = None,
            prompt_3: Any = None,
            device: Any = None,
            num_images_per_prompt: int = 1,
            do_classifier_free_guidance: bool = True,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, ...]:
            if kwargs.get("negative_prompt") not in (None, ""):
                raise ValueError("Protocol uses empty negative prompt")
            if prompt_2 not in (None, prompt) or prompt_3 not in (None, prompt):
                raise ValueError("Prompt streams differ")
            prompts = [prompt] if isinstance(prompt, str) else prompt
            batches = [embedding_loader(p) for p in prompts]
            target_dev = device or default_device
            return tuple(
                torch.cat([x[i] for x in batches])
                .repeat_interleave(num_images_per_prompt, dim=0)
                .to(target_dev)
                for i in range(4)
            )

    return CachedConditioningSD3


def load_cached_sd3(
    model_id: str,
    *,
    embedding_loader: Callable[[str], Tuple[torch.Tensor, ...]],
    train_device: Union[str, torch.device],
    aux_device: Union[str, torch.device],
    dtype: torch.dtype = torch.float16,
    drop_t5: bool = False,
    hf_token: Optional[str] = None,
    model_revision: Optional[str] = None,
) -> Any:
    """Loads SD3.5 transformer on train_device and fp32 VAE on aux_device using cached text embeddings."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    if drop_t5:
        raise ValueError("This run requires real three-encoder conditioning")
    pipe_cls = make_cached_conditioning_sd3_class(embedding_loader, train_device)
    pipe = pipe_cls.from_pretrained(
        model_id,
        torch_dtype=dtype,
        text_encoder=None,
        text_encoder_2=None,
        text_encoder_3=None,
        tokenizer=None,
        tokenizer_2=None,
        tokenizer_3=None,
        token=hf_token or None,
        revision=model_revision,
    )
    pipe.transformer.to(train_device).requires_grad_(False).eval()
    pipe.transformer.enable_gradient_checkpointing()
    pipe.vae = AuxiliaryVAE(pipe.vae.requires_grad_(False).eval(), aux_device=aux_device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=False)
    return pipe


def load_native_generation(
    config: Any,
    *,
    embedding_loader: Callable[[str], Tuple[torch.Tensor, ...]],
    train_device: Union[str, torch.device],
    aux_device: Union[str, torch.device],
    variant: str = "rect_flow",
    checkpoint: Optional[Union[str, Path]] = None,
    hf_token: Optional[str] = None,
    model_revision: Optional[str] = None,
    **kwargs: Any,
) -> Tuple[Any, UnifiedFlowMatchingSteeringInterface]:
    """Loads cached SD3.5 pipeline + method-specific LoRA/sidecar checkpoint for generation."""
    from experiment.config import LORA_CHECKPOINT_METHODS, SIDECAR_CHECKPOINT_METHODS
    from experiment.models import get_model

    if config.dry_run or config.drop_t5:
        raise ValueError("Only real full-conditioning generation is supported")
    pipe = load_cached_sd3(
        config.model_id,
        embedding_loader=embedding_loader,
        train_device=train_device,
        aux_device=aux_device,
        dtype=torch.float16,
        drop_t5=False,
        hf_token=hf_token,
        model_revision=model_revision,
    )
    steerer = get_model(variant)
    if variant in LORA_CHECKPOINT_METHODS:
        if not checkpoint:
            raise FileNotFoundError(variant)
        load_unified_lora_checkpoint(
            pipe.transformer,
            Path(checkpoint),
            expected_variant=variant,
            expected_family="sd35",
        )
    elif variant in SIDECAR_CHECKPOINT_METHODS:
        if not checkpoint:
            raise FileNotFoundError(variant)
        if variant == "pfm" and hasattr(steerer, "load_pfm_checkpoint"):
            steerer.load_pfm_checkpoint(Path(checkpoint), train_device)
        elif variant == "pc_diffusion" and hasattr(steerer, "load_classifier_checkpoint"):
            steerer.load_classifier_checkpoint(Path(checkpoint), train_device)
    steerer.to(train_device)
    steerer.prepare_pipeline(pipe, device=train_device)
    if variant in LORA_CHECKPOINT_METHODS:
        assert_nonzero_adapter_or_sidecar(variant, denoiser=pipe.transformer, steering_model=steerer)
    return pipe, steerer
