"""Differentiable reward models (PickScore v1, CLIP+Aesthetic v2) and auxiliary-GPU wrapper."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
AESTHETIC_WEIGHTS_URL: str = (
    "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
    "sac+logos+ava1-l14-linearMSE.pth"
)


def resolve_aesthetic_weights(weights_path: Optional[Union[str, Path]] = None) -> Path:
    """Finds or downloads LAION Aesthetic Predictor v2 weights when needed at runtime."""
    candidates = []
    if weights_path is not None:
        candidates.append(Path(weights_path))
    env_path = os.environ.get("AESTHETIC_WEIGHTS_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(
        [
            Path("sac+logos+ava1-l14-linearMSE.pth"),
            Path("weights/sac+logos+ava1-l14-linearMSE.pth"),
            Path.home() / ".cache" / "aesthetic" / "sac+logos+ava1-l14-linearMSE.pth",
        ]
    )
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    target = (
        Path(weights_path)
        if weights_path is not None
        else Path.home() / ".cache" / "aesthetic" / "sac+logos+ava1-l14-linearMSE.pth"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(AESTHETIC_WEIGHTS_URL, str(target))
    return target


class DifferentiableCLIPAestheticReward(nn.Module):
    """Differentiable composite reward: R(x, c) = w_aes * (Aes(x) / 10.0) + w_clip * cos(e_img, e_txt).

    Operates on decoded RGB images in [0, 1] of shape (B, 3, H, W).
    """

    def __init__(
        self,
        clip_model_id: str = "openai/clip-vit-large-patch14",
        aesthetic_weights_path: Optional[Union[str, Path]] = None,
        w_aesthetic: float = 0.5,
        w_clip: float = 0.5,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.clip_model_id = clip_model_id
        self.aesthetic_weights_path = aesthetic_weights_path
        self.w_aesthetic = float(w_aesthetic)
        self.w_clip = float(w_clip)
        self._device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._dtype = dtype if self._device.type == "cuda" else torch.float32
        self.clip_model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self.aesthetic_mlp: Optional[nn.Module] = None
        self._text_cache: Dict[str, torch.Tensor] = {}
        self.register_buffer(
            "_clip_mean",
            torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_clip_std",
            torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    @property
    def is_loaded(self) -> bool:
        return self.clip_model is not None and self.aesthetic_mlp is not None

    def load(self, device: Optional[Union[str, torch.device]] = None) -> None:
        """Lazily loads frozen CLIP ViT-L/14 and LAION Aesthetic v2 MLP."""
        if device is not None:
            self._device = torch.device(device)
            if self._device.type != "cuda":
                self._dtype = torch.float32
        if self.is_loaded:
            self.to(self._device)
            return
        from transformers import CLIPModel, CLIPTokenizer

        from experiment.evaluators.aesthetic import AestheticPredictorV2

        self.tokenizer = CLIPTokenizer.from_pretrained(self.clip_model_id)
        self.clip_model = CLIPModel.from_pretrained(self.clip_model_id, torch_dtype=self._dtype).to(
            self._device
        )
        self.clip_model.eval()
        self.clip_model.requires_grad_(False)
        weights_file = resolve_aesthetic_weights(self.aesthetic_weights_path)
        self.aesthetic_mlp = AestheticPredictorV2.from_pretrained(
            weights_file, device=self._device
        ).to(dtype=torch.float32)
        self.aesthetic_mlp.eval()
        self.aesthetic_mlp.requires_grad_(False)
        self.to(self._device)

    def unload(self) -> None:
        """Frees CLIP and Aesthetic MLP from VRAM."""
        self.clip_model = None
        self.tokenizer = None
        self.aesthetic_mlp = None
        self._text_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def attach_custom_modules(
        self,
        clip_model: nn.Module,
        tokenizer: Any,
        aesthetic_mlp: nn.Module,
    ) -> None:
        """Attaches pre-instantiated (or mock) modules for unit testing without downloads."""
        self.clip_model = clip_model.eval()
        self.clip_model.requires_grad_(False)
        self.tokenizer = tokenizer
        self.aesthetic_mlp = aesthetic_mlp.eval()
        self.aesthetic_mlp.requires_grad_(False)

    def _preprocess_differentiable(self, images_01: torch.Tensor) -> torch.Tensor:
        """Differentiable resize (224x224) and CLIP normalization with straight-through clamp."""
        x = images_01.float()
        x = x + (x.clamp(0.0, 1.0) - x).detach()
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
            x = x + (x.clamp(0.0, 1.0) - x).detach()
        mean = self._clip_mean.to(device=x.device, dtype=torch.float32)
        std = self._clip_std.to(device=x.device, dtype=torch.float32)
        return (x - mean) / std

    @torch.no_grad()
    def _encode_prompt(self, prompt_text: str, device: torch.device) -> torch.Tensor:
        """Encodes and caches normalized CLIP text embedding (1, 768) in float32."""
        if prompt_text in self._text_cache:
            return self._text_cache[prompt_text].to(device=device)
        if self.tokenizer is None or self.clip_model is None:
            raise RuntimeError("Reward model must be loaded before encoding prompts.")
        tokens = self.tokenizer(
            [prompt_text], padding=True, truncation=True, max_length=77, return_tensors="pt"
        )
        tokens = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tokens.items()}
        txt_feats = self.clip_model.get_text_features(**tokens)
        if not isinstance(txt_feats, torch.Tensor):
            txt_feats = txt_feats.pooler_output
        txt_feats = F.normalize(txt_feats.float(), dim=-1)
        self._text_cache[prompt_text] = txt_feats.detach()
        return txt_feats

    def forward(
        self,
        images_01: torch.Tensor,
        prompt_text: Optional[str] = None,
    ) -> torch.Tensor:
        """Computes scalar reward per batch element: shape (B,)."""
        if not self.is_loaded:
            raise RuntimeError("Call load() before evaluating DifferentiableCLIPAestheticReward.")
        pixel_values = self._preprocess_differentiable(images_01).to(dtype=self._dtype)
        img_feats = self.clip_model.get_image_features(pixel_values=pixel_values)
        if not isinstance(img_feats, torch.Tensor):
            img_feats = img_feats.pooler_output
        img_feats_fp32 = F.normalize(img_feats.float(), dim=-1)
        aes_raw = self.aesthetic_mlp(img_feats_fp32).squeeze(-1)
        aes_norm = aes_raw / 10.0
        if prompt_text is not None and self.w_clip > 0.0:
            txt_feats_fp32 = self._encode_prompt(prompt_text, device=img_feats_fp32.device)
            clip_sim = (img_feats_fp32 * txt_feats_fp32).sum(dim=-1)
            return self.w_aesthetic * aes_norm + self.w_clip * clip_sim
        return aes_norm


class DifferentiablePickScoreReward(nn.Module):
    """Differentiable PickScore v1 (CLIP ViT-H/14 fine-tuned on Pick-a-Pic) reward."""

    def __init__(
        self,
        model_id: str = "yuvalkirstain/PickScore_v1",
        processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.processor_id = processor_id
        self._device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._dtype = dtype if self._device.type == "cuda" else torch.float32
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self._text_cache: Dict[str, torch.Tensor] = {}
        self.register_buffer(
            "_clip_mean",
            torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_clip_std",
            torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self, device: Optional[Union[str, torch.device]] = None) -> None:
        if device is not None:
            self._device = torch.device(device)
            if self._device.type != "cuda":
                self._dtype = torch.float32
        if self.is_loaded:
            self.to(self._device)
            return
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.processor_id)
        self.model = AutoModel.from_pretrained(self.model_id, torch_dtype=self._dtype).to(self._device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.to(self._device)

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        self._text_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _preprocess_differentiable(self, images_01: torch.Tensor) -> torch.Tensor:
        x = images_01.float()
        x = x + (x.clamp(0.0, 1.0) - x).detach()
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
            x = x + (x.clamp(0.0, 1.0) - x).detach()
        mean = self._clip_mean.to(device=x.device, dtype=torch.float32)
        std = self._clip_std.to(device=x.device, dtype=torch.float32)
        return (x - mean) / std

    @torch.no_grad()
    def _encode_prompt(self, prompt_text: str, device: torch.device) -> torch.Tensor:
        if prompt_text in self._text_cache:
            return self._text_cache[prompt_text].to(device=device)
        tokens = self.tokenizer(
            [prompt_text], padding=True, truncation=True, max_length=77, return_tensors="pt"
        )
        tokens = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tokens.items()}
        txt_feats = self.model.get_text_features(**tokens)
        if not isinstance(txt_feats, torch.Tensor):
            txt_feats = txt_feats.pooler_output
        txt_feats = F.normalize(txt_feats.float(), dim=-1)
        self._text_cache[prompt_text] = txt_feats.detach()
        return txt_feats

    def forward(
        self,
        images_01: torch.Tensor,
        prompt_text: Optional[str] = None,
    ) -> torch.Tensor:
        if not self.is_loaded:
            raise RuntimeError("Call load() before evaluating DifferentiablePickScoreReward.")
        pixel_values = self._preprocess_differentiable(images_01).to(dtype=self._dtype)
        img_feats = self.model.get_image_features(pixel_values=pixel_values)
        if not isinstance(img_feats, torch.Tensor):
            img_feats = img_feats.pooler_output
        img_feats_fp32 = F.normalize(img_feats.float(), dim=-1)
        if prompt_text is None:
            return img_feats_fp32.norm(dim=-1)
        txt_feats_fp32 = self._encode_prompt(prompt_text, device=img_feats_fp32.device)
        logit_scale = getattr(self.model, "logit_scale", None)
        scale = logit_scale.exp().float() if logit_scale is not None else 1.0
        return scale * (img_feats_fp32 * txt_feats_fp32).sum(dim=-1)


class AuxiliaryReward(nn.Module):
    """Routes reward evaluation to the auxiliary GPU and returns scores to the training GPU."""

    def __init__(
        self,
        reward: nn.Module,
        aux_device: Optional[Union[str, torch.device]] = None,
        train_device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.inner = reward
        self.aux_device = (
            torch.device(aux_device)
            if aux_device is not None
            else torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cpu")
        )
        self.train_device = (
            torch.device(train_device)
            if train_device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )

    @property
    def is_loaded(self) -> bool:
        return bool(getattr(self.inner, "is_loaded", False))

    def load(self, device: Optional[Union[str, torch.device]] = None) -> None:
        self.inner.load(device=self.aux_device)

    def to(self, device: Optional[Union[str, torch.device]] = None, *args: Any, **kwargs: Any) -> "AuxiliaryReward":
        destination = torch.device(device) if device is not None else self.aux_device
        self.inner.to("cpu" if destination.type == "cpu" else self.aux_device)
        return self

    def forward(self, images: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self.inner.to(self.aux_device)
        result = self.inner(images.to(self.aux_device), *args, **kwargs)
        return result.to(self.train_device)


def create_reward_function(reward_type: str = "pickscore", **kwargs: Any) -> nn.Module:
    """Factory for pluggable differentiable reward functions."""
    rt = reward_type.strip().lower()
    if rt in ("pickscore", "default"):
        return DifferentiablePickScoreReward(
            device=kwargs.get("device"),
            dtype=kwargs.get("dtype", torch.float16),
        )
    if rt == "clip_aesthetic":
        return DifferentiableCLIPAestheticReward(**kwargs)
    raise ValueError(
        f"Unsupported differentiable reward_type '{reward_type}'. Supported: ['pickscore', 'clip_aesthetic']"
    )


def create_aux_reward(
    reward_type: str = "pickscore",
    aux_device: Optional[Union[str, torch.device]] = None,
    train_device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    **kwargs: Any,
) -> AuxiliaryReward:
    """Creates a differentiable reward model wrapped for auxiliary-GPU execution."""
    aux = (
        torch.device(aux_device)
        if aux_device is not None
        else torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cpu")
    )
    inner = create_reward_function(
        reward_type,
        device=aux,
        dtype=dtype or torch.float16,
        **kwargs,
    )
    return AuxiliaryReward(inner, aux_device=aux, train_device=train_device)
