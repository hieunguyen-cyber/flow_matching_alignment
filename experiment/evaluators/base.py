"""Unified metric evaluator interface and shared image preprocessing."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from torchvision.transforms import functional as TF


class UnifiedMetricEvaluator(abc.ABC):
    """Unified interface contract for all metric evaluators."""

    @abc.abstractmethod
    def evaluate_batch(
        self,
        image_paths: List[str],
        prompts: List[str],
        **kwargs: Any,
    ) -> Dict[str, Union[float, List[float], Dict[str, Any]]]:
        """Evaluates batch of generated images and returns metric dict."""
        pass

    @abc.abstractmethod
    def unload(self) -> None:
        """Explicitly unloads models and releases device memory."""
        pass


def load_and_preprocess_image(
    image_input: Union[str, Path, Image.Image, torch.Tensor],
    target_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Loads image and converts to [-1, 1] normalized torch tensor of shape [1, 3, H, W]."""
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        img = Image.open(path).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    elif isinstance(image_input, torch.Tensor):
        t = image_input
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.shape[1] != 3:
            raise ValueError(f"Expected 3 color channels, got shape {t.shape}")
        if t.min() >= 0.0 and t.max() <= 1.0:
            t = t * 2.0 - 1.0
        return t
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")
    if target_size is not None:
        img = img.resize(target_size, Image.Resampling.BICUBIC)
    tensor = TF.to_tensor(img).unsqueeze(0)
    return tensor * 2.0 - 1.0
