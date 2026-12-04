"""Canonical CLIP ViT-L/14 evaluator for text-to-image semantic alignment."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from experiment.evaluators.base import UnifiedMetricEvaluator


class CLIPEvaluator(UnifiedMetricEvaluator):
    """Canonical CLIP ViT-L/14 evaluator for text-to-image semantic alignment."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14",
        device: Optional[Union[str, torch.device]] = None,
        custom_model: Optional[Any] = None,
        custom_processor: Optional[Any] = None,
    ) -> None:
        self.model_id = model_id
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        self.model = custom_model
        self.processor = custom_processor
        self._is_loaded = custom_model is not None and custom_processor is not None

    def load(self) -> None:
        """Loads CLIP model and processor onto device."""
        if self._is_loaded and self.model is not None and self.processor is not None:
            return
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as e:
            raise ImportError(
                "The 'transformers' package is required for CLIPEvaluator. Install via `pip install transformers`."
            ) from e
        try:
            self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
            self.model.requires_grad_(False)
            self.processor = CLIPProcessor.from_pretrained(self.model_id)
            self._is_loaded = True
        except Exception as e:
            raise RuntimeError(f"Failed to load CLIP model '{self.model_id}': {e}") from e

    def unload(self) -> None:
        """Explicitly unloads CLIP model and processor from VRAM."""
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        if hasattr(self, "processor") and self.processor is not None:
            del self.processor
            self.processor = None
        self._is_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        """Extracts and L2-normalizes CLIP image embeddings [B, 768]."""
        if not self._is_loaded or self.model is None or self.processor is None:
            self.load()
        inputs = self.processor(images=images, return_tensors="pt", padding=True)
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        elif isinstance(inputs, dict):
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        image_embeds = self.model.get_image_features(**inputs)
        if hasattr(image_embeds, "pooler_output") and image_embeds.pooler_output is not None:
            image_embeds = image_embeds.pooler_output
        if image_embeds.shape[-1] != 768:
            raise ValueError(f"Expected CLIP image embedding dim 768, got {image_embeds.shape[-1]}")
        return F.normalize(image_embeds, p=2, dim=-1)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """Extracts and L2-normalizes CLIP text embeddings [B, 768]."""
        if not self._is_loaded or self.model is None or self.processor is None:
            self.load()
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device)
        elif isinstance(inputs, dict):
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        text_embeds = self.model.get_text_features(**inputs)
        if hasattr(text_embeds, "pooler_output") and text_embeds.pooler_output is not None:
            text_embeds = text_embeds.pooler_output
        if text_embeds.shape[-1] != 768:
            raise ValueError(f"Expected CLIP text embedding dim 768, got {text_embeds.shape[-1]}")
        return F.normalize(text_embeds, p=2, dim=-1)

    @torch.inference_mode()
    def evaluate_batch(
        self,
        image_paths: List[str],
        prompts: List[str],
        batch_size: int = 25,
        **kwargs: Any,
    ) -> Dict[str, Union[float, List[float]]]:
        """Evaluates batch of images against prompts using canonical CLIP cosine similarity."""
        if len(image_paths) != len(prompts):
            raise ValueError(f"Length mismatch: {len(image_paths)} images vs {len(prompts)} prompts")
        if len(image_paths) == 0:
            raise ValueError("image_paths cannot be empty")
        if not self._is_loaded or self.model is None or self.processor is None:
            self.load()
        all_scores: List[float] = []
        for start_idx in tqdm(range(0, len(image_paths), batch_size), desc="Metric batches", unit="batch", leave=False):
            chunk_paths = image_paths[start_idx : start_idx + batch_size]
            chunk_prompts = prompts[start_idx : start_idx + batch_size]
            chunk_images = []
            for p in chunk_paths:
                path_obj = Path(p)
                if not path_obj.is_file():
                    raise FileNotFoundError(f"Image not found: {p}")
                chunk_images.append(Image.open(path_obj).convert("RGB"))
            inputs = self.processor(
                text=chunk_prompts,
                images=chunk_images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.device)
            elif isinstance(inputs, dict):
                inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            outputs = self.model(**inputs)
            im_norm = F.normalize(outputs.image_embeds, p=2, dim=-1)
            tx_norm = F.normalize(outputs.text_embeds, p=2, dim=-1)
            if im_norm.shape[-1] != 768:
                raise ValueError(f"Expected CLIP image embedding dim 768, got {im_norm.shape[-1]}")
            sim = (im_norm * tx_norm).sum(dim=-1).cpu().tolist()
            for s in sim:
                s_float = float(s)
                if not math.isfinite(s_float):
                    raise FloatingPointError(f"Invalid non-finite CLIP score: {s_float}")
                all_scores.append(s_float)
        mean_clip = float(sum(all_scores) / len(all_scores)) if all_scores else 0.0
        return {"clip": all_scores, "clip_scores": all_scores, "mean_clip": mean_clip}
