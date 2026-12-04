"""LAION Aesthetic Predictor v2 MLP and evaluator."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from PIL import Image
from tqdm.auto import tqdm

from experiment.evaluators.base import UnifiedMetricEvaluator
from experiment.evaluators.clip import CLIPEvaluator


class AestheticPredictorV2(nn.Module):
    """LAION Aesthetic Predictor v2 5-layer MLP model on top of 768-dim CLIP embeddings."""

    def __init__(self, input_dim: int = 768) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
        self.eval()
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != 768:
            raise ValueError(f"AestheticPredictorV2 requires 768-dim embeddings, got shape {x.shape}")
        return self.layers(x)

    @classmethod
    def from_pretrained(
        cls,
        weights_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "AestheticPredictorV2":
        """Loads weights from .pth file, stripping potential 'layers.' prefix."""
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"LAION Aesthetic Predictor weights not found at: {path}. "
                "Download sac+logos+ava1-l14-linearMSE.pth before evaluation."
            )
        model = cls(input_dim=768)
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        cleaned_sd = {k.removeprefix("layers."): v for k, v in state_dict.items()}
        model.layers.load_state_dict(cleaned_sd, strict=True)
        if device is not None:
            model = model.to(device)
        model.eval()
        model.requires_grad_(False)
        return model


class AestheticEvaluator(UnifiedMetricEvaluator):
    """End-to-end evaluator for LAION Aesthetic Score v2."""

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        clip_model_id: str = "openai/clip-vit-large-patch14",
        device: Optional[Union[str, torch.device]] = None,
        clip_evaluator: Optional[CLIPEvaluator] = None,
        custom_mlp: Optional[AestheticPredictorV2] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.clip_model_id = clip_model_id
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        self.clip_evaluator = clip_evaluator
        self._owns_clip = clip_evaluator is None
        self.mlp_model = custom_mlp
        self._is_loaded = custom_mlp is not None

    def load(self) -> None:
        if not self._is_loaded or self.mlp_model is None:
            if self.weights_path is None:
                raise ValueError("weights_path must be specified to load AestheticPredictorV2.")
            self.mlp_model = AestheticPredictorV2.from_pretrained(self.weights_path, device=self.device)
            self._is_loaded = True
        if self.clip_evaluator is None:
            self.clip_evaluator = CLIPEvaluator(model_id=self.clip_model_id, device=self.device)
            self.clip_evaluator.load()

    def unload(self) -> None:
        if hasattr(self, "mlp_model") and self.mlp_model is not None:
            del self.mlp_model
            self.mlp_model = None
        self._is_loaded = False
        if self._owns_clip and self.clip_evaluator is not None:
            self.clip_evaluator.unload()
            self.clip_evaluator = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def evaluate_embeddings(self, normalized_image_embeds: torch.Tensor) -> List[float]:
        if not self._is_loaded or self.mlp_model is None:
            self.load()
        if normalized_image_embeds.shape[-1] != 768:
            raise ValueError(f"Expected 768-dim embeddings, got shape {normalized_image_embeds.shape}")
        inp = normalized_image_embeds.to(self.device, dtype=torch.float32)
        raw_scores = self.mlp_model(inp).squeeze(-1).cpu().tolist()
        if isinstance(raw_scores, float):
            raw_scores = [raw_scores]
        scores: List[float] = []
        for s in raw_scores:
            s_float = float(s)
            if not math.isfinite(s_float):
                raise FloatingPointError(f"Non-finite aesthetic score encountered: {s_float}")
            scores.append(s_float)
        return scores

    @torch.inference_mode()
    def evaluate_batch(
        self,
        image_paths: List[str],
        prompts: Optional[List[str]] = None,
        batch_size: int = 25,
        **kwargs: Any,
    ) -> Dict[str, Union[float, List[float]]]:
        if len(image_paths) == 0:
            raise ValueError("image_paths cannot be empty")
        if not self._is_loaded or self.mlp_model is None:
            self.load()
        all_scores: List[float] = []
        for start_idx in tqdm(range(0, len(image_paths), batch_size), desc="Metric batches", unit="batch", leave=False):
            chunk_paths = image_paths[start_idx : start_idx + batch_size]
            chunk_images = []
            for p in chunk_paths:
                path_obj = Path(p)
                if not path_obj.is_file():
                    raise FileNotFoundError(f"Image not found: {p}")
                chunk_images.append(Image.open(path_obj).convert("RGB"))
            im_norm = self.clip_evaluator.encode_images(chunk_images)
            chunk_scores = self.evaluate_embeddings(im_norm)
            all_scores.extend(chunk_scores)
        mean_aes = float(sum(all_scores) / len(all_scores)) if all_scores else 0.0
        return {"aesthetic": all_scores, "aesthetic_scores": all_scores, "mean_aesthetic": mean_aes}
