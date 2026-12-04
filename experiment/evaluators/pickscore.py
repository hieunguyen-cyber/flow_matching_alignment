"""PickScore v1 evaluator scoring text-to-image human preference alignment."""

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


class PickScoreEvaluator(UnifiedMetricEvaluator):
    """PickScore v1 evaluator scoring text-to-image preference alignment."""

    def __init__(
        self,
        model_id: str = "yuvalkirstain/PickScore_v1",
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
        if self._is_loaded and self.model is not None and self.processor is not None:
            return
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as e:
            raise ImportError(
                "The 'transformers' package is required for PickScoreEvaluator. Install via `pip install transformers`."
            ) from e
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
            self.model.requires_grad_(False)
            self._is_loaded = True
        except Exception as e:
            raise RuntimeError(f"Failed to load PickScore model '{self.model_id}': {e}") from e

    def unload(self) -> None:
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
    def evaluate_batch(
        self,
        image_paths: List[str],
        prompts: List[str],
        batch_size: int = 16,
        **kwargs: Any,
    ) -> Dict[str, Union[float, List[float]]]:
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
            image_inputs = self.processor(
                images=chunk_images, padding=True, truncation=True, max_length=77, return_tensors="pt"
            )
            if hasattr(image_inputs, "to"):
                image_inputs = image_inputs.to(self.device)
            elif isinstance(image_inputs, dict):
                image_inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in image_inputs.items()}
            text_inputs = self.processor(
                text=chunk_prompts, padding=True, truncation=True, max_length=77, return_tensors="pt"
            )
            if hasattr(text_inputs, "to"):
                text_inputs = text_inputs.to(self.device)
            elif isinstance(text_inputs, dict):
                text_inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in text_inputs.items()}
            image_embs = self.model.get_image_features(**image_inputs)
            if hasattr(image_embs, "pooler_output") and image_embs.pooler_output is not None:
                image_embs = image_embs.pooler_output
            image_embs = F.normalize(image_embs, p=2, dim=-1)
            text_embs = self.model.get_text_features(**text_inputs)
            if hasattr(text_embs, "pooler_output") and text_embs.pooler_output is not None:
                text_embs = text_embs.pooler_output
            text_embs = F.normalize(text_embs, p=2, dim=-1)
            logit_scale = getattr(self.model, "logit_scale", None)
            scale_factor = logit_scale.exp() if logit_scale is not None else 1.0
            scores = (text_embs * image_embs).sum(dim=-1) * scale_factor
            score_list = scores.cpu().tolist()
            if isinstance(score_list, float):
                score_list = [score_list]
            for s in score_list:
                s_float = float(s)
                if not math.isfinite(s_float):
                    raise FloatingPointError(f"Non-finite PickScore encountered: {s_float}")
                all_scores.append(s_float)
        mean_ps = float(sum(all_scores) / len(all_scores)) if all_scores else 0.0
        return {"pickscore": all_scores, "pickscore_scores": all_scores, "mean_pickscore": mean_ps}
