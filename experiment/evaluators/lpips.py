"""Perceptual sample diversity evaluator using AlexNet LPIPS backbone."""

from __future__ import annotations

import gc
import math
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from PIL import Image

from experiment.core.utils import normalized_prompt, sha256_file
from experiment.evaluators.base import UnifiedMetricEvaluator, load_and_preprocess_image


class LPIPSEvaluator(UnifiedMetricEvaluator):
    """Perceptual sample diversity evaluator using AlexNet LPIPS backbone."""

    def __init__(
        self,
        net: str = "alex",
        device: Optional[Union[str, torch.device]] = None,
        custom_lpips_fn: Optional[Any] = None,
    ) -> None:
        self.net = net
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        self.loss_fn = custom_lpips_fn
        self._is_loaded = custom_lpips_fn is not None

    def load(self) -> None:
        if self._is_loaded and self.loss_fn is not None:
            return
        try:
            import lpips
        except ImportError as e:
            raise ImportError(
                "The 'lpips' package is required for LPIPSEvaluator. Install via `pip install lpips`."
            ) from e
        try:
            self.loss_fn = lpips.LPIPS(net=self.net).to(self.device).eval()
            self.loss_fn.requires_grad_(False)
            self._is_loaded = True
        except Exception as e:
            raise RuntimeError(f"Failed to load LPIPS model with net='{self.net}': {e}") from e

    def unload(self) -> None:
        if hasattr(self, "loss_fn") and self.loss_fn is not None:
            del self.loss_fn
            self.loss_fn = None
        self._is_loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def compute_pairwise_distance(
        self,
        img1: Union[str, Path, Image.Image, torch.Tensor],
        img2: Union[str, Path, Image.Image, torch.Tensor],
    ) -> float:
        if not self._is_loaded or self.loss_fn is None:
            self.load()
        t1 = load_and_preprocess_image(img1).to(self.device)
        t2 = load_and_preprocess_image(img2).to(self.device)
        dist = self.loss_fn(t1, t2).item()
        if not math.isfinite(dist):
            raise FloatingPointError(f"Non-finite LPIPS distance encountered: {dist}")
        return float(dist)

    compute_pairwise = compute_pairwise_distance

    @torch.inference_mode()
    def compute_diversity_for_seed_group(
        self,
        images: List[Union[str, Path, Image.Image, torch.Tensor]],
    ) -> float:
        k = len(images)
        if k < 2:
            raise ValueError(f"Pairwise diversity requires at least K=2 images, got K={k}")
        if not self._is_loaded or self.loss_fn is None:
            self.load()
        pairs = list(combinations(range(k), 2))
        pair_distances = [self.compute_pairwise_distance(images[i], images[j]) for i, j in pairs]
        return float(sum(pair_distances) / len(pairs))

    @torch.inference_mode()
    def evaluate_batch(
        self,
        image_paths: List[str],
        prompts: List[str],
        prompt_ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Union[float, List[float]]]:
        if len(image_paths) != len(prompts):
            raise ValueError(f"Length mismatch: {len(image_paths)} images vs {len(prompts)} prompts")
        if len(image_paths) == 0:
            raise ValueError("image_paths cannot be empty")
        groups: Dict[str, List[str]] = {}
        for idx, (path, prompt) in enumerate(zip(image_paths, prompts)):
            key = prompt_ids[idx] if prompt_ids and idx < len(prompt_ids) else prompt
            groups.setdefault(key, []).append(path)
        diversities: List[float] = []
        for key, group_imgs in groups.items():
            if len(group_imgs) >= 2:
                diversities.append(self.compute_diversity_for_seed_group(group_imgs))
            else:
                raise ValueError(
                    f"Prompt '{key}' only has {len(group_imgs)} image; minimum 2 seeds required for diversity."
                )
        mean_div = float(sum(diversities) / len(diversities)) if diversities else 0.0
        return {
            "lpips_diversity": diversities,
            "mean_lpips_diversity": mean_div,
            "dataset_diversity": mean_div,
        }


def score_lpips_diversity(
    rows: List[Dict[str, Any]],
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Computes per-prompt LPIPS diversity across all verified generated seeds."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["id"]), []).append(row)
    if not groups:
        raise ValueError("No images to evaluate")
    evaluator = LPIPSEvaluator(net="alex", device=device)
    results: List[Dict[str, Any]] = []
    try:
        for pid, group in groups.items():
            if len(group) < 2 or len({(x["seed"], x.get("sample_index", 0)) for x in group}) != len(group):
                raise ValueError(f"Prompt {pid} requires at least two distinct generated samples")
            if len({normalized_prompt(x["prompt"]) for x in group}) != 1:
                raise ValueError(f"Prompt ID {pid} maps to multiple texts")
            for row in group:
                path = Path(row["filepath"])
                if not path.is_file() or (row.get("image_sha256") and sha256_file(path) != row["image_sha256"]):
                    raise ValueError(f"Missing or changed image: {path}")
            results.append(
                {
                    "id": pid,
                    "prompt": group[0]["prompt"],
                    "lpips_diversity": evaluator.compute_diversity_for_seed_group(
                        [x["filepath"] for x in group]
                    ),
                }
            )
    finally:
        evaluator.unload()
    return results
