"""Evaluator wrapper for official HPSv2.1 human preference benchmark."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from PIL import Image
from tqdm.auto import tqdm

from experiment.evaluators.base import UnifiedMetricEvaluator


class HPSv2Evaluator(UnifiedMetricEvaluator):
    """Evaluator wrapper for official HPSv2.1 preference benchmark."""

    def __init__(
        self,
        hps_version: str = "v2.1",
        device: Optional[Union[str, torch.device]] = None,
        custom_score_fn: Optional[Any] = None,
    ) -> None:
        self.hps_version = hps_version
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        self.custom_score_fn = custom_score_fn
        self._hpsv2_module = None
        self._model = None
        self._preprocess_val = None
        self._tokenizer = None
        self._checkpoint_loaded = False
        self._is_loaded = custom_score_fn is not None

    def load(self) -> None:
        """Loads hpsv2 package and checkpoint once into memory."""
        if self._is_loaded:
            return
        try:
            import urllib.request

            import hpsv2
            import hpsv2.img_score as scr
            import huggingface_hub
            from hpsv2.utils import hps_version_map, root_path

            hpsv2_target = Path(hpsv2.__file__).parent / "src" / "open_clip" / "bpe_simple_vocab_16e6.txt.gz"
            if not hpsv2_target.exists():
                hpsv2_target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    urllib.request.urlretrieve(
                        "https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz",
                        str(hpsv2_target),
                    )
                except Exception as dl_err:
                    print(f"Warning: could not download HPSv2 BPE vocab directly: {dl_err}")
            scr.initialize_model()
            if not getattr(self, "_checkpoint_loaded", False):
                scr.model_dict["model"].to(self.device)
                gc.collect()
                if not Path(root_path).exists():
                    Path(root_path).mkdir(parents=True, exist_ok=True)
                cp = huggingface_hub.hf_hub_download("xswu/HPSv2", hps_version_map[self.hps_version])
                try:
                    checkpoint = torch.load(cp, map_location="cpu", weights_only=False)
                except TypeError:
                    checkpoint = torch.load(cp, map_location="cpu")
                scr.model_dict["model"].load_state_dict(checkpoint["state_dict"])
                del checkpoint
                gc.collect()
                scr.model_dict["model"].eval()
                self._checkpoint_loaded = True
            self._model = scr.model_dict["model"]
            self._preprocess_val = scr.model_dict["preprocess_val"]
            self._tokenizer = scr.get_tokenizer("ViT-H-14")
            self._hpsv2_module = hpsv2
            self._is_loaded = True
        except ImportError as e:
            raise ImportError(
                "The 'hpsv2' package is required for HPSv2Evaluator. Install via `pip install --no-deps hpsv2==1.2.0`."
            ) from e

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._preprocess_val = None
        self._checkpoint_loaded = False
        try:
            import hpsv2.img_score as scr

            scr.model_dict.clear()
        except Exception:
            pass
        self._hpsv2_module = None
        self._is_loaded = self.custom_score_fn is not None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def evaluate_batch(
        self,
        image_paths: List[str],
        prompts: List[str],
        batch_size: int = 25,
        **kwargs: Any,
    ) -> Dict[str, Union[float, List[float]]]:
        if len(image_paths) != len(prompts):
            raise ValueError(f"Length mismatch: {len(image_paths)} images vs {len(prompts)} prompts")
        if len(image_paths) == 0:
            raise ValueError("image_paths cannot be empty")
        if not self._is_loaded:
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
            if self.custom_score_fn is not None:
                scores = self.custom_score_fn(chunk_images, chunk_prompts, hps_version=self.hps_version)
            else:
                t_imgs = torch.stack([self._preprocess_val(img) for img in chunk_images]).to(self.device)
                t_texts = self._tokenizer([str(pr) for pr in chunk_prompts]).to(self.device)
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        outputs = self._model(t_imgs, t_texts)
                else:
                    outputs = self._model(t_imgs, t_texts)
                image_features, text_features = outputs["image_features"], outputs["text_features"]
                scores = (image_features * text_features).sum(dim=-1).detach().cpu().tolist()
                if isinstance(scores, float):
                    scores = [scores]
            if len(scores) != len(chunk_images):
                raise ValueError(f"hpsv2 returned {len(scores)} scores for {len(chunk_images)} images")
            for s in scores:
                s_float = float(s)
                if not math.isfinite(s_float):
                    raise FloatingPointError(f"Non-finite HPSv2 score returned: {s_float}")
                all_scores.append(s_float)
        mean_hps = float(sum(all_scores) / len(all_scores)) if all_scores else 0.0
        return {"hpsv2": all_scores, "hpsv2_scores": all_scores, "mean_hpsv2": mean_hps}
