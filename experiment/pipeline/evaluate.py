"""Decoupled sequential evaluation pipeline (CLIP, Aesthetic, HPSv2.1, PickScore, LPIPS)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from experiment.core.utils import artifact_hash, cleanup_vram, clear_vram, save_json
from experiment.setup import SessionState, require_hardware


def run_decoupled_evaluation(
    meta_list: List[Dict[str, Any]],
    evaluator_names: Sequence[str] = ("clip", "aesthetic", "hpsv2", "pickscore"),
    device: Optional[Union[str, Any]] = None,
    dry_run: bool = False,
    aesthetic_weights: Optional[Union[str, Path]] = None,
    clip_model_id: str = "openai/clip-vit-large-patch14",
    hps_version: str = "v2.1",
    pickscore_model_id: str = "yuvalkirstain/PickScore_v1",
) -> List[Dict[str, Any]]:
    """Evaluates generated images in decoupled sequential batches to prevent VRAM OOM."""
    import torch

    if not meta_list:
        return meta_list
    if dry_run:
        raise RuntimeError(
            "Synthetic score generation in dry-run mode has been permanently removed for scientific honesty. "
            "Evaluation metrics must be computed from genuine model inference on GPU."
        )
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if "clip" in evaluator_names or "aesthetic" in evaluator_names:
        print("[Phase 2] Evaluating CLIP and Aesthetic Predictor v2...")
        from experiment.core.rewards import resolve_aesthetic_weights
        from experiment.evaluators.aesthetic import AestheticEvaluator
        from experiment.evaluators.clip import CLIPEvaluator

        clip_eval = CLIPEvaluator(model_id=clip_model_id, device=dev)
        clip_eval.load()
        aes_eval: Optional[AestheticEvaluator] = None
        if "aesthetic" in evaluator_names:
            if aesthetic_weights is not None:
                resolved_aes: Path = Path(aesthetic_weights)
                if not resolved_aes.is_file():
                    raise FileNotFoundError(f"Aesthetic weights file not found: {resolved_aes}")
            elif os.environ.get("AESTHETIC_WEIGHTS_PATH"):
                resolved_aes = Path(os.environ["AESTHETIC_WEIGHTS_PATH"])
                if not resolved_aes.is_file():
                    raise FileNotFoundError(f"Aesthetic weights file not found: {resolved_aes}")
            else:
                resolved_aes = resolve_aesthetic_weights(None)
                if not Path(resolved_aes).is_file():
                    raise FileNotFoundError(f"Aesthetic weights file not found: {resolved_aes}")
            aes_eval = AestheticEvaluator(
                weights_path=resolved_aes,
                clip_model_id=clip_model_id,
                device=dev,
                clip_evaluator=clip_eval,
            )
            aes_eval.load()

        image_paths = [item["filepath"] for item in meta_list]
        prompts = [item["prompt"] for item in meta_list]
        chunk_size = 25
        for start_idx in range(0, len(meta_list), chunk_size):
            end_idx = min(start_idx + chunk_size, len(meta_list))
            chunk_meta = meta_list[start_idx:end_idx]
            chunk_paths = image_paths[start_idx:end_idx]
            chunk_prompts = prompts[start_idx:end_idx]
            clip_res = clip_eval.evaluate_batch(chunk_paths, chunk_prompts)
            chunk_clip_scores = clip_res.get("clip_scores") or clip_res.get("clip")
            if chunk_clip_scores is None:
                raise KeyError(
                    f"CLIP evaluator result missing required score key ('clip_scores' or 'clip'). "
                    f"Available keys: {list(clip_res.keys())}"
                )
            chunk_aes_scores: Optional[List[float]] = None
            if aes_eval is not None:
                aes_res = aes_eval.evaluate_batch(chunk_paths, chunk_prompts)
                chunk_aes_scores = aes_res.get("aesthetic_scores") or aes_res.get("aesthetic")
                if chunk_aes_scores is None:
                    raise KeyError(
                        f"Aesthetic evaluator result missing required score key ('aesthetic_scores' or 'aesthetic'). "
                        f"Available keys: {list(aes_res.keys())}"
                    )
            for k, item in enumerate(chunk_meta):
                cs = float(chunk_clip_scores[k])
                if not math.isfinite(cs):
                    raise FloatingPointError(f"Non-finite CLIP score for prompt {item['id']}")
                item["clip"] = cs
                if chunk_aes_scores is not None:
                    ascore = float(chunk_aes_scores[k])
                    if not math.isfinite(ascore):
                        raise FloatingPointError(f"Non-finite Aesthetic score for prompt {item['id']}")
                    item["aesthetic"] = ascore
        if aes_eval is not None:
            aes_eval.unload()
        clip_eval.unload()
        cleanup_vram()
        print("[Phase 2] CLIP and Aesthetic evaluation completed and memory unloaded.")

    if "hpsv2" in evaluator_names:
        print("[Phase 2] Evaluating HPSv2.1...")
        from experiment.evaluators.hpsv2 import HPSv2Evaluator

        hps_eval = HPSv2Evaluator(hps_version=hps_version, device=dev)
        hps_eval.load()
        image_paths = [item["filepath"] for item in meta_list]
        prompts = [item["prompt"] for item in meta_list]
        res = hps_eval.evaluate_batch(image_paths, prompts)
        hps_scores = res.get("hpsv2_scores") or res.get("hpsv2")
        if hps_scores is None:
            raise KeyError(
                f"HPSv2 evaluator result missing required score key ('hpsv2_scores' or 'hpsv2'). "
                f"Available keys: {list(res.keys())}"
            )
        for k, item in enumerate(meta_list):
            score = float(hps_scores[k])
            if not math.isfinite(score):
                raise FloatingPointError(f"Non-finite HPSv2 score for prompt {item['id']}")
            item["hpsv2"] = score
            item["hps_version"] = hps_version
        hps_eval.unload()
        cleanup_vram()
        print("[Phase 2] HPSv2 evaluation completed and memory unloaded.")

    if "pickscore" in evaluator_names:
        print("[Phase 2] Evaluating PickScore v1...")
        from experiment.evaluators.pickscore import PickScoreEvaluator

        pick_eval = PickScoreEvaluator(model_id=pickscore_model_id, device=dev)
        pick_eval.load()
        image_paths = [item["filepath"] for item in meta_list]
        prompts = [item["prompt"] for item in meta_list]
        res = pick_eval.evaluate_batch(image_paths, prompts)
        pick_scores = res.get("pickscore_scores") or res.get("pickscore")
        if pick_scores is None:
            raise KeyError(
                f"PickScore evaluator result missing required score key ('pickscore_scores' or 'pickscore'). "
                f"Available keys: {list(res.keys())}"
            )
        for k, item in enumerate(meta_list):
            ps = float(pick_scores[k])
            if not math.isfinite(ps):
                raise FloatingPointError(f"Non-finite PickScore for prompt {item['id']}")
            item["pickscore"] = ps
        pick_eval.unload()
        cleanup_vram()
        print("[Phase 2] PickScore evaluation completed and memory unloaded.")

    return meta_list


def execute_score(state: SessionState, method: str, seed: int) -> None:
    """Scores all 800 verified images for (method, seed) and saves metric + LPIPS JSON files."""
    from experiment.evaluators.lpips import score_lpips_diversity

    cfg = state.config
    require_hardware(cfg)
    root = cfg.run_root / f"seed_{seed}"
    path = root / "images" / method / "generation_manifest.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj["native_protocol"] != state.protocol_hash:
        raise ValueError("Generation protocol mismatch")
    for row in obj["rows"]:
        if artifact_hash(row["filepath"]) != row["image_sha256"]:
            raise ValueError("Image hash mismatch")
    try:
        rows = run_decoupled_evaluation(
            obj["rows"],
            evaluator_names=cfg.protocol["metrics"],
            device=str(cfg.aux_device),
            dry_run=False,
        )
        save_json(root / "scores" / f"{method}.json", {"generation_sha256": artifact_hash(path), "rows": rows})
        diversity = score_lpips_diversity(obj["rows"], device=str(cfg.aux_device))
        save_json(root / "scores" / f"{method}_lpips.json", {"rows": diversity})
    finally:
        clear_vram(f"After scoring {method}")
