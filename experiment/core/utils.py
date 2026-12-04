"""Shared I/O, hashing, VRAM cleanup, seeding, prompt validation, and adapter verification."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    import torch


def sha256_file(filepath: Union[str, Path]) -> str:
    """Computes SHA-256 checksum of a file on disk."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for sha256: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def artifact_hash(path: Union[str, Path]) -> str:
    """Computes SHA-256 digest of an artifact file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_key(prompt: str) -> str:
    """Deterministic SHA-256 key for a prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def save_json(path: Union[str, Path], data: Any) -> None:
    """Atomically writes JSON without NaN/Inf values."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(target)


def normalized_prompt(text: str) -> str:
    """Normalizes a prompt for case-insensitive whitespace-invariant deduplication."""
    return " ".join(text.casefold().split())


def validate_splits(splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, int]:
    """Ensures splits are non-empty, have unique IDs, and zero normalized prompt overlap."""
    seen: Dict[str, str] = {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"{split} is empty")
        ids = set()
        for row in rows:
            pid = str(row["id"])
            prompt = str(row["prompt"]).strip()
            if not prompt or pid in ids:
                raise ValueError(f"empty prompt or duplicate id in {split}: {pid}")
            ids.add(pid)
            key = normalized_prompt(prompt)
            if key in seen:
                raise ValueError(f"prompt overlap or duplicate: {seen[key]} and {split}")
            seen[key] = split
    return {name: len(rows) for name, rows in splits.items()}


def cleanup_vram(*objs: Any) -> None:
    """Drops references, runs Python GC, and empties CUDA allocator caches."""
    import torch

    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def clear_vram(label: str = "cleanup") -> None:
    """Synchronizes and clears caches on all CUDA devices and logs memory usage."""
    import torch

    gc.collect()
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            torch.cuda.synchronize(index)
            torch.cuda.empty_cache()
    stats = {
        i: {
            "allocated_GiB": round(torch.cuda.memory_allocated(i) / (2**30), 3),
            "reserved_GiB": round(torch.cuda.memory_reserved(i) / (2**30), 3),
        }
        for i in range(torch.cuda.device_count())
    }
    print(label, stats, flush=True)


def seed_all(seed: int) -> None:
    """Seeds Python random, PyTorch CPU, and all CUDA RNGs."""
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def enable_sdpa() -> None:
    """Enables Flash, memory-efficient, and math SDPA kernels on CUDA when available."""
    import torch

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)


def resolve_device_and_dtype(
    device: Optional[Union[str, "torch.device"]] = None,
    dtype: Optional["torch.dtype"] = None,
) -> Tuple["torch.device", "torch.dtype"]:
    """Resolves runtime device and preferred precision."""
    import torch

    if device is not None:
        dev = torch.device(device)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is not None:
        run_dtype = dtype
    elif dev.type == "cuda":
        run_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        run_dtype = torch.float32
    return dev, run_dtype


def assert_nonzero_adapter_or_sidecar(
    variant: str,
    denoiser: Optional[Any] = None,
    steering_model: Optional[Any] = None,
) -> None:
    """Fails closed if a trained LoRA adapter or sidecar checkpoint has zero/non-finite drift weights."""
    import torch

    v_norm = variant.strip().lower()
    if v_norm in ("rect_flow", "flow_dpo", "flow_grpo", "dgpo"):
        if denoiser is None:
            raise ValueError(f"Denoiser is required to verify LoRA weights for '{variant}'")
        lora_a_params = []
        lora_b_params = []
        for pname, param in denoiser.named_parameters():
            if ".lora_A" in pname or pname.endswith("lora_A"):
                lora_a_params.append(param)
            elif ".lora_B" in pname or pname.endswith("lora_B"):
                lora_b_params.append(param)
        if not lora_a_params or not lora_b_params:
            raise ValueError(f"No LoRA parameters found on denoiser for trained variant '{variant}'")
        for param in lora_a_params + lora_b_params:
            if not torch.isfinite(param).all():
                raise ValueError(f"Non-finite LoRA parameter detected for '{variant}'")
        a_norm = sum(float(p.detach().float().norm().item()) for p in lora_a_params)
        if a_norm <= 1e-12:
            raise ValueError(f"Zero-drift LoRA checkpoint detected for '{variant}': lora_A norm={a_norm}")
        b_norm = sum(float(p.detach().float().norm().item()) for p in lora_b_params)
        if b_norm <= 1e-12:
            raise ValueError(f"Zero-drift LoRA checkpoint detected for '{variant}': lora_B norm={b_norm}")
        for mname, mod in denoiser.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                alpha_val = getattr(mod, "alpha", None)
                if isinstance(alpha_val, (int, float)) and not isinstance(alpha_val, bool):
                    if not math.isfinite(float(alpha_val)) or abs(float(alpha_val)) <= 1e-12:
                        raise ValueError(
                            f"Zero-alpha LoRA checkpoint detected for '{variant}' at '{mname}': alpha={alpha_val}"
                        )
                scale_val = getattr(mod, "scale", None)
                if isinstance(scale_val, (int, float)) and not isinstance(scale_val, bool):
                    if not math.isfinite(float(scale_val)) or abs(float(scale_val)) <= 1e-12:
                        raise ValueError(
                            f"Zero-scale LoRA checkpoint detected for '{variant}' at '{mname}': scale={scale_val}"
                        )
    elif v_norm in ("tdp", "tpd", "tpd_v4"):
        sidecar = getattr(steering_model, "sidecar", None)
        out_layer = getattr(sidecar, "output", None) or getattr(sidecar, "conv_out", None)
        if out_layer is None or not hasattr(out_layer, "weight"):
            raise ValueError(f"Missing sidecar output layer for '{variant}'")
        if not torch.isfinite(out_layer.weight).all():
            raise ValueError(f"Non-finite sidecar output weights detected for '{variant}'")
        out_norm = float(out_layer.weight.detach().float().norm().item())
        if out_norm <= 1e-12:
            raise ValueError(f"Zero-drift sidecar detected for '{variant}': output weight norm={out_norm}")
    elif v_norm in ("sr_flow_r2", "sr_flow_regime2"):
        sidecar = getattr(steering_model, "sidecar", None)
        out_layer = getattr(sidecar, "proj_out", None) or getattr(sidecar, "conv_out", None)
        if out_layer is None or not hasattr(out_layer, "weight"):
            raise ValueError(f"Missing sidecar proj_out layer for '{variant}'")
        if not torch.isfinite(out_layer.weight).all():
            raise ValueError(f"Non-finite sidecar proj_out weights detected for '{variant}'")
        out_norm = float(out_layer.weight.detach().float().norm().item())
        if out_norm <= 1e-12:
            raise ValueError(f"Zero-drift sidecar detected for '{variant}': proj_out weight norm={out_norm}")
