"""Pure-PyTorch LoRA adapters, SD3.5 denoiser wrapper, and unified checkpoint I/O."""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SD35_LORA_TARGET_MODULES: List[str] = [
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "add_q_proj",
    "add_k_proj",
    "add_v_proj",
    "to_add_out",
]


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper around nn.Linear."""

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 4.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.lora_A = nn.Parameter(
            torch.randn(rank, in_f, device=base_linear.weight.device, dtype=torch.float32)
            * (1.0 / math.sqrt(rank))
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_f, rank, device=base_linear.weight.device, dtype=torch.float32)
        )
        self.scale = float(alpha) / float(rank)
        self.enabled = True

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_A.float()), self.lora_B.float()) * self.scale
        return out + delta.to(out.dtype)


@contextmanager
def disable_lora(model: nn.Module) -> Generator[None, None, None]:
    """Context manager for zero-memory evaluation of the frozen reference model.

    Temporarily disables LoRA adapters within the with-block for:
    - PEFT PeftModel (`model.disable_adapter()` / `model.base_model.disable_adapter()`)
    - Wrapper modules exposing `.disable_adapter()` (e.g., `SD35DenoiserWrapper`)
    - Pure-PyTorch `LoRALinear` (`enabled = False` / restored)
    - Mock modules with numeric `scaling` or boolean `disable_adapters`
    """
    if hasattr(model, "disable_adapter") and callable(getattr(model, "disable_adapter")):
        with model.disable_adapter():
            yield
    elif (
        hasattr(model, "base_model")
        and hasattr(model.base_model, "disable_adapter")
        and callable(getattr(model.base_model, "disable_adapter"))
    ):
        with model.base_model.disable_adapter():
            yield
    else:
        original_enabled: Dict[str, bool] = {}
        original_scales: Dict[str, Union[int, float]] = {}
        original_enable_adapters: Dict[str, bool] = {}
        original_disable_adapters: Dict[str, bool] = {}
        try:
            for name, module in model.named_modules():
                if hasattr(module, "enabled") and hasattr(module, "lora_A"):
                    enabled_val = getattr(module, "enabled")
                    if isinstance(enabled_val, bool):
                        original_enabled[name] = enabled_val
                        module.enabled = False
                elif hasattr(module, "scaling"):
                    scaling_val = getattr(module, "scaling")
                    if isinstance(scaling_val, (int, float)) and not isinstance(scaling_val, bool):
                        original_scales[name] = scaling_val
                        module.scaling = 0.0
                if (
                    name not in original_enabled
                    and name not in original_scales
                    and hasattr(module, "disable_adapters")
                ):
                    da_val = getattr(module, "disable_adapters")
                    if isinstance(da_val, bool):
                        if hasattr(module, "enable_adapters") and callable(getattr(module, "enable_adapters")):
                            original_enable_adapters[name] = da_val
                            module.enable_adapters(enabled=False)
                        else:
                            prop = getattr(type(module), "disable_adapters", None)
                            if not isinstance(prop, property) or prop.fset is not None:
                                original_disable_adapters[name] = da_val
                                module.disable_adapters = True
            yield
        finally:
            for name, module in model.named_modules():
                if name in original_enabled:
                    module.enabled = original_enabled[name]
                elif name in original_scales:
                    module.scaling = original_scales[name]
                elif name in original_enable_adapters:
                    module.enable_adapters(enabled=not original_enable_adapters[name])
                elif name in original_disable_adapters:
                    module.disable_adapters = original_disable_adapters[name]


class SD35DenoiserWrapper(nn.Module):
    """Bridges baseline adapters ``model(x, sigma, context)`` to Diffusers ``SD3Transformer2DModel``."""

    def __init__(
        self,
        transformer: nn.Module,
        cfg_scale: float = 1.0,
        timestep_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.cfg_scale = float(cfg_scale)
        self.timestep_scale = float(timestep_scale)

    @contextmanager
    def disable_adapter(self) -> Generator[None, None, None]:
        with disable_lora(self.transformer):
            yield

    @staticmethod
    def _first_present(context: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[Tensor]:
        for key in keys:
            val = context.get(key)
            if val is not None:
                return val
        return None

    def _normalize_timestep(
        self,
        sigma: Union[float, int, Tensor],
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        if isinstance(sigma, Tensor):
            t = sigma.to(device=device, dtype=torch.float32)
            if t.ndim == 0:
                t_vec = t.reshape(1).expand(batch_size)
            else:
                t_flat = t.reshape(-1)
                if t_flat.numel() == 1:
                    t_vec = t_flat.expand(batch_size)
                elif t_flat.numel() == batch_size:
                    t_vec = t_flat
                else:
                    raise ValueError(
                        f"sigma tensor has {t_flat.numel()} elements, expected 1 or batch_size={batch_size}"
                    )
        else:
            t_vec = torch.full((batch_size,), float(sigma), device=device, dtype=torch.float32)
        return t_vec * self.timestep_scale

    @staticmethod
    def _broadcast_and_cast(
        tensor: Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> Tensor:
        if not isinstance(tensor, Tensor):
            raise TypeError(f"Expected torch.Tensor for '{name}', got {type(tensor).__name__}")
        if tensor.shape[0] == 1 and batch_size > 1:
            tensor = tensor.expand(batch_size, *tensor.shape[1:])
        elif tensor.shape[0] != batch_size:
            raise ValueError(
                f"Context tensor '{name}' batch size {tensor.shape[0]} does not match x batch size {batch_size}"
            )
        return tensor.to(device=device, dtype=dtype)

    def forward(
        self,
        x: Tensor,
        sigma: Union[float, int, Tensor],
        context: Optional[Dict[str, Any]] = None,
    ) -> Tensor:
        if context is None or not isinstance(context, dict):
            raise ValueError("SD35DenoiserWrapper requires a non-None context dictionary")
        ehs = self._first_present(context, ("encoder_hidden_states", "seq_text", "prompt_embeds"))
        pooled = self._first_present(context, ("pooled_projections", "pooled_text", "pooled_prompt_embeds"))
        if ehs is None or pooled is None:
            raise KeyError(
                "SD35DenoiserWrapper context must provide 'encoder_hidden_states' and 'pooled_projections'"
            )
        uncond_ehs = self._first_present(
            context, ("uncond_encoder_hidden_states", "uncond_seq_text", "negative_prompt_embeds")
        )
        uncond_pooled = self._first_present(
            context, ("uncond_pooled_projections", "uncond_pooled_text", "negative_pooled_prompt_embeds")
        )
        try:
            model_dtype = next(self.transformer.parameters()).dtype
        except StopIteration:
            model_dtype = x.dtype
        batch_size = x.shape[0]
        device = x.device
        t_vec = self._normalize_timestep(sigma, batch_size, device)
        x_in = x.to(dtype=model_dtype)
        if torch.is_grad_enabled() and not x_in.requires_grad:
            x_in = x_in.detach().requires_grad_(True)
        ehs_in = self._broadcast_and_cast(ehs, batch_size, device, model_dtype, "encoder_hidden_states")
        pooled_in = self._broadcast_and_cast(pooled, batch_size, device, model_dtype, "pooled_projections")
        cfg = float(context.get("cfg_scale", self.cfg_scale))
        if uncond_ehs is not None and uncond_pooled is not None and abs(cfg - 1.0) > 1e-6:
            u_ehs_in = self._broadcast_and_cast(
                uncond_ehs, batch_size, device, model_dtype, "uncond_encoder_hidden_states"
            )
            u_pooled_in = self._broadcast_and_cast(
                uncond_pooled, batch_size, device, model_dtype, "uncond_pooled_projections"
            )
            pred = self.transformer(
                hidden_states=torch.cat([x_in, x_in], dim=0),
                timestep=torch.cat([t_vec, t_vec], dim=0),
                encoder_hidden_states=torch.cat([u_ehs_in, ehs_in], dim=0),
                pooled_projections=torch.cat([u_pooled_in, pooled_in], dim=0),
                return_dict=False,
            )[0]
            v_uncond, v_cond = pred.chunk(2, dim=0)
            v = v_uncond + cfg * (v_cond - v_uncond)
        else:
            v = self.transformer(
                hidden_states=x_in,
                timestep=t_vec,
                encoder_hidden_states=ehs_in,
                pooled_projections=pooled_in,
                return_dict=False,
            )[0]
        return v.to(dtype=x.dtype)


def enable_grad_checkpointing_for_lora(transformer: nn.Module) -> None:
    """Enables gradient checkpointing and ensures input activations require grad for LoRA backprop."""
    if hasattr(transformer, "enable_gradient_checkpointing"):
        try:
            transformer.enable_gradient_checkpointing()
        except Exception:
            pass
    if hasattr(transformer, "enable_input_require_grads"):
        try:
            transformer.enable_input_require_grads()
            return
        except Exception:
            pass
    pos_embed = getattr(transformer, "pos_embed", None)
    if isinstance(pos_embed, nn.Module) and not getattr(transformer, "_sd35_input_req_grad_hooked", False):

        def _make_inputs_require_grad(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            if torch.is_grad_enabled() and isinstance(output, Tensor) and not output.requires_grad:
                return output.requires_grad_(True)
            return output

        pos_embed.register_forward_hook(_make_inputs_require_grad)
        transformer._sd35_input_req_grad_hooked = True


def inject_sd35_lora_adapters(
    transformer: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: Optional[Sequence[str]] = None,
) -> List[nn.Parameter]:
    """Wraps SD3.5 MMDiT attention linear projections with pure-PyTorch `LoRALinear`."""
    suffixes = tuple(target_modules or SD35_LORA_TARGET_MODULES)
    lora_params: List[nn.Parameter] = []
    for name, module in list(transformer.named_modules()):
        if isinstance(module, LoRALinear):
            lora_params.extend([module.lora_A, module.lora_B])
            continue
        if isinstance(module, nn.Linear) and any(
            name == sfx or name.endswith(f".{sfx}") for sfx in suffixes
        ):
            wrapped = LoRALinear(module, rank=rank, alpha=alpha)
            if "." in name:
                parent_name, child_name = name.rsplit(".", 1)
                parent = transformer.get_submodule(parent_name)
                setattr(parent, child_name, wrapped)
            else:
                setattr(transformer, name, wrapped)
            lora_params.extend([wrapped.lora_A, wrapped.lora_B])
    if not lora_params:
        raise RuntimeError(f"No SD3.5 target modules matched {suffixes} for LoRA injection")
    return lora_params


def extract_sd35_lora_state_dict(transformer: nn.Module) -> Dict[str, Tensor]:
    """Extracts CPU float32 `lora_A` and `lora_B` tensors from `LoRALinear` modules."""
    sd: Dict[str, Tensor] = {}
    for name, module in transformer.named_modules():
        if isinstance(module, LoRALinear):
            sd[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
            sd[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    return sd


def compute_lora_b_norm(transformer: nn.Module) -> float:
    """Computes total L2 norm across all `lora_B` parameters."""
    return float(
        sum(
            p.detach().float().norm().item()
            for name, p in transformer.named_parameters()
            if ".lora_B" in name or name.endswith("lora_B")
        )
    )


def save_unified_lora_checkpoint(
    transformer: nn.Module,
    ckpt_path: Path,
    *,
    method: str,
    model_id: str,
    rank: int,
    alpha: float,
    target_modules: Sequence[str],
    fmt: str = "sd35_lora_v1",
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Saves LoRA adapter weights and metadata in the unified checkpoint format."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": fmt,
        "lora_state_dict": extract_sd35_lora_state_dict(transformer),
        "rank": int(rank),
        "alpha": float(alpha),
        "target_modules": list(target_modules),
        "family": "sd35",
        "method": method,
        "model_id": model_id,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, ckpt_path)
    return ckpt_path


def normalize_lora_state_dict(raw_sd: Dict[str, Any]) -> Dict[str, Tuple[Tensor, Tensor]]:
    """Normalizes both LoRALinear and PEFT LoRA state dicts into {module_path: (lora_A, lora_B)}."""
    if not isinstance(raw_sd, dict):
        raise ValueError("LoRA checkpoint state dict must be a mapping")
    a_map: Dict[str, Tensor] = {}
    b_map: Dict[str, Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        if not isinstance(tensor, Tensor):
            continue
        key = str(raw_key)
        if key.startswith("base_model.model."):
            key = key[len("base_model.model.") :]
        if key.endswith(".lora_A"):
            a_map[key[: -len(".lora_A")]] = tensor
        elif key.endswith(".lora_B"):
            b_map[key[: -len(".lora_B")]] = tensor
        elif ".lora_A." in key and key.endswith(".weight"):
            a_map[key.split(".lora_A.", 1)[0]] = tensor
        elif ".lora_B." in key and key.endswith(".weight"):
            b_map[key.split(".lora_B.", 1)[0]] = tensor
    if not a_map and not b_map:
        raise ValueError("No LoRA adapter weights (lora_A / lora_B) found in checkpoint")
    if set(a_map) != set(b_map):
        missing_b = sorted(set(a_map) - set(b_map))
        missing_a = sorted(set(b_map) - set(a_map))
        raise ValueError(
            f"Unpaired LoRA weights in checkpoint: missing_B={missing_b}, missing_A={missing_a}"
        )
    return {mod: (a_map[mod], b_map[mod]) for mod in sorted(a_map)}


def load_unified_lora_checkpoint(
    denoiser: nn.Module,
    ckpt_path: Union[str, Path],
    expected_variant: Optional[str] = None,
    expected_family: Optional[str] = None,
) -> Dict[str, Any]:
    """Loads LoRALinear or PEFT LoRA weights onto any matching nn.Linear submodules of denoiser."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA checkpoint file not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict):
        if (
            expected_family
            and ckpt.get("family")
            and str(ckpt["family"]).strip().lower() != expected_family.strip().lower()
        ):
            raise ValueError(
                f"Checkpoint family {ckpt['family']!r} does not match evaluation pipeline {expected_family!r}"
            )
        if (
            expected_variant
            and ckpt.get("method") is not None
            and str(ckpt["method"]).strip().lower() != expected_variant.strip().lower()
        ):
            raise ValueError(
                f"Checkpoint method {ckpt['method']!r} does not match requested variant {expected_variant!r}"
            )
        raw_sd = ckpt.get("lora_state_dict") or ckpt.get("peft_state_dict") or ckpt.get("state_dict") or ckpt
    else:
        raw_sd = ckpt
    pairs = normalize_lora_state_dict(raw_sd)
    first_a, _ = next(iter(pairs.values()))
    if isinstance(ckpt, dict):
        rank = int(ckpt.get("rank", ckpt.get("r", first_a.shape[0])))
        alpha = float(ckpt.get("alpha", ckpt.get("lora_alpha", rank)))
    else:
        rank = int(first_a.shape[0])
        alpha = float(rank)
    for mod_path, (a_t, b_t) in pairs.items():
        mod = denoiser.get_submodule(mod_path)
        if isinstance(mod, LoRALinear):
            wrapped = LoRALinear(mod.base, rank=rank, alpha=alpha)
        elif isinstance(mod, nn.Linear):
            wrapped = LoRALinear(mod, rank=rank, alpha=alpha)
        else:
            raise TypeError(f"Module '{mod_path}' is {type(mod).__name__}, expected nn.Linear or LoRALinear")
        if "." in mod_path:
            parent_name, child_name = mod_path.rsplit(".", 1)
            parent = denoiser.get_submodule(parent_name)
            setattr(parent, child_name, wrapped)
        else:
            setattr(denoiser, mod_path, wrapped)
        if wrapped.lora_A.shape != a_t.shape or wrapped.lora_B.shape != b_t.shape:
            raise ValueError(
                f"LoRA shape mismatch at '{mod_path}': expected A={tuple(wrapped.lora_A.shape)}, "
                f"B={tuple(wrapped.lora_B.shape)}, got A={tuple(a_t.shape)}, B={tuple(b_t.shape)}"
            )
        wrapped.lora_A.data.copy_(a_t.to(device=wrapped.lora_A.device, dtype=wrapped.lora_A.dtype))
        wrapped.lora_B.data.copy_(b_t.to(device=wrapped.lora_B.device, dtype=wrapped.lora_B.dtype))
    return ckpt if isinstance(ckpt, dict) else {}
