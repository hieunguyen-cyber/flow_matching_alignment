"""Unified model registry mapping SD3.5 benchmark methods to their interface."""

from __future__ import annotations

from typing import Any, Dict, Type

from experiment.models.base_sd3 import (
    BaseSD3Model,
    UnifiedFlowMatchingSteeringInterface,
    load_cached_sd3,
    load_native_generation,
    make_cached_conditioning_sd3_class,
)


def get_model_registry() -> Dict[str, Type[UnifiedFlowMatchingSteeringInterface]]:
    """Returns the complete model registry across all benchmark methods."""
    return {
        "base": BaseSD3Model,
        "flow_dpo": BaseSD3Model,
        "flow_grpo": BaseSD3Model,
        "dgpo": BaseSD3Model,
        "rect_flow": BaseSD3Model,
    }


def get_model(name: str, **kwargs: Any) -> UnifiedFlowMatchingSteeringInterface:
    """Factory helper to instantiate any SD3.5 FM PO model by variant name."""
    registry = get_model_registry()
    normalized_name = name.strip().lower()
    if normalized_name not in registry:
        available = sorted(registry.keys())
        raise ValueError(f"Unknown model name '{name}'. Available models: {available}")
    return registry[normalized_name](**kwargs)


__all__ = [
    "BaseSD3Model",
    "UnifiedFlowMatchingSteeringInterface",
    "get_model",
    "get_model_registry",
    "load_cached_sd3",
    "load_native_generation",
    "make_cached_conditioning_sd3_class",
]
