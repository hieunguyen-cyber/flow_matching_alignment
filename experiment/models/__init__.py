"""Unified model registry mapping all 8 SD3.5 benchmark methods to their steering interface."""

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
    """Returns the complete model registry across all 8 benchmark methods."""
    from experiment.baselines.sr_flow_r1 import SRFlowRegime1Model
    from experiment.baselines.sr_flow_r2 import SRFlowRegime2Model
    from experiment.baselines.tdp import TPDV4Model

    return {
        "base": BaseSD3Model,
        "flow_dpo": BaseSD3Model,
        "flow_grpo": BaseSD3Model,
        "dgpo": BaseSD3Model,
        "tdp": TPDV4Model,
        "sr_flow_r1": SRFlowRegime1Model,
        "sr_flow_r2": SRFlowRegime2Model,
        "rect_flow": BaseSD3Model,
    }


def get_model(name: str, **kwargs: Any) -> UnifiedFlowMatchingSteeringInterface:
    """Factory helper to instantiate any of the 8 SD3.5 FM PO models by variant name."""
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
