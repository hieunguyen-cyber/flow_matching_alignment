"""Unified model registry mapping all 16 SD3.5 benchmark methods to their steering/sampling interface."""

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
    """Returns the complete model registry across all 16 benchmark methods."""
    from experiment.baselines.fk_flow import FKFlowSteeringModel
    from experiment.baselines.flowchef import FlowChefSteeringModel
    from experiment.baselines.fmrg import FMRGSteeringModel
    from experiment.baselines.mfm import MFMSteeringModel
    from experiment.baselines.ogfm import OGFMSteeringModel
    from experiment.baselines.pc_diffusion import PCDiffusionSteeringModel
    from experiment.baselines.pfm import PFMRefinementModel
    from experiment.baselines.steering_field import SteeringFieldsModel

    return {
        "base": BaseSD3Model,
        "flow_dpo": BaseSD3Model,
        "flow_grpo": BaseSD3Model,
        "dgpo": BaseSD3Model,
        "linear_dpo": BaseSD3Model,
        "pnapo": BaseSD3Model,
        "pfm": PFMRefinementModel,
        "pc_diffusion": PCDiffusionSteeringModel,
        "flowchef": FlowChefSteeringModel,
        "fk_flow": FKFlowSteeringModel,
        "ogfm": OGFMSteeringModel,
        "steering_field": SteeringFieldsModel,
        "alignflow": BaseSD3Model,
        "fmrg": FMRGSteeringModel,
        "mfm": MFMSteeringModel,
        "rect_flow": BaseSD3Model,
    }


def get_model(name: str, **kwargs: Any) -> UnifiedFlowMatchingSteeringInterface:
    """Factory helper to instantiate any SD3.5 FM alignment model by variant name."""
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
