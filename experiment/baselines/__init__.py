"""Registry and dispatcher for all 8 SD3.5 benchmark baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Tuple, Union

from experiment.config import METHODS


@dataclass(frozen=True)
class MethodSpec:
    """Metadata describing one benchmark method."""

    name: str
    requires_training: bool
    uses_preference_cache: bool
    uses_steering_scale: bool
    description: str


METHOD_SPECS: Dict[str, MethodSpec] = {
    "base": MethodSpec(
        name="base",
        requires_training=False,
        uses_preference_cache=False,
        uses_steering_scale=False,
        description="Frozen SD3.5-Medium baseline without alignment or steering.",
    ),
    "flow_dpo": MethodSpec(
        name="flow_dpo",
        requires_training=True,
        uses_preference_cache=True,
        uses_steering_scale=False,
        description="Offline Flow-DPO LoRA alignment on preference pairs.",
    ),
    "flow_grpo": MethodSpec(
        name="flow_grpo",
        requires_training=True,
        uses_preference_cache=False,
        uses_steering_scale=False,
        description="Online Flow-GRPO LoRA alignment with SDE group rollouts.",
    ),
    "dgpo": MethodSpec(
        name="dgpo",
        requires_training=True,
        uses_preference_cache=False,
        uses_steering_scale=False,
        description="Online DGPO LoRA alignment with deterministic ODE group rollouts.",
    ),
    "tdp": MethodSpec(
        name="tdp",
        requires_training=True,
        uses_preference_cache=True,
        uses_steering_scale=True,
        description="Offline TPD-V4 trajectory preference direction sidecar.",
    ),
    "sr_flow_r1": MethodSpec(
        name="sr_flow_r1",
        requires_training=False,
        uses_preference_cache=False,
        uses_steering_scale=True,
        description="Training-free SR-Flow Regime 1 test-time reward guidance.",
    ),
    "sr_flow_r2": MethodSpec(
        name="sr_flow_r2",
        requires_training=True,
        uses_preference_cache=False,
        uses_steering_scale=True,
        description="SR-Flow Regime 2 amortized reward sidecar distilled from R1.",
    ),
    "rect_flow": MethodSpec(
        name="rect_flow",
        requires_training=True,
        uses_preference_cache=False,
        uses_steering_scale=False,
        description="Online ReCT-Flow LoRA with antithetic FD + Bernoulli/IPW correction.",
    ),
}


def list_methods() -> Tuple[str, ...]:
    """Returns canonical ordered tuple of all supported method names."""
    return METHODS


def get_trainer(method: str) -> Callable[..., Dict[str, Any]]:
    """Lazily resolves and returns the trainer function for a trainable method."""
    name = method.strip().lower()
    if name == "flow_dpo":
        from experiment.baselines.flow_dpo import train_sd35_flow_dpo

        return train_sd35_flow_dpo
    if name == "flow_grpo":
        from experiment.baselines.flow_grpo import train_sd35_flow_grpo

        return train_sd35_flow_grpo
    if name == "dgpo":
        from experiment.baselines.dgpo import train_sd35_dgpo

        return train_sd35_dgpo
    if name == "tdp":
        from experiment.baselines.tdp import train_sd35_tdp

        return train_sd35_tdp
    if name == "sr_flow_r2":
        from experiment.baselines.sr_flow_r2 import train_sd35_sr_flow_r2

        return train_sd35_sr_flow_r2
    if name == "rect_flow":
        from experiment.baselines.rect_flow import train_sd35_rect_flow

        return train_sd35_rect_flow
    if name in ("base", "sr_flow_r1"):
        raise ValueError(f"Method '{name}' is inference-only and has no trainer")
    raise ValueError(f"Unknown method '{method}'. Expected one of {METHODS}")


def train_sd35_method(
    method: str,
    output_dir: Union[str, Path],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Unified training dispatcher across all trainable SD3.5 baselines."""
    trainer = get_trainer(method)
    return trainer(output_dir, **kwargs)


__all__ = [
    "METHOD_SPECS",
    "MethodSpec",
    "get_trainer",
    "list_methods",
    "train_sd35_method",
]
