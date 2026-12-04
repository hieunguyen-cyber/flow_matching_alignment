"""Registry and dispatcher for all 16 SD3.5 benchmark methods (ReCT-Flow + 15 baselines)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Tuple, Union

from experiment.config import INFERENCE_ONLY_METHODS, METHODS


@dataclass(frozen=True)
class MethodSpec:
    """Metadata describing one benchmark method."""

    name: str
    requires_training: bool
    uses_preference_cache: bool
    is_primary: bool
    description: str


METHOD_SPECS: Dict[str, MethodSpec] = {
    "base": MethodSpec(
        name="base",
        requires_training=False,
        uses_preference_cache=False,
        is_primary=False,
        description="Frozen SD3.5-Medium baseline without alignment.",
    ),
    "flow_dpo": MethodSpec(
        name="flow_dpo",
        requires_training=True,
        uses_preference_cache=True,
        is_primary=False,
        description="Offline Flow-DPO LoRA alignment on preference pairs (logit-normal sigma).",
    ),
    "flow_grpo": MethodSpec(
        name="flow_grpo",
        requires_training=True,
        uses_preference_cache=False,
        is_primary=False,
        description="Online Flow-GRPO LoRA with SDE rollouts, closed-form KL, and multi-epoch PPO.",
    ),
    "dgpo": MethodSpec(
        name="dgpo",
        requires_training=True,
        uses_preference_cache=False,
        is_primary=False,
        description="Online DGPO LoRA with ODE rollouts and balanced G+/G- group preference margin.",
    ),
    "linear_dpo": MethodSpec(
        name="linear_dpo",
        requires_training=True,
        uses_preference_cache=True,
        is_primary=False,
        description="Offline Linear-DPO LoRA with clipped linear utility and EMA shadow reference.",
    ),
    "pnapo": MethodSpec(
        name="pnapo",
        requires_training=True,
        uses_preference_cache=False,
        is_primary=False,
        description="Off-policy PNAPO LoRA with noise-tracked self-play pairs and dynamic beta(dr, n).",
    ),
    "pfm": MethodSpec(
        name="pfm",
        requires_training=True,
        uses_preference_cache=True,
        is_primary=False,
        description="Preference Flow Matching: separate latent CFM network refining frozen SD3.5 outputs.",
    ),
    "pc_diffusion": MethodSpec(
        name="pc_diffusion",
        requires_training=True,
        uses_preference_cache=True,
        is_primary=False,
        description="PC-Diffusion: reference-free Preference Classifier guiding frozen SD3.5.",
    ),
    "flowchef": MethodSpec(
        name="flowchef",
        requires_training=False,
        uses_preference_cache=False,
        is_primary=False,
        description="Training-free FlowChef vector-field steering via gradient skipping.",
    ),
    "fk_flow": MethodSpec(
        name="fk_flow",
        requires_training=False,
        uses_preference_cache=False,
        is_primary=False,
        description="Training-free Feynman-Kac-Flow SMC multi-particle resampling steering.",
    ),
    "ogfm": MethodSpec(
        name="ogfm",
        requires_training=False,
        uses_preference_cache=False,
        is_primary=False,
        description="Training-free OGFM covariance-weighted / local-MC flow matching guidance.",
    ),
    "steering_field": MethodSpec(
        name="steering_field",
        requires_training=False,
        uses_preference_cache=False,
        is_primary=False,
        description="Training-free Steering Fields adaptive per-step attract-repel velocity control.",
    ),
    "alignflow": MethodSpec(
        name="alignflow",
        requires_training=True,
        uses_preference_cache=True,
        is_primary=False,
        description="AlignFlow: Semi-Discrete Optimal Transport (SDOT) noise-data coupled LoRA.",
    ),
    "fmrg": MethodSpec(
        name="fmrg",
        requires_training=True,
        uses_preference_cache=False,
        is_primary=False,
        description="Flow Map Reward Guidance: self-distilled Flow Map LoRA + deterministic OC guidance.",
    ),
    "mfm": MethodSpec(
        name="mfm",
        requires_training=True,
        uses_preference_cache=False,
        is_primary=False,
        description="Meta Flow Maps: GLASS posterior distillation + Doob h-transform reward alignment.",
    ),
    "rect_flow": MethodSpec(
        name="rect_flow",
        requires_training=True,
        uses_preference_cache=False,
        is_primary=True,
        description="[Main] Online ReCT-Flow LoRA with antithetic FD + Bernoulli/IPW correction.",
    ),
}


def list_methods() -> Tuple[str, ...]:
    """Returns canonical ordered tuple of all supported method names."""
    return METHODS


def get_trainer(method: str) -> Callable[..., Dict[str, Any]]:
    """Lazily resolves and returns the trainer function for a trainable method."""
    name = method.strip().lower()
    if name in INFERENCE_ONLY_METHODS:
        raise ValueError(f"Method '{name}' is inference-only and has no trainer")
    if name == "flow_dpo":
        from experiment.baselines.flow_dpo import train_sd35_flow_dpo

        return train_sd35_flow_dpo
    if name == "flow_grpo":
        from experiment.baselines.flow_grpo import train_sd35_flow_grpo

        return train_sd35_flow_grpo
    if name == "dgpo":
        from experiment.baselines.dgpo import train_sd35_dgpo

        return train_sd35_dgpo
    if name == "linear_dpo":
        from experiment.baselines.linear_dpo import train_sd35_linear_dpo

        return train_sd35_linear_dpo
    if name == "pnapo":
        from experiment.baselines.pnapo import train_sd35_pnapo

        return train_sd35_pnapo
    if name == "pfm":
        from experiment.baselines.pfm import train_sd35_pfm

        return train_sd35_pfm
    if name == "pc_diffusion":
        from experiment.baselines.pc_diffusion import train_sd35_pc_diffusion

        return train_sd35_pc_diffusion
    if name == "alignflow":
        from experiment.baselines.alignflow import train_sd35_alignflow

        return train_sd35_alignflow
    if name == "fmrg":
        from experiment.baselines.fmrg import train_sd35_fmrg

        return train_sd35_fmrg
    if name == "mfm":
        from experiment.baselines.mfm import train_sd35_mfm

        return train_sd35_mfm
    if name == "rect_flow":
        from experiment.baselines.rect_flow import train_sd35_rect_flow

        return train_sd35_rect_flow
    raise ValueError(f"Unknown method '{method}'. Expected one of {METHODS}")


def train_sd35_method(
    method: str,
    output_dir: Union[str, Path],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Unified training dispatcher across all trainable SD3.5 methods."""
    trainer = get_trainer(method)
    return trainer(output_dir, **kwargs)


__all__ = [
    "METHOD_SPECS",
    "MethodSpec",
    "get_trainer",
    "list_methods",
    "train_sd35_method",
]
