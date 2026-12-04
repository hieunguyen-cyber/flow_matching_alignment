"""Baseline 01: Base SD3.5 (frozen unsteered reference, inference-only)."""

from __future__ import annotations

from experiment.models.base_sd3 import BaseSD3Model

METHOD_NAME = "base"
REQUIRES_TRAINING = False

__all__ = ["BaseSD3Model", "METHOD_NAME", "REQUIRES_TRAINING"]
