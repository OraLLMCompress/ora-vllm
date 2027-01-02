"""Shared vision encoder and multimodal connector prefix classifiers."""

from __future__ import annotations

from typing import Any

VISION_ENCODER_PARTS = frozenset(
    {"vision_tower", "vision_model", "vision_encoder", "visual", "vision"}
)
VISION_CONNECTOR_PARTS = frozenset(
    {
        "vision_adapter",
        "vision_projection",
        "vit_large_projector",
        "multi_modal_projector",
        "mm_projector",
        "vision_language_projection",
        "merger",
        "deepstack_merger_list",
        "projector",
        "connector",
    }
)
VISION_MODULE_PARTS = VISION_ENCODER_PARTS | VISION_CONNECTOR_PARTS


def is_vision_prefix(prefix: str) -> bool:
    """True when any dot-separated component of ``prefix`` belongs to a vision stack."""
    return any(part in VISION_MODULE_PARTS for part in prefix.split("."))


def has_vision_encoder_weights(tensor_names: Any) -> bool:
    """True when ``tensor_names`` includes at least one non-connector vision encoder tensor."""
    for name in tensor_names:
        if name == "__metadata__" or not isinstance(name, str):
            continue
        parts = name.split(".")
        if any(part in VISION_CONNECTOR_PARTS for part in parts):
            continue
        if any(part in VISION_ENCODER_PARTS for part in parts):
            return True
    return False
