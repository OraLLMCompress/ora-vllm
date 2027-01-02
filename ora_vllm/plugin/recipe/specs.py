"""Typed checkpoint layer specs and ModelOpt/humming block-entry parsers."""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS
from ora_vllm.kernels.formats.schemas import (
    BLOCK_QUANT_FORMATS,
    Exl3CheckpointSpec,
    ModeloptBlockQuantWeightSchema,
)

BLOCK_QUANT_KEYS = ("block_format", "q_type_label", "q_type", "gguf_type", "quant_algo", "format")
NON_CODEC_TAGS = frozenset(
    {"GGML", "GGUF", "PACKED", "PACK-QUANTIZED", "BLOCK_QUANT", "MIXED_PRECISION"}
)
MOE_W13_PROJS = ("gate_up_proj", "w13", "gate_proj", "up_proj", "w1", "w3")
MOE_W2_PROJS = ("down_proj", "w2")


@dataclasses.dataclass(frozen=True)
class ExactWireGgufSpec:
    fmt: str
    source: Literal["modelopt_blocks", "kquant_sidecar"] = "modelopt_blocks"

    @property
    def schema(self) -> ModeloptBlockQuantWeightSchema:
        return ModeloptBlockQuantWeightSchema(block_format=self.fmt)


@dataclasses.dataclass(frozen=True)
class ExactWireExl3Spec:
    spec: Exl3CheckpointSpec

    @property
    def fmt(self) -> str:
        return self.spec.format_label


@dataclasses.dataclass(frozen=True)
class HummingBlockSpec:
    block_format: Literal["Q8_0", "Q2_0"]

    @property
    def schema(self) -> ModeloptBlockQuantWeightSchema:
        return ModeloptBlockQuantWeightSchema(block_format=self.block_format)


@dataclasses.dataclass(frozen=True)
class UpstreamHummingSpec:
    raw_config: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class UnquantizedSpec:
    pass


LayerSpec = (
    ExactWireGgufSpec | ExactWireExl3Spec | HummingBlockSpec | UpstreamHummingSpec | UnquantizedSpec
)


def canonical_block_quant_format(entry: Any) -> str | None:
    """Return canonical uppercase GGUF block-quant label (exact-wire formats + Q8_0 + Q2_0) or None."""
    if isinstance(entry, str):
        up = entry.strip().upper()
        return up if up in BLOCK_QUANT_FORMATS else None
    if not isinstance(entry, dict):
        return None
    for key in BLOCK_QUANT_KEYS:
        val = entry.get(key)
        if isinstance(val, str):
            up = val.strip().upper()
            if up in BLOCK_QUANT_FORMATS and up not in NON_CODEC_TAGS:
                return up
    return None


def is_modelopt_gguf_config(cfg: dict[str, Any] | None) -> bool:
    """True when a ModelOpt config declares any Ora GGUF block-quant layer or GGUF embedding."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("quant_method", "")).strip().lower() in ("humming", "ora"):
        return False
    if cfg.get("gguf_embeddings"):
        return True
    qblk = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else cfg
    ql = qblk.get("quantized_layers") or cfg.get("quantized_layers")
    if isinstance(ql, dict):
        for entry in ql.values():
            if canonical_block_quant_format(entry) is not None:
                return True
    return False


def spec_from_block_entry(entry: Any) -> LayerSpec | None:
    """Convert one raw config dict (ModelOpt or humming dynamic block) into a ``LayerSpec``."""
    if entry is None:
        return None
    if isinstance(entry, dict):
        qm = str(entry.get("quant_method", "")).strip().lower()
        if qm == "gguf_kquant":
            fmt = canonical_block_quant_format(entry)
            if fmt is not None and fmt in EXACT_WIRE_SPECS:
                return ExactWireGgufSpec(fmt=fmt, source="kquant_sidecar")
        exl3 = Exl3CheckpointSpec.from_config_dict(entry)
        if exl3 is not None:
            return ExactWireExl3Spec(spec=exl3)
    fmt = canonical_block_quant_format(entry)
    if fmt is not None:
        if fmt in EXACT_WIRE_SPECS:
            return ExactWireGgufSpec(fmt=fmt, source="modelopt_blocks")
        if fmt in ("Q8_0", "Q2_0"):
            return HummingBlockSpec(block_format=fmt)  # type: ignore[arg-type]
    if isinstance(entry, dict) and entry.get("b_dtype") is not None:
        return UpstreamHummingSpec(raw_config=dict(entry))
    return None


def get_modelopt_quantized_layers(full_config: dict[str, Any]) -> dict[str, Any]:
    qblk = full_config.get("quantization")
    if isinstance(qblk, dict) and isinstance(qblk.get("quantized_layers"), dict):
        return qblk["quantized_layers"]
    ql = full_config.get("quantized_layers")
    return ql if isinstance(ql, dict) else {}


def get_modelopt_exclusions(full_config: dict[str, Any]) -> tuple[str, ...]:
    out: list[str] = []
    for src in (full_config, full_config.get("quantization")):
        if isinstance(src, dict):
            for key in ("exclude_modules", "ignore"):
                val = src.get(key)
                if isinstance(val, list):
                    out.extend(str(x) for x in val)
    return tuple(out)
