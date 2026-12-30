"""Shared constants, activation mapping, architecture lookup, and raw parameter allocation for MoE."""

from __future__ import annotations

import logging
import re
from typing import Any

import torch
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec, ModeloptBlockQuantWeightSchema
from ora_vllm.plugin.recipe import ExactWireExl3Spec, ExactWireGgufSpec, LayerSpec

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger("vllm.ora_vllm.moe")
except Exception:
    logger = logging.getLogger("ora_vllm.moe")

_CLAMPED_RELU2_ACT = getattr(MoEActivation, "CLAMPED_RELU2_NO_MUL", None)


def _ora_moe_activation_name(act: MoEActivation) -> str | None:
    if act == MoEActivation.SILU:
        return "silu"
    if _CLAMPED_RELU2_ACT is not None and act == _CLAMPED_RELU2_ACT:
        return "clamped_relu2"
    return None

WORDS_KEY = "ora_vllm_gguf_exact_wire_moe_words"
EXL3_WORDS_KEY = "ora_vllm_exl3_exact_wire_moe_words"
CONFIG_KEY = "moe_expert_formats"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_BUCKET_PROJ_ALIASES: dict[str, str] = {
    "gate_proj": "gate_proj",
    "up_proj": "up_proj",
    "down_proj": "down_proj",
    "w1": "gate_proj",
    "w3": "up_proj",
    "w2": "down_proj",
}
_EXPERT_TENSOR = re.compile(r"(?:^|\.)(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.(\w+)$")
_PER_EXPERT_W13 = re.compile(r"(?:^|\.)(\d+)\.(?:gate_up_proj|w13)\.(\w+)$")
_NAMED_EXPERT_RE = re.compile(r"(?:^|\.)experts\.\d+\.")
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _current_arch() -> Arch | None:
    if not torch.cuda.is_available():
        return None
    return Arch.of(torch.cuda.current_device())


def _schema_of(spec: LayerSpec) -> ModeloptBlockQuantWeightSchema | Exl3CheckpointSpec:
    if isinstance(spec, ExactWireGgufSpec):
        return spec.schema
    if isinstance(spec, ExactWireExl3Spec):
        return spec.spec
    raise ValueError(f"Unsupported exact-wire MoE spec {spec!r}")


def _alloc_raw_moe_param(meta: dict[str, Any], *, direct_uva: bool, pname: str) -> Parameter:
    if direct_uva and pname == "weight":
        # Stage raw MoE weights in pageable CPU RAM during load_weights; they are never read by
        # CUDA kernels and are freed immediately per layer once packed into THP-pinned UVA storage.
        raw_t = torch.empty(tuple(meta["shape"]), dtype=meta["dtype"], device="cpu")
        p = Parameter(raw_t, requires_grad=False)
        p._ora_uva_cpu_backing = raw_t
        p._ora_cpu_staged = True
        return p
    return Parameter(torch.empty(meta["shape"], dtype=meta["dtype"]), requires_grad=False)
