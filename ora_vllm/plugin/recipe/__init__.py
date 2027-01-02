"""Unified checkpoint recipe parser for ``ora-vllm``.

Resolves both ModelOpt ``MIXED_PRECISION`` GGUF ``block_quant`` recipes and
``humming`` / ``ora`` EXL3 / mixed recipes into one typed layer/shard/expert plan:
  - ``ExactWireGgufSpec`` (lossless GGUF exact-wire formats)
  - ``ExactWireExl3Spec`` (EXL3 procedural trellis formats via ``use_qtip_trellis``)
  - ``HummingBlockSpec`` (``Q8_0`` and ``Q2_0`` via unmodified upstream ``humming`` + Q8 GEMV)
  - ``UpstreamHummingSpec`` (plain upstream ``humming`` layer delegated unchanged)
  - ``UnquantizedSpec`` (explicitly skipped / unquantized layer)
"""

from __future__ import annotations

from ora_vllm.plugin.recipe.mapper import _is_excluded as _is_excluded
from ora_vllm.plugin.recipe.mapper import _normalize_model_ref as _normalize_model_ref
from ora_vllm.plugin.recipe.mapper import _same_model_ref as _same_model_ref
from ora_vllm.plugin.recipe.mapper import (
    active_mappers,
    effective_exclusions,
    forward_map_exclusions,
    forward_map_quantized_layers,
    normalize_mappers,
    prefix_variants,
)
from ora_vllm.plugin.recipe.resolve import _fused_partition_keys as _fused_partition_keys
from ora_vllm.plugin.recipe.resolve import _resolve_humming_direct as _resolve_humming_direct
from ora_vllm.plugin.recipe.resolve import _resolve_single_humming as _resolve_single_humming
from ora_vllm.plugin.recipe.resolve import (
    resolve_dense_specs,
    resolve_moe_sublayer_specs,
)
from ora_vllm.plugin.recipe.specs import (
    MOE_W2_PROJS,
    MOE_W13_PROJS,
    ExactWireExl3Spec,
    ExactWireGgufSpec,
    HummingBlockSpec,
    LayerSpec,
    UnquantizedSpec,
    UpstreamHummingSpec,
    canonical_block_quant_format,
    get_modelopt_exclusions,
    get_modelopt_quantized_layers,
    is_modelopt_gguf_config,
    spec_from_block_entry,
)
from ora_vllm.plugin.recipe.vision import (
    has_vision_encoder_weights,
    is_vision_prefix,
)

__all__ = [
    "MOE_W2_PROJS",
    "MOE_W13_PROJS",
    "ExactWireExl3Spec",
    "ExactWireGgufSpec",
    "HummingBlockSpec",
    "LayerSpec",
    "UnquantizedSpec",
    "UpstreamHummingSpec",
    "active_mappers",
    "canonical_block_quant_format",
    "effective_exclusions",
    "forward_map_exclusions",
    "forward_map_quantized_layers",
    "get_modelopt_exclusions",
    "get_modelopt_quantized_layers",
    "has_vision_encoder_weights",
    "is_modelopt_gguf_config",
    "is_vision_prefix",
    "normalize_mappers",
    "prefix_variants",
    "resolve_dense_specs",
    "resolve_moe_sublayer_specs",
    "spec_from_block_entry",
]
