"""Pure, zero-I/O per-architecture GGUF -> HF inverse layout registry.

Maps GGUF tensor names, RoPE row permutations, RMSNorm offsets, synthesized
norm and RoPE-frequency validators, and upfront completeness/dimension/bias
compatibility checks back to the HuggingFace / ModelOpt ``block_quant``
checkpoint layout served by ``ora-vllm``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ora_vllm.plugin.gguf_pack.arch.base import (
    DEQUANT_TYPES,
    ArchiveKind,
    ArchLayout,
    RopeLayoutMode,
    TensorConsumer,
    TensorPlan,
    TensorRole,
    classify_trailing_mtp_archive,
    inverse_rope_unpermute_perm,
    permute_rows,
    resolve_base_text_dtype,
    text_config_of,
)
from ora_vllm.plugin.gguf_pack.arch.deepseek_v41 import (
    _DeepseekV41Layout,
    _make_split_engram_gate,
)
from ora_vllm.plugin.gguf_pack.arch.muse_glimmer import _MuseGlimmerLayout
from ora_vllm.plugin.gguf_pack.arch.nemochonk import (
    _inv_read_logit,
    _inv_reorder_updates_perm,
    _inv_ssm_a,
    _inv_write_logit,
    _make_inv_retention_logit,
    _make_split_ssm_conv1d,
    _NemochonkLayout,
)
from ora_vllm.plugin.gguf_pack.arch.standard import (
    _LlamaLayout,
    _Qwen2Layout,
    _Qwen3Layout,
    _Qwen3MoeLayout,
)
from ora_vllm.plugin.gguf_pack.arch.validation import validate_planned_checkpoint
from ora_vllm.plugin.gguf_pack.reader import GgufArchive

_LAYOUT_CLASSES: dict[str, type[ArchLayout]] = {
    "muse-glimmer": _MuseGlimmerLayout,
    "llama": _LlamaLayout,
    "qwen2": _Qwen2Layout,
    "qwen3": _Qwen3Layout,
    "qwen3moe": _Qwen3MoeLayout,
    "nemochonk": _NemochonkLayout,
    "deepseek41": _DeepseekV41Layout,
}

SUPPORTED_ARCHS: tuple[str, ...] = tuple(_LAYOUT_CLASSES)


def resolve_arch_layout(
    archive: GgufArchive,
    base_config: Mapping[str, Any],
    *,
    rope_layout: RopeLayoutMode = "auto",
) -> ArchLayout:
    """Resolve the :class:`ArchLayout` for ``archive.architecture``."""
    arch = archive.architecture
    cls = _LAYOUT_CLASSES.get(arch)
    if cls is None:
        raise NotImplementedError(
            f"Unsupported GGUF architecture {arch!r}. Supported: {list(SUPPORTED_ARCHS)}"
        )
    layout = cls(archive, base_config, rope_layout=rope_layout)
    layout.validate_archive()
    return layout


__all__ = [
    "DEQUANT_TYPES",
    "SUPPORTED_ARCHS",
    "ArchiveKind",
    "ArchLayout",
    "RopeLayoutMode",
    "TensorConsumer",
    "TensorPlan",
    "TensorRole",
    "_inv_read_logit",
    "_inv_reorder_updates_perm",
    "_inv_ssm_a",
    "_inv_write_logit",
    "_make_inv_retention_logit",
    "_make_split_engram_gate",
    "_make_split_ssm_conv1d",
    "classify_trailing_mtp_archive",
    "inverse_rope_unpermute_perm",
    "permute_rows",
    "resolve_arch_layout",
    "resolve_base_text_dtype",
    "text_config_of",
    "validate_planned_checkpoint",
]
