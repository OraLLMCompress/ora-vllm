"""GGUF-raw ``VocabParallelEmbedding`` and ``ParallelLMHead`` serving.

- Token embeddings (``embedding()``): gathers only the requested ``M`` rows from
  the uint8 GGUF superblock table and dequantizes them directly on GPU using
  ``ora_vllm.kernels.formats._specs`` inside ``ora_vllm::gguf_embedding``
  (CUDA-graph and ``torch.compile`` safe).
- Untied ``ParallelLMHead`` (``apply()``, ``ORA_LMHEAD=1``): packs the raw GGUF
  table directly into ``exact_wire`` and serves logits via
  ``ora_vllm::gguf_exact_gemm`` (exact BF16 numerics, ``allow_scratch=False``).
- ``ORA_HOST_EMBEDDING=1``: pins untied ``VocabParallelEmbedding`` tables (BF16
  or GGUF) to host RAM mapped via UVA (zero VRAM).
"""

from __future__ import annotations

import logging
from typing import Any

import gguf
import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs

from ora_vllm.kernels.config import switches
from ora_vllm.kernels.exact_wire.native import ensure_ready as ensure_native_gguf_exact_ready
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    EXACT_WIRE_SPECS,
    ROWS,
    pack_exact_from_blocks,
    prewarm_format_tables,
)
from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS, format_block_size
from ora_vllm.kernels.jit import get_stream_k_locks_numel
from ora_vllm.kernels.ops import gguf_exact_gemm
from ora_vllm.plugin.compile_cache import key_compile_cache
from ora_vllm.plugin.recipe import prefix_variants
from ora_vllm.plugin.uva import (
    allocate_pinned_uva_empty,
    pin_tensor_to_uva,
    uva_available,
)

logger = logging.getLogger("ora_vllm.embedding")

_OUT_DTYPES: dict[int, torch.dtype] = {
    0: torch.bfloat16,
    1: torch.float16,
    2: torch.float32,
}
_DTYPE_TO_CODE: dict[torch.dtype, int] = {v: k for k, v in _OUT_DTYPES.items()}


_GPU_NATIVE_EMBED_FORMATS = frozenset(
    {
        "Q1_0",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q8_0",
        "Q2_0",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_NL",
        "IQ4_XS",
        "MXFP4",
    }
)

_H128_CPU: torch.Tensor | None = None


def _build_h128_cpu() -> torch.Tensor:
    global _H128_CPU
    if _H128_CPU is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(7):  # 2^7 = 128
            top = torch.cat([h, h], dim=1)
            bot = torch.cat([h, -h], dim=1)
            h = torch.cat([top, bot], dim=0)
        _H128_CPU = (h * (128.0**-0.5)).contiguous()
    return _H128_CPU


def _cached_h128(device: torch.device) -> torch.Tensor:
    from ora_vllm.kernels.formats._specs.gguf_specs import _cached_tensor_lut

    return _cached_tensor_lut("had128", _build_h128_cpu, device)


def prewarm_had128(device: torch.device) -> None:
    """Pre-allocate the FP32 ``(128, 128)`` orthonormal Hadamard matrix on ``device``."""
    _cached_h128(device)


def _dequant_gguf_rows(
    rows_u8: torch.Tensor,
    fmt_name: str,
    hidden_size: int,
    out_dtype: torch.dtype,
    had128_su: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize ``(M, row_bytes)`` uint8 GGUF superblock rows -> ``(M, hidden_size)``.

    When ``had128_su`` is provided (``HAD128_<FMT>`` rotated embeddings), applies the
    inverse orthonormal 128-point Hadamard transform and sign vector in FP32 before
    casting to ``out_dtype``: ``((deq.view(-1, H//128, 128) @ H_128).view(-1, H)) * su``.
    """
    key = fmt_name.upper()
    m = int(rows_u8.shape[0])
    if m == 0:
        return torch.empty((0, hidden_size), dtype=out_dtype, device=rows_u8.device)
    if (
        key not in _GPU_NATIVE_EMBED_FORMATS
        and rows_u8.is_cuda
        and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            f"GGUF embedding format {key!r} uses host-side decoding and cannot run inside "
            f"CUDA graph capture (use enforce_eager=True or a GPU-native format: "
            f"{sorted(_GPU_NATIVE_EMBED_FORMATS)})"
        )
    fmt = BLOCK_QUANT_FORMATS[key]
    vals = fmt.dequantize({"blocks": rows_u8.contiguous()}, shape=(m, hidden_size)).to(torch.float32)
    if had128_su is not None:
        if hidden_size % 128 != 0:
            raise ValueError(f"HAD128 embedding requires hidden_size % 128 == 0, got {hidden_size}")
        if tuple(had128_su.shape) != (hidden_size,):
            raise ValueError(
                f"HAD128 embedding su shape {tuple(had128_su.shape)} != ({hidden_size},)"
            )
        h128 = _cached_h128(vals.device)
        vals = (vals.reshape(-1, hidden_size // 128, 128) @ h128).reshape(m, hidden_size)
        vals = vals * had128_su.to(device=vals.device, dtype=torch.float32)
    return vals.to(out_dtype)


@torch.library.custom_op("ora_vllm::gguf_embedding", mutates_args=())
def gguf_embedding_op(
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    fmt_name: str,
    hidden_size: int,
    out_dtype_code: int,
    had128_su: torch.Tensor | None = None,
) -> torch.Tensor:
    flat_ids = input_ids.reshape(-1)
    rows = weight.index_select(0, flat_ids)
    out = _dequant_gguf_rows(
        rows, fmt_name, hidden_size, _OUT_DTYPES[out_dtype_code], had128_su=had128_su
    )
    return out.reshape(*input_ids.shape, hidden_size)


@gguf_embedding_op.register_fake
def _gguf_embedding_op_fake(
    weight: torch.Tensor,
    input_ids: torch.Tensor,
    fmt_name: str,
    hidden_size: int,
    out_dtype_code: int,
    had128_su: torch.Tensor | None = None,
) -> torch.Tensor:
    del weight, fmt_name, had128_su
    return torch.empty(
        (*input_ids.shape, hidden_size),
        dtype=_OUT_DTYPES[out_dtype_code],
        device=input_ids.device,
    )


def host_embedding_enabled() -> bool:
    return switches.on("ORA_HOST_EMBEDDING")


def _embedding_tied_in_config(*, include_untied_by_checkpoint: bool = False) -> bool:
    vcfg = get_current_vllm_config_or_none()
    mc = getattr(vcfg, "model_config", None)
    text_cfg = getattr(mc, "hf_text_config", None)
    hf_cfg = getattr(mc, "hf_config", None)
    return bool(
        getattr(text_cfg, "tie_word_embeddings", False)
        or getattr(hf_cfg, "tie_word_embeddings", False)
        or (
            include_untied_by_checkpoint
            and getattr(mc, "word_embeddings_untied_by_checkpoint", False)
        )
    )


def _maybe_pin_embedding_uva(layer: torch.nn.Module, *, tied: bool = False) -> bool:
    if not _is_backbone_model() or not host_embedding_enabled() or isinstance(layer, ParallelLMHead):
        return False
    weight = getattr(layer, "weight", None)
    if getattr(layer, "_ora_host_embed_decided", False):
        return bool(weight is not None and getattr(weight, "_vllm_is_uva_offloaded", False))
    if weight is None or not weight.is_cuda or weight.numel() == 0:
        return False
    if (
        tied
        or getattr(layer, "_ora_tied_to_lm_head", False)
        or getattr(layer, "_ora_embed_tied_in_config", False)
        or _embedding_tied_in_config(include_untied_by_checkpoint=True)
    ):
        layer._ora_host_embed_decided = True
        return False
    if getattr(weight, "_vllm_is_uva_offloaded", False):
        layer._ora_host_embed_decided = True
        return True
    if not uva_available():
        layer._ora_host_embed_decided = True
        logger.warning("ORA_HOST_EMBEDDING: UVA unavailable; keeping table on GPU")
        return False
    raw = weight.data
    try:
        uva_w, cpu_w = pin_tensor_to_uva(raw, align_bytes=1)
    except (RuntimeError, OSError, ValueError) as exc:
        layer._ora_host_embed_decided = True
        logger.warning("ORA_HOST_EMBEDDING: failed to pin table (%s); keeping on GPU", exc)
        return False
    weight._ora_host_embed_cpu = cpu_w
    weight.data = uva_w
    weight._vllm_is_uva_offloaded = True
    layer._ora_host_embed_decided = True
    if getattr(layer, "use_fused_embedding", False):
        layer.use_fused_embedding = False
    del raw
    torch.cuda.empty_cache()
    logger.info(
        "%s [%s, %s] moved to pinned host RAM via UVA (%.1f MiB)",
        getattr(layer, "prefix", "") or type(layer).__name__,
        "x".join(str(d) for d in weight.shape),
        str(weight.dtype).removeprefix("torch."),
        (weight.numel() * weight.element_size()) / (1024 * 1024),
    )
    return True


def _maybe_alloc_host_embed_tensor(
    layer: torch.nn.Module,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    tied: bool = False,
) -> torch.Tensor | None:
    """Allocate an untied embedding table directly in pinned host RAM (UVA) during
    ``create_weights`` so load-time GPU VRAM never spikes for large vocab tables."""
    if not _is_backbone_model() or not host_embedding_enabled() or isinstance(layer, ParallelLMHead):
        return None
    if tied or _embedding_tied_in_config(include_untied_by_checkpoint=True):
        return None
    if not torch.cuda.is_available() or not uva_available():
        return None
    probe_dev = torch.empty(0, dtype=dtype).device
    if probe_dev.type != "cuda":
        return None
    try:
        uva_w = allocate_pinned_uva_empty(shape, dtype, expected_device=probe_dev, align_bytes=1)
    except (RuntimeError, OSError, ValueError) as exc:
        logger.warning("ORA_HOST_EMBEDDING: direct pinned allocation failed (%s); falling back to GPU", exc)
        return None
    if getattr(layer, "use_fused_embedding", False):
        layer.use_fused_embedding = False
    logger.info(
        "%s [%s, %s] allocated directly in pinned host RAM via UVA (%.1f MiB, 0 B VRAM peak)",
        getattr(layer, "prefix", "") or type(layer).__name__,
        "x".join(str(d) for d in shape),
        str(dtype).removeprefix("torch."),
        (uva_w.numel() * uva_w.element_size()) / (1024 * 1024),
    )
    return uva_w


class _HostUnquantizedEmbeddingMethod(UnquantizedEmbeddingMethod):
    supports_pre_processed_weights = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        shape = (int(sum(output_partition_sizes)), int(input_size_per_partition))
        uva_w = _maybe_alloc_host_embed_tensor(layer, shape, params_dtype)
        if uva_w is None:
            super().create_weights(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )
            return
        weight = Parameter(uva_w, requires_grad=False)
        weight._ora_host_embed_cpu = uva_w._ora_uva_cpu_backing
        weight._vllm_is_uva_offloaded = True
        wa = dict(extra_weight_attrs)
        wa["output_dim"] = 0
        wa["input_dim"] = 1
        set_weight_attrs(weight, wa)
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        _maybe_pin_embedding_uva(layer)


_STREAMING_LOAD_FORMATS = frozenset(
    {"auto", "hf", "mistral", "safetensors", "pt", "ora_gguf", "gguf"}
)


def _is_ora_quant_config_obj(qc: Any) -> bool:
    if qc is None:
        return False
    mod = getattr(type(qc), "__module__", "") or ""
    return mod.startswith("ora_vllm.")


def _hf_has_ora_quant_dict(hf_cfg: Any) -> bool:
    if hf_cfg is None:
        return False
    from ora_vllm.plugin.recipe import is_modelopt_gguf_config

    for cfg in (hf_cfg, getattr(hf_cfg, "text_config", None)):
        qcfg = getattr(cfg, "quantization_config", None) if cfg is not None else None
        if not isinstance(qcfg, dict):
            continue
        qm = str(qcfg.get("quant_method", "")).strip().lower()
        if qm in ("ora", "humming", "exl3") or is_modelopt_gguf_config(qcfg):
            return True
    return False


def _should_use_lazy_draft_vocab(*, ora_managed: bool = False) -> bool:
    """Return True only for Ora-managed speculative drafts on streaming weight loaders.

    Preserves 100% stock vLLM vocab methods on pure vendor ModelOpt deployments and on
    non-streaming load formats (such as ``dummy`` or ``sharded_state``).
    """
    from vllm.compilation import backends as vllm_backends

    tag = getattr(vllm_backends, "model_tag", "backbone")
    if tag not in ("eagle_head", "dflash_head"):
        return False
    vcfg = get_current_vllm_config_or_none()
    if vcfg is None:
        return ora_managed

    # Verify the active load format streams through `weight_loader`.
    load_cfg = getattr(vcfg, "load_config", None)
    spec_cfg = getattr(vcfg, "speculative_config", None)
    draft_lc = getattr(spec_cfg, "draft_load_config", None) if spec_cfg is not None else None
    raw_fmt = (
        getattr(draft_lc, "load_format", None)
        or getattr(load_cfg, "load_format", None)
        or "auto"
    )
    load_fmt = str(getattr(raw_fmt, "value", raw_fmt)).strip().lower()
    if load_fmt not in _STREAMING_LOAD_FORMATS:
        return False

    # Require an Ora-managed target or draft (preserve vendor ModelOpt passthrough).
    if ora_managed or load_fmt == "ora_gguf":
        return True
    if _is_ora_quant_config_obj(getattr(vcfg, "quant_config", None)):
        return True
    draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    if draft_mc is not None and _hf_has_ora_quant_dict(getattr(draft_mc, "hf_config", None)):
        return True
    target_mc = getattr(vcfg, "model_config", None)
    if target_mc is not None and _hf_has_ora_quant_dict(getattr(target_mc, "hf_config", None)):
        return True
    return False


class _LazyDraftVocabMethod(QuantizeMethodBase):
    """Zero-byte placeholder vocab method for non-backbone Ora draft models.

    Subclasses ``QuantizeMethodBase`` (not ``UnquantizedEmbeddingMethod``) so TP>1 CUDA
    ``VocabParallelEmbedding`` keeps ``use_fused_embedding=False`` and always checks the
    unloaded-placeholder guard. Allocates 0 rows upfront (0 B GPU VRAM and 0 B host RAM),
    materializes lazily on the first ``weight_loader`` call if the draft owns its table,
    and raises if executed without being loaded or replaced.
    """

    supports_pre_processed_weights = False

    def __init__(self, *, prefix: str = "") -> None:
        super().__init__()
        self.prefix = prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size
        n_rows = int(sum(output_partition_sizes))
        hidden = int(input_size_per_partition)
        weight = Parameter(torch.empty((0, hidden), dtype=params_dtype), requires_grad=False)
        wa = dict(extra_weight_attrs)
        wa["output_dim"] = 0
        wa["input_dim"] = 1
        base_loader = wa.get("weight_loader")
        weight._ora_lazy_placeholder = True
        weight._ora_weight_loaded = False

        def _lazy_weight_loader(
            param: Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any
        ) -> Any:
            if int(param.data.shape[0]) == 0:
                param.data = torch.empty((n_rows, hidden), dtype=params_dtype, device=param.device)
            if callable(base_loader):
                res = base_loader(param, loaded_weight, *args, **kwargs)
            else:
                param.data.copy_(loaded_weight)
                res = None
            param._ora_lazy_placeholder = False
            param._ora_weight_loaded = True
            return res

        wa["weight_loader"] = _lazy_weight_loader
        set_weight_attrs(weight, wa)
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        w = getattr(layer, "weight", None)
        if w is None or int(w.numel()) == 0:
            raise RuntimeError(
                f"{self.prefix or 'embed_tokens'}: unloaded draft placeholder embedding called "
                "before weight loading or target sharing"
            )
        return F.embedding(input_, w)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = getattr(layer, "weight", None)
        if w is None or int(w.numel()) == 0:
            raise RuntimeError(
                f"{self.prefix or 'lm_head'}: unloaded draft placeholder LM head called "
                "before weight loading or target sharing"
            )
        return F.linear(x, w, bias)


def resolve_gguf_embedding_spec(
    full_config: dict[str, Any] | None, prefix: str
) -> dict[str, Any] | None:
    if not isinstance(full_config, dict) or not prefix:
        return None
    table = full_config.get("gguf_embeddings")
    if not isinstance(table, dict) or not table:
        return None
    for cand in prefix_variants(prefix):
        if cand in table:
            return table[cand]
    # Suffix match for wrapped prefixes (e.g. language_model.model.embed_tokens)
    for k, v in table.items():
        if prefix == k or prefix.endswith(f".{k}") or k.endswith(f".{prefix}"):
            return v
    return None


def _ggml_type_id(fmt_name: str) -> int:
    key = fmt_name.strip().upper()
    desc = BLOCK_QUANT_FORMATS.get(key)
    if desc is not None and hasattr(desc, "ggml_type"):
        return int(desc.ggml_type)
    qtype = getattr(gguf.GGMLQuantizationType, key, None)
    if qtype is None:
        raise NotImplementedError(f"GGUF embedding format {fmt_name!r} has no known GGML type ID")
    return int(qtype)


def modelopt_gguf_embedding_spec(
    block_format: str, vocab_size: int, hidden_size: int
) -> dict[str, Any]:
    fmt = block_format.strip().upper()
    if fmt not in BLOCK_QUANT_FORMATS:
        raise NotImplementedError(f"GGUF embedding format {block_format!r} is unsupported")
    return {
        "ggml_type": _ggml_type_id(fmt),
        "ggml_type_name": fmt,
        "shape": [int(vocab_size), int(hidden_size)],
    }


def _parse_embedding_spec(spec: dict[str, Any], *, prefix: str = "") -> tuple[str, int, bool, int, int]:
    """Validate a ``gguf_embeddings`` entry and return ``(fmt_name, ggml_type, had128, vocab, hidden)``."""
    raw_had = spec.get("had128", False)
    if not isinstance(raw_had, bool):
        raise ValueError(f"{prefix}: gguf_embeddings had128 must be bool, got {raw_had!r}")
    had128 = raw_had

    raw_name = spec.get("ggml_type_name")
    raw_base = spec.get("base_ggml_type_name")
    raw_qtype = spec.get("ggml_type")

    if had128:
        base_cand: str | None = None
        if isinstance(raw_name, str) and raw_name.strip():
            up = raw_name.strip().upper()
            if not up.startswith("HAD128_"):
                raise ValueError(
                    f"{prefix}: had128=True requires ggml_type_name starting with 'HAD128_', got {raw_name!r}"
                )
            base_cand = up.removeprefix("HAD128_")
        if isinstance(raw_base, str) and raw_base.strip():
            up_base = raw_base.strip().upper()
            if base_cand is not None and up_base != base_cand:
                raise ValueError(
                    f"{prefix}: ggml_type_name={raw_name!r} conflicts with base_ggml_type_name={raw_base!r}"
                )
            base_cand = up_base
        if base_cand is None and raw_qtype is not None:
            if isinstance(raw_qtype, bool) or not isinstance(raw_qtype, int):
                raise ValueError(f"{prefix}: ggml_type must be int, got {raw_qtype!r}")
            base_cand = gguf.GGMLQuantizationType(raw_qtype).name.upper()
        if base_cand is None or base_cand not in BLOCK_QUANT_FORMATS:
            raise ValueError(
                f"{prefix}: unsupported HAD128 GGUF embedding base format {base_cand!r}"
            )
        fmt_name = base_cand
        if bool(spec.get("tied", False)):
            raise ValueError(f"{prefix}: HAD128 GGUF embeddings cannot be tied to ParallelLMHead")
        su_name = spec.get("su_tensor")
        if su_name is not None and (
            not isinstance(su_name, str)
            or not (su_name == "had128_su" or su_name.endswith(".had128_su"))
        ):
            raise ValueError(
                f"{prefix}: HAD128 embedding su_tensor must end with 'had128_su', got {su_name!r}"
            )
    else:
        if raw_base is not None:
            raise ValueError(
                f"{prefix}: base_ggml_type_name={raw_base!r} is only valid when had128=True"
            )
        if isinstance(raw_name, str) and raw_name.strip():
            up = raw_name.strip().upper()
            if up not in BLOCK_QUANT_FORMATS:
                raise ValueError(f"{prefix}: unsupported GGUF embedding format {raw_name!r}")
            fmt_name = up
        elif raw_name is not None:
            raise ValueError(f"{prefix}: invalid ggml_type_name={raw_name!r}")
        else:
            if raw_qtype is None:
                raise ValueError(f"{prefix}: gguf_embeddings spec requires ggml_type_name or ggml_type")
            if isinstance(raw_qtype, bool) or not isinstance(raw_qtype, int):
                raise ValueError(f"{prefix}: ggml_type must be int, got {raw_qtype!r}")
            name = gguf.GGMLQuantizationType(raw_qtype).name.upper()
            if name not in BLOCK_QUANT_FORMATS:
                raise ValueError(f"{prefix}: unsupported GGUF embedding format {name!r}")
            fmt_name = name

    if raw_qtype is not None:
        if isinstance(raw_qtype, bool) or not isinstance(raw_qtype, int):
            raise ValueError(f"{prefix}: ggml_type must be int, got {raw_qtype!r}")
        qtype_id = raw_qtype
        expected_id = _ggml_type_id(fmt_name)
        if qtype_id != expected_id:
            raise ValueError(
                f"{prefix}: ggml_type={qtype_id} does not match format {fmt_name!r} (expected {expected_id})"
            )
    else:
        qtype_id = _ggml_type_id(fmt_name)

    shape = spec.get("shape")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in shape)
    ):
        raise ValueError(f"{prefix}: gguf_embeddings shape must be [vocab, hidden], got {shape!r}")
    vocab_size, hidden_size = int(shape[0]), int(shape[1])

    for k, want in (("vocab_size", vocab_size), ("hidden_size", hidden_size)):
        if k in spec and (isinstance(spec[k], bool) or not isinstance(spec[k], int) or spec[k] != want):
            raise ValueError(f"{prefix}: gguf_embeddings {k}={spec[k]!r} != shape value {want}")

    fmt_desc = BLOCK_QUANT_FORMATS[fmt_name]
    blk_size = format_block_size(fmt_desc)
    if hidden_size % blk_size != 0:
        raise ValueError(
            f"{prefix}: {fmt_name} requires hidden_size % {blk_size} == 0, got {hidden_size}"
        )
    if had128 and hidden_size % 128 != 0:
        raise ValueError(f"{prefix}: HAD128 embedding requires hidden_size % 128 == 0, got {hidden_size}")
    expected_row_bytes = (hidden_size // blk_size) * int(fmt_desc.block_bytes)
    if "row_bytes" in spec:
        rb = spec["row_bytes"]
        if isinstance(rb, bool) or not isinstance(rb, int) or rb != expected_row_bytes:
            raise ValueError(
                f"{prefix}: gguf_embeddings row_bytes={rb!r} != expected {expected_row_bytes}"
            )
    return fmt_name, qtype_id, had128, vocab_size, hidden_size


class OraGGUFEmbeddingMethod(QuantizeMethodBase):
    """Serves raw GGUF superblock ``VocabParallelEmbedding`` and ``ParallelLMHead`` tables."""

    supports_pre_processed_weights = False

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        prefix: str = "",
        track_completeness: bool = False,
    ) -> None:
        self.spec = dict(spec)
        self.prefix = prefix
        (
            self.fmt_name,
            self.ggml_type,
            self.had128,
            self.vocab_size,
            self.hidden_size,
        ) = _parse_embedding_spec(spec, prefix=prefix)
        self.fmt = BLOCK_QUANT_FORMATS[self.fmt_name]
        self.block_size = format_block_size(self.fmt)
        self.block_bytes = int(self.fmt.block_bytes)
        self.tied = bool(spec.get("tied", False))
        self.params_dtype: torch.dtype = torch.bfloat16
        self._use_exact_wire_lmhead: bool = False
        self._valid_n: int = 0
        self._track_completeness: bool = bool(track_completeness or self.had128)
        self._is_draft: bool = not _is_backbone_model()
        self._lazy_draft_placeholder: bool = _should_use_lazy_draft_vocab(ora_managed=True)
        self._had128_su_loaded: bool = False
        self._processed: bool = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        if self.had128 and isinstance(layer, ParallelLMHead):
            raise ValueError(f"{self.prefix}: HAD128 GGUF embeddings are not supported on ParallelLMHead")
        self.params_dtype = params_dtype
        n_rows = int(sum(output_partition_sizes))
        if input_size % self.block_size != 0:
            raise ValueError(
                f"{self.prefix}: {self.fmt_name} requires hidden_size % {self.block_size} == 0, got {input_size}"
            )
        if self.had128 and input_size % 128 != 0:
            raise ValueError(
                f"{self.prefix}: HAD128 embedding requires hidden_size % 128 == 0, got {input_size}"
            )
        row_bytes = (input_size // self.block_size) * self.block_bytes
        if self._lazy_draft_placeholder:
            weight = Parameter(torch.empty((0, row_bytes), dtype=torch.uint8), requires_grad=False)
            weight._ora_lazy_placeholder = True
        else:
            uva_w = _maybe_alloc_host_embed_tensor(
                layer, (n_rows, row_bytes), torch.uint8, tied=self.tied
            )
            if uva_w is not None:
                weight = Parameter(uva_w, requires_grad=False)
                weight._ora_host_embed_cpu = uva_w._ora_uva_cpu_backing
                weight._vllm_is_uva_offloaded = True
            else:
                weight = Parameter(
                    torch.empty((n_rows, row_bytes), dtype=torch.uint8), requires_grad=False
                )
        wa = dict(extra_weight_attrs)
        wa["output_dim"] = 0
        wa["input_dim"] = 1
        base_loader = wa.get("weight_loader")
        weight._ora_weight_loaded = False
        expected_global_rows = int(getattr(layer, "org_vocab_size", self.vocab_size or output_size))

        def _tracked_weight_loader(
            param: Parameter, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any
        ) -> Any:
            if getattr(param, "_ora_weight_loaded", False):
                raise ValueError(f"{self.prefix}: duplicate load for GGUF embedding 'weight'")
            if loaded_weight.dtype != torch.uint8:
                raise ValueError(
                    f"{self.prefix}.weight: expected uint8 GGUF embedding blocks, got {loaded_weight.dtype}"
                )
            if loaded_weight.ndim != 2 or int(loaded_weight.shape[1]) != row_bytes:
                raise ValueError(
                    f"{self.prefix}.weight: expected 2D shape with row_bytes={row_bytes}, "
                    f"got {tuple(loaded_weight.shape)}"
                )
            if int(param.data.shape[0]) == 0:
                param.data = torch.empty((n_rows, row_bytes), dtype=torch.uint8, device=param.device)
            if callable(base_loader):
                if int(loaded_weight.shape[0]) != expected_global_rows:
                    raise ValueError(
                        f"{self.prefix}.weight: expected global shape "
                        f"({expected_global_rows}, {row_bytes}), got {tuple(loaded_weight.shape)}"
                    )
                res = base_loader(param, loaded_weight, *args, **kwargs)
            else:
                if tuple(loaded_weight.shape) != tuple(param.data.shape):
                    raise ValueError(
                        f"{self.prefix}.weight: shape {tuple(loaded_weight.shape)} != "
                        f"{tuple(param.data.shape)}"
                    )
                param.data.copy_(loaded_weight)
                res = None
            param._ora_weight_loaded = True
            return res

        wa["weight_loader"] = _tracked_weight_loader
        set_weight_attrs(weight, wa)
        layer.register_parameter("weight", weight)
        self._valid_n = n_rows

        if self.had128:
            self._had128_su_loaded = False
            su_param = Parameter(torch.empty((input_size,), dtype=torch.float16), requires_grad=False)

            def _load_had128_su(param: Parameter, loaded_weight: torch.Tensor) -> None:
                if self._had128_su_loaded:
                    raise ValueError(f"{self.prefix}: duplicate load for had128_su")
                if tuple(loaded_weight.shape) != (input_size,):
                    raise ValueError(
                        f"{self.prefix}.had128_su: expected shape ({input_size},), "
                        f"got {tuple(loaded_weight.shape)}"
                    )
                if loaded_weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise ValueError(
                        f"{self.prefix}.had128_su: unexpected dtype {loaded_weight.dtype}"
                    )
                if loaded_weight.dtype == param.data.dtype:
                    src = loaded_weight
                else:
                    src = loaded_weight.to(param.data.dtype)
                    if not torch.equal(src.float(), loaded_weight.float()):
                        raise ValueError(
                            f"{self.prefix}.had128_su: lossy conversion from "
                            f"{loaded_weight.dtype} to {param.data.dtype}"
                        )
                if not torch.isfinite(src).all():
                    raise ValueError(f"{self.prefix}.had128_su: non-finite values")
                param.data.copy_(src.contiguous())
                self._had128_su_loaded = True

            # output_dim=None ensures vLLM replicates had128_su across all TP ranks without vocab checks.
            set_weight_attrs(su_param, {"weight_loader": _load_had128_su, "output_dim": None})
            layer.register_parameter("had128_su", su_param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._processed:
            return
        if getattr(layer, "_ora_placeholder", False):
            self._processed = True
            return
        if self._is_draft and not getattr(layer.weight, "_ora_weight_loaded", False):
            self._processed = True
            return
        if self._track_completeness and not getattr(layer.weight, "_ora_weight_loaded", False):
            raise ValueError(
                f"{self.prefix}: GGUF embedding 'weight' was not loaded before finalization"
            )
        if self.had128:
            if isinstance(layer, ParallelLMHead):
                raise ValueError(f"{self.prefix}: HAD128 GGUF embeddings are not supported on ParallelLMHead")
            if not self._had128_su_loaded:
                raise ValueError(
                    f"{self.prefix}: HAD128 GGUF embedding requires 'had128_su' weight, but it was not loaded"
                )

        is_untied_lmhead = (
            isinstance(layer, ParallelLMHead)
            and not self.tied
            and not getattr(layer, "_ora_tied_to_lm_head", False)
            and switches.on("ORA_LMHEAD")
            and self.fmt_name in EXACT_WIRE_SPECS
            and self.hidden_size % CHUNK_K == 0
            and self.params_dtype == torch.bfloat16
            and layer.weight.is_cuda
        )
        if is_untied_lmhead:
            raw = layer.weight.data.contiguous()
            valid_n = int(raw.shape[0])
            wire_n = ((valid_n + ROWS - 1) // ROWS) * ROWS
            if wire_n != valid_n:
                pad = torch.zeros((wire_n - valid_n, raw.shape[1]), dtype=torch.uint8, device=raw.device)
                raw_pad = torch.cat([raw, pad], dim=0)
            else:
                raw_pad = raw
            # Pack in bounded row chunks to keep transient peak VRAM low on 200k+ vocab heads
            chunk_rows = 32768
            wires, dscales = [], []
            for r0 in range(0, wire_n, chunk_rows):
                r1 = min(wire_n, r0 + chunk_rows)
                w_c, d_c = pack_exact_from_blocks(raw_pad[r0:r1], self.fmt_name, r1 - r0, self.hidden_size)
                wires.append(w_c)
                if d_c is not None:
                    dscales.append(d_c)
            wire = torch.cat(wires, dim=0).contiguous()
            dscale = torch.cat(dscales, dim=0).contiguous() if dscales else None
            del wires, dscales, raw_pad, raw

            dev = wire.device
            delattr(layer, "weight")
            layer.ora_lmh_wire = Parameter(wire, requires_grad=False)
            if dscale is not None:
                layer.ora_lmh_dscale = Parameter(dscale, requires_grad=False)
            layer.register_buffer(
                "ora_lmh_locks",
                torch.zeros((get_stream_k_locks_numel(),), dtype=torch.int32, device=dev),
            )
            # Keep 0-element weight param with params_dtype/device for vLLM probes.
            # Distinguish independently quantized draft heads by shape (0, 1) vs backbone (0,)
            # so stock eagle `_should_share` (`torch.equal(draft.weight, target.weight)`)
            # never discards an independently owned quantized draft LM head.
            probe_shape = (0, 1) if self._is_draft else (0,)
            layer.weight = Parameter(
                torch.empty(probe_shape, dtype=self.params_dtype, device=dev), requires_grad=False
            )
            prewarm_format_tables((self.fmt_name,), dev)
            ensure_native_gguf_exact_ready()
            torch.cuda.empty_cache()
            self._valid_n = valid_n
            self._use_exact_wire_lmhead = True
            self._processed = True
            return

        # Embedding table (or tied head): keep raw uint8 table, prewarm device LUTs, optionally pin to UVA
        if layer.weight.is_cuda:
            from ora_vllm.kernels.formats._specs.gguf_specs import prewarm_gguf_spec_luts

            prewarm_gguf_spec_luts(layer.weight.device)
            if self.had128:
                prewarm_had128(layer.weight.device)
        _maybe_pin_embedding_uva(layer, tied=self.tied)
        self._processed = True

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if int(layer.weight.numel()) == 0:
            raise RuntimeError(
                f"{self.prefix}: unloaded draft GGUF embedding placeholder called before sharing"
            )
        code = _DTYPE_TO_CODE.get(self.params_dtype, 0)
        had128_su = getattr(layer, "had128_su", None) if self.had128 else None
        return gguf_embedding_op(
            layer.weight, input_, self.fmt_name, self.hidden_size, code, had128_su
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_ora_placeholder", False):
            raise RuntimeError(
                f"{self.prefix}: unloaded DFlash shared-head placeholder called before head sharing"
            )
        if not self._use_exact_wire_lmhead and int(layer.weight.numel()) == 0:
            raise RuntimeError(
                f"{self.prefix}: unloaded draft GGUF LM head placeholder called before sharing"
            )
        if self.had128:
            raise ValueError(
                f"{self.prefix}: HAD128 GGUF embeddings cannot be used for ParallelLMHead projection"
            )
        if self._use_exact_wire_lmhead:
            dscale = getattr(layer, "ora_lmh_dscale", None)
            return gguf_exact_gemm(
                x,
                layer.ora_lmh_wire,
                dscale,
                workspace_slot=0,
                bias=bias,
                fmt=self.fmt_name,
                engine="mma",
                valid_n=self._valid_n,
                prefill_mode="bf16",
                locks=layer.ora_lmh_locks,
                allow_scratch=False,
            )
        # Tied or fallback raw GGUF projection: bounded-chunk GPU dequant + F.linear
        flat = x.reshape(-1, x.shape[-1])
        m = int(flat.shape[0])
        n_rows = int(layer.weight.shape[0])
        out = flat.new_empty((m, n_rows))
        chunk = 8192
        for r0 in range(0, n_rows, chunk):
            r1 = min(n_rows, r0 + chunk)
            w_f = _dequant_gguf_rows(layer.weight[r0:r1], self.fmt_name, self.hidden_size, flat.dtype)
            b_c = None if bias is None else bias[r0:r1]
            out[:, r0:r1] = F.linear(flat, w_f, b_c)
        return out.reshape(*x.shape[:-1], n_rows)


def _current_quant_config():
    return getattr(get_current_vllm_config_or_none(), "quant_config", None)


def _is_embedded_draft_checkpoint() -> bool:
    """Return True when the active draft reads the same checkpoint as the target."""
    vcfg = get_current_vllm_config_or_none()
    if vcfg is None:
        return False
    spec_cfg = getattr(vcfg, "speculative_config", None)
    target_mc = getattr(vcfg, "model_config", None)
    draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    if target_mc is None or draft_mc is None:
        return False
    t_model = getattr(target_mc, "model", None)
    d_model = getattr(draft_mc, "model", None)
    return bool(t_model and d_model and t_model == d_model)


def _bare_embed_tokens_kwargs(num_embeddings: int, embedding_dim: int) -> dict[str, Any]:
    """Recover ``quant_config`` and ``prefix`` for models (e.g. Qwen3.5/Qwen4) that construct
    ``VocabParallelEmbedding(vocab, hidden)`` without forwarding ``prefix`` / ``quant_config``."""
    if not _is_backbone_model() and not _is_embedded_draft_checkpoint():
        return {}
    qc = _current_quant_config()
    if qc is None:
        return {}
    full_cfg = getattr(qc, "full_config", None)
    if not isinstance(full_cfg, dict):
        return {}
    table = full_cfg.get("gguf_embeddings")
    if not isinstance(table, dict):
        return {}
    matches = [
        pfx
        for pfx, spec in table.items()
        if isinstance(spec, dict)
        and "embed" in pfx
        and list(spec.get("shape") or ()) == [num_embeddings, embedding_dim]
    ]
    if len(matches) == 1:
        return {"quant_config": qc, "prefix": matches[0]}
    return {}


def _is_backbone_model() -> bool:
    from vllm.compilation import backends as vllm_backends

    return getattr(vllm_backends, "model_tag", "backbone") == "backbone"


def _declared_vocab_quant_config(
    prefix: str,
    num_embeddings: int,
    embedding_dim: int,
    *,
    padding_size: int = 64,
    allow_dflash_placeholder: bool = False,
):
    is_backbone = _is_backbone_model()
    is_embedded = (not is_backbone) and _is_embedded_draft_checkpoint()
    if (
        not is_backbone
        and not is_embedded
        and not (allow_dflash_placeholder and _is_dflash_shared_lm_head_placeholder())
    ):
        return None
    qc = _current_quant_config()
    if qc is None:
        return None
    full_cfg = getattr(qc, "full_config", None)
    spec = resolve_gguf_embedding_spec(full_cfg, prefix)
    if spec is not None and list(spec.get("shape") or ()) == [num_embeddings, embedding_dim]:
        return qc
    # Target models like Qwen3Next construct ParallelLMHead without passing quant_config.
    # Only recover native EXL3 on the target backbone with an exact padded-shape match so
    # speculative draft heads (DFlash, Eagle, etc.) never inherit the target EXL3 head.
    has_exl3_lm = getattr(qc, "has_native_exl3_lm_head", None)
    if callable(has_exl3_lm) and is_backbone:
        from vllm.model_executor.layers.vocab_parallel_embedding import pad_vocab_size

        padded_n = pad_vocab_size(num_embeddings, padding_size)
        if has_exl3_lm(prefix, padded_n, embedding_dim):
            return qc
    has_ora_lm = getattr(qc, "has_ora_exl3_lm_head", None)
    if callable(has_ora_lm) and is_backbone:
        if has_ora_lm(prefix, num_embeddings, embedding_dim):
            return qc
    return None


def _is_dflash_shared_lm_head_placeholder() -> bool:
    from vllm.compilation import backends as vllm_backends

    if getattr(vllm_backends, "model_tag", None) != "dflash_head":
        return False
    vcfg = get_current_vllm_config_or_none()
    spec_cfg = getattr(vcfg, "speculative_config", None) if vcfg is not None else None
    draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    draft_hf = getattr(draft_mc, "hf_config", None) if draft_mc is not None else None
    return draft_hf is not None and not getattr(draft_hf, "has_own_lm_head", False)


@VocabParallelEmbedding.register_oot
class OraVocabParallelEmbedding(VocabParallelEmbedding):
    def __init__(self, num_embeddings: int, embedding_dim: int, *args, **kwargs):
        key_compile_cache()
        qc = kwargs.get("quant_config")
        if (
            not args
            and kwargs.get("quant_method") is None
            and (qc is None or qc is _current_quant_config())
        ):
            pfx = kwargs.get("prefix")
            if not pfx:
                kwargs.update(_bare_embed_tokens_kwargs(num_embeddings, embedding_dim))
            elif qc is None:
                found_qc = _declared_vocab_quant_config(
                    pfx,
                    num_embeddings,
                    embedding_dim,
                    padding_size=int(kwargs.get("padding_size", 64)),
                )
                if found_qc is not None:
                    kwargs["quant_config"] = found_qc
        if not isinstance(self, ParallelLMHead) and kwargs.get("quant_config") is None and _is_backbone_model():
            cur_qc = _current_quant_config()
            val_emb = getattr(cur_qc, "validate_unquantized_embedding_present", None)
            if callable(val_emb):
                val_emb(kwargs.get("prefix") or "")
        is_backbone = _is_backbone_model()
        if (
            is_backbone
            and host_embedding_enabled()
            and not isinstance(self, ParallelLMHead)
            and kwargs.get("quant_method") is None
            and kwargs.get("quant_config") is None
        ):
            kwargs["quant_method"] = _HostUnquantizedEmbeddingMethod()
        elif (
            not is_backbone
            and not isinstance(self, ParallelLMHead)
            and kwargs.get("quant_method") is None
            and kwargs.get("quant_config") is None
            and _should_use_lazy_draft_vocab()
        ):
            kwargs["quant_method"] = _LazyDraftVocabMethod(prefix=kwargs.get("prefix") or "")
        self._ora_embed_tied_in_config = _embedding_tied_in_config(
            include_untied_by_checkpoint=True
        )
        super().__init__(num_embeddings, embedding_dim, *args, **kwargs)
        if (
            is_backbone
            and host_embedding_enabled()
            and not isinstance(self, ParallelLMHead)
            and type(getattr(self, "quant_method", None)) is UnquantizedEmbeddingMethod
        ):
            self.quant_method = _HostUnquantizedEmbeddingMethod()


@ParallelLMHead.register_oot
class OraParallelLMHead(ParallelLMHead):
    def __init__(self, num_embeddings: int, embedding_dim: int, *args, **kwargs):
        key_compile_cache()
        no_qc = kwargs.get("quant_config") is None
        if not args and no_qc and kwargs.get("quant_method") is None and kwargs.get("prefix"):
            qc = _declared_vocab_quant_config(
                kwargs["prefix"],
                num_embeddings,
                embedding_dim,
                padding_size=int(kwargs.get("padding_size", 64)),
                allow_dflash_placeholder=True,
            )
            if qc is not None:
                kwargs["quant_config"] = qc
        if (
            not _is_backbone_model()
            and kwargs.get("quant_config") is None
            and kwargs.get("quant_method") is None
            and _should_use_lazy_draft_vocab()
        ):
            kwargs["quant_method"] = _LazyDraftVocabMethod(prefix=kwargs.get("prefix") or "")
        super().__init__(num_embeddings, embedding_dim, *args, **kwargs)
        if (
            no_qc
            and isinstance(getattr(self, "quant_method", None), OraGGUFEmbeddingMethod)
            and _is_dflash_shared_lm_head_placeholder()
        ):
            self._ora_placeholder = True

    def tie_weights(self, embed_tokens: VocabParallelEmbedding):
        from ora_vllm.plugin.linear import OraLinearMethod
        from ora_vllm.plugin.lm_head import OraExl3LMHeadMethod

        if isinstance(getattr(self, "quant_method", None), (OraLinearMethod, OraExl3LMHeadMethod)):
            raise ValueError(
                f"{getattr(self, 'prefix', 'lm_head')}: cannot tie a quantized EXL3 lm_head to embed_tokens"
            )
        emb_qm = getattr(embed_tokens, "quant_method", None)
        if isinstance(emb_qm, OraGGUFEmbeddingMethod) and emb_qm.had128:
            raise ValueError(
                f"{getattr(self, 'prefix', 'lm_head')}: cannot tie a HAD128 GGUF embed_tokens to ParallelLMHead"
            )
        embed_tokens._ora_tied_to_lm_head = True
        # If an untied-in-config embedding was eagerly allocated in host UVA, bring it back
        # to GPU before tying so lm_head GEMM never reads weights over PCIe.
        w = getattr(embed_tokens, "weight", None)
        if w is not None and getattr(w, "_vllm_is_uva_offloaded", False):
            dev = w.device
            cpu_backing = getattr(w, "_ora_host_embed_cpu", None)
            if cpu_backing is not None:
                gpu_w = cpu_backing.to(dev, non_blocking=False)
            else:
                gpu_w = w.data.clone()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
            w.data = gpu_w
            w._vllm_is_uva_offloaded = False
            if hasattr(w, "_ora_host_embed_cpu"):
                delattr(w, "_ora_host_embed_cpu")
        emb_qm = getattr(embed_tokens, "quant_method", None)
        if isinstance(emb_qm, OraGGUFEmbeddingMethod) and not isinstance(
            self.quant_method, OraGGUFEmbeddingMethod
        ):
            tied_qm = OraGGUFEmbeddingMethod(
                {
                    "ggml_type": emb_qm.ggml_type,
                    "ggml_type_name": emb_qm.fmt_name,
                    "shape": [emb_qm.vocab_size, emb_qm.hidden_size],
                    "tied": True,
                }
            )
            tied_qm.params_dtype = getattr(
                emb_qm, "params_dtype", getattr(self, "params_dtype", torch.bfloat16)
            )
            self.quant_method = tied_qm
        return super().tie_weights(embed_tokens)
