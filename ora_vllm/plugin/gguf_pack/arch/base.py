"""Shared base types, RoPE helpers, and abstract layout for GGUF -> HF packing."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch

from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS as _BQ_FORMATS
from ora_vllm.plugin.gguf_pack.reader import GgufArchive, GgufTensorRecord

DEQUANT_TYPES: frozenset[int] = frozenset(int(f.ggml_type) for f in _BQ_FORMATS.values())

RopeLayoutMode = Literal["auto", "interleaved", "neox"]
TensorRole = Literal["linear", "embedding", "lm_head", "norm", "other", "drop"]
TensorConsumer = Literal["backbone", "draft", "shared"]
ArchiveKind = Literal["backbone_only", "backbone_and_draft", "draft_only"]

_BLK_RE = re.compile(r"^blk\.(0|[1-9]\d*)\.(.+)$")

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def inverse_rope_unpermute_perm(n_heads: int, head_dim: int) -> torch.Tensor:
    """llama.cpp interleaved RoPE -> HF ``rotate_half`` row permutation.

    Maps each head's interleaved ``[0, d/2, 1, d/2+1, ..., d/2-1, d-1]`` rows
    back to HF ``[0..d/2-1, d/2..d-1]``.
    """
    if n_heads <= 0 or head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(
            f"inverse_rope_unpermute_perm requires positive n_heads and even head_dim; "
            f"got n_heads={n_heads}, head_dim={head_dim}"
        )
    return (
        torch.arange(n_heads * head_dim, dtype=torch.long)
        .view(n_heads, head_dim // 2, 2)
        .transpose(1, 2)
        .reshape(-1)
    )


def permute_rows(tensor: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Reorder axis-0 entries of a 1-D bias or 2-D weight/packed ``uint8`` tensor."""
    if tensor.ndim not in (1, 2):
        raise ValueError(
            f"permute_rows expects a 1-D or 2-D tensor, got shape={tuple(tensor.shape)}"
        )
    n_rows = int(tensor.shape[0])
    idx = perm.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if int(idx.numel()) != n_rows:
        raise ValueError(f"row permutation length {int(idx.numel())} != tensor rows {n_rows}")
    if not torch.equal(torch.sort(idx).values, torch.arange(n_rows, dtype=torch.long)):
        raise ValueError("row permutation is not a bijection of range(rows)")
    return tensor.index_select(0, idx.to(tensor.device)).contiguous()


def text_config_of(base_config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return nested ``text_config`` for multimodal wrappers, or ``base_config`` itself."""
    sub = base_config.get("text_config")
    return sub if isinstance(sub, Mapping) else base_config


def resolve_base_text_dtype(base_config: Mapping[str, Any]) -> torch.dtype:
    """Resolve the model's target floating-point dtype from HF ``config.json``."""
    tcfg = text_config_of(base_config)
    for cfg in (tcfg, base_config):
        for key in ("torch_dtype", "dtype"):
            val = cfg.get(key)
            if isinstance(val, str) and val.lower() in _DTYPE_BY_NAME:
                return _DTYPE_BY_NAME[val.lower()]
    return torch.bfloat16


def _resolve_rope_cfg(base_config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    tcfg = text_config_of(base_config)
    for cfg in (tcfg, base_config):
        for key in ("rope_parameters", "rope_scaling"):
            sub = cfg.get(key)
            if isinstance(sub, Mapping):
                return sub
    return None


def _resolve_rope_type(base_config: Mapping[str, Any]) -> str | None:
    sub = _resolve_rope_cfg(base_config)
    if sub is None:
        return None
    rt = sub.get("rope_type") or sub.get("type")
    return rt.lower() if isinstance(rt, str) else None


def _resolve_rope_theta(base_config: Mapping[str, Any]) -> float:
    """Resolve effective HF ``rope_theta`` from ``base_config`` (defaults to 10000.0).

    Mirrors Transformers ``modeling_rope_utils``: nested ``rope_parameters.rope_theta``
    (or ``rope_scaling.rope_theta``) takes precedence over top-level ``rope_theta``.
    """
    sub = _resolve_rope_cfg(base_config)
    if sub is not None and sub.get("rope_theta") is not None:
        return float(sub["rope_theta"])
    tcfg = text_config_of(base_config)
    for cfg in (tcfg, base_config):
        val = cfg.get("rope_theta")
        if val is not None:
            return float(val)
    return 10000.0


def _expected_llama3_rope_factors(
    head_dim: int,
    rope_cfg: Mapping[str, Any],
    rope_theta: float,
) -> torch.Tensor:
    """Compute llama.cpp's ``rope_freqs.weight`` scaling factors for Llama 3 RoPE."""
    factor = float(rope_cfg.get("factor", 8.0))
    low_freq_factor = float(rope_cfg.get("low_freq_factor", 1.0))
    high_freq_factor = float(rope_cfg.get("high_freq_factor", 4.0))
    old_ctx = float(rope_cfg.get("original_max_position_embeddings", 8192))

    low_wavelen = old_ctx / low_freq_factor
    high_wavelen = old_ctx / high_freq_factor
    freqs = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    wavelens = (2.0 * math.pi) / freqs

    out = torch.ones_like(wavelens)
    for i, wl in enumerate(wavelens.tolist()):
        if wl < high_wavelen:
            out[i] = 1.0
        elif wl > low_wavelen:
            out[i] = factor
        else:
            smooth = (old_ctx / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out[i] = 1.0 / ((1.0 - smooth) / factor + smooth)
    return out.to(torch.float32)


@dataclass(frozen=True)
class TensorPlan:
    """How one GGUF tensor maps into the output ModelOpt checkpoint."""

    hf_name: str
    role: TensorRole
    expected_shape: tuple[int, ...] | None = None
    row_perm: torch.Tensor | None = None
    fp_offset: float = 0.0
    target_fp_dtype: torch.dtype | None = None
    split_experts: bool = False
    stacked_experts: bool = False
    dequant_to_fp: bool = False
    fp_transform: Callable[[torch.Tensor], torch.Tensor | list[tuple[str, torch.Tensor]]] | None = None
    drop_validator: Callable[[torch.Tensor], None] | None = None
    quant_prefix: str | None = None
    consumer: TensorConsumer = "backbone"


def classify_trailing_mtp_archive(
    archive: GgufArchive,
    *,
    backbone_block_count: int,
    total_block_count: int,
) -> ArchiveKind:
    """Classify a GGUF archive as ``backbone_only``, ``backbone_and_draft``, or ``draft_only``."""
    has_backbone = False
    has_draft = False
    for name in archive.tensors:
        m = _BLK_RE.match(name)
        if m is None:
            continue
        bid = int(m.group(1))
        if 0 <= bid < backbone_block_count:
            has_backbone = True
        elif backbone_block_count <= bid < total_block_count:
            has_draft = True
    if has_backbone and has_draft:
        return "backbone_and_draft"
    if has_draft and not has_backbone:
        return "draft_only"
    if has_backbone and not has_draft:
        return "backbone_only"
    raise ValueError(
        f"GGUF archive for {archive.architecture!r} contains no recognized block tensors "
        f"(backbone_blocks={backbone_block_count}, total_blocks={total_block_count})"
    )


def _make_constant_norm_validator(
    tensor_name: str, *, expected_len: int, expected_val: float
) -> Callable[[torch.Tensor], None]:
    def _validate(t: torch.Tensor) -> None:
        if t.ndim != 1 or int(t.shape[0]) != expected_len:
            raise ValueError(
                f"{tensor_name}: expected 1-D synthesized norm of length {expected_len}, "
                f"got shape {tuple(t.shape)}"
            )
        f32 = t.to(torch.float32)
        if not bool(torch.isfinite(f32).all().item()):
            raise ValueError(f"{tensor_name}: synthesized norm contains NaN or Inf")
        ref = torch.full_like(f32, float(expected_val))
        if not torch.allclose(f32, ref, rtol=1e-3, atol=1e-3):
            raise ValueError(
                f"{tensor_name}: synthesized norm values (min={float(f32.min()):.4f}, "
                f"max={float(f32.max()):.4f}) do not match expected constant {expected_val:.4f}"
            )

    return _validate


def _make_llama3_rope_freqs_validator(
    tensor_name: str, *, expected_factors: torch.Tensor
) -> Callable[[torch.Tensor], None]:
    def _validate(t: torch.Tensor) -> None:
        if t.ndim != 1 or int(t.shape[0]) != int(expected_factors.shape[0]):
            raise ValueError(
                f"{tensor_name}: expected 1-D Llama 3 rope_freqs of length "
                f"{int(expected_factors.shape[0])}, got shape {tuple(t.shape)}"
            )
        f32 = t.to(torch.float32)
        if not bool(torch.isfinite(f32).all().item()):
            raise ValueError(f"{tensor_name}: rope_freqs.weight contains NaN or Inf")
        if not torch.allclose(f32, expected_factors, rtol=1e-3, atol=1e-3):
            max_diff = float((f32 - expected_factors).abs().max().item())
            raise ValueError(
                f"{tensor_name}: values do not match base config's Llama 3 rope_scaling "
                f"(max abs diff {max_diff:.4g})"
            )

    return _validate


class ArchLayout:
    """Architecture-specific GGUF -> HF inverse layout."""

    arch_name: str
    allowed_model_types: tuple[str, ...] = ()
    copy_base_prefixes: tuple[str, ...] = ()
    required_base_weight_groups: tuple[tuple[str, ...], ...] = ()
    requires_output_weight: bool = False

    def __init__(
        self,
        archive: GgufArchive,
        base_config: Mapping[str, Any],
        *,
        rope_layout: RopeLayoutMode = "auto",
    ) -> None:
        if rope_layout not in ("auto", "interleaved", "neox"):
            raise ValueError(
                f"rope_layout must be one of 'auto', 'interleaved', 'neox'; got {rope_layout!r}"
            )
        self.archive = archive
        self.base_config = base_config
        self.text_config = text_config_of(base_config)
        self.rope_layout = rope_layout
        self.text_dtype = resolve_base_text_dtype(base_config)

        meta = archive.metadata
        prefix = self.arch_name
        self.block_count = int(meta[f"{prefix}.block_count"])
        self.nextn_predict_layers = int(meta.get(f"{prefix}.nextn_predict_layers", 0) or 0)
        self.backbone_block_count = self.block_count
        self.archive_kind: ArchiveKind = "backbone_only"
        self.hidden_size = int(meta[f"{prefix}.embedding_length"])
        self.head_count = int(meta[f"{prefix}.attention.head_count"])
        self.head_count_kv = int(meta.get(f"{prefix}.attention.head_count_kv", self.head_count))
        key_len = meta.get(f"{prefix}.attention.key_length")
        self.head_dim = int(key_len) if key_len is not None else (self.hidden_size // self.head_count)
        ff_meta = meta.get(f"{prefix}.feed_forward_length")
        ff_base = self.text_config.get("intermediate_size")
        self.ff_length: int | None = (
            int(ff_meta) if ff_meta is not None else (int(ff_base) if ff_base is not None else None)
        )
        vocab_base = self.text_config.get("vocab_size")
        self.vocab_size: int | None = int(vocab_base) if vocab_base is not None else None

        self._validate_base_config()
        self._q_perm = inverse_rope_unpermute_perm(self.head_count, self.head_dim)
        self._k_perm = inverse_rope_unpermute_perm(self.head_count_kv, self.head_dim)

    def _effective_base_kv_heads(self) -> int | None:
        tcfg = self.text_config
        if "num_key_value_heads" in tcfg:
            val = tcfg["num_key_value_heads"]
            if val is not None:
                return int(val)
            if getattr(self, "_REJECT_NULL_KV_HEADS", False):
                raise ValueError(
                    f"Base config for {self.arch_name!r} sets num_key_value_heads=null"
                )
            base_heads = tcfg.get("num_attention_heads")
            return int(base_heads) if base_heads is not None else None
        default_kv = getattr(self, "_DEFAULT_NUM_KV_HEADS", None)
        if default_kv is not None:
            return int(default_kv)
        base_heads = tcfg.get("num_attention_heads")
        return int(base_heads) if base_heads is not None else None

    def _effective_base_head_dim(self) -> int | None:
        tcfg = self.text_config
        if "head_dim" in tcfg:
            val = tcfg["head_dim"]
            if val is not None:
                return int(val)
            if getattr(self, "_REJECT_NULL_HEAD_DIM", False):
                raise ValueError(f"Base config for {self.arch_name!r} sets head_dim=null")
            base_hidden = tcfg.get("hidden_size")
            base_heads = tcfg.get("num_attention_heads")
            if base_hidden is not None and base_heads is not None:
                return int(base_hidden) // int(base_heads)
            return None
        default_hd = getattr(self, "_DEFAULT_HEAD_DIM", None)
        if default_hd is not None:
            return int(default_hd)
        base_hidden = tcfg.get("hidden_size")
        base_heads = tcfg.get("num_attention_heads")
        if base_hidden is not None and base_heads is not None:
            return int(base_hidden) // int(base_heads)
        return None

    def _validate_base_config(self) -> None:
        tcfg = self.text_config
        mt_candidates = {
            str(v).lower()
            for v in (self.base_config.get("model_type"), tcfg.get("model_type"))
            if isinstance(v, str) and v
        }
        if self.allowed_model_types and mt_candidates:
            if not (mt_candidates & set(self.allowed_model_types)):
                raise ValueError(
                    f"GGUF architecture {self.arch_name!r} does not match base model_type "
                    f"{sorted(mt_candidates)}; expected one of {list(self.allowed_model_types)}"
                )

        checks = (
            ("num_hidden_layers", self.block_count),
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.head_count),
        )
        for key, gguf_val in checks:
            base_val = tcfg.get(key)
            if base_val is not None and int(base_val) != gguf_val:
                raise ValueError(
                    f"GGUF/base-model mismatch on {key}: GGUF has {gguf_val}, "
                    f"base config has {base_val}"
                )
        eff_base_kv = self._effective_base_kv_heads()
        if eff_base_kv is not None and eff_base_kv != self.head_count_kv:
            raise ValueError(
                f"GGUF/base-model mismatch on num_key_value_heads: GGUF has "
                f"{self.head_count_kv}, effective base config has {eff_base_kv}"
            )
        eff_base_hd = self._effective_base_head_dim()
        if eff_base_hd is not None and eff_base_hd != self.head_dim:
            raise ValueError(
                f"GGUF/base-model mismatch on head_dim: GGUF has {self.head_dim}, "
                f"effective base config has {eff_base_hd}"
            )
        base_ff = tcfg.get("intermediate_size")
        gguf_ff = self.archive.metadata.get(f"{self.arch_name}.feed_forward_length")
        if base_ff is not None and gguf_ff is not None and int(base_ff) != int(gguf_ff):
            raise ValueError(
                f"GGUF/base-model mismatch on intermediate_size: GGUF has {int(gguf_ff)}, "
                f"base config has {int(base_ff)}"
            )

    @property
    def is_draft_only(self) -> bool:
        return self.archive_kind == "draft_only"

    @property
    def has_draft_tensors(self) -> bool:
        return self.archive_kind in ("draft_only", "backbone_and_draft")

    def validate_archive(self) -> None:
        if self.requires_output_weight and not self.is_draft_only and not self.archive.has_output_weight:
            raise ValueError(
                f"Architecture {self.arch_name!r} requires an explicit 'output.weight' tensor "
                "in the GGUF archive"
            )
        missing = [name for name in self.required_tensor_names() if name not in self.archive.tensors]
        if missing:
            preview = missing[:6]
            suffix = f" (+{len(missing) - 6} more)" if len(missing) > 6 else ""
            raise ValueError(
                f"GGUF archive for {self.arch_name!r} ({self.archive_kind}) is missing required tensors: "
                f"{preview}{suffix}"
            )

    def required_tensor_names(self) -> list[str]:
        raise NotImplementedError

    def required_draft_tensor_names(self) -> list[str]:
        return []

    def requires_base_weights(self) -> bool:
        return False

    def gguf_embedding_key(self, role: TensorRole, hf_name: str) -> str:
        """Canonical ``gguf_embeddings`` key matched by ``ora_vllm.embedding``."""
        if role == "lm_head":
            return "lm_head"
        prefix = hf_name.removesuffix(".weight")
        if prefix.startswith("model.language_model."):
            return "model." + prefix[len("model.language_model.") :]
        if prefix.startswith("language_model."):
            return prefix[len("language_model.") :]
        return prefix

    def plan_tensor(self, rec: GgufTensorRecord) -> TensorPlan:
        raise NotImplementedError
