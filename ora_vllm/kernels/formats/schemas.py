"""Checkpoint weight schemas for ``ora-vllm`` (GGUF ModelOpt, K-quant sidecar, and EXL3).

Owned cleanly inside ``ora_vllm`` without monkey-patching upstream
``humming.schema.WEIGHT_SCHEMA_MAP``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import torch
from humming import dtypes
from humming import ops as humming_ops
from humming.config import WeightScale2Type, WeightScaleType
from humming.schema.base import BaseWeightSchema
from humming.schema.humming import HummingWeightSchema

from ora_vllm.kernels.formats._specs import (
    IQ1S,
    IQ4_NL,
    IQ4_XS,
    KQUANTS,
    LATTICES,
    MXFP4,
    Q1_0,
    Q2_0,
    Q8_0,
    KQuantState,
)
from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS, pack_exact_from_blocks

BLOCK_QUANT_FORMATS: dict[str, Any] = {
    **LATTICES,
    **IQ1S,
    **KQUANTS,
    "IQ4_NL": IQ4_NL,
    "IQ4_XS": IQ4_XS,
    "MXFP4": MXFP4,
    "Q1_0": Q1_0,
    "Q8_0": Q8_0,
    "Q2_0": Q2_0,
}

EXACT_WIRE_GGUF_LABELS: frozenset[str] = frozenset(EXACT_WIRE_SPECS.keys())


def format_block_size(fmt: Any) -> int:
    return int(getattr(fmt, "block_elements", getattr(fmt, "block_size", 256)))


def qtip_rate(schema: Any) -> float | None:
    """Return the EXL3 bits-per-weight rate for a trellis schema, or None."""
    if not getattr(schema, "use_qtip_trellis", False):
        return None
    b_dtype = getattr(schema, "b_dtype", None)
    if b_dtype is None:
        return None
    bits = int(b_dtype.num_bits) if hasattr(b_dtype, "num_bits") else int(b_dtype)
    if getattr(schema, "qtip_half_rate", False):
        return bits + 0.5
    return float(bits)


def pack_kquant_sidecar_to_blocks(label: str, sidecar: dict[str, torch.Tensor]) -> torch.Tensor:
    """Losslessly pack a pre-unpacked k-quant sidecar (e.g. Q6_K ``in_proj_a/b``) into raw GGUF superblocks."""
    key = label.upper()
    if key not in KQUANTS:
        raise ValueError(f"pack_kquant_sidecar_to_blocks: unsupported k-quant label {label!r}")
    fmt = KQUANTS[key]
    q = sidecar["qweight"]
    d = sidecar["super_group_scale"].to(torch.float16)
    sc = sidecar["group_scale_quant"]
    dmin = sidecar.get("super_group_zero")
    if dmin is not None:
        dmin = dmin.to(torch.float16)
    m = sidecar.get("group_zero_quant")
    if fmt.symmetric:
        st = KQuantState(codes=q.to(torch.int8), scale=d, group_scale=sc.to(torch.int8))
    else:
        st = KQuantState(
            codes=q.to(torch.uint8),
            scale=d,
            group_scale=sc.to(torch.uint8),
            min_scale=dmin,
            group_min=m.to(torch.uint8) if m is not None else None,
        )
    packed = fmt.pack(st)
    return packed["blocks"].contiguous()


def pack_kquant_sidecar_to_exact_wire(
    label: str, sidecar: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert a k-quant sidecar (``qweight``, ``super_group_scale``, ``group_scale_quant``, ...) to exact_wire.

    Zero-pads rows up to a multiple of ``ROWS`` (128) when ``N % 128 != 0`` (e.g. Qwen4
    ``in_proj_a`` / ``in_proj_b`` with ``N=32``); callers pass ``valid_n=N`` at launch.
    """
    from ora_vllm.kernels.formats.gguf.exact_wire import ROWS

    n, k = int(sidecar["qweight"].shape[0]), int(sidecar["qweight"].shape[1])
    blocks = pack_kquant_sidecar_to_blocks(label, sidecar).reshape(n, -1)
    padded_n = ((n + ROWS - 1) // ROWS) * ROWS
    if padded_n != n:
        pad = torch.zeros((padded_n - n, blocks.shape[1]), dtype=blocks.dtype, device=blocks.device)
        blocks = torch.cat([blocks, pad], dim=0)
    return pack_exact_from_blocks(blocks, label, padded_n, k)


@dataclasses.dataclass(kw_only=True)
class ModeloptBlockQuantWeightSchema(BaseWeightSchema):
    """Schema for ModelOpt ``block_quant`` GGUF tensors stored as raw uint8 superblocks.

    Handles:
    - The 16 exact-wire GGUF formats (passed directly to ``pack_exact_wire``).
    - ``Q8_0`` (converted to unmodified upstream ``humming-kernels`` ``uint8`` g32 wire).
    - ``Q2_0`` (converted to unmodified upstream ``humming-kernels`` ``uint2`` g64 zp=1 wire).
    """

    quant_method: str = "modelopt"
    block_format: str
    is_stacked_moe_default: bool = False

    def __post_init__(self) -> None:
        key = self.block_format.upper()
        if key not in BLOCK_QUANT_FORMATS:
            raise ValueError(f"Unsupported block_format {self.block_format!r}")
        self.block_format = key

    @property
    def fmt(self) -> Any:
        return BLOCK_QUANT_FORMATS[self.block_format]

    @property
    def block_size(self) -> int:
        return format_block_size(self.fmt)

    @property
    def block_bytes(self) -> int:
        return int(self.fmt.block_bytes)

    @property
    def is_exact_wire(self) -> bool:
        return self.block_format in EXACT_WIRE_GGUF_LABELS

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
    ) -> dict[str, dict[str, Any]]:
        if shape_k % self.block_size != 0:
            raise ValueError(
                f"{self.block_format}: shape_k={shape_k} is not divisible by block_size={self.block_size}"
            )
        row_bytes = (shape_k // self.block_size) * self.block_bytes
        w_shape = (shape_n, row_bytes) if num_experts is None else (num_experts, shape_n, row_bytes)
        attrs: dict[str, dict[str, Any]] = {
            "weight": {
                "shape": w_shape,
                "dtype": torch.uint8,
                "extra_attrs": {"input_dim": 1, "output_dim": 0},
            }
        }
        if has_bias:
            b_shape = (shape_n,) if num_experts is None else (num_experts, shape_n)
            attrs["bias"] = {
                "shape": b_shape,
                "dtype": param_dtype,
                "extra_attrs": {"output_dim": 0},
            }
        return attrs

    def get_padded_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
    ) -> dict[str, dict[str, Any]]:
        return self.get_tensors_attrs(shape_n, shape_k, param_dtype, num_experts, has_bias)

    def process_loaded_weight(
        self,
        tensor: torch.Tensor,
        name: str,
        *,
        is_stacked_moe: bool = False,
    ) -> torch.Tensor:
        if name != "weight":
            return tensor
        if tensor.dtype != torch.uint8:
            raise ValueError(f"{self.block_format}: expected uint8 weight, got {tensor.dtype}")
        if is_stacked_moe and tensor.ndim == 4:
            # (E, N, K // block_size, block_bytes) -> (E, N, row_bytes)
            e, n = tensor.shape[0], tensor.shape[1]
            return tensor.reshape(e, n, -1).contiguous()
        if not is_stacked_moe and tensor.ndim == 3:
            # (N, K // block_size, block_bytes) -> (N, row_bytes)
            return tensor.reshape(tensor.shape[0], -1).contiguous()
        return tensor.contiguous()

    def to_humming_schema(self, param_dtype: torch.dtype) -> HummingWeightSchema:
        """Return the unmodified upstream ``HummingWeightSchema`` for ``Q8_0`` or ``Q2_0``."""
        bs_dt = dtypes.bfloat16 if param_dtype == torch.bfloat16 else dtypes.float16
        if self.block_format == "Q8_0":
            return HummingWeightSchema(
                b_dtype=dtypes.uint8,
                bs_dtype=bs_dt,
                weight_scale_type=WeightScaleType.GROUP,
                weight_scale_group_size=32,
                has_zero_point=False,
                is_fp_zero_point=False,
            )
        if self.block_format == "Q2_0":
            return HummingWeightSchema(
                b_dtype=dtypes.uint2,
                bs_dtype=bs_dt,
                weight_scale_type=WeightScaleType.GROUP,
                weight_scale_group_size=64,
                has_zero_point=True,
                is_fp_zero_point=False,
            )
        raise ValueError(
            f"to_humming_schema is only for Q8_0/Q2_0; {self.block_format} uses exact_wire directly"
        )

    def convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
    ) -> tuple[HummingWeightSchema, dict[str, torch.Tensor]]:
        """Unpack ``Q8_0`` or ``Q2_0`` raw uint8 superblocks into upstream ``HummingWeightSchema`` tensors."""
        if self.block_format not in ("Q8_0", "Q2_0"):
            raise ValueError(f"{self.block_format} must run through exact_wire, not convert_humming")
        if num_experts is not None:
            raise ValueError(f"MoE {self.block_format} conversion is not supported via convert_humming")
        shape_n = sum(shape_n_stacks)
        shape_k = sum(shape_k_stacks)
        raw_w = tensors["weight"].contiguous()
        dev = raw_w.device
        out: dict[str, torch.Tensor] = {}
        humming_schema = self.to_humming_schema(param_dtype)

        if self.block_format == "Q2_0":
            if shape_n % 32 != 0:
                raise ValueError(f"Q2_0: N={shape_n} must be a multiple of 32 for 2-bit zero-point packing")
            st = self.fmt.unpack({"blocks": raw_w.cpu()}, shape=(shape_n, shape_k))
            codes = st.codes.reshape(shape_n, shape_k).to(device=dev, dtype=torch.int32).contiguous()
            weight_humming = humming_ops.pack_weight(codes, num_bits=2)
            weight_scale = (
                st.scale.reshape(shape_n, shape_k // 64).to(device=dev, dtype=param_dtype).contiguous()
            )
            zero_point = torch.full(
                (shape_n // 16, shape_k // 64),
                0x55555555,
                dtype=torch.int32,
                device=dev,
            )
            out["weight"] = weight_humming
            out["weight_scale"] = weight_scale
            out["zero_point"] = zero_point
        else:
            # Q8_0 (34 bytes per 32-element block: 2-byte fp16 scale d + 32 signed int8 codes)
            blks = raw_w.reshape(shape_n, shape_k // 32, 34)
            scale = blks[..., :2].contiguous().view(torch.float16).reshape(shape_n, shape_k // 32)
            codes_i8 = blks[..., 2:].contiguous().view(torch.int8).reshape(shape_n, shape_k)
            q_unsigned = (codes_i8.to(torch.int32) + 128).contiguous()
            out["weight"] = humming_ops.pack_weight(q_unsigned, num_bits=8)
            out["weight_scale"] = scale.to(dtype=param_dtype).contiguous()

        if "bias" in tensors and tensors["bias"] is not None:
            out["bias"] = tensors["bias"].to(dtype=param_dtype).contiguous()
        return humming_schema, out


@dataclasses.dataclass(frozen=True, kw_only=True)
class Exl3CheckpointSpec:
    """Parsed EXL3 checkpoint metadata (reads ``use_qtip_trellis`` / ``qtip_*`` config keys)."""

    b_dtype: dtypes.DataType
    qtip_codebook: str = "mul1"
    qtip_hadamard_block: int = 128
    qtip_output_hadamard: bool = True
    qtip_half_rate: bool = False
    use_qtip_trellis: bool = True
    weight_scale_type: WeightScaleType = WeightScaleType.TENSOR
    weight_scale_2_type: WeightScale2Type = WeightScale2Type.NONE
    bs_dtype: dtypes.DataType | None = None
    storage_layout: Literal["humming", "native_trellis"] = "humming"

    def __post_init__(self) -> None:
        if self.storage_layout not in ("humming", "native_trellis"):
            raise ValueError(f"Unsupported EXL3 storage_layout {self.storage_layout!r}")

    @property
    def rate(self) -> float:
        return self.b_dtype.num_bits + 0.5 if self.qtip_half_rate else float(self.b_dtype.num_bits)

    @property
    def k2(self) -> int:
        return int(round(self.rate * 2))

    @property
    def format_label(self) -> str:
        r = self.rate
        r_str = str(int(r)) if float(r).is_integer() else f"{r:g}"
        return f"K{r_str}:{self.qtip_codebook}"

    def process_loaded_weight(self, tensor: torch.Tensor, name: str, **_: Any) -> torch.Tensor:
        return tensor.contiguous()

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype = torch.float16,
        num_experts: int | None = None,
        has_bias: bool = False,
    ) -> dict[str, dict[str, Any]]:
        block = int(self.qtip_hadamard_block or 128)
        if shape_k % block != 0 or shape_n % block != 0:
            raise ValueError(
                f"EXL3 {self.format_label} requires N/K multiples of {block}, got ({shape_n}, {shape_k})"
            )
        k2 = self.k2
        if self.storage_layout == "native_trellis":
            attrs: dict[str, dict[str, Any]] = {
                "weight": {
                    "shape": (shape_k // 16, shape_n // 16, 8 * k2),
                    "dtype": torch.int16,
                    "extra_attrs": {"input_dim": 0, "output_dim": 1},
                },
                "qtip_su": {
                    "shape": (shape_k,),
                    "dtype": torch.float16,
                    "extra_attrs": {"input_dim": 0},
                },
            }
        else:
            w_cols = (shape_n * k2) // 4
            scale_dt = torch.float16 if param_dtype in (torch.float16, torch.bfloat16) else param_dtype
            attrs = {
                "weight": {
                    "shape": (shape_k // 16, w_cols),
                    "dtype": torch.int32,
                    "extra_attrs": {"input_dim": 0, "output_dim": 1, "is_transposed": True},
                },
                "weight_scale": {
                    "shape": (shape_n, 1),
                    "dtype": scale_dt,
                    "extra_attrs": {"output_dim": 0, "scale_type": "channel"},
                },
                "qtip_su": {
                    "shape": (shape_k,),
                    "dtype": torch.float16,
                    "extra_attrs": {"input_dim": 0},
                },
            }
        if self.qtip_output_hadamard:
            attrs["qtip_sv"] = {
                "shape": (shape_n,),
                "dtype": torch.float16,
                "extra_attrs": {"output_dim": 0},
            }
        if has_bias:
            attrs["bias"] = {
                "shape": (shape_n,),
                "dtype": param_dtype,
                "extra_attrs": {"output_dim": 0},
            }
        if num_experts is not None:
            for meta in attrs.values():
                meta["shape"] = (int(num_experts), *meta["shape"])
        return attrs

    def get_padded_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype = torch.float16,
        num_experts: int | None = None,
        has_bias: bool = False,
    ) -> dict[str, dict[str, Any]]:
        return self.get_tensors_attrs(shape_n, shape_k, param_dtype, num_experts, has_bias)

    @classmethod
    def from_config_dict(cls, cfg: dict[str, Any]) -> "Exl3CheckpointSpec | None":
        if not cfg.get("use_qtip_trellis", False):
            return None
        raw_bd = cfg.get("b_dtype")
        if raw_bd is None:
            return None
        bd = getattr(dtypes, raw_bd) if isinstance(raw_bd, str) else raw_bd
        raw_bs = cfg.get("bs_dtype")
        bs = getattr(dtypes, raw_bs) if isinstance(raw_bs, str) else raw_bs
        if "qtip_codebook" in cfg:
            raw_cb = cfg["qtip_codebook"]
            from ora_vllm.kernels.formats.exl3 import _resolve_codebook_name

            cb_name, cb_err = _resolve_codebook_name(raw_cb)
            if cb_err is not None or cb_name is None:
                raise ValueError(cb_err or f"Unsupported EXL3 qtip_codebook {raw_cb!r}")
        else:
            cb_name = "mul1"
        return cls(
            b_dtype=bd,
            qtip_codebook=cb_name,
            qtip_hadamard_block=int(cfg.get("qtip_hadamard_block", 128)),
            qtip_output_hadamard=bool(cfg.get("qtip_output_hadamard", True)),
            qtip_half_rate=bool(cfg.get("qtip_half_rate", False)),
            bs_dtype=bs,
            storage_layout=str(cfg.get("storage_layout", "humming")),  # type: ignore[arg-type]
        )
