"""Dense-layer route selection as pure functions of (M, format, arch).

``humming_lattice_gemm`` and ``humming_wire_gemm`` pick, per call, which of
several implementations serves a dense 16-bit-activation GGUF layer: the
blockIdx.z-batched wire GEMV up to the arch's tuned ``max_shape_m``, one of
the workspace prefill routes at or above the arch's per-format threshold
(int8 wire + W8A8 mainloop, per-row-scaled fp8 workspace + fp8 GEMM, bf16
dequant + cuBLAS), and otherwise the decode-at-load MMA mainloop. The
decision used to live inline in the ops; it is factored here so that the
ops and everything that has to *predict* the route without running it —
the autotuner (which measures a cell's mainloop only at the M the dispatch
actually launches it for, and tunes the W8A8 workspace mainloop only inside
the band the int8 route serves), the served-route audits, the tests — share
one definition. The ops call these functions and branch on the result.

Vocabulary (``Route`` values):

* ``"gemv"``     — wire GEMV (``resolve_decode_gemv_config``, M <= max_shape_m)
* ``"ws_i8"``    — int8 workspace (lattice g32 magnitude formats; B5e)
* ``"ws_fp8"``   — fp8 workspace + fp8 GEMM (k-quants; A1)
* ``"dequant"``  — bf16 dequant + cuBLAS (lattice prefill table)
* ``"mainloop"`` — the compressed-weight MMA mainloop (the tuned cell)
* ``"gguf_exact_gemv"`` / ``"gguf_exact_prefill"`` — the exact-GGUF decode GEMV (M <= 8) and prefill GEMM
  (M > 8) of a layer that holds the exact wire (``gguf_exact_route``; ``ora_vllm.kernels.ops.gguf_exact``)
* ``"gguf_exact_prefill_i8"`` — the exact-GGUF INT8 prefill GEMM that decodes the wire inside the kernel
  (``ora_vllm.kernels.exact_wire.dense_i8``)
* ``"gguf_exact_scratch_bf16"`` / ``"gguf_exact_scratch_int8"`` — the prefill of an exact-GGUF layer that
  decodes its weights into a temporary buffer (M >= ``dense_scratch_min_m``; ``ora_vllm.kernels.exact_wire.dense_ws``)
* ``"exl3_exact_gemv"`` / ``"exl3_exact_prefill"`` — the dense exact-EXL3 decode (M <= 8) and FP16-MMA
  prefill (M > 8) of a layer that holds the EXL3 exact wire (``exl3_exact_route``; ``ora_vllm.kernels.ops.exl3_exact``)
* ``"exl3_exact_prefill_f16acc"`` — the opt-in exact-EXL3 prefill with FP16 accumulation
  (M >= ``EXL3_EXACT_F16ACC_MIN_M``; ``ora_vllm.kernels.exact_wire.dense_exl3_f16acc``)
* ``"exl3_exact_scratch_fp16"`` — the exact-precision dense EXL3 prefill that decodes panels into a
  temporary FP16 buffer and runs FP32-accumulated cuBLAS GEMM (M >= ``dense_scratch_min_m("fp16", sm)``;
  ``ora_vllm.kernels.exact_wire.dense_exl3_ws``)

The arch is explicit (:class:`ora_vllm.kernels.arch.Arch`): the caller resolves it once — the
op from ``inputs.device``, the layer methods from the layer's parameters,
a test symbolically with ``Arch.for_sm`` or a stub — and these functions
read only its tables.
"""

from __future__ import annotations

import enum
import logging
from typing import TYPE_CHECKING, Literal

from ora_vllm.kernels.config import switches

logger = logging.getLogger(__name__)
_LOGGED_PREFILL_FALLBACK: set[str] = set()

if TYPE_CHECKING:
    from ora_vllm.kernels.arch import Arch

Route = Literal[
    "gemv",
    "ws_i8",
    "ws_fp8",
    "dequant",
    "mainloop",
    "gguf_exact_gemv",
    "gguf_exact_prefill",
    "gguf_exact_prefill_i8",
    "gguf_exact_scratch_bf16",
    "gguf_exact_scratch_int8",
    "exl3_exact_gemv",
    "exl3_exact_prefill",
    "exl3_exact_prefill_f16acc",
    "exl3_exact_scratch_fp16",
]

GEMV: Route = "gemv"
WS_I8: Route = "ws_i8"
WS_FP8: Route = "ws_fp8"
DEQUANT: Route = "dequant"
MAINLOOP: Route = "mainloop"
GGUF_EXACT_GEMV: Route = "gguf_exact_gemv"
GGUF_EXACT_PREFILL: Route = "gguf_exact_prefill"
GGUF_EXACT_PREFILL_I8: Route = "gguf_exact_prefill_i8"
GGUF_EXACT_SCRATCH_BF16: Route = "gguf_exact_scratch_bf16"
GGUF_EXACT_SCRATCH_INT8: Route = "gguf_exact_scratch_int8"
EXL3_EXACT_GEMV: Route = "exl3_exact_gemv"
EXL3_EXACT_PREFILL: Route = "exl3_exact_prefill"
EXL3_EXACT_PREFILL_F16ACC: Route = "exl3_exact_prefill_f16acc"
EXL3_EXACT_SCRATCH_FP16: Route = "exl3_exact_scratch_fp16"
VALID_GGUF_EXACT_PREFILL_MODES: tuple[str, ...] = switches.REGISTRY[
    "ORA_PREFILL_MODE"
].choices
# The routes that decode the weights into a temporary buffer, and the numerics each one runs
# (``ora_vllm.kernels.exact_wire.dense_ws``)
GGUF_EXACT_SCRATCH_NUMERICS: dict[Route, str] = {
    GGUF_EXACT_SCRATCH_BF16: "bf16",
    GGUF_EXACT_SCRATCH_INT8: "int8",
}
VALID_EXL3_EXACT_PREFILL_MODES: tuple[str, ...] = switches.REGISTRY[
    "ORA_EXL3_PREFILL_MODE"
].choices


def validate_gguf_exact_prefill_mode(prefill_mode: str, *, engine: str | None = None) -> str:
    """Validate ``prefill_mode`` (and optional ``engine`` compatibility) in one shared helper."""
    if prefill_mode not in VALID_GGUF_EXACT_PREFILL_MODES:
        raise ValueError(
            f"unsupported exact-GGUF prefill_mode {prefill_mode!r}; "
            f"expected one of {VALID_GGUF_EXACT_PREFILL_MODES}"
        )
    if engine is not None and engine != "mma" and prefill_mode != "bf16":
        raise ValueError(
            f"exact-GGUF prefill_mode={prefill_mode!r} is supported only for engine='mma' "
            f"(got engine={engine!r})"
        )
    return prefill_mode


def validate_exl3_exact_prefill_mode(prefill_mode: str) -> str:
    """Validate ``prefill_mode`` for dense EXL3 exact_wire in one shared helper."""
    if prefill_mode not in VALID_EXL3_EXACT_PREFILL_MODES:
        raise ValueError(
            f"unsupported exact-EXL3 prefill_mode {prefill_mode!r}; "
            f"expected one of {VALID_EXL3_EXACT_PREFILL_MODES}"
        )
    return prefill_mode


def _warn_prefill_fallback_once(key: str, message: str, *args: object) -> None:
    if key in _LOGGED_PREFILL_FALLBACK:
        return
    _LOGGED_PREFILL_FALLBACK.add(key)
    logger.warning(message, *args)


def warn_gguf_exact_int8_fallback_once(reason: str, mode: str = "int8") -> None:
    _warn_prefill_fallback_once(
        f"gguf:{mode}:{reason}",
        "ORA_PREFILL_MODE=%s ignored (%s); falling back to exact path",
        mode,
        reason,
    )


def warn_gguf_exact_scratch_fallback_once(reason: str, numerics: str) -> None:
    _warn_prefill_fallback_once(
        f"gguf:scratch:{numerics}:{reason}",
        "exact-GGUF %s prefill through the temporary scratch is not possible (%s); "
        "using the exact bf16 kernel",
        numerics,
        reason,
    )


def warn_exl3_exact_prefill_fallback_once(reason: str, mode: str = "fp16_accum") -> None:
    _warn_prefill_fallback_once(
        f"exl3:{mode}:{reason}",
        "ORA_EXL3_PREFILL_MODE=%s ignored (%s); falling back to default path",
        mode,
        reason,
    )


# lattice formats whose records the int8 wire dequant can expand (the g32
# magnitude formats: IQ2_XXS, IQ3_XXS, IQ3_S) — the W8A8 workspace route
LATTICE_I8_FORMATS: frozenset[int] = frozenset({1, 4, 5})
# integer wire widths the wire decode GEMV serves (Q8_0 has its own kernel);
# its int8 dp4a path covers all of them, 5 / 6 bits only that path
WIRE_GEMV_BITS = (2, 4, 5, 6)
# Minimum N at which SM89/SM120/SM121 default k-quant tables set max_shape_m=0
# so vocab-scale heads (e.g. untied lm_head) serve exact 16-bit logits on the
# compressed-scale MMA mainloop instead of the int8-activation wire GEMV.
KQUANT_GIANT_VOCAB_MIN_N = 65536


class GemvMode(enum.IntEnum):
    """A layer's decode-GEMV mode: the second element of
    ``HummingLayerMethod._decode_gemv_mode`` and the key of the tuned
    decode-GEMV tables. Not the kernel's ``kScaleMode``
    (:class:`KernelScaleMode`): 3 is lattice here and NVFP4 there.

    4 and 5 name (format, dequant path) pairs whose tuned config differs
    from their wire scale mode's; the kernel runs them as one of its own
    modes (``wire_gemv_kernel_modes``):
      4  IQ4_NL / IQ4_XS: uint4 g128 wire through the iq4 LUT (kernel mode 0/1)
      5  NVFP4: e2m1 codes, fp8 e4m3 group-16 scales, fp32 tensor scale (kernel
         mode 3, the tensor scale in the zero-point slot, the e2m1 LUT). The
         layer is W4A16 but this GEMV is int8 dp4a only: it quantizes the bf16
         activations to int8 (absmax, one scale per 16 values; the x_reg configs
         per finer run), so its outputs differ from the mainloop's by that gap"""

    PLAIN = 0  # symmetric group scales
    FP_ZERO = 1  # fp zero point
    KQUANT = 2  # compressed k-quant scales (the fp8 workspace route's precondition)
    LATTICE = 3  # lattice i-quant records (their own kernels and op)
    IQ4_LUT = 4
    NVFP4 = 5


class KernelScaleMode(enum.IntEnum):
    """Scale mode identifier for wire GEMV."""

    PLAIN = 0
    FP_ZERO = 1
    KQUANT = 2
    NVFP4 = 3


KQUANT_SCALE_MODE = GemvMode.KQUANT
IQ4_LUT_TABLE_MODE = GemvMode.IQ4_LUT
NVFP4_SCALE_MODE = GemvMode.NVFP4


def gemv_table_mode(scale_mode: int, iq4_lut: bool) -> int:
    """The decode-GEMV table key of a wire layer (``resolve_decode_gemv_config``)."""
    return IQ4_LUT_TABLE_MODE if iq4_lut else scale_mode


def wire_gemv_kernel_modes(scale_mode: int, *, iq4_lut: bool, iq4_lut_table: int,
                           lut_variant: int) -> tuple[int, int]:
    """``(kScaleMode, kIq4Lut)`` the wire GEMV kernel runs a layer with.
    ``lut_variant`` is the config's table placement (1 register, 2 smem);
    variants 3/4 are the same placements over the doubled-e2m1 table (MXFP4
    IQ4 wires, NVFP4)."""
    if scale_mode == GemvMode.NVFP4:
        return KernelScaleMode.NVFP4, lut_variant + 2
    if iq4_lut:
        return scale_mode, lut_variant + 2 * iq4_lut_table
    return scale_mode, 0


# SM80..SM121 MMA dense exact_wire decode capacities (dense.py / dense_exl3.py)
GGUF_EXACT_MMA_DECODE_MAX_M = 8
EXL3_EXACT_MMA_DECODE_MAX_M = 8
# Rows from which prefill_mode="fp16_accum" runs the FP16-accumulated EXL3 kernel. Its fixed 128-row tile
# leaves a smaller call mostly idle, so the FP32-accumulated kernel is faster there.
EXL3_EXACT_F16ACC_MIN_M = 128
# Dense EXL3 fused prefill soft target is 16 MiB (hard cap 32 MiB) with minimum 16-row chunks -> K <= 524,288.
EXL3_EXACT_XH_BUDGET_BYTES = 16 * 1024 * 1024
EXL3_EXACT_MAX_K = EXL3_EXACT_XH_BUDGET_BYTES // (16 * 2)


def exact_wire_mma_sm_supported(sm_version: int) -> bool:
    """Whether ``sm_version`` is eligible for the dense MMA exact_wire engines (GGUF and EXL3):
    SM80..SM121 excluding SM10x (B200 sm_100 / B300 sm_103) and SM11x."""
    sm = int(sm_version)
    return 80 <= sm <= 121 and (sm // 10) not in (10, 11)


gguf_exact_mma_sm_supported = exact_wire_mma_sm_supported


# MXFP4 INT8 prefill uses the fused in-kernel path (not the W8A8 scratch buffer) so every E8M0 exponent
# stays exact; its row floor is independent of ``dense_scratch_min_m("int8", sm_version)``.
GGUF_EXACT_MXFP4_I8_MIN_M = 512


def dense_scratch_min_m(mode: str, sm_version: int) -> int:
    """Rows from which an exact-wire dense prefill in ``mode`` (``"bf16"``, ``"int8"``, or ``"fp16"``)
    decodes its weights into a temporary buffer. The decode costs the same at every M, so only a large
    call repays it."""
    if not exact_wire_mma_sm_supported(sm_version):
        raise ValueError(f"dense exact_wire prefill is unsupported on sm_{sm_version}")
    from ora_vllm.kernels.arch import Arch

    return Arch.for_sm(sm_version).policy.dense_scratch_min_m_for_mode(mode)


def gguf_exact_prefill_floor(fmt: str, numerics: str, sm_version: int) -> int:
    """Smallest row count that leaves the fused exact-BF16 prefill kernel under ``allow_scratch``
    for ``fmt`` in resolved ``numerics`` on ``sm_version``."""
    scratch_min = dense_scratch_min_m(numerics, sm_version)
    if numerics == "int8" and fmt == "MXFP4":
        return GGUF_EXACT_MXFP4_I8_MIN_M
    return scratch_min


def resolve_gguf_exact_prefill_policy(mode: str, arch: "Arch") -> str:
    """The numerics (``"bf16"`` or ``"int8"``) prefill ``mode`` runs on ``arch``. ``"auto"`` takes INT8 on a
    card that runs FP32-accumulated BF16 MMA at half rate, else exact BF16."""
    validate_gguf_exact_prefill_mode(mode)
    if mode == "auto":
        return "int8" if arch.is_half_rate_fp32_accum else "bf16"
    return mode


def gguf_exact_mma_format(meta) -> str | None:
    """The GGUF exact_wire label of a dense ``LayerConfig``/``HummingLayerMeta`` that can
    convert losslessly to exact_wire for the SM80..SM121 MMA dense engine, or ``None``."""
    from ora_vllm.kernels.formats.gguf.exact_wire import resolve_humming_fields_exact_wire_format

    if getattr(meta, "_source_hadamard_block_size", 0) not in (0, 1, None):
        return None
    if getattr(meta, "gguf_exact", None) is not None:
        return str(meta.gguf_exact)
    return resolve_humming_fields_exact_wire_format(meta)


def gguf_exact_format(meta, engine: str = "mma") -> str | None:
    """The GGUF exact_wire label of a dense layer meta for ``engine="mma"``, or ``None``."""
    if engine != "mma":
        raise ValueError(f"unsupported exact-GGUF engine {engine!r}; expected 'mma'")
    return gguf_exact_mma_format(meta)


def gguf_exact_decode_max_m(fmt: str = "IQ3_S", engine: str = "mma") -> int:
    """Largest M served by the dense MMA exact-GGUF decode kernel."""
    if engine != "mma":
        raise ValueError(f"unsupported exact-GGUF engine {engine!r}; expected 'mma'")
    return GGUF_EXACT_MMA_DECODE_MAX_M


def gguf_exact_prefill_mode(*, allow_int8: bool = True) -> str:
    """Resolve ``ORA_PREFILL_MODE`` for a dense MMA exact_wire layer.

    Raises ``ValueError`` if an unknown choice is set. Returns ``"bf16"`` when
    ``allow_int8=False`` (e.g. untied ``ParallelLMHead``, so logits never receive
    INT8 activation quantization error).
    """
    mode = switches.choice("ORA_PREFILL_MODE")
    return mode if allow_int8 else "bf16"


def gguf_exact_route(
    shape_m: int,
    fmt: str = "IQ3_S",
    engine: str = "mma",
    prefill_mode: str = "bf16",
    *,
    arch: "Arch | None" = None,
    shape_k: int | None = None,
    allow_scratch: bool | None = None,
) -> Route:
    """The route ``humming_gguf_exact_gemm`` takes for ``shape_m`` rows of a dense MMA exact-GGUF layer.

    Up to ``gguf_exact_decode_max_m(fmt, engine)`` rows this is the decode kernel, above it a prefill GEMM.
    Prefill calls need ``arch``. There ``resolve_gguf_exact_prefill_policy`` turns ``prefill_mode`` into
    BF16 or INT8 numerics:

    * with ``allow_scratch``, a call of ``gguf_exact_prefill_floor(fmt, numerics, arch.sm_version)`` rows or
      more leaves the fused exact-BF16 kernel (decoding weights into a temporary buffer for every non-MXFP4
      format, and taking the fused INT8 kernel for MXFP4 INT8 so every E8M0 exponent stays exact), and a
      smaller call takes the exact BF16 kernel in both numerics;
    * without it, every call decodes the weights inside the kernel, in the numerics of the mode.

    A layer too wide (``shape_k``) for the temporary buffer (``dense_ws_fits``), or for INT8 inside the kernel
    (``DENSE_I8_MAX_K``), takes the exact BF16 kernel.
    ``allow_scratch=None`` reads ``ORA_PREFILL_SCRATCH``; an untied ``lm_head`` passes False.
    """
    if engine != "mma":
        raise ValueError(f"unsupported exact-GGUF engine {engine!r}; expected 'mma'")
    validate_gguf_exact_prefill_mode(prefill_mode, engine=engine)
    if shape_m <= gguf_exact_decode_max_m(fmt, engine):
        return GGUF_EXACT_GEMV
    if arch is None:
        raise ValueError("gguf_exact_route(engine='mma') needs arch for a prefill call")
    numerics = resolve_gguf_exact_prefill_policy(prefill_mode, arch)
    if allow_scratch is None:
        allow_scratch = switches.on("ORA_PREFILL_SCRATCH")
    if allow_scratch:
        if shape_m < gguf_exact_prefill_floor(fmt, numerics, arch.sm_version):
            return GGUF_EXACT_PREFILL
        if numerics == "bf16" or fmt != "MXFP4":
            from ora_vllm.kernels.exact_wire.dense_ws import dense_ws_fits

            if shape_k is not None and not dense_ws_fits(numerics, shape_k):
                return GGUF_EXACT_PREFILL
            return GGUF_EXACT_SCRATCH_BF16 if numerics == "bf16" else GGUF_EXACT_SCRATCH_INT8
    if numerics == "int8":
        from ora_vllm.kernels.exact_wire.dense_i8 import DENSE_I8_MAX_K

        if shape_k is None or shape_k <= DENSE_I8_MAX_K:
            return GGUF_EXACT_PREFILL_I8
    return GGUF_EXACT_PREFILL


def exl3_exact_prefill_mode() -> str:
    """Resolve ``ORA_EXL3_PREFILL_MODE`` for a dense MMA exact_wire EXL3 layer.

    Raises ``ValueError`` if an unknown choice is set.
    """
    mode = switches.choice("ORA_EXL3_PREFILL_MODE")
    return mode


def exl3_exact_spec(meta) -> str | None:
    """The canonical EXL3 exact_wire spec name (e.g. ``'K3.5:mul1'``) of a dense
    ``LayerConfig``/``HummingLayerMeta`` eligible for the SM80..SM121 MMA dense EXL3 engine,
    or ``None``."""
    from ora_vllm.kernels.formats.exl3 import resolve_humming_fields_exl3_exact_wire_spec

    if getattr(meta, "_source_hadamard_block_size", 0) not in (0, 1, None):
        return None
    if getattr(meta, "exl3_exact", None) is not None:
        return str(meta.exl3_exact)
    spec = resolve_humming_fields_exl3_exact_wire_spec(meta)
    return None if spec is None else spec.name


def exl3_exact_decode_max_m() -> int:
    """Largest M served by the dense EXL3 exact_wire inline-FWHT decode kernel."""
    return EXL3_EXACT_MMA_DECODE_MAX_M


def resolve_exl3_exact_prefill_policy(mode: str, arch: "Arch | None" = None) -> str:
    """Resolve ``mode`` (``'fp32_accum'``, ``'fp16_accum'``, or ``'auto'``) to a concrete accumulator mode.

    ``'auto'`` selects ``'fp16_accum'`` on half-rate FP32-accum GPUs (consumer GeForce cards)
    and ``'fp32_accum'`` on full-rate GPUs.
    """
    validate_exl3_exact_prefill_mode(mode)
    if mode == "auto":
        if arch is None:
            raise ValueError("exl3_exact_route(prefill_mode='auto') needs arch")
        return "fp16_accum" if arch.is_half_rate_fp32_accum else "fp32_accum"
    return mode


def torch_mm_supports_out_dtype() -> bool:
    """Whether PyTorch can execute exact FP32-accumulated ``torch.mm(fp16, fp16, out_dtype=torch.float32)``.

    Requires PyTorch >= 2.8 (``aten.mm.dtype_out``) and ``allow_fp16_accumulation=False`` (PyTorch's
    CUDABlas rejects FP16-input, FP32-output GEMM when ``allow_fp16_accumulation`` is enabled).
    """
    import torch

    if not hasattr(torch.ops.aten.mm, "dtype_out"):
        return False
    return not bool(getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False))


def exl3_exact_route(
    shape_m: int,
    prefill_mode: str = "fp32_accum",
    *,
    arch: "Arch | None" = None,
    shape_k: int | None = None,
    allow_scratch: bool | None = None,
) -> Route:
    """The route ``ora_vllm::exl3_exact_gemm`` takes for ``shape_m`` rows."""
    validate_exl3_exact_prefill_mode(prefill_mode)
    if shape_m <= exl3_exact_decode_max_m():
        return EXL3_EXACT_GEMV
    eff_mode = resolve_exl3_exact_prefill_policy(prefill_mode, arch)
    if eff_mode == "fp16_accum":
        if shape_m >= EXL3_EXACT_F16ACC_MIN_M:
            return EXL3_EXACT_PREFILL_F16ACC
        return EXL3_EXACT_PREFILL
    if allow_scratch is None:
        allow_scratch = switches.on("ORA_PREFILL_SCRATCH")
    if allow_scratch and arch is not None and exact_wire_mma_sm_supported(arch.sm_version):
        if shape_m >= dense_scratch_min_m("fp16", arch.sm_version) and torch_mm_supports_out_dtype():
            from ora_vllm.kernels.exact_wire.dense_ws import dense_ws_fits

            if shape_k is None or dense_ws_fits("bf16", shape_k):
                return EXL3_EXACT_SCRATCH_FP16
    return EXL3_EXACT_PREFILL
