"""Dense GGUF exact_wire prefill through a shared temporary scratch (SM80..SM121 excluding SM10x/SM11x).

A call decodes its weights panel by panel (blocks of output columns N) into one buffer of at most 64 MiB
and runs a stock GEMM on each panel:

* ``"int8"``: signed RHT_128 and symmetric INT8 on both operands of the W8A8 ``HummingKernel``.
  Each group of 128 has one scale, BF16 for weights and FP32 for activations.
* ``"bf16"``: the exact BF16 weights, and ``torch.matmul`` / ``torch.addmm``. cuBLAS rounds partial sums to
  BF16 for some shapes, so the rounding error can be larger than that of the kernels that decode the wire.

The temporary activation data of a call stays within 96 MiB. An input that cannot be read in place is copied
in slices of rows through one buffer inside that limit. ``"bf16"`` serves all 16 formats, ``"int8"`` all but
MXFP4. All buffers come from PyTorch's caching allocator and live for one call: this module keeps no
reference to them. The allocator orders the reuse of a block by stream, and a CUDA graph capture takes it
from the pool of the graph.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import json
from typing import ClassVar

import torch
from humming import dtypes
from humming.config import LayerConfig
from humming.kernel.humming import HummingKernel
from humming.ops.launcher import launch_kernel as launch_humming_kernel
from humming.tune import get_heuristics_config

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.dense import (
    _check_dense_aliases,
    _check_dense_common,
    _check_split_counters_arg,
    is_dense_kernel_input,
)
from ora_vllm.kernels.exact_wire.kernels import (
    KernelSpec,
    _check_grid_block,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
    _trait_static_asserts,
    _validate_copies,
    build_kernel,
    table_smem_bytes,
)
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, ROWS, get_exact_wire_spec, get_format_table
from ora_vllm.kernels.jit import get_stream_k_locks_numel, launch_kernel, weight_shape_n
from ora_vllm.kernels.ops.routes import (
    GGUF_EXACT_SCRATCH_INT8,
    GGUF_EXACT_SCRATCH_NUMERICS,
    dense_scratch_min_m,
    gguf_exact_mma_sm_supported,
    gguf_exact_route,
    warn_gguf_exact_int8_fallback_once,
)
from ora_vllm.kernels.ops.workspace import uses_flat_weight
from ora_vllm.kernels.tune.store import cache_generation

DENSE_WS_WEIGHT_CAP_BYTES = 64 * 1024 * 1024
DENSE_WS_ACT_CAP_BYTES = 96 * 1024 * 1024
# Kept free for the BF16 slices of an "int8" input that the activation kernel cannot read in place.
_I8_STAGE_BYTES = 2 * 1024 * 1024
# PyTorch's native allocator can keep a 1 MiB tail on each large allocation.
# Leave room for the codes, scales and staging buffer, plus rounding of bias and locks.
_I8_ALLOCATOR_HEADROOM = 4 * 1024 * 1024
_GROUP = 128  # weights and activations per scale of the W8A8 GEMM
_ALIGN_ROWS = 8  # rows of a BF16 output that fill the GEMM's 16-byte stores
_MAX_INT4_OFFSET = (1 << 32) - 1
# The smallest row limit from the 32-bit int4 output offsets that a call may have. Half of it is above the
# "int8" row threshold, so this limit never splits a call into chunks below the threshold.
_MIN_OUT_CHUNK_ROWS = 1536
# Bit i negates column i, repeated every 128 columns. Each word balances a 32-column affine offset.
_RHT128_SIGN_WORDS = (0x6E871DC1, 0x69E1AA66, 0xDF10A359, 0xB9D27B80)
_WS_SOURCE = (
    "#define WS_RHT128_SIGN_WORDS " + ", ".join(f"0x{word:08x}u" for word in _RHT128_SIGN_WORDS)
    + "\n" + _csrc_include("dense_dequant_ws.cuh") + "\n"
)


@dataclasses.dataclass(frozen=True)
class WsPanel:
    """``panel_n`` wire rows from ``row_offset``. The last ``pad_n`` rows are padding of the wire."""

    row_offset: int
    panel_n: int
    valid_panel_n: int
    pad_n: int


@functools.lru_cache(maxsize=4096)
def plan_ws_panels(
    wire_n: int, valid_n: int, shape_k: int, *, bytes_per_row: int, cap_bytes: int
) -> tuple[WsPanel, ...]:
    """Split ``wire_n`` rows into equal panels of at most ``cap_bytes``.

    A panel is a multiple of 256 rows. The last one takes the rest, a multiple of 128. If 256 rows exceed
    the cap, a panel has 128 rows, one wire block. Panels that hold only padding are left out."""
    _require(
        wire_n > 0 and wire_n % ROWS == 0 and 0 < valid_n <= wire_n
        and shape_k > 0 and shape_k % CHUNK_K == 0 and bytes_per_row > 0 and cap_bytes > 0,
        f"bad panel dims wire_n={wire_n}, valid_n={valid_n}, shape_k={shape_k}, "
        f"bytes_per_row={bytes_per_row}, cap_bytes={cap_bytes}",
    )
    step = 256 if bytes_per_row * 256 <= cap_bytes else ROWS
    cap_rows = max(step, cap_bytes // bytes_per_row // step * step)
    num_panels = -(-wire_n // cap_rows)
    rows = -(-wire_n // num_panels)
    rows = -(-rows // step) * step
    panels = []
    for offset in range(0, valid_n, rows):
        panel_n = min(rows, wire_n - offset)
        valid = min(panel_n, valid_n - offset)
        panels.append(WsPanel(offset, panel_n, valid, panel_n - valid))
    return tuple(panels)


def ws_bytes_per_row(mode: str, shape_k: int) -> int:
    """Scratch bytes of one weight row: INT8 codes and BF16 scales, or BF16 weights."""
    return shape_k + shape_k // _GROUP * 2 if mode == "int8" else 2 * shape_k


def dense_ws_panels(mode: str, wire_n: int, valid_n: int, shape_k: int) -> tuple[WsPanel, ...]:
    """The panels a call in ``mode`` decodes one after another."""
    return plan_ws_panels(
        wire_n, valid_n, shape_k,
        bytes_per_row=ws_bytes_per_row(mode, shape_k), cap_bytes=DENSE_WS_WEIGHT_CAP_BYTES,
    )


def _max_out_rows(y_stride: int) -> int:
    """Largest chunk row count whose 32-bit int4 offsets in ``EpilogueGmemWriter`` stay below 2^32."""
    ldc_int4 = y_stride // _ALIGN_ROWS
    return max(0, _MAX_INT4_OFFSET // ldc_int4 - 1) if ldc_int4 > 0 else _MAX_INT4_OFFSET


def _i8_act_row_bytes(shape_k: int) -> int:
    """INT8 codes of one activation row, with one FP32 scale per 128."""
    return shape_k + shape_k // _GROUP * 4


def _max_chunk_rows(
    shape_k: int,
    y_stride: int | None = None,
    *,
    cap_bytes: int | None = None,
    extra_row_bytes: int = 0,
) -> int:
    """Rows of INT8 activations that fit ``cap_bytes`` (default ``DENSE_WS_ACT_CAP_BYTES``) and keep 32-bit
    int4 output offsets below 2^32."""
    budget = DENSE_WS_ACT_CAP_BYTES if cap_bytes is None else cap_bytes
    cap = budget // (_i8_act_row_bytes(shape_k) + int(extra_row_bytes))
    if y_stride is not None:
        cap = min(cap, _max_out_rows(y_stride))
    return cap


def _split_rows(m: int, max_rows: int) -> tuple[tuple[int, int], ...]:
    """The fewest ``(start, stop)`` chunks of at most ``max_rows`` rows, of equal size to within one row."""
    chunks = -(-m // max_rows)
    return tuple((m * i // chunks, m * (i + 1) // chunks) for i in range(chunks))


def plan_ws_m_chunks(
    m: int,
    shape_k: int,
    *,
    y_stride: int | None = None,
    cap_bytes: int | None = None,
    extra_row_bytes: int = 0,
) -> tuple[tuple[int, int], ...]:
    """The row chunks of an ``"int8"`` call under the activation cap and the 32-bit output-offset bound."""
    max_rows = _max_chunk_rows(
        shape_k, y_stride=y_stride, cap_bytes=cap_bytes, extra_row_bytes=extra_row_bytes
    )
    _require(max_rows >= 1, f"cannot chunk int8 rows for shape_k={shape_k}, y_stride={y_stride}")
    return _split_rows(m, max_rows)


def dense_ws_fits(mode: str, shape_k: int) -> bool:
    """Whether the scratch holds the smallest panel, one wire block, of a layer with ``shape_k`` columns."""
    return ws_bytes_per_row(mode, shape_k) * ROWS <= DENSE_WS_WEIGHT_CAP_BYTES


def _layer_fallback_reason(mode: str, valid_n: int, shape_k: int) -> str | None:
    if not dense_ws_fits(mode, shape_k):
        return f"{ROWS} rows of K={shape_k} exceed the {DENSE_WS_WEIGHT_CAP_BYTES >> 20} MiB scratch"
    if mode == "int8":
        if valid_n % _ALIGN_ROWS != 0:
            return f"N={valid_n} is not a multiple of {_ALIGN_ROWS}"
        if _max_out_rows(valid_n) < _MIN_OUT_CHUNK_ROWS:
            return f"N={valid_n} exceeds the 32-bit int4 offset bound"
    return None


def dense_ws_fallback_reason(
    mode: str, valid_n: int, shape_k: int, out: torch.Tensor | None = None
) -> str | None:
    """Why a call cannot use ``mode``, or None. The W8A8 GEMM writes 16-byte vectors with 32-bit int4
    offsets, so ``"int8"`` needs aligned output rows and a row stride whose chunks stay in range."""
    reason = _layer_fallback_reason(mode, valid_n, shape_k)
    if reason is not None or mode != "int8" or out is None:
        return reason
    y_stride = int(out.stride(0))
    if y_stride % _ALIGN_ROWS != 0 or int(out.data_ptr()) % 16 != 0:
        return "the output rows are not 16-byte aligned"
    if _max_out_rows(y_stride) < _MIN_OUT_CHUNK_ROWS:
        return f"output row stride {y_stride} exceeds the 32-bit int4 offset bound"
    return None


def resolve_dense_ws_install_mode(
    prefill_mode: str,
    fmt_name: str,
    valid_n: int,
    shape_k: int,
    device: torch.device,
    *,
    allow_scratch: bool | None = None,
) -> str:
    """The prefill mode to install a layer on ``device`` with: ``"bf16"``, with one warning, if its large
    calls would decode INT8 weights into the scratch and its shape rules that out."""
    reason = _layer_fallback_reason("int8", valid_n, shape_k)
    if prefill_mode == "bf16" or reason is None:
        return prefill_mode
    arch = Arch.of(device)
    route = gguf_exact_route(
        dense_scratch_min_m("int8", arch.sm_version), fmt_name, engine="mma", prefill_mode=prefill_mode,
        arch=arch, shape_k=shape_k, allow_scratch=allow_scratch,
    )
    if route != GGUF_EXACT_SCRATCH_INT8:
        return prefill_mode
    warn_gguf_exact_int8_fallback_once(reason, prefill_mode)
    return "bf16"


@dataclasses.dataclass(kw_only=True)
class _DenseDequantKernel(_ExactWireKernelBase):
    """Decodes one panel. One cubin serves every N: the panel is a launch argument."""

    fmt_name: str
    shape_k: int
    copies: int = 0

    def _template_args(self) -> str:
        """The template arguments between K and the table copies."""
        return ""

    def init_kernel(self) -> None:
        spec = get_exact_wire_spec(self.fmt_name)
        _require(
            gguf_exact_mma_sm_supported(self.sm_version),
            f"{type(self).__name__} is unsupported on sm_{self.sm_version}",
        )
        _require(self.shape_k > 0 and self.shape_k % CHUNK_K == 0, f"bad shape_k={self.shape_k}")
        copies = _validate_copies(spec, self.copies)
        self.dynamic_smem = table_smem_bytes(spec, copies)
        self.block_threads = 256
        self.code = f"{_WS_SOURCE}{_trait_static_asserts(spec)}using sm120_unified::{self.name};\n"
        self.kernel_expr = (
            f"{self.name}<sm120_unified::{spec.cpp_trait}, {self.shape_k}u, "
            f"{self._template_args()}{copies}u>"
        )
        self.prepare()


@dataclasses.dataclass(kw_only=True)
class DenseExactWireDequantI8Kernel(_DenseDequantKernel):
    """Decodes a panel into the weight operands of the W8A8 GEMM (``dense_dequant_i8_kernel``)."""

    name: ClassVar[str] = "dense_dequant_i8_kernel"
    flat: bool = False

    def _template_args(self) -> str:
        return f"{int(self.flat)}u, "


@dataclasses.dataclass(kw_only=True)
class DenseExactWireDequantBf16Kernel(_DenseDequantKernel):
    """Decodes a panel into row-major BF16 weights (``dense_dequant_bf16_kernel``)."""

    name: ClassVar[str] = "dense_dequant_bf16_kernel"


def dense_ws_i8_kernel_spec(fmt_name: str, shape_k: int, flat: bool) -> KernelSpec:
    """The ``"int8"`` decode kernel. ``flat``: the K-chunk-major code layout (``uses_flat_weight``)."""
    spec = get_exact_wire_spec(fmt_name)
    return DenseExactWireDequantI8Kernel, {
        "fmt_name": spec.name, "shape_k": shape_k, "copies": spec.default_p1_copies, "flat": bool(flat),
    }


def dense_ws_bf16_kernel_spec(fmt_name: str, shape_k: int) -> KernelSpec:
    """The ``"bf16"`` decode kernel."""
    spec = get_exact_wire_spec(fmt_name)
    return DenseExactWireDequantBf16Kernel, {
        "fmt_name": spec.name, "shape_k": shape_k, "copies": spec.default_p1_copies,
    }


@dataclasses.dataclass(frozen=True)
class _WsGemm:
    """The W8A8 GEMM of one panel shape."""

    layer_config: str
    code_rows: int  # rows of the code tensor; the scale plane always holds all rows of the panel
    flat: bool
    intervals: tuple[tuple[int, int, dict], ...]  # (rows above, rows up to, tuning config)

    def kernel_specs(self) -> list[KernelSpec]:
        """The kernels ``HummingKernel.prepare_kernels`` builds for these intervals."""
        layer = json.loads(self.layer_config)
        specs = []
        for _, _, tuning in self.intervals:
            kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in (layer | tuning).items()}
            kwargs.pop("num_sms", None)
            specs.append((HummingKernel, kwargs))
        return specs


def ws_i8_layer_config(
    panel_n: int, pad_n: int, shape_k: int, has_bias: bool, sm_version: int
) -> LayerConfig:
    """The W8A8 panel descriptor shared by tuning and scratch prefill."""
    return LayerConfig(
        shape_n=panel_n,
        shape_k=shape_k,
        pad_shape_n=pad_n,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.int8,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        as_dtype=dtypes.float32,
        input_scale_group_size=_GROUP,
        weight_scale_group_size=_GROUP,
        has_bias=has_bias,
        sm_version=sm_version,
    )


def _resolve_ws_i8_gemm(
    panel_n: int, pad_n: int, shape_k: int, has_bias: bool, sm_version: int, device_index: int
) -> _WsGemm:
    config = ws_i8_layer_config(panel_n, pad_n, shape_k, has_bias, sm_version)
    # A call of two or more chunks can have chunks below the threshold when K is large. They have at least
    # half of the row limit, and a third also covers the small buffers that ``ws_i8_act_budget`` reserves.
    min_rows = min(dense_scratch_min_m("int8", sm_version), max(1, _max_chunk_rows(shape_k) // 3))
    intervals = tuple(
        (lo, hi, {**tuning, "num_ctas_per_sm": 1})
        for lo, hi, tuning in get_heuristics_config(config, device=device_index)
        if hi <= 0 or hi >= min_rows  # hi <= 0: no upper limit
    )
    # Bounded ND staging can slice a whole-call scratch invocation into sub-threshold chunks;
    # extending the lowest kept interval to 0 serves those chunks without compiling extra kernels.
    if intervals and intervals[0][0] > 0:
        intervals = ((0, intervals[0][1], intervals[0][2]), *intervals[1:])
    for lo, hi, tuning in intervals:
        _require(
            tuning.get("use_m_major_input_scale", False) is False,
            f"INT8 scratch requires use_m_major_input_scale=False for rows ({lo}, {hi}]",
        )
    config_str = config.to_str()
    return _WsGemm(config_str, weight_shape_n(config), uses_flat_weight(config_str, device_index), intervals)


@functools.lru_cache(maxsize=1024)
def _dense_ws_i8_gemm_cached(
    panel_n: int, pad_n: int, shape_k: int, has_bias: bool, sm_version: int, device_index: int, gen: int
) -> _WsGemm:
    del gen
    return _resolve_ws_i8_gemm(panel_n, pad_n, shape_k, has_bias, sm_version, device_index)


def dense_ws_i8_gemm(
    panel_n: int, pad_n: int, shape_k: int, has_bias: bool, sm_version: int, device_index: int
) -> _WsGemm:
    """The W8A8 GEMM of a panel, with the tuned row intervals that an ``"int8"`` call can reach. Keyed on
    ``store.cache_generation()`` so concurrent tuning invalidation cannot restore stale configs."""
    while True:
        gen = cache_generation()
        gemm = _dense_ws_i8_gemm_cached(panel_n, pad_n, shape_k, has_bias, sm_version, device_index, gen)
        if cache_generation() == gen:
            return gemm


dense_ws_i8_gemm.__wrapped__ = _resolve_ws_i8_gemm  # type: ignore[attr-defined]
dense_ws_i8_gemm.cache_clear = _dense_ws_i8_gemm_cached.cache_clear  # type: ignore[attr-defined]
dense_ws_i8_gemm.cache_info = _dense_ws_i8_gemm_cached.cache_info  # type: ignore[attr-defined]


@functools.lru_cache(maxsize=1024)
def _prepared_gemm_cached(
    panel_n: int, pad_n: int, shape_k: int, has_bias: bool, sm_version: int, device_index: int, gen: int
) -> torch.Tensor:
    gemm = _dense_ws_i8_gemm_cached(panel_n, pad_n, shape_k, has_bias, sm_version, device_index, gen)
    tuning = [list(interval) for interval in gemm.intervals]
    return HummingKernel.prepare_kernels(gemm.layer_config, None, tuning, device_index)


def _prepared_gemm(
    panel_n: int, pad_n: int, shape_k: int, has_bias: bool, sm_version: int, device_index: int
) -> torch.Tensor:
    """The launcher configs of ``dense_ws_i8_gemm``. Keyed on ``store.cache_generation()``."""
    while True:
        gen = cache_generation()
        configs = _prepared_gemm_cached(panel_n, pad_n, shape_k, has_bias, sm_version, device_index, gen)
        if cache_generation() == gen:
            return configs


_prepared_gemm.cache_clear = _prepared_gemm_cached.cache_clear  # type: ignore[attr-defined]
_prepared_gemm.cache_info = _prepared_gemm_cached.cache_info  # type: ignore[attr-defined]


@dataclasses.dataclass(kw_only=True)
class DenseActRht128I8Kernel(_ExactWireKernelBase):
    """One warp per 128 BF16 inputs. All row counts and widths share a cubin."""

    name: ClassVar[str] = "dense_act_rht128_i8_kernel"

    def init_kernel(self) -> None:
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = f"{_WS_SOURCE}using sm120_unified::{self.name};\n"
        self.kernel_expr = f"{self.name}<{self.block_threads}u>"
        self.prepare()


_ACT_KERNEL_SPEC: KernelSpec = (DenseActRht128I8Kernel, {})


def dense_ws_kernel_specs(
    fmt_name: str,
    mode: str,
    wire_n: int,
    valid_n: int,
    shape_k: int,
    has_bias: bool,
    sm_version: int,
    device_index: int,
) -> list[KernelSpec]:
    """The kernels a call in ``mode`` launches at or above the threshold. ``device_index`` is the current
    device."""
    if mode == "bf16":
        return [dense_ws_bf16_kernel_spec(fmt_name, shape_k)]
    panels = dense_ws_panels(mode, wire_n, valid_n, shape_k)
    gemms = [
        dense_ws_i8_gemm(panel_n, pad_n, shape_k, has_bias, sm_version, device_index)
        for panel_n, pad_n in dict.fromkeys((panel.panel_n, panel.pad_n) for panel in panels)
    ]
    specs = [dense_ws_i8_kernel_spec(fmt_name, shape_k, gemms[0].flat), _ACT_KERNEL_SPEC]
    for gemm in gemms:
        specs += gemm.kernel_specs()
    return specs


def _format_table(fmt_name: str, device: torch.device) -> torch.Tensor | None:
    return get_format_table(fmt_name, device) if get_exact_wire_spec(fmt_name).needs_table else None


def _resolve_dequant(spec: KernelSpec, dev_idx: int) -> tuple[object, tuple[int, int, int], int]:
    """Resolve the dequant CUfunction, launch block, and dynamic SMEM once per distinct kernel."""
    kernel = build_kernel(spec)
    return kernel._ready_function(dev_idx), (kernel.block_threads, 1, 1), int(kernel.dynamic_smem)


def _launch_dequant_ready(
    func: object,
    block: tuple[int, int, int],
    shared_bytes: int,
    outputs: tuple[torch.Tensor, ...],
    dims: tuple[int, ...],
    wire_ptr: int,
    dscale_ptr: int,
    table_ptr: int,
    panel: WsPanel,
    k_chunks: int,
    dev_idx: int,
    *,
    pdl: bool,
) -> None:
    """Launch an already-resolved dequant kernel for ``panel``."""
    grid = (panel.panel_n // ROWS, k_chunks, 1)
    _check_grid_block(grid, block)
    args = [
        ctypes.c_void_p(wire_ptr),
        ctypes.c_void_p(dscale_ptr),
        ctypes.c_void_p(table_ptr),
        *(ctypes.c_void_p(t.data_ptr()) for t in outputs),
        ctypes.c_uint32(panel.row_offset // ROWS),
        *(ctypes.c_uint32(v) for v in dims),
    ]
    launch_kernel(
        func, args, grid=grid, block=block, shared_bytes=shared_bytes, pdl=pdl, device_index=dev_idx,
    )


def _ws_i8_views(
    scratch: torch.Tensor, shape_k: int, panel_n: int, code_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Typed ``(codes, scales)`` views of ``scratch`` for one W8A8 panel."""
    code_bytes = code_rows * shape_k
    k_groups = shape_k // _GROUP
    scale_bytes = panel_n * k_groups * 2
    codes = scratch[:code_bytes].view(torch.int32).view(code_rows, shape_k // 4)
    scales = scratch[code_bytes : code_bytes + scale_bytes].view(torch.bfloat16).view(k_groups, panel_n)
    return codes, scales


def _ws_bf16_views(
    scratch: torch.Tensor, shape_k: int, valid_panel_n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Typed ``(weights, weights_t)`` views of ``scratch`` for one BF16 panel."""
    weights = scratch[: valid_panel_n * shape_k * 2].view(torch.bfloat16).view(valid_panel_n, shape_k)
    return weights, weights.t()


def _fill_panel_bias(
    bias: torch.Tensor, panel: WsPanel, dst: torch.Tensor, tmp: torch.Tensor
) -> torch.Tensor:
    """Write ``panel``'s bias rows, padded with zeros and permuted to the W8A8 GEMM column order, into
    ``dst[:panel.panel_n]`` using ``tmp[:panel.panel_n]`` as staging (zero per-panel allocation;
    CUDA-graph safe)."""
    stage = tmp[: panel.panel_n]
    stage[: panel.valid_panel_n].copy_(bias[panel.row_offset : panel.row_offset + panel.valid_panel_n])
    if panel.pad_n:
        stage[panel.valid_panel_n :].zero_()
    out = dst[: panel.panel_n]
    out.view(-1, 4, 4, 2).copy_(stage.view(-1, 4, 4, 2).transpose(1, 2))
    return out


def _stream_k_locks(
    split_counters: torch.Tensor | None, device: torch.device
) -> tuple[torch.Tensor, bool]:
    """``(locks, allocated)``: the caller's zeroed counters if they fit the W8A8 launcher, else a new
    buffer. Both kinds of kernel leave the buffer zeroed."""
    numel = get_stream_k_locks_numel(device)
    if (
        split_counters is not None
        and int(split_counters.numel()) >= numel
        and int(split_counters.data_ptr()) % 16 == 0
    ):
        return split_counters, False
    return torch.zeros(numel, dtype=torch.int32, device=device), True


def ws_i8_act_budget(
    panels: tuple[WsPanel, ...],
    *,
    has_bias: bool,
    locks_numel: int,
    locks_allocated: bool,
    staged: bool = False,
) -> int:
    """Bytes left for codes and scales after staging, bias, locks and allocator rounding."""
    bias_bytes = 2 * max(p.panel_n for p in panels) * 2 if has_bias else 0
    locks_bytes = locks_numel * 4 if locks_allocated else 0
    stage_bytes = _I8_STAGE_BYTES if staged else 0
    return DENSE_WS_ACT_CAP_BYTES - _I8_ALLOCATOR_HEADROOM - bias_bytes - locks_bytes - stage_bytes


def _quantize_rows(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, stage: torch.Tensor | None
) -> None:
    """Rotate and quantize one chunk. Stage only the slices that need an aligned copy."""
    dev_idx = x.device.index
    kernel = build_kernel(_ACT_KERNEL_SPEC)
    func = kernel._ready_function(dev_idx)
    threads = kernel.block_threads
    block = (threads, 1, 1)
    warps = threads // 32
    if stage is None:
        groups = x.numel() // _GROUP
        args = [
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(codes.data_ptr()),
            ctypes.c_void_p(scales.data_ptr()),
            ctypes.c_size_t(groups),
        ]
        launch_kernel(func, args, grid=(-(-groups // warps), 1, 1), block=block, device_index=dev_idx)
        return
    step = len(stage)
    for start in range(0, len(x), step):
        rows = x[start : start + step]
        rows = stage[: len(rows)].copy_(rows)
        groups = rows.numel() // _GROUP
        args = [
            ctypes.c_void_p(rows.data_ptr()),
            ctypes.c_void_p(codes[start:].data_ptr()),
            ctypes.c_void_p(scales[start:].data_ptr()),
            ctypes.c_size_t(groups),
        ]
        launch_kernel(func, args, grid=(-(-groups // warps), 1, 1), block=block, device_index=dev_idx)


def _launch_ws_i8(
    fmt_name: str,
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    table: torch.Tensor | None,
    bias: torch.Tensor | None,
    y: torch.Tensor,
    panels: tuple[WsPanel, ...],
    scratch: torch.Tensor,
    split_counters: torch.Tensor | None,
    *,
    sm_version: int,
    pdl: bool,
) -> None:
    m, shape_k = x.shape
    device, dev_idx = x.device, x.device.index
    has_bias = bias is not None
    unique_gemms: dict[tuple[int, int], tuple[_WsGemm, torch.Tensor]] = {}
    for p in panels:
        key = (p.panel_n, p.pad_n)
        if key not in unique_gemms:
            shape = (p.panel_n, p.pad_n, shape_k, has_bias, sm_version, dev_idx)
            unique_gemms[key] = (dense_ws_i8_gemm(*shape), _prepared_gemm(*shape))
    panel_gemms = [unique_gemms[(p.panel_n, p.pad_n)] for p in panels]
    dq_by_flat: dict[bool, tuple[object, tuple[int, int, int], int]] = {}
    scratch_views: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    k_chunks = shape_k // CHUNK_K
    k_groups = shape_k // _GROUP
    for p, (gemm, _) in zip(panels, panel_gemms, strict=True):
        if gemm.flat not in dq_by_flat:
            dq_by_flat[gemm.flat] = _resolve_dequant(
                dense_ws_i8_kernel_spec(fmt_name, shape_k, gemm.flat), dev_idx
            )
        view_key = (p.panel_n, gemm.code_rows)
        if view_key not in scratch_views:
            scratch_views[view_key] = _ws_i8_views(scratch, shape_k, p.panel_n, gemm.code_rows)

    wire_ptr = wire.data_ptr()
    dscale_ptr = 0 if dscale is None else dscale.data_ptr()
    table_ptr = 0 if table is None else table.data_ptr()
    locks, locks_allocated = _stream_k_locks(split_counters, device)
    staged = not is_dense_kernel_input(x)
    act_cap = ws_i8_act_budget(
        panels, has_bias=has_bias, locks_numel=int(locks.numel()), locks_allocated=locks_allocated,
        staged=staged,
    )
    max_valid_panel_n = max(p.valid_panel_n for p in panels)
    needs_y_stage = not (len(panels) == 1 and panels[0].valid_panel_n == y.shape[1] and y.is_contiguous())
    y_stage_row_bytes = (2 * max_valid_panel_n) if needs_y_stage else 0
    chunks = plan_ws_m_chunks(
        m, shape_k, y_stride=y.stride(0), cap_bytes=act_cap, extra_row_bytes=y_stage_row_bytes
    )
    rows = max(stop - start for start, stop in chunks)
    stage = None
    if staged:
        free_bytes = act_cap + _I8_STAGE_BYTES - rows * (_i8_act_row_bytes(shape_k) + y_stage_row_bytes)
        stage_rows = max(1, min(rows, free_bytes // (2 * shape_k)))
        stage = torch.empty((stage_rows, shape_k), dtype=x.dtype, device=device)
    x_codes = torch.empty((rows, shape_k), dtype=torch.int8, device=device)
    x_scales = torch.empty((rows, k_groups), dtype=torch.float32, device=device)
    y_stage_buf = (
        torch.empty((rows * max_valid_panel_n,), dtype=y.dtype, device=device)
        if needs_y_stage
        else None
    )
    max_panel_n = max(p.panel_n for p in panels)
    bias_dst = None if not has_bias else torch.empty(max_panel_n, dtype=bias.dtype, device=device)
    bias_tmp = None if not has_bias else torch.empty(max_panel_n, dtype=bias.dtype, device=device)
    single_chunk = len(chunks) == 1
    single_full_panel = single_chunk and len(panels) == 1 and panels[0].valid_panel_n == y.shape[1]
    for start, stop in chunks:
        # The non-PDL activation kernel waits for the previous chunk's last GEMM.
        if single_chunk:
            x_chunk, chunk_codes, chunk_scales = x, x_codes, x_scales
        else:
            x_chunk = x[start:stop]
            chunk_codes, chunk_scales = x_codes[: stop - start], x_scales[: stop - start]
        _quantize_rows(x_chunk, chunk_codes, chunk_scales, stage)
        for panel, (gemm, configs) in zip(panels, panel_gemms, strict=True):
            # Non-PDL copy/zero waits for the previous panel's GEMM before overwriting bias_dst.
            panel_bias = None if not has_bias else _fill_panel_bias(bias, panel, bias_dst, bias_tmp)
            codes, scales = scratch_views[(panel.panel_n, gemm.code_rows)]
            dq_func, dq_block, dq_smem = dq_by_flat[gemm.flat]
            _launch_dequant_ready(
                dq_func,
                dq_block,
                dq_smem,
                (codes, scales),
                (panel.panel_n, gemm.code_rows, panel.valid_panel_n),
                wire_ptr,
                dscale_ptr,
                table_ptr,
                panel,
                k_chunks,
                dev_idx,
                pdl=pdl,
            )
            y_panel = (
                y
                if single_full_panel
                else y[start:stop, panel.row_offset : panel.row_offset + panel.valid_panel_n]
            )
            if y_panel.is_contiguous():
                launch_humming_kernel(
                    configs=configs,
                    inputs=chunk_codes,
                    weight=codes,
                    weight_scale=scales,
                    input_scale=chunk_scales,
                    bias=panel_bias,
                    outputs=y_panel,
                    locks=locks,
                )
            else:
                cm_rows = stop - start
                assert y_stage_buf is not None
                y_tmp = y_stage_buf[: cm_rows * panel.valid_panel_n].view(cm_rows, panel.valid_panel_n)
                launch_humming_kernel(
                    configs=configs,
                    inputs=chunk_codes,
                    weight=codes,
                    weight_scale=scales,
                    input_scale=chunk_scales,
                    bias=panel_bias,
                    outputs=y_tmp,
                    locks=locks,
                )
                y_panel.copy_(y_tmp)


def _is_blas_input(x: torch.Tensor) -> bool:
    """Whether ``torch.matmul`` reads ``x`` in place with the result of a contiguous ``x``. For another
    stride between columns torch copies the whole matrix, and for rows that are not 16-byte aligned cuBLAS
    takes a path with other rounding."""
    row_stride = x.stride(0)
    return (
        x.stride(1) == 1
        and row_stride >= x.shape[1]
        and row_stride % _ALIGN_ROWS == 0
        and (x.data_ptr() & 15) == 0
    )


def _launch_ws_bf16(
    fmt_name: str,
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    table: torch.Tensor | None,
    bias: torch.Tensor | None,
    y: torch.Tensor,
    panels: tuple[WsPanel, ...],
    scratch: torch.Tensor,
    *,
    pdl: bool,
) -> None:
    m, shape_k = x.shape
    dev_idx = x.device.index
    k_chunks = shape_k // CHUNK_K
    dq_func, dq_block, dq_smem = _resolve_dequant(dense_ws_bf16_kernel_spec(fmt_name, shape_k), dev_idx)
    weight_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for panel in panels:
        vn = panel.valid_panel_n
        if vn not in weight_views:
            weight_views[vn] = _ws_bf16_views(scratch, shape_k, vn)
    wire_ptr = wire.data_ptr()
    dscale_ptr = 0 if dscale is None else dscale.data_ptr()
    table_ptr = 0 if table is None else table.data_ptr()
    chunks, stage = ((0, m),), None
    if not _is_blas_input(x):
        chunks = _split_rows(m, DENSE_WS_ACT_CAP_BYTES // (2 * shape_k))
        rows = max(stop - start for start, stop in chunks)
        stage = torch.empty((rows, shape_k), dtype=x.dtype, device=x.device)
    for start, stop in chunks:
        chunk = x if stage is None else stage[: stop - start].copy_(x[start:stop])
        for panel in panels:
            weights, weights_t = weight_views[panel.valid_panel_n]
            _launch_dequant_ready(
                dq_func,
                dq_block,
                dq_smem,
                (weights,),
                (panel.valid_panel_n,),
                wire_ptr,
                dscale_ptr,
                table_ptr,
                panel,
                k_chunks,
                dev_idx,
                pdl=pdl,
            )
            columns = slice(panel.row_offset, panel.row_offset + panel.valid_panel_n)
            if bias is None:
                torch.matmul(chunk, weights_t, out=y[start:stop, columns])
            else:
                # matmul and a later add would round the result once more.
                torch.addmm(bias[columns], chunk, weights_t, out=y[start:stop, columns])


def launch_dense_ws_prefill(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    *,
    fmt_name: str,
    mode: str,
    valid_n: int = 0,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    split_counters: torch.Tensor | None = None,
    pdl: bool = True,
    _check_min_m: bool = True,
) -> torch.Tensor:
    """Compute ``y = x @ W^T (+ bias)`` with the weights decoded into a temporary scratch.

    ``mode`` is ``"bf16"`` or ``"int8"``. Requires ``m >= dense_scratch_min_m(mode, sm_version)`` (or
    ``m == 0``) and a shape accepted by ``dense_ws_fallback_reason``. ``x`` may be strided or unaligned. Use
    ``launch_dense_exact_wire`` for smaller calls, the automatic fallback, or MXFP4 in INT8. Launches that
    share ``split_counters`` must run one after another."""
    modes = tuple(GGUF_EXACT_SCRATCH_NUMERICS.values())
    _require(mode in modes, f"mode must be one of {modes}, got {mode!r}")
    spec = get_exact_wire_spec(fmt_name)
    _require(
        not (mode == "int8" and spec.name == "MXFP4"),
        "MXFP4 has no INT8 scratch decode that is safe for every exponent; call launch_dense_exact_wire",
    )
    _require(x.ndim == 2, lambda: f"x must be 2D, got {tuple(x.shape)}")
    wire_n = int(wire.shape[0]) * ROWS if wire.ndim == 3 else 0
    valid_n = wire_n if valid_n == 0 else int(valid_n)
    y = out
    if y is None:
        y = torch.empty((int(x.shape[0]), valid_n), dtype=torch.bfloat16, device=x.device)
    m, wire_n, shape_k, _, dev = _check_dense_common(
        x, wire, dscale, bias, y, spec=spec, valid_n=valid_n, any_x_layout=True
    )
    _check_split_counters_arg(split_counters, dev)
    table = _format_table(spec.name, dev)
    _check_dense_aliases(
        [("x", x), ("wire", wire), ("dscale", dscale), ("table", table), ("bias", bias)],
        y,
        split_counters,
    )
    reason = dense_ws_fallback_reason(mode, valid_n, shape_k, y)
    _require(reason is None, f"{mode} cannot serve this call: {reason}")
    if m == 0:
        return y
    sm_version = Arch.of(dev.index).sm_version
    _require(
        gguf_exact_mma_sm_supported(sm_version),
        f"dense exact_wire scratch prefill is unsupported on sm_{sm_version}",
    )
    if _check_min_m:
        min_m = dense_scratch_min_m(mode, sm_version)
        _require(
            m >= min_m,
            f"{mode} requires m >= {min_m} on sm_{sm_version}, got m={m} "
            "(use launch_dense_exact_wire below the threshold)",
        )

    panels = dense_ws_panels(mode, wire_n, valid_n, shape_k)
    with torch.cuda.device(dev.index):
        scratch = torch.empty(
            max(panel.panel_n for panel in panels) * ws_bytes_per_row(mode, shape_k),
            dtype=torch.uint8, device=dev,
        )
        if mode == "int8":
            _launch_ws_i8(
                spec.name, x, wire, dscale, table, bias, y, panels, scratch, split_counters,
                sm_version=sm_version, pdl=bool(pdl),
            )
        else:
            _launch_ws_bf16(
                spec.name, x, wire, dscale, table, bias, y, panels, scratch, pdl=bool(pdl),
            )
    return y
