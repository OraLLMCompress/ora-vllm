"""Exact-precision dense EXL3 prefill through a shared temporary FP16 scratch (SM80..SM121
excluding SM10x/SM11x).

Preserves the exact operand precision and ``[2^-120, 2^126]`` deferred-exponent contract of
:mod:`ora_vllm.kernels.exact_wire.dense_exl3`:

1. Input Hadamard (reusing ``sm120_moe_had128_in_grouped`` with ``grouped=False``) produces
   ``kExl3``-permuted guarded FP16 ``xh`` and FP32 row scales ``xh_pow2``.
2. ``dense_dequant_exl3_fp16_kernel`` decodes one ``<= 64 MiB`` output-row panel into row-major
   FP16 ``hatW`` in the identical ``kExl3`` K-permutation, so ``(xh @ P) @ (hatW @ P)^T == xh @ hatW^T``.
3. ``torch.mm(xh, hatW.t(), out_dtype=torch.float32, out=yh)`` computes exact FP32-accumulated
   inner products without intermediate FP16 overflow.
4. ``dense_exl3_had128_out_kernel`` applies the 128-wide output FWHT, ``sv``, ``xh_pow2``, and
   optional ``bias`` directly into strided ``y``.

All temporary buffers (weight panel ``<= 64 MiB``, activation/intermediate ``xh + xh_pow2 + yh
<= 96 MiB``) come from PyTorch's caching allocator once per call and are freed on return, keeping
stream-ordered eager reuse and CUDA-graph fixed-address pool isolation.
"""

from __future__ import annotations

import ctypes
import dataclasses
from typing import ClassVar

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.config import switches
from ora_vllm.kernels.exact_wire.dense import (
    _check_dense_aliases,
    _check_split_counters_arg,
)
from ora_vllm.kernels.exact_wire.dense_ws import (
    DENSE_WS_ACT_CAP_BYTES,
    DENSE_WS_WEIGHT_CAP_BYTES,
    WsPanel,
    _split_rows,
    dense_ws_fits,
    dense_ws_panels,
)
from ora_vllm.kernels.exact_wire.exl3_kernels import (
    CExl3ActAux,
    _exl3_trait_static_asserts,
)
from ora_vllm.kernels.exact_wire.kernels import (
    KernelSpec,
    _act_dtype_from_tag,
    _check_grid_block,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
    build_kernel,
)
from ora_vllm.kernels.formats.exl3 import CHUNK_K, ROWS, resolve_exl3_spec
from ora_vllm.kernels.jit import launch_kernel
from ora_vllm.kernels.ops.routes import (
    dense_scratch_min_m,
    exact_wire_mma_sm_supported,
    torch_mm_supports_out_dtype,
)

DENSE_EXL3_WS_WEIGHT_CAP_BYTES = DENSE_WS_WEIGHT_CAP_BYTES  # 64 MiB
DENSE_EXL3_WS_ACT_CAP_BYTES = DENSE_WS_ACT_CAP_BYTES  # 96 MiB
# Reserve 4 MiB for CUDACachingAllocator block-rounding tails across xh / xh_pow2 / yh (matching dense_ws.py).
_EXL3_WS_ALLOCATOR_HEADROOM = 4 * 1024 * 1024
# Bounded staging buffer for strided/unaligned 2D inputs (charged against the 96 MiB activation cap).
_EXL3_WS_STAGE_BYTES = 2 * 1024 * 1024
_OUT_ROWS_PER_CTA = 8 * 4  # 8 warps * kOutRowsPerWarp(4) in dense_exl3_ws.cuh
_TARGET_YH_ROWS = 1024  # Keeps cuBLAS FP16->FP32 near peak without forcing redundant weight decodes


@dataclasses.dataclass(kw_only=True)
class DenseExactWireExl3DequantFp16Kernel(_ExactWireKernelBase):
    """Decodes one EXL3 panel into ``kExl3``-permuted row-major FP16 weights."""

    name: ClassVar[str] = "dense_dequant_exl3_fp16_kernel"
    fmt_name: str
    shape_k: int

    def init_kernel(self) -> None:
        spec = resolve_exl3_spec(self.fmt_name)
        _require(
            exact_wire_mma_sm_supported(self.sm_version),
            f"{type(self).__name__} is unsupported on sm_{self.sm_version}",
        )
        _require(
            self.shape_k > 0 and self.shape_k % CHUNK_K == 0,
            f"bad shape_k={self.shape_k}",
        )
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{_csrc_include('dense_exl3_ws.cuh')}\n"
            f"{_exl3_trait_static_asserts(spec)}"
            "using sm120_unified::dense_dequant_exl3_fp16_kernel;\n"
        )
        self.kernel_expr = (
            f"dense_dequant_exl3_fp16_kernel<sm120_unified::{spec.cpp_trait}, {self.shape_k}u>"
        )
        self.prepare()


@dataclasses.dataclass(kw_only=True)
class DenseExl3Had128OutKernel(_ExactWireKernelBase):
    """Output 128-point FWHT + ``sv`` + ``xh_pow2`` + optional ``bias`` epilogue for FP32 panel outputs."""

    name: ClassVar[str] = "dense_exl3_had128_out_kernel"
    act_dtype: str

    def init_kernel(self) -> None:
        _require(
            exact_wire_mma_sm_supported(self.sm_version),
            f"{type(self).__name__} is unsupported on sm_{self.sm_version}",
        )
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('dense_exl3_ws.cuh')}\n"
            f"static_assert(sm120_unified::exl3_ws_detail::kOutRowsPerWarp * 8u == {_OUT_ROWS_PER_CTA}u, "
            f'"had128_out rows per CTA mismatch");\n'
            "using sm120_unified::dense_exl3_had128_out_kernel;\n"
        )
        self.kernel_expr = f"dense_exl3_had128_out_kernel<{cpp_act}>"
        self.prepare()


def dense_exl3_ws_dequant_kernel_spec(fmt_name: str, shape_k: int) -> KernelSpec:
    """The panel FP16 dequant kernel for ``(fmt_name, shape_k)``."""
    return DenseExactWireExl3DequantFp16Kernel, {
        "fmt_name": resolve_exl3_spec(fmt_name).name,
        "shape_k": shape_k,
    }


def dense_exl3_ws_out_kernel_spec(act_tag: str) -> KernelSpec:
    """The output Hadamard epilogue kernel for ``act_tag``."""
    return DenseExl3Had128OutKernel, {"act_dtype": act_tag}


def dense_exl3_ws_kernel_specs(fmt_name: str, act_tag: str, shape_k: int) -> list[KernelSpec]:
    """All NVRTC kernels launched by :func:`launch_dense_exl3_ws_prefill`."""
    from ora_vllm.kernels.exact_wire.dense_exl3 import dense_exl3_had_kernel_spec

    return [
        dense_exl3_had_kernel_spec(act_tag, shape_k),
        dense_exl3_ws_dequant_kernel_spec(fmt_name, shape_k),
        dense_exl3_ws_out_kernel_spec(act_tag),
    ]


def plan_dense_exl3_ws_chunks(
    m: int,
    shape_k: int,
    max_panel_n: int,
    *,
    act_cap_bytes: int = DENSE_EXL3_WS_ACT_CAP_BYTES - _EXL3_WS_ALLOCATOR_HEADROOM,
) -> tuple[tuple[tuple[int, int], ...], int]:
    """Return ``(xh_chunks, max_yh_rows)`` keeping ``xh + xh_pow2 + yh <= act_cap_bytes``
    (default 92 MiB = 96 MiB cap minus 4 MiB allocator rounding headroom).

    Maximizes ``xh`` rows (minimizing redundant weight-panel decodes) while reserving enough budget
    for ``yh`` sub-chunks (targeting ``>= 1024`` rows when feasible) so cuBLAS stays near peak.
    """
    _require(m > 0 and shape_k > 0 and max_panel_n > 0 and act_cap_bytes > 0,
             f"bad EXL3 scratch chunk dims m={m}, K={shape_k}, max_panel_n={max_panel_n}")
    xh_row_bytes = 2 * shape_k + 4
    yh_row_bytes = 4 * max_panel_n
    _require(
        xh_row_bytes + yh_row_bytes <= act_cap_bytes,
        f"single row of EXL3 scratch ({xh_row_bytes + yh_row_bytes} B) exceeds {act_cap_bytes} B",
    )
    if m * (xh_row_bytes + yh_row_bytes) <= act_cap_bytes:
        return ((0, m),), m

    yh_reserve = min(min(m, _TARGET_YH_ROWS) * yh_row_bytes, act_cap_bytes // 2)
    yh_reserve = max(yh_reserve, yh_row_bytes)
    max_xh_rows = max(1, (act_cap_bytes - yh_reserve) // xh_row_bytes)
    xh_chunks = _split_rows(m, max_xh_rows)
    peak_xh_rows = max(stop - start for start, stop in xh_chunks)
    rem_bytes = act_cap_bytes - peak_xh_rows * xh_row_bytes
    max_yh_rows = min(peak_xh_rows, max(1, rem_bytes // yh_row_bytes))
    return xh_chunks, max_yh_rows


def launch_dense_exl3_ws_prefill(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    *,
    fmt_name: str,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    split_counters: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
    act_cap_bytes: int | None = None,
    pdl: bool = True,
) -> torch.Tensor:
    """Run exact-precision dense EXL3 prefill through a bounded temporary FP16 scratch.

    Accepts contiguous or strided/unaligned 2D ``x`` (staging non-aligned slices through a bounded
    2 MiB buffer charged to the same 96 MiB activation/output cap). Enforces ``allow_scratch``
    (default ``ORA_PREFILL_SCRATCH``) and ``m >= dense_scratch_min_m("fp16", sm)`` so direct
    callers cannot allocate a temporary weight scratch during decode or when scratch is disabled.
    """
    from ora_vllm.kernels.exact_wire.dense import is_dense_kernel_input
    from ora_vllm.kernels.exact_wire.dense_exl3 import (
        _check_dense_exl3_common,
        dense_exl3_had_kernel_spec,
    )

    spec = resolve_exl3_spec(fmt_name)
    _require(x.ndim == 2, lambda: f"x must be 2D, got {tuple(x.shape)}")
    shape_n = int(wire.shape[0]) * ROWS if wire.ndim == 3 else 0
    m = int(x.shape[0])
    y = torch.empty((m, shape_n), dtype=x.dtype, device=x.device) if out is None else out
    m, shape_n, shape_k, y_stride, act_tag, dev = _check_dense_exl3_common(
        x, wire, su, sv, bias, y, spec=spec, allow_strided_x=True
    )
    _check_split_counters_arg(split_counters, dev)
    eff_allow = switches.on("ORA_PREFILL_SCRATCH") if allow_scratch is None else bool(allow_scratch)
    _require(eff_allow, "dense EXL3 FP16 scratch prefill is disabled (ORA_PREFILL_SCRATCH=0)")
    _require(
        torch_mm_supports_out_dtype(),
        "dense EXL3 FP16 scratch prefill requires PyTorch >= 2.8 with allow_fp16_accumulation=False",
    )
    _require(
        dense_ws_fits("bf16", shape_k),
        f"dense EXL3 FP16 scratch prefill requires {ROWS} rows of K={shape_k} <= "
        f"{DENSE_EXL3_WS_WEIGHT_CAP_BYTES >> 20} MiB",
    )
    inputs = [
        ("x", x),
        ("wire", wire),
        ("su", su),
        ("sv", sv),
        ("bias", bias),
    ]
    if m == 0:
        _check_dense_aliases(inputs, y, split_counters)
        return y

    dev_idx = dev.index
    arch = Arch.of(dev_idx)
    _require(
        exact_wire_mma_sm_supported(arch.sm_version),
        f"dense EXL3 FP16 scratch prefill is unsupported on sm_{arch.sm_version}",
    )
    min_m = dense_scratch_min_m("fp16", arch.sm_version)
    _require(
        m >= min_m,
        f"dense EXL3 FP16 scratch prefill requires m >= {min_m} on sm_{arch.sm_version}, got m={m}",
    )

    panels: tuple[WsPanel, ...] = dense_ws_panels("bf16", shape_n, shape_n, shape_k)
    max_panel_n = max(p.panel_n for p in panels)
    weight_scratch_bytes = max_panel_n * shape_k * 2
    staged = not is_dense_kernel_input(x)
    base_act_cap = (
        DENSE_EXL3_WS_ACT_CAP_BYTES - _EXL3_WS_ALLOCATOR_HEADROOM
        if act_cap_bytes is None
        else int(act_cap_bytes)
    )
    stage_reserve = _EXL3_WS_STAGE_BYTES if staged else 0
    xh_chunks, max_yh_rows = plan_dense_exl3_ws_chunks(
        m, shape_k, max_panel_n, act_cap_bytes=base_act_cap - stage_reserve
    )
    peak_xh_rows = max(stop - start for start, stop in xh_chunks)
    stage_rows = max(1, min(peak_xh_rows, _EXL3_WS_STAGE_BYTES // (2 * shape_k))) if staged else 0
    k_chunks = shape_k // CHUNK_K

    act_aux = CExl3ActAux(int(su.data_ptr()) if su is not None else 0, 0)
    sv_ptr = int(sv.data_ptr()) if sv is not None else 0
    bias_ptr = int(bias.data_ptr()) if bias is not None else 0
    wire_ptr = int(wire.data_ptr())

    with torch.cuda.device(dev_idx):
        # Allocate all bounded temporary buffers ONCE before loops for CUDA-graph fixed-address safety.
        hatw_scratch = torch.empty(weight_scratch_bytes, dtype=torch.uint8, device=dev)
        xh_buf = torch.empty((peak_xh_rows, shape_k), dtype=torch.float16, device=dev)
        xh_pow2_buf = torch.empty((peak_xh_rows,), dtype=torch.float32, device=dev)
        yh_buf = torch.empty((max_yh_rows * max_panel_n,), dtype=torch.float32, device=dev)
        stage_buf = (
            torch.empty((stage_rows, shape_k), dtype=x.dtype, device=dev) if staged else None
        )
        _check_dense_aliases(
            inputs,
            y,
            split_counters,
            hatw_scratch=hatw_scratch,
            xh=xh_buf,
            xh_pow2=xh_pow2_buf,
            yh=yh_buf,
            stage=stage_buf,
        )

        had_kernel = build_kernel(dense_exl3_had_kernel_spec(act_tag, shape_k))
        had_func = had_kernel._ready_function(dev_idx)
        had_block = (had_kernel.block_threads, 1, 1)

        dq_kernel = build_kernel(dense_exl3_ws_dequant_kernel_spec(spec.name, shape_k))
        dq_func = dq_kernel._ready_function(dev_idx)
        dq_block = (dq_kernel.block_threads, 1, 1)

        out_kernel = build_kernel(dense_exl3_ws_out_kernel_spec(act_tag))
        out_func = out_kernel._ready_function(dev_idx)
        out_block = (out_kernel.block_threads, 1, 1)

        hatw_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for panel in panels:
            if panel.panel_n not in hatw_views:
                w = hatw_scratch[: panel.panel_n * shape_k * 2].view(torch.float16).view(
                    panel.panel_n, shape_k
                )
                hatw_views[panel.panel_n] = (w, w.t())

        for row0, row1 in xh_chunks:
            cm = row1 - row0
            x_chunk = x if cm == m else x.narrow(0, row0, cm)
            xh_chunk = xh_buf if cm == peak_xh_rows else xh_buf.narrow(0, 0, cm)

            # 1. Input Hadamard pre-pass (kExl3-permuted guarded FP16 xh + FP32 xh_pow2).
            if stage_buf is None:
                had_grid = (cm, 1, 1)
                _check_grid_block(had_grid, had_block)
                had_args = [
                    ctypes.c_void_p(int(x_chunk.data_ptr())),
                    act_aux,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(int(xh_chunk.data_ptr())),
                    ctypes.c_void_p(int(xh_pow2_buf.data_ptr())),
                    ctypes.c_uint32(cm),
                    ctypes.c_uint32(1),
                    ctypes.c_uint32(0),
                    ctypes.c_uint32(1),
                    ctypes.c_uint32(1),
                    ctypes.c_float(0.0),
                    ctypes.c_void_p(0),
                ]
                launch_kernel(
                    had_func,
                    had_args,
                    grid=had_grid,
                    block=had_block,
                    shared_bytes=0,
                    pdl=bool(pdl),
                    device_index=dev_idx,
                )
            else:
                for s0 in range(0, cm, stage_rows):
                    s_n = min(stage_rows, cm - s0)
                    x_stage = stage_buf[:s_n].copy_(x_chunk[s0 : s0 + s_n])
                    xh_dst = xh_chunk.narrow(0, s0, s_n)
                    p2_dst = xh_pow2_buf.narrow(0, s0, s_n)
                    had_grid = (s_n, 1, 1)
                    _check_grid_block(had_grid, had_block)
                    had_args = [
                        ctypes.c_void_p(int(x_stage.data_ptr())),
                        act_aux,
                        ctypes.c_void_p(0),
                        ctypes.c_void_p(int(xh_dst.data_ptr())),
                        ctypes.c_void_p(int(p2_dst.data_ptr())),
                        ctypes.c_uint32(s_n),
                        ctypes.c_uint32(1),
                        ctypes.c_uint32(0),
                        ctypes.c_uint32(1),
                        ctypes.c_uint32(1),
                        ctypes.c_float(0.0),
                        ctypes.c_void_p(0),
                    ]
                    launch_kernel(
                        had_func,
                        had_args,
                        grid=had_grid,
                        block=had_block,
                        shared_bytes=0,
                        pdl=False,
                        device_index=dev_idx,
                    )

            yh_subchunks = ((0, cm),) if cm <= max_yh_rows else _split_rows(cm, max_yh_rows)

            for panel in panels:
                hatw, hatw_t = hatw_views[panel.panel_n]
                # 2. Decode panel to kExl3-permuted row-major FP16 hatW (<= 64 MiB).
                dq_grid = (panel.panel_n // ROWS, k_chunks, 1)
                _check_grid_block(dq_grid, dq_block)
                dq_args = [
                    ctypes.c_void_p(wire_ptr),
                    ctypes.c_void_p(int(hatw.data_ptr())),
                    ctypes.c_uint32(panel.row_offset // ROWS),
                    ctypes.c_uint32(panel.panel_n),
                ]
                launch_kernel(
                    dq_func,
                    dq_args,
                    grid=dq_grid,
                    block=dq_block,
                    shared_bytes=0,
                    pdl=bool(pdl),
                    device_index=dev_idx,
                )

                for sub0, sub1 in yh_subchunks:
                    sub_rows = sub1 - sub0
                    xh_sub = xh_chunk if sub_rows == cm else xh_chunk.narrow(0, sub0, sub_rows)
                    xh_pow2_sub = (
                        xh_pow2_buf
                        if (sub0 == 0 and sub_rows == peak_xh_rows)
                        else xh_pow2_buf.narrow(0, sub0, sub_rows)
                    )
                    yh_sub = yh_buf[: sub_rows * panel.panel_n].view(sub_rows, panel.panel_n)
                    y_sub = y if (row0 == 0 and sub0 == 0 and sub_rows == m) else y.narrow(
                        0, row0 + sub0, sub_rows
                    )

                    # 3. Exact FP32-accumulated FP16 x FP16 -> FP32 cuBLAS GEMM.
                    torch.mm(xh_sub, hatw_t, out_dtype=torch.float32, out=yh_sub)

                    # 4. Output 128-point FWHT + sv + xh_pow2 + bias directly into strided y.
                    out_grid = (
                        panel.panel_n // ROWS,
                        (sub_rows + _OUT_ROWS_PER_CTA - 1) // _OUT_ROWS_PER_CTA,
                        1,
                    )
                    _check_grid_block(out_grid, out_block)
                    out_args = [
                        ctypes.c_void_p(int(yh_sub.data_ptr())),
                        ctypes.c_void_p(int(xh_pow2_sub.data_ptr())),
                        ctypes.c_void_p(sv_ptr),
                        ctypes.c_void_p(bias_ptr),
                        ctypes.c_void_p(int(y_sub.data_ptr())),
                        ctypes.c_uint32(sub_rows),
                        ctypes.c_uint32(panel.panel_n),
                        ctypes.c_uint32(panel.row_offset),
                        ctypes.c_uint32(y_stride),
                    ]
                    launch_kernel(
                        out_func,
                        out_args,
                        grid=out_grid,
                        block=out_block,
                        shared_bytes=0,
                        pdl=bool(pdl),
                        device_index=dev_idx,
                    )
    return y
