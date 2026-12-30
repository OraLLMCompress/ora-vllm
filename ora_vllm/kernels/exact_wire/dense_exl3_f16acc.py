"""Dense FP16-accumulated HMMA prefill for all 11 EXL3 rates (27 specs) on SM80..SM121 (excluding
SM10x/SM11x), launched by :func:`ora_vllm.kernels.exact_wire.dense_exl3.launch_dense_exl3_exact_wire` under
``prefill_mode="fp16_accum"``.

The layer streams from its sole resident native-bpw ``exact_wire`` copy with zero decoded weight
workspace. The input transform scales each row by an exact power of 2 to a row max in ``[2.0, 4.0)``
and writes it to an adaptive ``<= 32 MiB`` M-chunked FP16 scratch buffer (soft target ``<= 16 MiB``,
CUDA-graph pool isolated). FP16 MMA partials drain into FP32 every 64 K elements.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
from typing import ClassVar

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.common import _ALIGN_BYTES, _align_up
from ora_vllm.kernels.exact_wire.dense import (
    DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD,
    _check_dense_aliases,
    _check_split_counters_arg,
    _plan_dense_wave_chunk,
    choose_prefill_wave_split_k,
    dense_split_workspace,
    dense_split_workspace_capacity,
)
from ora_vllm.kernels.exact_wire.dense_exl3 import (
    DenseExl3Plan,
    _check_dense_exl3_common,
    _check_exl3_split_buffers,
    dense_exl3_split_partials_numel,
)
from ora_vllm.kernels.exact_wire.exl3_kernels import (
    CExl3ActAux,
    CExl3OutAux,
    _exl3_trait_static_asserts,
    exl3_had128_in_warps,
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
from ora_vllm.kernels.ops.routes import exact_wire_mma_sm_supported

DENSE_F16ACC_TILE_N = 128
DENSE_F16ACC_KT = 128
DENSE_F16ACC_SX_BYTES = 3 * (DENSE_F16ACC_KT // 8) * 64 * 8  # 24,576 B dynamic s_x
DENSE_F16ACC_SOFT_BUDGET_BYTES = 16 * 1024 * 1024
DENSE_F16ACC_SCRATCH_BUDGET_BYTES = 32 * 1024 * 1024
DENSE_F16ACC_MAX_K = 524_288


def dense_f16acc_buffer_bytes(rows: int, shape_k: int) -> int:
    """Total aligned scratch bytes for ``(x_f16, x_pow2)`` covering ``rows x shape_k``."""
    return _align_up(rows * shape_k * 2) + _align_up(rows * 4)


def dense_f16acc_chunk_m(m: int, shape_k: int) -> int:
    """Largest row chunk <= ``m`` whose ``(x_f16, x_pow2)`` scratch fits in
    ``DENSE_F16ACC_SCRATCH_BUDGET_BYTES`` (32 MiB), aligned to 128-row tiles when possible."""
    _require(
        shape_k > 0 and shape_k % CHUNK_K == 0 and shape_k <= DENSE_F16ACC_MAX_K,
        f"dense FP16-accum prefill requires 0 < shape_k <= {DENSE_F16ACC_MAX_K} multiple of "
        f"{CHUNK_K}, got shape_k={shape_k}",
    )
    if m <= 0:
        return 0
    if dense_f16acc_buffer_bytes(int(m), shape_k) <= DENSE_F16ACC_SCRATCH_BUDGET_BYTES:
        return int(m)
    avail = DENSE_F16ACC_SCRATCH_BUDGET_BYTES - 2 * _ALIGN_BYTES
    bytes_per_row = shape_k * 2 + 4
    max_rows = max(1, avail // bytes_per_row)
    if max_rows >= DENSE_F16ACC_KT:
        max_rows = (max_rows // DENSE_F16ACC_KT) * DENSE_F16ACC_KT
    while (
        max_rows > 1
        and dense_f16acc_buffer_bytes(max_rows, shape_k) > DENSE_F16ACC_SCRATCH_BUDGET_BYTES
    ):
        max_rows = max(1, max_rows - (DENSE_F16ACC_KT if max_rows > DENSE_F16ACC_KT else 1))
    return min(int(m), max_rows)


def dense_f16acc_wave_chunk_m(
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
) -> int:
    """Adaptive wave-aware row chunk ``<= dense_f16acc_chunk_m(...)`` (<= 32 MiB hard cap,
    16 MiB soft target)."""
    max_cm = dense_f16acc_chunk_m(m, shape_k)
    if m <= max_cm and dense_f16acc_buffer_bytes(m, shape_k) <= DENSE_F16ACC_SOFT_BUDGET_BYTES:
        return int(m)
    if max_cm < 2 * DENSE_F16ACC_KT or sm_count <= 0:
        return max_cm
    gx = max(1, wire_n // DENSE_F16ACC_TILE_N)
    wave_cap = sm_count
    tile_bytes = dense_f16acc_buffer_bytes(DENSE_F16ACC_KT, shape_k)
    return _plan_dense_wave_chunk(
        m, max_cm, DENSE_F16ACC_KT, gx, wave_cap, DENSE_F16ACC_SOFT_BUDGET_BYTES // tile_bytes,
    )


def dense_f16acc_workspace(
    device_index: int,
    rows: int,
    shape_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate per-invocation ``(x_f16, x_pow2)`` scratch views of ``<= 32 MiB`` from PyTorch's
    ``CUDACachingAllocator`` (stream-ordered in eager mode, graph-pool isolated during capture)."""
    need_bytes = dense_f16acc_buffer_bytes(rows, shape_k)
    _require(
        need_bytes <= DENSE_F16ACC_SCRATCH_BUDGET_BYTES,
        f"dense FP16-accum scratch {need_bytes} B exceeds {DENSE_F16ACC_SCRATCH_BUDGET_BYTES} B",
    )
    dev = torch.device("cuda", int(device_index))
    buf = torch.empty(need_bytes, dtype=torch.uint8, device=dev)
    xf_end = rows * shape_k * 2
    pw_off = _align_up(xf_end)
    x_f16 = buf[:xf_end].view(torch.float16).view(rows, shape_k)
    x_pow2 = buf[pw_off : pw_off + rows * 4].view(torch.float32).view(rows)
    return x_f16, x_pow2


@functools.lru_cache(maxsize=4096)
def plan_dense_exl3_f16acc_prefill(
    fmt_name: str,
    m: int,
    shape_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
) -> DenseExl3Plan:
    """Select tile geometry and fixed-workspace-safe split-K for EXL3 FP16-accum prefill."""
    resolve_exl3_spec(fmt_name)
    _require(
        exact_wire_mma_sm_supported(sm_version),
        f"dense EXL3 FP16-accum prefill is unsupported on sm_{sm_version}",
    )
    _require(
        m >= 0 and shape_n > 0 and shape_n % ROWS == 0 and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"bad EXL3 FP16-accum plan dims m={m}, shape_n={shape_n}, shape_k={shape_k}",
    )
    _require(
        shape_k <= DENSE_F16ACC_MAX_K,
        f"dense EXL3 FP16-accum prefill shape_k={shape_k} exceeds max K {DENSE_F16ACC_MAX_K}",
    )
    _require(sm_count > 0, f"bad sm_count={sm_count}")
    if m == 0:
        return DenseExl3Plan(kind="prefill", direct=False, kT=DENSE_F16ACC_KT, split_k=1)
    k_chunks = shape_k // CHUNK_K
    partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
    m_eff = dense_f16acc_wave_chunk_m(m, shape_n, shape_k, sm_count)
    base_ctas = (shape_n // DENSE_F16ACC_TILE_N) * ((m_eff + DENSE_F16ACC_KT - 1) // DENSE_F16ACC_KT)
    unit_p = dense_exl3_split_partials_numel("prefill", 1, base_ctas, DENSE_F16ACC_KT)
    sk = choose_prefill_wave_split_k(
        base_ctas,
        k_chunks,
        sm_count,
        DENSE_F16ACC_TILE_N,
        DENSE_F16ACC_KT,
        occ=1,
        partials_floats=partials_floats,
        max_counters=max_counters,
        unit_partials=unit_p,
        serial_reduce_overhead=DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD,
    )
    return DenseExl3Plan(kind="prefill", direct=False, kT=DENSE_F16ACC_KT, split_k=sk)


@dataclasses.dataclass(kw_only=True)
class DenseExl3Had128InF16AccKernel(_ExactWireKernelBase):
    """Dense EXL3 FWHT-128 -> FP16-accum-safe guarded FP16 kernel (|xh| in [2.0, 4.0))."""

    name: ClassVar[str] = "dense_exl3_had128_in_f16acc_kernel"
    act_dtype: str
    shape_k: int

    def init_kernel(self) -> None:
        _require(
            exact_wire_mma_sm_supported(self.sm_version),
            f"DenseExl3Had128InF16AccKernel is unsupported on sm_{self.sm_version}",
        )
        act_cpp, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            0 < self.shape_k <= DENSE_F16ACC_MAX_K and self.shape_k % CHUNK_K == 0,
            f"bad shape_k={self.shape_k}",
        )
        warps = exl3_had128_in_warps(self.shape_k, grouped=False)
        self.dynamic_smem = 0
        self.block_threads = warps * 32
        self.code = (
            f"{_csrc_include('dense_exl3_f16acc_engine.cuh')}\n"
            f"static_assert(sm120_unified::exl3_had128_warps({self.shape_k}u, false) * 32u "
            f'== {self.block_threads}u, "f16acc had128_in block_threads mismatch");\n'
            "using sm120_unified::dense_exl3_had128_in_f16acc_kernel;\n"
        )
        self.kernel_expr = f"dense_exl3_had128_in_f16acc_kernel<{act_cpp}, {self.shape_k}u>"
        self.prepare()


def dense_exl3_f16acc_had_kernel_spec(act_tag: str, shape_k: int) -> KernelSpec:
    """The guarded input Hadamard of an EXL3 layer with ``shape_k`` inputs."""
    return DenseExl3Had128InF16AccKernel, {"act_dtype": act_tag, "shape_k": shape_k}


@dataclasses.dataclass(kw_only=True)
class DenseExactWireExl3PrefillF16AccKernel(_ExactWireKernelBase):
    """Format-agnostic 128M x 128N FP16-accum HMMA prefill kernel for all 11 EXL3 rates."""

    name: ClassVar[str] = "dense_prefill_f16acc_exl3_kernel"
    fmt_name: str
    act_dtype: str
    shape_n: int
    shape_k: int
    split_k: int = 1

    def init_kernel(self) -> None:
        spec = resolve_exl3_spec(self.fmt_name)
        _require(
            exact_wire_mma_sm_supported(self.sm_version),
            f"DenseExactWireExl3PrefillF16AccKernel is unsupported on sm_{self.sm_version}",
        )
        act_cpp, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            self.shape_n > 0
            and self.shape_n % ROWS == 0
            and 0 < self.shape_k <= DENSE_F16ACC_MAX_K
            and self.shape_k % CHUNK_K == 0,
            f"bad EXL3 FP16-accum shape ({self.shape_n}, {self.shape_k})",
        )
        _require(
            1 <= self.split_k <= self.shape_k // CHUNK_K,
            f"bad split_k={self.split_k} for shape_k={self.shape_k}",
        )
        self.dynamic_smem = DENSE_F16ACC_SX_BYTES
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{_csrc_include('dense_exl3_f16acc_engine.cuh')}\n"
            f"{_exl3_trait_static_asserts(spec)}"
            "using sm120_unified::dense_prefill_f16acc_exl3_kernel;\n"
        )
        self.kernel_expr = (
            f"dense_prefill_f16acc_exl3_kernel<sm120_unified::{spec.cpp_trait}, {act_cpp}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.split_k}u>"
        )
        self.prepare()


def dense_exl3_f16acc_prefill_kernel_spec(
    fmt_name: str, act_tag: str, shape_n: int, shape_k: int, plan: DenseExl3Plan
) -> KernelSpec:
    """The EXL3 FP16-accum prefill kernel that runs ``plan`` on a ``(shape_n, shape_k)`` layer."""
    return DenseExactWireExl3PrefillF16AccKernel, {
        "fmt_name": resolve_exl3_spec(fmt_name).name,
        "act_dtype": act_tag,
        "shape_n": shape_n,
        "shape_k": shape_k,
        "split_k": plan.split_k,
    }


def launch_dense_exl3_f16acc_prefill(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None = None,
    sv: torch.Tensor | None = None,
    *,
    fmt_name: str,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    workspace_slot: int = 0,
    split_counters: torch.Tensor | None = None,
    plan: DenseExl3Plan | None = None,
    pdl: bool = True,
) -> torch.Tensor:
    """Run dense 11-rate EXL3 FP16-accum HMMA prefill directly from ``exact_wire``."""
    spec = resolve_exl3_spec(fmt_name)
    _require(x.ndim == 2, lambda: f"x must be 2D, got {tuple(x.shape)}")
    shape_n = int(wire.shape[0]) * ROWS if wire.ndim == 3 else 0
    m = int(x.shape[0])
    y = torch.empty((m, shape_n), dtype=x.dtype, device=x.device) if out is None else out
    m, shape_n, shape_k, y_stride, act_tag, dev = _check_dense_exl3_common(
        x, wire, su, sv, bias, y, spec=spec
    )
    _require(
        shape_k <= DENSE_F16ACC_MAX_K,
        f"dense EXL3 FP16-accum prefill requires shape_k <= {DENSE_F16ACC_MAX_K}, got {shape_k}",
    )
    _check_split_counters_arg(split_counters, dev)
    _require(workspace_slot >= 0, f"workspace_slot must be >= 0, got {workspace_slot}")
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
        f"dense EXL3 FP16-accum prefill is unsupported on sm_{arch.sm_version}",
    )

    chunk_m = dense_f16acc_wave_chunk_m(m, shape_n, shape_k, arch.num_sms)
    chunk_plans: list[tuple[int, int, DenseExl3Plan, int, int, int]] = []
    max_partials = 0
    max_counters = 0
    for row0 in range(0, m, chunk_m):
        cm = min(chunk_m, m - row0)
        p = (
            plan
            if plan is not None
            else plan_dense_exl3_f16acc_prefill(
                spec.name, cm, shape_n, shape_k, arch.num_sms, arch.sm_version
            )
        )
        if not (
            p.kind == "prefill"
            and not p.direct
            and p.kT == DENSE_F16ACC_KT
            and 1 <= p.split_k <= shape_k // CHUNK_K
        ):
            raise ValueError(f"invalid EXL3 FP16-accum prefill plan: {p}")
        grid_x = shape_n // DENSE_F16ACC_TILE_N
        grid_z = (cm + DENSE_F16ACC_KT - 1) // DENSE_F16ACC_KT
        num_tiles = grid_x * grid_z
        if p.split_k > 1:
            need_p = dense_exl3_split_partials_numel("prefill", p.split_k, num_tiles, p.kT)
            max_partials = max(max_partials, need_p)
            max_counters = max(max_counters, num_tiles)
        chunk_plans.append((row0, cm, p, grid_x, grid_z, num_tiles))

    act_aux = CExl3ActAux(int(su.data_ptr()) if su is not None else 0, 0)
    out_aux = CExl3OutAux(int(sv.data_ptr()) if sv is not None else 0, 0)

    with torch.cuda.device(dev_idx):
        split_ws: tuple[torch.Tensor, torch.Tensor] | None = (
            dense_split_workspace(
                dev_idx,
                workspace_slot,
                partials_floats=max_partials,
                counters_ints=max_counters,
                split_counters=split_counters,
            )
            if max_partials > 0
            else None
        )

        xh_buf, xh_pow2_buf = dense_f16acc_workspace(dev_idx, chunk_m, shape_k)
        _check_dense_aliases(inputs, y, split_counters, split_ws, xh=xh_buf, xh_pow2=xh_pow2_buf)

        had_kern = build_kernel(dense_exl3_f16acc_had_kernel_spec(act_tag, shape_k))
        had_func = had_kern._ready_function(dev_idx)
        had_block = (had_kern.block_threads, 1, 1)

        for row0, cm, p, grid_x, grid_z, num_tiles in chunk_plans:
            x_slice = x if cm == m else x.narrow(0, row0, cm)
            y_slice = y if cm == m else y.narrow(0, row0, cm)

            sp: torch.Tensor | None = None
            sc: torch.Tensor | None = None
            if p.split_k > 1:
                _require(split_ws is not None, "missing split_ws for split_k > 1")
                sp, sc = split_ws
                _check_exl3_split_buffers(
                    sp,
                    sc,
                    kind="prefill",
                    num_tiles=num_tiles,
                    split_k=p.split_k,
                    kT=p.kT,
                    device=dev,
                )

            had_grid = (cm, 1, 1)
            _check_grid_block(had_grid, had_block)
            had_args = [
                ctypes.c_void_p(int(x_slice.data_ptr())),
                act_aux,
                ctypes.c_void_p(int(xh_buf.data_ptr())),
                ctypes.c_void_p(int(xh_pow2_buf.data_ptr())),
                ctypes.c_uint32(cm),
            ]
            launch_kernel(
                had_func, had_args, grid=had_grid, block=had_block, shared_bytes=0, pdl=bool(pdl)
            )

            kern = build_kernel(
                dense_exl3_f16acc_prefill_kernel_spec(spec.name, act_tag, shape_n, shape_k, p)
            )
            pf_grid = (grid_x, p.split_k, grid_z)
            pf_block = (kern.block_threads, 1, 1)
            _check_grid_block(pf_grid, pf_block)
            pf_func = kern._ready_function(dev_idx)
            pf_args = [
                ctypes.c_void_p(int(xh_buf.data_ptr())),
                ctypes.c_void_p(int(xh_pow2_buf.data_ptr())),
                ctypes.c_void_p(int(wire.data_ptr())),
                out_aux,
                ctypes.c_void_p(int(bias.data_ptr()) if bias is not None else 0),
                ctypes.c_void_p(int(y_slice.data_ptr())),
                ctypes.c_void_p(int(sp.data_ptr()) if sp is not None else 0),
                ctypes.c_void_p(int(sc.data_ptr()) if sc is not None else 0),
                ctypes.c_uint32(cm),
                ctypes.c_uint32(y_stride),
            ]
            launch_kernel(
                pf_func,
                pf_args,
                grid=pf_grid,
                block=pf_block,
                shared_bytes=int(kern.dynamic_smem),
                pdl=bool(pdl),
            )
    return y
