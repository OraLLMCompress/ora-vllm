"""Dense GGUF exact_wire INT8 IMMA prefill engine (SM80..SM121 excluding SM10x/SM11x).

All 16 GGUF formats stream directly from the sole resident native-bpw exact_wire copy with zero
weight workspace. Activations are dynamically quantized per 32 elements to symmetric INT8
(matching ``ora_vllm format specs`` ``int8_serving:g32`` bit-for-bit on all finite inputs while preserving
NaN and Inf) into an adaptive <= 32 MiB M-chunked scratch buffer (soft target <= 16 MiB,
CUDA-graph pool isolated).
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
    DenseExactWirePlan,
    _check_dense_aliases,
    _check_dense_common,
    _check_split_buffers,
    _check_split_counters_arg,
    _plan_dense_wave_chunk,
    choose_prefill_wave_split_k,
    dense_split_partials_numel,
    dense_split_workspace,
    dense_split_workspace_capacity,
)
from ora_vllm.kernels.exact_wire.kernels import (
    VALID_PREFILL_BF16_KTS,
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
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    ROWS,
    get_exact_wire_spec,
    get_format_table,
)
from ora_vllm.kernels.jit import launch_kernel
from ora_vllm.kernels.ops.routes import gguf_exact_mma_sm_supported

# Adaptive M-chunked Q8_1 activation scratch cap per invocation (zero weight workspace; split-K
# partials use the shared right-sized dense_split_workspace separately when split_k > 1).
# Stays <= 16 MiB (soft target) whenever larger chunks do not reduce waves or chunk count;
# allows up to 32 MiB (hard cap) when wide K / large M eliminates tail waves or chunks.
DENSE_I8_SOFT_BUDGET_BYTES = 16 * 1024 * 1024
DENSE_I8_SCRATCH_BUDGET_BYTES = 32 * 1024 * 1024
DENSE_I8_MAX_K = 524_288
_MIN_GROUPS_TO_SUM_MODE: dict[int, int] = {0: 0, 8: 1, 16: 2}


def dense_i8_sum_mode(fmt_name: str) -> int:
    """Activation sum mode derived from ``FormatWireSpec.min_groups``:
    0=none (min_groups=0), 1=float(sum32) (min_groups=8: Q4_K/Q5_K),
    2=packed int16 lo16/hi16 (min_groups=16: Q2_K)."""
    spec = get_exact_wire_spec(fmt_name)
    mode = _MIN_GROUPS_TO_SUM_MODE.get(spec.min_groups)
    _require(mode is not None, f"unsupported min_groups={spec.min_groups} for {spec.name}")
    return mode


def dense_i8_q8_buffer_bytes(rows: int, shape_k: int, *, needs_sum: bool) -> int:
    """Total aligned scratch bytes for ``(x_q, d_a[, sum_q])`` covering ``rows x shape_k``."""
    xq_bytes = _align_up(rows * shape_k)
    groups_bytes = _align_up(rows * (shape_k // 32) * 4)
    return xq_bytes + groups_bytes * (2 if needs_sum else 1)


def dense_i8_chunk_m(m: int, shape_k: int, *, needs_sum: bool) -> int:
    """Largest row chunk <= ``m`` whose ``(x_q, d_a[, sum_q])`` scratch fits in
    ``DENSE_I8_SCRATCH_BUDGET_BYTES`` (32 MiB), aligned to 64-row prefill tiles when possible."""
    _require(
        shape_k > 0 and shape_k % CHUNK_K == 0 and shape_k <= DENSE_I8_MAX_K,
        f"dense INT8 prefill requires 0 < shape_k <= {DENSE_I8_MAX_K} multiple of {CHUNK_K}, "
        f"got shape_k={shape_k}",
    )
    if m <= 0:
        return 0
    if dense_i8_q8_buffer_bytes(int(m), shape_k, needs_sum=needs_sum) <= DENSE_I8_SCRATCH_BUDGET_BYTES:
        return int(m)
    # Conservative per-row footprint accounting for section alignment slack.
    avail = DENSE_I8_SCRATCH_BUDGET_BYTES - 3 * _ALIGN_BYTES
    bytes_per_row = shape_k + (shape_k // 32) * (8 if needs_sum else 4)
    max_rows = max(1, avail // bytes_per_row)
    if max_rows >= 64:
        max_rows = (max_rows // 64) * 64
    while (
        max_rows > 1
        and dense_i8_q8_buffer_bytes(max_rows, shape_k, needs_sum=needs_sum)
        > DENSE_I8_SCRATCH_BUDGET_BYTES
    ):
        max_rows = max(1, max_rows - (64 if max_rows > 64 else 1))
    return min(int(m), max_rows)


def dense_i8_wave_chunk_m(
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    *,
    needs_sum: bool,
    tile_n: int = 128,
) -> int:
    """Adaptive wave-aware row chunk ``<= dense_i8_chunk_m(...)`` (<= 32 MiB hard cap).

    When ``m`` fits inside ``DENSE_I8_SOFT_BUDGET_BYTES`` (16 MiB), returns ``m`` directly.
    Above 16 MiB, evaluates 64-row-aligned chunks up to the 32 MiB cap (plus unchunked ``m`` when
    it fits in 32 MiB) using nominal occupancy (2 CTAs/SM for ``tile_n=128``, 1 CTA/SM for
    ``tile_n=256``), keeping ``<= 16 MiB`` whenever it matches waves and chunk count and using
    ``(16, 32] MiB`` only when it eliminates full waves or chunks.
    """
    max_cm = dense_i8_chunk_m(m, shape_k, needs_sum=needs_sum)
    if (
        m <= max_cm
        and dense_i8_q8_buffer_bytes(m, shape_k, needs_sum=needs_sum) <= DENSE_I8_SOFT_BUDGET_BYTES
    ):
        return m
    if max_cm < 128 or sm_count <= 0:
        return max_cm
    eff_tn = 256 if (tile_n == 256 and wire_n % 256 == 0) else 128
    gx = max(1, wire_n // eff_tn)
    wave_cap = (2 if eff_tn == 128 else 1) * sm_count
    tile_bytes = dense_i8_q8_buffer_bytes(64, shape_k, needs_sum=needs_sum)
    return _plan_dense_wave_chunk(m, max_cm, 64, gx, wave_cap, DENSE_I8_SOFT_BUDGET_BYTES // tile_bytes)


def _slice_q8_views(
    buf: torch.Tensor, rows: int, shape_k: int, *, needs_sum: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    xq_end = rows * shape_k
    da_off = _align_up(xq_end)
    da_bytes = rows * (shape_k // 32) * 4
    x_q = buf[:xq_end].view(torch.int8).view(rows, shape_k)
    d_a = buf[da_off : da_off + da_bytes].view(torch.float32).view(rows, shape_k // 32)
    sum_q = None
    if needs_sum:
        sum_off = _align_up(da_off + da_bytes)
        sum_q = buf[sum_off : sum_off + da_bytes].view(torch.int32).view(rows, shape_k // 32)
    return x_q, d_a, sum_q


def dense_i8_q8_workspace(
    device_index: int,
    rows: int,
    shape_k: int,
    *,
    needs_sum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Allocate per-invocation ``(x_q, d_a, sum_q)`` scratch views of ``<= 32 MiB``.

    Allocating directly from PyTorch's ``CUDACachingAllocator`` gives O(1) stream-ordered reuse
    in eager mode (with zero cross-thread host race) and automatic graph-pool isolation during
    CUDA graph capture.
    """
    need_bytes = dense_i8_q8_buffer_bytes(rows, shape_k, needs_sum=needs_sum)
    _require(
        need_bytes <= DENSE_I8_SCRATCH_BUDGET_BYTES,
        f"dense INT8 Q8 scratch {need_bytes} B exceeds {DENSE_I8_SCRATCH_BUDGET_BYTES} B budget",
    )
    dev = torch.device("cuda", int(device_index))
    buf = torch.empty(need_bytes, dtype=torch.uint8, device=dev)
    return _slice_q8_views(buf, rows, shape_k, needs_sum=needs_sum)


# Formats whose PrefillI8LaunchHints<Trait>::kMinBlocks128x64Sm120 == 1u in
# dense_prefill_i8_engine.cuh (register pressure > 128 regs/thread at 128x64).
_DENSE_I8_SM120_128X64_OCC1_FORMATS = frozenset({"IQ1_M", "IQ2_S", "IQ2_XS", "IQ3_XXS", "Q3_K", "Q6_K"})
# INT8 IMMA has 2x the tensor rate of BF16, so unfilled co-resident SM slots incur a higher
# weight-decode / latency penalty than BF16's 0.25. On SM120, kMinBlocks==2 at 128x64 (split_k==1)
# also rolls the qk loop (kQkUnroll=1), slowing single-CTA decode on multi-subblock formats.
_DENSE_I8_EMPTY_SLOT_PENALTY = 0.45
_DENSE_I8_SM120_ROLLED_QK_UNIT = 1.15


def _dense_i8_prefill_occ(
    fmt_name: str, tile_n: int, kT: int, split_k: int, sm_version: int
) -> int:
    """Calibrated CTA/SM residency estimate anchored to ``PrefillI8LaunchBounds`` in
    ``dense_prefill_i8_engine.cuh`` and measured ``MXFP4`` builds (``<= 76`` regs at ``kT == 16``
    for 3 CTAs/SM; ``80`` regs at ``kT == 32, split_k == 1`` vs ``90-92`` regs at ``split_k > 1``
    on ``sm_89/120`` dropping to 2 CTAs/SM while ``sm_80`` stays at ``76`` regs; ``126-127`` regs
    at ``kT == 64, split_k <= 3`` on ``sm_120``, with ``split_k >= 4`` conservatively modeled as
    1 CTA/SM because ``ptxas`` register count varies non-monotonically across template parameters,
    e.g. ``132 / 127 / 128`` regs at ``split_k = 4 / 6 / 8`` on ``4096x14336``)."""
    if tile_n != 128:
        return 1
    if fmt_name == "MXFP4":
        if kT <= 16:
            return 3
        if kT == 32:
            return 3 if (split_k == 1 or sm_version == 80) else 2
        if sm_version >= 120:
            return 2 if split_k <= 3 else 1
        if sm_version == 80:
            return 1 if split_k > 1 else 2
        return 2
    if kT < 64:
        return 2
    if sm_version >= 120:
        if split_k > 1 or fmt_name in _DENSE_I8_SM120_128X64_OCC1_FORMATS:
            return 1
        return 2
    if sm_version == 80:
        return 1 if (split_k > 1 or fmt_name == "Q6_K") else 2
    return 2


def _dense_i8_prefill_unit(
    fmt_name: str, tile_n: int, kT: int, split_k: int, sm_version: int
) -> float:
    """Calibrated per-wave cost multiplier for ``sm_120`` rolled ``kQkUnroll == 1`` at
    ``128x64, split_k == 1``. ``MXFP4`` is excluded because its single-subblock nibble decode
    has a short inner loop unaffected by the rolled-loop slowdown seen on multi-subblock formats."""
    if (
        sm_version >= 120
        and tile_n == 128
        and kT == 64
        and split_k == 1
        and fmt_name != "MXFP4"
        and fmt_name not in _DENSE_I8_SM120_128X64_OCC1_FORMATS
    ):
        return _DENSE_I8_SM120_ROLLED_QK_UNIT
    return 1.0


@functools.lru_cache(maxsize=4096)
def plan_dense_i8_prefill(
    fmt_name: str,
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
    *,
    prefer_tile_n: int = 0,
) -> DenseExactWirePlan:
    """Select tile geometry ``(tile_n, kT, split_k)`` for dense INT8 IMMA prefill.

    Note: ``m`` may be <= 8 for the tail chunk of a multi-chunk M-split; it always stays on the
    INT8 prefill engine (``kT = 16``) and never drops back to FP16 decode mid-call.
    """
    spec = get_exact_wire_spec(fmt_name)
    _require(
        gguf_exact_mma_sm_supported(sm_version),
        f"dense INT8 exact_wire prefill is unsupported on sm_{sm_version}",
    )
    _require(
        m >= 0
        and wire_n > 0
        and wire_n % ROWS == 0
        and 0 < shape_k <= DENSE_I8_MAX_K
        and shape_k % CHUNK_K == 0,
        f"bad dense INT8 prefill plan dims m={m}, wire_n={wire_n}, shape_k={shape_k} "
        f"(max K={DENSE_I8_MAX_K})",
    )
    _require(sm_count > 0, f"bad sm_count={sm_count}")

    k_chunks = shape_k // CHUNK_K
    partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
    copies = spec.default_p1_copies

    if m <= 16:
        kT = 16
    elif m <= 32:
        kT = 32
    else:
        kT = 64
        if m <= 128 and (wire_n // 128) * ((m + 63) // 64) * 4 < sm_count:
            kT = 32

    m_tiles = max(1, (m + kT - 1) // kT)
    if prefer_tile_n in (128, 256):
        tile_n = prefer_tile_n if (wire_n % prefer_tile_n == 0) else 128
    else:
        # Default to 128x64 for small grids; switch to 256x64 (halving B/d_a/sum_q SMEM traffic
        # across both N-strips) whenever tile_n=256 fills >= 87.5% of a full SM wave. Keep MXFP4
        # on tile_n=128 where its lower register pressure sustains 2-3 CTAs/SM.
        if (
            spec.name != "MXFP4"
            and wire_n % 256 == 0
            and (wire_n // 256) * m_tiles * 8 >= 7 * sm_count
        ):
            tile_n = 256
        else:
            tile_n = 128

    base_ctas = (wire_n // tile_n) * m_tiles
    if m == 0:
        sk = 1
    else:
        unit_p = dense_split_partials_numel(base_ctas, 1, tile_n, kT)
        sk = choose_prefill_wave_split_k(
            base_ctas,
            k_chunks,
            sm_count,
            tile_n,
            kT,
            occ=lambda cand: _dense_i8_prefill_occ(spec.name, tile_n, kT, cand, sm_version),
            partials_floats=partials_floats,
            max_counters=max_counters,
            unit_partials=unit_p,
            per_wave_unit=lambda cand: _dense_i8_prefill_unit(
                spec.name, tile_n, kT, cand, sm_version
            ),
            serial_reduce_overhead=DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD,
            lone_penalty=_DENSE_I8_EMPTY_SLOT_PENALTY,
        )
    return DenseExactWirePlan("prefill", 0, tile_n, kT, sk, copies)


@dataclasses.dataclass(kw_only=True)
class DenseExactWireQuantQ8Kernel(_ExactWireKernelBase):
    """Dynamic symmetric per-32 INT8 activation quantizer (``dense_quant_act_q8_kernel``)."""

    name: ClassVar[str] = "dense_quant_act_q8_kernel"
    shape_k: int
    sum_mode: int = 0

    def init_kernel(self) -> None:
        _require(
            gguf_exact_mma_sm_supported(self.sm_version),
            f"DenseExactWireQuantQ8Kernel is unsupported on sm_{self.sm_version}",
        )
        _require(
            0 < self.shape_k <= DENSE_I8_MAX_K and self.shape_k % CHUNK_K == 0,
            f"bad quant Q8 shape_k={self.shape_k}",
        )
        _require(self.sum_mode in (0, 1, 2), f"bad quant Q8 sum_mode={self.sum_mode}")
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('dense_prefill_i8_engine.cuh')}\n"
            "using sm120_unified::dense_quant_act_q8_kernel;\n"
        )
        self.kernel_expr = f"dense_quant_act_q8_kernel<{self.shape_k}u, {self.sum_mode}u>"
        self.prepare()


def dense_i8_quant_kernel_spec(fmt_name: str, shape_k: int) -> KernelSpec:
    """The activation quantizer of a ``fmt_name`` layer with ``shape_k`` inputs."""
    return DenseExactWireQuantQ8Kernel, {
        "shape_k": shape_k,
        "sum_mode": dense_i8_sum_mode(fmt_name),
    }


@dataclasses.dataclass(kw_only=True)
class DenseExactWirePrefillI8Kernel(_ExactWireKernelBase):
    """Format-agnostic dense GGUF INT8 IMMA prefill kernel
    (``dense_prefill_i8_kernel``)."""

    name: ClassVar[str] = "dense_prefill_i8_kernel"
    fmt_name: str
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    split_k: int = 1
    copies: int = 0

    def init_kernel(self) -> None:
        spec = get_exact_wire_spec(self.fmt_name)
        _require(
            gguf_exact_mma_sm_supported(self.sm_version),
            f"DenseExactWirePrefillI8Kernel is unsupported on sm_{self.sm_version}",
        )
        _require(self.tile_n in (128, 256), f"prefill i8 tile_n must be 128 or 256, got {self.tile_n}")
        _require(
            self.shape_n > 0
            and self.shape_n % self.tile_n == 0
            and 0 < self.shape_k <= DENSE_I8_MAX_K
            and self.shape_k % CHUNK_K == 0,
            f"bad prefill i8 dims shape_n={self.shape_n}, shape_k={self.shape_k}, tile_n={self.tile_n}",
        )
        _require(1 <= self.split_k <= self.shape_k // CHUNK_K, f"bad split_k={self.split_k}")
        _require(
            self.kT in VALID_PREFILL_BF16_KTS,
            f"prefill i8 kT must be in {VALID_PREFILL_BF16_KTS}, got {self.kT}",
        )
        eff_copies = _validate_copies(spec, self.copies)
        self.effective_copies = eff_copies
        self.dynamic_smem = table_smem_bytes(spec, eff_copies)
        self.block_threads = 256
        i8_g32 = "true" if spec.i8_group32 else "false"
        self.code = (
            f"{_csrc_include('dense_prefill_i8_engine.cuh')}\n"
            f"{_trait_static_asserts(spec)}"
            f"static_assert(sm120_unified::PrefillI8Trait<sm120_unified::{spec.cpp_trait}>::kGroup32 "
            f'== {i8_g32}, "i8_group32 mismatch");\n'
            "using sm120_unified::dense_prefill_i8_kernel;\n"
        )
        self.kernel_expr = (
            f"dense_prefill_i8_kernel<sm120_unified::{spec.cpp_trait}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, "
            f"{self.split_k}u, {eff_copies}u>"
        )
        self.prepare()


def dense_i8_prefill_kernel_spec(
    fmt_name: str, wire_n: int, shape_k: int, plan: DenseExactWirePlan
) -> KernelSpec:
    """The INT8 prefill kernel that runs ``plan`` on a ``(wire_n, shape_k)`` layer."""
    _require(
        not isinstance(plan.schedule, bool) and isinstance(plan.schedule, int) and plan.schedule == 0,
        f"dense INT8 prefill requires schedule=0, got {plan.schedule!r}",
    )
    return DenseExactWirePrefillI8Kernel, {
        "fmt_name": get_exact_wire_spec(fmt_name).name,
        "shape_n": wire_n,
        "shape_k": shape_k,
        "tile_n": plan.tile_n,
        "kT": plan.kT,
        "split_k": plan.split_k,
        "copies": plan.copies,
    }


def launch_dense_i8_prefill(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    *,
    fmt_name: str,
    valid_n: int = 0,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    workspace_slot: int = 0,
    split_counters: torch.Tensor | None = None,
    plan: DenseExactWirePlan | None = None,
    pdl: bool = True,
) -> torch.Tensor:
    """Compute dense ``y = x_q8 @ W^T (+ bias)`` via the INT8 IMMA exact_wire engine
    with adaptive <= 32 MiB M-chunked ``Q8_1`` activation scratch and zero weight workspace.

    When caller supplies persistent zero-at-rest ``split_counters``, launches sharing that buffer
    must be serialized (e.g. ordered on one stream); pass ``split_counters=None`` for independent
    per-graph counters."""
    spec = get_exact_wire_spec(fmt_name)
    _require(x.ndim == 2, lambda: f"x must be 2D, got {tuple(x.shape)}")
    wire_n = int(wire.shape[0]) * ROWS if wire.ndim == 3 else 0
    eff_valid_n = wire_n if valid_n == 0 else int(valid_n)
    m = int(x.shape[0])
    y = (
        torch.empty((m, eff_valid_n), dtype=torch.bfloat16, device=x.device)
        if out is None
        else out
    )
    m, wire_n, shape_k, y_stride, dev = _check_dense_common(
        x, wire, dscale, bias, y, spec=spec, valid_n=eff_valid_n
    )
    _check_split_counters_arg(split_counters, dev)
    _require(
        shape_k <= DENSE_I8_MAX_K,
        f"dense INT8 exact_wire prefill requires K <= {DENSE_I8_MAX_K}, got K={shape_k}",
    )
    if plan is not None:
        _require(
            not isinstance(plan.schedule, bool) and isinstance(plan.schedule, int) and plan.schedule == 0,
            f"dense INT8 prefill requires schedule=0, got {plan.schedule!r}",
        )
    inputs = [
        ("x", x),
        ("wire", wire),
        ("dscale", dscale),
        ("bias", bias),
    ]
    if m == 0:
        _check_dense_aliases(inputs, y, split_counters)
        return y

    dev_idx = dev.index
    arch = Arch.of(dev_idx)
    _require(
        gguf_exact_mma_sm_supported(arch.sm_version),
        f"dense INT8 exact_wire prefill is unsupported on sm_{arch.sm_version}",
    )

    needs_sum = dense_i8_sum_mode(spec.name) != 0
    chunk_m = dense_i8_wave_chunk_m(
        m,
        wire_n,
        shape_k,
        arch.num_sms,
        needs_sum=needs_sum,
        tile_n=128 if plan is None else plan.tile_n,
    )

    table = get_format_table(spec.name, dev) if spec.needs_table else None
    inputs.append(("table", table))
    table_ptr = 0 if table is None else int(table.data_ptr())
    dscale_ptr = 0 if dscale is None else int(dscale.data_ptr())
    bias_ptr = 0 if bias is None else int(bias.data_ptr())

    # Allocate Q8_1 scratch (<= 32 MiB) ONCE outside the M-chunk loop (CUDA-graph safe).
    _require(workspace_slot >= 0, f"workspace_slot must be >= 0, got {workspace_slot}")
    x_q_buf, d_a_buf, sum_q_buf = dense_i8_q8_workspace(
        dev_idx, chunk_m, shape_k, needs_sum=needs_sum
    )
    # Pre-plan every M-chunk (including any tail chunk) so split_ws is allocated at most ONCE
    # per call and right-sized to the maximum (partials, counters) needed across all chunks.
    chunk_plans: list[tuple[int, int, DenseExactWirePlan, int, int]] = []
    max_partials = 0
    max_counters = 0
    for m0 in range(0, m, chunk_m):
        m1 = min(m, m0 + chunk_m)
        sub_m = m1 - m0
        eff_plan = (
            plan_dense_i8_prefill(spec.name, sub_m, wire_n, shape_k, arch.num_sms, arch.sm_version)
            if plan is None
            else plan
        )
        if eff_plan.kind != "prefill":
            raise ValueError(f"expected prefill plan, got {eff_plan}")
        if not (eff_plan.tile_n > 0 and wire_n % eff_plan.tile_n == 0 and eff_plan.kT > 0):
            raise ValueError(f"bad prefill plan geometry {eff_plan} for wire_n={wire_n}")
        grid_x = wire_n // eff_plan.tile_n
        grid_z = (sub_m + eff_plan.kT - 1) // eff_plan.kT
        if eff_plan.split_k > 1:
            num_tiles = grid_x * grid_z
            need_p = dense_split_partials_numel(
                num_tiles, eff_plan.split_k, eff_plan.tile_n, eff_plan.kT
            )
            max_partials = max(max_partials, need_p)
            max_counters = max(max_counters, num_tiles)
        chunk_plans.append((m0, m1, eff_plan, grid_x, grid_z))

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

    _check_dense_aliases(
        inputs, y, split_counters, split_ws, x_q=x_q_buf, d_a=d_a_buf, sum_q=sum_q_buf,
    )
    k_chunks = shape_k // CHUNK_K

    with torch.cuda.device(dev_idx):
        quant_kernel = build_kernel(dense_i8_quant_kernel_spec(spec.name, shape_k))
        quant_func = quant_kernel._ready_function(dev_idx)
        quant_block = (quant_kernel.block_threads, 1, 1)

        for m0, m1, eff_plan, grid_x, grid_z in chunk_plans:
            sub_m = m1 - m0
            x_sub = x if sub_m == m else x[m0:m1]
            y_sub = y if sub_m == m else y[m0:m1]

            # 1. Quantize x[m0:m1] -> (x_q, d_a[, sum_q]) with producer-side pdl_wait().
            q_grid = (k_chunks, (sub_m + 7) // 8, 1)
            _check_grid_block(q_grid, quant_block)
            launch_kernel(
                quant_func,
                [
                    ctypes.c_void_p(int(x_sub.data_ptr())),
                    ctypes.c_void_p(int(x_q_buf.data_ptr())),
                    ctypes.c_void_p(int(d_a_buf.data_ptr())),
                    ctypes.c_void_p(0 if sum_q_buf is None else int(sum_q_buf.data_ptr())),
                    ctypes.c_uint32(sub_m),
                ],
                grid=q_grid,
                block=quant_block,
                shared_bytes=0,
                pdl=bool(pdl),
            )

            # 2. Launch INT8 IMMA GEMM consuming (x_q, d_a[, sum_q]) after consumer-side pdl_wait().
            split_k = eff_plan.split_k
            sp_ptr, sc_ptr = 0, 0
            if split_k > 1:
                _require(split_ws is not None, "missing split_ws for split_k > 1")
                sp, sc = split_ws
                _check_split_buffers(
                    sp,
                    sc,
                    num_tiles=grid_x * grid_z,
                    split_k=split_k,
                    tile_n=eff_plan.tile_n,
                    kT=eff_plan.kT,
                    device=dev,
                )
                sp_ptr = int(sp.data_ptr())
                sc_ptr = int(sc.data_ptr())

            gemm_kernel = build_kernel(
                dense_i8_prefill_kernel_spec(spec.name, wire_n, shape_k, eff_plan)
            )
            gemm_func = gemm_kernel._ready_function(dev_idx)
            gemm_block = (gemm_kernel.block_threads, 1, 1)
            grid = (grid_x, split_k, grid_z)
            _check_grid_block(grid, gemm_block)
            launch_kernel(
                gemm_func,
                [
                    ctypes.c_void_p(int(x_q_buf.data_ptr())),
                    ctypes.c_void_p(int(d_a_buf.data_ptr())),
                    ctypes.c_void_p(0 if sum_q_buf is None else int(sum_q_buf.data_ptr())),
                    ctypes.c_void_p(int(wire.data_ptr())),
                    ctypes.c_void_p(dscale_ptr),
                    ctypes.c_void_p(table_ptr),
                    ctypes.c_void_p(bias_ptr),
                    ctypes.c_void_p(int(y_sub.data_ptr())),
                    ctypes.c_void_p(sp_ptr),
                    ctypes.c_void_p(sc_ptr),
                    ctypes.c_uint32(sub_m),
                    ctypes.c_uint32(eff_valid_n),
                    ctypes.c_uint32(y_stride),
                ],
                grid=grid,
                block=gemm_block,
                shared_bytes=int(gemm_kernel.dynamic_smem),
                pdl=bool(pdl),
            )

    return y
