"""Dense GGUF exact_wire kernels, right-sized CUDA-graph-safe split-K workspace,
and runtime SM-count-parameterized scheduler (SM80..SM121 excluding SM10x/SM11x).

All 16 GGUF formats share one resident native-bpw ``(wire_n // 128, shape_k // 256, words * 128)``
int32 wire (plus optional fp16 ``dscale``) across both decode and exact-BF16 prefill with zero
weight workspace. ``launch_dense_exact_wire`` also dispatches the INT8 prefill
(``ora_vllm.kernels.exact_wire.dense_i8``) and the prefills through a temporary weight buffer
(``ora_vllm.kernels.exact_wire.dense_ws``).
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypeVar

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.kernels import (
    VALID_MODE0_KTS,
    VALID_PREFILL_BF16_KTS,
    KernelSpec,
    _check_grid_block,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
    _require_disjoint_buffers,
    _require_same_cuda_device,
    _trait_static_asserts,
    _validate_copies,
    balanced_split_k,
    build_kernel,
    table_smem_bytes,
)
from ora_vllm.kernels.formats.gguf.exact_wire import (
    CHUNK_K,
    ROWS,
    FormatWireSpec,
    get_exact_wire_spec,
    get_format_table,
)
from ora_vllm.kernels.jit import launch_kernel
from ora_vllm.kernels.ops.routes import (
    GGUF_EXACT_GEMV,
    GGUF_EXACT_MMA_DECODE_MAX_M,
    GGUF_EXACT_PREFILL,
    GGUF_EXACT_PREFILL_I8,
    GGUF_EXACT_SCRATCH_NUMERICS,
    Route,
    gguf_exact_mma_sm_supported,
    gguf_exact_route,
    validate_gguf_exact_prefill_mode,
    warn_gguf_exact_scratch_fallback_once,
)

if TYPE_CHECKING:
    from ora_vllm.kernels.tune.store import TuningStore

logger = logging.getLogger(__name__)
_WARNED_BAD_EXACT_PLANS: set[tuple[str, int]] = set()

_DENSE_PREFILL_SHARED_KT = 256
VALID_DENSE_PREFILL_BF16_KTS: tuple[int, ...] = (*VALID_PREFILL_BF16_KTS, _DENSE_PREFILL_SHARED_KT)
_DENSE_PREFILL_SHARED_MIN_M = 128
_DENSE_PREFILL_SHARED_SX_BYTES = 3 * 32 * 64 * 8  # 48 KiB dynamic s_x (keeps static SMEM <= 16.5 KiB)
_DENSE_PREFILL_MIN_BLOCKS_AREA = 512
DENSE_SCHEDULE_DEFAULT = 0
DENSE_SCHEDULE_DEEP_STAGE = 1
DENSE_SCHEDULE_LOW_OCC = 2
DENSE_SCHEDULE_FLIP_UNROLL = 3
# Formats whose C++ FormatTrait sets kPrefillQtrSharesHalf = true (verified by static_assert at compile).
_PREFILL_QTR_SHARES_HALF_FORMATS: frozenset[str] = frozenset({
    "IQ1_S", "IQ1_M", "IQ2_S", "Q1_0", "Q2_K", "Q6_K",
})
# Narrow-N kT=32 fallback threshold for M in [33, 128]: measured crossover on 188 SMs lies in (5.9, 11.75)
# (base_64 <= 16 prefers kT=32, base_64 >= 32 prefers kT=64).
_DENSE_PREFILL_KT32_SM_MULT = 8
# Unified exact-BF16 prefill wave-cost constants (in K-chunk units, scaled by per_wave_unit):
# - lone-CTA penalty u=0.25: a lone CTA costs 1.25 units vs 1.0 unit/CTA in a co-resident pair
#   (1.25x per-CTA throughput when two CTAs hide memory/dequant latency on an SM).
# - fixed per-CTA split overhead p_cta=0.60: LUT staging, multi-stage cp.async prologue, atomic fence.
# - partial traffic alpha=0.40 per 32 KiB tile: every CTA writes 1 partial (c) and the last CTA per
#   output tile reads all split_k partials (split_k * c0).
_DENSE_PREFILL_LONE_CTA_PENALTY = 0.25
_DENSE_PREFILL_CTA_FIXED_OVERHEAD = 0.60
_DENSE_PREFILL_PARTIAL_TILE_OVERHEAD = 0.40
# Per-SM serial last-CTA reduction weight when partial HBM traffic is modeled separately via
# aggregate traffic base_ctas * split_k / sm_count (used by sibling exact_wire prefill planners).
DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD = 0.08
_DENSE_PREFILL_SMALL_UNIT = 0.35
# Shared tile (kT=256) uses 228-252 regs + 65-74 KiB SMEM -> 1 CTA/SM; its measured wave-time ratio
# to kT=64 spans 3.26-3.51 across Q3_K/IQ2_S/Q4_K (1.18 / 0.35 = 3.37). Divide by (1+u) so split_k=1
# evaluates to 1.18 * c * q after _prefill_wave_cost's occ=1 lone-CTA factor.
_DENSE_PREFILL_SHARED_UNIT = 1.18 / (1.0 + _DENSE_PREFILL_LONE_CTA_PENALTY)

# Bounded per-SM split-K workspace capacity (independent of N across layers from N=256 to N=202,240):
#   - partials cap: DENSE_SPLIT_WAVES_CAP * sm_count * DENSE_SPLIT_TILE_FLOATS fp32
#     (23.5 MiB on 188 SMs, 16.0 MiB on 128 SMs, 10.25 MiB on 82 SMs, 6.0 MiB on 48 SMs)
#   - counters cap: DENSE_SPLIT_WAVES_CAP * sm_count int32 (zero-at-rest, self-reset by last CTA)
DENSE_SPLIT_WAVES_CAP = 4
DENSE_SPLIT_TILE_FLOATS = 128 * 64  # 8,192 floats = 32 KiB per split-K CTA unit
DENSE_DECODE_MAX_M = GGUF_EXACT_MMA_DECODE_MAX_M
DENSE_DECODE_MODE2_MAX_M = 2
DENSE_MAX_DECODE_SPLIT_K = 26
DENSE_MAX_PREFILL_SPLIT_K = 16
_UINT32_MAX = 0xFFFFFFFF

_WORKSPACE_LOCK = threading.Lock()
# Eager-mode zero-at-rest split-K counter cache only (~3 KiB per (dev, slot, stream_key) on 188 SMs).
# Partials are allocated right-sized from PyTorch's stream-ordered CUDACachingAllocator on demand
# so eager warmups never pin ~23.5 MiB per (slot, stream) across torch.cuda.empty_cache().
_COUNTERS: dict[tuple[int, int, int], torch.Tensor] = {}


def dense_split_workspace_capacity(sm_count: int) -> tuple[int, int]:
    """Return ``(partials_floats, max_counters)`` for a device with ``sm_count`` SMs."""
    _require(sm_count > 0, f"bad sm_count={sm_count}")
    units = DENSE_SPLIT_WAVES_CAP * int(sm_count)
    return units * DENSE_SPLIT_TILE_FLOATS, units


def dense_split_partials_numel(num_tiles: int, split_k: int, tile_n: int, kT: int) -> int:
    """Exact fp32 element count required in ``split_partials`` for a dense GGUF split-K launch.

    Shared single source of truth across planning, right-sized graph allocation, and validation.
    """
    _require(
        num_tiles >= 0 and split_k >= 1 and tile_n > 0 and kT > 0,
        f"bad dense split_partials dims tiles={num_tiles} sk={split_k} tile_n={tile_n} kT={kT}",
    )
    return int(num_tiles) * int(split_k) * int(kT) * int(tile_n)


def is_valid_split_counters(
    tensor: object,
    device: torch.device,
    *,
    min_numel: int = 0,
) -> bool:
    """True when ``tensor`` is a 4-byte-aligned 1D contiguous ``int32`` tensor on ``device`` with
    ``numel >= min_numel``."""
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim == 1
        and tensor.dtype == torch.int32
        and tensor.is_contiguous()
        and tensor.device == device
        and int(tensor.numel()) >= int(min_numel)
        and (
            tensor.device.type == "meta"
            or tensor.numel() == 0
            or (int(tensor.data_ptr()) & 3) == 0
        )
    )


def _check_split_counters_arg(
    split_counters: torch.Tensor | None,
    device: torch.device,
    *,
    min_numel: int = 0,
) -> None:
    if split_counters is None:
        return
    _require(device.type == "cuda", f"expected CUDA device, got {device}")
    dev = device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
    if not isinstance(split_counters, torch.Tensor):
        raise ValueError(
            f"dense split_counters must be a 4B-aligned 1D contiguous int32 CUDA tensor on {dev} "
            f"with numel >= {min_numel}, got {type(split_counters).__name__}"
        )
    if not is_valid_split_counters(split_counters, dev, min_numel=min_numel):
        raise ValueError(
            f"dense split_counters must be a 4B-aligned 1D contiguous int32 CUDA tensor on {dev} "
            f"with numel >= {min_numel}, got shape={tuple(split_counters.shape)} "
            f"dtype={split_counters.dtype} contiguous={split_counters.is_contiguous()} "
            f"device={split_counters.device} ptr={int(split_counters.data_ptr()):#x}"
        )


def dense_split_workspace(
    device_index: int,
    slot: int = 0,
    *,
    partials_floats: int,
    counters_ints: int,
    split_counters: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return right-sized CUDA-graph-safe ``(split_partials, split_counters)`` buffers bounded by
    :func:`dense_split_workspace_capacity`. Persistent counter buffers are returned in full so
    callers protect the whole allocation against aliasing without constructing a prefix view.

    - When caller supplies persistent zero-at-rest ``split_counters`` (e.g. a layer/segment
      ``<prefix>locks`` buffer): validates ``split_counters`` unconditionally, allocates only
      right-sized ``split_partials`` from PyTorch's ``CUDACachingAllocator`` (graph pool during
      capture, stream-ordered in eager mode), and returns ``(partials, split_counters)``
      with **zero** ``counters.zero_()`` memset in both FULL and PIECEWISE CUDA graphs (the last
      split-K CTA self-resets each touched counter to ``0`` before exiting). Caller contract:
      ``split_counters`` must be zero-initialized before first use, and launches sharing the
      same ``split_counters`` buffer must be serialized (e.g. ordered on one CUDA stream; do
      not replay two graphs of the same sublayer concurrently across streams). Pass
      ``split_counters=None`` when concurrent same-layer multi-graph replay is required.
    - When ``split_counters is None`` (safe standalone fallback):
      - During CUDA graph capture (``torch.cuda.is_current_stream_capturing()``): allocates one
        contiguous right-sized buffer from the active graph's ``CUDACachingAllocator`` pool (with
        16-byte alignment between ``partials`` and ``counters``) and zeroes ``counters`` in place.
        Requests up to 1 MiB stay inside PyTorch's 2 MiB small-pool segments while requests over
        1 MiB use large-pool segments, and PyTorch's graph pool automatically:
          1. isolates independently captured graphs (same stream or 32-stream wraparound),
          2. isolates concurrent main and forked side streams via per-stream free lists,
          3. reuses segments across sequential layers and shared ``graph_pool_handle()`` graphs.
      - Outside graph capture (eager mode): caches only the tiny (~3 KiB) zero-at-rest
        ``split_counters`` per ``(device_index, slot, stream_key)`` (``0`` for default stream,
        ``int(cuda_stream)`` for non-default streams, synchronized once at allocation) and allocates
        ``split_partials`` right-sized from PyTorch's stream-ordered ``CUDACachingAllocator``
        (zero permanent VRAM; fully reclaimed by ``torch.cuda.empty_cache()``)."""
    _require(slot >= 0, f"workspace_slot must be >= 0, got {slot}")
    dev_idx = int(device_index)
    slot_i = int(slot)
    need_partials = int(partials_floats)
    need_counters = int(counters_ints)
    dev = torch.device("cuda", dev_idx)
    with torch.cuda.device(dev_idx):
        sm_count = Arch.of(dev_idx).num_sms
        cap_partials, cap_counters = dense_split_workspace_capacity(sm_count)
        _require(
            0 < need_partials <= cap_partials and 0 < need_counters <= cap_counters,
            lambda: f"dense split_partials/split_counters request "
            f"({need_partials} floats, {need_counters} counters) "
            f"must be in (0, {cap_partials}] x (0, {cap_counters}] for {sm_count} SMs",
        )
        if split_counters is not None:
            _check_split_counters_arg(split_counters, dev, min_numel=need_counters)
            partials = torch.empty(need_partials, dtype=torch.float32, device=dev)
            return partials, split_counters
        if torch.cuda.is_current_stream_capturing():
            # Align counters to 16 bytes past partials inside one contiguous right-sized allocation.
            partials_stride = ((need_partials + 3) // 4) * 4
            buf = torch.empty(partials_stride + need_counters, dtype=torch.float32, device=dev)
            partials = buf[:need_partials]
            counters = buf[partials_stride : partials_stride + need_counters].view(torch.int32)
            counters.zero_()
            return partials, counters
        stream_key = torch._C._cuda_getCurrentRawStream(dev_idx)
        key = (dev_idx, slot_i, stream_key)
        with _WORKSPACE_LOCK:
            counters = _COUNTERS.get(key)
        if counters is None:
            new_counters = torch.zeros(cap_counters, dtype=torch.int32, device=dev)
            # Fence counter zero-init once at allocation so cross-stream launches never race memset.
            torch.cuda.current_stream(dev_idx).synchronize()
            with _WORKSPACE_LOCK:
                counters = _COUNTERS.setdefault(key, new_counters)
        partials = torch.empty(need_partials, dtype=torch.float32, device=dev)
        return partials, counters


@functools.lru_cache(maxsize=4096)
def _plan_dense_wave_chunk(
    m: int, max_cm: int, tile_m: int, grid_x: int, wave_cap: int, soft_tiles: int,
) -> int:
    """Score chunk sizes by waves, chunk count and the soft scratch budget."""
    candidates = [m] if m <= max_cm else []
    candidates.extend(cm for cm in range(max_cm // tile_m * tile_m, 0, -tile_m) if cm != m)
    best_cm = candidates[0]
    best_cost = float("inf")
    for cm in candidates:
        n_full, rem = divmod(m, cm)
        tiles = (cm + tile_m - 1) // tile_m
        waves = n_full * ((grid_x * tiles + wave_cap - 1) // wave_cap)
        if rem:
            rem_ctas = grid_x * ((rem + tile_m - 1) // tile_m)
            waves += (rem_ctas + wave_cap - 1) // wave_cap
        # Full tiles need no section padding. An unaligned candidate is the whole
        # batch, which the caller already found to exceed the soft budget.
        cost = waves + 0.04 * (n_full + bool(rem)) + (0.005 if tiles > soft_tiles else 0.0)
        if cost < best_cost:
            best_cost = cost
            best_cm = cm
    return best_cm


def _prefill_wave_cost(
    base_ctas: int,
    split_k: int,
    sm_count: int,
    k_chunks: int,
    tile_n: int,
    kT: int,
    occ: int,
    per_wave_unit: float,
    *,
    serial_reduce_overhead: float | None = None,
    lone_penalty: float = _DENSE_PREFILL_LONE_CTA_PENALTY,
) -> float:
    """Busiest-SM makespan estimate for one dense exact_wire prefill schedule.

    Models per-SM CTA serialization (``c = ceil(base_ctas * split_k / sm_count)``), unhidden
    latency from unfilled SM residency slots (``c`` when ``occ <= 1``, or ``ceil(c / occ) * occ - c``
    for ``occ >= 2``, which equals ``int(c % 2 == 1)`` at ``occ == 2``), fixed per-CTA
    prologue/atomic overhead, and partial-sum HBM traffic. When ``serial_reduce_overhead`` is set,
    aggregate partial HBM traffic (``base_ctas * split_k / sm_count``) is separated from per-SM
    serial last-CTA reduction (``serial_reduce_overhead * split_k * c0``).
    """
    c = (base_ctas * split_k + sm_count - 1) // sm_count
    q = (k_chunks + split_k - 1) // split_k
    empty_slots = c if occ <= 1 else ((c + occ - 1) // occ) * occ - c
    sm_waves = float(c) + lone_penalty * float(empty_slots)
    cost_k = float(q) * sm_waves
    if split_k > 1:
        c0 = (base_ctas + sm_count - 1) // sm_count
        tile_unit = float(tile_n * kT) / float(DENSE_SPLIT_TILE_FLOATS)
        if serial_reduce_overhead is None:
            partial_term = _DENSE_PREFILL_PARTIAL_TILE_OVERHEAD * tile_unit * float(c + split_k * c0)
        else:
            agg_hbm = float(base_ctas * split_k) / float(sm_count)
            partial_term = tile_unit * (
                _DENSE_PREFILL_PARTIAL_TILE_OVERHEAD * (float(c) + agg_hbm)
                + serial_reduce_overhead * float(split_k * c0)
            )
        cost_k += _DENSE_PREFILL_CTA_FIXED_OVERHEAD * float(c) + partial_term
    return cost_k * per_wave_unit


def _choose_prefill_wave_split_k_with_cost(
    base_ctas: int,
    k_chunks: int,
    sm_count: int,
    tile_n: int,
    kT: int,
    *,
    occ: int | Callable[[int], int],
    partials_floats: int,
    max_counters: int,
    unit_partials: int,
    per_wave_unit: float | Callable[[int], float] = 1.0,
    serial_reduce_overhead: float | None = None,
    lone_penalty: float = _DENSE_PREFILL_LONE_CTA_PENALTY,
    max_split_k: int = DENSE_MAX_PREFILL_SPLIT_K,
) -> tuple[int, float]:
    """Select balanced, workspace-safe ``(split_k, cost)`` minimizing :func:`_prefill_wave_cost`.

    Ties break strictly toward smaller ``split_k`` (strict ``<`` comparison). ``occ`` and
    ``per_wave_unit`` may be fixed scalars or callables of ``split_k`` for kernels whose
    modeled occupancy or unroll cost varies with ``split_k``.
    """
    occ_at = occ if callable(occ) else (lambda _sk, v=int(occ): v)
    unit_at = per_wave_unit if callable(per_wave_unit) else (lambda _sk, v=float(per_wave_unit): v)
    best_sk = 1
    best_cost = _prefill_wave_cost(
        base_ctas, 1, sm_count, k_chunks, tile_n, kT, occ_at(1), unit_at(1),
        serial_reduce_overhead=serial_reduce_overhead, lone_penalty=lone_penalty,
    )
    if base_ctas <= 0 or base_ctas > max_counters or k_chunks <= 1 or unit_partials <= 0:
        return best_sk, best_cost
    buf_cap = partials_floats // unit_partials
    sk_cap = min(int(max_split_k), int(k_chunks), int(buf_cap))
    if sk_cap <= 1:
        return best_sk, best_cost
    for cand in range(2, sk_cap + 1):
        b_sk = balanced_split_k(k_chunks, cand, sk_cap)
        if b_sk != cand:
            continue
        cost = _prefill_wave_cost(
            base_ctas, b_sk, sm_count, k_chunks, tile_n, kT, occ_at(b_sk), unit_at(b_sk),
            serial_reduce_overhead=serial_reduce_overhead, lone_penalty=lone_penalty,
        )
        if cost < best_cost:
            best_cost = cost
            best_sk = b_sk
    return best_sk, best_cost


def choose_prefill_wave_split_k(
    base_ctas: int,
    k_chunks: int,
    sm_count: int,
    tile_n: int,
    kT: int,
    *,
    occ: int | Callable[[int], int],
    partials_floats: int,
    max_counters: int,
    unit_partials: int,
    per_wave_unit: float | Callable[[int], float] = 1.0,
    serial_reduce_overhead: float | None = None,
    lone_penalty: float = _DENSE_PREFILL_LONE_CTA_PENALTY,
    max_split_k: int = DENSE_MAX_PREFILL_SPLIT_K,
) -> int:
    """Select balanced, workspace-safe ``split_k`` minimizing :func:`_prefill_wave_cost`."""
    sk, _ = _choose_prefill_wave_split_k_with_cost(
        base_ctas,
        k_chunks,
        sm_count,
        tile_n,
        kT,
        occ=occ,
        partials_floats=partials_floats,
        max_counters=max_counters,
        unit_partials=unit_partials,
        per_wave_unit=per_wave_unit,
        serial_reduce_overhead=serial_reduce_overhead,
        lone_penalty=lone_penalty,
        max_split_k=max_split_k,
    )
    return sk


@dataclasses.dataclass(frozen=True)
class DenseExactWirePlan:
    kind: Literal["decode", "prefill"]
    mode: int        # 0 or 2 for decode; 0 for prefill
    tile_n: int
    kT: int
    split_k: int
    copies: int
    schedule: int = DENSE_SCHEDULE_DEFAULT


def dense_prefill_default_min_blocks(tile_n: int, kT: int) -> int:
    """Default ``__launch_bounds__`` ``minBlocks`` for ``dense_prefill_bf16_kernel`` (matches C++)."""
    if tile_n == 64:
        return 4 if kT <= 32 else 2
    return 2 if (tile_n // 8) * kT <= _DENSE_PREFILL_MIN_BLOCKS_AREA else 1


def dense_prefill_default_stage_qtrs(fmt_name: str, tile_n: int, kT: int, copies: int) -> int:
    """Default stage width in K=64 quarters for ``dense_prefill_bf16_kernel`` (matches C++)."""
    spec = get_exact_wire_spec(fmt_name)
    if tile_n == 256 or kT >= 64:
        return 1
    if (
        kT == 16
        and spec.name in _PREFILL_QTR_SHARES_HALF_FORMATS
        and not (tile_n == 64 and spec.needs_table and copies > 0)
    ):
        return 4
    return 2


def legal_dense_schedules(
    fmt_name: str, kind: str, tile_n: int, kT: int, copies: int
) -> tuple[int, ...]:
    """Legal ``DenseExactWirePlan.schedule`` preset IDs for ``(fmt_name, kind, tile_n, kT, copies)``.

    Single source of truth shared by plan validation, kernel instantiation, and autotuning.
    """
    if kind != "prefill":
        return (DENSE_SCHEDULE_DEFAULT,)
    if kT == _DENSE_PREFILL_SHARED_KT:
        return (DENSE_SCHEDULE_DEFAULT, DENSE_SCHEDULE_FLIP_UNROLL)
    out = [DENSE_SCHEDULE_DEFAULT]
    if dense_prefill_default_stage_qtrs(fmt_name, tile_n, kT, copies) == 2:
        out.append(DENSE_SCHEDULE_DEEP_STAGE)
    if dense_prefill_default_min_blocks(tile_n, kT) > 1:
        out.append(DENSE_SCHEDULE_LOW_OCC)
    return tuple(out)


def dense_schedule_error(
    fmt_name: str, kind: str, tile_n: int, kT: int, copies: int, schedule: object
) -> str | None:
    """Why ``schedule`` is illegal for ``(fmt_name, kind, tile_n, kT, copies)``, or None."""
    if isinstance(schedule, bool) or not isinstance(schedule, int):
        return f"schedule must be int, got {schedule!r}"
    legal = legal_dense_schedules(fmt_name, kind, tile_n, kT, copies)
    if schedule not in legal:
        return (
            f"schedule={schedule} invalid for {fmt_name} {kind} tile_n={tile_n} kT={kT} "
            f"(legal: {legal})"
        )
    return None


@functools.lru_cache(maxsize=4096)
def plan_dense_exact_wire(
    fmt_name: str,
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
) -> DenseExactWirePlan:
    """Select the exact-BF16 dense exact_wire kernel, tile geometry, and fixed-workspace-safe split-K
    for ``(m, wire_n, shape_k)``."""
    spec = get_exact_wire_spec(fmt_name)
    _require(
        gguf_exact_mma_sm_supported(sm_version),
        f"dense exact_wire MMA is unsupported on sm_{sm_version}",
    )
    _require(
        m >= 0 and wire_n > 0 and wire_n % ROWS == 0 and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"bad dense plan dims m={m}, wire_n={wire_n}, shape_k={shape_k}",
    )
    _require(sm_count > 0, f"bad sm_count={sm_count}")
    k_chunks = shape_k // CHUNK_K
    partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
    copies = spec.default_p1_copies

    def _fit_sk(base_ctas: int, tile_n: int, kT: int, desired: int, policy_cap: int) -> int:
        if base_ctas <= 0 or base_ctas > max_counters or desired <= 1:
            return 1
        buf_cap = partials_floats // dense_split_partials_numel(base_ctas, 1, tile_n, kT)
        if buf_cap <= 1:
            return 1
        return balanced_split_k(k_chunks, desired, min(policy_cap, buf_cap))

    if m <= DENSE_DECODE_MAX_M:
        if m <= DENSE_DECODE_MODE2_MAX_M:
            mode = 2
            kT = 2
            tile_n = 128
            base_ctas = wire_n // tile_n
            desired = (2 * sm_count + base_ctas - 1) // base_ctas if base_ctas < 2 * sm_count else 1
            sk = _fit_sk(base_ctas, tile_n, kT, desired, DENSE_MAX_DECODE_SPLIT_K)
            return DenseExactWirePlan("decode", mode, tile_n, kT, sk, copies)

        mode = 0
        kT = 8
        # Narrow projections (N <= 2048) double N-CTAs with tile_n=64 at kT=8 (verified faster on SM120).
        tile_n = 64 if wire_n <= 2048 else 128
        m_tiles = max(1, (m + kT - 1) // kT)
        base_ctas = (wire_n // tile_n) * m_tiles
        desired = (2 * sm_count + base_ctas - 1) // base_ctas if base_ctas < 2 * sm_count else 1
        sk = _fit_sk(base_ctas, tile_n, kT, desired, DENSE_MAX_DECODE_SPLIT_K)
        return DenseExactWirePlan("decode", mode, tile_n, kT, sk, copies)

    # Exact-BF16 prefill (M > 8 on SM80+): compare the small-tile (kT in {16, 32, 64}, tile_n=128)
    # plan against the shared-tile (kT=256, tile_n=128) engine under one unified wave-cost model.
    # Small tiles typically fit >= 2 CTAs/SM under 256-thread register/SMEM limits (high-register
    # traits such as IQ3_S and sm_120 Q6_K drop to 1 CTA/SM at kT=64); kT=256 requires >220 regs
    # and >64 KiB SMEM, capping residency at 1 CTA/SM on SM80..SM121.
    if m <= 16:
        kT_small = 16
    elif m <= 32:
        kT_small = 32
    else:
        kT_small = 64
        # When N is tiny (e.g. kv N=256..2048) and M is moderate (33..128), kT=32 doubles M-tiles.
        if m <= 128 and (wire_n // 128) * ((m + 63) // 64) * _DENSE_PREFILL_KT32_SM_MULT < sm_count:
            kT_small = 32

    def _best_wave_plan(
        tn: int,
        kT_cand: int,
        cp_cand: int,
        occ: int,
        per_wave_unit: float,
    ) -> tuple[DenseExactWirePlan, float]:
        base = (wire_n // tn) * ((m + kT_cand - 1) // kT_cand)
        unit_p = dense_split_partials_numel(base, 1, tn, kT_cand)
        best_sk, best_cost = _choose_prefill_wave_split_k_with_cost(
            base,
            k_chunks,
            sm_count,
            tn,
            kT_cand,
            occ=occ,
            partials_floats=partials_floats,
            max_counters=max_counters,
            unit_partials=unit_p,
            per_wave_unit=per_wave_unit,
            serial_reduce_overhead=None,
        )
        return DenseExactWirePlan("prefill", 0, tn, kT_cand, best_sk, cp_cand), best_cost

    small_plan, small_cost = _best_wave_plan(
        128, kT_small, copies, 2, _DENSE_PREFILL_SMALL_UNIT
    )
    if m < _DENSE_PREFILL_SHARED_MIN_M or kT_small != 64:
        return small_plan

    # Shared-tile candidate (256M x 128N, 1 CTA/SM, cp <= 1): same unified wave-cost search.
    sh_copies = min(1, copies) if spec.needs_table else 0
    sh_plan, sh_cost = _best_wave_plan(
        128, _DENSE_PREFILL_SHARED_KT, sh_copies, 1, _DENSE_PREFILL_SHARED_UNIT
    )
    if sh_cost < small_cost:
        return sh_plan
    return small_plan


def validate_dense_exact_wire_plan(
    plan: DenseExactWirePlan,
    *,
    fmt_name: str,
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int,
) -> str | None:
    """Check a tuning candidate against the serving precision boundary and the launch limits."""
    if m <= DENSE_DECODE_MAX_M and plan.kind != "decode":
        return f"kind={plan.kind!r} does not match expected 'decode' for m={m}"
    mode2_max = Arch.for_sm(sm_version).policy.decode_mode2_max_m
    if plan.kind == "decode" and plan.mode == 2 and mode2_max is not None and m > mode2_max:
        return f"decode mode=2 is restricted to m <= {mode2_max} on sm_{sm_version}, got m={m}"
    return _validate_dense_launch_plan(
        plan, fmt_name=fmt_name, m=m, wire_n=wire_n, shape_k=shape_k,
        sm_count=sm_count, sm_version=sm_version,
    )


def _prefill_tile_error(tile_n: int, kT: int, copies: int) -> str | None:
    if tile_n not in (64, 128, 256):
        return f"prefill tile_n must be 64, 128, or 256, got {tile_n}"
    if kT not in VALID_DENSE_PREFILL_BF16_KTS:
        return f"prefill kT must be in {VALID_DENSE_PREFILL_BF16_KTS}, got {kT}"
    if kT == _DENSE_PREFILL_SHARED_KT:
        if tile_n != 128:
            return f"shared-tile prefill kT=256 requires tile_n=128, got {tile_n}"
        if copies > 1:
            return f"shared-tile prefill kT=256 requires copies <= 1 (<= 72 KiB SMEM), got {copies}"
    return None


def _validate_dense_launch_plan(
    plan: DenseExactWirePlan,
    *,
    fmt_name: str,
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int,
) -> str | None:
    """Explicit prefill launches can process short tails. Decode still has a hard row limit."""
    spec = get_exact_wire_spec(fmt_name)
    if not gguf_exact_mma_sm_supported(sm_version):
        return f"unsupported sm_{sm_version}"
    if plan.copies != spec.default_p1_copies:
        return f"copies={plan.copies} != default {spec.default_p1_copies}"
    if plan.kind == "decode":
        if m > DENSE_DECODE_MAX_M:
            return f"decode requires m <= {DENSE_DECODE_MAX_M}, got {m}"
        if plan.mode not in (0, 2):
            return f"invalid decode mode={plan.mode}"
        valid_tn = (32, 64, 128, 256) if plan.mode == 0 else (32, 64, 128)
        if plan.tile_n not in valid_tn:
            return f"tile_n={plan.tile_n} invalid for decode mode={plan.mode}"
        if plan.mode == 0:
            if plan.kT not in VALID_MODE0_KTS:
                return f"kT={plan.kT} invalid for decode mode=0"
        elif plan.kT != 2:
            return f"kT={plan.kT} invalid for decode mode=2"
    elif plan.kind == "prefill":
        if plan.mode != 0:
            return f"invalid prefill mode={plan.mode}"
        reason = _prefill_tile_error(plan.tile_n, plan.kT, plan.copies)
        if reason is not None:
            return reason
    else:
        return f"invalid plan kind={plan.kind!r}"
    sched_err = dense_schedule_error(
        spec.name, plan.kind, plan.tile_n, plan.kT, plan.copies, plan.schedule
    )
    if sched_err is not None:
        return sched_err
    if wire_n <= 0 or wire_n % ROWS != 0:
        return f"wire_n={wire_n} must be a positive multiple of {ROWS}"
    if wire_n % plan.tile_n != 0:
        return f"wire_n={wire_n} not divisible by tile_n={plan.tile_n}"
    k_chunks = shape_k // CHUNK_K
    if not (1 <= plan.split_k <= k_chunks):
        return f"split_k={plan.split_k} out of [1, {k_chunks}]"
    grid_x = wire_n // plan.tile_n
    grid_z = max(1, (m + plan.kT - 1) // plan.kT)
    if grid_x <= 0 or plan.split_k > 65535 or grid_z > 65535:
        return f"CUDA grid ({grid_x}, {plan.split_k}, {grid_z}) out of hardware limits"
    if plan.split_k > 1:
        partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
        num_tiles = grid_x * grid_z
        if num_tiles > max_counters:
            return f"num_tiles={num_tiles} exceeds max_counters={max_counters}"
        need_floats = dense_split_partials_numel(num_tiles, plan.split_k, plan.tile_n, plan.kT)
        if need_floats > partials_floats:
            return f"split partials {need_floats} > capacity {partials_floats}"
    return None


class _RowTiledPlan(Protocol):
    kT: int  # rows per tile


_Plan = TypeVar("_Plan", bound=_RowTiledPlan)


def tuned_plan_serves(plan: _Plan, tuned_m: int, m: int, base_at: Callable[[int], _Plan]) -> bool:
    """Whether ``plan``, measured at ``tuned_m`` rows, also serves ``m <= tuned_m`` rows.

    Both calls must launch the same grid: the same heuristic plan (``base_at``), and the same number of row
    tiles in the heuristic and in the tuned plan. Then only the rows in the last tile differ."""
    if m == tuned_m:
        return True
    base = base_at(tuned_m)
    return base_at(m) == base and all(-(-m // p.kT) == -(-tuned_m // p.kT) for p in (base, plan))


def resolve_tuned_plan(
    store: TuningStore,
    key: str,
    m: int,
    sm_version: int,
    base_at: Callable[[int], _Plan],
    error_at: Callable[[_Plan, int], str | None],
) -> _Plan:
    """The plan of an exact_wire call of ``m`` rows: the heuristic ``base_at(m)`` with the tuned knobs of the
    smallest measured row count ``>= m``, if that measurement serves ``m`` (``tuned_plan_serves``) and
    ``error_at`` finds no legality error. ``key`` is the cell's key in ``store``."""
    base = base_at(m)
    if not store.has_exact_dense():
        return base
    tuned = store.next_exact_dense(sm_version, key, m)
    if tuned is None:
        return base
    tuned_m, knobs = tuned
    plan = dataclasses.replace(base, **knobs)
    if not tuned_plan_serves(plan, tuned_m, m, base_at):
        return base
    reason = error_at(plan, m)
    if reason is None:
        return plan
    if (key, tuned_m) not in _WARNED_BAD_EXACT_PLANS:
        _WARNED_BAD_EXACT_PLANS.add((key, tuned_m))
        logger.warning("ignoring illegal %s tuning entry for %s M=%d (%s); using heuristic",
                       key.partition("|")[0], key, tuned_m, reason)
    return base


def resolve_dense_exact_wire_plan(
    fmt_name: str,
    m: int,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
) -> DenseExactWirePlan:
    """The plan of an exact-BF16 dense ``exact_wire`` call: tuned (``resolve_tuned_plan``), else the
    heuristic ``plan_dense_exact_wire``.

    A layer in any prefill mode runs these kernels for its decode and its small prefill calls, so one
    tuning entry per shape serves all modes."""
    from ora_vllm.kernels.tune.store import get_store

    store = get_store(sm_version=sm_version, sm_count=sm_count)
    return _resolve_dense_plan(
        store, store.exact_dense_version(), fmt_name, m, wire_n, shape_k, sm_count, sm_version)


@functools.lru_cache(maxsize=4096)
def _resolve_dense_plan(
    store: TuningStore, _version: int, fmt_name: str, m: int, wire_n: int, shape_k: int, sm_count: int,
    sm_version: int,
) -> DenseExactWirePlan:
    """``resolve_dense_exact_wire_plan`` for one version of the bands in ``store``. Each eager launch asks."""
    from ora_vllm.kernels.tune.store import exact_dense_key

    return resolve_tuned_plan(
        store, exact_dense_key(fmt_name, wire_n, shape_k), m, sm_version,
        lambda rows: plan_dense_exact_wire(fmt_name, rows, wire_n, shape_k, sm_count, sm_version),
        lambda plan, rows: validate_dense_exact_wire_plan(
            plan, fmt_name=fmt_name, m=rows, wire_n=wire_n, shape_k=shape_k,
            sm_count=sm_count, sm_version=sm_version,
        ),
    )


@dataclasses.dataclass(kw_only=True)
class DenseExactWireDecodeKernel(_ExactWireKernelBase):
    """Format-agnostic dense exact_wire decode kernel (``dense_decode_kernel``)."""

    name: ClassVar[str] = "dense_decode_kernel"
    fmt_name: str
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    mode: int
    split_k: int
    copies: int

    def _carveout_percent(self) -> int | None:
        return Arch.for_sm(self.sm_version).policy.decode_carveout_for_mode(self.mode)

    def init_kernel(self) -> None:
        spec = get_exact_wire_spec(self.fmt_name)
        _require(
            gguf_exact_mma_sm_supported(self.sm_version),
            f"DenseExactWireDecodeKernel is unsupported on sm_{self.sm_version}",
        )
        _require(self.mode in (0, 2), f"mode must be 0 or 2, got {self.mode}")
        valid_tn = (32, 64, 128, 256) if self.mode == 0 else (32, 64, 128)
        _require(self.tile_n in valid_tn, f"tile_n={self.tile_n} invalid for mode={self.mode}")
        _require(
            self.shape_n > 0 and self.shape_n % ROWS == 0 and self.shape_n % self.tile_n == 0,
            f"bad dense decode shape_n={self.shape_n}, tile_n={self.tile_n}",
        )
        _require(self.shape_k > 0 and self.shape_k % CHUNK_K == 0, f"bad shape_k={self.shape_k}")
        _require(1 <= self.split_k <= self.shape_k // CHUNK_K, f"bad split_k={self.split_k}")
        if self.mode == 0:
            _require(self.kT in VALID_MODE0_KTS, f"Mode 0 kT must be in {VALID_MODE0_KTS}, got {self.kT}")
        else:
            _require(self.kT == 2, f"Mode 2 requires kT=2, got {self.kT}")
        eff_copies = _validate_copies(spec, self.copies)
        self.effective_copies = eff_copies
        self.dynamic_smem = table_smem_bytes(spec, eff_copies)
        warps = (self.tile_n // 32) if self.mode == 2 else (self.tile_n // 16)
        self.block_threads = warps * 32
        self.code = (
            f"{_csrc_include('dense_engine.cuh')}\n"
            f"{_csrc_include(spec.trait_header)}\n"
            f"{_trait_static_asserts(spec)}"
            "using sm120_unified::dense_decode_kernel;\n"
        )
        self.kernel_expr = (
            f"dense_decode_kernel<sm120_unified::{spec.cpp_trait}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, {self.mode}u, "
            f"{self.split_k}u, {eff_copies}u>"
        )
        self.prepare()


@dataclasses.dataclass(kw_only=True)
class DenseExactWirePrefillKernel(_ExactWireKernelBase):
    """Format-agnostic dense exact-BF16 prefill kernel with optional split-K
    (``dense_prefill_bf16_kernel``)."""

    name: ClassVar[str] = "dense_prefill_bf16_kernel"
    fmt_name: str
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    split_k: int = 1
    copies: int = 0
    schedule: int = DENSE_SCHEDULE_DEFAULT

    def init_kernel(self) -> None:
        spec = get_exact_wire_spec(self.fmt_name)
        _require(
            gguf_exact_mma_sm_supported(self.sm_version),
            f"DenseExactWirePrefillKernel is unsupported on sm_{self.sm_version}",
        )
        eff_copies = _validate_copies(spec, self.copies)
        reason = _prefill_tile_error(self.tile_n, self.kT, eff_copies)
        if reason is not None:
            raise ValueError(reason)
        sched_err = dense_schedule_error(
            spec.name, "prefill", self.tile_n, self.kT, eff_copies, self.schedule
        )
        if sched_err is not None:
            raise ValueError(sched_err)
        _require(
            self.shape_n > 0
            and self.shape_n % ROWS == 0
            and self.shape_n % self.tile_n == 0
            and self.shape_k > 0
            and self.shape_k % CHUNK_K == 0,
            f"bad prefill dims shape_n={self.shape_n}, shape_k={self.shape_k}, tile_n={self.tile_n}",
        )
        _require(1 <= self.split_k <= self.shape_k // CHUNK_K, f"bad split_k={self.split_k}")
        self.effective_copies = eff_copies
        self.dynamic_smem = (
            _DENSE_PREFILL_SHARED_SX_BYTES + table_smem_bytes(spec, eff_copies)
            if self.kT == _DENSE_PREFILL_SHARED_KT
            else table_smem_bytes(spec, eff_copies)
        )
        self.block_threads = 128 if self.tile_n == 64 else 256
        shares_half = "true" if spec.name in _PREFILL_QTR_SHARES_HALF_FORMATS else "false"
        shares_assert = (
            f"static_assert(sm120_unified::DensePrefillQtrSharesHalf<"
            f"sm120_unified::{spec.cpp_trait}>::value == {shares_half}, "
            f'"prefill_qtr_shares_half mismatch");\n'
        )
        if self.kT == _DENSE_PREFILL_SHARED_KT:
            self.name = "dense_prefill_bf16_shared_kernel"  # type: ignore[misc]
            self.code = (
                f"{_csrc_include('dense_engine.cuh')}\n"
                f"{_csrc_include(spec.trait_header)}\n"
                f"{_trait_static_asserts(spec)}"
                f"{shares_assert}"
                "using sm120_unified::dense_prefill_bf16_shared_kernel;\n"
            )
            self.kernel_expr = (
                f"dense_prefill_bf16_shared_kernel<sm120_unified::{spec.cpp_trait}, "
                f"{self.shape_n}u, {self.shape_k}u, {self.split_k}u, {eff_copies}u, "
                f"{self.schedule}u>"
            )
        else:
            py_min_blocks = dense_prefill_default_min_blocks(self.tile_n, self.kT)
            py_stage_qtrs = dense_prefill_default_stage_qtrs(
                spec.name, self.tile_n, self.kT, eff_copies
            )
            small_asserts = (
                f"static_assert(sm120_unified::dense_prefill_default_min_blocks<"
                f"{self.tile_n}u, {self.kT}u>() == {py_min_blocks}u, "
                f'"prefill_default_min_blocks mismatch");\n'
                f"static_assert(sm120_unified::dense_prefill_stage_qtrs<"
                f"sm120_unified::{spec.cpp_trait}, {self.tile_n}u, {self.kT}u, {eff_copies}u>() "
                f'== {py_stage_qtrs}u, "prefill_default_stage_qtrs mismatch");\n'
            )
            self.code = (
                f"{_csrc_include('dense_engine.cuh')}\n"
                f"{_csrc_include(spec.trait_header)}\n"
                f"{_trait_static_asserts(spec)}"
                f"{shares_assert}"
                f"{small_asserts}"
                "using sm120_unified::dense_prefill_bf16_kernel;\n"
            )
            self.kernel_expr = (
                f"dense_prefill_bf16_kernel<sm120_unified::{spec.cpp_trait}, "
                f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, "
                f"{self.split_k}u, {eff_copies}u, {self.schedule}u>"
            )
        self.prepare()


def dense_kernel_spec(
    fmt_name: str, wire_n: int, shape_k: int, plan: DenseExactWirePlan
) -> KernelSpec:
    """The decode or BF16 prefill kernel that runs ``plan`` on a ``(wire_n, shape_k)`` layer."""
    spec_name = get_exact_wire_spec(fmt_name).name
    sched_err = dense_schedule_error(
        spec_name, plan.kind, plan.tile_n, plan.kT, plan.copies, plan.schedule
    )
    _require(sched_err is None, f"illegal dense kernel schedule: {sched_err}")
    kwargs: dict[str, object] = {
        "fmt_name": spec_name,
        "shape_n": wire_n,
        "shape_k": shape_k,
        "tile_n": plan.tile_n,
        "kT": plan.kT,
        "split_k": plan.split_k,
        "copies": plan.copies,
    }
    if plan.kind == "decode":
        return DenseExactWireDecodeKernel, {**kwargs, "mode": plan.mode}
    return DenseExactWirePrefillKernel, {**kwargs, "schedule": plan.schedule}


def is_dense_kernel_input(x: torch.Tensor) -> bool:
    """Whether the exact_wire kernels can load ``x``: contiguous, and 16-byte aligned for their 128-bit
    vector loads."""
    return x.is_contiguous() and (x.numel() == 0 or (x.data_ptr() & 15) == 0)


def _check_dense_common(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    bias: torch.Tensor | None,
    y: torch.Tensor,
    *,
    spec: FormatWireSpec,
    valid_n: int,
    any_x_layout: bool = False,
) -> tuple[int, int, int, int, torch.device]:
    """Validate the operands. ``any_x_layout`` accepts a strided or unaligned ``x``, for an engine that
    does not load ``x`` with its own kernels."""
    if not (x.ndim == 2 and x.dtype == torch.bfloat16 and (any_x_layout or x.is_contiguous())):
        raise ValueError(f"x must be contiguous 2D bf16, got {tuple(x.shape)} {x.dtype}")
    if not (any_x_layout or x.numel() == 0 or (x.data_ptr() & 15) == 0):
        raise ValueError(
            f"x must be 16-byte aligned for 128-bit vector loads, got ptr={int(x.data_ptr()):#x}"
        )
    m, shape_k = x.shape
    if not (0 <= m <= _UINT32_MAX and shape_k > 0 and shape_k % CHUNK_K == 0):
        raise ValueError(
            f"shape_k={shape_k} must be a positive multiple of {CHUNK_K} and m={m} <= {_UINT32_MAX}"
        )
    if not (wire.ndim == 3 and wire.dtype == torch.int32 and wire.is_contiguous()):
        raise ValueError(f"wire must be contiguous 3D int32, got {tuple(wire.shape)} {wire.dtype}")
    if (wire.data_ptr() & 15) != 0:
        raise ValueError(
            f"wire must be 16-byte aligned for 128-bit vector loads, got ptr={int(wire.data_ptr()):#x}"
        )
    rb, kb, flat = wire.shape
    wire_n = rb * ROWS
    if not (rb > 0 and kb == shape_k // CHUNK_K and flat == spec.words * ROWS):
        raise ValueError(
            f"{spec.name}: wire shape {tuple(wire.shape)} != "
            f"({rb}, {shape_k // CHUNK_K}, {spec.words * ROWS})"
        )
    if spec.has_dscale:
        if not (
            dscale is not None
            and dscale.dtype == torch.float16
            and dscale.is_contiguous()
            and dscale.shape == (rb, kb, ROWS)
            and (dscale.data_ptr() & 15) == 0
        ):
            raise ValueError(
                f"{spec.name}: expected 16B-aligned contiguous fp16 dscale {(rb, kb, ROWS)}, "
                f"got {None if dscale is None else (tuple(dscale.shape), dscale.dtype)}"
            )
    elif dscale is not None:
        raise ValueError(f"{spec.name}: dscale must be None")
    if not (0 < valid_n <= wire_n and valid_n <= _UINT32_MAX):
        raise ValueError(f"bad valid_n={valid_n} for wire_n={wire_n}")
    if bias is not None:
        if not (
            bias.ndim == 1 and bias.dtype == torch.bfloat16 and bias.is_contiguous()
            and bias.shape[0] == valid_n
        ):
            raise ValueError(
                f"bias must be contiguous 1D bf16 ({valid_n},), got {tuple(bias.shape)} {bias.dtype}"
            )
    if not (
        y.ndim == 2 and y.dtype == torch.bfloat16
        and y.shape == (m, valid_n)
        and y.stride(1) == 1 and valid_n <= y.stride(0) <= _UINT32_MAX
    ):
        raise ValueError(
            f"y must be 2D bf16 ({m}, {valid_n}) with unit inner stride and "
            f"{valid_n} <= stride(0) <= {_UINT32_MAX}, "
            f"got shape={tuple(y.shape)} strides={tuple(y.stride())} dtype={y.dtype}"
        )
    y_stride = y.stride(0)
    dev = _require_same_cuda_device([
        ("x", x),
        ("wire", wire),
        ("dscale", dscale),
        ("bias", bias),
        ("y", y),
    ])
    return m, wire_n, shape_k, y_stride, dev


def _check_dense_aliases(
    inputs: list[tuple[str, torch.Tensor | None]],
    y: torch.Tensor,
    split_counters: torch.Tensor | None,
    split_ws: tuple[torch.Tensor, torch.Tensor] | None = None,
    **scratch: torch.Tensor | None,
) -> None:
    """Protect the entire caller counter buffer, including the tail beyond the active prefix."""
    mutables = [("y", y), *scratch.items()]
    if split_ws is not None:
        mutables.append(("split_partials", split_ws[0]))
        if split_counters is None:
            split_counters = split_ws[1]
    mutables.append(("split_counters", split_counters))
    _require_disjoint_buffers(mutables, inputs + mutables)


def _check_split_buffers(
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    num_tiles: int,
    split_k: int,
    tile_n: int,
    kT: int,
    device: torch.device,
) -> None:
    if split_k <= 1:
        return
    need_floats = dense_split_partials_numel(num_tiles, split_k, tile_n, kT)
    _require(
        split_partials is not None
        and split_partials.dtype == torch.float32
        and split_partials.is_contiguous()
        and split_partials.device == device
        and int(split_partials.numel()) >= need_floats,
        lambda: f"dense split_partials need >= {need_floats} contiguous fp32 on {device}",
    )
    _require(
        split_counters is not None
        and split_counters.dtype == torch.int32
        and split_counters.is_contiguous()
        and split_counters.device == device
        and int(split_counters.numel()) >= num_tiles,
        lambda: f"dense split_counters need >= {num_tiles} contiguous int32 on {device}",
    )


def dense_exact_wire_route(
    x: torch.Tensor,
    fmt_name: str,
    valid_n: int,
    *,
    prefill_mode: str = "bf16",
    out: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
) -> Route:
    """The route of ``launch_dense_exact_wire`` for ``x``: ``gguf_exact_route``, or the exact-BF16 kernel,
    with one warning, if the shape or the output layout rules out the temporary weight buffer."""
    fmt_name = get_exact_wire_spec(fmt_name).name
    if x.ndim == 2:
        m, shape_k = map(int, x.shape)
    else:
        shape_k = int(x.shape[-1]) if x.ndim > 0 else 0
        m = int(x.numel() // shape_k) if shape_k > 0 else 0
    if m <= DENSE_DECODE_MAX_M:
        return GGUF_EXACT_GEMV
    if not x.is_cuda:
        return GGUF_EXACT_PREFILL  # the operand checks of the launch reject the device
    route = gguf_exact_route(
        m, fmt_name, engine="mma", prefill_mode=prefill_mode, arch=Arch.of(x.device.index),
        shape_k=shape_k, allow_scratch=allow_scratch,
    )
    numerics = GGUF_EXACT_SCRATCH_NUMERICS.get(route)
    if numerics is None:
        return route
    from ora_vllm.kernels.exact_wire.dense_ws import dense_ws_fallback_reason

    reason = dense_ws_fallback_reason(numerics, valid_n, shape_k, out)
    if reason is None:
        return route
    warn_gguf_exact_scratch_fallback_once(reason, numerics)
    return GGUF_EXACT_PREFILL


def launch_dense_exact_wire(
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
    prefill_mode: str = "bf16",
    allow_scratch: bool | None = None,
) -> torch.Tensor:
    """Compute ``y = x @ W^T (+ bias)`` for any GGUF exact_wire format on SM80..SM121.

    Supports padded ``wire_n`` (``valid_n <= wire_n``), optional natural-order ``bias``, strided
    column-slice ``out`` (unit inner stride, ``stride(0) >= valid_n``), and optional persistent
    zero-at-rest ``split_counters`` (eliminating per-replay CUDA-graph ``counters.zero_()``
    memsets when launches sharing the buffer are serialized, e.g. on one stream).

    ``dense_exact_wire_route`` picks the engine from ``prefill_mode`` and ``allow_scratch``. A ``plan``
    names a kernel that decodes the wire itself, so a call with a plan never takes a temporary weight
    buffer. The routes through that buffer accept a strided or unaligned ``x``; the others need a
    contiguous, 16-byte-aligned ``x``.
    """
    validate_gguf_exact_prefill_mode(prefill_mode, engine="mma")
    spec = get_exact_wire_spec(fmt_name)
    _require(x.ndim == 2, lambda: f"x must be 2D, got {tuple(x.shape)}")
    wire_n = int(wire.shape[0]) * ROWS if wire.ndim == 3 else 0
    eff_valid_n = wire_n if valid_n == 0 else int(valid_n)
    route = dense_exact_wire_route(
        x, spec.name, eff_valid_n, prefill_mode=prefill_mode, out=out,
        allow_scratch=False if plan is not None else allow_scratch,
    )
    if route == GGUF_EXACT_PREFILL_I8:
        from ora_vllm.kernels.exact_wire.dense_i8 import launch_dense_i8_prefill

        return launch_dense_i8_prefill(
            x,
            wire,
            dscale,
            fmt_name=spec.name,
            valid_n=valid_n,
            bias=bias,
            out=out,
            workspace_slot=workspace_slot,
            split_counters=split_counters,
            plan=plan,
            pdl=pdl,
        )
    if route in GGUF_EXACT_SCRATCH_NUMERICS:
        from ora_vllm.kernels.exact_wire.dense_ws import launch_dense_ws_prefill

        return launch_dense_ws_prefill(
            x,
            wire,
            dscale,
            fmt_name=spec.name,
            mode=GGUF_EXACT_SCRATCH_NUMERICS[route],
            valid_n=valid_n,
            bias=bias,
            out=out,
            split_counters=split_counters,
            pdl=pdl,
        )
    m = int(x.shape[0])
    y = (
        torch.empty((m, eff_valid_n), dtype=x.dtype, device=x.device)
        if out is None
        else out
    )
    m, wire_n, shape_k, y_stride, dev = _check_dense_common(
        x, wire, dscale, bias, y, spec=spec, valid_n=eff_valid_n
    )
    _check_split_counters_arg(split_counters, dev)
    if plan is not None:
        sched_err = dense_schedule_error(
            spec.name, plan.kind, plan.tile_n, plan.kT, plan.copies, plan.schedule
        )
        _require(
            sched_err is None,
            f"illegal dense exact_wire plan for {spec.name} M={m}: {sched_err}",
        )
    if m == 0:
        return y

    dev_idx = dev.index
    arch = Arch.of(dev_idx)
    _require(
        gguf_exact_mma_sm_supported(arch.sm_version),
        f"dense exact_wire MMA is unsupported on sm_{arch.sm_version}",
    )
    if plan is None:
        plan = resolve_dense_exact_wire_plan(
            spec.name, m, wire_n, shape_k, arch.num_sms, arch.sm_version
        )
    else:
        reason = _validate_dense_launch_plan(
            plan,
            fmt_name=spec.name,
            m=m,
            wire_n=wire_n,
            shape_k=shape_k,
            sm_count=arch.num_sms,
            sm_version=arch.sm_version,
        )
        _require(reason is None, f"illegal dense exact_wire plan for {spec.name} M={m}: {reason}")

    grid_x = wire_n // plan.tile_n
    grid_z = (m + plan.kT - 1) // plan.kT
    num_tiles = grid_x * grid_z

    g_table = get_format_table(spec.name, dev) if spec.needs_table else None
    inputs = [
        ("x", x),
        ("wire", wire),
        ("dscale", dscale),
        ("table", g_table),
        ("bias", bias),
    ]
    split_partials: torch.Tensor | None = None
    eff_split_counters: torch.Tensor | None = None
    split_ws = None
    if plan.split_k > 1:
        need_partials = dense_split_partials_numel(num_tiles, plan.split_k, plan.tile_n, plan.kT)
        split_ws = dense_split_workspace(
            dev_idx,
            workspace_slot,
            partials_floats=need_partials,
            counters_ints=num_tiles,
            split_counters=split_counters,
        )
        split_partials, eff_split_counters = split_ws
        _check_split_buffers(
            split_partials, eff_split_counters,
            num_tiles=num_tiles, split_k=plan.split_k, tile_n=plan.tile_n, kT=plan.kT,
            device=dev,
        )
    _check_dense_aliases(inputs, y, split_counters, split_ws)

    grid = (grid_x, plan.split_k, grid_z)

    with torch.cuda.device(dev_idx):
        kernel = build_kernel(dense_kernel_spec(spec.name, wire_n, shape_k, plan))
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        func = kernel._ready_function(dev_idx)
        args = [
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(wire.data_ptr()),
            ctypes.c_void_p(dscale.data_ptr() if dscale is not None else 0),
            ctypes.c_void_p(g_table.data_ptr() if g_table is not None else 0),
            ctypes.c_void_p(bias.data_ptr() if bias is not None else 0),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_void_p(split_partials.data_ptr() if split_partials is not None else 0),
            ctypes.c_void_p(eff_split_counters.data_ptr() if eff_split_counters is not None else 0),
            ctypes.c_uint32(m),
            ctypes.c_uint32(eff_valid_n),
            ctypes.c_uint32(y_stride),
        ]
        launch_kernel(
            func,
            args,
            grid=grid,
            block=block,
            shared_bytes=int(kernel.dynamic_smem),
            pdl=bool(pdl),
            device_index=dev_idx,
        )
    return y
