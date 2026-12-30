"""Dense 11-rate EXL3 exact_wire kernels, wave-optimal split-K scheduler, and M-chunked launcher
(SM80..SM121 excluding SM10x/SM11x).

All 11 ora_vllm format specs EXL3 rates (27 specs; 8 served EXL3_WIRE_RATES via HummingWeightSchema) share one
resident native-bpw ``(shape_n // 128, shape_k // 256, 512 * k2)`` int32 wire across both decode
and FP16-MMA prefill, using bounded adaptive ``<= 32 MiB`` M-chunked ``xh`` scratch during fused
prefill (``16 MiB`` soft target), shared CUDA-graph-safe right-sized split-K buffers from
:mod:`ora_vllm.kernels.exact_wire.dense`, and optional bounded temporary FP16 panel scratch
(:mod:`ora_vllm.kernels.exact_wire.dense_exl3_ws`) at large ``M``.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
from typing import TYPE_CHECKING, ClassVar, Literal

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.dense import (
    _DENSE_PREFILL_LONE_CTA_PENALTY,
    DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD,
    _check_dense_aliases,
    _check_split_counters_arg,
    _choose_prefill_wave_split_k_with_cost,
    _prefill_wave_cost,
    dense_split_workspace,
    dense_split_workspace_capacity,
    resolve_tuned_plan,
)
from ora_vllm.kernels.exact_wire.exl3_kernels import (
    MAX_EXL3_SPLIT_K,
    VALID_EXL3_PREFILL_KTS,
    CExl3ActAux,
    CExl3OutAux,
    _exl3_trait_static_asserts,
    exl3_had128_in_kernel_spec,
)
from ora_vllm.kernels.exact_wire.kernels import (
    KernelSpec,
    _act_cpp_and_tag,
    _act_dtype_from_tag,
    _check_grid_block,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
    _require_same_cuda_device,
    build_kernel,
)
from ora_vllm.kernels.formats.exl3 import CHUNK_K, ROWS, Exl3WireSpec, resolve_exl3_spec
from ora_vllm.kernels.jit import launch_kernel
from ora_vllm.kernels.ops.routes import (
    EXL3_EXACT_MMA_DECODE_MAX_M,
    EXL3_EXACT_XH_BUDGET_BYTES,
    exact_wire_mma_sm_supported,
)

if TYPE_CHECKING:
    from ora_vllm.kernels.tune.store import TuningStore

DENSE_EXL3_DECODE_MAX_M = EXL3_EXACT_MMA_DECODE_MAX_M  # 8
DENSE_EXL3_DECODE_KT = 8
DENSE_EXL3_TILE_N = 128
# Adaptive bounded fp16 xh scratch during fused prefill: soft target 16 MiB, hard cap 32 MiB.
DENSE_EXL3_XH_BUDGET_BYTES = EXL3_EXACT_XH_BUDGET_BYTES
DENSE_EXL3_XH_SOFT_BUDGET_BYTES = EXL3_EXACT_XH_BUDGET_BYTES
DENSE_EXL3_XH_MAX_BUDGET_BYTES = 32 * 1024 * 1024
# kT=16 tiles are HBM-bound on weight reads, so an unfilled co-resident SM slot loses more
# memory-level parallelism than compute-bound kT >= 32 tiles (calibrated on sm_120).
_DENSE_EXL3_KT16_LONE_PENALTY = 0.45
_UINT32_MAX = 0xFFFFFFFF


def dense_exl3_chunk_m(
    shape_k: int, *, budget_bytes: int = DENSE_EXL3_XH_MAX_BUDGET_BYTES
) -> int:
    """Largest chunk row count (preferring multiples of 64, falling back to multiples of 16 for
    extreme K) keeping fp16 ``xh`` within ``budget_bytes`` (default 32 MiB hard cap)."""
    _require(
        shape_k > 0 and shape_k % CHUNK_K == 0,
        f"EXL3 shape_k={shape_k} must be a positive multiple of {CHUNK_K}",
    )
    max_rows = budget_bytes // (shape_k * 2)
    if max_rows >= 64:
        return (max_rows // 64) * 64
    if max_rows >= 16:
        return (max_rows // 16) * 16
    raise ValueError(
        f"EXL3 shape_k={shape_k} exceeds the {budget_bytes >> 20} MiB xh scratch budget even at "
        f"16 rows ({16 * shape_k * 2} bytes > {budget_bytes})"
    )


def dense_exl3_split_partials_numel(
    kind: Literal["decode", "prefill"],
    split_k: int,
    num_tiles: int,
    kT: int,
    *,
    direct: bool = False,
) -> int:
    """Exact fp32 element count required in ``split_partials`` for a dense EXL3 launch.

    Shared single source of truth between :func:`plan_dense_exl3_exact_wire`, allocation, and
    :func:`_check_exl3_split_buffers`:
    - ``decode`` with ``direct=True`` (M=1): ``num_tiles * (split_k * 128 + align4(split_k))``
      (tight 1-token partials + 16B-aligned deferred scale tail; 8x smaller than ``kT=8``)
    - ``decode`` with ``direct=False`` (M=2..8): ``num_tiles * split_k * kT * 129``
    - ``prefill``: ``num_tiles * split_k * kT * 128`` (row-wide ``xh_pow2``, no scale tail)
    """
    _require(kind in ("decode", "prefill"), f"bad EXL3 plan kind={kind!r}")
    _require(not (kind == "prefill" and direct), "prefill plan cannot set direct=True")
    _require(split_k >= 1 and num_tiles >= 0 and kT > 0 and kT % 8 == 0,
             f"bad split_partials dims kind={kind} sk={split_k} tiles={num_tiles} kT={kT}")
    if kind == "decode" and direct:
        scale_stride = (split_k + 3) & ~3
        return num_tiles * (split_k * DENSE_EXL3_TILE_N + scale_stride)
    per_tok = (DENSE_EXL3_TILE_N + 1) if kind == "decode" else DENSE_EXL3_TILE_N
    return num_tiles * split_k * kT * per_tok


def choose_wave_split_k(
    base_ctas: int,
    k_chunks: int,
    wave_slots: int,
    max_sk: int,
    *,
    hi_sk_threshold: int = 0,
    hi_sk_wave_slots: int = 0,
) -> int:
    """Choose ``sk in [1, min(k_chunks, max_sk)]`` minimizing wave-quantized work
    ``ceil(base_ctas * sk / slots(sk)) * ceil(k_chunks / sk)``, breaking ties by smallest ``sk``.

    Prevents both under-occupancy and small wave-2 tails (e.g., 384 CTAs on 376 slots) while
    strictly preserving 256-K chunk pairing (``sk <= k_chunks``). When ``hi_sk_threshold > 0``,
    ``sk > hi_sk_threshold`` uses ``hi_sk_wave_slots`` to mirror launch-bound occupancy changes.
    """
    cap = min(int(k_chunks), int(max_sk))
    if base_ctas <= 0 or cap <= 1 or wave_slots <= 0:
        return 1
    best_sk = 1
    best_cost = ((base_ctas + wave_slots - 1) // wave_slots) * k_chunks
    for sk in range(2, cap + 1):
        slots = (
            hi_sk_wave_slots
            if (hi_sk_threshold > 0 and sk > hi_sk_threshold and hi_sk_wave_slots > 0)
            else wave_slots
        )
        waves = (base_ctas * sk + slots - 1) // slots
        chunks_per_cta = (k_chunks + sk - 1) // sk
        cost = waves * chunks_per_cta
        if cost < best_cost:
            best_cost = cost
            best_sk = sk
    return best_sk


@dataclasses.dataclass(frozen=True)
class DenseExl3Plan:
    kind: Literal["decode", "prefill"]
    direct: bool
    kT: int
    split_k: int


def _plan_dense_exl3_prefill_with_cost(
    spec: Exl3WireSpec,
    m_eff: int,
    shape_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int,
) -> tuple[DenseExl3Plan, float]:
    """Plan one prefill chunk ``m_eff > DENSE_EXL3_DECODE_MAX_M`` and return ``(plan, cost)``."""
    k_chunks = shape_k // CHUNK_K
    partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
    grid_x = shape_n // DENSE_EXL3_TILE_N
    if m_eff <= 16:
        kT = 16
    elif m_eff <= 32:
        kT = 32
    else:
        kT = 64
        if m_eff <= 128 and grid_x * ((m_eff + 63) // 64) * 4 < sm_count:
            kT = 32
    m_tiles = (m_eff + kT - 1) // kT
    num_tiles = grid_x * m_tiles
    # Modeled residency anchored to measured ptxas regs/SMEM of dense_prefill_exl3_kernel:
    #   kT=16 uses <=80 regs (3 CTAs/SM on SM120+ for words <= 32 except k2=7 / K3.5 at 92 regs);
    #   kT=32/64 use 93..118 regs (2 CTAs/SM when area <= min_blocks_area and words <= 48).
    min_blocks_area = 1024 if sm_version >= 120 else 512
    if kT == 16 and sm_version >= 120 and spec.words <= 32 and spec.k2 != 7:
        ctas_per_sm = 3
    elif (16 * kT) <= min_blocks_area and (spec.words <= 48 or kT <= 16):
        ctas_per_sm = 2
    else:
        ctas_per_sm = 1
    unit_p = dense_exl3_split_partials_numel("prefill", 1, num_tiles, kT)
    lone_pen = _DENSE_EXL3_KT16_LONE_PENALTY if kT == 16 else _DENSE_PREFILL_LONE_CTA_PENALTY
    max_prefill_sk = max(1, min(MAX_EXL3_SPLIT_K, k_chunks // 2))
    sk, cost = _choose_prefill_wave_split_k_with_cost(
        num_tiles,
        k_chunks,
        sm_count,
        DENSE_EXL3_TILE_N,
        kT,
        occ=ctas_per_sm,
        partials_floats=partials_floats,
        max_counters=max_counters,
        unit_partials=unit_p,
        serial_reduce_overhead=DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD,
        lone_penalty=lone_pen,
        max_split_k=max_prefill_sk,
    )
    return DenseExl3Plan(kind="prefill", direct=False, kT=kT, split_k=sk), cost


@functools.lru_cache(maxsize=4096)
def dense_exl3_wave_chunk_m(
    fmt_name: str,
    m: int,
    shape_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
) -> int:
    """Adaptive wave-aware row chunk ``<= dense_exl3_chunk_m(shape_k)`` (<= 32 MiB hard cap,
    16 MiB soft target) minimizing total split-K-aware prefill wave cost across chunks."""
    spec = resolve_exl3_spec(fmt_name)
    if m <= DENSE_EXL3_DECODE_MAX_M:
        return int(m)
    max_cm = dense_exl3_chunk_m(shape_k)
    if m <= 64 or max_cm < 128 or sm_count <= 0:
        return min(int(m), max_cm)
    soft_cm = (
        dense_exl3_chunk_m(shape_k, budget_bytes=DENSE_EXL3_XH_SOFT_BUDGET_BYTES)
        if 16 * shape_k * 2 <= DENSE_EXL3_XH_SOFT_BUDGET_BYTES
        else 0
    )
    k_chunks = shape_k // CHUNK_K
    grid_x = shape_n // DENSE_EXL3_TILE_N
    candidates: list[int] = [int(m)] if m <= max_cm else []
    hi_step = (min(int(m) - 1, max_cm) // 64) * 64
    candidates.extend(range(hi_step, 0, -64))
    best_cm = candidates[0]
    best_cost = float("inf")
    for cm in candidates:
        n_full, rem = divmod(int(m), cm)
        _, full_cost = _plan_dense_exl3_prefill_with_cost(
            spec, cm, shape_n, shape_k, sm_count, sm_version
        )
        total = n_full * full_cost
        if rem > 0:
            if rem <= DENSE_EXL3_DECODE_MAX_M:
                dplan = plan_dense_exl3_exact_wire(
                    spec.name, rem, shape_n, shape_k, sm_count, sm_version
                )
                d_occ = 3 if spec.words <= 32 else 2
                rem_cost = _prefill_wave_cost(
                    grid_x,
                    dplan.split_k,
                    sm_count,
                    k_chunks,
                    DENSE_EXL3_TILE_N,
                    DENSE_EXL3_DECODE_KT,
                    d_occ,
                    1.0,
                    serial_reduce_overhead=DENSE_PREFILL_SERIAL_REDUCE_OVERHEAD,
                )
            else:
                _, rem_cost = _plan_dense_exl3_prefill_with_cost(
                    spec, rem, shape_n, shape_k, sm_count, sm_version
                )
            total += rem_cost
        n_chunks = n_full + (1 if rem > 0 else 0)
        # Charge each extra chunk launch/barrier and break ties toward <= 16 MiB soft cap.
        total += 0.08 * float(k_chunks) * float(n_chunks - 1)
        if cm > soft_cm:
            total += 0.005 * float(k_chunks)
        if total < best_cost:
            best_cost = total
            best_cm = cm
    return best_cm


@functools.lru_cache(maxsize=4096)
def plan_dense_exl3_exact_wire(
    fmt_name: str,
    m: int,
    shape_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
) -> DenseExl3Plan:
    """Select dense EXL3 exact_wire kernel, tile height ``kT``, and wave-optimal fixed-workspace
    ``split_k`` for ``(m, shape_n, shape_k)``."""
    spec = resolve_exl3_spec(fmt_name)
    _require(
        exact_wire_mma_sm_supported(sm_version),
        f"dense EXL3 exact_wire MMA is unsupported on sm_{sm_version}",
    )
    _require(
        m >= 0 and shape_n > 0 and shape_n % ROWS == 0 and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"bad dense EXL3 plan dims m={m}, shape_n={shape_n}, shape_k={shape_k}",
    )
    _require(sm_count > 0, f"bad sm_count={sm_count}")

    k_chunks = shape_k // CHUNK_K
    partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
    grid_x = shape_n // DENSE_EXL3_TILE_N

    def _fit_decode_wave_sk(
        num_tiles: int,
        kT: int,
        wave_slots: int,
        *,
        direct: bool = False,
        hi_sk_threshold: int = 0,
        hi_sk_wave_slots: int = 0,
    ) -> int:
        if num_tiles <= 0 or num_tiles > max_counters:
            return 1
        unit_floats = dense_exl3_split_partials_numel("decode", 1, num_tiles, kT, direct=direct)
        buf_cap = partials_floats // unit_floats
        if buf_cap <= 1:
            return 1
        return choose_wave_split_k(
            num_tiles,
            k_chunks,
            wave_slots,
            min(MAX_EXL3_SPLIT_K, buf_cap),
            hi_sk_threshold=hi_sk_threshold,
            hi_sk_wave_slots=hi_sk_wave_slots,
        )

    if m <= DENSE_EXL3_DECODE_MAX_M:
        direct = m == 1
        kT = DENSE_EXL3_DECODE_KT
        # Match dense_decode_exl3_kernel __launch_bounds__:
        #   3 CTAs/SM for K1..K4 and half-rates (words <= 32);
        #   2 CTAs/SM for K5..K8 direct and K5..K8 inline sk <= 4;
        #   1 CTA/SM for K5..K8 inline sk > 4.
        ctas_per_sm = 3 if spec.words <= 32 else 2
        wave_slots = ctas_per_sm * sm_count
        hi_thr = 4 if (spec.words > 32 and not direct) else 0
        hi_slots = sm_count if hi_thr else 0
        sk = (
            1
            if m == 0
            else _fit_decode_wave_sk(
                grid_x,
                kT,
                wave_slots,
                direct=direct,
                hi_sk_threshold=hi_thr,
                hi_sk_wave_slots=hi_slots,
            )
        )
        return DenseExl3Plan(kind="decode", direct=direct, kT=kT, split_k=sk)

    m_eff = min(m, dense_exl3_chunk_m(shape_k))
    plan, _ = _plan_dense_exl3_prefill_with_cost(
        spec, m_eff, shape_n, shape_k, sm_count, sm_version
    )
    return plan


@dataclasses.dataclass(kw_only=True)
class DenseExactWireExl3DecodeKernel(_ExactWireKernelBase):
    """Format-agnostic dense EXL3 decode kernel (``dense_decode_exl3_kernel``)."""

    name: ClassVar[str] = "dense_decode_exl3_kernel"
    fmt_name: str
    act_dtype: str = "bf16"
    shape_n: int
    shape_k: int
    split_k: int = 1
    direct: bool = True

    def init_kernel(self) -> None:
        spec = resolve_exl3_spec(self.fmt_name)
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            exact_wire_mma_sm_supported(self.sm_version),
            f"DenseExactWireExl3DecodeKernel is unsupported on sm_{self.sm_version}",
        )
        _require(
            self.shape_n > 0
            and self.shape_n % ROWS == 0
            and self.shape_k > 0
            and self.shape_k % CHUNK_K == 0,
            f"EXL3 dense decode requires N%{ROWS}==0 and K%{CHUNK_K}==0, "
            f"got ({self.shape_n}, {self.shape_k})",
        )
        max_sk = min(MAX_EXL3_SPLIT_K, self.shape_k // CHUNK_K)
        _require(
            1 <= self.split_k <= max_sk,
            f"EXL3 dense decode split_k={self.split_k} out of [1, {max_sk}]",
        )
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('dense_exl3_engine.cuh')}\n"
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{_exl3_trait_static_asserts(spec)}"
            "using sm120_unified::dense_decode_exl3_kernel;\n"
        )
        self.kernel_expr = (
            f"dense_decode_exl3_kernel<sm120_unified::{spec.cpp_trait}, {cpp_act}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.split_k}u, "
            f"{'true' if self.direct else 'false'}>"
        )
        self.prepare()


@dataclasses.dataclass(kw_only=True)
class DenseExactWireExl3PrefillKernel(_ExactWireKernelBase):
    """Format-agnostic dense EXL3 FP16-MMA prefill kernel (``dense_prefill_exl3_kernel``)."""

    name: ClassVar[str] = "dense_prefill_exl3_kernel"
    fmt_name: str
    act_dtype: str = "bf16"
    shape_n: int
    shape_k: int
    kT: int = 64
    split_k: int = 1

    def init_kernel(self) -> None:
        spec = resolve_exl3_spec(self.fmt_name)
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            exact_wire_mma_sm_supported(self.sm_version),
            f"DenseExactWireExl3PrefillKernel is unsupported on sm_{self.sm_version}",
        )
        _require(
            self.shape_n > 0
            and self.shape_n % ROWS == 0
            and self.shape_k > 0
            and self.shape_k % CHUNK_K == 0,
            f"EXL3 dense prefill requires N%{ROWS}==0 and K%{CHUNK_K}==0, "
            f"got ({self.shape_n}, {self.shape_k})",
        )
        _require(
            self.kT in VALID_EXL3_PREFILL_KTS,
            f"EXL3 dense prefill kT must be in {VALID_EXL3_PREFILL_KTS}, got {self.kT}",
        )
        max_sk = self.shape_k // CHUNK_K
        _require(
            1 <= self.split_k <= max_sk,
            f"EXL3 dense prefill split_k={self.split_k} out of [1, {max_sk}]",
        )
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('dense_exl3_engine.cuh')}\n"
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{_exl3_trait_static_asserts(spec)}"
            "using sm120_unified::dense_prefill_exl3_kernel;\n"
        )
        self.kernel_expr = (
            f"dense_prefill_exl3_kernel<sm120_unified::{spec.cpp_trait}, {cpp_act}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.kT}u, {self.split_k}u>"
        )
        self.prepare()


def dense_exl3_kernel_spec(
    fmt_name: str, act_tag: str, shape_n: int, shape_k: int, plan: DenseExl3Plan
) -> KernelSpec:
    """The decode or FP16-MMA prefill kernel that runs ``plan`` on a ``(shape_n, shape_k)`` layer."""
    kwargs: dict[str, object] = {
        "fmt_name": resolve_exl3_spec(fmt_name).name,
        "act_dtype": act_tag,
        "shape_n": shape_n,
        "shape_k": shape_k,
        "split_k": plan.split_k,
    }
    if plan.kind == "decode":
        return DenseExactWireExl3DecodeKernel, {**kwargs, "direct": plan.direct}
    return DenseExactWireExl3PrefillKernel, {**kwargs, "kT": plan.kT}


def dense_exl3_had_kernel_spec(act_tag: str, shape_k: int) -> KernelSpec:
    """The prefill input Hadamard: one cubin per ``(act_tag, shape_k)``, since ``kT`` is unused when
    ``grouped=False``."""
    _, act_dtype = _act_dtype_from_tag(act_tag)
    return exl3_had128_in_kernel_spec(
        act_dtype, shape_k=shape_k, kT=16, act_mul=False, grouped=False, per_chunk=False
    )


def _check_dense_exl3_common(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    bias: torch.Tensor | None,
    y: torch.Tensor,
    *,
    spec: Exl3WireSpec,
    allow_strided_x: bool = False,
) -> tuple[int, int, int, int, str, torch.device]:
    _require(
        x.ndim == 2
        and x.dtype in (torch.float16, torch.bfloat16)
        and (allow_strided_x or x.is_contiguous()),
        lambda: f"x must be {'2D' if allow_strided_x else 'contiguous 2D'} fp16/bf16, "
        f"got {tuple(x.shape)} {x.dtype}",
    )
    _, act_tag = _act_cpp_and_tag(x.dtype)
    if not allow_strided_x:
        _require(
            x.numel() == 0 or (int(x.data_ptr()) & 15) == 0,
            lambda: f"x must be 16-byte aligned for 128-bit loads, got ptr={int(x.data_ptr()):#x}",
        )
    m, shape_k = map(int, x.shape)
    _require(
        0 <= m <= _UINT32_MAX and shape_k > 0 and shape_k % CHUNK_K == 0,
        f"shape_k={shape_k} must be a positive multiple of {CHUNK_K} and m={m} <= {_UINT32_MAX}",
    )
    _require(
        wire.ndim == 3 and wire.dtype == torch.int32 and wire.is_contiguous(),
        lambda: f"wire must be contiguous 3D int32, got {tuple(wire.shape)} {wire.dtype}",
    )
    _require(
        (int(wire.data_ptr()) & 15) == 0,
        lambda: f"wire must be 16-byte aligned, got ptr={int(wire.data_ptr()):#x}",
    )
    rb, kb, flat = map(int, wire.shape)
    shape_n = rb * ROWS
    _require(
        rb > 0 and kb == shape_k // CHUNK_K and flat == spec.words * ROWS,
        lambda: f"{spec.name}: wire shape {tuple(wire.shape)} != "
        f"({rb}, {shape_k // CHUNK_K}, {spec.words * ROWS})",
    )
    if su is not None:
        _require(
            su.ndim == 1 and su.dtype == torch.float16 and su.is_contiguous()
            and int(su.shape[0]) == shape_k and (int(su.data_ptr()) & 15) == 0,
            lambda: f"{spec.name}: su must be 16B-aligned contiguous 1D fp16 ({shape_k},), "
            f"got {tuple(su.shape)} {su.dtype} ptr={int(su.data_ptr()):#x}",
        )
    if sv is not None:
        _require(
            sv.ndim == 1 and sv.dtype == torch.float16 and sv.is_contiguous()
            and int(sv.shape[0]) == shape_n and (int(sv.data_ptr()) & 15) == 0,
            lambda: f"{spec.name}: sv must be 16B-aligned contiguous 1D fp16 ({shape_n},), "
            f"got {tuple(sv.shape)} {sv.dtype} ptr={int(sv.data_ptr()):#x}",
        )
    if bias is not None:
        _require(
            bias.ndim == 1 and bias.dtype == x.dtype and bias.is_contiguous()
            and int(bias.shape[0]) == shape_n and (int(bias.data_ptr()) & 7) == 0,
            lambda: f"bias must be 8B-aligned contiguous 1D {x.dtype} ({shape_n},), "
            f"got {tuple(bias.shape)} {bias.dtype} ptr={int(bias.data_ptr()):#x}",
        )
    _require(
        y.ndim == 2 and y.dtype == x.dtype
        and int(y.shape[0]) == m and int(y.shape[1]) == shape_n
        and int(y.stride(1)) == 1
        and shape_n <= int(y.stride(0)) <= _UINT32_MAX
        and (int(y.stride(0)) & 3) == 0
        and (y.numel() == 0 or (int(y.data_ptr()) & 7) == 0),
        lambda: f"y must be 8B-aligned 2D {x.dtype} ({m}, {shape_n}) with unit inner stride and "
        f"4-element-aligned stride(0) in [{shape_n}, {_UINT32_MAX}], "
        f"got shape={tuple(y.shape)} strides={tuple(y.stride())} dtype={y.dtype} ptr={int(y.data_ptr()):#x}",
    )
    dev = _require_same_cuda_device([
        ("x", x), ("wire", wire), ("su", su), ("sv", sv), ("bias", bias), ("y", y),
    ])
    return m, shape_n, shape_k, int(y.stride(0)), act_tag, dev


def _validate_plan_for_launch(
    plan: DenseExl3Plan,
    m: int,
    shape_n: int,
    shape_k: int,
) -> tuple[int, int, int]:
    """Validate ``plan`` against the actual launch dimensions ``(m, shape_n, shape_k)`` and
    return ``(grid_x, grid_z, num_tiles)``."""
    _require(plan.kind in ("decode", "prefill"), f"bad DenseExl3Plan.kind={plan.kind!r}")
    grid_x = shape_n // DENSE_EXL3_TILE_N
    if plan.kind == "decode":
        _require(
            plan.kT == DENSE_EXL3_DECODE_KT,
            f"EXL3 dense decode requires kT={DENSE_EXL3_DECODE_KT}, got {plan.kT}",
        )
        if plan.direct:
            _require(
                m == 1,
                f"EXL3 dense decode direct=True supports m==1 only, got m={m}",
            )
            grid_z = 1
        else:
            grid_z = (m + plan.kT - 1) // plan.kT
        max_sk = min(MAX_EXL3_SPLIT_K, shape_k // CHUNK_K)
        _require(
            1 <= plan.split_k <= max_sk,
            f"EXL3 dense decode split_k={plan.split_k} out of [1, {max_sk}]",
        )
    else:
        _require(not plan.direct, "EXL3 dense prefill requires direct=False")
        _require(
            plan.kT in VALID_EXL3_PREFILL_KTS,
            f"EXL3 dense prefill kT must be in {VALID_EXL3_PREFILL_KTS}, got {plan.kT}",
        )
        grid_z = (m + plan.kT - 1) // plan.kT
        max_sk = shape_k // CHUNK_K
        _require(
            1 <= plan.split_k <= max_sk,
            f"EXL3 dense prefill split_k={plan.split_k} out of [1, {max_sk}]",
        )
    return grid_x, grid_z, grid_x * grid_z


def validate_dense_exl3_plan(
    plan: DenseExl3Plan,
    *,
    m: int,
    shape_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int,
) -> str | None:
    """Why ``plan`` cannot serve one chunk of ``m`` rows, or None: the kernel family that serving picks for
    ``m``, the launch limits and the split-K workspace."""
    if not exact_wire_mma_sm_supported(sm_version):
        return f"unsupported sm_{sm_version}"
    kind = "decode" if m <= DENSE_EXL3_DECODE_MAX_M else "prefill"
    if (plan.kind, plan.direct) != (kind, m == 1):
        return f"kind={plan.kind!r} direct={plan.direct} does not match {kind!r} at m={m}"
    if kind == "prefill" and m > dense_exl3_chunk_m(shape_k):
        return f"m={m} exceeds one chunk of {dense_exl3_chunk_m(shape_k)} rows"
    try:
        _, _, num_tiles = _validate_plan_for_launch(plan, m, shape_n, shape_k)
    except ValueError as exc:
        return str(exc)
    if plan.split_k > 1:
        partials_floats, max_counters = dense_split_workspace_capacity(sm_count)
        need = dense_exl3_split_partials_numel(
            plan.kind, plan.split_k, num_tiles, plan.kT, direct=plan.direct)
        if num_tiles > max_counters or need > partials_floats:
            return (f"split workspace ({need} floats, {num_tiles} counters) exceeds "
                    f"({partials_floats}, {max_counters})")
    return None


def resolve_dense_exl3_plan(
    fmt_name: str,
    act_dtype: torch.dtype,
    m: int,
    shape_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int = 120,
) -> DenseExl3Plan:
    """The plan of one chunk of ``m`` rows of a dense EXL3 call: tuned (``resolve_tuned_plan``), else the
    heuristic ``plan_dense_exl3_exact_wire``."""
    from ora_vllm.kernels.tune.store import get_store

    store = get_store(sm_version=sm_version, sm_count=sm_count)
    return _resolve_dense_exl3_plan(
        store, store.exact_dense_version(), fmt_name, act_dtype, m, shape_n, shape_k, sm_count, sm_version)


@functools.lru_cache(maxsize=4096)
def _resolve_dense_exl3_plan(
    store: TuningStore, _version: int, fmt_name: str, act_dtype: torch.dtype, m: int, shape_n: int,
    shape_k: int, sm_count: int, sm_version: int,
) -> DenseExl3Plan:
    """``resolve_dense_exl3_plan`` for one version of the bands in ``store``. Each eager launch asks."""
    from ora_vllm.kernels.tune.store import exact_exl3_key

    return resolve_tuned_plan(
        store, exact_exl3_key(fmt_name, shape_n, shape_k, act_dtype), m, sm_version,
        lambda rows: plan_dense_exl3_exact_wire(fmt_name, rows, shape_n, shape_k, sm_count, sm_version),
        lambda plan, rows: validate_dense_exl3_plan(
            plan, m=rows, shape_n=shape_n, shape_k=shape_k, sm_count=sm_count, sm_version=sm_version,
        ),
    )


def _check_exl3_split_buffers(
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    kind: Literal["decode", "prefill"],
    num_tiles: int,
    split_k: int,
    kT: int,
    direct: bool = False,
    device: torch.device,
) -> None:
    if split_k <= 1:
        return
    need_floats = dense_exl3_split_partials_numel(kind, split_k, num_tiles, kT, direct=direct)
    _require(
        split_partials is not None
        and split_partials.dtype == torch.float32
        and split_partials.is_contiguous()
        and split_partials.device == device
        and int(split_partials.numel()) >= need_floats,
        lambda: f"dense EXL3 {kind} split_partials need >= {need_floats} contiguous fp32 on {device} "
        f"(got {0 if split_partials is None else int(split_partials.numel())})",
    )
    _require(
        split_counters is not None
        and split_counters.dtype == torch.int32
        and split_counters.is_contiguous()
        and split_counters.device == device
        and int(split_counters.numel()) >= num_tiles,
        lambda: f"dense EXL3 {kind} split_counters need >= {num_tiles} contiguous int32 on {device} "
        f"(got {0 if split_counters is None else int(split_counters.numel())})",
    )


def launch_dense_exl3_exact_wire(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    *,
    fmt_name: str,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    workspace_slot: int = 0,
    split_counters: torch.Tensor | None = None,
    plan: DenseExl3Plan | None = None,
    pdl: bool = True,
    prefill_mode: str = "fp32_accum",
    allow_scratch: bool | None = None,
) -> torch.Tensor:
    """Compute ``y = sv * H_128(hatW @ H_128(x * su)) (+ bias)`` for any of the 11 EXL3 exact_wire
    rates (27 specs) on SM80..SM121 (excluding SM10x/SM11x).

    When ``su`` or ``sv`` is ``None``, the corresponding Hadamard transform is skipped (not just
    its diagonal scale); all served EXL3 checkpoints pass non-``None`` 1D float16 ``su`` and
    ``sv``. Supports FP16 and BF16 activations (for Rademacher ``su`` in ``{-1, +1}``, finite and
    range-safe for non-zero ``|x|`` in ``[2^-120, 2^126]``; FP16 activation staging shares one
    guard exponent per 256-K chunk in decode and across the full row in prefill, so with arbitrary
    non-Rademacher ``su``—such as ``su == 0`` masking a ``> 1e33`` entry—preserving tiny survivors
    requires ``max(|x|) <= 1e33``, ``max(|x|) * max(|su|) <= 1e35``, and surviving transformed
    entries within ~24 binary orders of their shared 256-K chunk max in decode or row max in
    prefill), optional 8B-aligned ``bias`` matching ``x.dtype``, 8B-aligned strided column-slice
    ``out`` (unit inner stride, ``stride(0) % 4 == 0``), bounded M-chunked ``xh`` scratch during
    fused prefill (adaptive ``<= 32 MiB`` hard cap, ``16 MiB`` soft target), exact-precision
    temporary FP16 panel scratch (``<= 64 MiB`` weight panel + ``<= 96 MiB`` activation/output
    scratch) at large ``M`` when ``allow_scratch`` is enabled and ``plan is None``, and optional
    persistent zero-at-rest ``split_counters`` (launches sharing the same counter buffer must be
    serialized, e.g. ordered on one stream; pass ``split_counters=None`` for independent per-graph
    counters).
    """
    from ora_vllm.kernels.ops.routes import (
        EXL3_EXACT_PREFILL_F16ACC,
        EXL3_EXACT_SCRATCH_FP16,
        exl3_exact_route,
        validate_exl3_exact_prefill_mode,
    )

    validate_exl3_exact_prefill_mode(prefill_mode)
    spec = resolve_exl3_spec(fmt_name)
    _require(x.ndim == 2, lambda: f"x must be 2D, got {tuple(x.shape)}")
    m_in = int(x.shape[0])
    k_in = int(x.shape[1])
    route_arch = Arch.of(x.device) if (m_in > DENSE_EXL3_DECODE_MAX_M and x.is_cuda) else None
    route = exl3_exact_route(
        m_in,
        prefill_mode,
        arch=route_arch,
        shape_k=k_in if k_in > 0 else None,
        allow_scratch=allow_scratch,
    )
    if route == EXL3_EXACT_PREFILL_F16ACC:
        from ora_vllm.kernels.exact_wire.dense_exl3_f16acc import launch_dense_exl3_f16acc_prefill

        return launch_dense_exl3_f16acc_prefill(
            x,
            wire,
            su,
            sv,
            fmt_name=spec.name,
            bias=bias,
            out=out,
            workspace_slot=workspace_slot,
            split_counters=split_counters,
            plan=plan,
            pdl=pdl,
        )
    if plan is None and route == EXL3_EXACT_SCRATCH_FP16:
        from ora_vllm.kernels.exact_wire.dense_exl3_ws import launch_dense_exl3_ws_prefill

        return launch_dense_exl3_ws_prefill(
            x,
            wire,
            su,
            sv,
            fmt_name=spec.name,
            bias=bias,
            out=out,
            split_counters=split_counters,
            allow_scratch=True,
            pdl=pdl,
        )
    shape_n = int(wire.shape[0]) * ROWS if wire.ndim == 3 else 0
    m = m_in
    y = (
        torch.empty((m, shape_n), dtype=x.dtype, device=x.device)
        if out is None
        else out
    )
    m, shape_n, shape_k, y_stride, act_tag, dev = _check_dense_exl3_common(
        x, wire, su, sv, bias, y, spec=spec
    )
    _check_split_counters_arg(split_counters, dev)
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
        f"dense EXL3 exact_wire MMA is unsupported on sm_{arch.sm_version}",
    )

    # A chunk is planned by its own row count, so a short tail of a chunked call takes its own schedule.
    if m <= DENSE_EXL3_DECODE_MAX_M:
        chunk_m = m
    elif plan is not None:
        chunk_m = min(m, dense_exl3_chunk_m(shape_k))
        if plan.kind == "prefill" and plan.split_k > 1 and plan.kT > 0:
            partials_floats, max_counters = dense_split_workspace_capacity(arch.num_sms)
            if split_counters is not None:
                max_counters = min(max_counters, int(split_counters.numel()))
            grid_x = shape_n // DENSE_EXL3_TILE_N
            unit_m_tile_floats = dense_exl3_split_partials_numel(
                "prefill", plan.split_k, grid_x, plan.kT
            )
            max_m_tiles = min(max_counters // grid_x, partials_floats // unit_m_tile_floats)
            if max_m_tiles > 0:
                chunk_m = min(chunk_m, max_m_tiles * plan.kT)
    else:
        chunk_m = dense_exl3_wave_chunk_m(
            spec.name, m, shape_n, shape_k, arch.num_sms, arch.sm_version
        )

    def _chunk_plan(cm: int) -> DenseExl3Plan:
        if plan is not None:
            return plan
        return resolve_dense_exl3_plan(
            spec.name, x.dtype, cm, shape_n, shape_k, arch.num_sms, arch.sm_version
        )

    eff_plan = _chunk_plan(chunk_m)
    act_aux = CExl3ActAux(int(su.data_ptr()) if su is not None else 0, 0)
    out_aux = CExl3OutAux(int(sv.data_ptr()) if sv is not None else 0, 0)

    def _launch_decode(
        x_sub: torch.Tensor,
        y_sub: torch.Tensor,
        dplan: DenseExl3Plan,
        split_ws: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        cm = int(x_sub.shape[0])
        grid_x, grid_z, num_tiles = _validate_plan_for_launch(dplan, cm, shape_n, shape_k)
        sp: torch.Tensor | None = None
        sc: torch.Tensor | None = None
        if dplan.split_k > 1:
            if split_ws is None:
                need_p = dense_exl3_split_partials_numel(
                    "decode", dplan.split_k, num_tiles, dplan.kT, direct=dplan.direct
                )
                split_ws = dense_split_workspace(
                    dev_idx,
                    workspace_slot,
                    partials_floats=need_p,
                    counters_ints=num_tiles,
                    split_counters=split_counters,
                )
            sp, sc = split_ws
            _check_exl3_split_buffers(
                sp, sc, kind="decode", num_tiles=num_tiles,
                split_k=dplan.split_k, kT=dplan.kT, direct=dplan.direct, device=dev,
            )
        # A decode tail shares the workspace already checked before the prefill loop.
        if eff_plan.kind == "decode":
            _check_dense_aliases(inputs, y, split_counters, split_ws)
        kernel = build_kernel(dense_exl3_kernel_spec(spec.name, act_tag, shape_n, shape_k, dplan))
        grid = (grid_x, dplan.split_k, grid_z)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        func = kernel._ready_function(dev_idx)
        args = [
            ctypes.c_void_p(int(x_sub.data_ptr())),
            ctypes.c_void_p(int(wire.data_ptr())),
            act_aux,
            out_aux,
            ctypes.c_void_p(int(bias.data_ptr()) if bias is not None else 0),
            ctypes.c_void_p(int(y_sub.data_ptr())),
            ctypes.c_void_p(int(sp.data_ptr()) if sp is not None else 0),
            ctypes.c_void_p(int(sc.data_ptr()) if sc is not None else 0),
            ctypes.c_uint32(cm),
            ctypes.c_uint32(y_stride),
        ]
        launch_kernel(func, args, grid=grid, block=block, shared_bytes=0, pdl=bool(pdl))

    with torch.cuda.device(dev_idx):
        if eff_plan.kind == "decode":
            _launch_decode(x, y, eff_plan, None)
            return y

        # Prefill: M-chunked bounded fp16 xh (<= 32 MiB) + reused dense had128_in + dense_prefill_exl3_kernel.
        # Pre-plan every chunk (including any decode tail chunk) so split_ws is allocated at most
        # ONCE per call and right-sized to the maximum (partials, counters) across all chunks.
        chunk_plans: list[tuple[int, int, DenseExl3Plan, int, int, int]] = []
        max_partials = 0
        max_counters = 0
        for m0 in range(0, m, chunk_m):
            cm = min(chunk_m, m - m0)
            cplan = eff_plan if cm == chunk_m else _chunk_plan(cm)
            grid_x, grid_z, num_tiles = _validate_plan_for_launch(cplan, cm, shape_n, shape_k)
            if cplan.split_k > 1:
                need_p = dense_exl3_split_partials_numel(
                    cplan.kind, cplan.split_k, num_tiles, cplan.kT, direct=cplan.direct
                )
                max_partials = max(max_partials, need_p)
                max_counters = max(max_counters, num_tiles)
            chunk_plans.append((m0, cm, cplan, grid_x, grid_z, num_tiles))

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

        xh_buf = torch.empty((chunk_m, shape_k), dtype=torch.float16, device=dev)
        xh_pow2_buf = torch.empty((chunk_m,), dtype=torch.float32, device=dev)
        _check_dense_aliases(inputs, y, split_counters, split_ws, xh=xh_buf, xh_pow2=xh_pow2_buf)
        had_kernel = build_kernel(dense_exl3_had_kernel_spec(act_tag, shape_k))
        had_func = had_kernel._ready_function(dev_idx)
        had_block = (had_kernel.block_threads, 1, 1)

        for m0, cm, cplan, grid_x, grid_z, num_tiles in chunk_plans:
            x_sub = x if cm == m else x.narrow(0, m0, cm)
            y_sub = y if cm == m else y.narrow(0, m0, cm)

            if cplan.kind == "decode":
                _launch_decode(x_sub, y_sub, cplan, split_ws)
                continue

            sp: torch.Tensor | None = None
            sc: torch.Tensor | None = None
            if cplan.split_k > 1:
                _require(split_ws is not None, "missing split_ws for split_k > 1")
                sp, sc = split_ws
                _check_exl3_split_buffers(
                    sp, sc, kind="prefill", num_tiles=num_tiles,
                    split_k=cplan.split_k, kT=cplan.kT, device=dev,
                )

            # 1. Input Hadamard pre-pass (reusing sm120_moe_had128_in_grouped with kGrouped=false).
            had_grid = (cm, 1, 1)
            _check_grid_block(had_grid, had_block)
            had_args = [
                ctypes.c_void_p(int(x_sub.data_ptr())),
                act_aux,
                ctypes.c_void_p(0),
                ctypes.c_void_p(int(xh_buf.data_ptr())),
                ctypes.c_void_p(int(xh_pow2_buf.data_ptr())),
                ctypes.c_uint32(cm),
                ctypes.c_uint32(1),
                ctypes.c_uint32(0),
                ctypes.c_uint32(1),
                ctypes.c_uint32(1),
                ctypes.c_float(0.0),
                ctypes.c_void_p(0),
            ]
            launch_kernel(had_func, had_args, grid=had_grid, block=had_block, shared_bytes=0, pdl=bool(pdl))

            # 2. Dense EXL3 FP16-MMA prefill kernel (mandatory pdl_wait() before reading xh / xh_pow2).
            pf_kernel = build_kernel(
                dense_exl3_kernel_spec(spec.name, act_tag, shape_n, shape_k, cplan)
            )
            pf_grid = (grid_x, cplan.split_k, grid_z)
            pf_block = (pf_kernel.block_threads, 1, 1)
            _check_grid_block(pf_grid, pf_block)
            pf_func = pf_kernel._ready_function(dev_idx)
            pf_args = [
                ctypes.c_void_p(int(xh_buf.data_ptr())),
                ctypes.c_void_p(int(xh_pow2_buf.data_ptr())),
                ctypes.c_void_p(int(wire.data_ptr())),
                out_aux,
                ctypes.c_void_p(int(bias.data_ptr()) if bias is not None else 0),
                ctypes.c_void_p(int(y_sub.data_ptr())),
                ctypes.c_void_p(int(sp.data_ptr()) if sp is not None else 0),
                ctypes.c_void_p(int(sc.data_ptr()) if sc is not None else 0),
                ctypes.c_uint32(cm),
                ctypes.c_uint32(y_stride),
            ]
            launch_kernel(pf_func, pf_args, grid=pf_grid, block=pf_block, shared_bytes=0, pdl=bool(pdl))
    return y
