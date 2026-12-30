"""Heuristic scheduling, pass chunking, and aligned sub-buffer carving for exact_wire MoE."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch

from ora_vllm.kernels.exact_wire.common import MAX_ROUTE_EXPERTS, _align_up, _require
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import MAX_EXL3_SPLIT_K
from ora_vllm.kernels.exact_wire.kernels.specs import (
    MAX_ROUTE_PAIRS,
    ROUTE_MULTI_MIN_PAIRS,
    choose_moe_decode_split_k,
    choose_p1_split_k,
    max_tiles_bound,
)
from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, get_exact_wire_spec

DEFAULT_DIRECT_MAX_M = 8
DEFAULT_EXL3_DIRECT_MAX_M = 8
DEFAULT_BUCKETED_EXL3_DIRECT_MAX_M = 16
DEFAULT_MODE_HI_MIN_M = 32
DEFAULT_PREFILL_MIN_M = 128
DEFAULT_MAX_SPLIT_K_13 = 16
DEFAULT_MAX_SPLIT_K_2 = 16
DEFAULT_TARGET_WAVES_13 = 4.0
DEFAULT_TARGET_WAVES_2 = 2.0
DEFAULT_EXL3_MAX_SPLIT_K_13 = 8
DEFAULT_EXL3_MAX_SPLIT_K_2 = 4
DEFAULT_EXL3_TARGET_WAVES_13 = 2.0
DEFAULT_EXL3_TARGET_WAVES_2 = 2.0


class _Carver:
    """256-byte aligned sub-allocator over a flat uint8 buffer (or size-only when ``buf is None``)."""

    def __init__(self, buf: torch.Tensor | None = None) -> None:
        self.buf = buf
        self.offset = 0

    def take(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        nbytes = int(dtype.itemsize)
        numel = math.prod(int(d) for d in shape)
        start = _align_up(self.offset)
        end = start + numel * nbytes
        self.offset = end
        if self.buf is None:
            return None
        _require(
            end <= int(self.buf.numel()),
            f"ExactMoeWorkspace buffer undersized: need {end} B, have {int(self.buf.numel())} B",
        )
        return self.buf[start:end].view(dtype).reshape(shape)


def max_pass_tokens(topk: int, e_local: int) -> int:
    """Maximum tokens processed in a single grouped/finalize pass under CUDA grid & route limits."""
    _require(1 <= e_local <= MAX_ROUTE_EXPERTS, f"e_local={e_local} out of [1, {MAX_ROUTE_EXPERTS}]")
    _require(1 <= topk <= MAX_ROUTE_PAIRS, f"topk={topk} out of [1, {MAX_ROUTE_PAIRS}]")
    # Satisfy pairs <= MAX_ROUTE_PAIRS and finalize grid.y = m <= 65535.
    cap = min(65535, MAX_ROUTE_PAIRS // topk)
    # At m < DEFAULT_PREFILL_MIN_M (kT can be 2), also ensure max_tiles <= 65535.
    if cap < DEFAULT_PREFILL_MIN_M:
        cap = min(cap, (2 * (65535 - e_local) + 1) // topk)
    _require(cap >= 1, f"topk={topk}, e_local={e_local} cannot fit in a single pass")
    return cap


@dataclass(frozen=True)
class ExactWireSchedule:
    engine: Literal["option_b", "p1_grouped", "prefill_bf16", "prefill_exl3"]
    m: int
    topk: int
    hidden: int
    inter: int
    e_local: int
    direct: bool
    fuse_finalize: bool
    mode: int
    kT: int
    tn13: int
    tn2: int
    sk13: int
    sk2: int
    max_tiles: int
    max_slots: int
    use_multi_route: bool
    pre_had: bool = False
    activation: Literal["silu", "clamped_relu2"] = "silu"
    mode2: int | None = None
    kt2: int | None = None
    cp13: int | None = None
    cp2: int | None = None

    @property
    def eff_mode_13(self) -> int:
        return self.mode

    @property
    def eff_mode_2(self) -> int:
        return self.mode if self.mode2 is None else self.mode2

    @property
    def eff_kt_13(self) -> int:
        return self.kT

    @property
    def eff_kt_2(self) -> int:
        return self.kT if self.kt2 is None else self.kt2

    @property
    def w13_n(self) -> int:
        return (2 * self.inter) if self.activation == "silu" else self.inter

    @property
    def act_kind(self) -> int:
        return 1 if self.activation == "silu" else 2


def _pass_rows(topk: int, num_experts: int, rows: Iterable[int]) -> list[int]:
    """The token counts of the passes that serve calls of ``rows`` tokens: a call above
    :func:`max_pass_tokens` runs as passes of that size plus a smaller tail, and single-pass
    calls can straddle the router and ``kT`` thresholds between sampled row counts."""
    cap = max_pass_tokens(topk, num_experts)
    row_list = [int(m) for m in rows]
    if not row_list:
        return []
    max_m = max(row_list)
    limit = min(max_m, cap)
    out = {min(m, cap) for m in row_list}
    # Include both sides of the single/multi-CTA router threshold and the avg_tpe kT thresholds.
    boundaries = [(ROUTE_MULTI_MIN_PAIRS + topk - 1) // topk]
    for tpe in (12, 96):
        boundaries.append((tpe * num_experts + topk - 1) // topk)
    for b in boundaries:
        for m in (b - 1, b):
            if 1 <= m <= limit:
                out.add(m)
    if max_m > cap:
        for m in row_list:
            rem = m % cap
            if rem:
                out.add(rem)
    return sorted(out)


def plan_schedule(
    *,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    fmt_13: str,
    fmt_2: str,
    sm_count: int,
    sm_major: int,
    direct_max_m: int = DEFAULT_DIRECT_MAX_M,
    mode_hi_min_m: int = DEFAULT_MODE_HI_MIN_M,
    prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
    max_split_k_13: int = DEFAULT_MAX_SPLIT_K_13,
    max_split_k_2: int = DEFAULT_MAX_SPLIT_K_2,
    target_waves_13: float = DEFAULT_TARGET_WAVES_13,
    target_waves_2: float = DEFAULT_TARGET_WAVES_2,
    activation: Literal["silu", "clamped_relu2"] = "silu",
) -> ExactWireSchedule:
    """Choose Option B, grouped P1, or exact-BF16 prefill schedule for one pass of ``m`` tokens."""
    _require(m >= 0 and topk >= 1, f"bad dims m={m}, topk={topk}")
    _require(activation in ("silu", "clamped_relu2"), f"unsupported MoE activation {activation!r}")
    _require(1 <= e_local <= MAX_ROUTE_EXPERTS, f"e_local={e_local} out of [1, {MAX_ROUTE_EXPERTS}]")
    _require(
        hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
        f"exact_wire requires hidden and inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
    )
    w13_n = (2 * inter) if activation == "silu" else inter
    sp13 = get_exact_wire_spec(fmt_13)
    sp2 = get_exact_wire_spec(fmt_2)
    pairs = m * topk
    avg_tpe = pairs / max(1, e_local)

    use_prefill = (m >= prefill_min_m) and (sm_major >= 8)
    direct = (not use_prefill) and (m <= direct_max_m) and (pairs <= 65535)

    if use_prefill:
        engine: Literal["option_b", "p1_grouped", "prefill_bf16"] = "prefill_bf16"
        mode = 0
        if avg_tpe < 12.0:
            kT = 16
        elif avg_tpe < 96.0:
            kT = 32
        else:
            kT = 64
        tn13 = 128 if (kT <= 16 or kT == 64 or w13_n % 256 != 0) else 256
        tn2 = 128 if (kT <= 16 or kT == 64 or hidden % 256 != 0) else 256
        sk13, sk2 = 1, 1
        fuse_finalize = False
    elif direct:
        engine = "option_b"
        mode = 2
        kT = 2
        # Mode 2 tile_n=128 launches 4 warps/CTA at 4 CTAs/SM (16 warps/SM), halving LUT copies,
        # activation prep passes, and split-K/finalize atomics vs tile_n=64.
        tn13, tn2 = 128, 128
        base13 = (w13_n // tn13) * max(1, pairs)
        base2 = (hidden // tn2) * max(1, pairs)
        bpw13 = sp13.bpw
        bpw2 = sp2.bpw
        sk13 = choose_moe_decode_split_k(
            base13,
            hidden // CHUNK_K,
            sm_count,
            occ=4,
            bpw=bpw13,
            has_lut=sp13.needs_table,
            max_sk=max_split_k_13,
        )
        sk2 = choose_moe_decode_split_k(
            base2,
            inter // CHUNK_K,
            sm_count,
            occ=4,
            bpw=bpw2,
            has_lut=sp2.needs_table,
            max_sk=max_split_k_2,
        )
        fuse_finalize = True
    else:
        engine = "p1_grouped"
        fuse_finalize = False
        sk13, sk2 = 1, 1
        if m >= mode_hi_min_m:
            mode = 0
            if m <= 64 or (sm_major >= 8 and m < prefill_min_m):
                kT = 8
            elif avg_tpe < 12.0:
                kT = 16
            else:
                kT = 32
            if kT >= 16:
                tn13, tn2 = 128, 128
            else:
                tn13 = 128 if sp13.needs_table else 64
                tn2 = 128 if sp2.needs_table else 64
        else:
            mode = 2
            kT = 2
            tn13, tn2 = 64, 64

    if not direct:
        _require(pairs <= MAX_ROUTE_PAIRS, f"grouped pass pairs={pairs} > {MAX_ROUTE_PAIRS}")
    mt = max(1, pairs) if direct else max_tiles_bound(m, topk, e_local, kT)
    ms = pairs if direct else (mt * kT)
    _require(mt <= 65535, f"max_tiles={mt} exceeds CUDA limit 65535")
    use_multi_route = (not direct) and (pairs >= ROUTE_MULTI_MIN_PAIRS)
    return ExactWireSchedule(
        engine=engine,
        m=m,
        topk=topk,
        hidden=hidden,
        inter=inter,
        e_local=e_local,
        direct=direct,
        fuse_finalize=fuse_finalize,
        mode=mode,
        kT=kT,
        tn13=tn13,
        tn2=tn2,
        sk13=sk13,
        sk2=sk2,
        max_tiles=mt,
        max_slots=ms,
        use_multi_route=use_multi_route,
        activation=activation,
    )


def plan_exl3_schedule(
    *,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    fmt_13: str,
    fmt_2: str,
    sm_count: int,
    sm_major: int,
    direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
    prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
    max_split_k_13: int = DEFAULT_EXL3_MAX_SPLIT_K_13,
    max_split_k_2: int = DEFAULT_EXL3_MAX_SPLIT_K_2,
    target_waves_13: float = DEFAULT_EXL3_TARGET_WAVES_13,
    target_waves_2: float = DEFAULT_EXL3_TARGET_WAVES_2,
    activation: Literal["silu", "clamped_relu2"] = "silu",
) -> ExactWireSchedule:
    """Choose Option B, grouped P1 (Mode 0), or FP16-MMA ``prefill_exl3`` schedule for ``m`` tokens."""
    _require(m >= 0 and topk >= 1, f"bad dims m={m}, topk={topk}")
    _require(1 <= e_local <= MAX_ROUTE_EXPERTS, f"e_local={e_local} out of [1, {MAX_ROUTE_EXPERTS}]")
    _require(
        activation in ("silu", "clamped_relu2"),
        f"unsupported EXL3 activation {activation!r}; expected 'silu' or 'clamped_relu2'",
    )
    _require(
        hidden > 0 and hidden % CHUNK_K == 0 and inter > 0 and inter % CHUNK_K == 0,
        f"EXL3 exact_wire requires hidden and inter multiples of {CHUNK_K}, got ({hidden}, {inter})",
    )
    resolve_exl3_spec(fmt_13)
    resolve_exl3_spec(fmt_2)
    w13_n = (2 * inter) if activation == "silu" else inter
    pairs = m * topk
    avg_tpe = pairs / max(1, e_local)

    use_prefill = (m >= prefill_min_m) and (sm_major >= 8)
    direct = (not use_prefill) and (m <= direct_max_m) and (pairs <= 65535)
    mode = 0
    use_pre_had = False

    if use_prefill:
        engine: Literal["option_b", "p1_grouped", "prefill_bf16", "prefill_exl3"] = "prefill_exl3"
        if avg_tpe < 12.0:
            kT = 16
        elif avg_tpe < 96.0:
            kT = 32
        else:
            kT = 64
        tn13 = 128 if (kT <= 16 or kT == 64 or w13_n % 256 != 0) else 256
        tn2 = 128 if (kT <= 16 or kT == 64 or hidden % 256 != 0) else 256
        sk13, sk2 = 1, 1
        fuse_finalize = False
    elif direct:
        engine = "option_b"
        kT = 8
        tn13, tn2 = 128, 128
        if m == 0:
            sk13, sk2 = 1, 1
        else:
            base13 = (w13_n // tn13) * pairs
            base2 = (hidden // tn2) * pairs
            sk13 = choose_p1_split_k(
                base13,
                hidden // CHUNK_K,
                sm_count,
                target_waves=target_waves_13,
                max_sk=min(max_split_k_13, MAX_EXL3_SPLIT_K),
            )
            sk2 = choose_p1_split_k(
                base2,
                inter // CHUNK_K,
                sm_count,
                target_waves=target_waves_2,
                max_sk=min(max_split_k_2, MAX_EXL3_SPLIT_K),
            )
        fuse_finalize = True
    else:
        engine = "p1_grouped"
        fuse_finalize = False
        sk13, sk2 = 1, 1
        tn13, tn2 = 128, 128
        if m <= 64 or (sm_major >= 8 and m < prefill_min_m):
            kT = 8
        elif avg_tpe < 12.0:
            kT = 16
        else:
            kT = 32
        # 6-launch pre-transformed grouped P1 eliminates redundant per-N-tile FWHT128 when
        # activation compute dominates low-bpw weight loads (SM80+, 16 <= m < prefill_min_m,
        # and rate < 4 bpw); for m < 16, rate >= 4 bpw, or SM75 prefill-fallback (m >= prefill_min_m),
        # 4-launch in-tile grouped decode fits <= 80 regs and avoids +2 launch / scratch overhead.
        use_pre_had = (
            (sm_major >= 8)
            and (m >= 16)
            and (m < prefill_min_m)
            and (min(resolve_exl3_spec(fmt_13).k2, resolve_exl3_spec(fmt_2).k2) < 8)
        )

    if not direct:
        _require(pairs <= MAX_ROUTE_PAIRS, f"grouped pass pairs={pairs} > {MAX_ROUTE_PAIRS}")
    mt = max(1, pairs) if direct else max_tiles_bound(m, topk, e_local, kT)
    ms = pairs if direct else (mt * kT)
    _require(mt <= 65535, f"max_tiles={mt} exceeds CUDA limit 65535")
    use_multi_route = (not direct) and (pairs >= ROUTE_MULTI_MIN_PAIRS)
    return ExactWireSchedule(
        engine=engine,
        m=m,
        topk=topk,
        hidden=hidden,
        inter=inter,
        e_local=e_local,
        direct=direct,
        fuse_finalize=fuse_finalize,
        mode=mode,
        kT=kT,
        tn13=tn13,
        tn2=tn2,
        sk13=sk13,
        sk2=sk2,
        max_tiles=mt,
        max_slots=ms,
        use_multi_route=use_multi_route,
        pre_had=use_pre_had,
        activation=activation,
    )
