"""Knob validation and cached tuning-store schedule resolution for exact_wire MoE."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Literal

import torch

from ora_vllm.kernels.exact_wire.exl3_kernels.specs import (
    MAX_EXL3_SPLIT_K,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    MAX_ROUTE_PAIRS,
    ROUTE_MULTI_MIN_PAIRS,
    VALID_MODE0_KTS,
    VALID_PREFILL_BF16_KTS,
    max_tiles_bound,
)
from ora_vllm.kernels.exact_wire.moe.schedule import (
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_EXL3_DIRECT_MAX_M,
    DEFAULT_EXL3_MAX_SPLIT_K_2,
    DEFAULT_EXL3_MAX_SPLIT_K_13,
    DEFAULT_MAX_SPLIT_K_2,
    DEFAULT_MAX_SPLIT_K_13,
    DEFAULT_PREFILL_MIN_M,
    ExactWireSchedule,
    _Carver,
    plan_exl3_schedule,
    plan_schedule,
)
from ora_vllm.kernels.exact_wire.moe.workspace import (
    Exl3ExactMoeWorkspace,
    GgufExactMoeWorkspace,
    _carve_exl3_scratch,
    _carve_scratch,
)
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, get_exact_wire_spec
from ora_vllm.kernels.tune.store import (
    cache_generation,
    exact_moe_exl3_key,
    exact_moe_gguf_key,
    exact_moe_pass_key,
    get_store,
)


def _strict_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def _resolve_gguf_copies(fmt_name: str, raw_copies: Any) -> int | None:
    spec = get_exact_wire_spec(fmt_name)
    if not spec.needs_table:
        return 0 if raw_copies in (None, 0) and not isinstance(raw_copies, bool) else None
    if raw_copies is None:
        return spec.default_p1_copies
    cp = _strict_int(raw_copies)
    if cp is None:
        return None
    if cp not in (0, 1, 2, 4, 8, 16):
        return None
    if spec.table_entry_bytes == 8 and cp > 8:
        return None
    return cp


def validate_moe_gguf_decode_knobs(
    knobs: Mapping[str, Any],
    *,
    fmt_name: str,
    shape_n: int,
    shape_k: int,
    act_kind: int,
) -> tuple[int, int, int, int, int] | None:
    """Validate Option B GGUF MoE decode knobs; return ``(mode, tile_n, kT, split_k, copies)`` or ``None``."""
    mode = _strict_int(knobs.get("mode"))
    tile_n = _strict_int(knobs.get("tile_n"))
    split_k = _strict_int(knobs.get("split_k"))
    if mode is None or tile_n is None or split_k is None:
        return None
    get_exact_wire_spec(fmt_name)
    if mode not in (0, 2):
        return None
    valid_tn = (32, 64, 128, 256) if mode == 0 else (32, 64, 128)
    if tile_n not in valid_tn or shape_n <= 0 or shape_n % 128 != 0 or shape_n % tile_n != 0:
        return None
    expected_kt = 8 if mode == 0 else 2
    raw_kt = knobs.get("kT", expected_kt)
    kt = _strict_int(raw_kt)
    if kt != expected_kt:
        return None
    max_sk = min(
        DEFAULT_MAX_SPLIT_K_2 if act_kind != 0 else DEFAULT_MAX_SPLIT_K_13,
        shape_k // CHUNK_K,
    )
    if not (1 <= split_k <= max_sk):
        return None
    cp = _resolve_gguf_copies(fmt_name, knobs.get("copies"))
    if cp is None:
        return None
    return mode, tile_n, kt, split_k, cp


def validate_moe_exl3_decode_knobs(
    knobs: Mapping[str, Any],
    *,
    shape_k: int,
    act_mul: bool = False,
    act_kind: int = -1,
) -> int | None:
    """Validate Option B EXL3 MoE decode knobs; return ``split_k`` or ``None``."""
    split_k = _strict_int(knobs.get("split_k"))
    if split_k is None:
        return None
    from ora_vllm.kernels.exact_wire.exl3_kernels import _resolve_exl3_act_kind

    eff_ak = _resolve_exl3_act_kind(act_mul, act_kind)
    has_act = eff_ak != 0
    max_sk = min(
        DEFAULT_EXL3_MAX_SPLIT_K_2 if has_act else DEFAULT_EXL3_MAX_SPLIT_K_13,
        MAX_EXL3_SPLIT_K,
        shape_k // CHUNK_K,
    )
    if not (1 <= split_k <= max_sk):
        return None
    return split_k


def validate_moe_pass_knobs(
    knobs: Mapping[str, Any],
    *,
    family: str,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    fmt_13: str,
    fmt_2: str,
    sm_major: int,
    direct_max_m: int,
    prefill_min_m: int,
    activation: Literal["silu", "clamped_relu2"] = "silu",
    act_dtype: torch.dtype = torch.bfloat16,
    shared_su13: bool = False,
) -> ExactWireSchedule | None:
    """Validate grouped/prefill MoE pass knobs against kernel legality, engine regime, and workspace nbytes."""
    if m <= direct_max_m:
        return None
    pairs = m * topk
    if pairs > MAX_ROUTE_PAIRS:
        return None
    engine = knobs.get("engine")
    kt = _strict_int(knobs.get("kT"))
    tn13 = _strict_int(knobs.get("tn13"))
    tn2 = _strict_int(knobs.get("tn2"))
    if kt is None or tn13 is None or tn2 is None:
        return None
    expect_prefill = (m >= prefill_min_m) and (sm_major >= 8)

    if family == "gguf":
        w13_n = (2 * inter) if activation == "silu" else inter
        get_exact_wire_spec(fmt_13)
        get_exact_wire_spec(fmt_2)
        if engine == "prefill_bf16":
            if not expect_prefill or kt not in VALID_PREFILL_BF16_KTS:
                return None
            if tn13 not in (128, 256) or w13_n % tn13 != 0:
                return None
            if tn2 not in (128, 256) or hidden % tn2 != 0:
                return None
            mode = 0
            cp13 = _resolve_gguf_copies(fmt_13, knobs.get("cp13"))
            cp2 = _resolve_gguf_copies(fmt_2, knobs.get("cp2"))
            if cp13 is None or cp2 is None:
                return None
        elif engine == "p1_grouped":
            if expect_prefill:
                return None
            mode = _strict_int(knobs.get("mode", 0 if kt >= 8 else 2))
            if mode not in (0, 2):
                return None
            if mode == 2 and kt != 2:
                return None
            if mode == 0 and kt not in VALID_MODE0_KTS:
                return None
            valid_tn = (32, 64, 128, 256) if mode == 0 else (32, 64, 128)
            if tn13 not in valid_tn or w13_n % tn13 != 0 or tn2 not in valid_tn or hidden % tn2 != 0:
                return None
            cp13 = _resolve_gguf_copies(fmt_13, knobs.get("cp13"))
            cp2 = _resolve_gguf_copies(fmt_2, knobs.get("cp2"))
            if cp13 is None or cp2 is None:
                return None
        else:
            return None
        mt = max_tiles_bound(m, topk, e_local, kt)
        if mt > 65535:
            return None
        ms = mt * kt
        use_multi_route = pairs >= ROUTE_MULTI_MIN_PAIRS
        c_test = _Carver(None)
        _carve_scratch(
            c_test,
            engine=engine,
            m=m,
            topk=topk,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            kT=kt,
            sk13=1,
            sk2=1,
            max_tiles=mt,
            max_slots=ms,
            use_multi_route=use_multi_route,
            w13_n=w13_n,
        )
        ws_cap, _ = GgufExactMoeWorkspace.nbytes(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=m,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        if c_test.offset > ws_cap:
            return None
        return ExactWireSchedule(
            engine=engine,
            m=m,
            topk=topk,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            direct=False,
            fuse_finalize=False,
            mode=mode,
            kT=kt,
            tn13=tn13,
            tn2=tn2,
            sk13=1,
            sk2=1,
            max_tiles=mt,
            max_slots=ms,
            use_multi_route=use_multi_route,
            activation=activation,
            cp13=cp13,
            cp2=cp2,
        )

    if family == "exl3":
        w13_n = (2 * inter) if activation == "silu" else inter
        if engine == "prefill_exl3":
            if not expect_prefill or kt not in VALID_PREFILL_BF16_KTS:
                return None
            if tn13 not in (128, 256) or w13_n % tn13 != 0:
                return None
            if tn2 not in (128, 256) or hidden % tn2 != 0:
                return None
            pre_had = False
        elif engine == "p1_grouped":
            if expect_prefill:
                return None
            if kt not in VALID_MODE0_KTS or tn13 != 128 or tn2 != 128:
                return None
            raw_ph = knobs.get("pre_had", False)
            if not isinstance(raw_ph, bool):
                return None
            pre_had = raw_ph
            if pre_had and sm_major < 8:
                return None
        else:
            return None
        mt = max_tiles_bound(m, topk, e_local, kt)
        if mt > 65535:
            return None
        ms = mt * kt
        use_multi_route = pairs >= ROUTE_MULTI_MIN_PAIRS
        c_test = _Carver(None)
        _carve_exl3_scratch(
            c_test,
            engine=engine,
            m=m,
            topk=topk,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            kT=kt,
            sk13=1,
            sk2=1,
            max_tiles=mt,
            max_slots=ms,
            use_multi_route=use_multi_route,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
            pre_had=pre_had,
            w13_n=w13_n,
        )
        ws_cap, _ = Exl3ExactMoeWorkspace.nbytes(
            hidden=hidden,
            inter=inter,
            topk=topk,
            e_local=e_local,
            max_tokens=m,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        if c_test.offset > ws_cap:
            return None
        return ExactWireSchedule(
            engine=engine,
            m=m,
            topk=topk,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            direct=False,
            fuse_finalize=False,
            mode=0,
            kT=kt,
            tn13=tn13,
            tn2=tn2,
            sk13=1,
            sk2=1,
            max_tiles=mt,
            max_slots=ms,
            use_multi_route=use_multi_route,
            pre_had=pre_had,
            activation=activation,
        )
    return None


@functools.lru_cache(maxsize=2048)
def _resolve_schedule_cached(
    store_ver: int,
    sm_version: int,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    fmt_13: str,
    fmt_2: str,
    sm_count: int,
    sm_major: int,
    direct_max_m: int,
    prefill_min_m: int,
    activation: Literal["silu", "clamped_relu2"],
) -> ExactWireSchedule:
    del store_ver
    base = plan_schedule(
        m=m,
        topk=topk,
        hidden=hidden,
        inter=inter,
        e_local=e_local,
        fmt_13=fmt_13,
        fmt_2=fmt_2,
        sm_count=sm_count,
        sm_major=sm_major,
        direct_max_m=direct_max_m,
        prefill_min_m=prefill_min_m,
        activation=activation,
    )
    store = get_store(sm_version=sm_version, sm_count=sm_count)
    if m <= 0 or not store.has_exact_dense():
        return base
    if base.direct:
        mode13, tn13, kt13, sk13, cp13 = base.mode, base.tn13, base.kT, base.sk13, base.cp13
        mode2, tn2, kt2, sk2, cp2 = base.eff_mode_2, base.tn2, base.eff_kt_2, base.sk2, base.cp2
        hit13 = store.get_exact_dense(
            sm_version,
            exact_moe_gguf_key(fmt_13, base.w13_n, hidden, topk, 0, False),
            m,
        )
        if hit13 is not None and not hit13.get("_base"):
            v13 = validate_moe_gguf_decode_knobs(
                hit13, fmt_name=fmt_13, shape_n=base.w13_n, shape_k=hidden, act_kind=0
            )
            if v13 is not None:
                mode13, tn13, kt13, sk13, cp13 = v13
        hit2 = store.get_exact_dense(
            sm_version,
            exact_moe_gguf_key(fmt_2, hidden, inter, topk, base.act_kind, True),
            m,
        )
        if hit2 is not None and not hit2.get("_base"):
            v2 = validate_moe_gguf_decode_knobs(
                hit2, fmt_name=fmt_2, shape_n=hidden, shape_k=inter, act_kind=base.act_kind
            )
            if v2 is not None:
                mode2, tn2, kt2, sk2, cp2 = v2
        if (mode13, tn13, kt13, sk13, cp13, mode2, tn2, kt2, sk2, cp2) != (
            base.mode, base.tn13, base.kT, base.sk13, base.cp13,
            base.eff_mode_2, base.tn2, base.eff_kt_2, base.sk2, base.cp2,
        ):
            return replace(
                base,
                mode=mode13,
                kT=kt13,
                tn13=tn13,
                tn2=tn2,
                sk13=sk13,
                sk2=sk2,
                mode2=mode2,
                kt2=kt2,
                cp13=cp13,
                cp2=cp2,
            )
        return base

    hit_p = store.get_exact_dense(
        sm_version,
        exact_moe_pass_key("gguf", fmt_13, fmt_2, hidden, inter, e_local, topk, activation, torch.bfloat16),
        m,
    )
    if hit_p is not None and not hit_p.get("_base"):
        cand = validate_moe_pass_knobs(
            hit_p,
            family="gguf",
            m=m,
            topk=topk,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            fmt_13=fmt_13,
            fmt_2=fmt_2,
            sm_major=sm_major,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
        )
        if cand is not None:
            return cand
    return base


def resolve_schedule(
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
    sm_version: int | None = None,
    direct_max_m: int = DEFAULT_DIRECT_MAX_M,
    prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
    activation: Literal["silu", "clamped_relu2"] = "silu",
) -> ExactWireSchedule:
    """Resolve tuned GGUF MoE schedule (falling back cleanly to :func:`plan_schedule`)."""
    eff_sm = (sm_major * 10) if sm_version is None else int(sm_version)
    return _resolve_schedule_cached(
        cache_generation(),
        eff_sm,
        m,
        topk,
        hidden,
        inter,
        e_local,
        fmt_13,
        fmt_2,
        sm_count,
        sm_major,
        direct_max_m,
        prefill_min_m,
        activation,
    )


@functools.lru_cache(maxsize=2048)
def _resolve_exl3_schedule_cached(
    store_ver: int,
    sm_version: int,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    e_local: int,
    fmt_13: str,
    fmt_2: str,
    sm_count: int,
    sm_major: int,
    act_dtype: torch.dtype,
    shared_su13: bool,
    direct_max_m: int,
    prefill_min_m: int,
    activation: Literal["silu", "clamped_relu2"] = "silu",
) -> ExactWireSchedule:
    del store_ver
    base = plan_exl3_schedule(
        m=m,
        topk=topk,
        hidden=hidden,
        inter=inter,
        e_local=e_local,
        fmt_13=fmt_13,
        fmt_2=fmt_2,
        sm_count=sm_count,
        sm_major=sm_major,
        direct_max_m=direct_max_m,
        prefill_min_m=prefill_min_m,
        activation=activation,
    )
    store = get_store(sm_version=sm_version, sm_count=sm_count)
    if m <= 0 or not store.has_exact_dense():
        return base
    w13_n = base.w13_n
    act_kind = base.act_kind
    if base.direct:
        sk13, sk2 = base.sk13, base.sk2
        hit13 = store.get_exact_dense(
            sm_version,
            exact_moe_exl3_key(fmt_13, w13_n, hidden, topk, act_dtype, False, False, act_kind=0),
            m,
        )
        if hit13 is not None and not hit13.get("_base"):
            v13 = validate_moe_exl3_decode_knobs(hit13, shape_k=hidden, act_mul=False, act_kind=0)
            if v13 is not None:
                sk13 = v13
        hit2 = store.get_exact_dense(
            sm_version,
            exact_moe_exl3_key(fmt_2, hidden, inter, topk, act_dtype, act_kind == 1, True, act_kind=act_kind),
            m,
        )
        if hit2 is not None and not hit2.get("_base"):
            v2 = validate_moe_exl3_decode_knobs(hit2, shape_k=inter, act_mul=(act_kind == 1), act_kind=act_kind)
            if v2 is not None:
                sk2 = v2
        if (sk13, sk2) != (base.sk13, base.sk2):
            return replace(base, sk13=sk13, sk2=sk2)
        return base

    hit_p = store.get_exact_dense(
        sm_version,
        exact_moe_pass_key("exl3", fmt_13, fmt_2, hidden, inter, e_local, topk, activation, act_dtype),
        m,
    )
    if hit_p is not None and not hit_p.get("_base"):
        cand = validate_moe_pass_knobs(
            hit_p,
            family="exl3",
            m=m,
            topk=topk,
            hidden=hidden,
            inter=inter,
            e_local=e_local,
            fmt_13=fmt_13,
            fmt_2=fmt_2,
            sm_major=sm_major,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=activation,
            act_dtype=act_dtype,
            shared_su13=shared_su13,
        )
        if cand is not None:
            return cand
    return base


def resolve_exl3_schedule(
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
    sm_version: int | None = None,
    act_dtype: torch.dtype = torch.float16,
    shared_su13: bool = False,
    direct_max_m: int = DEFAULT_EXL3_DIRECT_MAX_M,
    prefill_min_m: int = DEFAULT_PREFILL_MIN_M,
    activation: Literal["silu", "clamped_relu2"] = "silu",
) -> ExactWireSchedule:
    """Resolve tuned EXL3 MoE schedule (falling back cleanly to :func:`plan_exl3_schedule`)."""
    eff_sm = (sm_major * 10) if sm_version is None else int(sm_version)
    return _resolve_exl3_schedule_cached(
        cache_generation(),
        eff_sm,
        m,
        topk,
        hidden,
        inter,
        e_local,
        fmt_13,
        fmt_2,
        sm_count,
        sm_major,
        act_dtype,
        bool(shared_su13),
        direct_max_m,
        prefill_min_m,
        activation,
    )
