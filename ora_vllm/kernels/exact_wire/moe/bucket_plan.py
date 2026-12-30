"""Bucket specifications, split-K heuristics, and scheduling for heterogeneous MoE."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass, replace

import torch

from ora_vllm.kernels.exact_wire.kernels.specs import (
    choose_moe_decode_split_k,
)
from ora_vllm.kernels.exact_wire.moe.schedule import (
    DEFAULT_MAX_SPLIT_K_2,
    DEFAULT_MAX_SPLIT_K_13,
    ExactWireSchedule,
    plan_exl3_schedule,
    plan_schedule,
)
from ora_vllm.kernels.exact_wire.moe.tuned import (
    validate_moe_gguf_decode_knobs,
)
from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, get_exact_wire_spec
from ora_vllm.kernels.tune.store import (
    cache_generation,
    exact_moe_gguf_key,
    get_store,
)

BUCKET_PROJECTIONS: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj")


def _exl3_rep_fmt(fmts: Iterable[str]) -> str:
    """Select the representative format (lowest k2) used to size multi-rate EXL3 schedules."""
    return min(fmts, key=lambda fn: resolve_exl3_spec(fn).k2)


def _bucket_split_k_for(
    proj: str,
    e_b: int,
    pairs: int,
    tn: int,
    sm_count: int,
    *,
    hidden: int,
    inter: int,
    num_experts: int,
    fmt_name: str | None = None,
) -> int:
    """Choose direct-mode split_k sized to a single GGUF bucket's expected active pairs."""
    if pairs <= 0:
        return 1
    exp_pairs = max(1, (pairs * e_b + num_experts - 1) // num_experts)
    shape_n, shape_k = (hidden, inter) if proj == "down_proj" else (inter, hidden)
    max_sk = DEFAULT_MAX_SPLIT_K_2 if proj == "down_proj" else DEFAULT_MAX_SPLIT_K_13
    bpw = 2.0
    has_lut = False
    if fmt_name is not None:
        sp = get_exact_wire_spec(fmt_name)
        bpw = sp.bpw
        has_lut = sp.needs_table
    return choose_moe_decode_split_k(
        (shape_n // tn) * exp_pairs,
        shape_k // CHUNK_K,
        sm_count,
        occ=4,
        bpw=bpw,
        has_lut=has_lut,
        max_sk=max_sk,
    )


@functools.lru_cache(maxsize=2048)
def _resolve_bucket_decode_knobs_cached(
    store_ver: int,
    proj: str,
    fmt_name: str,
    e_b: int,
    m: int,
    topk: int,
    tn_default: int,
    mode_default: int,
    kt_default: int,
    sm_count: int,
    sm_version: int | None,
    hidden: int,
    inter: int,
    num_experts: int,
    use_store: bool,
) -> tuple[int, int, int, int, int | None]:
    del store_ver
    sk_default = _bucket_split_k_for(
        proj, e_b, m * topk, tn_default, sm_count,
        hidden=hidden, inter=inter, num_experts=num_experts, fmt_name=fmt_name,
    )
    cp_default = get_exact_wire_spec(fmt_name).default_p1_copies
    if not use_store or sm_version is None or m <= 0:
        return mode_default, tn_default, kt_default, sk_default, cp_default
    store = get_store(sm_version=sm_version, sm_count=sm_count)
    if not store.has_exact_dense():
        return mode_default, tn_default, kt_default, sk_default, cp_default
    shape_n, shape_k = (hidden, inter) if proj == "down_proj" else (inter, hidden)
    is_down = proj == "down_proj"
    key = exact_moe_gguf_key(
        fmt_name, shape_n, shape_k, topk, 1 if is_down else 0, False,
        e_local=e_b, num_experts=num_experts,
    )
    hit = store.get_exact_dense(sm_version, key, m)
    if hit is not None and not hit.get("_base"):
        v = validate_moe_gguf_decode_knobs(
            hit, fmt_name=fmt_name, shape_n=shape_n, shape_k=shape_k, act_kind=1 if is_down else 0
        )
        if v is not None:
            return v
    return mode_default, tn_default, kt_default, sk_default, cp_default


def _resolve_bucket_decode_knobs(
    proj: str,
    fmt_name: str,
    e_b: int,
    m: int,
    topk: int,
    tn_default: int,
    mode_default: int,
    kt_default: int,
    sm_count: int,
    sm_version: int | None,
    *,
    hidden: int,
    inter: int,
    num_experts: int,
    use_store: bool = True,
) -> tuple[int, int, int, int, int | None]:
    """Return ``(mode, tile_n, kT, split_k, copies)`` for one Option B direct GGUF bucket launch."""
    ver = cache_generation() if use_store else -1
    return _resolve_bucket_decode_knobs_cached(
        ver, proj, fmt_name, e_b, m, topk, tn_default, mode_default, kt_default,
        sm_count, sm_version, hidden, inter, num_experts, use_store,
    )


def _plan_bucketed_schedule(
    family: str,
    buckets: tuple[tuple[tuple[str, int], ...], ...],
    *,
    m: int,
    topk: int,
    hidden: int,
    inter: int,
    num_experts: int,
    sm_count: int,
    sm_major: int,
    sm_version: int | None = None,
    direct_max_m: int,
    prefill_min_m: int,
    use_store: bool = True,
) -> ExactWireSchedule:
    gate_b, up_b, down_b = buckets
    if family == "exl3":
        # Multi-rate EXL3 runs one fused w13 launch and one fused down+finalize launch on direct
        # decode, so plan_exl3_schedule's full-layer wave sizing and fuse_finalize=True apply directly.
        rep_13 = _exl3_rep_fmt(fn for b in (gate_b, up_b) for fn, _ in b)
        rep_2 = _exl3_rep_fmt(fn for fn, _ in down_b)
        return plan_exl3_schedule(
            m=m, topk=topk, hidden=hidden, inter=inter, e_local=num_experts,
            fmt_13=rep_13, fmt_2=rep_2, sm_count=sm_count, sm_major=sm_major,
            direct_max_m=direct_max_m, prefill_min_m=prefill_min_m,
        )

    rep_13 = next(
        (fn for b in (gate_b, up_b) for fn, _ in b if get_exact_wire_spec(fn).needs_table),
        gate_b[0][0],
    )
    rep_2 = next((fn for fn, _ in down_b if get_exact_wire_spec(fn).needs_table), down_b[0][0])
    base = plan_schedule(
        m=m, topk=topk, hidden=hidden, inter=inter, e_local=num_experts,
        fmt_13=rep_13, fmt_2=rep_2, sm_count=sm_count, sm_major=sm_major,
        direct_max_m=direct_max_m, prefill_min_m=prefill_min_m,
    )

    if base.direct and m > 0:
        sk13 = max(
            _resolve_bucket_decode_knobs(
                proj, fmt, e_b, m, topk, base.tn13, base.mode, base.kT, sm_count, sm_version,
                hidden=hidden, inter=inter, num_experts=num_experts, use_store=use_store,
            )[3]
            for proj, proj_b in (("gate_proj", gate_b), ("up_proj", up_b))
            for fmt, e_b in proj_b
        )
        sk2 = max(
            _resolve_bucket_decode_knobs(
                "down_proj", fmt, e_b, m, topk, base.tn2, base.mode, base.kT, sm_count, sm_version,
                hidden=hidden, inter=inter, num_experts=num_experts, use_store=use_store,
            )[3]
            for fmt, e_b in down_b
        )
    else:
        sk13, sk2 = base.sk13, base.sk2
    return replace(base, fuse_finalize=False, sk13=sk13, sk2=sk2)


@dataclass(frozen=True)
class ExactWireBucketSpec:
    """One uniform-format expert bucket for a single MoE projection (gate, up, or down)."""

    fmt_name: str
    experts: tuple[int, ...]
    wire: torch.Tensor
    dscale: torch.Tensor | None = None
    su: torch.Tensor | None = None
    sv: torch.Tensor | None = None
    wire_uva: torch.Tensor | None = None
    gpu_experts: tuple[int, ...] | None = None  # local 0..len(experts)-1 indices resident in ``wire``
