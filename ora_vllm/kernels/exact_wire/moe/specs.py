"""Precompilation KernelSpec enumeration for uniform and bucketed exact_wire MoE."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import torch

from ora_vllm.kernels.exact_wire.common import KernelSpec, _require
from ora_vllm.kernels.exact_wire.exl3_kernels.multirate import (
    exl3_multirate_decode_kernel_spec,
    exl3_multirate_prefill_kernel_spec,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import (
    exl3_decode_kernel_spec,
    exl3_had128_in_kernel_spec,
    exl3_prefill_kernel_spec,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    decode_kernel_spec,
    finalize_kernel_spec,
    prefill_kernel_spec,
    route_kernel_specs,
    silu_kernel_spec,
)
from ora_vllm.kernels.exact_wire.moe.bucket_plan import (
    BUCKET_PROJECTIONS,
    _exl3_rep_fmt,
    _plan_bucketed_schedule,
    _resolve_bucket_decode_knobs,
)
from ora_vllm.kernels.exact_wire.moe.schedule import (
    ExactWireSchedule,
    _pass_rows,
    plan_exl3_schedule,
    plan_schedule,
)
from ora_vllm.kernels.exact_wire.moe.tuned import (
    resolve_exl3_schedule,
    resolve_schedule,
)
from ora_vllm.kernels.formats.gguf.exact_wire import ROWS
from ora_vllm.kernels.tune.store import (
    exact_moe_exl3_key,
    exact_moe_gguf_key,
    exact_moe_pass_key,
    get_store,
)


def _gguf_pass_kernel_specs(
    sched: ExactWireSchedule,
    w13: Sequence[tuple[str, int, int] | tuple[str, int, int, int, int, int, int | None]],
    w2: Sequence[tuple[str, int] | tuple[str, int, int, int, int, int | None]],
) -> list[KernelSpec]:
    """Every kernel of one GGUF pass. ``w13``: ``(fmt, shape_n, split_k[, mode, tn, kT, copies])``
    and ``w2``: ``(fmt, split_k[, mode, tn, kT, copies])``."""
    hidden, inter, kT, act_kind = sched.hidden, sched.inter, sched.kT, sched.act_kind
    specs = [] if sched.direct else route_kernel_specs(kT, multi=sched.use_multi_route)
    if sched.engine == "prefill_bf16":
        specs += [
            prefill_kernel_spec(
                entry[0], shape_n=entry[1], shape_k=hidden, tile_n=sched.tn13, kT=kT,
                grouped_src=False, copies=sched.cp13,
            )
            for entry in w13
        ]
        specs.append(silu_kernel_spec(inter, kT, act_kind=act_kind))
        specs += [
            prefill_kernel_spec(
                entry[0], shape_n=hidden, shape_k=inter, tile_n=sched.tn2, kT=kT,
                grouped_src=True, copies=sched.cp2,
            )
            for entry in w2
        ]
    else:
        for entry in w13:
            if len(entry) == 3:
                fmt, n, split_k = entry
                mode13, tn13, kt13, cp13 = sched.eff_mode_13, sched.tn13, sched.eff_kt_13, sched.cp13
            else:
                fmt, n, split_k, mode13, tn13, kt13, cp13 = entry
            specs.append(
                decode_kernel_spec(
                    fmt, shape_n=n, shape_k=hidden, tile_n=tn13, kT=kt13,
                    mode=mode13, split_k=split_k, act_mul=False, direct=sched.direct,
                    copies=cp13, act_kind=0,
                )
            )
        for entry in w2:
            if len(entry) == 2:
                fmt, split_k = entry
                mode2, tn2, kt2, cp2 = sched.eff_mode_2, sched.tn2, sched.eff_kt_2, sched.cp2
            else:
                fmt, split_k, mode2, tn2, kt2, cp2 = entry
            specs.append(
                decode_kernel_spec(
                    fmt, shape_n=hidden, shape_k=inter, tile_n=tn2, kT=kt2,
                    mode=mode2, split_k=split_k, act_mul=(act_kind == 1), direct=sched.direct,
                    fuse_finalize=sched.fuse_finalize, copies=cp2, act_kind=act_kind,
                )
            )
    if not sched.fuse_finalize:
        specs.append(finalize_kernel_spec(hidden, sched.m))
    return specs


def _exl3_pass_kernel_specs(
    sched: ExactWireSchedule,
    w13: Sequence[tuple[str, int, int]],
    w2: Sequence[tuple[str, int]],
    *,
    act_dtype: torch.dtype,
    shared_su13: bool,
) -> list[KernelSpec]:
    """Every kernel of one EXL3 pass (``w13`` and ``w2`` as in :func:`_gguf_pass_kernel_specs`)."""
    hidden, inter, kT = sched.hidden, sched.inter, sched.kT
    act_kind = sched.act_kind
    specs = [] if sched.direct else route_kernel_specs(kT, multi=sched.use_multi_route)
    # With a separate input Hadamard, it applies the activation and the GEMMs read its output.
    pre_had = sched.engine == "prefill_exl3" or sched.pre_had
    if pre_had:
        per_chunk = sched.engine == "p1_grouped"
        specs += [
            exl3_had128_in_kernel_spec(
                act_dtype, shape_k=hidden, kT=kT, act_kind=0, grouped=not shared_su13,
                per_chunk=per_chunk,
            ),
            exl3_had128_in_kernel_spec(
                act_dtype, shape_k=inter, kT=kT, act_kind=act_kind, grouped=True, per_chunk=per_chunk
            ),
        ]
    if sched.engine == "prefill_exl3":
        specs += [
            exl3_prefill_kernel_spec(
                fmt, act_dtype, shape_n=n, shape_k=hidden, tile_n=sched.tn13, kT=kT,
                grouped_src=not shared_su13,
            )
            for fmt, n, _ in w13
        ]
        specs += [
            exl3_prefill_kernel_spec(
                fmt, act_dtype, shape_n=hidden, shape_k=inter, tile_n=sched.tn2, kT=kT, grouped_src=True
            )
            for fmt, _ in w2
        ]
    else:
        w2_ak = 0 if pre_had else act_kind
        specs += [
            exl3_decode_kernel_spec(
                fmt, act_dtype, shape_n=n, shape_k=hidden, tile_n=sched.tn13, kT=kT, split_k=split_k,
                act_kind=0, direct=sched.direct, pre_had=pre_had,
            )
            for fmt, n, split_k in w13
        ]
        specs += [
            exl3_decode_kernel_spec(
                fmt, act_dtype, shape_n=hidden, shape_k=inter, tile_n=sched.tn2, kT=kT, split_k=split_k,
                act_kind=w2_ak, direct=sched.direct, fuse_finalize=sched.fuse_finalize,
                pre_had=pre_had,
            )
            for fmt, split_k in w2
        ]
    if not sched.fuse_finalize:
        specs.append(finalize_kernel_spec(hidden, sched.m, act_dtype))
    return specs


def _exl3_multirate_pass_kernel_specs(
    sched: ExactWireSchedule,
    w13_fmts: tuple[str, ...],
    down_fmts: tuple[str, ...],
    *,
    act_dtype: torch.dtype,
    shared_su13: bool,
    su_gate_eq_up: bool,
) -> list[KernelSpec]:
    """Every kernel of one single-launch multi-rate EXL3 pass."""
    hidden, inter, kT = sched.hidden, sched.inter, sched.kT
    specs = [] if sched.direct else route_kernel_specs(kT, multi=sched.use_multi_route)
    pre_had = sched.engine == "prefill_exl3" or sched.pre_had
    if pre_had:
        per_chunk = sched.engine == "p1_grouped"
        specs += [
            exl3_had128_in_kernel_spec(
                act_dtype, shape_k=hidden, kT=kT, act_mul=False, grouped=not shared_su13,
                per_chunk=per_chunk,
            ),
            exl3_had128_in_kernel_spec(
                act_dtype, shape_k=inter, kT=kT, act_mul=True, grouped=True, per_chunk=per_chunk
            ),
        ]
    split_w13 = pre_had and not su_gate_eq_up
    w13_n = inter if split_w13 else (2 * inter)
    w13_proj_rb = 0 if split_w13 else (inter // ROWS)
    if sched.engine == "prefill_exl3":
        specs.append(
            exl3_multirate_prefill_kernel_spec(
                w13_fmts, act_dtype, shape_n=w13_n, shape_k=hidden, tile_n=sched.tn13, kT=kT,
                grouped_src=not shared_su13, proj_rb=w13_proj_rb,
            )
        )
        specs.append(
            exl3_multirate_prefill_kernel_spec(
                down_fmts, act_dtype, shape_n=hidden, shape_k=inter, tile_n=sched.tn2, kT=kT,
                grouped_src=True, proj_rb=0,
            )
        )
    else:
        specs.append(
            exl3_multirate_decode_kernel_spec(
                w13_fmts, act_dtype, shape_n=w13_n, shape_k=hidden, tile_n=sched.tn13, kT=kT,
                split_k=sched.sk13, act_mul=False, direct=sched.direct, pre_had=pre_had,
                proj_rb=w13_proj_rb,
            )
        )
        specs.append(
            exl3_multirate_decode_kernel_spec(
                down_fmts, act_dtype, shape_n=hidden, shape_k=inter, tile_n=sched.tn2, kT=kT,
                split_k=sched.sk2, act_mul=not pre_had, direct=sched.direct,
                fuse_finalize=sched.fuse_finalize, pre_had=pre_had, proj_rb=0,
            )
        )
    if not sched.fuse_finalize:
        specs.append(finalize_kernel_spec(hidden, sched.m, act_dtype))
    return specs


def moe_kernel_specs(
    shape: tuple[object, ...],
    topk: int,
    rows: Iterable[int],
    *,
    sm_count: int,
    sm_major: int,
    sm_version: int | None = None,
) -> list[KernelSpec]:
    """List the MoE kernels for an immutable ``kernel_shape`` tuple (both heuristic and tuned)."""
    kind = shape[0]
    eff_sm = (sm_major * 10) if sm_version is None else int(sm_version)
    store = get_store(sm_version=eff_sm, sm_count=sm_count)
    specs: list[KernelSpec] = []
    if kind == "gguf":
        _, fmt_13, fmt_2, hidden, inter, num_experts, direct_max_m, prefill_min_m, act = shape
        h_i, i_i, e_i = int(hidden), int(inter), int(num_experts)
        dm_i, pm_i = int(direct_max_m), int(prefill_min_m)
        w13_n = (2 * i_i) if act == "silu" else i_i
        act_kind = 1 if act == "silu" else 2
        row_list = _pass_rows(topk, e_i, rows)
        max_r = max(row_list, default=0)
        if store.has_exact_dense() and max_r > 0:
            extra_m = set(row_list)
            for k in (
                exact_moe_gguf_key(str(fmt_13), w13_n, h_i, topk, 0, False),
                exact_moe_gguf_key(str(fmt_2), h_i, i_i, topk, act_kind, True),
                exact_moe_pass_key("gguf", str(fmt_13), str(fmt_2), h_i, i_i, e_i, topk, str(act), torch.bfloat16),
            ):
                extra_m.update(store.exact_dense_rows(eff_sm, k, max_r))
            row_list = sorted(m for m in extra_m if m > 0)
        for m in row_list:
            base = plan_schedule(
                m=m, topk=topk, hidden=h_i, inter=i_i, e_local=e_i,
                fmt_13=str(fmt_13), fmt_2=str(fmt_2), sm_count=sm_count, sm_major=sm_major,
                direct_max_m=dm_i, prefill_min_m=pm_i,
                activation=str(act),  # type: ignore[arg-type]
            )
            res = resolve_schedule(
                m=m, topk=topk, hidden=h_i, inter=i_i, e_local=e_i,
                fmt_13=str(fmt_13), fmt_2=str(fmt_2), sm_count=sm_count, sm_major=sm_major,
                sm_version=eff_sm, direct_max_m=dm_i, prefill_min_m=pm_i,
                activation=str(act),  # type: ignore[arg-type]
            )
            for sched in (base,) if res == base else (base, res):
                specs += _gguf_pass_kernel_specs(
                    sched, [(str(fmt_13), w13_n, sched.sk13)], [(str(fmt_2), sched.sk2)]
                )
        return specs
    if kind == "exl3":
        (
            _, fmt_13, fmt_2, hidden, inter, num_experts,
            direct_max_m, prefill_min_m, act_dtype, shared_su13, act_raw,
        ) = shape
        act: Literal["silu", "clamped_relu2"] = str(act_raw)  # type: ignore[assignment]
        h_i, i_i, e_i = int(hidden), int(inter), int(num_experts)
        dm_i, pm_i = int(direct_max_m), int(prefill_min_m)
        w13_n = (2 * i_i) if act == "silu" else i_i
        act_kind = 1 if act == "silu" else 2
        row_list = _pass_rows(topk, e_i, rows)
        max_r = max(row_list, default=0)
        if store.has_exact_dense() and max_r > 0:
            extra_m = set(row_list)
            for k in (
                exact_moe_exl3_key(str(fmt_13), w13_n, h_i, topk, act_dtype, False, False, act_kind=0),
                exact_moe_exl3_key(str(fmt_2), h_i, i_i, topk, act_dtype, act_kind == 1, True, act_kind=act_kind),
                exact_moe_pass_key("exl3", str(fmt_13), str(fmt_2), h_i, i_i, e_i, topk, act, act_dtype),
            ):
                extra_m.update(store.exact_dense_rows(eff_sm, k, max_r))
            row_list = sorted(m for m in extra_m if m > 0)
        for m in row_list:
            base = plan_exl3_schedule(
                m=m, topk=topk, hidden=h_i, inter=i_i, e_local=e_i,
                fmt_13=str(fmt_13), fmt_2=str(fmt_2), sm_count=sm_count, sm_major=sm_major,
                direct_max_m=dm_i, prefill_min_m=pm_i, activation=act,
            )
            res = resolve_exl3_schedule(
                m=m, topk=topk, hidden=h_i, inter=i_i, e_local=e_i,
                fmt_13=str(fmt_13), fmt_2=str(fmt_2), sm_count=sm_count, sm_major=sm_major,
                sm_version=eff_sm, act_dtype=act_dtype, shared_su13=bool(shared_su13),
                direct_max_m=dm_i, prefill_min_m=pm_i, activation=act,
            )
            for sched in (base,) if res == base else (base, res):
                specs += _exl3_pass_kernel_specs(
                    sched, [(str(fmt_13), w13_n, sched.sk13)], [(str(fmt_2), sched.sk2)],
                    act_dtype=act_dtype, shared_su13=bool(shared_su13),
                )
        return specs
    if kind == "buckets_exl3_mr":
        (
            _, w13_fmts, down_fmts, hidden, inter, num_experts,
            direct_max_m, prefill_min_m, act_dtype, shared_su13, su_gate_eq_up,
        ) = shape
        h_i, i_i, e_i = int(hidden), int(inter), int(num_experts)
        dm_i, pm_i = int(direct_max_m), int(prefill_min_m)
        w13_t = tuple(str(f) for f in w13_fmts)  # type: ignore[union-attr]
        dn_t = tuple(str(f) for f in down_fmts)  # type: ignore[union-attr]
        rep_13 = _exl3_rep_fmt(w13_t)
        rep_2 = _exl3_rep_fmt(dn_t)
        for m in _pass_rows(topk, e_i, rows):
            sched = plan_exl3_schedule(
                m=m, topk=topk, hidden=h_i, inter=i_i, e_local=e_i,
                fmt_13=rep_13, fmt_2=rep_2, sm_count=sm_count, sm_major=sm_major,
                direct_max_m=dm_i, prefill_min_m=pm_i,
            )
            specs += _exl3_multirate_pass_kernel_specs(
                sched, w13_t, dn_t, act_dtype=act_dtype,
                shared_su13=bool(shared_su13), su_gate_eq_up=bool(su_gate_eq_up),
            )
        return specs
    if kind == "buckets":
        (
            _, family, buckets, hidden, inter, num_experts,
            direct_max_m, prefill_min_m, act_dtype, _shared_su13,
        ) = shape
        _require(family == "gguf", f"buckets kernel_shape only supports gguf, got {family!r}")
        h_i, i_i, e_i = int(hidden), int(inter), int(num_experts)
        dm_i, pm_i = int(direct_max_m), int(prefill_min_m)
        row_list = _pass_rows(topk, e_i, rows)
        max_r = max(row_list, default=0)
        if store.has_exact_dense() and max_r > 0:
            extra_m = set(row_list)
            for proj, proj_b in zip(BUCKET_PROJECTIONS, buckets, strict=True):
                sn, sk = (h_i, i_i) if proj == "down_proj" else (i_i, h_i)
                is_down = proj == "down_proj"
                for fmt, e_b in proj_b:
                    k = exact_moe_gguf_key(
                        fmt, sn, sk, topk, 1 if is_down else 0, False, e_local=e_b, num_experts=e_i
                    )
                    extra_m.update(store.exact_dense_rows(eff_sm, k, max_r))
            row_list = sorted(m for m in extra_m if m > 0)
        for m in row_list:
            for use_st in ((False, True) if store.has_exact_dense() else (False,)):
                sched = _plan_bucketed_schedule(
                    "gguf", buckets,
                    m=m, topk=topk, hidden=h_i, inter=i_i, num_experts=e_i,
                    sm_count=sm_count, sm_major=sm_major, sm_version=eff_sm,
                    direct_max_m=dm_i, prefill_min_m=pm_i,
                    use_store=use_st,
                )
                w13_gguf = []
                for proj, proj_b in zip(("gate_proj", "up_proj"), buckets[:2], strict=True):
                    for fmt, e_b in proj_b:
                        if sched.direct:
                            mb, tnb, ktb, skb, cpb = _resolve_bucket_decode_knobs(
                                proj, fmt, e_b, m, topk, sched.tn13, sched.mode, sched.kT,
                                sm_count, eff_sm, hidden=h_i, inter=i_i, num_experts=e_i,
                                use_store=use_st,
                            )
                            w13_gguf.append((fmt, i_i, skb, mb, tnb, ktb, cpb))
                        else:
                            w13_gguf.append((fmt, i_i, 1))
                w2_gguf = []
                for fmt, e_b in buckets[2]:
                    if sched.direct:
                        mb, tnb, ktb, skb, cpb = _resolve_bucket_decode_knobs(
                            "down_proj", fmt, e_b, m, topk, sched.tn2, sched.mode, sched.kT,
                            sm_count, eff_sm, hidden=h_i, inter=i_i, num_experts=e_i,
                            use_store=use_st,
                        )
                        w2_gguf.append((fmt, skb, mb, tnb, ktb, cpb))
                    else:
                        w2_gguf.append((fmt, 1))
                specs += _gguf_pass_kernel_specs(sched, w13_gguf, w2_gguf)
        return specs
    raise ValueError(f"unknown MoE kernel_shape kind {kind!r}")
