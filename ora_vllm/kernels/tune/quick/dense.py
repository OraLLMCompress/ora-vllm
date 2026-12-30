"""Dense GGUF and EXL3 exact-wire candidate generation and quick autotuning."""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.dense import (
    _DENSE_PREFILL_SHARED_KT,
    DENSE_DECODE_MAX_M,
    DENSE_MAX_DECODE_SPLIT_K,
    DENSE_MAX_PREFILL_SPLIT_K,
    DENSE_SCHEDULE_DEFAULT,
    VALID_DENSE_PREFILL_BF16_KTS,
    DenseExactWirePlan,
    launch_dense_exact_wire,
    legal_dense_schedules,
    plan_dense_exact_wire,
    validate_dense_exact_wire_plan,
)
from ora_vllm.kernels.exact_wire.dense_exl3 import (
    DENSE_EXL3_DECODE_KT,
    DENSE_EXL3_DECODE_MAX_M,
    DenseExl3Plan,
    dense_exl3_wave_chunk_m,
    launch_dense_exl3_exact_wire,
    plan_dense_exl3_exact_wire,
    validate_dense_exl3_plan,
)
from ora_vllm.kernels.exact_wire.dense_ws import dense_ws_fallback_reason
from ora_vllm.kernels.exact_wire.exl3_kernels import MAX_EXL3_SPLIT_K, VALID_EXL3_PREFILL_KTS
from ora_vllm.kernels.exact_wire.kernels import balanced_split_k
from ora_vllm.kernels.formats.exl3 import pack_exl3_exact_wire, resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, EXACT_WIRE_SPECS, ROWS
from ora_vllm.kernels.ops.routes import (
    EXL3_EXACT_GEMV,
    EXL3_EXACT_PREFILL,
    GGUF_EXACT_GEMV,
    GGUF_EXACT_PREFILL,
    GGUF_EXACT_SCRATCH_INT8,
    dense_scratch_min_m,
    exl3_exact_prefill_mode,
    exl3_exact_route,
    gguf_exact_prefill_mode,
    gguf_exact_route,
)
from ora_vllm.kernels.tune.quick.cells import DEFAULT_M_GRID, MMA_TOL, TuneCell
from ora_vllm.kernels.tune.quick.synthetic import _synthetic_gguf_wire
from ora_vllm.kernels.tune.quick.timing import _abba_confirm, _rel_l2, _time_graphed_l2_cold
from ora_vllm.kernels.tune.store import TuningStore, exact_dense_key, exact_exl3_key

logger = logging.getLogger("ora_vllm.tune.quick")

_PlanT = TypeVar("_PlanT")
_GGUF_DECODE_RAW_SPLITS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16)
_GGUF_PREFILL_RAW_SPLITS: tuple[int, ...] = (1, 2, 3, 4, 6, 8)
_EXL3_RAW_SPLITS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def _split_k_pool(
    k_chunks: int,
    raw_splits: Iterable[int],
    cap: int,
) -> tuple[set[int], list[int]]:
    """Return ``(balanced_reps, all_legal_splits)`` bounded by ``min(k_chunks, cap)``."""
    hi = min(int(k_chunks), int(cap))
    legal_raw = {int(sk) for sk in raw_splits if 1 <= int(sk) <= hi}
    balanced = {balanced_split_k(k_chunks, sk, hi) for sk in legal_raw}
    return balanced, sorted(legal_raw | balanced)


def _kt_dist(kt: int, base_kt_idx: int, kt_order: Sequence[int]) -> int:
    return abs(kt_order.index(kt) - base_kt_idx) if kt in kt_order else len(kt_order)


def _round_robin(groups: Sequence[Sequence[_PlanT]]) -> list[_PlanT]:
    out: list[_PlanT] = []
    max_len = max((len(g) for g in groups), default=0)
    for idx in range(max_len):
        for g in groups:
            if idx < len(g):
                out.append(g[idx])
    return out


def _prioritize_groups(
    stages: Sequence[tuple[Iterable[_PlanT], int | None]],
) -> list[_PlanT]:
    ordered: list[_PlanT] = []
    picked: set[_PlanT] = set()
    for items, limit in stages:
        added = 0
        for item in items:
            if item in picked:
                continue
            picked.add(item)
            ordered.append(item)
            added += 1
            if limit is not None and added >= limit:
                break
    return ordered


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _dense_m_grid(cell: TuneCell, m_grid: Sequence[int], arch: Arch) -> list[int]:
    """Return the M values served by the fused dense exact-wire kernel for ``cell`` on ``arch``."""
    if cell.family == "gguf":
        fmt_canon = EXACT_WIRE_SPECS[cell.fmt.strip().upper()].name
        prefill_mode = gguf_exact_prefill_mode(allow_int8=cell.allow_scratch is not False)
        if prefill_mode != "bf16" and dense_ws_fallback_reason("int8", cell.shape_n, cell.shape_k) is not None:
            if (
                gguf_exact_route(
                    dense_scratch_min_m("int8", arch.sm_version),
                    fmt_canon,
                    "mma",
                    prefill_mode=prefill_mode,
                    arch=arch,
                    shape_k=cell.shape_k,
                    allow_scratch=cell.allow_scratch,
                )
                == GGUF_EXACT_SCRATCH_INT8
            ):
                prefill_mode = "bf16"
        out: list[int] = []
        for raw_m in m_grid:
            if raw_m <= 0 or raw_m in out:
                continue
            route = gguf_exact_route(
                raw_m,
                fmt_canon,
                "mma",
                prefill_mode=prefill_mode,
                arch=arch,
                shape_k=cell.shape_k,
                allow_scratch=cell.allow_scratch,
            )
            if route in (GGUF_EXACT_GEMV, GGUF_EXACT_PREFILL):
                out.append(raw_m)
        return out

    if cell.family == "exl3":
        spec = resolve_exl3_spec(cell.fmt)
        exl3_mode = exl3_exact_prefill_mode()
        out = []
        seen: set[int] = set()
        for raw_m in m_grid:
            if raw_m <= 0:
                continue
            route = exl3_exact_route(
                raw_m,
                exl3_mode,
                arch=arch,
                shape_k=cell.shape_k,
                allow_scratch=cell.allow_scratch,
            )
            if route not in (EXL3_EXACT_GEMV, EXL3_EXACT_PREFILL):
                continue
            if raw_m <= DENSE_EXL3_DECODE_MAX_M:
                chunks: tuple[int, ...] = (raw_m,)
            else:
                cm = dense_exl3_wave_chunk_m(
                    spec.name, raw_m, cell.shape_n, cell.shape_k, arch.num_sms, arch.sm_version
                )
                rem = raw_m % cm
                chunks = (cm, rem) if rem > 0 else (cm,)
            for cm_i in chunks:
                if cm_i not in seen:
                    seen.add(cm_i)
                    out.append(cm_i)
        return out

    raise ValueError(f"Unsupported tune cell family {cell.family!r}")


def _gguf_candidates(
    fmt: str,
    m: int,
    wire_n: int,
    shape_k: int,
    base: DenseExactWirePlan,
    sm_count: int,
    sm_version: int,
) -> list[DenseExactWirePlan]:
    """Generate and deterministically prioritize legal GGUF exact-wire tuning plans.

    Prefill candidates stay on ``DENSE_SCHEDULE_DEFAULT``; legal schedule presets are evaluated
    as a second stage on the winning tile/split geometry inside :func:`tune_cell`.
    """
    spec = EXACT_WIRE_SPECS[fmt.upper()]
    k_chunks = shape_k // CHUNK_K
    default_copies = spec.default_p1_copies
    valid: list[DenseExactWirePlan] = []
    seen: set[DenseExactWirePlan] = {base}

    def _collect(plan: DenseExactWirePlan) -> None:
        if plan in seen:
            return
        if (
            validate_dense_exact_wire_plan(
                plan,
                fmt_name=fmt,
                m=m,
                wire_n=wire_n,
                shape_k=shape_k,
                sm_count=sm_count,
                sm_version=sm_version,
            )
            is not None
        ):
            return
        seen.add(plan)
        valid.append(plan)

    if m <= DENSE_DECODE_MAX_M:
        raw_splits = (*_GGUF_DECODE_RAW_SPLITS, base.split_k, max(1, base.split_k - 1), base.split_k + 1)
        balanced_sk, all_sk = _split_k_pool(k_chunks, raw_splits, DENSE_MAX_DECODE_SPLIT_K)
        mode_kt_pairs = tuple(dict.fromkeys(((2, 2), (0, 8), (base.mode, base.kT))))
        for mode, kt in mode_kt_pairs:
            tile_ns = (
                ((64, 128, 256) if sm_version >= 120 else (32, 64, 128, 256))
                if mode == 0
                else ((64, 128) if sm_version >= 120 else (32, 64, 128))
            )
            for tn in tile_ns:
                if wire_n % tn == 0:
                    for sk in all_sk:
                        _collect(DenseExactWirePlan("decode", mode, tn, kt, sk, default_copies))

        def _sk_key(p: DenseExactWirePlan) -> tuple[int, int]:
            return (abs(p.split_k - base.split_k), p.split_k)

        g0 = sorted(
            (p for p in valid if (p.mode, p.kT) == (base.mode, base.kT) and p.tile_n == base.tile_n and p.split_k in balanced_sk),
            key=_sk_key,
        )
        alt_tns = sorted(
            {p.tile_n for p in valid if (p.mode, p.kT) == (base.mode, base.kT) and p.tile_n != base.tile_n},
            key=lambda tn: (tn != 256, abs(tn - base.tile_n), tn),
        )
        g1 = _round_robin([
            sorted(
                (p for p in valid if (p.mode, p.kT) == (base.mode, base.kT) and p.tile_n == tn and p.split_k in balanced_sk),
                key=_sk_key,
            )
            for tn in alt_tns
        ])
        g2_groups: list[list[DenseExactWirePlan]] = []
        for mk in mode_kt_pairs:
            if mk == (base.mode, base.kT):
                continue
            mk_tns = sorted(
                {p.tile_n for p in valid if (p.mode, p.kT) == mk},
                key=lambda tn: (tn != base.tile_n, tn != 256, abs(tn - base.tile_n), tn),
            )
            for tn in mk_tns:
                g2_groups.append(
                    sorted(
                        (p for p in valid if (p.mode, p.kT) == mk and p.tile_n == tn and p.split_k in balanced_sk),
                        key=_sk_key,
                    )
                )
        g3 = sorted(
            valid,
            key=lambda p: (
                int(p.split_k not in balanced_sk),
                int((p.mode, p.kT) != (base.mode, base.kT)) + int(p.tile_n != base.tile_n) + int(p.split_k != base.split_k),
                int((p.mode, p.kT) != (base.mode, base.kT)),
                int(p.tile_n != base.tile_n),
                abs(p.split_k - base.split_k),
                p.tile_n,
                p.mode,
                p.kT,
                p.split_k,
            ),
        )
        return _prioritize_groups(((g0, 4), (g1, 4), (_round_robin(g2_groups), 4), (g3, None)))

    # Prefill (M > DENSE_DECODE_MAX_M): geometry and split_k in Stage 1, schedules in Stage 2.
    raw_splits = (*_GGUF_PREFILL_RAW_SPLITS, base.split_k, max(1, base.split_k - 1), base.split_k + 1)
    balanced_sk, all_sk = _split_k_pool(k_chunks, raw_splits, DENSE_MAX_PREFILL_SPLIT_K)
    kt_order = list(VALID_DENSE_PREFILL_BF16_KTS)
    base_kt_idx = kt_order.index(base.kT) if base.kT in kt_order else 0

    for kt in VALID_DENSE_PREFILL_BF16_KTS:
        tile_ns = (128,) if kt == _DENSE_PREFILL_SHARED_KT else (64, 128, 256)
        for tn in tile_ns:
            if wire_n % tn == 0:
                for sk in all_sk:
                    _collect(DenseExactWirePlan("prefill", 0, tn, kt, sk, default_copies, DENSE_SCHEDULE_DEFAULT))

    def _sk_key(p: DenseExactWirePlan) -> tuple[int, int]:
        return (abs(p.split_k - base.split_k), p.split_k)

    g0 = sorted(
        (p for p in valid if p.tile_n == base.tile_n and p.kT == base.kT and p.split_k in balanced_sk),
        key=_sk_key,
    )
    alt_tns = sorted(
        {p.tile_n for p in valid if p.kT == base.kT and p.tile_n != base.tile_n},
        key=lambda tn: (tn != 256, abs(tn - base.tile_n), tn),
    )
    g1_groups = [
        sorted(
            (p for p in valid if p.kT == base.kT and p.tile_n == tn and p.split_k in balanced_sk),
            key=_sk_key,
        )
        for tn in alt_tns
    ]
    # Shared-tile base (kT=256) only allows tile_n=128; still reserve a legal 256-wide option at the nearest kT.
    if not g1_groups:
        wide_fallback = sorted(
            (p for p in valid if p.tile_n == 256 and p.split_k in balanced_sk),
            key=lambda p: (_kt_dist(p.kT, base_kt_idx, kt_order), abs(p.split_k - base.split_k), p.kT, p.split_k),
        )
        if wide_fallback:
            g1_groups.append(wide_fallback[:2])
    alt_kts = sorted({p.kT for p in valid if p.kT != base.kT}, key=lambda kt: (_kt_dist(kt, base_kt_idx, kt_order), kt))
    g2_groups = [
        sorted(
            (p for p in valid if p.kT == kt and p.split_k in balanced_sk),
            key=lambda p, _tn=(128 if kt == _DENSE_PREFILL_SHARED_KT else base.tile_n): (
                p.tile_n != _tn,
                abs(p.split_k - base.split_k),
                p.tile_n,
                p.split_k,
            ),
        )
        for kt in alt_kts
    ]
    g3 = sorted(
        valid,
        key=lambda p: (
            int(p.split_k not in balanced_sk),
            int(_kt_dist(p.kT, base_kt_idx, kt_order) > 0) + int(p.tile_n != base.tile_n) + int(p.split_k != base.split_k),
            _kt_dist(p.kT, base_kt_idx, kt_order),
            int(p.tile_n != base.tile_n),
            abs(p.split_k - base.split_k),
            p.tile_n,
            p.kT,
            p.split_k,
        ),
    )
    return _prioritize_groups(((g0, 4), (_round_robin(g1_groups), 4), (_round_robin(g2_groups), 4), (g3, None)))


def _exl3_candidates(
    m: int, shape_n: int, shape_k: int, base: DenseExl3Plan, sm_count: int, sm_version: int
) -> list[DenseExl3Plan]:
    """Generate and deterministically prioritize legal EXL3 exact-wire tuning plans."""
    valid: list[DenseExl3Plan] = []
    seen: set[DenseExl3Plan] = {base}
    k_chunks = shape_k // CHUNK_K
    raw_splits = (*_EXL3_RAW_SPLITS, base.split_k, max(1, base.split_k - 1), base.split_k + 1)

    def _collect(plan: DenseExl3Plan) -> None:
        if plan in seen:
            return
        if (
            validate_dense_exl3_plan(
                plan,
                m=m,
                shape_n=shape_n,
                shape_k=shape_k,
                sm_count=sm_count,
                sm_version=sm_version,
            )
            is not None
        ):
            return
        seen.add(plan)
        valid.append(plan)

    if m <= DENSE_EXL3_DECODE_MAX_M:
        balanced_sk, all_sk = _split_k_pool(k_chunks, raw_splits, MAX_EXL3_SPLIT_K)
        direct = m == 1
        for sk in all_sk:
            _collect(DenseExl3Plan("decode", direct=direct, kT=DENSE_EXL3_DECODE_KT, split_k=sk))
        valid.sort(key=lambda p: (p.split_k not in balanced_sk, abs(p.split_k - base.split_k), p.split_k))
        return valid

    balanced_sk, all_sk = _split_k_pool(k_chunks, raw_splits, k_chunks)
    kt_order = list(VALID_EXL3_PREFILL_KTS)
    base_kt_idx = kt_order.index(base.kT) if base.kT in kt_order else 0

    for kt in VALID_EXL3_PREFILL_KTS:
        for sk in all_sk:
            _collect(DenseExl3Plan("prefill", direct=False, kT=kt, split_k=sk))

    g0 = sorted(
        (p for p in valid if p.kT == base.kT and p.split_k in balanced_sk),
        key=lambda p: (abs(p.split_k - base.split_k), p.split_k),
    )
    alt_kts = sorted({p.kT for p in valid if p.kT != base.kT}, key=lambda kt: (_kt_dist(kt, base_kt_idx, kt_order), kt))
    g1_groups = [
        sorted(
            (p for p in valid if p.kT == kt and p.split_k in balanced_sk),
            key=lambda p: (abs(p.split_k - base.split_k), p.split_k),
        )
        for kt in alt_kts
    ]
    g2 = sorted(
        valid,
        key=lambda p: (
            p.split_k not in balanced_sk,
            _kt_dist(p.kT, base_kt_idx, kt_order),
            abs(p.split_k - base.split_k),
            p.kT,
            p.split_k,
        ),
    )
    return _prioritize_groups(((g0, 6), (_round_robin(g1_groups), 6), (g2, None)))


def _tune_m_point(
    *,
    label: str,
    m: int,
    base: _PlanT,
    cands: Sequence[_PlanT],
    run_once: Callable[[_PlanT], torch.Tensor],
    make_timer: Callable[[_PlanT], Callable[[], float]],
    min_gain: float,
    deadline: float | None,
    stage2_cands: Callable[[_PlanT], Sequence[_PlanT]] | None = None,
) -> tuple[_PlanT, float, float] | None:
    """Validate, time, optionally Stage-2 refine, and ABBA-confirm one dense M point."""
    if _deadline_expired(deadline):
        return None
    ref = run_once(base).clone()

    def _filter_valid(plans: Sequence[_PlanT]) -> list[_PlanT]:
        ok_plans: list[_PlanT] = []
        for p in plans:
            if _deadline_expired(deadline):
                break
            try:
                err = _rel_l2(run_once(p), ref)
                if err <= MMA_TOL:
                    ok_plans.append(p)
                else:
                    logger.debug("%s M=%d: rejecting candidate %s (rel_l2=%.4g > %.4g)", label, m, p, err, MMA_TOL)
            except Exception as exc:
                logger.debug("%s M=%d: skipping candidate %s (%s)", label, m, p, exc)
        return ok_plans

    valid_cands = _filter_valid(cands)
    if _deadline_expired(deadline) or (not valid_cands and stage2_cands is None):
        return None

    base_timer = make_timer(base)
    base_us = base_timer()
    best_p, best_us = base, base_us
    for p in valid_cands:
        if _deadline_expired(deadline):
            return None
        cand_us = make_timer(p)()
        if cand_us < best_us:
            best_p, best_us = p, cand_us

    if stage2_cands is not None and not _deadline_expired(deadline):
        extra = _filter_valid(stage2_cands(best_p))
        for p in extra:
            if _deadline_expired(deadline):
                return None
            cand_us = make_timer(p)()
            if cand_us < best_us:
                best_p, best_us = p, cand_us

    if best_p == base or _deadline_expired(deadline):
        return None
    ok, gain, drift = _abba_confirm(
        base_timer, make_timer(best_p), min_gain=min_gain, deadline=deadline
    )
    if not ok or _deadline_expired(deadline):
        return None
    return best_p, gain, drift


def tune_cell(
    cell: TuneCell,
    store: TuningStore,
    *,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    min_gain: float = 0.015,
    max_candidates: int = 12,
    device_index: int = 0,
    deadline: float | None = None,
) -> dict[int, dict[str, Any]]:
    """Tune one dense exact-wire cell across ``m_grid`` and record confirmed winners in ``store``."""
    device = torch.device("cuda", device_index)
    arch = Arch.of(device_index)
    wire_n = ((cell.shape_n + ROWS - 1) // ROWS) * ROWS
    eff_m_grid = _dense_m_grid(cell, m_grid, arch)
    winners: dict[int, dict[str, Any]] = {}
    if not eff_m_grid:
        return winners

    if cell.family == "gguf":
        fmt_canon = EXACT_WIRE_SPECS[cell.fmt.strip().upper()].name
        wire0, dscale0 = _synthetic_gguf_wire(fmt_canon, wire_n, cell.shape_k, device)
        key = exact_dense_key(fmt_canon, wire_n, cell.shape_k)
        bytes_per_copy = wire0.nbytes + (0 if dscale0 is None else dscale0.nbytes)
        l2_bytes = int(getattr(torch.cuda.get_device_properties(device_index), "L2_cache_size", 96 * 1024 * 1024))
        l2_target = max(64 * 1024 * 1024, 2 * l2_bytes)
        num_slots = max(2, min(8, int((l2_target + bytes_per_copy - 1) // max(bytes_per_copy, 1))))
        wires = [wire0] + [wire0.clone() for _ in range(num_slots - 1)]
        dscales = [dscale0] + [None if dscale0 is None else dscale0.clone() for _ in range(num_slots - 1)]

        for m in eff_m_grid:
            if _deadline_expired(deadline):
                break
            base = plan_dense_exact_wire(fmt_canon, m, wire_n, cell.shape_k, arch.num_sms, arch.sm_version)
            cands = _gguf_candidates(
                fmt_canon, m, wire_n, cell.shape_k, base, arch.num_sms, arch.sm_version
            )[:max_candidates]
            xs = [torch.randn(m, cell.shape_k, device=device, dtype=cell.act_dtype) * 0.25 for _ in range(num_slots)]
            ys = [torch.empty(m, cell.shape_n, device=device, dtype=cell.act_dtype) for _ in range(num_slots)]

            def _run_gguf(plan: DenseExactWirePlan, _xs=xs) -> torch.Tensor:
                return launch_dense_exact_wire(
                    _xs[0], wires[0], dscales[0], fmt_name=fmt_canon, valid_n=cell.shape_n, plan=plan, allow_scratch=False
                )

            def _make_gguf_timer(
                plan: DenseExactWirePlan, _xs=xs, _ys=ys
            ) -> Callable[[], float]:
                def _run() -> float:
                    return _time_graphed_l2_cold(
                        lambda i: lambda: launch_dense_exact_wire(
                            _xs[i],
                            wires[i],
                            dscales[i],
                            fmt_name=fmt_canon,
                            valid_n=cell.shape_n,
                            out=_ys[i],
                            plan=plan,
                            allow_scratch=False,
                        ),
                        num_slots=num_slots,
                        device=device,
                    )

                return _run

            def _gguf_stage2(win: DenseExactWirePlan, _m: int = m) -> list[DenseExactWirePlan]:
                if win.kind != "prefill":
                    return []
                out_s2: list[DenseExactWirePlan] = []
                for sched in legal_dense_schedules(fmt_canon, "prefill", win.tile_n, win.kT, win.copies):
                    if sched == win.schedule:
                        continue
                    cand = dataclasses.replace(win, schedule=sched)
                    if (
                        validate_dense_exact_wire_plan(
                            cand,
                            fmt_name=fmt_canon,
                            m=_m,
                            wire_n=wire_n,
                            shape_k=cell.shape_k,
                            sm_count=arch.num_sms,
                            sm_version=arch.sm_version,
                        )
                        is None
                    ):
                        out_s2.append(cand)
                return out_s2

            stage2_cb = _gguf_stage2 if base.kind == "prefill" else None
            if not cands and stage2_cb is None:
                continue
            res = _tune_m_point(
                label=f"gguf:{fmt_canon}:{cell.shape_n}x{cell.shape_k}",
                m=m,
                base=base,
                cands=cands,
                run_once=_run_gguf,
                make_timer=_make_gguf_timer,
                min_gain=min_gain,
                deadline=deadline,
                stage2_cands=stage2_cb,
            )
            if res is not None:
                best_p, gain, drift = res
                knobs = dataclasses.asdict(best_p)
                store.put_exact_dense(arch.sm_version, key, m, knobs)
                winners[m] = {"plan": knobs, "gain": round(gain, 4), "drift": round(drift, 4)}
    elif cell.family == "exl3":
        spec = resolve_exl3_spec(cell.fmt)
        fmt_canon = spec.name
        words = 16 * spec.k2 // 2
        g = torch.Generator(device="cpu").manual_seed(17)
        trellis = torch.randint(-32768, 32768, (cell.shape_k // 16, cell.shape_n // 16, words), dtype=torch.int16, generator=g).to(device)
        wire0 = pack_exl3_exact_wire(trellis, spec.k2)
        su0 = torch.ones(cell.shape_k, device=device, dtype=torch.float16) * 0.25
        sv0 = torch.ones(cell.shape_n, device=device, dtype=torch.float16) * 0.25
        key = exact_exl3_key(fmt_canon, cell.shape_n, cell.shape_k, cell.act_dtype)
        num_slots = 3
        wires = [wire0] + [wire0.clone() for _ in range(num_slots - 1)]
        sus = [su0] + [su0.clone() for _ in range(num_slots - 1)]
        svs = [sv0] + [sv0.clone() for _ in range(num_slots - 1)]

        for m in eff_m_grid:
            if _deadline_expired(deadline):
                break
            base = plan_dense_exl3_exact_wire(fmt_canon, m, cell.shape_n, cell.shape_k, arch.num_sms, arch.sm_version)
            cands = _exl3_candidates(
                m, cell.shape_n, cell.shape_k, base, arch.num_sms, arch.sm_version
            )[:max_candidates]
            if not cands:
                continue
            xs = [torch.randn(m, cell.shape_k, device=device, dtype=cell.act_dtype) * 0.25 for _ in range(num_slots)]
            ys = [torch.empty(m, cell.shape_n, device=device, dtype=cell.act_dtype) for _ in range(num_slots)]

            def _run_exl3(plan: DenseExl3Plan, _xs=xs) -> torch.Tensor:
                return launch_dense_exl3_exact_wire(
                    _xs[0], wires[0], sus[0], svs[0], fmt_name=fmt_canon, plan=plan
                )

            def _make_exl3_timer(
                plan: DenseExl3Plan, _xs=xs, _ys=ys
            ) -> Callable[[], float]:
                def _run() -> float:
                    return _time_graphed_l2_cold(
                        lambda i: lambda: launch_dense_exl3_exact_wire(
                            _xs[i], wires[i], sus[i], svs[i], fmt_name=fmt_canon, out=_ys[i], plan=plan
                        ),
                        num_slots=num_slots,
                        device=device,
                    )

                return _run

            res = _tune_m_point(
                label=f"exl3:{fmt_canon}:{cell.shape_n}x{cell.shape_k}",
                m=m,
                base=base,
                cands=cands,
                run_once=_run_exl3,
                make_timer=_make_exl3_timer,
                min_gain=min_gain,
                deadline=deadline,
            )
            if res is not None:
                best_p, gain, drift = res
                knobs = dataclasses.asdict(best_p)
                store.put_exact_dense(arch.sm_version, key, m, knobs)
                winners[m] = {"plan": knobs, "gain": round(gain, 4), "drift": round(drift, 4)}
    else:
        raise ValueError(f"Unsupported tune cell family {cell.family!r}")

    return winners
