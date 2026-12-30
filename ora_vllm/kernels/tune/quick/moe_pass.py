"""Grouped and prefill MoE pass candidate generation and quick autotuning."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.exl3_kernels import VALID_EXL3_PREFILL_KTS
from ora_vllm.kernels.exact_wire.kernels import VALID_MODE0_KTS, VALID_PREFILL_BF16_KTS
from ora_vllm.kernels.exact_wire.moe import (
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_EXL3_DIRECT_MAX_M,
    DEFAULT_PREFILL_MIN_M,
    ExactWireSchedule,
    Exl3ExactMoeExperts,
    Exl3ExactMoeWorkspace,
    GgufExactMoeExperts,
    GgufExactMoeWorkspace,
    max_pass_tokens,
    plan_exl3_schedule,
    plan_schedule,
    validate_moe_pass_knobs,
)
from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, EXACT_WIRE_SPECS, ROWS
from ora_vllm.kernels.tune.quick.cells import DEFAULT_M_GRID, MMA_TOL, MoePassTuneCell
from ora_vllm.kernels.tune.quick.synthetic import _synthetic_moe_exl3_wire, _synthetic_moe_gguf_wire
from ora_vllm.kernels.tune.quick.timing import (
    _abba_confirm,
    _rel_l2,
    _time_graphed_l2_cold,
)
from ora_vllm.kernels.tune.store import TuningStore, exact_moe_pass_key

logger = logging.getLogger("ora_vllm.tune.quick")

def _moe_pass_candidates(
    cell: MoePassTuneCell,
    m: int,
    base: ExactWireSchedule,
    sm_major: int,
    direct_max_m: int,
    prefill_min_m: int,
) -> list[tuple[dict[str, Any], ExactWireSchedule]]:
    out: list[tuple[dict[str, Any], ExactWireSchedule]] = []
    seen = {base}
    if cell.family == "gguf":
        sp13 = EXACT_WIRE_SPECS[cell.fmt_13.upper()]
        sp2 = EXACT_WIRE_SPECS[cell.fmt_2.upper()]
        cp13_def = sp13.default_p1_copies if sp13.needs_table else 0
        cp2_def = sp2.default_p1_copies if sp2.needs_table else 0
        w13_n = (2 * cell.inter) if cell.activation == "silu" else cell.inter
        raw_cands: list[dict[str, Any]] = []
        if m >= prefill_min_m:
            for kt in VALID_PREFILL_BF16_KTS:
                for tn13 in (128, 256):
                    if w13_n % tn13 != 0:
                        continue
                    for tn2 in (128, 256):
                        if cell.hidden % tn2 != 0:
                            continue
                        raw_cands.append(
                            {"engine": "prefill_bf16", "kT": kt, "tn13": tn13, "tn2": tn2, "cp13": cp13_def, "cp2": cp2_def}
                        )
        else:
            for mode, kts, tns in ((2, (2,), (64, 128)), (0, VALID_MODE0_KTS[:3], (64, 128))):
                for kt in kts:
                    for tn13 in tns:
                        if w13_n % tn13 != 0:
                            continue
                        for tn2 in tns:
                            if cell.hidden % tn2 != 0:
                                continue
                            raw_cands.append(
                                {"engine": "p1_grouped", "mode": mode, "kT": kt, "tn13": tn13, "tn2": tn2, "cp13": cp13_def, "cp2": cp2_def}
                            )
        for kb in raw_cands:
            sched = validate_moe_pass_knobs(
                kb,
                family="gguf",
                m=m,
                topk=cell.topk,
                hidden=cell.hidden,
                inter=cell.inter,
                e_local=cell.e_local,
                fmt_13=cell.fmt_13,
                fmt_2=cell.fmt_2,
                sm_major=sm_major,
                direct_max_m=direct_max_m,
                prefill_min_m=prefill_min_m,
                activation=cell.activation,  # type: ignore[arg-type]
            )
            if sched is not None and sched not in seen:
                seen.add(sched)
                out.append((kb, sched))
    elif cell.family == "exl3":
        w13_n = (2 * cell.inter) if cell.activation == "silu" else cell.inter
        raw_cands = []
        if m >= prefill_min_m:
            for kt in VALID_EXL3_PREFILL_KTS:
                for tn13 in (128, 256):
                    if w13_n % tn13 != 0:
                        continue
                    for tn2 in (128, 256):
                        if cell.hidden % tn2 != 0:
                            continue
                        raw_cands.append({"engine": "prefill_exl3", "kT": kt, "tn13": tn13, "tn2": tn2})
        else:
            for kt in (8, 16, 32):
                for pre_had in (False, True):
                    raw_cands.append(
                        {"engine": "p1_grouped", "kT": kt, "tn13": 128, "tn2": 128, "pre_had": pre_had}
                    )
        for kb in raw_cands:
            sched = validate_moe_pass_knobs(
                kb,
                family="exl3",
                m=m,
                topk=cell.topk,
                hidden=cell.hidden,
                inter=cell.inter,
                e_local=cell.e_local,
                fmt_13=cell.fmt_13,
                fmt_2=cell.fmt_2,
                sm_major=sm_major,
                direct_max_m=direct_max_m,
                prefill_min_m=prefill_min_m,
                activation=cell.activation,  # type: ignore[arg-type]
                act_dtype=cell.act_dtype,
                shared_su13=cell.shared_su13,
            )
            if sched is not None and sched not in seen:
                seen.add(sched)
                out.append((kb, sched))
    return out


def tune_moe_pass_cell(
    cell: MoePassTuneCell,
    store: TuningStore,
    *,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    min_gain: float = 0.015,
    max_candidates: int = 12,
    device_index: int = 0,
    deadline: float | None = None,
) -> dict[int, dict[str, Any]]:
    """Tune grouped/prefill MoE pass schedules (``M > direct_max_m``)."""
    device = torch.device("cuda", device_index)
    arch = Arch.of(device_index)
    direct_max_m = DEFAULT_DIRECT_MAX_M if cell.family == "gguf" else DEFAULT_EXL3_DIRECT_MAX_M
    prefill_min_m = DEFAULT_PREFILL_MIN_M
    pass_cap = max_pass_tokens(cell.topk, cell.e_local)
    pass_ms = sorted({min(m, pass_cap) for m in m_grid if m > direct_max_m and min(m, pass_cap) > direct_max_m})
    if not pass_ms:
        return {}

    # Skip gracefully if even 1 full synthetic layer would exceed 30% of free GPU VRAM.
    free_b, _ = torch.cuda.mem_get_info(device)
    w13_n = (2 * cell.inter) if cell.activation == "silu" else cell.inter
    if cell.family == "gguf":
        sp13 = EXACT_WIRE_SPECS[cell.fmt_13.upper()]
        sp2 = EXACT_WIRE_SPECS[cell.fmt_2.upper()]
        est_b = cell.e_local * (
            (w13_n // ROWS) * (cell.hidden // CHUNK_K) * sp13.words * ROWS * 4
            + (cell.hidden // ROWS) * (cell.inter // CHUNK_K) * sp2.words * ROWS * 4
        )
    else:
        sp13_e = resolve_exl3_spec(cell.fmt_13)
        sp2_e = resolve_exl3_spec(cell.fmt_2)
        est_b = cell.e_local * (
            (w13_n // ROWS) * (cell.hidden // CHUNK_K) * sp13_e.words * ROWS * 4
            + (cell.hidden // ROWS) * (cell.inter // CHUNK_K) * sp2_e.words * ROWS * 4
        )
    if est_b > int(0.30 * free_b):
        logger.warning(
            "ora-vllm tune: skipping MoE pass cell %s (%s/%s E=%d): est %.1f MiB > 30%% of free VRAM (%.1f MiB)",
            cell.family, cell.fmt_13, cell.fmt_2, cell.e_local, est_b / (1024**2), free_b / (1024**2),
        )
        return {}

    winners: dict[int, dict[str, Any]] = {}
    key = exact_moe_pass_key(
        cell.family,
        cell.fmt_13,
        cell.fmt_2,
        cell.hidden,
        cell.inter,
        cell.e_local,
        cell.topk,
        cell.activation,
        cell.act_dtype,
    )
    if cell.family == "gguf":
        w13, ds13 = _synthetic_moe_gguf_wire(cell.fmt_13, cell.e_local, w13_n, cell.hidden, device, seed=31)
        w2, ds2 = _synthetic_moe_gguf_wire(cell.fmt_2, cell.e_local, cell.hidden, cell.inter, device, seed=37)
        experts: GgufExactMoeExperts | Exl3ExactMoeExperts = GgufExactMoeExperts(
            fmt_13=cell.fmt_13,
            fmt_2=cell.fmt_2,
            wire13=w13,
            dscale13=ds13,
            wire2=w2,
            dscale2=ds2,
            hidden=cell.hidden,
            inter=cell.inter,
            num_experts=cell.e_local,
            clamp_limit=10.0 if cell.activation == "clamped_relu2" else 0.0,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=cell.activation,  # type: ignore[arg-type]
        )
        experts.prewarm_tables()
    else:
        w13, su13, sv13 = _synthetic_moe_exl3_wire(cell.fmt_13, cell.e_local, w13_n, cell.hidden, device, seed=31)
        w2, su2, sv2 = _synthetic_moe_exl3_wire(cell.fmt_2, cell.e_local, cell.hidden, cell.inter, device, seed=37)
        experts = Exl3ExactMoeExperts(
            fmt_13=cell.fmt_13,
            fmt_2=cell.fmt_2,
            wire13=w13,
            su13=su13[0] if cell.shared_su13 else su13,
            sv13=sv13,
            wire2=w2,
            su2=su2,
            sv2=sv2,
            hidden=cell.hidden,
            inter=cell.inter,
            num_experts=cell.e_local,
            act_dtype=cell.act_dtype,
            clamp_limit=10.0 if cell.activation == "clamped_relu2" else 0.0,
            direct_max_m=direct_max_m,
            prefill_min_m=prefill_min_m,
            activation=cell.activation,  # type: ignore[arg-type]
        )

    num_slots = 3
    for m in pass_ms:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if cell.family == "gguf":
            base = plan_schedule(
                m=m, topk=cell.topk, hidden=cell.hidden, inter=cell.inter, e_local=cell.e_local,
                fmt_13=cell.fmt_13, fmt_2=cell.fmt_2, sm_count=arch.num_sms, sm_major=arch.sm_major,
                direct_max_m=direct_max_m, prefill_min_m=prefill_min_m,
                activation=cell.activation,  # type: ignore[arg-type]
            )
            ws: GgufExactMoeWorkspace | Exl3ExactMoeWorkspace = GgufExactMoeWorkspace.allocate(
                hidden=cell.hidden, inter=cell.inter, topk=cell.topk, e_local=cell.e_local,
                max_tokens=m, device=device, direct_max_m=direct_max_m, prefill_min_m=prefill_min_m,
                activation=cell.activation,  # type: ignore[arg-type]
            )
        else:
            base = plan_exl3_schedule(
                m=m, topk=cell.topk, hidden=cell.hidden, inter=cell.inter, e_local=cell.e_local,
                fmt_13=cell.fmt_13, fmt_2=cell.fmt_2, sm_count=arch.num_sms, sm_major=arch.sm_major,
                direct_max_m=direct_max_m, prefill_min_m=prefill_min_m,
                activation=cell.activation,  # type: ignore[arg-type]
            )
            ws = Exl3ExactMoeWorkspace.allocate(
                hidden=cell.hidden, inter=cell.inter, topk=cell.topk, e_local=cell.e_local,
                max_tokens=m, device=device, act_dtype=cell.act_dtype, shared_su13=cell.shared_su13,
                direct_max_m=direct_max_m, prefill_min_m=prefill_min_m,
                activation=cell.activation,  # type: ignore[arg-type]
            )
        cands = _moe_pass_candidates(cell, m, base, arch.sm_major, direct_max_m, prefill_min_m)[:max_candidates]
        if not cands:
            continue

        xs = [torch.randn(m, cell.hidden, device=device, dtype=cell.act_dtype) * 0.25 for _ in range(num_slots)]
        ids_list = [
            torch.randint(
                0, cell.e_local, (m, cell.topk), dtype=torch.int32,
                generator=torch.Generator(device="cpu").manual_seed(301 + s * 29 + m),
            ).to(device)
            for s in range(num_slots)
        ]
        wts_list = [
            torch.full((m, cell.topk), 1.0 / cell.topk, device=device, dtype=torch.float32)
            for _ in range(num_slots)
        ]
        outs = [torch.zeros((m, cell.hidden), device=device, dtype=cell.act_dtype) for _ in range(num_slots)]

        outs[0].zero_()
        ref = experts(xs[0], ids_list[0], wts_list[0], outputs=outs[0], workspace=ws, schedule=base).clone()
        torch.cuda.synchronize(device)

        valid_cands: list[tuple[dict[str, Any], ExactWireSchedule]] = []
        timed_out = False
        for kb, sched in cands:
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                outs[0].zero_()
                got = experts(xs[0], ids_list[0], wts_list[0], outputs=outs[0], workspace=ws, schedule=sched)
                torch.cuda.synchronize(device)
                if _rel_l2(got, ref) <= MMA_TOL:
                    valid_cands.append((kb, sched))
                else:
                    logger.debug("ora-vllm tune: rejected MoE pass candidate %s at M=%d", kb, m)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ora-vllm tune: MoE pass candidate %s failed at M=%d (%s)", kb, m, exc)
                continue
        if timed_out:
            break
        if not valid_cands:
            store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
            continue

        def _make_pass_timer(
            sched: ExactWireSchedule,
            _experts=experts,
            _xs=xs,
            _ids=ids_list,
            _wts=wts_list,
            _outs=outs,
            _ws=ws,
        ) -> Callable[[], float]:
            def _t() -> float:
                return _time_graphed_l2_cold(
                    lambda i: lambda: _experts(
                        _xs[i], _ids[i], _wts[i], outputs=_outs[i], workspace=_ws, schedule=sched
                    ),
                    num_slots=num_slots,
                    device=device,
                )

            return _t

        base_us = _make_pass_timer(base)()
        best_kb: dict[str, Any] | None = None
        best_sched, best_us = base, base_us
        for kb, sched in valid_cands:
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            cand_us = _make_pass_timer(sched)()
            if cand_us < best_us:
                best_kb, best_sched, best_us = kb, sched, cand_us

        accepted = False
        if best_kb is not None and best_sched != base and not timed_out:
            ok, gain, drift = _abba_confirm(_make_pass_timer(base), _make_pass_timer(best_sched), min_gain=min_gain)
            if ok:
                store.put_exact_dense(arch.sm_version, key, m, best_kb)
                winners[m] = {"plan": best_kb, "gain": round(gain, 4), "drift": round(drift, 4)}
                accepted = True
        if not accepted and not timed_out:
            store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
        if timed_out:
            break

    torch.cuda.empty_cache()
    return winners
