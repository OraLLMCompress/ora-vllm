"""Option B direct MoE decode candidate generation and quick autotuning."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.exact_wire.exl3_kernels import (
    MAX_EXL3_SPLIT_K,
    exl3_split_partials_numel,
    launch_exl3_decode,
)
from ora_vllm.kernels.exact_wire.kernels import (
    balanced_split_k,
    choose_moe_decode_split_k,
    choose_p1_split_k,
    launch_p1_decode,
    p1_fin_sync_words,
)
from ora_vllm.kernels.exact_wire.moe import (
    DEFAULT_DIRECT_MAX_M,
    DEFAULT_EXL3_DIRECT_MAX_M,
    DEFAULT_EXL3_MAX_SPLIT_K_2,
    DEFAULT_EXL3_MAX_SPLIT_K_13,
    DEFAULT_EXL3_TARGET_WAVES_2,
    DEFAULT_EXL3_TARGET_WAVES_13,
    DEFAULT_MAX_SPLIT_K_2,
    DEFAULT_MAX_SPLIT_K_13,
    validate_moe_exl3_decode_knobs,
    validate_moe_gguf_decode_knobs,
)
from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, EXACT_WIRE_SPECS, ROWS
from ora_vllm.kernels.tune.quick.cells import DEFAULT_M_GRID, MMA_TOL, MoeDecodeTuneCell
from ora_vllm.kernels.tune.quick.synthetic import _synthetic_moe_exl3_wire, _synthetic_moe_gguf_wire
from ora_vllm.kernels.tune.quick.timing import (
    _abba_confirm,
    _compute_l2_cold_plan,
    _rel_l2,
    _time_graphed_l2_cold,
)
from ora_vllm.kernels.tune.store import TuningStore, exact_moe_exl3_key, exact_moe_gguf_key

logger = logging.getLogger("ora_vllm.tune.quick")

def _moe_gguf_decode_candidates(
    cell: MoeDecodeTuneCell,
    m: int,
    base: tuple[int, int, int, int, int],
    sm_count: int,
    sm_version: int,
) -> list[tuple[int, int, int, int, int]]:
    spec = EXACT_WIRE_SPECS[cell.fmt.upper()]
    k_chunks = cell.shape_k // CHUNK_K
    max_sk = min(
        DEFAULT_MAX_SPLIT_K_2 if cell.act_kind != 0 else DEFAULT_MAX_SPLIT_K_13,
        k_chunks,
    )
    splits: list[int] = [1]
    seen_sk = {1}
    for cand in range(2, max_sk + 1):
        sk = balanced_split_k(k_chunks, cand, max_sk)
        if sk not in seen_sk:
            seen_sk.add(sk)
            splits.append(sk)
    modes = (2, 0)
    copies_opts = sorted({0, 1, spec.default_p1_copies}) if spec.needs_table else [0]
    eff_pairs = m * cell.topk
    if cell.e_local > 0 and cell.num_experts > 0 and cell.e_local != cell.num_experts:
        eff_pairs = max(1, (eff_pairs * cell.e_local + cell.num_experts - 1) // cell.num_experts)

    scored: list[tuple[float, tuple[int, int, int, int, int]]] = []
    seen = {base}
    for mode in modes:
        kt = 8 if mode == 0 else 2
        if mode == 2:
            tile_ns = (128, 64) if sm_version >= 120 else (128, 64, 32)
        else:
            tile_ns = (128, 256, 64) if sm_version >= 120 else (128, 64, 256, 32)
        for tn in tile_ns:
            if cell.shape_n % tn != 0:
                continue
            occ = 4 if (mode == 2 or tn <= 64) else 2
            base_ctas = (cell.shape_n // tn) * max(1, eff_pairs)
            for sk in splits:
                for cp in copies_opts:
                    cand_tuple = (mode, tn, kt, sk, cp)
                    if cand_tuple in seen:
                        continue
                    knobs = {"mode": mode, "tile_n": tn, "kT": kt, "split_k": sk, "copies": cp}
                    if (
                        validate_moe_gguf_decode_knobs(
                            knobs,
                            fmt_name=cell.fmt,
                            shape_n=cell.shape_n,
                            shape_k=cell.shape_k,
                            act_kind=cell.act_kind,
                        )
                        is None
                    ):
                        continue
                    seen.add(cand_tuple)
                    # Rank exact wave-balanced high-tile_n candidates first so max_candidates hits optima.
                    q = (k_chunks + sk - 1) // sk
                    c = (base_ctas * sk + sm_count - 1) // sm_count
                    rem = c % occ
                    waves = (c // occ) + ((rem + 0.45 * (occ - rem)) / occ if rem else 0.0)
                    score = q * waves * (1.0 if tn == 128 else (1.12 if tn == 256 else 1.25))
                    if cp == 0 and spec.needs_table:
                        score *= 1.08
                    scored.append((score, cand_tuple))
    scored.sort(key=lambda item: item[0])
    return [cand for _, cand in scored]


def _moe_exl3_decode_candidates(
    cell: MoeDecodeTuneCell,
    base_sk: int,
) -> list[int]:
    has_act = cell.act_kind != 0
    k_chunks = cell.shape_k // CHUNK_K
    max_sk = min(
        DEFAULT_EXL3_MAX_SPLIT_K_2 if has_act else DEFAULT_EXL3_MAX_SPLIT_K_13,
        MAX_EXL3_SPLIT_K,
        k_chunks,
    )
    out: list[int] = []
    seen = {base_sk}
    for cand in range(1, max_sk + 1):
        sk = 1 if cand == 1 else balanced_split_k(k_chunks, cand, max_sk)
        if sk in seen:
            continue
        if validate_moe_exl3_decode_knobs(
            {"split_k": sk}, shape_k=cell.shape_k, act_mul=(cell.act_kind == 1), act_kind=cell.act_kind
        ) is None:
            continue
        seen.add(sk)
        out.append(sk)
    return out


def _build_decode_slot_routes(
    *,
    m: int,
    topk: int,
    num_slots: int,
    e_pool: int,
    is_bucketed: bool,
    e_local: int,
    num_experts: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor | None, list[torch.Tensor]]:
    """Build deterministic L2-cold disjoint expert routes per slot (plus remap & unowned-row masks)."""
    pairs = m * topk
    if not is_bucketed:
        ids_list: list[torch.Tensor] = []
        cursor = 0
        for _ in range(num_slots):
            flat = [(cursor + j) % e_pool for j in range(pairs)]
            cursor = (cursor + pairs) % e_pool
            ids_list.append(torch.tensor(flat, dtype=torch.int32, device=device).reshape(m, topk))
        return ids_list, None, []

    route_e = int(num_experts)
    owned_count = max(1, min(route_e, int(e_local)))
    active_gids = [int(i * route_e // owned_count) for i in range(owned_count)]
    active_set = set(active_gids)
    unowned_gids = [gid for gid in range(route_e) if gid not in active_set]
    remap = torch.full((route_e,), -1, dtype=torch.int32, device=device)
    for idx, gid in enumerate(active_gids):
        remap[gid] = idx % e_pool

    eff_hits = max(1, min(pairs, (pairs * owned_count + route_e - 1) // route_e))
    ids_list = []
    unowned_masks: list[torch.Tensor] = []
    cursor = 0
    for s in range(num_slots):
        flat: list[int] = []
        mask: list[bool] = []
        for j in range(pairs):
            if j < eff_hits or not unowned_gids:
                flat.append(active_gids[(cursor + j) % len(active_gids)])
                mask.append(False)
            else:
                flat.append(unowned_gids[(s * pairs + j) % len(unowned_gids)])
                mask.append(True)
        cursor = (cursor + eff_hits) % len(active_gids)
        ids_list.append(torch.tensor(flat, dtype=torch.int32, device=device).reshape(m, topk))
        unowned_masks.append(torch.tensor(mask, dtype=torch.bool, device=device))
    return ids_list, remap, unowned_masks


def tune_moe_decode_cell(
    cell: MoeDecodeTuneCell,
    store: TuningStore,
    *,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    min_gain: float = 0.015,
    max_candidates: int = 24,
    device_index: int = 0,
    deadline: float | None = None,
) -> dict[int, dict[str, Any]]:
    """Tune one Option B direct MoE decode projection across ``m <= direct_max_m``."""
    device = torch.device("cuda", device_index)
    arch = Arch.of(device_index)
    is_bucketed = cell.family == "gguf" and (
        bool(cell.is_bucketed)
        or (cell.e_local > 0 and cell.num_experts > 0 and cell.e_local != cell.num_experts)
    )
    direct_max_m = DEFAULT_DIRECT_MAX_M if cell.family == "gguf" else DEFAULT_EXL3_DIRECT_MAX_M
    decode_ms = [m for m in m_grid if 1 <= m <= direct_max_m]
    if not decode_ms:
        return {}

    winners: dict[int, dict[str, Any]] = {}
    l2_bytes = int(getattr(torch.cuda.get_device_properties(device_index), "L2_cache_size", 96 * 1024 * 1024))
    l2_target = max(64 * 1024 * 1024, 2 * l2_bytes)
    max_pool_bytes = 512 * 1024 * 1024
    max_m_dec = max(decode_ms)
    eff_e_local = cell.e_local if (is_bucketed and cell.e_local > 0) else cell.num_experts

    if cell.family == "gguf":
        spec = EXACT_WIRE_SPECS[cell.fmt.upper()]
        per_e_bytes = (
            (cell.shape_n // ROWS) * (cell.shape_k // CHUNK_K) * spec.words * ROWS * 4
            + ((cell.shape_n * (cell.shape_k // CHUNK_K) * 2) if spec.has_dscale else 0)
        )
        need_e_l2 = (l2_target + max(per_e_bytes, 1) - 1) // max(per_e_bytes, 1)
        cap_e_mem = max(cell.topk, max_pool_bytes // max(per_e_bytes, 1))
        free_vram, _ = torch.cuda.mem_get_info(device)
        e_pool = max(cell.topk * 2, min(512, cap_e_mem, max(need_e_l2, max_m_dec * cell.topk)))
        if is_bucketed and eff_e_local > 0:
            e_pool = min(e_pool, max(1, eff_e_local))
        wire_pool, ds_pool = _synthetic_moe_gguf_wire(cell.fmt, e_pool, cell.shape_n, cell.shape_k, device)
        max_copies_needed = max(
            _compute_l2_cold_plan(
                l2_target=l2_target,
                per_e_bytes=per_e_bytes,
                e_pool=e_pool,
                eff_pairs=(
                    max(1, (m * cell.topk * eff_e_local + cell.num_experts - 1) // cell.num_experts)
                    if (is_bucketed and eff_e_local > 0 and cell.num_experts > 0)
                    else m * cell.topk
                ),
                free_vram_bytes=free_vram,
            )[1]
            for m in decode_ms
        )
        wire_copies = [wire_pool] + [wire_pool.clone() for _ in range(max_copies_needed - 1)]
        ds_copies = (
            [None] * max_copies_needed
            if ds_pool is None
            else [ds_pool] + [ds_pool.clone() for _ in range(max_copies_needed - 1)]
        )
        key = exact_moe_gguf_key(
            cell.fmt,
            cell.shape_n,
            cell.shape_k,
            cell.topk,
            cell.act_kind,
            cell.fuse_finalize,
            e_local=cell.e_local if is_bucketed else 0,
            num_experts=cell.num_experts if is_bucketed else 0,
        )
        max_sk = min(
            DEFAULT_MAX_SPLIT_K_2 if cell.act_kind != 0 else DEFAULT_MAX_SPLIT_K_13,
            cell.shape_k // CHUNK_K,
        )
        bpw = 8.0 * spec.block_bytes / spec.block_size
        x_k = (2 * cell.shape_k) if cell.act_kind == 1 else cell.shape_k

        for m in decode_ms:
            if deadline is not None and time.monotonic() >= deadline:
                break
            pairs = m * cell.topk
            eff_pairs = (
                max(1, (pairs * eff_e_local + cell.num_experts - 1) // cell.num_experts)
                if (is_bucketed and eff_e_local > 0 and cell.num_experts > 0)
                else pairs
            )
            num_slots, num_copies, achieved_ws = _compute_l2_cold_plan(
                l2_target=l2_target,
                per_e_bytes=per_e_bytes,
                e_pool=e_pool,
                eff_pairs=eff_pairs,
                free_vram_bytes=free_vram,
            )
            logger.debug(
                "ora-vllm tune: GGUF MoE %s M=%d slots=%d copies=%d ws=%.1f MiB (target=%.1f MiB)",
                key, m, num_slots, num_copies, achieved_ws / (1024**2), l2_target / (1024**2),
            )
            base_sk = choose_moe_decode_split_k(
                (cell.shape_n // 128) * max(1, eff_pairs),
                cell.shape_k // CHUNK_K,
                arch.num_sms,
                occ=4,
                bpw=bpw,
                has_lut=spec.needs_table,
                max_sk=max_sk,
            )
            base = (2, 128, 2, base_sk, spec.default_p1_copies if spec.needs_table else 0)
            cands = _moe_gguf_decode_candidates(cell, m, base, arch.num_sms, arch.sm_version)[:max_candidates]
            if not cands:
                store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
                continue

            x_rows = pairs if cell.act_kind != 0 else m
            xs = [torch.randn(x_rows, x_k, device=device, dtype=torch.bfloat16) * 0.25 for _ in range(num_slots)]
            ids_list, remap, unowned_masks = _build_decode_slot_routes(
                m=m,
                topk=cell.topk,
                num_slots=num_slots,
                e_pool=e_pool,
                is_bucketed=is_bucketed,
                e_local=eff_e_local,
                num_experts=cell.num_experts,
                device=device,
            )
            wts_list = [
                torch.full((m, cell.topk), 1.0 / cell.topk, device=device, dtype=torch.float32)
                for _ in range(num_slots)
            ]
            ys = [torch.zeros((pairs, cell.shape_n), device=device, dtype=torch.bfloat16) for _ in range(num_slots)]
            outs = [torch.zeros((m, cell.shape_n), device=device, dtype=torch.bfloat16) for _ in range(num_slots)]
            sps = [
                torch.empty((max_sk * pairs * cell.shape_n,), device=device, dtype=torch.float32)
                for _ in range(num_slots)
            ]
            scs = [
                torch.zeros((pairs * (cell.shape_n // 32),), device=device, dtype=torch.int32)
                for _ in range(num_slots)
            ]
            rbs = [
                torch.zeros((p1_fin_sync_words(m, cell.shape_n, 32),), device=device, dtype=torch.int32)
                for _ in range(num_slots)
            ]

            def _run_slot(
                i: int,
                plan: tuple[int, int, int, int, int],
                _xs=xs,
                _ids=ids_list,
                _wts=wts_list,
                _ys=ys,
                _outs=outs,
                _sps=sps,
                _scs=scs,
                _rbs=rbs,
                _m=m,
                _pairs=pairs,
                _remap=remap,
            ) -> None:
                mode, tn, kt, sk, cp = plan
                launch_p1_decode(
                    _xs[i],
                    wire_copies[i % len(wire_copies)],
                    ds_copies[i % len(ds_copies)],
                    _ids[i],
                    None,
                    _ys[i],
                    _sps[i] if sk > 1 else None,
                    _scs[i] if sk > 1 else None,
                    fmt_name=cell.fmt,
                    shape_n=cell.shape_n,
                    shape_k=cell.shape_k,
                    m=_m,
                    topk=cell.topk,
                    e_off=0,
                    e_local=e_pool,
                    max_tiles=_pairs,
                    tile_n=tn,
                    mode=mode,
                    split_k=sk,
                    act_mul=(cell.act_kind == 1),
                    direct=True,
                    kT=kt,
                    copies=cp,
                    clamp_limit=10.0 if cell.act_kind == 2 else 0.0,
                    topk_weights=_wts[i] if cell.fuse_finalize else None,
                    rb_done=_rbs[i] if cell.fuse_finalize else None,
                    out=_outs[i] if cell.fuse_finalize else None,
                    fuse_finalize=cell.fuse_finalize,
                    expert_remap=_remap,
                    act_kind=cell.act_kind,
                )

            (outs[0] if cell.fuse_finalize else ys[0]).zero_()
            _run_slot(0, base)
            torch.cuda.synchronize(device)
            ref = (outs[0] if cell.fuse_finalize else ys[0]).clone()
            unowned0 = unowned_masks[0] if unowned_masks else None

            valid_cands: list[tuple[int, int, int, int, int]] = []
            timed_out = False
            for p in cands:
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    break
                try:
                    (outs[0] if cell.fuse_finalize else ys[0]).zero_()
                    _run_slot(0, p)
                    torch.cuda.synchronize(device)
                    got = outs[0] if cell.fuse_finalize else ys[0]
                    untouched_ok = (
                        True
                        if (unowned0 is None or not bool(unowned0.any().item()))
                        else float(got[unowned0].abs().max().item()) == 0.0
                    )
                    counters_ok = (
                        int(scs[0].abs().sum().item()) == 0 and int(rbs[0].abs().sum().item()) == 0
                    )
                    if untouched_ok and counters_ok and _rel_l2(got, ref) <= MMA_TOL:
                        valid_cands.append(p)
                    else:
                        logger.debug(
                            "ora-vllm tune: rejected GGUF MoE candidate %s (M=%d, untouched=%s, counters=%s)",
                            p, m, untouched_ok, counters_ok,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("ora-vllm tune: GGUF MoE candidate %s failed at M=%d (%s)", p, m, exc)
                finally:
                    scs[0].zero_()
                    rbs[0].zero_()
            if timed_out:
                break
            if not valid_cands:
                store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
                continue

            def _make_timer(
                plan: tuple[int, int, int, int, int], _run=_run_slot, _ns=num_slots
            ) -> Callable[[], float]:
                def _t() -> float:
                    return _time_graphed_l2_cold(
                        lambda i: lambda: _run(i, plan),
                        num_slots=_ns,
                        device=device,
                    )

                return _t

            base_us = _make_timer(base)()
            best_p, best_us = base, base_us
            for p in valid_cands:
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    break
                cand_us = _make_timer(p)()
                if cand_us < best_us:
                    best_p, best_us = p, cand_us

            accepted = False
            if best_p != base and not timed_out:
                ok, gain, drift = _abba_confirm(_make_timer(base), _make_timer(best_p), min_gain=min_gain)
                if ok:
                    knobs = {
                        "mode": best_p[0],
                        "tile_n": best_p[1],
                        "kT": best_p[2],
                        "split_k": best_p[3],
                        "copies": best_p[4],
                    }
                    store.put_exact_dense(arch.sm_version, key, m, knobs)
                    winners[m] = {
                        "plan": knobs,
                        "gain": round(gain, 4),
                        "drift": round(drift, 4),
                        "ws_mib": round(achieved_ws / (1024**2), 1),
                    }
                    accepted = True
            if not accepted and not timed_out:
                store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
            if timed_out:
                break

    elif cell.family == "exl3":
        has_act = cell.act_kind != 0
        clamp_limit = 10.0 if cell.act_kind == 2 else 0.0
        ex_spec = resolve_exl3_spec(cell.fmt)
        per_e_bytes = (
            (cell.shape_n // ROWS) * (cell.shape_k // CHUNK_K) * ex_spec.words * ROWS * 4
            + (cell.shape_k + cell.shape_n) * 2
        )
        need_e_l2 = (l2_target + max(per_e_bytes, 1) - 1) // max(per_e_bytes, 1)
        cap_e_mem = max(cell.topk, max_pool_bytes // max(per_e_bytes, 1))
        free_vram, _ = torch.cuda.mem_get_info(device)
        e_pool = max(cell.topk * 2, min(512, cap_e_mem, max(need_e_l2, max_m_dec * cell.topk)))
        wire_pool, su_pool, sv_pool = _synthetic_moe_exl3_wire(cell.fmt, e_pool, cell.shape_n, cell.shape_k, device)
        max_copies_needed = max(
            _compute_l2_cold_plan(
                l2_target=l2_target,
                per_e_bytes=per_e_bytes,
                e_pool=e_pool,
                eff_pairs=m * cell.topk,
                free_vram_bytes=free_vram,
            )[1]
            for m in decode_ms
        )
        wire_copies = [wire_pool] + [wire_pool.clone() for _ in range(max_copies_needed - 1)]
        su_copies = [su_pool] + [su_pool.clone() for _ in range(max_copies_needed - 1)]
        sv_copies = [sv_pool] + [sv_pool.clone() for _ in range(max_copies_needed - 1)]
        key = exact_moe_exl3_key(
            cell.fmt,
            cell.shape_n,
            cell.shape_k,
            cell.topk,
            cell.act_dtype,
            cell.act_kind == 1,
            cell.fuse_finalize,
            act_kind=cell.act_kind,
        )
        max_sk = min(
            DEFAULT_EXL3_MAX_SPLIT_K_2 if has_act else DEFAULT_EXL3_MAX_SPLIT_K_13,
            MAX_EXL3_SPLIT_K,
            cell.shape_k // CHUNK_K,
        )
        tw = DEFAULT_EXL3_TARGET_WAVES_2 if has_act else DEFAULT_EXL3_TARGET_WAVES_13
        x_k = (2 * cell.shape_k) if cell.act_kind == 1 else cell.shape_k

        for m in decode_ms:
            if deadline is not None and time.monotonic() >= deadline:
                break
            pairs = m * cell.topk
            num_slots, num_copies, achieved_ws = _compute_l2_cold_plan(
                l2_target=l2_target,
                per_e_bytes=per_e_bytes,
                e_pool=e_pool,
                eff_pairs=pairs,
                free_vram_bytes=free_vram,
            )
            logger.debug(
                "ora-vllm tune: EXL3 MoE %s M=%d slots=%d copies=%d ws=%.1f MiB (target=%.1f MiB)",
                key, m, num_slots, num_copies, achieved_ws / (1024**2), l2_target / (1024**2),
            )
            base_sk = choose_p1_split_k(
                (cell.shape_n // 128) * max(1, pairs),
                cell.shape_k // CHUNK_K,
                arch.num_sms,
                target_waves=tw,
                max_sk=max_sk,
            )
            cands = _moe_exl3_decode_candidates(cell, base_sk)[:max_candidates]
            if not cands:
                store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
                continue

            x_rows = pairs if has_act else m
            xs = [torch.randn(x_rows, x_k, device=device, dtype=cell.act_dtype) * 0.25 for _ in range(num_slots)]
            ids_list, remap, unowned_masks = _build_decode_slot_routes(
                m=m,
                topk=cell.topk,
                num_slots=num_slots,
                e_pool=e_pool,
                is_bucketed=False,
                e_local=cell.num_experts,
                num_experts=cell.num_experts,
                device=device,
            )
            wts_list = [
                torch.full((m, cell.topk), 1.0 / cell.topk, device=device, dtype=torch.float32)
                for _ in range(num_slots)
            ]
            ys = [torch.zeros((pairs, cell.shape_n), device=device, dtype=cell.act_dtype) for _ in range(num_slots)]
            outs = [torch.zeros((m, cell.shape_n), device=device, dtype=cell.act_dtype) for _ in range(num_slots)]
            sps = [
                torch.empty((exl3_split_partials_numel(max_sk, pairs, cell.shape_n),), device=device, dtype=torch.float32)
                for _ in range(num_slots)
            ]
            scs = [
                torch.zeros((pairs * (cell.shape_n // 128),), device=device, dtype=torch.int32)
                for _ in range(num_slots)
            ]
            rbs = [
                torch.zeros((p1_fin_sync_words(m, cell.shape_n, 128),), device=device, dtype=torch.int32)
                for _ in range(num_slots)
            ]

            def _run_exl3_slot(
                i: int,
                sk: int,
                _xs=xs,
                _ids=ids_list,
                _wts=wts_list,
                _ys=ys,
                _outs=outs,
                _sps=sps,
                _scs=scs,
                _rbs=rbs,
                _m=m,
                _pairs=pairs,
                _remap=remap,
            ) -> None:
                launch_exl3_decode(
                    _xs[i],
                    wire_copies[i % len(wire_copies)],
                    su_copies[i % len(su_copies)],
                    sv_copies[i % len(sv_copies)],
                    _ids[i],
                    None,
                    _ys[i],
                    _sps[i] if sk > 1 else None,
                    _scs[i] if sk > 1 else None,
                    fmt_name=cell.fmt,
                    shape_n=cell.shape_n,
                    shape_k=cell.shape_k,
                    m=_m,
                    topk=cell.topk,
                    e_off=0,
                    e_local=e_pool,
                    max_tiles=_pairs,
                    tile_n=128,
                    split_k=sk,
                    act_mul=(cell.act_kind == 1),
                    act_kind=cell.act_kind,
                    direct=True,
                    kT=8,
                    clamp_limit=clamp_limit,
                    topk_weights=_wts[i] if cell.fuse_finalize else None,
                    rb_done=_rbs[i] if cell.fuse_finalize else None,
                    out=_outs[i] if cell.fuse_finalize else None,
                    fuse_finalize=cell.fuse_finalize,
                    expert_remap=_remap,
                    # Match uniform serving (Exl3ExactMoeExperts disables PDL on fused-finalize W2).
                    pdl=(not cell.fuse_finalize) if has_act else True,
                )

            (outs[0] if cell.fuse_finalize else ys[0]).zero_()
            _run_exl3_slot(0, base_sk)
            torch.cuda.synchronize(device)
            ref = (outs[0] if cell.fuse_finalize else ys[0]).clone()
            unowned0 = unowned_masks[0] if unowned_masks else None

            valid_cands_sk: list[int] = []
            timed_out = False
            for sk in cands:
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    break
                try:
                    (outs[0] if cell.fuse_finalize else ys[0]).zero_()
                    _run_exl3_slot(0, sk)
                    torch.cuda.synchronize(device)
                    got = outs[0] if cell.fuse_finalize else ys[0]
                    untouched_ok = (
                        True
                        if (unowned0 is None or not bool(unowned0.any().item()))
                        else float(got[unowned0].abs().max().item()) == 0.0
                    )
                    counters_ok = (
                        int(scs[0].abs().sum().item()) == 0 and int(rbs[0].abs().sum().item()) == 0
                    )
                    if untouched_ok and counters_ok and _rel_l2(got, ref) <= MMA_TOL:
                        valid_cands_sk.append(sk)
                    else:
                        logger.debug(
                            "ora-vllm tune: rejected EXL3 MoE candidate sk=%d (M=%d, untouched=%s, counters=%s)",
                            sk, m, untouched_ok, counters_ok,
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("ora-vllm tune: EXL3 MoE candidate sk=%d failed at M=%d (%s)", sk, m, exc)
                finally:
                    scs[0].zero_()
                    rbs[0].zero_()
            if timed_out:
                break
            if not valid_cands_sk:
                store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
                continue

            def _make_exl3_timer(sk: int, _run=_run_exl3_slot, _ns=num_slots) -> Callable[[], float]:
                def _t() -> float:
                    return _time_graphed_l2_cold(
                        lambda i: lambda: _run(i, sk),
                        num_slots=_ns,
                        device=device,
                    )

                return _t

            base_us = _make_exl3_timer(base_sk)()
            best_sk, best_us = base_sk, base_us
            for sk in valid_cands_sk:
                if deadline is not None and time.monotonic() >= deadline:
                    timed_out = True
                    break
                cand_us = _make_exl3_timer(sk)()
                if cand_us < best_us:
                    best_sk, best_us = sk, cand_us

            accepted = False
            if best_sk != base_sk and not timed_out:
                ok, gain, drift = _abba_confirm(_make_exl3_timer(base_sk), _make_exl3_timer(best_sk), min_gain=min_gain)
                if ok:
                    knobs = {"split_k": best_sk}
                    store.put_exact_dense(arch.sm_version, key, m, knobs)
                    winners[m] = {
                        "plan": knobs,
                        "gain": round(gain, 4),
                        "drift": round(drift, 4),
                        "ws_mib": round(achieved_ws / (1024**2), 1),
                    }
                    accepted = True
            if not accepted and not timed_out:
                store.put_exact_dense(arch.sm_version, key, m, {"_base": True})
            if timed_out:
                break
    else:
        raise ValueError(f"Unsupported MoeDecodeTuneCell family {cell.family!r}")
    return winners
