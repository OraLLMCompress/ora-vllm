"""DRAM-cold L2-rotated CUDA-graph timing and ABBA confirmation primitives."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import torch


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    if not torch.isfinite(got).all():
        return float("inf")
    denom = float(ref.float().norm().item())
    diff = float((got.float() - ref.float()).norm().item())
    return diff / max(denom, 1e-8)


def _time_graphed_l2_cold(
    make_call: Callable[[int], Callable[[], Any]],
    *,
    num_slots: int,
    warmup: int = 3,
    repeats: int = 12,
    device: torch.device,
) -> float:
    """Measure median per-launch microseconds under a CUDA graph rotating across ``num_slots`` copies."""
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        calls = [make_call(i) for i in range(num_slots)]
        with torch.cuda.stream(stream):
            for fn in calls:
                fn()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for fn in calls:
                fn()
        stream.synchronize()

        with torch.cuda.stream(stream):
            for _ in range(warmup):
                graph.replay()
        stream.synchronize()

        times_us: list[float] = []
        for _ in range(repeats):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                ev0.record(stream)
                graph.replay()
                ev1.record(stream)
            stream.synchronize()
            times_us.append(ev0.elapsed_time(ev1) * 1000.0 / num_slots)
        return float(statistics.median(times_us))


def _abba_confirm_status(
    time_base: Callable[[], float],
    time_cand: Callable[[], float],
    *,
    min_gain: float = 0.015,
    drift_mult: float = 2.0,
    deadline: float | None = None,
) -> tuple[bool, bool, float, float]:
    """Symmetric ABBA paired confirmation: ``(accepted, timed_out, gain, base_aa_drift)``."""
    if _deadline_expired(deadline):
        return False, True, 0.0, 0.0
    b0 = time_base()
    if _deadline_expired(deadline):
        return False, True, 0.0, 0.0
    c0 = time_cand()
    if _deadline_expired(deadline):
        return False, True, 0.0, 0.0
    c1 = time_cand()
    if _deadline_expired(deadline):
        return False, True, 0.0, 0.0
    b1 = time_base()
    if _deadline_expired(deadline):
        return False, True, 0.0, 0.0
    base_mid = 0.5 * (b0 + b1)
    cand_mid = 0.5 * (c0 + c1)
    drift = abs(b0 - b1) / max(base_mid, 1e-9)
    gain = (base_mid - cand_mid) / max(base_mid, 1e-9)
    both_win = (c0 < b0) and (c1 < b1)
    ok = both_win and gain >= max(min_gain, drift_mult * drift)
    return ok, False, gain, drift


def _abba_confirm(
    time_base: Callable[[], float],
    time_cand: Callable[[], float],
    *,
    min_gain: float = 0.015,
    drift_mult: float = 2.0,
    deadline: float | None = None,
) -> tuple[bool, float, float]:
    """Symmetric ABBA paired confirmation: ``(accepted, gain, base_aa_drift)``."""
    ok, _timed_out, gain, drift = _abba_confirm_status(
        time_base,
        time_cand,
        min_gain=min_gain,
        drift_mult=drift_mult,
        deadline=deadline,
    )
    return ok, gain, drift


def _compute_l2_cold_plan(
    *,
    l2_target: int,
    per_e_bytes: int,
    e_pool: int,
    eff_pairs: int,
    free_vram_bytes: int,
) -> tuple[int, int, int]:
    """Return ``(num_slots, num_wire_copies, achieved_unique_bytes)`` exceeding ``l2_target`` when VRAM allows."""
    per_e = max(1, int(per_e_bytes))
    pool_bytes = max(1, int(e_pool) * per_e)
    touched_per_slot = max(1, min(int(e_pool), int(eff_pairs))) * per_e
    max_wire_mem = min(1024 * 1024 * 1024, max(64 * 1024 * 1024, int(free_vram_bytes * 0.25)))
    if pool_bytes < l2_target:
        want_copies = (l2_target + pool_bytes - 1) // pool_bytes
        cap_copies = max(1, max_wire_mem // pool_bytes)
        num_copies = max(1, min(64, want_copies, cap_copies))
    else:
        num_copies = 1
    total_phys = num_copies * pool_bytes
    want_slots = (min(l2_target, total_phys) + touched_per_slot - 1) // touched_per_slot
    num_slots = max(3, num_copies, min(64, want_slots))
    achieved = min(total_phys, num_slots * touched_per_slot)
    return num_slots, num_copies, achieved
