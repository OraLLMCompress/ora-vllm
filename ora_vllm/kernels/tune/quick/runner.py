"""Top-level ``quick_tune_cells`` orchestration and locked tuning-store persistence."""

from __future__ import annotations

import fcntl
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.tune.quick.cells import (
    DEFAULT_M_GRID,
    AnyTuneCell,
    MoeDecodeTuneCell,
    MoePassTuneCell,
)
from ora_vllm.kernels.tune.quick.dense import tune_cell
from ora_vllm.kernels.tune.quick.moe_decode import tune_moe_decode_cell
from ora_vllm.kernels.tune.quick.moe_pass import tune_moe_pass_cell
from ora_vllm.kernels.tune.quick.timing import _deadline_expired
from ora_vllm.kernels.tune.store import TuningStore, default_user_cache_path

logger = logging.getLogger("ora_vllm.tune.quick")

def quick_tune_cells(
    cells: Sequence[AnyTuneCell],
    *,
    output: str | Path | None = None,
    m_grid: Sequence[int] = DEFAULT_M_GRID,
    budget_s: float = 240.0,
    min_gain: float = 0.015,
    device_index: int = 0,
) -> tuple[TuningStore, dict[str, Any]]:
    """Run ``--quick`` tuning over dense and MoE ``cells`` within ``budget_s`` and persist to ``output``."""
    store = TuningStore()
    deadline = time.monotonic() + float(budget_s) if budget_s > 0 else None
    report: dict[str, Any] = {}
    for cell in cells:
        if _deadline_expired(deadline):
            break
        if isinstance(cell, MoeDecodeTuneCell):
            w = tune_moe_decode_cell(
                cell,
                store,
                m_grid=m_grid,
                min_gain=min_gain,
                device_index=device_index,
                deadline=deadline,
            )
            b_tag = (
                f":eb{cell.e_local}of{cell.num_experts}"
                if (cell.e_local > 0 and cell.num_experts > 0 and cell.e_local != cell.num_experts)
                else ""
            )
            label = (
                f"moe_decode:{cell.family}:{cell.fmt}:{cell.shape_n}x{cell.shape_k}"
                f":tk{cell.topk}:a{cell.act_kind}:ff{int(cell.fuse_finalize)}{b_tag}"
            )
            report[label] = w
        elif isinstance(cell, MoePassTuneCell):
            w = tune_moe_pass_cell(
                cell,
                store,
                m_grid=m_grid,
                min_gain=min_gain,
                device_index=device_index,
                deadline=deadline,
            )
            label = (
                f"moe_pass:{cell.family}:{cell.fmt_13}/{cell.fmt_2}"
                f":h{cell.hidden}i{cell.inter}e{cell.e_local}tk{cell.topk}:{cell.activation}"
            )
            report[label] = w
        else:
            w = tune_cell(
                cell,
                store,
                m_grid=m_grid,
                min_gain=min_gain,
                device_index=device_index,
                deadline=deadline,
            )
            report[f"{cell.family}:{cell.fmt}:{cell.shape_n}x{cell.shape_k}"] = w
    if output is None:
        from ora_vllm.kernels.config import switches

        if not switches.on("ORA_TUNING_USER_CACHE"):
            return store, {"output": None, "cells": report}
        arch = Arch.of(device_index)
        output = default_user_cache_path(arch)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_path.with_name(f"{out_path.name}.lock")
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if out_path.is_file():
                try:
                    merged = TuningStore.load(out_path)
                    merged.merge_from(store)
                    store = merged
                except Exception as exc:  # noqa: BLE001
                    backup = out_path.with_name(f"{out_path.name}.corrupt.{int(time.time())}")
                    out_path.replace(backup)
                    logger.warning(
                        "ora-vllm tune: existing %s could not be loaded (%s); preserved as %s",
                        out_path, exc, backup,
                    )
            saved = store.save(out_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return store, {"output": str(saved), "cells": report}
