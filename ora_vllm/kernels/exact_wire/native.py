"""Python bridge for the C++ ``humming_launcher`` dense GGUF exact_wire dispatcher.

Publishes immutable per-layer native plans (strictly bounded fused M-interval ladder + optional
``ws_i8`` panel table) into ``humming_launcher`` so both eager segmented calls and vLLM PIECEWISE
``torch.compile`` FX graphs execute in a single C++ custom-op crossing with zero Python per-panel
loop, zero ``ctypes``/``cuda.bindings`` dispatch, and zero variable-shape ladders in FX graphs.
"""

from __future__ import annotations

import logging
import threading

import torch
from humming.utils.cubin import get_cubin_kernel_names

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.config import switches
from ora_vllm.kernels.csrc.launcher.build_launcher import init_ora_launcher
from ora_vllm.kernels.exact_wire.dense import (
    DenseExactWirePlan,
    dense_kernel_spec,
    dense_split_workspace_capacity,
    resolve_dense_exact_wire_plan,
)
from ora_vllm.kernels.exact_wire.dense_ws import (
    _ACT_KERNEL_SPEC,
    _prepared_gemm,
    dense_ws_fallback_reason,
    dense_ws_i8_gemm,
    dense_ws_i8_kernel_spec,
    dense_ws_panels,
    ws_bytes_per_row,
)
from ora_vllm.kernels.exact_wire.kernels import build_kernel
from ora_vllm.kernels.formats.gguf.exact_wire import (
    EXACT_WIRE_SPECS,
    ROWS,
    get_exact_wire_spec,
    get_format_table,
)
from ora_vllm.kernels.jit import get_stream_k_locks_numel
from ora_vllm.kernels.ops.routes import (
    GGUF_EXACT_GEMV,
    GGUF_EXACT_MXFP4_I8_MIN_M,
    GGUF_EXACT_PREFILL,
    GGUF_EXACT_SCRATCH_INT8,
    VALID_GGUF_EXACT_PREFILL_MODES,
    dense_scratch_min_m,
    gguf_exact_mma_sm_supported,
    gguf_exact_route,
    validate_gguf_exact_prefill_mode,
)
from ora_vllm.kernels.tune.store import cache_generation, get_store

logger = logging.getLogger(__name__)

# Canonical integer ABI tables shared with humming/csrc/launcher/exact_wire.h. Passing small ints
# across TORCH_BOX avoids PyTorch 2.11's std::string unboxing allocation leak and makes C++ key
# hashing pure integer math.
NATIVE_FORMAT_NAMES: tuple[str, ...] = tuple(EXACT_WIRE_SPECS.keys())
NATIVE_FORMAT_IDS: dict[str, int] = {name: i for i, name in enumerate(NATIVE_FORMAT_NAMES)}
NATIVE_PREFILL_MODES: tuple[str, ...] = VALID_GGUF_EXACT_PREFILL_MODES
NATIVE_PREFILL_MODE_IDS: dict[str, int] = {m: i for i, m in enumerate(NATIVE_PREFILL_MODES)}

_PLAN_LOCK = threading.Lock()
_ORA_LIBS: dict[str, torch.library.Library] = {}
_REG_STEPS: set[str] = set()
_READY = False
# Negative cache preventing repeated synchronous build attempts when plan publication fails:
# maps plan key -> (exact_dense_version, cache_generation, plan_epoch).
_FAILED_KEYS: dict[tuple[int, int, int, int, int, bool, int, bool], tuple[int, int, int]] = {}

# Upper row cap for the bounded fused M-interval ladder. Above this row count, ws_i8 handles all
# M >= ws_min_m natively, while rare non-scratch BF16 calls (> 1024 rows) fall back to Python
# where GPU execution dominates host dispatch and planner choices remain exact at arbitrary M.
_MAX_FUSED_SCAN_M = 1024


def encode_fmt_id(fmt: str) -> int:
    """Map a GGUF exact_wire format label (case-insensitive) to its C++ integer ID, or ``-1``."""
    return NATIVE_FORMAT_IDS.get(fmt.upper(), -1)


def decode_fmt_id(fmt_id: int) -> str:
    if 0 <= fmt_id < len(NATIVE_FORMAT_NAMES):
        return NATIVE_FORMAT_NAMES[fmt_id]
    raise ValueError(f"invalid exact_wire fmt_id={fmt_id}")


def encode_prefill_mode_id(prefill_mode: str) -> int:
    """Validate and map ``prefill_mode`` to its C++ integer ID."""
    validate_gguf_exact_prefill_mode(prefill_mode)
    return NATIVE_PREFILL_MODE_IDS[prefill_mode]


def decode_prefill_mode_id(prefill_mode_id: int) -> str:
    if 0 <= prefill_mode_id < len(NATIVE_PREFILL_MODES):
        return NATIVE_PREFILL_MODES[prefill_mode_id]
    raise ValueError(f"invalid exact_wire prefill_mode_id={prefill_mode_id}")


def encode_allow_scratch_mode(allow_scratch: bool | None) -> int:
    """Encode tri-state ``allow_scratch`` (``-1`` = consult env switch at runtime)."""
    if allow_scratch is None:
        return -1
    return 1 if allow_scratch else 0


def decode_allow_scratch_mode(allow_scratch_mode: int) -> bool | None:
    if allow_scratch_mode < 0:
        return None
    return bool(allow_scratch_mode)


def is_ready() -> bool:
    """True once ``humming_launcher`` and the native exact_wire fallback/fake impls are registered."""
    return _READY


def _resolve_cubin_symbol(kernel) -> tuple[str, str]:
    filename = kernel.kernel_filename
    if not filename:
        raise RuntimeError(f"kernel {kernel.name!r} has no compiled cubin")
    name = getattr(kernel, "kernel_name", None)
    if name:
        return filename, name
    matched = [n for n in get_cubin_kernel_names(filename) if kernel.name in n]
    if len(matched) != 1:
        raise RuntimeError(
            f"Expected 1 kernel matching {kernel.name!r} in {filename!r}, found {matched!r}"
        )
    kernel.kernel_name = matched[0]
    return filename, matched[0]


def _register_exact_kernel(kernel) -> int:
    cubin_path, symbol = _resolve_cubin_symbol(kernel)
    carveout = kernel._carveout_percent() if hasattr(kernel, "_carveout_percent") else None
    carve_i = -1 if carveout is None else int(carveout)
    return int(
        torch.ops.ora_vllm.register_raw_kernel(
            cubin_path, symbol, int(kernel.dynamic_smem), carve_i
        )
    )


def _register_fallback_ops() -> None:
    global _READY
    if _READY:
        return
    with _PLAN_LOCK:
        if _READY:
            return
        import ora_vllm.kernels.ops.gguf_exact as gguf_exact_mod

        if "ora_vllm" not in _ORA_LIBS:
            _ORA_LIBS["ora_vllm"] = torch.library.Library("ora_vllm", "FRAGMENT")
        lib = _ORA_LIBS["ora_vllm"]

        def _gguf_exact_dense_fallback(
            x: torch.Tensor,
            wire: torch.Tensor,
            dscale: torch.Tensor | None,
            bias: torch.Tensor | None,
            locks: torch.Tensor | None,
            fmt_id: int,
            prefill_mode_id: int,
            allow_scratch_mode: int,
            valid_n: int,
            workspace_slot: int,
        ) -> torch.Tensor:
            fmt = decode_fmt_id(fmt_id)
            prefill_mode = decode_prefill_mode_id(prefill_mode_id)
            allow_scratch = decode_allow_scratch_mode(allow_scratch_mode)
            _may_publish_on_miss(
                x, wire, bias, fmt_id, prefill_mode_id, allow_scratch, valid_n
            )
            return gguf_exact_mod._run_gguf_exact_gemm(
                x,
                wire,
                dscale,
                None,
                workspace_slot,
                bias,
                fmt,
                "mma",
                valid_n,
                prefill_mode,
                locks,
                allow_scratch,
            )

        def _gguf_exact_dense_fallback_fake(
            x: torch.Tensor,
            wire: torch.Tensor,
            dscale: torch.Tensor | None,
            bias: torch.Tensor | None,
            locks: torch.Tensor | None,
            fmt_id: int,
            prefill_mode_id: int,
            allow_scratch_mode: int,
            valid_n: int,
            workspace_slot: int,
        ) -> torch.Tensor:
            decode_fmt_id(fmt_id)
            decode_prefill_mode_id(prefill_mode_id)
            out_n = valid_n if valid_n > 0 else wire.shape[0] * ROWS
            return x.new_empty((*x.shape[:-1], out_n))

        def _gguf_exact_dense_fallback_out(
            x: torch.Tensor,
            wire: torch.Tensor,
            dscale: torch.Tensor | None,
            bias: torch.Tensor | None,
            locks: torch.Tensor | None,
            fmt_id: int,
            prefill_mode_id: int,
            allow_scratch_mode: int,
            valid_n: int,
            workspace_slot: int,
            out: torch.Tensor,
        ) -> None:
            fmt = decode_fmt_id(fmt_id)
            prefill_mode = decode_prefill_mode_id(prefill_mode_id)
            allow_scratch = decode_allow_scratch_mode(allow_scratch_mode)
            _may_publish_on_miss(
                x, wire, bias, fmt_id, prefill_mode_id, allow_scratch, valid_n
            )
            gguf_exact_mod._run_gguf_exact_gemm(
                x,
                wire,
                dscale,
                out,
                workspace_slot,
                bias,
                fmt,
                "mma",
                valid_n,
                prefill_mode,
                locks,
                allow_scratch,
            )

        def _gguf_exact_dense_fallback_out_fake(
            x: torch.Tensor,
            wire: torch.Tensor,
            dscale: torch.Tensor | None,
            bias: torch.Tensor | None,
            locks: torch.Tensor | None,
            fmt_id: int,
            prefill_mode_id: int,
            allow_scratch_mode: int,
            valid_n: int,
            workspace_slot: int,
            out: torch.Tensor,
        ) -> None:
            decode_fmt_id(fmt_id)
            decode_prefill_mode_id(prefill_mode_id)
            return None

        # Schemas for _gguf_exact_dense_fallback[_out] and launch_gguf_exact_dense[.out] are
        # defined in launcher.cpp; register each (op, dispatch_key) and fake idempotently under
        # _shield_lazy_modules() so a partial failure can recover cleanly on retry.
        if "fb_cuda" not in _REG_STEPS:
            lib.impl("_gguf_exact_dense_fallback", _gguf_exact_dense_fallback, dispatch_key="CUDA")
            _REG_STEPS.add("fb_cuda")
        if "fb_cpu" not in _REG_STEPS:
            lib.impl("_gguf_exact_dense_fallback", _gguf_exact_dense_fallback, dispatch_key="CPU")
            _REG_STEPS.add("fb_cpu")
        if "fb_out_cuda" not in _REG_STEPS:
            lib.impl("_gguf_exact_dense_fallback_out", _gguf_exact_dense_fallback_out, dispatch_key="CUDA")
            _REG_STEPS.add("fb_out_cuda")
        if "fb_out_cpu" not in _REG_STEPS:
            lib.impl("_gguf_exact_dense_fallback_out", _gguf_exact_dense_fallback_out, dispatch_key="CPU")
            _REG_STEPS.add("fb_out_cpu")
        if "fb_fake" not in _REG_STEPS:
            lib._register_fake("_gguf_exact_dense_fallback", _gguf_exact_dense_fallback_fake)
            _REG_STEPS.add("fb_fake")
        if "fb_out_fake" not in _REG_STEPS:
            lib._register_fake("_gguf_exact_dense_fallback_out", _gguf_exact_dense_fallback_out_fake)
            _REG_STEPS.add("fb_out_fake")
        if "launch_fake" not in _REG_STEPS:
            lib._register_fake("launch_gguf_exact_dense", _gguf_exact_dense_fallback_fake)
            _REG_STEPS.add("launch_fake")

        _READY = True


def ensure_ready() -> None:
    """Initialize ``libora_vllm_launcher`` and register native fallback/fake impls (idempotent)."""
    init_ora_launcher()
    if not _READY:
        _register_fallback_ops()


def _may_publish_on_miss(
    x: torch.Tensor,
    wire: torch.Tensor,
    bias: torch.Tensor | None,
    fmt_id: int,
    prefill_mode_id: int,
    allow_scratch: bool | None,
    valid_n: int,
) -> None:
    """Publish the native plan on a cold miss when operands are valid and the target device is
    not capturing a CUDA graph."""
    if not x.is_cuda or not wire.is_cuda or wire.ndim != 3 or x.ndim < 2:
        return
    if x.device != wire.device:
        return
    dev_idx = x.device.index
    with torch.cuda.device(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            return
    wire_n = int(wire.shape[0]) * ROWS
    shape_k = int(x.shape[-1])
    eff_valid_n = int(valid_n) if valid_n > 0 else wire_n
    if wire_n <= 0 or shape_k <= 0 or shape_k % 256 != 0 or not (0 < eff_valid_n <= wire_n):
        return
    eff_allow_scratch = (
        switches.on("ORA_PREFILL_SCRATCH")
        if allow_scratch is None
        else bool(allow_scratch)
    )
    key = (
        int(dev_idx),
        int(fmt_id),
        wire_n,
        shape_k,
        eff_valid_n,
        bias is not None,
        int(prefill_mode_id),
        eff_allow_scratch,
    )
    if torch.ops.ora_vllm.has_gguf_exact_dense_plan(*key):
        return
    get_store(device_index=dev_idx)
    stamp = (
        cache_generation(),
        cache_generation(),
        int(torch.ops.ora_vllm.gguf_exact_dense_plan_epoch()),
    )
    if _FAILED_KEYS.get(key) == stamp:
        return
    try:
        ensure_native_dense_plan(
            fmt=decode_fmt_id(fmt_id),
            wire_n=wire_n,
            shape_k=shape_k,
            valid_n=eff_valid_n,
            has_bias=bias is not None,
            prefill_mode=decode_prefill_mode_id(prefill_mode_id),
            allow_scratch=eff_allow_scratch,
            device_index=dev_idx,
        )
    except Exception as exc:  # noqa: BLE001 - fall back cleanly without retrying every step
        with _PLAN_LOCK:
            _FAILED_KEYS[key] = stamp
        logger.warning(
            "Native dense exact_wire plan build failed for fmt=%s shape=(%d, %d) mode=%s "
            "(falling back to Python): %s",
            decode_fmt_id(fmt_id),
            wire_n,
            shape_k,
            decode_prefill_mode_id(prefill_mode_id),
            exc,
        )


def clear_native_dense_plans() -> None:
    """Drop all published native dense exact_wire plans on tuning or override invalidation."""
    with _PLAN_LOCK:
        _FAILED_KEYS.clear()
        if is_ready():
            torch.ops.ora_vllm.clear_gguf_exact_dense_plans()


def _build_dense_intervals(
    fmt: str,
    wire_n: int,
    shape_k: int,
    sm_count: int,
    sm_version: int,
    upper_m: int | None,
) -> list[tuple[int, int, DenseExactWirePlan]]:
    """Collapse ``resolve_dense_exact_wire_plan`` over ``1..scan_hi`` into strictly bounded
    ``(min_m, max_m, plan)`` intervals. Calls above ``scan_hi`` fall back to Python."""
    scan_hi = _MAX_FUSED_SCAN_M if upper_m is None else min(upper_m, _MAX_FUSED_SCAN_M)
    if scan_hi < 1:
        return []
    intervals: list[tuple[int, int, DenseExactWirePlan]] = []
    prev_plan: DenseExactWirePlan | None = None
    start_m = 1
    for m in range(1, scan_hi + 1):
        plan = resolve_dense_exact_wire_plan(fmt, m, wire_n, shape_k, sm_count, sm_version)
        if plan != prev_plan:
            if prev_plan is not None:
                intervals.append((start_m - 1, m - 1, prev_plan))
            start_m = m
            prev_plan = plan
    if prev_plan is not None:
        intervals.append((start_m - 1, scan_hi, prev_plan))
    return intervals


def _fused_upper_m(
    fmt: str,
    prefill_mode: str,
    arch: Arch,
    shape_k: int,
    allow_scratch: bool,
) -> int:
    """Return the largest row count (<= ``_MAX_FUSED_SCAN_M``) that stays on fused GEMV/BF16."""
    candidates = [
        _MAX_FUSED_SCAN_M + 1,
        dense_scratch_min_m("int8", arch.sm_version),
        dense_scratch_min_m("bf16", arch.sm_version),
        GGUF_EXACT_MXFP4_I8_MIN_M,
    ]
    upper = _MAX_FUSED_SCAN_M
    for boundary in sorted(set(candidates)):
        if boundary > _MAX_FUSED_SCAN_M:
            break
        r = gguf_exact_route(
            boundary,
            fmt,
            engine="mma",
            prefill_mode=prefill_mode,
            arch=arch,
            shape_k=shape_k,
            allow_scratch=allow_scratch,
        )
        if r not in (GGUF_EXACT_GEMV, GGUF_EXACT_PREFILL):
            upper = min(upper, boundary - 1)
            break
    # Verify boundary monotonicity at M=1 and upper (defensive against future route floors).
    for probe_m in range(1, upper + 1):
        r = gguf_exact_route(
            probe_m,
            fmt,
            engine="mma",
            prefill_mode=prefill_mode,
            arch=arch,
            shape_k=shape_k,
            allow_scratch=allow_scratch,
        )
        if r not in (GGUF_EXACT_GEMV, GGUF_EXACT_PREFILL):
            return probe_m - 1
    return upper


def ensure_native_dense_plan(
    *,
    fmt: str,
    wire_n: int,
    shape_k: int,
    valid_n: int,
    has_bias: bool,
    prefill_mode: str,
    allow_scratch: bool,
    device_index: int,
) -> bool:
    """Build and publish the immutable C++ native dispatch plan for one dense GGUF exact_wire
    layer shape if not already present in C++. Safe to call from multiple threads."""
    ensure_ready()
    spec = get_exact_wire_spec(fmt)
    fmt_id = encode_fmt_id(spec.name)
    prefill_mode_id = encode_prefill_mode_id(prefill_mode)
    eff_valid_n = wire_n if valid_n <= 0 else int(valid_n)
    key = (
        int(device_index),
        fmt_id,
        int(wire_n),
        int(shape_k),
        eff_valid_n,
        bool(has_bias),
        prefill_mode_id,
        bool(allow_scratch),
    )
    if torch.ops.ora_vllm.has_gguf_exact_dense_plan(*key):
        return True

    dev = torch.device("cuda", device_index)
    get_store(device_index=device_index)
    # Snapshot tuning generation and C++ plan epoch BEFORE resolving Arch.of() or any cached
    # plan/heuristic so a concurrent invalidation rejects publication.
    exact_ver = gen = cache_generation()
    epoch = int(torch.ops.ora_vllm.gguf_exact_dense_plan_epoch())

    arch = Arch.of(device_index)
    sm_version = arch.sm_version
    if not gguf_exact_mma_sm_supported(sm_version):
        return False

    ws_i8_min_m = dense_scratch_min_m("int8", sm_version)
    ws_i8_route = gguf_exact_route(
        ws_i8_min_m,
        spec.name,
        engine="mma",
        prefill_mode=prefill_mode,
        arch=arch,
        shape_k=shape_k,
        allow_scratch=allow_scratch,
    )
    use_ws_i8 = (
        ws_i8_route == GGUF_EXACT_SCRATCH_INT8
        and not has_bias
        and dense_ws_fallback_reason("int8", eff_valid_n, shape_k, None) is None
    )

    fused_upper = (
        ws_i8_min_m - 1
        if use_ws_i8
        else _fused_upper_m(spec.name, prefill_mode, arch, shape_k, allow_scratch)
    )
    intervals = _build_dense_intervals(
        spec.name, wire_n, shape_k, arch.num_sms, sm_version, fused_upper
    )

    with torch.cuda.device(device_index):
        fused_ids: dict[DenseExactWirePlan, tuple[int, int, int]] = {}
        for _, _, plan in intervals:
            if plan not in fused_ids:
                kernel = build_kernel(dense_kernel_spec(spec.name, wire_n, shape_k, plan))
                raw_id = _register_exact_kernel(kernel)
                fused_ids[plan] = (raw_id, int(kernel.block_threads), int(kernel.dynamic_smem))

        ladder_rows: list[list[int]] = []
        for min_m, max_m, plan in intervals:
            raw_id, blk_threads, dyn_smem = fused_ids[plan]
            ladder_rows.append([
                min_m,
                max_m,
                raw_id,
                int(plan.tile_n),
                int(plan.kT),
                int(plan.split_k),
                blk_threads,
                dyn_smem,
            ])

        ws_meta_list: list[int] = []
        ws_panel_rows: list[list[int]] = []
        ws_cfg_flat: list[int] = []

        if use_ws_i8:
            panels = dense_ws_panels("int8", wire_n, eff_valid_n, shape_k)
            act_kernel = build_kernel(_ACT_KERNEL_SPEC)
            act_id = _register_exact_kernel(act_kernel)
            locks_numel = int(get_stream_k_locks_numel(dev))
            bpr = ws_bytes_per_row("int8", shape_k)
            scratch_bytes = max(p.panel_n for p in panels) * bpr

            dq_cache: dict[bool, tuple[int, int, int]] = {}
            gemm_cache: dict[tuple[int, int], tuple[int, bool, list[int]]] = {}
            for p in panels:
                gkey = (p.panel_n, p.pad_n)
                if gkey not in gemm_cache:
                    shape = (p.panel_n, p.pad_n, shape_k, False, sm_version, device_index)
                    gemm = dense_ws_i8_gemm(*shape)
                    cfgs = _prepared_gemm(*shape)
                    gemm_cache[gkey] = (int(gemm.code_rows), bool(gemm.flat), cfgs.tolist())
                code_rows, flat, cfg_list = gemm_cache[gkey]
                if flat not in dq_cache:
                    dq_kernel = build_kernel(dense_ws_i8_kernel_spec(spec.name, shape_k, flat))
                    dq_cache[flat] = (
                        _register_exact_kernel(dq_kernel),
                        int(dq_kernel.block_threads),
                        int(dq_kernel.dynamic_smem),
                    )
                dq_id, dq_threads, dq_smem = dq_cache[flat]
                cfg_off = len(ws_cfg_flat)
                ws_cfg_flat.extend(cfg_list)
                ws_panel_rows.append([
                    int(p.row_offset),
                    int(p.panel_n),
                    int(p.valid_panel_n),
                    int(p.pad_n),
                    code_rows,
                    dq_id,
                    dq_threads,
                    dq_smem,
                    cfg_off,
                    len(cfg_list),
                ])

            ws_meta_list = [
                int(ws_i8_min_m),
                act_id,
                int(act_kernel.block_threads),
                locks_numel,
                int(scratch_bytes),
            ]

        lut = get_format_table(spec.name, dev) if spec.needs_table else None
        max_partials, max_counters = dense_split_workspace_capacity(arch.num_sms)
        dense_ladder = (
            torch.tensor(ladder_rows, dtype=torch.int64, device="cpu")
            if ladder_rows
            else torch.empty((0, 8), dtype=torch.int64, device="cpu")
        )
        ws_meta = torch.tensor(ws_meta_list, dtype=torch.int64, device="cpu")
        ws_panels = (
            torch.tensor(ws_panel_rows, dtype=torch.int64, device="cpu")
            if ws_panel_rows
            else torch.empty((0, 10), dtype=torch.int64, device="cpu")
        )
        ws_gemm_configs = torch.tensor(ws_cfg_flat, dtype=torch.int64, device="cpu")

    with _PLAN_LOCK:
        if cache_generation() != exact_ver or cache_generation() != gen:
            return False
        published = bool(
            torch.ops.ora_vllm.publish_gguf_exact_dense_plan(
                int(device_index),
                fmt_id,
                int(wire_n),
                int(shape_k),
                eff_valid_n,
                bool(has_bias),
                prefill_mode_id,
                bool(allow_scratch),
                int(spec.words),
                bool(spec.has_dscale),
                bool(spec.needs_table),
                bool(arch.sm_major >= 9),
                int(max_partials),
                int(max_counters),
                epoch,
                lut,
                dense_ladder,
                ws_meta,
                ws_panels,
                ws_gemm_configs,
            )
        )
        if published:
            _FAILED_KEYS.pop(key, None)
        return published
