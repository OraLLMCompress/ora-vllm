"""Background JIT builds of the exact_wire kernels of installed layers.

The shape of a layer and the row counts of its calls select its kernels. After :func:`enable` names the
largest call and the activation dtype, every installed layer queues its kernels, and worker threads build
them while start-up continues. A launch whose kernel is still in a build waits for that build only:
``Compiler.compile`` locks per cubin. A launch whose kernel is not listed here builds it.

A build writes a cubin and allocates no GPU memory; the first launch loads the cubin. The queue keeps no
layer and no weight alive.

Parallel build worker count is inherited from the upstream ``humming`` compiler config.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import queue
import threading
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

import torch
from humming.device import DeviceInfo, get_device_index
from humming.utils.cpu import get_parallel_build_workers

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.config import switches
from ora_vllm.kernels.exact_wire.dense import (
    dense_kernel_spec,
    plan_dense_exact_wire,
    resolve_dense_exact_wire_plan,
)
from ora_vllm.kernels.exact_wire.dense_exl3 import (
    dense_exl3_chunk_m,
    dense_exl3_had_kernel_spec,
    dense_exl3_kernel_spec,
    dense_exl3_wave_chunk_m,
    plan_dense_exl3_exact_wire,
    resolve_dense_exl3_plan,
)
from ora_vllm.kernels.exact_wire.dense_exl3_f16acc import (
    dense_exl3_f16acc_had_kernel_spec,
    dense_exl3_f16acc_prefill_kernel_spec,
    dense_f16acc_wave_chunk_m,
    plan_dense_exl3_f16acc_prefill,
)
from ora_vllm.kernels.exact_wire.dense_exl3_ws import dense_exl3_ws_kernel_specs
from ora_vllm.kernels.exact_wire.dense_i8 import (
    dense_i8_prefill_kernel_spec,
    dense_i8_quant_kernel_spec,
    dense_i8_sum_mode,
    dense_i8_wave_chunk_m,
    plan_dense_i8_prefill,
)
from ora_vllm.kernels.exact_wire.dense_ws import dense_ws_kernel_specs
from ora_vllm.kernels.exact_wire.kernels import KernelSpec, _act_cpp_and_tag
from ora_vllm.kernels.exact_wire.moe import moe_kernel_specs
from ora_vllm.kernels.jit import KernelRuntime
from ora_vllm.kernels.ops.routes import (
    EXL3_EXACT_GEMV,
    EXL3_EXACT_PREFILL,
    EXL3_EXACT_PREFILL_F16ACC,
    EXL3_EXACT_SCRATCH_FP16,
    GGUF_EXACT_GEMV,
    GGUF_EXACT_PREFILL,
    GGUF_EXACT_PREFILL_I8,
    GGUF_EXACT_SCRATCH_INT8,
    GGUF_EXACT_SCRATCH_NUMERICS,
    exl3_exact_route,
    gguf_exact_route,
)
from ora_vllm.kernels.tune.store import exact_dense_key, exact_exl3_key, get_store

if TYPE_CHECKING:
    from humming.layer import HummingLayerMeta

    from ora_vllm.kernels.exact_wire.moe import ExactWireBucketedMoe, Exl3ExactMoeExperts, GgufExactMoeExperts

logger = logging.getLogger(__name__)

# Above 256 rows the planners see the row count as a number of tiles of 64 or more rows. Below, the decode
# bands and the small tiles start at any count.
_EVERY_ROW_MAX = 256
_ROW_STEP = 64

ListSpecs = Callable[[Sequence[int], int], Iterable[KernelSpec]]


@dataclasses.dataclass(frozen=True)
class _PrecompileConfig:
    rows: tuple[int, ...]
    act_dtype: torch.dtype


def plan_rows(max_rows: int) -> tuple[int, ...]:
    """The row counts to plan for calls of 1 to ``max_rows`` rows."""
    if max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {max_rows}")
    steps = range(_ROW_STEP, max_rows + 1, _ROW_STEP)
    return tuple(sorted({*range(1, min(max_rows, _EVERY_ROW_MAX) + 1), *steps, max_rows}))


def _chunk_rows(
    rows: Sequence[int], prefill_rows: Sequence[int], chunk_m: Callable[[int], int]
) -> Sequence[int]:
    """The row counts an M-chunked prefill engine plans for calls of ``prefill_rows`` rows.

    The engine plans every chunk, not the call. A chunked call leaves a tail of any size below the chunk,
    also one that is too small to select the engine as a call."""
    chunks = {m: chunk_m(m) for m in prefill_rows}
    if all(chunk == m for m, chunk in chunks.items()):
        return prefill_rows
    # A call between two entries of ``rows`` can still fit in one chunk: cover every integer row count up to
    # one step past the largest sampled chunk so no single-chunk call between sampled rows is missed.
    max_chunk = max(chunks.values())
    largest = min(max_chunk + _ROW_STEP, max(rows))
    return sorted({*(m for m in rows if m <= largest), *range(max_chunk + 1, largest + 1)})


def _tuned_rows(key: str, rows: Sequence[int], arch: Arch) -> tuple[int, ...]:
    """The row counts up to the largest of ``rows`` that a loaded artifact tuned for the cell ``key``."""
    return get_store(sm_version=arch.sm_version, sm_count=arch.num_sms).exact_dense_rows(
        arch.sm_version, key, max(rows, default=0)
    )


def _plans_with_tuned(
    rows: Sequence[int], tuned_rows: Sequence[int], base_at: Callable[[int], object],
    resolve_at: Callable[[int], object],
) -> list:
    """The distinct plans of calls of any row count that ``rows`` samples.

    The heuristic plan of each row stays in the list: a tuned row must not hide the plan of an untuned row
    count near it. A tuned plan also serves row counts below the measured one, so ``rows`` are resolved too:
    the measured row count can lie above the largest call."""
    return list(dict.fromkeys([*map(base_at, rows), *map(resolve_at, rows), *map(resolve_at, tuned_rows)]))


def dense_gguf_kernel_specs(
    fmt_name: str,
    wire_n: int,
    shape_k: int,
    prefill_mode: str,
    allow_scratch: bool,
    rows: Sequence[int],
    arch: Arch,
    *,
    valid_n: int = 0,
    has_bias: bool = False,
) -> list[KernelSpec]:
    """The kernels ``launch_dense_exact_wire`` launches on the current device for calls of ``rows`` rows.

    The BF16 kernel that a call with unaligned output rows falls back to is left out."""
    sm_count, sm_version = arch.num_sms, arch.sm_version
    geometry = (wire_n, shape_k, sm_count, sm_version)
    route = functools.partial(
        gguf_exact_route, fmt=fmt_name, engine="mma", prefill_mode=prefill_mode,
        arch=arch, shape_k=shape_k, allow_scratch=allow_scratch,
    )
    # Where the route changes, also plan the largest call of the route below: the next smaller entry of
    # ``rows`` can have fewer tiles.
    rows = sorted({*rows, *(m - 1 for m in rows if m > 1 and route(m) != route(m - 1))})
    by_route: dict[str, list[int]] = {}
    for m in rows:
        by_route.setdefault(route(m), []).append(m)

    bf16_routes = (GGUF_EXACT_GEMV, GGUF_EXACT_PREFILL)
    tuned_rows = _tuned_rows(exact_dense_key(fmt_name, wire_n, shape_k), rows, arch)
    plans = _plans_with_tuned(
        [m for r in bf16_routes for m in by_route.get(r, ())],
        [m for m in tuned_rows if route(m) in bf16_routes],
        lambda m: plan_dense_exact_wire(fmt_name, m, *geometry),
        lambda m: resolve_dense_exact_wire_plan(fmt_name, m, *geometry),
    )
    specs = [dense_kernel_spec(fmt_name, wire_n, shape_k, plan) for plan in plans]
    if i8_rows := by_route.get(GGUF_EXACT_PREFILL_I8):
        needs_sum = dense_i8_sum_mode(fmt_name) != 0
        i8_rows = _chunk_rows(
            rows, i8_rows, lambda m: dense_i8_wave_chunk_m(m, wire_n, shape_k, sm_count, needs_sum=needs_sum)
        )
        plans = dict.fromkeys(plan_dense_i8_prefill(fmt_name, m, *geometry) for m in i8_rows)
        specs.append(dense_i8_quant_kernel_spec(fmt_name, shape_k))
        specs += [dense_i8_prefill_kernel_spec(fmt_name, wire_n, shape_k, plan) for plan in plans]
    for scratch_route, numerics in GGUF_EXACT_SCRATCH_NUMERICS.items():
        if scratch_route in by_route:
            specs += dense_ws_kernel_specs(
                fmt_name, numerics, wire_n, valid_n or wire_n, shape_k, has_bias,
                sm_version, torch.cuda.current_device(),
            )
    return specs


def dense_exl3_kernel_specs(
    fmt_name: str,
    act_dtype: torch.dtype,
    shape_n: int,
    shape_k: int,
    prefill_mode: str,
    rows: Sequence[int],
    arch: Arch,
    *,
    allow_scratch: bool | None = None,
) -> list[KernelSpec]:
    """The kernels ``launch_dense_exl3_exact_wire`` launches for ``act_dtype`` calls of ``rows`` rows."""
    _, act_tag = _act_cpp_and_tag(act_dtype)
    sm_count = arch.num_sms
    geometry = (shape_n, shape_k, sm_count, arch.sm_version)
    route = functools.partial(
        exl3_exact_route,
        prefill_mode=prefill_mode,
        arch=arch,
        shape_k=shape_k,
        allow_scratch=allow_scratch,
    )
    pos_rows = [m for m in rows if m > 0]
    rows = sorted({*pos_rows, *(m - 1 for m in pos_rows if m > 1 and route(m) != route(m - 1))})
    fp32_rows: list[int] = []
    f16acc_rows: list[int] = []
    scratch_rows: list[int] = []
    for m in rows:
        r = route(m)
        if r == EXL3_EXACT_PREFILL_F16ACC:
            f16acc_rows.append(m)
        elif r == EXL3_EXACT_SCRATCH_FP16:
            scratch_rows.append(m)
        else:
            fp32_rows.append(m)

    # Wave-aware chunking can split a call into (cm, rem); collect every launched chunk row count.
    max_chunk = dense_exl3_chunk_m(shape_k)
    launched_fp32_rows: set[int] = set()
    for m in fp32_rows:
        cm = dense_exl3_wave_chunk_m(fmt_name, m, *geometry)
        launched_fp32_rows.add(cm)
        rem = m % cm
        if rem > 0:
            launched_fp32_rows.add(rem)
    fp32_routes = (EXL3_EXACT_GEMV, EXL3_EXACT_PREFILL)
    tuned_rows = [
        m for m in _tuned_rows(exact_exl3_key(fmt_name, shape_n, shape_k, act_dtype), fp32_rows, arch)
        if m <= max_chunk and route(m) in fp32_routes
    ]
    plans = _plans_with_tuned(
        sorted(launched_fp32_rows), tuned_rows,
        lambda m: plan_dense_exl3_exact_wire(fmt_name, m, *geometry),
        lambda m: resolve_dense_exl3_plan(fmt_name, act_dtype, m, *geometry),
    )
    specs = [dense_exl3_kernel_spec(fmt_name, act_tag, shape_n, shape_k, plan) for plan in plans]
    if any(plan.kind == "prefill" for plan in plans):
        specs.append(dense_exl3_had_kernel_spec(act_tag, shape_k))
    if scratch_rows:
        specs += dense_exl3_ws_kernel_specs(fmt_name, act_tag, shape_k)
    if f16acc_rows:
        f16acc_rows = _chunk_rows(
            rows, f16acc_rows, lambda m: dense_f16acc_wave_chunk_m(m, shape_n, shape_k, sm_count)
        )
        plans = dict.fromkeys(plan_dense_exl3_f16acc_prefill(fmt_name, m, *geometry) for m in f16acc_rows)
        specs.append(dense_exl3_f16acc_had_kernel_spec(act_tag, shape_k))
        specs += [
            dense_exl3_f16acc_prefill_kernel_spec(fmt_name, act_tag, shape_n, shape_k, plan)
            for plan in plans
        ]
    return specs


class KernelPrecompiler:
    """A job queue and its worker threads. A job lists the kernels of one layer shape or builds one kernel.

    The workers are plain daemon threads because an unfinished build must not delay the exit of the
    process. ``concurrent.futures`` joins its threads at exit, also when a daemon thread owns the pool."""

    def __init__(self) -> None:
        self._config: _PrecompileConfig | None = None
        self._seen: set[tuple[object, ...]] = set()
        self._workers: list[threading.Thread] = []
        self._closed = False
        self._lock = threading.Lock()
        # (the layer shape or the kernel, for the log; the job), or None to stop a worker
        self._jobs: queue.Queue[tuple[object, Callable[[], object]] | None] = queue.Queue()

    @property
    def config(self) -> _PrecompileConfig | None:
        """The active immutable ``(rows, act_dtype)`` snapshot, or ``None`` before :meth:`enable`."""
        return self._config

    def enable(self, max_rows: int, act_dtype: torch.dtype) -> None:
        """Accept layers from now on, for ``act_dtype`` calls of up to ``max_rows`` rows."""
        with self._lock:
            prev = self._config
            rows = prev.rows if (prev is not None and prev.rows[-1] == max_rows) else plan_rows(max_rows)
            self._config = _PrecompileConfig(rows=rows, act_dtype=act_dtype)

    def submit(
        self,
        shape: tuple[object, ...],
        device: torch.device,
        list_specs: ListSpecs,
        *,
        config: _PrecompileConfig | None = None,
    ) -> None:
        """Queue the kernels ``list_specs(rows, device_index)`` returns, once per ``shape``, device and
        largest call. Does nothing before :meth:`enable` or for a layer outside CUDA."""
        cfg = self._config if config is None else config
        if cfg is None or not cfg.rows or device.type != "cuda":
            return
        index = get_device_index(device)
        with self._lock:
            if self._closed or self._start_workers_locked() == 0:
                return
            key = (shape, index, cfg.rows[-1])
            if key in self._seen:
                return
            self._seen.add(key)
            self._jobs.put((shape, functools.partial(self._list, list_specs, cfg.rows, index)))

    def wait(self) -> None:
        """Block until every queued kernel is built or has failed."""
        self._jobs.join()

    def close(self) -> None:
        """Reject new submissions, drain pending jobs, and stop worker threads (for test fixtures)."""
        with self._lock:
            self._closed = True
        self.wait()
        with self._lock:
            workers = list(self._workers)
            self._workers.clear()
        for _ in workers:
            self._jobs.put(None)
        for worker in workers:
            worker.join(timeout=5.0)

    def _is_new(self, key: tuple[object, ...]) -> bool:
        with self._lock:
            known = key in self._seen
            self._seen.add(key)
            return not known

    def _start_workers_locked(self) -> int:
        if self._workers:
            return len(self._workers)
        started: list[threading.Thread] = []
        for i in range(get_parallel_build_workers()):
            worker = threading.Thread(
                target=self._work, name=f"exact-wire-precompile-{i}", daemon=True
            )
            try:
                worker.start()
            except Exception:
                logger.warning("exact_wire precompile failed to start worker %d", i, exc_info=True)
                break
            started.append(worker)
        self._workers = started
        return len(started)

    def _list(self, list_specs: ListSpecs, rows: Sequence[int], device_index: int) -> None:
        for spec in list_specs(rows, device_index):
            kernel_cls, kwargs = spec
            if self._is_new((kernel_cls, tuple(sorted(kwargs.items())), device_index)):
                build = functools.partial(KernelRuntime.compile_many, [spec], device=device_index)
                self._jobs.put((spec, build))

    def _work(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                self._jobs.task_done()
                return
            subject, job = item
            try:
                job()
            except BaseException:
                # The launch that needs the kernel builds it again and raises there. Catch BaseException so
                # a SystemExit or fatal error inside a job cannot kill the worker and leave wait() blocked.
                logger.warning("exact_wire precompile failed for %s", subject, exc_info=True)
            finally:
                item = subject = job = None
                self._jobs.task_done()


_PRECOMPILER = KernelPrecompiler()


def enable(max_rows: int, act_dtype: torch.dtype) -> None:
    """Build the kernels of the exact_wire layers installed from now on in the background, for calls of up
    to ``max_rows`` rows with activations of ``act_dtype``."""
    _PRECOMPILER.enable(max_rows, act_dtype)


def wait() -> None:
    """Block until every queued kernel is built or has failed."""
    _PRECOMPILER.wait()


def _list_dense_specs(
    kernel_specs: Callable[..., list[KernelSpec]],
    shape: tuple[object, ...],
    rows: Sequence[int],
    device_index: int,
) -> list[KernelSpec]:
    with torch.cuda.device(device_index):
        return kernel_specs(*shape, rows, Arch.of(device_index))


def _list_moe_specs(
    shape: tuple[object, ...],
    topk: int,
    rows: Sequence[int],
    device_index: int,
) -> list[KernelSpec]:
    arch = Arch.of(device_index)
    return moe_kernel_specs(
        shape,
        topk,
        rows,
        sm_count=int(DeviceInfo(device_index).sm_count),
        sm_major=arch.sm_major,
        sm_version=arch.sm_version,
    )


def precompile_dense_layer(
    meta: HummingLayerMeta,
    device: torch.device,
    *,
    bias_flags: Sequence[bool] | None = None,
) -> None:
    """Queue the kernels of a dense layer that holds an exact_wire weight for the MMA engine.

    ``bias_flags`` overrides ``(bool(meta.has_bias),)`` when runtime bias differs from the installed
    parameter flag (for example segmented layers with sliced runtime bias, or layers with optional
    runtime bias)."""
    cfg = _PRECOMPILER.config
    if cfg is None or device.type != "cuda":
        return
    if meta.exl3_exact is not None:
        # The launch takes the kernel dtype from the activation. ``meta.a_dtype`` can differ: it follows the
        # dtype of the stored parameters.
        allow_scratch = switches.on("ORA_PREFILL_SCRATCH")
        kernel_specs = functools.partial(dense_exl3_kernel_specs, allow_scratch=allow_scratch)
        shape = (
            meta.exl3_exact, cfg.act_dtype, meta.shape_n, meta.shape_k,
            meta.exl3_exact_prefill_mode or "fp32_accum",
        )
        _PRECOMPILER.submit(
            (*shape, allow_scratch, get_store(device_index=device.index).exact_dense_version()),
            device,
            functools.partial(_list_dense_specs, kernel_specs, shape),
            config=cfg,
        )
        return

    from ora_vllm.kernels.tune.store import cache_generation

    valid_n = meta.shape_n - meta.pad_shape_n
    mode = meta.gguf_exact_prefill_mode or "bf16"
    # Read the switch here: a later change must not reach the jobs of this layer.
    allow_scratch = meta.gguf_exact_allow_scratch
    if allow_scratch is None:
        allow_scratch = switches.on("ORA_PREFILL_SCRATCH")
    flags = (
        tuple(dict.fromkeys(bool(b) for b in bias_flags))
        if bias_flags is not None
        else (bool(meta.has_bias),)
    )
    # Only the W8A8 GEMM of the INT8 scratch route has a kernel per has_bias and mainloop tuning.
    largest = gguf_exact_route(
        max(cfg.rows), meta.gguf_exact, engine="mma", prefill_mode=mode, arch=Arch.of(device.index),
        shape_k=meta.shape_k, allow_scratch=allow_scratch,
    )
    int8_scratch = largest == GGUF_EXACT_SCRATCH_INT8
    if not int8_scratch:
        flags = (flags[0],)
    shape = (meta.gguf_exact, meta.shape_n, meta.shape_k, mode, allow_scratch)
    store_ver = (
        get_store(device_index=device.index).exact_dense_version(),
        cache_generation() if int8_scratch else 0,
    )
    for has_bias in flags:
        kernel_specs = functools.partial(dense_gguf_kernel_specs, valid_n=valid_n, has_bias=has_bias)
        dedup_shape: tuple[object, ...] = (*shape, valid_n, has_bias, store_ver)
        _PRECOMPILER.submit(
            dedup_shape,
            device,
            functools.partial(_list_dense_specs, kernel_specs, shape),
            config=cfg,
        )


def precompile_moe_layer(
    experts: GgufExactMoeExperts | Exl3ExactMoeExperts | ExactWireBucketedMoe,
    topk: int,
    device: torch.device,
) -> None:
    """Queue the kernels of an exact_wire MoE layer that routes every token to ``topk`` experts."""
    cfg = _PRECOMPILER.config
    if cfg is None or device.type != "cuda":
        return
    # Snapshot immutable scheduling metadata only: the queue holds no reference to the module or weights,
    # and dropping one layer never suppresses the build for a surviving layer of the same shape.
    shape = experts.kernel_shape
    _PRECOMPILER.submit(
        (*shape, topk, get_store(device_index=device.index).exact_dense_version()),
        device,
        functools.partial(_list_moe_specs, shape, topk),
        config=cfg,
    )
