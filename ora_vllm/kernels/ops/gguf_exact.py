"""Forward of a dense layer that holds an exact-GGUF wire on SM80..SM121 (excluding SM10x/SM11x),
``engine="mma"``, covering all 16 lossless GGUF formats (decode, BF16/INT8 prefill, split-K,
natural-order bias, ``valid_n <= wire_n``, strided outputs).

Registered as two custom ops (``ora_vllm.kernels.ops``) so ``torch.compile`` sees the M-dependent
choice as one opaque node with sound mutation semantics:
- ``ora_vllm::gguf_exact_gemm`` (functional, ``mutates_args=()``, allocates and returns output)
- ``ora_vllm::gguf_exact_gemm_out`` (in-place, ``mutates_args=("outputs",)``, returns ``None``)
"""

from __future__ import annotations

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.formats.gguf.exact_wire import ROWS
from ora_vllm.kernels.ops.routes import (
    GGUF_EXACT_PREFILL,
    GGUF_EXACT_PREFILL_I8,
    GGUF_EXACT_SCRATCH_NUMERICS,
    validate_gguf_exact_prefill_mode,
)

# Lazily populated on first eager execution so importing the package stays lightweight.
_DENSE_EXACT_API: tuple | None = None


def _dense_exact_api():
    global _DENSE_EXACT_API
    if _DENSE_EXACT_API is None:
        from ora_vllm.kernels.exact_wire.dense import (
            DENSE_DECODE_MAX_M,
            dense_exact_wire_route,
            is_dense_kernel_input,
            launch_dense_exact_wire,
            resolve_dense_exact_wire_plan,
        )
        from ora_vllm.kernels.exact_wire.kernels import _require_disjoint_buffers

        _DENSE_EXACT_API = (
            DENSE_DECODE_MAX_M,
            dense_exact_wire_route,
            is_dense_kernel_input,
            launch_dense_exact_wire,
            resolve_dense_exact_wire_plan,
            _require_disjoint_buffers,
        )
    return _DENSE_EXACT_API


def as_2d_output_view(outputs: torch.Tensor, m: int, out_n: int) -> torch.Tensor:
    """Return a zero-copy ``(m, out_n)`` view of ``outputs`` or raise ``ValueError`` (never
    silently allocate a copy that ``humming_gguf_exact_gemm_out`` would discard)."""
    if outputs.ndim == 2:
        if tuple(outputs.shape) != (m, out_n):
            raise ValueError(
                f"exact-GGUF outputs shape {tuple(outputs.shape)} != expected ({m}, {out_n})"
            )
        return outputs
    try:
        return outputs.view(m, out_n)
    except RuntimeError as exc:
        raise ValueError(
            f"exact-GGUF outputs with shape {tuple(outputs.shape)} and stride "
            f"{tuple(outputs.stride())} cannot be viewed as ({m}, {out_n}) without copying"
        ) from exc


_FUSED_STAGE_CAP_BYTES = 32 * 1024 * 1024


def _ensure_aligned_contiguous(t: torch.Tensor) -> torch.Tensor:
    if t.is_contiguous() and (t.numel() == 0 or (int(t.data_ptr()) & 15) == 0):
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _iter_bounded_2d_chunks(t: torch.Tensor, max_rows: int):
    """Yield contiguous, 16-byte-aligned 2D chunks of <= ``max_rows`` rows without cloning ``t``."""
    shape_k = int(t.shape[-1])
    rows = int(t.numel() // shape_k) if shape_k > 0 else 0
    if rows <= max_rows:
        yield _ensure_aligned_contiguous(t.reshape(rows, shape_k))
        return
    if t.ndim == 2:
        chunks = -(-rows // max_rows)
        for i in range(chunks):
            r0, r1 = rows * i // chunks, rows * (i + 1) // chunks
            yield _ensure_aligned_contiguous(t[r0:r1])
        return
    d0 = int(t.shape[0])
    inner = rows // d0
    if inner > max_rows:
        for i in range(d0):
            yield from _iter_bounded_2d_chunks(t[i], max_rows)
    else:
        step_d0 = max(1, max_rows // inner)
        chunks = -(-d0 // step_d0)
        for i in range(chunks):
            b0, b1 = d0 * i // chunks, d0 * (i + 1) // chunks
            yield _ensure_aligned_contiguous(t[b0:b1].reshape((b1 - b0) * inner, shape_k))


def _run_gguf_exact_gemm(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    outputs: torch.Tensor | None,
    workspace_slot: int,
    bias: torch.Tensor | None,
    fmt: str,
    engine: str,
    valid_n: int,
    prefill_mode: str = "bf16",
    locks: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
) -> torch.Tensor:
    if engine != "mma":
        raise ValueError(f"unsupported exact-GGUF engine {engine!r}; expected 'mma'")
    if not fmt:
        raise ValueError("humming_gguf_exact_gemm(engine='mma') requires explicit fmt")
    validate_gguf_exact_prefill_mode(prefill_mode)
    (
        DENSE_DECODE_MAX_M,
        dense_exact_wire_route,
        is_dense_kernel_input,
        launch_dense_exact_wire,
        resolve_dense_exact_wire_plan,
        _require_disjoint_buffers,
    ) = _dense_exact_api()
    wire_n = wire.shape[0] * ROWS
    out_n = valid_n if valid_n > 0 else wire_n
    shape_k = int(inputs.shape[-1])
    m = int(inputs.numel() // shape_k) if shape_k > 0 else 0
    out = None if outputs is None else as_2d_output_view(outputs, m, out_n)

    try:
        x2: torch.Tensor | None = inputs if inputs.ndim == 2 else inputs.view(-1, shape_k)
    except RuntimeError:
        x2 = None

    # Fast path: zero-copy 2D view accepted directly by the selected engine (contiguous/aligned
    # inputs, or strided 2D inputs entering the bounded-chunk scratch engines). The engine
    # validates all operand aliasing (including out and locks against x2) before any write.
    if x2 is not None and is_dense_kernel_input(x2):
        y = launch_dense_exact_wire(
            x2,
            wire,
            dscale,
            fmt_name=fmt,
            valid_n=out_n,
            bias=bias,
            out=out,
            workspace_slot=workspace_slot,
            split_counters=locks,
            prefill_mode=prefill_mode,
            allow_scratch=allow_scratch,
        )
        return y if inputs.ndim == 2 else y.view(*inputs.shape[:-1], out_n)

    # Resolve the route once on the whole call so bounded staging keeps identical activation
    # numerics across every slice regardless of input layout.
    route = dense_exact_wire_route(
        inputs if x2 is None else x2,
        fmt,
        out_n,
        prefill_mode=prefill_mode,
        out=out,
        allow_scratch=allow_scratch,
    )
    if x2 is not None and route in GGUF_EXACT_SCRATCH_NUMERICS:
        y = launch_dense_exact_wire(
            x2,
            wire,
            dscale,
            fmt_name=fmt,
            valid_n=out_n,
            bias=bias,
            out=out,
            workspace_slot=workspace_slot,
            split_counters=locks,
            prefill_mode=prefill_mode,
            allow_scratch=allow_scratch,
        )
        return y if inputs.ndim == 2 else y.view(*inputs.shape[:-1], out_n)

    # Bounded-slice staging for non-viewable ND inputs (e.g. transposed 3D) or strided 2D
    # inputs taking a fused path, keeping temporary activation staging strictly <= 32 MiB.
    # Check aliasing against the original inputs before cloning/chunking hides overlap.
    _require_disjoint_buffers(
        [("out", out), ("locks", locks)], [("inputs", inputs), ("locks", locks), ("out", out)]
    )
    y = (
        torch.empty((m, out_n), dtype=inputs.dtype, device=inputs.device)
        if out is None
        else out
    )
    if m == 0:
        launch_dense_exact_wire(
            inputs.reshape(0, shape_k),
            wire,
            dscale,
            fmt_name=fmt,
            valid_n=out_n,
            bias=bias,
            out=y,
            workspace_slot=workspace_slot,
            split_counters=locks,
            prefill_mode="bf16",
            allow_scratch=False,
        )
        return y.view(*inputs.shape[:-1], out_n)

    scratch_mode = GGUF_EXACT_SCRATCH_NUMERICS.get(route)
    if scratch_mode is not None:
        from ora_vllm.kernels.exact_wire.dense_ws import launch_dense_ws_prefill
    elif route == GGUF_EXACT_PREFILL_I8:
        from ora_vllm.kernels.exact_wire.dense_i8 import launch_dense_i8_prefill

    row_bytes = max(1, shape_k * inputs.element_size())
    max_rows = max(1, _FUSED_STAGE_CAP_BYTES // row_bytes)
    row0 = 0
    for chunk in _iter_bounded_2d_chunks(x2 if x2 is not None else inputs, max_rows):
        cm = int(chunk.shape[0])
        y_slice = y[row0 : row0 + cm]
        if scratch_mode is not None:
            launch_dense_ws_prefill(
                chunk,
                wire,
                dscale,
                fmt_name=fmt,
                mode=scratch_mode,
                valid_n=out_n,
                bias=bias,
                out=y_slice,
                split_counters=locks,
                _check_min_m=False,
            )
        elif route == GGUF_EXACT_PREFILL_I8:
            launch_dense_i8_prefill(
                chunk,
                wire,
                dscale,
                fmt_name=fmt,
                valid_n=out_n,
                bias=bias,
                out=y_slice,
                workspace_slot=workspace_slot,
                split_counters=locks,
            )
        else:
            chunk_plan = None
            if route == GGUF_EXACT_PREFILL and cm <= DENSE_DECODE_MAX_M and chunk.is_cuda:
                arch = Arch.of(chunk.device.index)
                chunk_plan = resolve_dense_exact_wire_plan(
                    fmt, DENSE_DECODE_MAX_M + 1, wire_n, shape_k, arch.num_sms, arch.sm_version
                )
            launch_dense_exact_wire(
                chunk,
                wire,
                dscale,
                fmt_name=fmt,
                valid_n=out_n,
                bias=bias,
                out=y_slice,
                workspace_slot=workspace_slot,
                split_counters=locks,
                plan=chunk_plan,
                prefill_mode="bf16",
                allow_scratch=False,
            )
        row0 += cm
        del chunk
    return y.view(*inputs.shape[:-1], out_n)


def humming_gguf_exact_gemm(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    engine: str = "mma",
    valid_n: int = 0,
    prefill_mode: str = "bf16",
    locks: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
) -> torch.Tensor:
    """Functional exact-GGUF GEMM: allocates and returns ``(..., valid_n)`` bf16 output.

    When ``locks`` is provided, it must be a zero-initialized 1D contiguous ``int32`` CUDA buffer
    and launches sharing it must be serialized (e.g. ordered on one stream); pass ``locks=None``
    for independent per-graph counters.

    ``allow_scratch=False`` keeps a call off the temporary weight buffer; None reads
    ``ORA_PREFILL_SCRATCH``."""
    return _run_gguf_exact_gemm(
        inputs, wire, dscale, None, workspace_slot, bias, fmt, engine, valid_n, prefill_mode, locks,
        allow_scratch,
    )


def _humming_gguf_exact_gemm_fake(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    engine: str = "mma",
    valid_n: int = 0,
    prefill_mode: str = "bf16",
    locks: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
) -> torch.Tensor:
    if engine != "mma":
        raise ValueError(f"unsupported exact-GGUF engine {engine!r}; expected 'mma'")
    validate_gguf_exact_prefill_mode(prefill_mode, engine=engine)
    out_n = valid_n if valid_n > 0 else wire.shape[0] * ROWS
    return inputs.new_empty((*inputs.shape[:-1], out_n))


def humming_gguf_exact_gemm_out(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    outputs: torch.Tensor,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    engine: str = "mma",
    valid_n: int = 0,
    prefill_mode: str = "bf16",
    locks: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
) -> None:
    """In-place exact-GGUF GEMM: writes ``outputs`` (may be a strided column slice) and returns None.

    When ``locks`` is provided, it must be a zero-initialized 1D contiguous ``int32`` CUDA buffer
    and launches sharing it must be serialized (e.g. ordered on one stream); pass ``locks=None``
    for independent per-graph counters.

    ``allow_scratch=False`` keeps a call off the temporary weight buffer; None reads
    ``ORA_PREFILL_SCRATCH``."""
    _run_gguf_exact_gemm(
        inputs, wire, dscale, outputs, workspace_slot, bias, fmt, engine, valid_n, prefill_mode, locks,
        allow_scratch,
    )


def _humming_gguf_exact_gemm_out_fake(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    outputs: torch.Tensor,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    engine: str = "mma",
    valid_n: int = 0,
    prefill_mode: str = "bf16",
    locks: torch.Tensor | None = None,
    allow_scratch: bool | None = None,
) -> None:
    if engine != "mma":
        raise ValueError(f"unsupported exact-GGUF engine {engine!r}; expected 'mma'")
    validate_gguf_exact_prefill_mode(prefill_mode, engine=engine)
    return None
