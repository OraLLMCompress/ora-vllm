"""Forward of a dense EXL3 layer holding a native-bpw strip-major exact_wire on
SM80..SM121 (excluding SM10x/SM11x).

Registered as two custom ops (``ora_vllm.kernels.ops``) so ``torch.compile(fullgraph=True)`` sees the
M-dependent decode/prefill dispatch as one opaque node with sound mutation semantics:
- ``ora_vllm::exl3_exact_gemm`` (functional, ``mutates_args=()``, allocates and returns output)
- ``ora_vllm::exl3_exact_gemm_out`` (in-place, ``mutates_args=["outputs"]``, returns ``None``)
"""

from __future__ import annotations

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.formats.exl3 import ROWS
from ora_vllm.kernels.ops.gguf_exact import (
    _FUSED_STAGE_CAP_BYTES,
    _iter_bounded_2d_chunks,
    as_2d_output_view,
)
from ora_vllm.kernels.ops.routes import (
    EXL3_EXACT_SCRATCH_FP16,
    exl3_exact_route,
    validate_exl3_exact_prefill_mode,
)


def _run_exl3_exact_gemm(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    outputs: torch.Tensor | None,
    workspace_slot: int,
    bias: torch.Tensor | None,
    fmt: str,
    locks: torch.Tensor | None = None,
    prefill_mode: str = "fp32_accum",
) -> torch.Tensor:
    validate_exl3_exact_prefill_mode(prefill_mode)
    if not fmt:
        raise ValueError("humming_exl3_exact_gemm requires explicit fmt (e.g. 'K3.5:mul1')")
    if wire.ndim != 3 or int(wire.shape[0]) <= 0:
        raise ValueError(f"humming_exl3_exact_gemm: wire must be 3D with rb > 0, got {tuple(wire.shape)}")
    shape_n = int(wire.shape[0]) * ROWS
    if inputs.ndim < 1:
        raise ValueError(
            f"humming_exl3_exact_gemm: inputs must be at least 1D, got shape {tuple(inputs.shape)}"
        )
    shape_k = int(inputs.shape[-1])
    if shape_k <= 0:
        raise ValueError(f"humming_exl3_exact_gemm: inputs last dim must be positive, got {shape_k}")
    m = int(inputs.numel() // shape_k)

    out = None if outputs is None else as_2d_output_view(outputs, m, shape_n)
    if out is not None:
        # Validate disjointness against the ORIGINAL inputs tensor BEFORE any contiguity/alignment
        # clone so aliasing an unaligned input with outputs is never silently masked.
        from ora_vllm.kernels.exact_wire.kernels import _require_disjoint_buffers

        _require_disjoint_buffers(
            [("outputs", out)],
            [
                ("inputs", inputs),
                ("wire", wire),
                ("su", su),
                ("sv", sv),
                ("bias", bias),
                ("locks", locks),
                ("outputs", out),
            ],
        )

    from ora_vllm.kernels.exact_wire.dense import is_dense_kernel_input
    from ora_vllm.kernels.exact_wire.dense_exl3 import launch_dense_exl3_exact_wire

    try:
        x2: torch.Tensor | None = inputs if inputs.ndim == 2 else inputs.view(-1, shape_k)
    except RuntimeError:
        x2 = None

    if x2 is not None and is_dense_kernel_input(x2):
        y = launch_dense_exl3_exact_wire(
            x2,
            wire,
            su,
            sv,
            fmt_name=fmt,
            bias=bias,
            out=out,
            workspace_slot=workspace_slot,
            split_counters=locks,
            prefill_mode=prefill_mode,
        )
        return y.view(*inputs.shape[:-1], shape_n)

    route_arch = Arch.of(inputs.device) if inputs.is_cuda else None
    route = exl3_exact_route(m, prefill_mode, arch=route_arch, shape_k=shape_k)
    if x2 is not None and route == EXL3_EXACT_SCRATCH_FP16:
        # Scratch prefill stages strided/unaligned 2D rows inside its 96 MiB activation budget.
        y = launch_dense_exl3_exact_wire(
            x2,
            wire,
            su,
            sv,
            fmt_name=fmt,
            bias=bias,
            out=out,
            workspace_slot=workspace_slot,
            split_counters=locks,
            prefill_mode=prefill_mode,
        )
        return y.view(*inputs.shape[:-1], shape_n)

    # Bounded-slice staging for non-viewable ND inputs (e.g. transposed 3D) or strided 2D inputs
    # taking a fused path: never clone the full tensor above _FUSED_STAGE_CAP_BYTES (32 MiB), and
    # keep combined staging + kernel scratch strictly within the 96 MiB activation cap.
    y = (
        torch.empty((m, shape_n), dtype=inputs.dtype, device=inputs.device)
        if out is None
        else out
    )
    if m == 0:
        launch_dense_exl3_exact_wire(
            inputs.reshape(0, shape_k),
            wire,
            su,
            sv,
            fmt_name=fmt,
            bias=bias,
            out=y,
            workspace_slot=workspace_slot,
            split_counters=locks,
            prefill_mode=prefill_mode,
            allow_scratch=False,
        )
        return y.view(*inputs.shape[:-1], shape_n)

    row_bytes = max(1, shape_k * inputs.element_size())
    max_rows = max(1, _FUSED_STAGE_CAP_BYTES // row_bytes)
    row0 = 0
    for chunk in _iter_bounded_2d_chunks(x2 if x2 is not None else inputs, max_rows):
        cm = int(chunk.shape[0])
        y_slice = y[row0 : row0 + cm]
        if (
            route == EXL3_EXACT_SCRATCH_FP16
            and exl3_exact_route(cm, prefill_mode, arch=route_arch, shape_k=shape_k)
            == EXL3_EXACT_SCRATCH_FP16
        ):
            from ora_vllm.kernels.exact_wire.dense_exl3_ws import (
                _EXL3_WS_ALLOCATOR_HEADROOM,
                DENSE_EXL3_WS_ACT_CAP_BYTES,
                launch_dense_exl3_ws_prefill,
            )

            launch_dense_exl3_ws_prefill(
                chunk,
                wire,
                su,
                sv,
                fmt_name=fmt,
                bias=bias,
                out=y_slice,
                split_counters=locks,
                allow_scratch=True,
                act_cap_bytes=DENSE_EXL3_WS_ACT_CAP_BYTES - _EXL3_WS_ALLOCATOR_HEADROOM - chunk.nbytes,
            )
        else:
            launch_dense_exl3_exact_wire(
                chunk,
                wire,
                su,
                sv,
                fmt_name=fmt,
                bias=bias,
                out=y_slice,
                workspace_slot=workspace_slot,
                split_counters=locks,
                prefill_mode=prefill_mode,
                allow_scratch=False,
            )
        row0 += cm
    return y.view(*inputs.shape[:-1], shape_n)


def humming_exl3_exact_gemm(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    locks: torch.Tensor | None = None,
    prefill_mode: str = "fp32_accum",
) -> torch.Tensor:
    """Functional dense EXL3 exact_wire GEMM: allocates and returns ``(..., N)`` fp16/bf16 output.

    When ``locks`` is provided, it must be a zero-initialized 1D contiguous ``int32`` CUDA buffer
    and launches sharing it must be serialized (e.g. ordered on one stream); pass ``locks=None``
    for independent per-graph counters."""
    return _run_exl3_exact_gemm(
        inputs, wire, su, sv, None, workspace_slot, bias, fmt, locks, prefill_mode
    )


def _humming_exl3_exact_gemm_fake(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    locks: torch.Tensor | None = None,
    prefill_mode: str = "fp32_accum",
) -> torch.Tensor:
    validate_exl3_exact_prefill_mode(prefill_mode)
    shape_n = wire.shape[0] * ROWS
    return inputs.new_empty((*inputs.shape[:-1], shape_n))


def humming_exl3_exact_gemm_out(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    outputs: torch.Tensor,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    locks: torch.Tensor | None = None,
    prefill_mode: str = "fp32_accum",
) -> None:
    """In-place dense EXL3 exact_wire GEMM: writes ``outputs`` (may be strided) and returns None.

    When ``locks`` is provided, it must be a zero-initialized 1D contiguous ``int32`` CUDA buffer
    and launches sharing it must be serialized (e.g. ordered on one stream); pass ``locks=None``
    for independent per-graph counters."""
    _run_exl3_exact_gemm(
        inputs, wire, su, sv, outputs, workspace_slot, bias, fmt, locks, prefill_mode
    )


def _humming_exl3_exact_gemm_out_fake(
    inputs: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    outputs: torch.Tensor,
    workspace_slot: int = 0,
    bias: torch.Tensor | None = None,
    fmt: str = "",
    locks: torch.Tensor | None = None,
    prefill_mode: str = "fp32_accum",
) -> None:
    validate_exl3_exact_prefill_mode(prefill_mode)
    return None
