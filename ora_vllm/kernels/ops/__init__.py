"""Custom torch.compile-safe operators for ``ora-vllm`` exact-wire kernels.

Registered under the ``ora_vllm`` namespace (never colliding with upstream
``humming::*`` ops) with shape-only fake implementations so
``torch.compile(fullgraph=True)`` treats M-dependent decode/prefill dispatch
as a single opaque node.
"""

from __future__ import annotations

import torch

from ora_vllm.kernels.ops.exl3_exact import (
    _humming_exl3_exact_gemm_fake,
    _humming_exl3_exact_gemm_out_fake,
    humming_exl3_exact_gemm,
    humming_exl3_exact_gemm_out,
)
from ora_vllm.kernels.ops.gguf_exact import (
    _humming_gguf_exact_gemm_fake,
    _humming_gguf_exact_gemm_out_fake,
    humming_gguf_exact_gemm,
    humming_gguf_exact_gemm_out,
)


@torch.library.custom_op("ora_vllm::gguf_exact_gemm", mutates_args=())
def gguf_exact_gemm(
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
    return humming_gguf_exact_gemm(
        inputs,
        wire,
        dscale,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        engine=engine,
        valid_n=valid_n,
        prefill_mode=prefill_mode,
        locks=locks,
        allow_scratch=allow_scratch,
    )


@gguf_exact_gemm.register_fake
def _gguf_exact_gemm_fake(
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
    return _humming_gguf_exact_gemm_fake(
        inputs,
        wire,
        dscale,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        engine=engine,
        valid_n=valid_n,
        prefill_mode=prefill_mode,
        locks=locks,
        allow_scratch=allow_scratch,
    )


@torch.library.custom_op("ora_vllm::gguf_exact_gemm_out", mutates_args=("outputs",))
def gguf_exact_gemm_out(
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
    humming_gguf_exact_gemm_out(
        inputs,
        wire,
        dscale,
        outputs,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        engine=engine,
        valid_n=valid_n,
        prefill_mode=prefill_mode,
        locks=locks,
        allow_scratch=allow_scratch,
    )


@gguf_exact_gemm_out.register_fake
def _gguf_exact_gemm_out_fake(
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
    return _humming_gguf_exact_gemm_out_fake(
        inputs,
        wire,
        dscale,
        outputs,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        engine=engine,
        valid_n=valid_n,
        prefill_mode=prefill_mode,
        locks=locks,
        allow_scratch=allow_scratch,
    )


@torch.library.custom_op("ora_vllm::exl3_exact_gemm", mutates_args=())
def exl3_exact_gemm(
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
    return humming_exl3_exact_gemm(
        inputs,
        wire,
        su,
        sv,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        locks=locks,
        prefill_mode=prefill_mode,
    )


@exl3_exact_gemm.register_fake
def _exl3_exact_gemm_fake(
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
    return _humming_exl3_exact_gemm_fake(
        inputs,
        wire,
        su,
        sv,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        locks=locks,
        prefill_mode=prefill_mode,
    )


@torch.library.custom_op("ora_vllm::exl3_exact_gemm_out", mutates_args=("outputs",))
def exl3_exact_gemm_out(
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
    humming_exl3_exact_gemm_out(
        inputs,
        wire,
        su,
        sv,
        outputs,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        locks=locks,
        prefill_mode=prefill_mode,
    )


@exl3_exact_gemm_out.register_fake
def _exl3_exact_gemm_out_fake(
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
    return _humming_exl3_exact_gemm_out_fake(
        inputs,
        wire,
        su,
        sv,
        outputs,
        workspace_slot=workspace_slot,
        bias=bias,
        fmt=fmt,
        locks=locks,
        prefill_mode=prefill_mode,
    )


__all__ = [
    "exl3_exact_gemm",
    "exl3_exact_gemm_out",
    "gguf_exact_gemm",
    "gguf_exact_gemm_out",
]
