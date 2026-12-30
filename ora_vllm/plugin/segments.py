"""Concurrent segmented execution for mixed-format fused dense linears.

Registered as ``ora_vllm::segmented_gemm`` so ``torch.compile`` sees a mixed
fused linear (e.g. ``QKVParallelLinear`` mixing ``IQ2_XXS`` Q and ``Q8_0`` KV,
or ``MergedColumnParallelLinear`` mixing ``IQ2_S`` gate and ``IQ1_M`` up) as
one opaque custom op with stable strides and CUDA-graph-capturable side-stream
parallelism.
"""

from __future__ import annotations

import dataclasses
import weakref
from typing import Any

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.config import switches

_SLICE_ALIGN = 8  # 16-byte alignment for 16-bit outputs


@dataclasses.dataclass
class _Entry:
    layer: weakref.ref
    method: weakref.ref
    strided: list[bool]
    bounds: list[tuple[int, int]]
    min_m: int
    max_m: int

    def resolve(self) -> tuple[torch.nn.Module, Any]:
        layer, method = self.layer(), self.method()
        if layer is None or method is None:
            raise RuntimeError("ora_vllm::segmented_gemm: layer was garbage collected")
        return layer, method


_REGISTRY: dict[str, _Entry] = {}
_REG_SEQ = 0
_STREAMS: dict[int, list[torch.cuda.Stream]] = {}


def enabled() -> bool:
    return switches.on("ORA_SEGMENT_CONCURRENCY")


def _layer_device(layer: torch.nn.Module) -> torch.device:
    first: torch.device | None = None
    for t in (*layer.parameters(), *layer.buffers()):
        if first is None:
            first = t.device
        if t.device.type == "cuda":
            return t.device
    return first if first is not None else torch.device("cpu")


def _side_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    if count <= 0:
        return []
    idx = int(device.index or 0)
    pool = _STREAMS.setdefault(idx, [])
    if len(pool) < count:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"ora_vllm segment concurrency: side-stream pool has {len(pool)}, need {count} during capture"
            )
        with torch.cuda.device(device):
            pool.extend(torch.cuda.Stream() for _ in range(count - len(pool)))
    return pool[:count]


def registry_key(layer: torch.nn.Module) -> str:
    global _REG_SEQ
    base = (getattr(layer, "prefix", "") or "") or type(layer).__name__
    existing = _REGISTRY.get(base)
    if existing is None or existing.layer() is None or existing.layer() is layer:
        return base
    _REG_SEQ += 1
    return f"{base}#{_REG_SEQ}"


def register_layer(layer: torch.nn.Module, method: Any) -> str:
    """Register a segmented layer and warm its side-stream pool before CUDA-graph capture."""
    device = _layer_device(layer)
    segments = list(method.segments)
    if device.type == "cuda" and len(segments) > 1:
        _side_streams(device, len(segments) - 1)
    bounds: list[tuple[int, int]] = []
    lo = 0
    for seg in segments:
        bounds.append((lo, lo + seg.shape_n))
        lo += seg.shape_n
    total = bounds[-1][1] if bounds else 0
    strided = [
        bool(seg.supports_strided_outputs and total % _SLICE_ALIGN == 0 and b_lo % _SLICE_ALIGN == 0)
        for seg, (b_lo, _b_hi) in zip(segments, bounds, strict=True)
    ]

    # Determine concurrency window respecting SM89 mixed-exact serialization (M=1 serial, M=2..8 fork)
    min_m, max_m = 1, 0
    if len(segments) > 1 and device.type == "cuda":
        arch = Arch.of(device)
        decode_caps = [seg.decode_max_m for seg in segments if seg.decode_max_m > 0]
        if decode_caps:
            has_exact = any(seg.is_exact_wire for seg in segments)
            has_non_exact = any(not seg.is_exact_wire for seg in segments)
            if arch.sm_version == 89 and has_exact and has_non_exact:
                min_m = 2
                max_m = min(decode_caps)
            else:
                min_m = 1
                max_m = max(decode_caps)
        cap_override = switches.opt_int("ORA_SEGMENT_CONCURRENCY_MAX_M")
        if cap_override is not None:
            max_m = min(max_m, max(0, int(cap_override)))

    key = registry_key(layer)
    entry = _Entry(
        layer=weakref.ref(layer),
        method=weakref.ref(method),
        strided=strided,
        bounds=bounds,
        min_m=min_m,
        max_m=max_m,
    )
    _REGISTRY[key] = entry

    def _cleanup(k: str = key, expected: _Entry = entry) -> None:
        if _REGISTRY.get(k) is expected:
            _REGISTRY.pop(k, None)

    weakref.finalize(layer, _cleanup)
    return key


def _run_into(
    entry: _Entry,
    layer: torch.nn.Module,
    method: Any,
    flat: torch.Tensor,
    idx: int,
    seg: Any,
    out: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    forked: bool,
) -> None:
    lo, hi = entry.bounds[idx]
    dst = out[:, lo:hi]
    seg_bias = None if bias is None else bias.narrow(0, lo, hi - lo).contiguous()
    if entry.strided[idx]:
        res = method.forward_segment(
            layer, flat, seg, outputs=dst, bias=seg_bias, forked=forked
        )
        if res.data_ptr() == dst.data_ptr():
            return
        dst.copy_(res.reshape(dst.shape))
        return
    # Non-strided segment (e.g. unmodified upstream humming Q8_0/Q2_0 or DecodeGemvQ8):
    # always write to a contiguous staging buffer then copy into dst.
    res = method.forward_segment(layer, flat, seg, outputs=None, bias=seg_bias, forked=forked)
    dst.copy_(res.reshape(dst.shape))


def _run_segments(
    entry: _Entry, flat: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    layer, method = entry.resolve()
    segments = list(method.segments)
    m = int(flat.shape[0])
    if len(segments) == 1:
        seg0 = segments[0]
        seg_bias = None if bias is None else bias.contiguous()
        return method.forward_segment(
            layer, flat, seg0, outputs=None, bias=seg_bias, forked=False
        ).reshape(m, seg0.shape_n)

    out = flat.new_empty((m, entry.bounds[-1][1]))
    can_fork = (
        enabled()
        and flat.device.type == "cuda"
        and entry.min_m <= m <= entry.max_m
    )
    if not can_fork:
        for i, seg in enumerate(segments):
            _run_into(entry, layer, method, flat, i, seg, out, bias, forked=False)
        return out

    main = torch.cuda.current_stream(flat.device)
    sides = _side_streams(flat.device, len(segments) - 1)
    for side in sides:
        side.wait_stream(main)
    for side, (idx, seg) in zip(sides, enumerate(segments[1:], start=1), strict=True):
        with torch.cuda.stream(side):
            _run_into(entry, layer, method, flat, idx, seg, out, bias, forked=True)
    _run_into(entry, layer, method, flat, 0, segments[0], out, bias, forked=True)
    for side in sides:
        main.wait_stream(side)
    return out


@torch.library.custom_op("ora_vllm::segmented_gemm", mutates_args=())
def segmented_gemm(
    x: torch.Tensor,
    params: list[torch.Tensor],
    key: str,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    flat = x.reshape(-1, x.size(-1))
    out = _run_segments(_REGISTRY[key], flat, bias=bias)
    return out.reshape(*x.shape[:-1], out.size(-1))


@segmented_gemm.register_fake
def _segmented_gemm_fake(
    x: torch.Tensor,
    params: list[torch.Tensor],
    key: str,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    _, method = _REGISTRY[key].resolve()
    total = sum(s.shape_n for s in method.segments)
    return x.new_empty((*x.shape[:-1], total))
