"""Process-lifetime scratch-buffer caches shared by the wire kernels.

Buffers are allocated per (device, stream, shape, slot) for eager reuse and
freshly allocated during CUDA graph capture so independent streams or graphs
never race on split-K partials or atomic reduction counters.
"""

from __future__ import annotations

import functools
import json
from typing import ClassVar

import torch


@functools.lru_cache(maxsize=256)
def uses_flat_weight(layer_config: str, device_index: int) -> bool:
    """Whether the mainloop of ``layer_config`` reads its B operand in flat layout."""
    from humming.config import LayerConfig

    obj = json.loads(layer_config)
    obj.pop("sublayer_name", None)
    with torch.cuda.device(device_index):
        return bool(LayerConfig(**obj).use_flat_weight)


class SplitKWorkspace:
    """Per-(device, stream, split_k, n, rows, slot) fp32 partials + zeroed counters.

    ``rows`` is the batched-decode M (blockIdx.z): partials are
    (rows * split_k, n) with one (split_k, n) slice per row, counters one
    int per (row, 64-row tile). The counters self-reset via atomicInc wrap,
    so the one-time zero fill at allocation is the only initialization ever
    needed.

    During CUDA graph capture, allocates a graph-private buffer pair from the
    capture memory pool so distinct graphs never share atomic reduction state.
    Outside capture, keys reuse by the active CUDA stream pointer plus ``slot``.
    """

    _cache: ClassVar[
        dict[tuple[int, int, int, int, int, int], tuple[torch.Tensor, torch.Tensor]]
    ] = {}

    @classmethod
    def get(
        cls,
        device_index: int,
        split_k: int,
        shape_n: int,
        rows: int = 1,
        slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = torch.device("cuda", device_index)
        if torch.cuda.is_current_stream_capturing():
            partials = torch.empty(rows * split_k, shape_n, dtype=torch.float32, device=device)
            counters = torch.zeros(rows * (shape_n // 64), dtype=torch.int32, device=device)
            return partials, counters
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        key = (device_index, stream_ptr, split_k, shape_n, rows, slot)
        buf = cls._cache.get(key)
        if buf is None:
            partials = torch.empty(rows * split_k, shape_n, dtype=torch.float32, device=device)
            counters = torch.zeros(rows * (shape_n // 64), dtype=torch.int32, device=device)
            buf = (partials, counters)
            cls._cache[key] = buf
        return buf
