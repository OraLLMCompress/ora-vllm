"""Argument checks and launchers for GGUF exact_wire MoE routing, SiLU-mul, and finalization."""

from __future__ import annotations

import ctypes

import torch

from ora_vllm.kernels.exact_wire.common import (
    _act_cpp_and_tag,
    _check_expert_range,
    _check_grid_block,
    _check_route_signature,
    _record_route_signature,
    _require,
    _require_disjoint_buffers,
    _require_same_cuda_device,
    build_kernel,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    MAX_ROUTE_PAIRS,
    META_HEAD,
    ROUTE_MULTI_CTAS,
    ROUTE_MULTI_MIN_PAIRS,
    VALID_PREFILL_BF16_KTS,
    VALID_ROUTE_KTS,
    finalize_kernel_spec,
    max_tiles_bound,
    meta_ints,
    route_kernel_specs,
    silu_kernel_spec,
)
from ora_vllm.kernels.jit import launch_kernel


def check_route_args(
    topk_ids: torch.Tensor,
    meta: torch.Tensor,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    *,
    e_off: int = 0,
    route_scratch: torch.Tensor | None = None,
    allow_cpu: bool = False,
) -> None:
    _require(kT in VALID_ROUTE_KTS, f"kT must be in {VALID_ROUTE_KTS}, got {kT}")
    _require(m >= 0 and topk >= 1, f"bad route dims m={m}, topk={topk}")
    _check_expert_range(e_off, e_local, "route")
    pairs = m * topk
    _require(pairs <= MAX_ROUTE_PAIRS, f"grouped route pairs={pairs} exceeds limit {MAX_ROUTE_PAIRS}")
    _require(
        max_tiles >= max_tiles_bound(m, topk, e_local, kT),
        f"max_tiles={max_tiles} < required {max_tiles_bound(m, topk, e_local, kT)}",
    )
    all_t = [("topk_ids", topk_ids), ("meta", meta), ("route_scratch", route_scratch)]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers([("meta", meta), ("route_scratch", route_scratch)], all_t)
    _require(
        topk_ids.is_contiguous() and topk_ids.dtype == torch.int32 and topk_ids.numel() >= pairs,
        f"topk_ids must be contiguous int32 with >= {pairs} elements",
    )
    need_meta = meta_ints(max_tiles, pairs, kT)
    _require(
        meta.is_contiguous() and meta.dtype == torch.int32 and meta.numel() >= need_meta,
        f"meta must be contiguous int32 with >= {need_meta} elements",
    )
    if route_scratch is not None:
        need_hist = ROUTE_MULTI_CTAS * e_local
        _require(
            route_scratch.is_contiguous()
            and route_scratch.dtype == torch.int32
            and route_scratch.numel() >= need_hist,
            f"route_scratch must be contiguous int32 with >= {need_hist} elements",
        )


def _launch_route_unchecked(
    topk_ids: torch.Tensor,
    meta: torch.Tensor,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    *,
    pdl: bool = True,
    route_scratch: torch.Tensor | None = None,
) -> None:
    pairs = m * topk
    _record_route_signature(meta, m, topk, max_tiles, kT, e_off, e_local)
    dev_idx = topk_ids.device.index or 0
    with torch.cuda.device(topk_ids.device):
        if m == 0:
            meta[0].zero_()
            return
        multi = route_scratch is not None and pairs >= ROUTE_MULTI_MIN_PAIRS
        kernels = [build_kernel(spec) for spec in route_kernel_specs(kT, multi=multi)]
        if multi:
            k1, k2, k3 = kernels
            _check_grid_block((ROUTE_MULTI_CTAS, 1, 1), (256, 1, 1))
            launch_kernel(
                k1._ready_function(dev_idx),
                [
                    ctypes.c_void_p(topk_ids.data_ptr()),
                    ctypes.c_void_p(meta.data_ptr()),
                    ctypes.c_void_p(route_scratch.data_ptr()),
                    ctypes.c_uint32(m),
                    ctypes.c_uint32(topk),
                    ctypes.c_uint32(e_off),
                    ctypes.c_uint32(e_local),
                    ctypes.c_uint32(max_tiles),
                ],
                grid=(ROUTE_MULTI_CTAS, 1, 1),
                block=(256, 1, 1),
                pdl=pdl,
            )
            launch_kernel(
                k2._ready_function(dev_idx),
                [
                    ctypes.c_void_p(meta.data_ptr()),
                    ctypes.c_void_p(route_scratch.data_ptr()),
                    ctypes.c_uint32(m),
                    ctypes.c_uint32(topk),
                    ctypes.c_uint32(e_off),
                    ctypes.c_uint32(e_local),
                    ctypes.c_uint32(max_tiles),
                ],
                grid=(1, 1, 1),
                block=(512, 1, 1),
                pdl=pdl,
            )
            launch_kernel(
                k3._ready_function(dev_idx),
                [
                    ctypes.c_void_p(topk_ids.data_ptr()),
                    ctypes.c_void_p(meta.data_ptr()),
                    ctypes.c_void_p(route_scratch.data_ptr()),
                    ctypes.c_uint32(m),
                    ctypes.c_uint32(topk),
                    ctypes.c_uint32(e_off),
                    ctypes.c_uint32(e_local),
                    ctypes.c_uint32(max_tiles),
                ],
                grid=(ROUTE_MULTI_CTAS, 1, 1),
                block=(256, 1, 1),
                pdl=pdl,
            )
            return
        (k_single,) = kernels
        launch_kernel(
            k_single._ready_function(dev_idx),
            [
                ctypes.c_void_p(topk_ids.data_ptr()),
                ctypes.c_void_p(meta.data_ptr()),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
            ],
            grid=(1, 1, 1),
            block=(1024, 1, 1),
            pdl=pdl,
        )


def launch_route(
    topk_ids: torch.Tensor,
    meta: torch.Tensor,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    *,
    pdl: bool = True,
    route_scratch: torch.Tensor | None = None,
) -> None:
    check_route_args(
        topk_ids, meta, m, topk, e_local, max_tiles, kT, e_off=e_off, route_scratch=route_scratch
    )
    _launch_route_unchecked(
        topk_ids, meta, m, topk, e_off, e_local, max_tiles, kT, pdl=pdl, route_scratch=route_scratch
    )


def check_silu_mul_grouped_args(
    y13: torch.Tensor,
    meta: torch.Tensor,
    act_out: torch.Tensor,
    *,
    inter: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    e_off: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    act_kind: int = 1,
) -> None:
    _require(act_kind in (1, 2), f"bad grouped act_kind={act_kind}")
    _require(inter > 0 and inter % 8 == 0, f"bad inter={inter}")
    _require(kT in VALID_PREFILL_BF16_KTS, f"bad kT={kT}")
    _require(
        1 <= max_tiles <= 65535 and m >= 0 and topk >= 1,
        f"bad silu_mul dims m={m}, topk={topk}, max_tiles={max_tiles}",
    )
    _check_expert_range(e_off, e_local, "silu_mul_grouped")
    pairs = m * topk
    _require(pairs <= MAX_ROUTE_PAIRS, f"silu_mul pairs={pairs} > {MAX_ROUTE_PAIRS}")
    if m > 0:
        _require(
            max_tiles >= max_tiles_bound(m, topk, e_local, kT),
            f"silu_mul max_tiles={max_tiles} < required {max_tiles_bound(m, topk, e_local, kT)}",
        )
    all_t = [("y13", y13), ("meta", meta), ("act_out", act_out)]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers([("act_out", act_out)], all_t)
    min_rows = max_tiles * kT
    exp_y13_cols = (2 * inter) if act_kind == 1 else inter
    _require(
        y13.is_contiguous()
        and y13.dtype == torch.bfloat16
        and y13.ndim == 2
        and y13.shape[0] >= min_rows
        and y13.shape[1] == exp_y13_cols
        and y13.data_ptr() % 16 == 0,
        f"silu_mul bad y13 {tuple(y13.shape)} {y13.dtype}",
    )
    _require(
        act_out.is_contiguous()
        and act_out.dtype == torch.bfloat16
        and act_out.ndim == 2
        and act_out.shape[0] >= min_rows
        and act_out.shape[1] == inter
        and act_out.data_ptr() % 16 == 0,
        f"silu_mul bad act_out {tuple(act_out.shape)} {act_out.dtype}",
    )
    need_meta = META_HEAD + 2 * max_tiles
    _require(
        meta.is_contiguous() and meta.dtype == torch.int32 and meta.numel() >= need_meta,
        f"silu_mul bad meta (need >= {need_meta})",
    )
    if check_route_sig:
        _check_route_signature(meta, m, topk, max_tiles, kT, e_off, e_local, "silu_mul_grouped")


def _launch_silu_mul_grouped_unchecked(
    y13: torch.Tensor,
    meta: torch.Tensor,
    act_out: torch.Tensor,
    *,
    inter: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    e_off: int = 0,
    clamp_limit: float = 0.0,
    pdl: bool = True,
    act_kind: int = 1,
) -> None:
    if m == 0:
        return
    dev_idx = y13.device.index or 0
    with torch.cuda.device(y13.device):
        kernel = build_kernel(silu_kernel_spec(inter, kT, act_kind=act_kind))
        grid = (max_tiles, kT // 8, 1)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(y13.data_ptr()),
                ctypes.c_void_p(meta.data_ptr()),
                ctypes.c_void_p(act_out.data_ptr()),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
                ctypes.c_float(clamp_limit),
            ],
            grid=grid,
            block=block,
            pdl=pdl,
        )


def launch_silu_mul_grouped(
    y13: torch.Tensor,
    meta: torch.Tensor,
    act_out: torch.Tensor,
    *,
    inter: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    e_off: int = 0,
    clamp_limit: float = 0.0,
    pdl: bool = True,
) -> None:
    check_silu_mul_grouped_args(
        y13,
        meta,
        act_out,
        inter=inter,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        kT=kT,
        e_off=e_off,
    )
    _launch_silu_mul_grouped_unchecked(
        y13,
        meta,
        act_out,
        inter=inter,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        kT=kT,
        e_off=e_off,
        clamp_limit=clamp_limit,
        pdl=pdl,
    )


def check_finalize_args(
    y2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    out: torch.Tensor,
    *,
    hidden: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int = 0,
    e_off: int = 0,
    act_dtype: torch.dtype | None = torch.bfloat16,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
) -> torch.dtype:
    _require(hidden > 0 and hidden % 16 == 0, f"hidden={hidden} must be multiple of 16")
    _require(m >= 0 and topk >= 1, f"bad finalize dims m={m}, topk={topk}")
    _check_expert_range(e_off, e_local, "finalize")
    eff_dtype = y2.dtype if act_dtype is None else act_dtype
    _act_cpp_and_tag(eff_dtype)
    all_t = [
        ("y2", y2),
        ("topk_weights", topk_weights),
        ("topk_ids", topk_ids),
        ("meta", meta),
        ("out", out),
    ]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers([("out", out)], all_t)
    pairs = m * topk
    _require(pairs <= MAX_ROUTE_PAIRS, f"finalize pairs={pairs} exceeds limit {MAX_ROUTE_PAIRS}")
    _require(
        y2.is_contiguous()
        and y2.dtype == eff_dtype
        and y2.ndim == 2
        and y2.shape[1] == hidden
        and y2.data_ptr() % 16 == 0,
        f"finalize bad y2 {tuple(y2.shape)} {y2.dtype} (expected {eff_dtype})",
    )
    _require(
        topk_weights.is_contiguous()
        and topk_weights.dtype == torch.float32
        and topk_weights.numel() >= pairs,
        "finalize bad topk_weights",
    )
    _require(
        topk_ids.is_contiguous() and topk_ids.dtype == torch.int32 and topk_ids.numel() >= pairs,
        "finalize bad topk_ids",
    )
    _require(
        out.is_contiguous()
        and out.dtype == eff_dtype
        and out.ndim == 2
        and out.shape == (m, hidden)
        and out.data_ptr() % 16 == 0,
        f"finalize bad out {tuple(out.shape)} {out.dtype} (expected {eff_dtype})",
    )
    _require(m <= 65535, f"finalize m={m} exceeds CUDA grid.y limit 65535")
    if meta is not None:
        _require(kT in VALID_ROUTE_KTS, f"grouped finalize requires kT in {VALID_ROUTE_KTS}, got {kT}")
        _require(1 <= max_tiles <= MAX_ROUTE_PAIRS, f"bad max_tiles={max_tiles}")
        if m > 0:
            _require(
                max_tiles >= max_tiles_bound(m, topk, e_local, kT),
                f"finalize max_tiles={max_tiles} < required {max_tiles_bound(m, topk, e_local, kT)}",
            )
            _require(y2.shape[0] >= max_tiles * kT, f"grouped finalize requires y2 rows >= {max_tiles * kT}")
        need_meta = meta_ints(max_tiles, pairs, kT)
        _require(
            meta.is_contiguous() and meta.dtype == torch.int32 and meta.numel() >= need_meta,
            f"finalize meta undersized (need >= {need_meta})",
        )
        if check_route_sig:
            _check_route_signature(meta, m, topk, max_tiles, kT, e_off, e_local, "finalize")
    else:
        _require(y2.shape[0] >= pairs, f"direct finalize requires y2 rows >= {pairs}")
    return eff_dtype


def _launch_finalize_unchecked(
    y2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    out: torch.Tensor,
    *,
    hidden: int,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    kT: int = 0,
    act_dtype: torch.dtype | None = torch.bfloat16,
    pdl: bool = True,
) -> None:
    if m == 0:
        return
    eff_dtype = y2.dtype if act_dtype is None else act_dtype
    dev_idx = y2.device.index or 0
    with torch.cuda.device(y2.device):
        kernel = build_kernel(finalize_kernel_spec(hidden, m, eff_dtype))
        grid = ((hidden + kernel.cols_per_cta - 1) // kernel.cols_per_cta, m, 1)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(y2.data_ptr()),
                ctypes.c_void_p(topk_weights.data_ptr()),
                ctypes.c_void_p(topk_ids.data_ptr()),
                ctypes.c_void_p(0 if meta is None else meta.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
                ctypes.c_uint32(kT),
                ctypes.c_uint32(int(y2.shape[0])),
            ],
            grid=grid,
            block=block,
            pdl=pdl,
        )


def launch_finalize(
    y2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    out: torch.Tensor,
    *,
    hidden: int,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    kT: int = 0,
    act_dtype: torch.dtype | None = torch.bfloat16,
    pdl: bool = True,
) -> None:
    eff_dtype = check_finalize_args(
        y2,
        topk_weights,
        topk_ids,
        meta,
        out,
        hidden=hidden,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        kT=kT,
        e_off=e_off,
        act_dtype=act_dtype,
    )
    _launch_finalize_unchecked(
        y2,
        topk_weights,
        topk_ids,
        meta,
        out,
        hidden=hidden,
        m=m,
        topk=topk,
        e_off=e_off,
        e_local=e_local,
        max_tiles=max_tiles,
        kT=kT,
        act_dtype=eff_dtype,
        pdl=pdl,
    )
