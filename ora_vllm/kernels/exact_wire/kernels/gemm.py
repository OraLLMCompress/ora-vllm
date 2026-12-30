"""Argument checks and launchers for GGUF exact_wire MoE decode and BF16 prefill GEMMs."""

from __future__ import annotations

import ctypes
import math

import torch

from ora_vllm.kernels.exact_wire.common import (
    _check_expert_range,
    _check_expert_remap,
    _check_expert_wire_ptrs,
    _check_grid_block,
    _check_route_signature,
    _check_y_view,
    _require,
    _require_disjoint_buffers,
    _require_same_cuda_device,
    _validate_copies,
    build_kernel,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    MAX_ROUTE_PAIRS,
    VALID_MODE0_KTS,
    VALID_PREFILL_BF16_KTS,
    decode_kernel_spec,
    max_tiles_bound,
    meta_ints,
    p1_fin_sync_words,
    prefill_kernel_spec,
)
from ora_vllm.kernels.formats.gguf.exact_wire import (
    FormatWireSpec,
    get_exact_wire_spec,
    get_format_table,
)
from ora_vllm.kernels.jit import launch_kernel


def check_decode_args(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    spec: FormatWireSpec,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    mode: int,
    split_k: int,
    act_mul: bool,
    direct: bool,
    copies: int,
    e_off: int = 0,
    kT: int | None = None,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    act_kind: int = -1,
    clamp_limit: float = 0.0,
    expert_wire_ptrs: torch.Tensor | None = None,
) -> tuple[int, int, int]:
    eff_act_kind = (1 if act_mul else 0) if act_kind < 0 else int(act_kind)
    _require(eff_act_kind in (0, 1, 2), f"act_kind must be 0, 1, or 2, got {eff_act_kind}")
    if eff_act_kind == 2:
        _require(
            math.isfinite(clamp_limit) and clamp_limit > 0.0,
            f"clamped_relu2 (act_kind=2) requires finite clamp_limit > 0, got {clamp_limit}",
        )
    has_act = eff_act_kind != 0
    _require(mode in (0, 2), f"mode must be 0 or 2, got {mode}")
    valid_tn = (32, 64, 128, 256) if mode == 0 else (32, 64, 128)
    _require(tile_n in valid_tn, f"tile_n={tile_n} invalid for mode={mode}")
    _require(
        shape_n > 0 and shape_n % 128 == 0 and shape_n % tile_n == 0,
        f"bad shape_n={shape_n}, tile_n={tile_n}",
    )
    _require(shape_k > 0 and shape_k % 256 == 0, f"bad shape_k={shape_k}")
    _require(1 <= split_k <= min(65535, shape_k // 256), f"bad split_k={split_k}")
    _require(m >= 0 and topk >= 1, f"bad m={m}, topk={topk}")
    _check_expert_range(e_off, e_local, "decode")
    remap_len = _check_expert_remap(expert_remap, e_off, "decode")
    route_e = remap_len if remap_len > 0 else e_local
    if fuse_finalize:
        _require(direct and has_act, "fuse_finalize requires direct=True and an active w2 prologue")
        _require(
            expert_remap is None and y_col_offset == 0 and y.shape[1] == shape_n,
            "fuse_finalize is incompatible with expert_remap or strided y",
        )
    eff_kt = ({0: 8, 2: 2}[mode] if kT is None else kT)
    if mode == 0:
        _require(eff_kt in VALID_MODE0_KTS, f"Mode 0 kT must be in {VALID_MODE0_KTS}, got {eff_kt}")
    else:
        _require(eff_kt == 2, f"Mode 2 requires kT=2, got {eff_kt}")
    eff_copies = _validate_copies(spec, copies)

    all_t = [
        ("x", x),
        ("wire", wire),
        ("dscale", dscale),
        ("topk_ids", topk_ids),
        ("meta", meta),
        ("y", y),
        ("split_partials", split_partials),
        ("split_counters", split_counters),
        ("topk_weights", topk_weights),
        ("rb_done", rb_done),
        ("out", out),
        ("expert_remap", expert_remap),
        ("expert_wire_ptrs", expert_wire_ptrs),
    ]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers(
        [
            ("y", y),
            ("split_partials", split_partials),
            ("split_counters", split_counters),
            ("rb_done", rb_done),
            ("out", out),
        ],
        all_t,
    )
    if not direct:
        _require(m * topk <= MAX_ROUTE_PAIRS, f"grouped pairs={m * topk} > {MAX_ROUTE_PAIRS}")
        _require(
            max_tiles >= max_tiles_bound(m, topk, route_e, eff_kt),
            f"max_tiles={max_tiles} < required {max_tiles_bound(m, topk, route_e, eff_kt)}",
        )
    max_slots = (m * topk) if direct else (max_tiles * eff_kt)
    grid_z = (m * topk) if direct else max_tiles
    _require(grid_z <= 65535, f"decode grid_z={grid_z} exceeds CUDA limit 65535")

    exp_x_k = (2 * shape_k) if (eff_act_kind == 1) else shape_k
    min_x_rows = max_slots if has_act else m
    _require(
        x.is_contiguous()
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == exp_x_k
        and x.shape[0] >= min_x_rows
        and x.data_ptr() % 16 == 0,
        f"decode bad x {tuple(x.shape)} {x.dtype}",
    )
    _check_y_view(y, max_slots, shape_n, y_col_offset, "decode", expected_dtype=torch.bfloat16)
    _check_expert_wire_ptrs(
        expert_wire_ptrs, wire, e_local, (shape_n // 128, shape_k // 256, spec.words * 128), "decode"
    )
    _require(
        topk_ids.is_contiguous() and topk_ids.dtype == torch.int32 and topk_ids.numel() >= m * topk,
        "decode bad topk_ids",
    )
    if spec.has_dscale:
        exp_ds = (e_local, shape_n // 128, shape_k // 256, 128)
        _require(
            dscale is not None
            and dscale.is_contiguous()
            and dscale.dtype == torch.float16
            and tuple(dscale.shape) == exp_ds,
            f"{spec.name} requires contiguous fp16 dscale {exp_ds}",
        )
    if not direct:
        need_meta = meta_ints(max_tiles, m * topk, eff_kt)
        _require(
            meta is not None
            and meta.is_contiguous()
            and meta.dtype == torch.int32
            and meta.numel() >= need_meta,
            f"grouped decode requires int32 meta with >= {need_meta} elements",
        )
        if check_route_sig:
            _check_route_signature(meta, m, topk, max_tiles, eff_kt, e_off, route_e, "decode")
    if split_k > 1 and m > 0:
        need_sp = split_k * max_slots * shape_n
        need_sc = grid_z * (shape_n // tile_n)
        _require(
            split_partials is not None
            and split_partials.is_contiguous()
            and split_partials.dtype == torch.float32
            and split_partials.numel() >= need_sp
            and split_partials.data_ptr() % 4 == 0,
            f"split_k={split_k} requires fp32 split_partials >= {need_sp}",
        )
        _require(
            split_counters is not None
            and split_counters.is_contiguous()
            and split_counters.dtype == torch.int32
            and split_counters.numel() >= need_sc
            and split_counters.data_ptr() % 4 == 0,
            f"split_k={split_k} requires int32 split_counters >= {need_sc}",
        )
    if fuse_finalize:
        _require(
            topk_weights is not None
            and topk_weights.is_contiguous()
            and topk_weights.dtype == torch.float32
            and topk_weights.numel() >= m * topk,
            "fuse_finalize requires contiguous fp32 topk_weights",
        )
        need_rb = p1_fin_sync_words(m, shape_n, tile_n)
        _require(
            rb_done is not None
            and rb_done.is_contiguous()
            and rb_done.dtype == torch.int32
            and rb_done.data_ptr() % 4 == 0
            and rb_done.numel() >= need_rb,
            f"fuse_finalize requires contiguous int32 rb_done >= {need_rb}",
        )
        _require(
            out is not None
            and out.is_contiguous()
            and out.dtype == torch.bfloat16
            and out.ndim == 2
            and out.shape == (m, shape_n)
            and out.data_ptr() % 16 == 0,
            f"fuse_finalize requires contiguous bf16 out {(m, shape_n)}",
        )
    return eff_copies, eff_kt, grid_z


def _launch_p1_decode_unchecked(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    spec: FormatWireSpec,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    mode: int,
    split_k: int,
    act_mul: bool,
    direct: bool,
    eff_copies: int,
    eff_kt: int,
    grid_z: int,
    clamp_limit: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
    act_kind: int = -1,
    expert_wire_ptrs: torch.Tensor | None = None,
) -> None:
    if m == 0 or grid_z == 0:
        return
    y_ptr = int(y.data_ptr()) + y_col_offset * int(y.element_size())
    y_stride = int(y.shape[1])
    remap_ptr = 0 if expert_remap is None else int(expert_remap.data_ptr())
    remap_len = 0 if expert_remap is None else int(expert_remap.numel())
    wire_ptrs_ptr = 0 if expert_wire_ptrs is None else int(expert_wire_ptrs.data_ptr())
    dev_idx = wire.device.index or 0
    with torch.cuda.device(wire.device):
        g_table = get_format_table(spec.name, wire.device) if spec.needs_table else None
        kernel = build_kernel(
            decode_kernel_spec(
                spec.name,
                shape_n=shape_n,
                shape_k=shape_k,
                tile_n=tile_n,
                kT=eff_kt,
                mode=mode,
                split_k=split_k,
                act_mul=act_mul,
                direct=direct,
                fuse_finalize=fuse_finalize,
                copies=eff_copies,
                act_kind=act_kind,
            )
        )
        grid = (shape_n // tile_n, split_k, grid_z)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(wire.data_ptr()),
                ctypes.c_void_p(0 if dscale is None else dscale.data_ptr()),
                ctypes.c_void_p(0 if g_table is None else g_table.data_ptr()),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                ctypes.c_void_p(topk_ids.data_ptr()),
                ctypes.c_void_p(0 if meta is None else meta.data_ptr()),
                ctypes.c_void_p(y_ptr),
                ctypes.c_void_p(0 if split_partials is None else split_partials.data_ptr()),
                ctypes.c_void_p(0 if split_counters is None else split_counters.data_ptr()),
                ctypes.c_void_p(0 if topk_weights is None else topk_weights.data_ptr()),
                ctypes.c_void_p(0 if rb_done is None else rb_done.data_ptr()),
                ctypes.c_void_p(0 if out is None else out.data_ptr()),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
                ctypes.c_float(clamp_limit),
                ctypes.c_void_p(remap_ptr),
                ctypes.c_uint32(remap_len),
                ctypes.c_uint32(y_stride),
                ctypes.c_void_p(wire_ptrs_ptr),
            ],
            grid=grid,
            block=block,
            shared_bytes=kernel.dynamic_smem,
            pdl=pdl,
        )


def launch_p1_decode(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    fmt_name: str,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    mode: int,
    split_k: int,
    act_mul: bool,
    direct: bool,
    kT: int | None = None,
    copies: int | None = None,
    clamp_limit: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
    act_kind: int = -1,
) -> None:
    spec = get_exact_wire_spec(fmt_name)
    req_copies = spec.default_p1_copies if copies is None else copies
    eff_copies, eff_kt, grid_z = check_decode_args(
        x,
        wire,
        dscale,
        topk_ids,
        meta,
        y,
        split_partials,
        split_counters,
        spec=spec,
        shape_n=shape_n,
        shape_k=shape_k,
        m=m,
        topk=topk,
        e_off=e_off,
        e_local=e_local,
        max_tiles=max_tiles,
        tile_n=tile_n,
        mode=mode,
        split_k=split_k,
        act_mul=act_mul,
        direct=direct,
        copies=req_copies,
        kT=kT,
        topk_weights=topk_weights,
        rb_done=rb_done,
        out=out,
        fuse_finalize=fuse_finalize,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
        act_kind=act_kind,
        clamp_limit=clamp_limit,
    )
    _launch_p1_decode_unchecked(
        x,
        wire,
        dscale,
        topk_ids,
        meta,
        y,
        split_partials,
        split_counters,
        spec=spec,
        shape_n=shape_n,
        shape_k=shape_k,
        m=m,
        topk=topk,
        e_off=e_off,
        e_local=e_local,
        max_tiles=max_tiles,
        tile_n=tile_n,
        mode=mode,
        split_k=split_k,
        act_mul=act_mul,
        direct=direct,
        eff_copies=eff_copies,
        eff_kt=eff_kt,
        grid_z=grid_z,
        clamp_limit=clamp_limit,
        topk_weights=topk_weights,
        rb_done=rb_done,
        out=out,
        fuse_finalize=fuse_finalize,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
        pdl=pdl,
        act_kind=act_kind,
    )


def check_prefill_args(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    spec: FormatWireSpec,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    kT: int,
    grouped_src: bool,
    copies: int,
    e_off: int = 0,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    expert_wire_ptrs: torch.Tensor | None = None,
) -> int:
    eff_copies = _validate_copies(spec, copies)
    _require(
        tile_n in (128, 256) and shape_n > 0 and shape_n % tile_n == 0 and shape_k > 0 and shape_k % 256 == 0,
        f"bad prefill dims tile_n={tile_n}, shape_n={shape_n}, shape_k={shape_k}",
    )
    _require(kT in VALID_PREFILL_BF16_KTS, f"bad prefill kT={kT}")
    _require(
        1 <= max_tiles <= 65535 and m >= 0 and topk >= 1,
        f"bad prefill m={m}, topk={topk}, max_tiles={max_tiles}",
    )
    _check_expert_range(e_off, e_local, "prefill")
    remap_len = _check_expert_remap(expert_remap, e_off, "prefill")
    route_e = remap_len if remap_len > 0 else e_local
    _require(m * topk <= MAX_ROUTE_PAIRS, f"prefill pairs={m * topk} > {MAX_ROUTE_PAIRS}")
    if m > 0:
        _require(
            max_tiles >= max_tiles_bound(m, topk, route_e, kT),
            f"prefill max_tiles={max_tiles} < required {max_tiles_bound(m, topk, route_e, kT)}",
        )
    all_t = [
        ("x", x),
        ("wire", wire),
        ("dscale", dscale),
        ("meta", meta),
        ("y", y),
        ("expert_remap", expert_remap),
        ("expert_wire_ptrs", expert_wire_ptrs),
    ]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers([("y", y)], all_t)
    min_x_rows = (max_tiles * kT) if grouped_src else m
    _require(
        x.is_contiguous()
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape[0] >= min_x_rows
        and x.shape[1] == shape_k
        and x.data_ptr() % 16 == 0,
        f"prefill bad x {tuple(x.shape)} {x.dtype}",
    )
    _check_y_view(y, max_tiles * kT, shape_n, y_col_offset, "prefill", expected_dtype=torch.bfloat16)
    _check_expert_wire_ptrs(
        expert_wire_ptrs, wire, e_local, (shape_n // 128, shape_k // 256, spec.words * 128), "prefill"
    )
    if spec.has_dscale:
        exp_ds = (e_local, shape_n // 128, shape_k // 256, 128)
        _require(
            dscale is not None
            and dscale.is_contiguous()
            and dscale.dtype == torch.float16
            and tuple(dscale.shape) == exp_ds,
            f"prefill bad dscale for {spec.name}",
        )
    need_meta = meta_ints(max_tiles, m * topk, kT)
    _require(
        meta.is_contiguous() and meta.dtype == torch.int32 and meta.numel() >= need_meta,
        f"prefill undersized meta (need >= {need_meta})",
    )
    if check_route_sig:
        _check_route_signature(meta, m, topk, max_tiles, kT, e_off, route_e, "prefill")
    return eff_copies


def _launch_prefill_bf16_unchecked(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    spec: FormatWireSpec,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    kT: int,
    grouped_src: bool,
    eff_copies: int,
    e_off: int = 0,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
    expert_wire_ptrs: torch.Tensor | None = None,
) -> None:
    if m == 0:
        return
    y_ptr = int(y.data_ptr()) + y_col_offset * int(y.element_size())
    y_stride = int(y.shape[1])
    remap_ptr = 0 if expert_remap is None else int(expert_remap.data_ptr())
    remap_len = 0 if expert_remap is None else int(expert_remap.numel())
    wire_ptrs_ptr = 0 if expert_wire_ptrs is None else int(expert_wire_ptrs.data_ptr())
    dev_idx = wire.device.index or 0
    with torch.cuda.device(wire.device):
        g_table = get_format_table(spec.name, wire.device) if spec.needs_table else None
        kernel = build_kernel(
            prefill_kernel_spec(
                spec.name,
                shape_n=shape_n,
                shape_k=shape_k,
                tile_n=tile_n,
                kT=kT,
                grouped_src=grouped_src,
                copies=eff_copies,
            )
        )
        grid = (shape_n // tile_n, max_tiles, 1)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(wire.data_ptr()),
                ctypes.c_void_p(0 if dscale is None else dscale.data_ptr()),
                ctypes.c_void_p(0 if g_table is None else g_table.data_ptr()),
                ctypes.c_void_p(meta.data_ptr()),
                ctypes.c_void_p(y_ptr),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
                ctypes.c_void_p(remap_ptr),
                ctypes.c_uint32(remap_len),
                ctypes.c_uint32(y_stride),
                ctypes.c_void_p(wire_ptrs_ptr),
            ],
            grid=grid,
            block=block,
            shared_bytes=kernel.dynamic_smem,
            pdl=pdl,
        )


def launch_prefill_bf16(
    x: torch.Tensor,
    wire: torch.Tensor,
    dscale: torch.Tensor | None,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    fmt_name: str,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    kT: int,
    grouped_src: bool,
    e_off: int = 0,
    copies: int | None = None,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
) -> None:
    spec = get_exact_wire_spec(fmt_name)
    req_copies = spec.default_p1_copies if copies is None else copies
    eff_copies = check_prefill_args(
        x,
        wire,
        dscale,
        meta,
        y,
        spec=spec,
        shape_n=shape_n,
        shape_k=shape_k,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        tile_n=tile_n,
        kT=kT,
        grouped_src=grouped_src,
        copies=req_copies,
        e_off=e_off,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
    )
    _launch_prefill_bf16_unchecked(
        x,
        wire,
        dscale,
        meta,
        y,
        spec=spec,
        shape_n=shape_n,
        shape_k=shape_k,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        tile_n=tile_n,
        kT=kT,
        grouped_src=grouped_src,
        eff_copies=eff_copies,
        e_off=e_off,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
        pdl=pdl,
    )
