"""Argument checks and launchers for single-rate EXL3 exact_wire MoE kernels."""

from __future__ import annotations

import ctypes
import math

import torch

from ora_vllm.kernels.exact_wire.common import (
    _act_cpp_and_tag,
    _check_expert_range,
    _check_expert_remap,
    _check_expert_wire_ptrs,
    _check_grid_block,
    _check_route_signature,
    _check_y_view,
    _require,
    _require_disjoint_buffers,
    _require_same_cuda_device,
    build_kernel,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import (
    MAX_EXL3_SPLIT_K,
    VALID_EXL3_HAD128_KTS,
    VALID_EXL3_PREFILL_KTS,
    CExl3ActAux,
    CExl3OutAux,
    CExl3PreHadAux,
    _resolve_exl3_act_kind,
    _validate_aux_vec,
    exl3_decode_kernel_spec,
    exl3_had128_in_kernel_spec,
    exl3_prefill_kernel_spec,
    exl3_split_partials_numel,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    MAX_ROUTE_PAIRS,
    VALID_MODE0_KTS,
    max_tiles_bound,
    meta_ints,
    p1_fin_sync_words,
)
from ora_vllm.kernels.formats.exl3 import Exl3WireSpec, resolve_exl3_spec
from ora_vllm.kernels.jit import launch_kernel


def check_exl3_decode_args(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    spec: Exl3WireSpec,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    tile_n: int = 128,
    split_k: int = 1,
    act_mul: bool = False,
    direct: bool = True,
    kT: int = 8,
    e_off: int = 0,
    clamp_limit: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    xh_pow2: torch.Tensor | None = None,
    grouped_src: bool = True,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    expert_wire_ptrs: torch.Tensor | None = None,
    act_kind: int = -1,
) -> tuple[CExl3ActAux | CExl3PreHadAux, CExl3OutAux, int]:
    eff_act_kind = _resolve_exl3_act_kind(act_mul, act_kind)
    has_act = eff_act_kind != 0
    if eff_act_kind == 2:
        _require(
            math.isfinite(clamp_limit) and clamp_limit > 0.0,
            f"EXL3 clamped_relu2 (act_kind=2) requires finite clamp_limit > 0, got {clamp_limit}",
        )
    _require(tile_n == 128, f"EXL3 Mode 0 decode requires tile_n=128, got {tile_n}")
    _require(
        shape_n > 0 and shape_n % 128 == 0 and shape_k > 0 and shape_k % 256 == 0,
        f"EXL3 bad shape ({shape_n}, {shape_k})",
    )
    max_sk = min(MAX_EXL3_SPLIT_K, shape_k // (128 if direct else 256))
    _require(1 <= split_k <= max_sk, f"EXL3 bad split_k={split_k} (max {max_sk})")
    _require(kT in VALID_MODE0_KTS, f"EXL3 Mode 0 kT must be in {VALID_MODE0_KTS}, got {kT}")
    _require(m >= 0 and topk >= 1, f"bad m={m}, topk={topk}")
    _check_expert_range(e_off, e_local, "exl3_decode")
    remap_len = _check_expert_remap(expert_remap, e_off, "exl3_decode")
    route_e = remap_len if remap_len > 0 else e_local
    if fuse_finalize:
        _require(direct and has_act, "EXL3 fuse_finalize requires direct=True and act_kind != 0")
        _require(
            expert_remap is None and y_col_offset == 0 and y.shape[1] == shape_n,
            "EXL3 fuse_finalize is incompatible with expert_remap or strided y",
        )
    if pre_had:
        _require(not direct and not has_act, "EXL3 pre_had requires direct=False and act_kind == 0")
        _require(su is None, "EXL3 pre_had=True must pass su=None (su was applied by had128_in)")
        _require(x.dtype == torch.float16, f"EXL3 pre_had=True requires float16 xh, got {x.dtype}")
        _act_cpp_and_tag(y.dtype)
    else:
        _require(xh_pow2 is None, "EXL3 xh_pow2 is only valid when pre_had=True")
        _act_cpp_and_tag(x.dtype)
        _require(y.dtype == x.dtype, f"EXL3 y dtype {y.dtype} != x dtype {x.dtype}")

    all_t = [
        ("x", x),
        ("wire", wire),
        ("su", su),
        ("sv", sv),
        ("xh_pow2", xh_pow2),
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
            max_tiles >= max_tiles_bound(m, topk, route_e, kT),
            f"max_tiles={max_tiles} < required {max_tiles_bound(m, topk, route_e, kT)}",
        )

    max_slots = (m * topk) if direct else (max_tiles * kT)
    grid_z = (m * topk) if direct else max_tiles
    _require(grid_z <= 65535, f"EXL3 decode grid_z={grid_z} exceeds CUDA limit 65535")

    exp_x_k = (2 * shape_k) if (eff_act_kind == 1) else shape_k
    if pre_had:
        min_x_rows = max_slots if grouped_src else m
    else:
        min_x_rows = max_slots if has_act else m
    _require(
        x.is_contiguous()
        and x.ndim == 2
        and x.shape[1] == exp_x_k
        and x.shape[0] >= min_x_rows
        and x.data_ptr() % 16 == 0,
        f"EXL3 bad x {tuple(x.shape)} {x.dtype} (need >= {min_x_rows} x {exp_x_k}, 16B aligned)",
    )
    _check_y_view(y, max_slots, shape_n, y_col_offset, "EXL3 decode")

    _check_expert_wire_ptrs(
        expert_wire_ptrs, wire, e_local, (shape_n // 128, shape_k // 256, spec.words * 128), "EXL3 decode"
    )
    _require(
        topk_ids.is_contiguous() and topk_ids.dtype == torch.int32 and topk_ids.numel() >= m * topk,
        "EXL3 bad topk_ids",
    )

    sv_ptr, sv_stride = _validate_aux_vec(sv, "sv", e_local, shape_n)
    act_aux: CExl3ActAux | CExl3PreHadAux
    if pre_had:
        num_chunks = shape_k // 256
        _require(
            xh_pow2 is not None
            and xh_pow2.is_contiguous()
            and xh_pow2.dtype == torch.float32
            and xh_pow2.ndim == 2
            and xh_pow2.shape[0] >= min_x_rows
            and xh_pow2.shape[1] == num_chunks,
            f"EXL3 pre_had=True requires contiguous 2D fp32 xh_pow2 >= ({min_x_rows}, {num_chunks}), "
            f"got {None if xh_pow2 is None else (tuple(xh_pow2.shape), xh_pow2.dtype)}",
        )
        act_aux = CExl3PreHadAux(int(xh_pow2.data_ptr()), 1 if grouped_src else 0)
    else:
        su_ptr, su_stride = _validate_aux_vec(su, "su", e_local, shape_k)
        act_aux = CExl3ActAux(su_ptr, su_stride)

    if not direct:
        need_meta = meta_ints(max_tiles, m * topk, kT)
        _require(
            meta is not None
            and meta.is_contiguous()
            and meta.dtype == torch.int32
            and meta.numel() >= need_meta,
            f"EXL3 grouped decode requires int32 meta >= {need_meta}",
        )
        if check_route_sig:
            _check_route_signature(meta, m, topk, max_tiles, kT, e_off, route_e, "exl3_decode")

    if split_k > 1 and m > 0:
        need_sp = exl3_split_partials_numel(split_k, max_slots, shape_n)
        need_sc = grid_z * (shape_n // tile_n)
        _require(
            split_partials is not None
            and split_partials.is_contiguous()
            and split_partials.dtype == torch.float32
            and split_partials.numel() >= need_sp
            and split_partials.data_ptr() % 16 == 0,
            f"EXL3 split_k={split_k} requires 16B-aligned fp32 split_partials >= {need_sp}",
        )
        _require(
            split_counters is not None
            and split_counters.is_contiguous()
            and split_counters.dtype == torch.int32
            and split_counters.numel() >= need_sc
            and split_counters.data_ptr() % 4 == 0,
            f"EXL3 split_k={split_k} requires int32 split_counters >= {need_sc}",
        )

    if fuse_finalize:
        _require(
            topk_weights is not None
            and topk_weights.is_contiguous()
            and topk_weights.dtype == torch.float32
            and topk_weights.numel() >= m * topk,
            "EXL3 fuse_finalize bad topk_weights",
        )
        need_rb = p1_fin_sync_words(m, shape_n, tile_n)
        _require(
            rb_done is not None
            and rb_done.is_contiguous()
            and rb_done.dtype == torch.int32
            and rb_done.data_ptr() % 4 == 0
            and rb_done.numel() >= need_rb,
            f"EXL3 fuse_finalize requires contiguous int32 rb_done >= {need_rb}",
        )
        _require(
            out is not None
            and out.is_contiguous()
            and out.dtype == x.dtype
            and out.ndim == 2
            and out.shape == (m, shape_n)
            and out.data_ptr() % 16 == 0,
            f"EXL3 fuse_finalize bad out (need {x.dtype} {(m, shape_n)}, 16B aligned)",
        )

    return act_aux, CExl3OutAux(sv_ptr, sv_stride), grid_z


def _launch_exl3_decode_unchecked(
    x: torch.Tensor,
    wire: torch.Tensor,
    act_aux: CExl3ActAux | CExl3PreHadAux,
    out_aux: CExl3OutAux,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    spec: Exl3WireSpec,
    shape_n: int,
    shape_k: int,
    m: int,
    topk: int,
    e_off: int,
    e_local: int,
    max_tiles: int,
    tile_n: int,
    split_k: int,
    direct: bool,
    kT: int,
    grid_z: int,
    act_mul: bool = False,
    clamp_limit: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
    expert_wire_ptrs: torch.Tensor | None = None,
    act_kind: int = -1,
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
        kernel = build_kernel(
            exl3_decode_kernel_spec(
                spec.name,
                y.dtype,
                shape_n=shape_n,
                shape_k=shape_k,
                tile_n=tile_n,
                kT=kT,
                split_k=split_k,
                act_mul=act_mul,
                direct=direct,
                fuse_finalize=fuse_finalize,
                pre_had=pre_had,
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
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                act_aux,
                out_aux,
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
            shared_bytes=0,
            pdl=pdl,
        )


def launch_exl3_decode(
    x: torch.Tensor,
    wire: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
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
    tile_n: int = 128,
    split_k: int = 1,
    act_mul: bool = False,
    direct: bool = True,
    kT: int = 8,
    clamp_limit: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    xh_pow2: torch.Tensor | None = None,
    grouped_src: bool = True,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
    act_kind: int = -1,
) -> None:
    spec = resolve_exl3_spec(fmt_name)
    act_aux, out_aux, grid_z = check_exl3_decode_args(
        x,
        wire,
        su,
        sv,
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
        split_k=split_k,
        act_mul=act_mul,
        direct=direct,
        kT=kT,
        clamp_limit=clamp_limit,
        topk_weights=topk_weights,
        rb_done=rb_done,
        out=out,
        fuse_finalize=fuse_finalize,
        pre_had=pre_had,
        xh_pow2=xh_pow2,
        grouped_src=grouped_src,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
        act_kind=act_kind,
    )
    _launch_exl3_decode_unchecked(
        x,
        wire,
        act_aux,
        out_aux,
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
        split_k=split_k,
        act_mul=act_mul,
        direct=direct,
        kT=kT,
        grid_z=grid_z,
        clamp_limit=clamp_limit,
        topk_weights=topk_weights,
        rb_done=rb_done,
        out=out,
        fuse_finalize=fuse_finalize,
        pre_had=pre_had,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
        pdl=pdl,
        act_kind=act_kind,
    )


def check_exl3_had128_in_args(
    x: torch.Tensor,
    su: torch.Tensor | None,
    meta: torch.Tensor | None,
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    *,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    act_mul: bool = False,
    grouped: bool,
    per_chunk: bool = False,
    e_off: int = 0,
    clamp_limit: float = 0.0,
    su_flags: torch.Tensor | None = None,
    su_flags_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    act_kind: int = -1,
) -> CExl3ActAux:
    eff_act_kind = _resolve_exl3_act_kind(act_mul, act_kind)
    has_act = eff_act_kind != 0
    if eff_act_kind == 2:
        _require(
            math.isfinite(clamp_limit) and clamp_limit > 0.0,
            f"EXL3 had128_in clamped_relu2 (act_kind=2) requires finite clamp_limit > 0, got {clamp_limit}",
        )
    _require(shape_k > 0 and shape_k % 256 == 0, f"EXL3 had128_in bad shape_k={shape_k}")
    _require(kT in VALID_EXL3_HAD128_KTS, f"EXL3 had128_in bad kT={kT}")
    _require(not has_act or grouped, "EXL3 had128_in act_kind != 0 requires grouped=True")
    _require(m >= 0 and topk >= 1, f"EXL3 had128_in bad dims m={m}, topk={topk}")
    _check_expert_range(e_off, e_local, "exl3_had128_in")
    _act_cpp_and_tag(x.dtype)

    all_t = [
        ("x", x),
        ("su", su),
        ("meta", meta),
        ("xh", xh),
        ("xh_pow2", xh_pow2),
        ("su_flags", su_flags),
    ]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers([("xh", xh), ("xh_pow2", xh_pow2)], all_t)
    if su_flags is not None:
        _require(grouped and su is not None, "EXL3 had128_in su_flags requires grouped=True and su!=None")
        _require(
            su_flags_offset >= 0
            and su_flags.is_contiguous()
            and su_flags.dtype == torch.uint8
            and su_flags.ndim == 1
            and int(su_flags.numel()) >= su_flags_offset + e_local,
            f"EXL3 had128_in bad su_flags {tuple(su_flags.shape)} {su_flags.dtype} "
            f"(need 1D uint8 len >= {su_flags_offset + e_local})",
        )

    su_ptr, su_stride = _validate_aux_vec(su, "su", e_local, shape_k)
    if not grouped:
        _require(
            su_stride == 0,
            "EXL3 had128_in grouped=False requires shared 1D su (stride=0) or su=None",
        )
        min_dst_rows = m
        min_src_rows = m
    else:
        _require(
            1 <= max_tiles <= 65535 and m * topk <= MAX_ROUTE_PAIRS,
            f"EXL3 had128_in bad max_tiles={max_tiles} or pairs={m * topk}",
        )
        if m > 0:
            _require(
                max_tiles >= max_tiles_bound(m, topk, e_local, kT),
                f"EXL3 had128_in max_tiles={max_tiles} < required {max_tiles_bound(m, topk, e_local, kT)}",
            )
        need_meta = meta_ints(max_tiles, m * topk, kT)
        _require(
            meta is not None
            and meta.is_contiguous()
            and meta.dtype == torch.int32
            and meta.numel() >= need_meta,
            f"EXL3 had128_in grouped=True requires int32 meta >= {need_meta}",
        )
        if check_route_sig:
            _check_route_signature(meta, m, topk, max_tiles, kT, e_off, e_local, "exl3_had128_in")
        min_dst_rows = max_tiles * kT
        min_src_rows = (max_tiles * kT) if has_act else m

    exp_x_k = (2 * shape_k) if (eff_act_kind == 1) else shape_k
    _require(
        x.is_contiguous()
        and x.ndim == 2
        and x.shape[0] >= min_src_rows
        and x.shape[1] == exp_x_k
        and x.data_ptr() % 16 == 0,
        f"EXL3 had128_in bad x {tuple(x.shape)} {x.dtype}",
    )
    _require(
        xh.is_contiguous()
        and xh.dtype == torch.float16
        and xh.ndim == 2
        and xh.shape[0] >= min_dst_rows
        and xh.shape[1] == shape_k
        and xh.data_ptr() % 16 == 0,
        f"EXL3 had128_in bad xh {tuple(xh.shape)} {xh.dtype} (need fp16 >= {min_dst_rows} x {shape_k})",
    )
    if per_chunk:
        num_chunks = shape_k // 256
        _require(
            xh_pow2.is_contiguous()
            and xh_pow2.dtype == torch.float32
            and xh_pow2.ndim == 2
            and xh_pow2.shape[0] >= min_dst_rows
            and xh_pow2.shape[1] == num_chunks,
            f"EXL3 had128_in per_chunk=True bad xh_pow2 {tuple(xh_pow2.shape)} {xh_pow2.dtype} "
            f"(need 2D fp32 >= ({min_dst_rows}, {num_chunks}))",
        )
    else:
        _require(
            xh_pow2.is_contiguous()
            and xh_pow2.dtype == torch.float32
            and xh_pow2.ndim == 1
            and xh_pow2.shape[0] >= min_dst_rows,
            f"EXL3 had128_in bad xh_pow2 {tuple(xh_pow2.shape)} {xh_pow2.dtype} "
            f"(need 1D fp32 >= ({min_dst_rows},))",
        )
    return CExl3ActAux(su_ptr, su_stride)


def _launch_exl3_had128_in_unchecked(
    x: torch.Tensor,
    act_aux: CExl3ActAux,
    meta: torch.Tensor | None,
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    *,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    act_mul: bool = False,
    grouped: bool,
    per_chunk: bool = False,
    e_off: int = 0,
    clamp_limit: float = 0.0,
    su_flags: torch.Tensor | None = None,
    su_flags_offset: int = 0,
    pdl: bool = True,
    act_kind: int = -1,
) -> None:
    if m == 0:
        return
    dev_idx = x.device.index or 0
    su_flags_ptr = 0 if su_flags is None else (int(su_flags.data_ptr()) + su_flags_offset)
    with torch.cuda.device(x.device):
        kernel = build_kernel(
            exl3_had128_in_kernel_spec(
                x.dtype,
                shape_k=shape_k,
                kT=kT,
                act_mul=act_mul,
                grouped=grouped,
                per_chunk=per_chunk,
                act_kind=act_kind,
            )
        )
        grid = (m * topk, 1, 1) if grouped else (m, 1, 1)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(x.data_ptr()),
                act_aux,
                ctypes.c_void_p(0 if meta is None else meta.data_ptr()),
                ctypes.c_void_p(xh.data_ptr()),
                ctypes.c_void_p(xh_pow2.data_ptr()),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
                ctypes.c_float(clamp_limit),
                ctypes.c_void_p(su_flags_ptr),
            ],
            grid=grid,
            block=block,
            shared_bytes=0,
            pdl=pdl,
        )


def launch_exl3_had128_in(
    x: torch.Tensor,
    su: torch.Tensor | None,
    meta: torch.Tensor | None,
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    *,
    shape_k: int,
    m: int,
    topk: int,
    e_local: int,
    max_tiles: int,
    kT: int,
    act_mul: bool = False,
    grouped: bool,
    per_chunk: bool = False,
    e_off: int = 0,
    clamp_limit: float = 0.0,
    su_flags: torch.Tensor | None = None,
    su_flags_offset: int = 0,
    pdl: bool = True,
    act_kind: int = -1,
) -> None:
    act_aux = check_exl3_had128_in_args(
        x,
        su,
        meta,
        xh,
        xh_pow2,
        shape_k=shape_k,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        kT=kT,
        act_mul=act_mul,
        grouped=grouped,
        per_chunk=per_chunk,
        e_off=e_off,
        clamp_limit=clamp_limit,
        su_flags=su_flags,
        su_flags_offset=su_flags_offset,
        act_kind=act_kind,
    )
    _launch_exl3_had128_in_unchecked(
        x,
        act_aux,
        meta,
        xh,
        xh_pow2,
        shape_k=shape_k,
        m=m,
        topk=topk,
        e_local=e_local,
        max_tiles=max_tiles,
        kT=kT,
        act_mul=act_mul,
        grouped=grouped,
        per_chunk=per_chunk,
        e_off=e_off,
        clamp_limit=clamp_limit,
        su_flags=su_flags,
        su_flags_offset=su_flags_offset,
        pdl=pdl,
        act_kind=act_kind,
    )


def check_exl3_prefill_args(
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    wire: torch.Tensor,
    sv: torch.Tensor | None,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    spec: Exl3WireSpec,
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
    warps_m: int = 1,
    warps_n: int = 8,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    expert_wire_ptrs: torch.Tensor | None = None,
) -> CExl3OutAux:
    _require(
        tile_n in (128, 256)
        and shape_n > 0
        and shape_n % tile_n == 0
        and shape_k > 0
        and shape_k % 256 == 0,
        f"EXL3 prefill bad tile_n={tile_n}, shape_n={shape_n}, shape_k={shape_k}",
    )
    _require(kT in VALID_EXL3_PREFILL_KTS, f"EXL3 prefill bad kT={kT}")
    _require(
        warps_m * warps_n == 8 and warps_m in (1, 2) and warps_n in (4, 8),
        f"EXL3 prefill requires 8 warps (1x8 or 2x4), got {warps_m}x{warps_n}",
    )
    _require(not (tile_n == 256 and warps_n == 4), "256-wide EXL3 prefill requires warps_n=8")
    _require(
        kT % (16 * warps_m) == 0,
        f"EXL3 prefill requires kT % (16 * warps_m) == 0 (paired MMA even kMT_warp >= 2), "
        f"got kT={kT}, warps_m={warps_m}",
    )
    _require(
        1 <= max_tiles <= 65535 and m >= 0 and topk >= 1,
        f"EXL3 prefill bad dims m={m}, topk={topk}, max_tiles={max_tiles}",
    )
    _check_expert_range(e_off, e_local, "exl3_prefill")
    remap_len = _check_expert_remap(expert_remap, e_off, "exl3_prefill")
    route_e = remap_len if remap_len > 0 else e_local
    _require(m * topk <= MAX_ROUTE_PAIRS, f"EXL3 prefill pairs={m * topk} > {MAX_ROUTE_PAIRS}")
    if m > 0:
        _require(
            max_tiles >= max_tiles_bound(m, topk, route_e, kT),
            f"EXL3 prefill max_tiles={max_tiles} < required {max_tiles_bound(m, topk, route_e, kT)}",
        )
    _act_cpp_and_tag(y.dtype)

    all_t = [
        ("xh", xh),
        ("xh_pow2", xh_pow2),
        ("wire", wire),
        ("sv", sv),
        ("meta", meta),
        ("y", y),
        ("expert_remap", expert_remap),
        ("expert_wire_ptrs", expert_wire_ptrs),
    ]
    _require_same_cuda_device(all_t, allow_cpu=allow_cpu)
    _require_disjoint_buffers([("y", y)], all_t)

    min_x_rows = (max_tiles * kT) if grouped_src else m
    _require(
        xh.is_contiguous()
        and xh.dtype == torch.float16
        and xh.ndim == 2
        and xh.shape[0] >= min_x_rows
        and xh.shape[1] == shape_k
        and xh.data_ptr() % 16 == 0,
        f"EXL3 prefill bad xh {tuple(xh.shape)} {xh.dtype}",
    )
    _require(
        xh_pow2.is_contiguous()
        and xh_pow2.dtype == torch.float32
        and xh_pow2.ndim == 1
        and xh_pow2.shape[0] >= min_x_rows,
        f"EXL3 prefill bad xh_pow2 {tuple(xh_pow2.shape)} {xh_pow2.dtype} (need 1D fp32 >= ({min_x_rows},))",
    )
    _check_y_view(y, max_tiles * kT, shape_n, y_col_offset, "EXL3 prefill")
    _check_expert_wire_ptrs(
        expert_wire_ptrs, wire, e_local, (shape_n // 128, shape_k // 256, spec.words * 128), "EXL3 prefill"
    )
    sv_ptr, sv_stride = _validate_aux_vec(sv, "sv", e_local, shape_n)
    need_meta = meta_ints(max_tiles, m * topk, kT)
    _require(
        meta.is_contiguous() and meta.dtype == torch.int32 and meta.numel() >= need_meta,
        f"EXL3 prefill undersized meta (need >= {need_meta})",
    )
    if check_route_sig:
        _check_route_signature(meta, m, topk, max_tiles, kT, e_off, route_e, "exl3_prefill")
    return CExl3OutAux(sv_ptr, sv_stride)


def _launch_exl3_prefill_unchecked(
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    wire: torch.Tensor,
    out_aux: CExl3OutAux,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    spec: Exl3WireSpec,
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
    warps_m: int = 1,
    warps_n: int = 8,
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
        kernel = build_kernel(
            exl3_prefill_kernel_spec(
                spec.name,
                y.dtype,
                shape_n=shape_n,
                shape_k=shape_k,
                tile_n=tile_n,
                kT=kT,
                grouped_src=grouped_src,
                warps_m=warps_m,
                warps_n=warps_n,
            )
        )
        grid = (shape_n // tile_n, max_tiles, 1)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(xh.data_ptr()),
                ctypes.c_void_p(xh_pow2.data_ptr()),
                ctypes.c_void_p(wire.data_ptr()),
                out_aux,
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
            shared_bytes=0,
            pdl=pdl,
        )


def launch_exl3_prefill(
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    wire: torch.Tensor,
    sv: torch.Tensor | None,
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
    warps_m: int = 1,
    warps_n: int = 8,
    expert_remap: torch.Tensor | None = None,
    y_col_offset: int = 0,
    pdl: bool = True,
) -> None:
    spec = resolve_exl3_spec(fmt_name)
    out_aux = check_exl3_prefill_args(
        xh,
        xh_pow2,
        wire,
        sv,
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
        e_off=e_off,
        warps_m=warps_m,
        warps_n=warps_n,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
    )
    _launch_exl3_prefill_unchecked(
        xh,
        xh_pow2,
        wire,
        out_aux,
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
        e_off=e_off,
        warps_m=warps_m,
        warps_n=warps_n,
        expert_remap=expert_remap,
        y_col_offset=y_col_offset,
        pdl=pdl,
    )
