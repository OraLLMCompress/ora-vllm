"""Single-launch multi-rate EXL3 exact_wire MoE specs, argument checks, and launchers."""

from __future__ import annotations

import ctypes
import dataclasses
from collections.abc import Iterable, Sequence
from typing import ClassVar

import torch

from ora_vllm.kernels.exact_wire.common import (
    KernelSpec,
    _act_cpp_and_tag,
    _act_dtype_from_tag,
    _check_expert_range,
    _check_grid_block,
    _check_route_signature,
    _check_y_view,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
    _require_disjoint_buffers,
    _require_same_cuda_device,
    build_kernel,
)
from ora_vllm.kernels.exact_wire.exl3_kernels.specs import (
    MAX_EXL3_SPLIT_K,
    VALID_EXL3_PREFILL_KTS,
    CExl3ActAux,
    CExl3OutAux,
    CExl3PreHadAux,
    _exl3_trait_static_asserts,
    _validate_aux_vec,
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


def canonical_exl3_format_tuple(fmt_names: Iterable[str]) -> tuple[str, ...]:
    """Deduplicate and canonically order an EXL3 format set by ``(k2, name)`` for cubin reuse."""
    specs = {resolve_exl3_spec(f).name: resolve_exl3_spec(f) for f in fmt_names}
    _require(
        1 <= len(specs) <= 64,
        lambda: f"EXL3 multi-rate format set must have 1..64 unique formats, got {len(specs)}",
    )
    return tuple(sp.name for sp in sorted(specs.values(), key=lambda s: (s.k2, s.name)))


def _resolve_exl3_format_tuple(fmt_names: Sequence[str]) -> tuple[Exl3WireSpec, ...]:
    """Resolve an ordered, duplicate-free EXL3 format tuple (1..64 entries) matching ``fmt_slots``."""
    _require(
        1 <= len(fmt_names) <= 64,
        lambda: f"EXL3 multi-rate fmt_names must have 1..64 entries, got {len(fmt_names)}",
    )
    specs: list[Exl3WireSpec] = []
    seen: set[str] = set()
    for f in fmt_names:
        sp = resolve_exl3_spec(f)
        _require(sp.name not in seen, f"duplicate EXL3 format {sp.name!r} in multi-rate fmt_names")
        seen.add(sp.name)
        specs.append(sp)
    return tuple(specs)


def _check_multirate_tables(
    wire_ptrs: torch.Tensor,
    fmt_slots: torch.Tensor,
    v_count: int,
    *,
    canon_fmts: tuple[str, ...],
    table_offset: int,
    proj_rb: int,
    expected_wire_sig: object | None,
    expected_fmt_sig: object | None,
    name: str,
) -> tuple[int, int]:
    """Validate multi-rate virtual-expert pointer and format-slot tables and return offset pointers."""
    _require(table_offset >= 0, lambda: f"{name}: negative table_offset={table_offset}")
    if proj_rb > 0:
        _require(
            table_offset == 0,
            lambda: f"{name}: table_offset must be 0 when proj_rb={proj_rb} > 0",
        )
    need_len = table_offset + v_count
    _require(
        wire_ptrs.is_contiguous()
        and wire_ptrs.dtype == torch.int64
        and wire_ptrs.ndim == 1
        and int(wire_ptrs.numel()) >= need_len
        and wire_ptrs.data_ptr() % 8 == 0,
        lambda: (
            f"{name}: bad wire_ptrs {tuple(wire_ptrs.shape)} {wire_ptrs.dtype} "
            f"(need 1D int64 len >= {need_len}, 8B aligned)"
        ),
    )
    _require(
        fmt_slots.is_contiguous()
        and fmt_slots.dtype == torch.uint8
        and fmt_slots.ndim == 1
        and int(fmt_slots.numel()) >= need_len,
        lambda: (
            f"{name}: bad fmt_slots {tuple(fmt_slots.shape)} {fmt_slots.dtype} "
            f"(need 1D uint8 len >= {need_len})"
        ),
    )
    got_w = getattr(wire_ptrs, "_ora_mr_wire_sig", None)
    if expected_wire_sig is not None:
        _require(
            got_w == expected_wire_sig,
            lambda: f"{name}: multi-rate wire_ptrs ownership mismatch: got {got_w!r}, expected {expected_wire_sig!r}",
        )
    if got_w is not None:
        w_ver = getattr(wire_ptrs, "_ora_mr_wire_ver", None)
        _require(
            w_ver is not None and wire_ptrs._version == w_ver,
            lambda: f"{name}: multi-rate wire_ptrs was mutated in place after signature verification",
        )
    got_f = getattr(fmt_slots, "_ora_mr_fmt_sig", None)
    if expected_fmt_sig is not None:
        _require(
            got_f == expected_fmt_sig,
            lambda: f"{name}: multi-rate fmt_slots signature mismatch: got {got_f!r}, expected {expected_fmt_sig!r}",
        )
    if got_f is not None:
        _require(
            isinstance(got_f, tuple) and len(got_f) >= 1 and got_f[0] == canon_fmts,
            lambda: (
                f"{name}: multi-rate fmt_slots format tuple {got_f[0] if isinstance(got_f, tuple) and got_f else got_f!r} "
                f"does not match launch fmt_names {canon_fmts!r}"
            ),
        )
        f_ver = getattr(fmt_slots, "_ora_mr_fmt_ver", None)
        _require(
            f_ver is not None and fmt_slots._version == f_ver,
            lambda: f"{name}: multi-rate fmt_slots was mutated in place after signature verification",
        )
    wp_ptr = int(wire_ptrs.data_ptr()) + table_offset * 8
    fs_ptr = int(fmt_slots.data_ptr()) + table_offset
    return wp_ptr, fs_ptr


@dataclasses.dataclass(kw_only=True)
class ExactWireExl3MultiRateDecodeKernel(_ExactWireKernelBase):
    """Single-launch multi-rate EXL3 Mode-0 MoE decode kernel (``p1_moe_decode_multirate_exl3_kernel``)."""

    name: ClassVar[str] = "p1_moe_decode_multirate_exl3_kernel"
    fmt_names: tuple[str, ...]
    act_dtype: str = "fp16"
    shape_n: int
    shape_k: int
    tile_n: int = 128
    kT: int = 8
    split_k: int = 1
    act_mul: bool = False
    direct: bool = True
    fuse_finalize: bool = False
    pre_had: bool = False
    proj_rb: int = 0

    def init_kernel(self) -> None:
        specs = _resolve_exl3_format_tuple(self.fmt_names)
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            self.tile_n == 128,
            f"EXL3 multi-rate decode requires tile_n=128, got {self.tile_n}",
        )
        _require(
            self.shape_n > 0 and self.shape_n % 128 == 0 and self.shape_k > 0 and self.shape_k % 256 == 0,
            f"EXL3 multi-rate decode requires N%128==0 and K%256==0, got ({self.shape_n}, {self.shape_k})",
        )
        _require(
            self.proj_rb == 0 or (2 * self.proj_rb == self.shape_n // 128),
            f"EXL3 multi-rate decode proj_rb={self.proj_rb} must be 0 or {self.shape_n // 256}",
        )
        max_sk = min(MAX_EXL3_SPLIT_K, self.shape_k // (128 if (self.direct and not self.pre_had) else 256))
        _require(1 <= self.split_k <= max_sk, f"EXL3 multi-rate split_k={self.split_k} out of [1, {max_sk}]")
        _require(self.kT in VALID_MODE0_KTS, f"EXL3 multi-rate kT must be in {VALID_MODE0_KTS}, got {self.kT}")
        if self.fuse_finalize:
            _require(
                self.direct and self.act_mul and self.proj_rb == 0,
                "EXL3 multi-rate fuse_finalize requires direct=True, act_mul=True, and proj_rb=0",
            )
        if self.pre_had:
            _require(
                not self.direct and not self.act_mul,
                "EXL3 multi-rate pre_had requires direct=False and act_mul=False",
            )
        self.dynamic_smem = 0
        self.block_threads = 256
        asserts = "".join(_exl3_trait_static_asserts(sp) for sp in specs)
        traits_cpp = ", ".join(f"sm120_unified::{sp.cpp_trait}" for sp in specs)
        cpp_act_aux = "sm120_unified::Exl3PreHadAux" if self.pre_had else "sm120_unified::Exl3ActAux"
        act_kind = 1 if self.act_mul else 0
        self.code = (
            f"{_csrc_include('multirate_exl3_engine.cuh')}\n"
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{asserts}"
            "using sm120_unified::p1_moe_decode_multirate_exl3_kernel;\n"
        )
        self.kernel_expr = (
            f"p1_moe_decode_multirate_exl3_kernel<"
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, {self.split_k}u, "
            f"{'true' if self.act_mul else 'false'}, "
            f"{'true' if self.direct else 'false'}, "
            f"{'true' if self.fuse_finalize else 'false'}, "
            f"{cpp_act}, {cpp_act_aux}, "
            f"{'true' if self.pre_had else 'false'}, "
            f"{self.proj_rb}u, {act_kind}u, {traits_cpp}>"
        )
        self.prepare()


def exl3_multirate_decode_kernel_spec(
    fmt_names: Sequence[str],
    act_dtype: torch.dtype,
    *,
    shape_n: int,
    shape_k: int,
    tile_n: int,
    kT: int,
    split_k: int,
    act_mul: bool,
    direct: bool,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    proj_rb: int = 0,
) -> KernelSpec:
    """Single-launch multi-rate EXL3 direct or grouped decode kernel spec."""
    specs = _resolve_exl3_format_tuple(fmt_names)
    return ExactWireExl3MultiRateDecodeKernel, {
        "fmt_names": tuple(sp.name for sp in specs),
        "act_dtype": _act_cpp_and_tag(act_dtype)[1],
        "shape_n": shape_n,
        "shape_k": shape_k,
        "tile_n": tile_n,
        "kT": kT,
        "split_k": split_k,
        "act_mul": act_mul,
        "direct": direct,
        "fuse_finalize": fuse_finalize,
        "pre_had": pre_had,
        "proj_rb": proj_rb,
    }


@dataclasses.dataclass(kw_only=True)
class ExactWireExl3MultiRatePrefillKernel(_ExactWireKernelBase):
    """Single-launch multi-rate EXL3 FP16-MMA grouped MoE prefill kernel."""

    name: ClassVar[str] = "p1_prefill_multirate_exl3_kernel"
    fmt_names: tuple[str, ...]
    act_dtype: str = "fp16"
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    grouped_src: bool
    warps_m: int = 1
    warps_n: int = 8
    proj_rb: int = 0

    def init_kernel(self) -> None:
        specs = _resolve_exl3_format_tuple(self.fmt_names)
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            self.sm_version >= 80,
            f"ExactWireExl3MultiRatePrefillKernel requires SM80+, got sm_{self.sm_version}",
        )
        _require(self.tile_n in (128, 256), f"EXL3 multi-rate prefill tile_n must be 128 or 256, got {self.tile_n}")
        _require(
            self.shape_n > 0
            and self.shape_n % self.tile_n == 0
            and self.shape_k > 0
            and self.shape_k % 256 == 0,
            f"EXL3 multi-rate prefill bad dims shape_n={self.shape_n}, shape_k={self.shape_k}, tile_n={self.tile_n}",
        )
        _require(
            self.proj_rb == 0
            or (2 * self.proj_rb == self.shape_n // 128 and (self.proj_rb * 128) % self.tile_n == 0),
            f"EXL3 multi-rate prefill proj_rb={self.proj_rb} incompatible with shape_n={self.shape_n}, tile_n={self.tile_n}",
        )
        _require(
            self.kT in VALID_EXL3_PREFILL_KTS,
            f"EXL3 multi-rate prefill kT must be in {VALID_EXL3_PREFILL_KTS}, got {self.kT}",
        )
        _require(
            self.warps_m * self.warps_n == 8 and self.warps_m in (1, 2) and self.warps_n in (4, 8),
            f"EXL3 multi-rate prefill requires 8 warps (1x8 or 2x4), got {self.warps_m}x{self.warps_n}",
        )
        _require(
            not (self.tile_n == 256 and self.warps_n == 4),
            "256-wide EXL3 multi-rate prefill requires warps_n=8",
        )
        _require(
            self.kT % (16 * self.warps_m) == 0,
            f"EXL3 multi-rate prefill requires kT % (16 * warps_m) == 0, got kT={self.kT}, warps_m={self.warps_m}",
        )
        self.dynamic_smem = 0
        self.block_threads = self.warps_m * self.warps_n * 32
        asserts = "".join(_exl3_trait_static_asserts(sp) for sp in specs)
        traits_cpp = ", ".join(f"sm120_unified::{sp.cpp_trait}" for sp in specs)
        self.code = (
            f"{_csrc_include('multirate_exl3_engine.cuh')}\n"
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{asserts}"
            "using sm120_unified::p1_prefill_multirate_exl3_kernel;\n"
        )
        self.kernel_expr = (
            f"p1_prefill_multirate_exl3_kernel<{cpp_act}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, "
            f"{'true' if self.grouped_src else 'false'}, {self.warps_m}u, {self.warps_n}u, "
            f"{self.proj_rb}u, {traits_cpp}>"
        )
        self.prepare()


def exl3_multirate_prefill_kernel_spec(
    fmt_names: Sequence[str],
    act_dtype: torch.dtype,
    *,
    shape_n: int,
    shape_k: int,
    tile_n: int,
    kT: int,
    grouped_src: bool,
    warps_m: int = 1,
    warps_n: int = 8,
    proj_rb: int = 0,
) -> KernelSpec:
    """Single-launch multi-rate EXL3 grouped FP16-MMA prefill kernel spec."""
    specs = _resolve_exl3_format_tuple(fmt_names)
    return ExactWireExl3MultiRatePrefillKernel, {
        "fmt_names": tuple(sp.name for sp in specs),
        "act_dtype": _act_cpp_and_tag(act_dtype)[1],
        "shape_n": shape_n,
        "shape_k": shape_k,
        "tile_n": tile_n,
        "kT": kT,
        "grouped_src": grouped_src,
        "warps_m": warps_m,
        "warps_n": warps_n,
        "proj_rb": proj_rb,
    }


def check_exl3_multirate_decode_args(
    x: torch.Tensor,
    wire_ptrs: torch.Tensor,
    fmt_slots: torch.Tensor,
    su: torch.Tensor | None,
    sv: torch.Tensor | None,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    fmt_names: Sequence[str],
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
    proj_rb: int = 0,
    table_offset: int = 0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    xh_pow2: torch.Tensor | None = None,
    grouped_src: bool = True,
    y_col_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    expected_wire_sig: object | None = None,
    expected_fmt_sig: object | None = None,
) -> tuple[tuple[str, ...], int, int, CExl3ActAux | CExl3PreHadAux, CExl3OutAux, int]:
    specs = _resolve_exl3_format_tuple(fmt_names)
    canon_fmts = tuple(sp.name for sp in specs)
    _require(tile_n == 128, f"EXL3 multi-rate decode requires tile_n=128, got {tile_n}")
    _require(
        shape_n > 0 and shape_n % 128 == 0 and shape_k > 0 and shape_k % 256 == 0,
        f"EXL3 multi-rate decode bad shape ({shape_n}, {shape_k})",
    )
    _require(
        proj_rb == 0 or (2 * proj_rb == shape_n // 128),
        f"EXL3 multi-rate decode proj_rb={proj_rb} must be 0 or {shape_n // 256}",
    )
    max_sk = min(MAX_EXL3_SPLIT_K, shape_k // (128 if (direct and not pre_had) else 256))
    _require(1 <= split_k <= max_sk, f"EXL3 multi-rate bad split_k={split_k} (max {max_sk})")
    _require(kT in VALID_MODE0_KTS, f"EXL3 multi-rate kT must be in {VALID_MODE0_KTS}, got {kT}")
    _require(m >= 0 and topk >= 1, f"bad m={m}, topk={topk}")
    _check_expert_range(e_off, e_local, "exl3_multirate_decode")
    if fuse_finalize:
        _require(
            direct and act_mul and proj_rb == 0,
            "EXL3 multi-rate fuse_finalize requires direct=True, act_mul=True, and proj_rb=0",
        )
        _require(
            y_col_offset == 0 and y.shape[1] == shape_n,
            "EXL3 multi-rate fuse_finalize is incompatible with strided y",
        )
    if pre_had:
        _require(not direct and not act_mul, "EXL3 multi-rate pre_had requires direct=False and act_mul=False")
        _require(su is None, "EXL3 multi-rate pre_had=True must pass su=None")
        _require(x.dtype == torch.float16, f"EXL3 multi-rate pre_had=True requires float16 xh, got {x.dtype}")
        _act_cpp_and_tag(y.dtype)
    else:
        _require(xh_pow2 is None, "EXL3 multi-rate xh_pow2 is only valid when pre_had=True")
        _act_cpp_and_tag(x.dtype)
        _require(y.dtype == x.dtype, f"EXL3 multi-rate y dtype {y.dtype} != x dtype {x.dtype}")

    all_t = [
        ("x", x),
        ("wire_ptrs", wire_ptrs),
        ("fmt_slots", fmt_slots),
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
            max_tiles >= max_tiles_bound(m, topk, e_local, kT),
            f"max_tiles={max_tiles} < required {max_tiles_bound(m, topk, e_local, kT)}",
        )

    max_slots = (m * topk) if direct else (max_tiles * kT)
    grid_z = (m * topk) if direct else max_tiles
    _require(grid_z <= 65535, f"EXL3 multi-rate decode grid_z={grid_z} exceeds CUDA limit 65535")

    exp_x_k = (2 * shape_k) if act_mul else shape_k
    if pre_had:
        min_x_rows = max_slots if grouped_src else m
    else:
        min_x_rows = max_slots if act_mul else m
    _require(
        x.is_contiguous()
        and x.ndim == 2
        and x.shape[1] == exp_x_k
        and x.shape[0] >= min_x_rows
        and x.data_ptr() % 16 == 0,
        f"EXL3 multi-rate bad x {tuple(x.shape)} {x.dtype} (need >= {min_x_rows} x {exp_x_k}, 16B aligned)",
    )
    _check_y_view(y, max_slots, shape_n, y_col_offset, "EXL3 multi-rate decode")

    v_count = (2 * e_local) if proj_rb > 0 else e_local
    wp_ptr, fs_ptr = _check_multirate_tables(
        wire_ptrs,
        fmt_slots,
        v_count,
        canon_fmts=canon_fmts,
        table_offset=table_offset,
        proj_rb=proj_rb,
        expected_wire_sig=expected_wire_sig,
        expected_fmt_sig=expected_fmt_sig,
        name="EXL3 multi-rate decode",
    )
    _require(
        topk_ids.is_contiguous() and topk_ids.dtype == torch.int32 and topk_ids.numel() >= m * topk,
        "EXL3 multi-rate bad topk_ids",
    )

    sv_dim = (proj_rb * 128) if proj_rb > 0 else shape_n
    sv_ptr, sv_stride = _validate_aux_vec(
        sv, "sv", v_count, sv_dim, table_offset=table_offset, exact_rows=False
    )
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
            f"EXL3 multi-rate pre_had=True requires contiguous 2D fp32 xh_pow2 >= ({min_x_rows}, {num_chunks})",
        )
        act_aux = CExl3PreHadAux(int(xh_pow2.data_ptr()), 1 if grouped_src else 0)
    else:
        su_ptr, su_stride = _validate_aux_vec(
            su, "su", v_count, shape_k, table_offset=table_offset, exact_rows=False
        )
        act_aux = CExl3ActAux(su_ptr, su_stride)

    if not direct:
        need_meta = meta_ints(max_tiles, m * topk, kT)
        _require(
            meta is not None
            and meta.is_contiguous()
            and meta.dtype == torch.int32
            and meta.numel() >= need_meta,
            f"EXL3 multi-rate grouped decode requires int32 meta >= {need_meta}",
        )
        if check_route_sig:
            _check_route_signature(meta, m, topk, max_tiles, kT, e_off, e_local, "exl3_multirate_decode")

    if split_k > 1 and m > 0:
        need_sp = exl3_split_partials_numel(split_k, max_slots, shape_n)
        need_sc = grid_z * (shape_n // tile_n)
        _require(
            split_partials is not None
            and split_partials.is_contiguous()
            and split_partials.dtype == torch.float32
            and split_partials.numel() >= need_sp
            and split_partials.data_ptr() % 16 == 0,
            f"EXL3 multi-rate split_k={split_k} requires 16B-aligned fp32 split_partials >= {need_sp}",
        )
        _require(
            split_counters is not None
            and split_counters.is_contiguous()
            and split_counters.dtype == torch.int32
            and split_counters.numel() >= need_sc
            and split_counters.data_ptr() % 4 == 0,
            f"EXL3 multi-rate split_k={split_k} requires int32 split_counters >= {need_sc}",
        )

    if fuse_finalize:
        _require(
            topk_weights is not None
            and topk_weights.is_contiguous()
            and topk_weights.dtype == torch.float32
            and topk_weights.numel() >= m * topk,
            "EXL3 multi-rate fuse_finalize bad topk_weights",
        )
        need_rb = p1_fin_sync_words(m, shape_n, tile_n)
        _require(
            rb_done is not None
            and rb_done.is_contiguous()
            and rb_done.dtype == torch.int32
            and rb_done.data_ptr() % 4 == 0
            and rb_done.numel() >= need_rb,
            f"EXL3 multi-rate fuse_finalize requires contiguous int32 rb_done >= {need_rb}",
        )
        _require(
            out is not None
            and out.is_contiguous()
            and out.dtype == x.dtype
            and out.ndim == 2
            and out.shape == (m, shape_n)
            and out.data_ptr() % 16 == 0,
            f"EXL3 multi-rate fuse_finalize bad out (need {x.dtype} {(m, shape_n)}, 16B aligned)",
        )

    return canon_fmts, wp_ptr, fs_ptr, act_aux, CExl3OutAux(sv_ptr, sv_stride), grid_z


def _launch_exl3_multirate_decode_unchecked(
    x: torch.Tensor,
    wp_ptr: int,
    fs_ptr: int,
    act_aux: CExl3ActAux | CExl3PreHadAux,
    out_aux: CExl3OutAux,
    topk_ids: torch.Tensor,
    meta: torch.Tensor | None,
    y: torch.Tensor,
    split_partials: torch.Tensor | None,
    split_counters: torch.Tensor | None,
    *,
    fmt_names: tuple[str, ...],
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
    proj_rb: int = 0,
    clamp_limit: float = 0.0,
    topk_weights: torch.Tensor | None = None,
    rb_done: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    y_col_offset: int = 0,
    pdl: bool = True,
) -> None:
    if m == 0 or grid_z == 0:
        return
    y_ptr = int(y.data_ptr()) + y_col_offset * int(y.element_size())
    y_stride = int(y.shape[1])
    dev = y.device
    dev_idx = dev.index or 0
    with torch.cuda.device(dev):
        kernel = build_kernel(
            exl3_multirate_decode_kernel_spec(
                fmt_names,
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
                proj_rb=proj_rb,
            )
        )
        grid = (shape_n // tile_n, split_k, grid_z)
        block = (kernel.block_threads, 1, 1)
        _check_grid_block(grid, block)
        launch_kernel(
            kernel._ready_function(dev_idx),
            [
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(wp_ptr),
                ctypes.c_void_p(fs_ptr),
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
                ctypes.c_uint32(y_stride),
            ],
            grid=grid,
            block=block,
            shared_bytes=0,
            pdl=pdl,
        )


def check_exl3_multirate_prefill_args(
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    wire_ptrs: torch.Tensor,
    fmt_slots: torch.Tensor,
    sv: torch.Tensor | None,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    fmt_names: Sequence[str],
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
    proj_rb: int = 0,
    table_offset: int = 0,
    y_col_offset: int = 0,
    allow_cpu: bool = False,
    check_route_sig: bool = True,
    expected_wire_sig: object | None = None,
    expected_fmt_sig: object | None = None,
) -> tuple[tuple[str, ...], int, int, CExl3OutAux]:
    specs = _resolve_exl3_format_tuple(fmt_names)
    canon_fmts = tuple(sp.name for sp in specs)
    _require(
        tile_n in (128, 256)
        and shape_n > 0
        and shape_n % tile_n == 0
        and shape_k > 0
        and shape_k % 256 == 0,
        f"EXL3 multi-rate prefill bad tile_n={tile_n}, shape_n={shape_n}, shape_k={shape_k}",
    )
    _require(
        proj_rb == 0 or (2 * proj_rb == shape_n // 128 and (proj_rb * 128) % tile_n == 0),
        f"EXL3 multi-rate prefill proj_rb={proj_rb} incompatible with shape_n={shape_n}, tile_n={tile_n}",
    )
    _require(kT in VALID_EXL3_PREFILL_KTS, f"EXL3 multi-rate prefill bad kT={kT}")
    _require(
        warps_m * warps_n == 8 and warps_m in (1, 2) and warps_n in (4, 8),
        f"EXL3 multi-rate prefill requires 8 warps (1x8 or 2x4), got {warps_m}x{warps_n}",
    )
    _require(not (tile_n == 256 and warps_n == 4), "256-wide EXL3 multi-rate prefill requires warps_n=8")
    _require(
        kT % (16 * warps_m) == 0,
        f"EXL3 multi-rate prefill requires kT % (16 * warps_m) == 0, got kT={kT}, warps_m={warps_m}",
    )
    _require(
        1 <= max_tiles <= 65535 and m >= 0 and topk >= 1,
        f"EXL3 multi-rate prefill bad dims m={m}, topk={topk}, max_tiles={max_tiles}",
    )
    _check_expert_range(e_off, e_local, "exl3_multirate_prefill")
    _require(m * topk <= MAX_ROUTE_PAIRS, f"EXL3 multi-rate prefill pairs={m * topk} > {MAX_ROUTE_PAIRS}")
    if m > 0:
        _require(
            max_tiles >= max_tiles_bound(m, topk, e_local, kT),
            f"EXL3 multi-rate prefill max_tiles={max_tiles} < required {max_tiles_bound(m, topk, e_local, kT)}",
        )
    _act_cpp_and_tag(y.dtype)

    all_t = [
        ("xh", xh),
        ("xh_pow2", xh_pow2),
        ("wire_ptrs", wire_ptrs),
        ("fmt_slots", fmt_slots),
        ("sv", sv),
        ("meta", meta),
        ("y", y),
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
        f"EXL3 multi-rate prefill bad xh {tuple(xh.shape)} {xh.dtype}",
    )
    _require(
        xh_pow2.is_contiguous()
        and xh_pow2.dtype == torch.float32
        and xh_pow2.ndim == 1
        and xh_pow2.shape[0] >= min_x_rows,
        f"EXL3 multi-rate prefill bad xh_pow2 {tuple(xh_pow2.shape)} {xh_pow2.dtype}",
    )
    _check_y_view(y, max_tiles * kT, shape_n, y_col_offset, "EXL3 multi-rate prefill")
    v_count = (2 * e_local) if proj_rb > 0 else e_local
    wp_ptr, fs_ptr = _check_multirate_tables(
        wire_ptrs,
        fmt_slots,
        v_count,
        canon_fmts=canon_fmts,
        table_offset=table_offset,
        proj_rb=proj_rb,
        expected_wire_sig=expected_wire_sig,
        expected_fmt_sig=expected_fmt_sig,
        name="EXL3 multi-rate prefill",
    )
    sv_dim = (proj_rb * 128) if proj_rb > 0 else shape_n
    sv_ptr, sv_stride = _validate_aux_vec(
        sv, "sv", v_count, sv_dim, table_offset=table_offset, exact_rows=False
    )
    need_meta = meta_ints(max_tiles, m * topk, kT)
    _require(
        meta.is_contiguous() and meta.dtype == torch.int32 and meta.numel() >= need_meta,
        f"EXL3 multi-rate prefill undersized meta (need >= {need_meta})",
    )
    if check_route_sig:
        _check_route_signature(meta, m, topk, max_tiles, kT, e_off, e_local, "exl3_multirate_prefill")
    return canon_fmts, wp_ptr, fs_ptr, CExl3OutAux(sv_ptr, sv_stride)


def _launch_exl3_multirate_prefill_unchecked(
    xh: torch.Tensor,
    xh_pow2: torch.Tensor,
    wp_ptr: int,
    fs_ptr: int,
    out_aux: CExl3OutAux,
    meta: torch.Tensor,
    y: torch.Tensor,
    *,
    fmt_names: tuple[str, ...],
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
    proj_rb: int = 0,
    y_col_offset: int = 0,
    pdl: bool = True,
) -> None:
    if m == 0:
        return
    y_ptr = int(y.data_ptr()) + y_col_offset * int(y.element_size())
    y_stride = int(y.shape[1])
    dev = y.device
    dev_idx = dev.index or 0
    with torch.cuda.device(dev):
        kernel = build_kernel(
            exl3_multirate_prefill_kernel_spec(
                fmt_names,
                y.dtype,
                shape_n=shape_n,
                shape_k=shape_k,
                tile_n=tile_n,
                kT=kT,
                grouped_src=grouped_src,
                warps_m=warps_m,
                warps_n=warps_n,
                proj_rb=proj_rb,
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
                ctypes.c_void_p(wp_ptr),
                ctypes.c_void_p(fs_ptr),
                out_aux,
                ctypes.c_void_p(meta.data_ptr()),
                ctypes.c_void_p(y_ptr),
                ctypes.c_uint32(m),
                ctypes.c_uint32(topk),
                ctypes.c_uint32(e_off),
                ctypes.c_uint32(e_local),
                ctypes.c_uint32(max_tiles),
                ctypes.c_uint32(y_stride),
            ],
            grid=grid,
            block=block,
            shared_bytes=0,
            pdl=pdl,
        )
