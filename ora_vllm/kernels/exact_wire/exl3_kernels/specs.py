"""ABI descriptors, validation helpers, and single-rate KernelSpecs for EXL3 exact_wire MoE."""

from __future__ import annotations

import ctypes
import dataclasses
from typing import ClassVar

import torch

from ora_vllm.kernels.exact_wire.common import (
    KernelSpec,
    _act_cpp_and_tag,
    _act_dtype_from_tag,
    _csrc_include,
    _ExactWireKernelBase,
    _require,
)
from ora_vllm.kernels.exact_wire.kernels.specs import (
    VALID_MODE0_KTS,
    VALID_PREFILL_BF16_KTS,
)
from ora_vllm.kernels.formats.exl3 import Exl3WireSpec, resolve_exl3_spec

VALID_EXL3_HAD128_KTS = VALID_MODE0_KTS  # (8, 16, 32, 64)
VALID_EXL3_PREFILL_KTS = VALID_PREFILL_BF16_KTS  # (16, 32, 64)
MAX_EXL3_SPLIT_K = 32


def _resolve_exl3_act_kind(act_mul: bool, act_kind: int) -> int:
    if act_kind >= 0 and act_mul and int(act_kind) != 1:
        raise ValueError(f"Conflicting EXL3 activation args: act_mul=True with act_kind={act_kind}")
    eff = (1 if act_mul else 0) if act_kind < 0 else int(act_kind)
    _require(eff in (0, 1, 2), f"EXL3 act_kind must be 0, 1, or 2, got {eff}")
    return eff


def exl3_had128_in_warps(shape_k: int, *, grouped: bool) -> int:
    """Exact mirror of ``sm120_unified::exl3_had128_warps(shape_k, grouped)`` in ``common.cuh``."""
    _require(
        shape_k > 0 and shape_k % 256 == 0,
        f"EXL3 had128_in requires positive shape_k % 256 == 0, got {shape_k}",
    )
    n_blocks = shape_k // 128
    if grouped or n_blocks <= 64:
        return 8 if n_blocks >= 8 else n_blocks
    need = (n_blocks + 7) // 8
    even = (need + 1) & ~1
    return min(32, even)


def exl3_split_partials_numel(split_k: int, max_slots: int, shape_n: int) -> int:
    """Required float32 element count for EXL3 ``split_partials`` (partials + deferred scale tail).

    Shared single source of truth between :func:`check_exl3_decode_args` and
    :class:`ora_vllm.kernels.exact_wire.moe.Exl3ExactMoeWorkspace`.
    """
    _require(split_k >= 1, f"EXL3 split_k must be >= 1, got {split_k}")
    _require(max_slots >= 0, f"EXL3 max_slots must be >= 0, got {max_slots}")
    _require(
        shape_n > 0 and shape_n % 128 == 0,
        f"EXL3 shape_n={shape_n} must be a positive multiple of 128",
    )
    return split_k * max_slots * (shape_n + shape_n // 128)


class CExl3ActAux(ctypes.Structure):
    """Exact ABI mirror of C++ ``sm120_unified::Exl3ActAux`` (passed by value to kernels)."""

    _fields_ = [("su", ctypes.c_void_p), ("stride", ctypes.c_uint32)]


class CExl3OutAux(ctypes.Structure):
    """Exact ABI mirror of C++ ``sm120_unified::Exl3OutAux`` (passed by value to kernels)."""

    _fields_ = [("sv", ctypes.c_void_p), ("stride", ctypes.c_uint32)]


class CExl3PreHadAux(ctypes.Structure):
    """Exact ABI mirror of C++ ``sm120_unified::Exl3PreHadAux`` (passed by value to kernels)."""

    _fields_ = [("xh_pow2", ctypes.c_void_p), ("grouped_src", ctypes.c_uint32)]


_require(
    ctypes.sizeof(CExl3ActAux) == 16 and CExl3ActAux.stride.offset == 8,
    f"CExl3ActAux ABI mismatch: size={ctypes.sizeof(CExl3ActAux)}, stride_off={CExl3ActAux.stride.offset}",
)
_require(
    ctypes.sizeof(CExl3OutAux) == 16 and CExl3OutAux.stride.offset == 8,
    f"CExl3OutAux ABI mismatch: size={ctypes.sizeof(CExl3OutAux)}, stride_off={CExl3OutAux.stride.offset}",
)
_require(
    ctypes.sizeof(CExl3PreHadAux) == 16 and CExl3PreHadAux.grouped_src.offset == 8,
    f"CExl3PreHadAux ABI mismatch: size={ctypes.sizeof(CExl3PreHadAux)}, "
    f"grouped_src_off={CExl3PreHadAux.grouped_src.offset}",
)


def _exl3_trait_static_asserts(spec: Exl3WireSpec) -> str:
    """Compile-time static_asserts binding Python :class:`Exl3WireSpec` to its C++ FormatTrait."""
    t = f"sm120_unified::{spec.cpp_trait}"
    return (
        f'static_assert({t}::kWords == {spec.words}u, "EXL3 kWords mismatch");\n'
        f'static_assert({t}::kUnits == {spec.units}u, "EXL3 kUnits mismatch");\n'
        f'static_assert({t}::kTail == 0u, "EXL3 kTail must be 0");\n'
        f'static_assert({t}::kHasDscale == false, "EXL3 has no dscale");\n'
        f'static_assert({t}::kActKOrder == sm120_unified::KOrder::kExl3, "EXL3 kActKOrder mismatch");\n'
        f'static_assert({t}::kSupportsMode2 == false, "EXL3 must reject Mode 2");\n'
        f'static_assert({t}::kOutHasHadamard == true, "EXL3 requires output Hadamard");\n'
        f'static_assert({t}::kPrefillIsFp16 == true, "EXL3 prefill is FP16 MMA");\n'
    )


def _validate_aux_vec(
    vec: torch.Tensor | None,
    name: str,
    e_local: int,
    dim: int,
    *,
    expected_device: torch.device | None = None,
    table_offset: int = 0,
    exact_rows: bool = True,
) -> tuple[int, int]:
    """Validate optional 1D shared or 2D per-expert float16 aux vector (with optional row slice)."""
    if vec is None:
        return 0, 0
    _require(table_offset >= 0, f"{name}: negative table_offset={table_offset}")
    if expected_device is not None:
        _require(
            vec.device == expected_device,
            f"{name} must be on {expected_device}, got {vec.device}",
        )
    _require(
        vec.is_contiguous() and vec.dtype == torch.float16,
        f"{name} must be contiguous float16, got {vec.dtype}",
    )
    _require(vec.is_meta or vec.data_ptr() % 16 == 0, f"{name} must be 16-byte aligned")
    if vec.ndim == 1:
        _require(tuple(vec.shape) == (dim,), f"shared {name} shape {tuple(vec.shape)} != ({dim},)")
        return (0 if vec.is_meta else int(vec.data_ptr())), 0
    if vec.ndim == 2:
        if exact_rows:
            _require(
                table_offset == 0 and tuple(vec.shape) == (e_local, dim),
                f"per-expert {name} shape {tuple(vec.shape)} != ({e_local}, {dim})",
            )
            return (0 if vec.is_meta else int(vec.data_ptr())), dim
        _require(
            vec.shape[1] == dim and vec.shape[0] >= table_offset + e_local,
            f"per-expert {name} shape {tuple(vec.shape)} incompatible with offset={table_offset}, "
            f"v_count={e_local}, dim={dim}",
        )
        if vec.is_meta:
            return 0, dim
        base_ptr = int(vec.data_ptr()) + table_offset * dim * int(vec.element_size())
        _require(base_ptr % 16 == 0, f"{name} sliced pointer must be 16-byte aligned")
        return base_ptr, dim
    exp_rows = str(e_local) if exact_rows else f">={table_offset + e_local}"
    raise ValueError(f"{name} must be 1D ({dim},) or 2D ({exp_rows}, {dim}), got {tuple(vec.shape)}")


@dataclasses.dataclass(kw_only=True)
class ExactWireExl3DecodeKernel(_ExactWireKernelBase):
    """EXL3 Mode-0 P1 / Option-B MoE decode kernel (``p1_moe_decode_kernel``)."""

    name: ClassVar[str] = "p1_moe_decode_kernel"
    fmt_name: str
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
    act_kind: int = -1

    def init_kernel(self) -> None:
        spec = resolve_exl3_spec(self.fmt_name)
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        eff_act_kind = _resolve_exl3_act_kind(self.act_mul, self.act_kind)
        has_act = eff_act_kind != 0
        _require(
            self.tile_n == 128,
            f"EXL3 Mode 0 decode requires tile_n=128 (8 warps for 128-wide H_128), got {self.tile_n}",
        )
        _require(
            self.shape_n > 0 and self.shape_n % 128 == 0 and self.shape_k > 0 and self.shape_k % 256 == 0,
            f"EXL3 decode requires N%128==0 and K%256==0, got ({self.shape_n}, {self.shape_k})",
        )
        max_sk = min(MAX_EXL3_SPLIT_K, self.shape_k // (128 if self.direct else 256))
        _require(
            1 <= self.split_k <= max_sk,
            f"EXL3 split_k={self.split_k} out of [1, {max_sk}]",
        )
        _require(
            self.kT in VALID_MODE0_KTS,
            f"EXL3 Mode 0 kT must be in {VALID_MODE0_KTS}, got {self.kT}",
        )
        if self.fuse_finalize:
            _require(
                self.direct and has_act,
                "EXL3 fuse_finalize requires direct=True and act_kind != 0",
            )
        if self.pre_had:
            _require(
                not self.direct and not has_act,
                "EXL3 pre_had requires direct=False and act_kind == 0",
            )
        self.dynamic_smem = 0
        self.block_threads = 256
        self.code = (
            f"{_csrc_include('p1_engine.cuh')}\n"
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{_exl3_trait_static_asserts(spec)}"
            "using sm120_unified::p1_moe_decode_kernel;\n"
        )
        cpp_act_aux = "sm120_unified::Exl3PreHadAux" if self.pre_had else "sm120_unified::Exl3ActAux"
        act_kind_tail = f", {eff_act_kind}u" if eff_act_kind == 2 else ""
        self.kernel_expr = (
            f"p1_moe_decode_kernel<sm120_unified::{spec.cpp_trait}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, 0u, "
            f"{self.split_k}u, 0u, "
            f"{'true' if eff_act_kind == 1 else 'false'}, "
            f"{'true' if self.direct else 'false'}, "
            f"{'true' if self.fuse_finalize else 'false'}, "
            f"{cpp_act}, {cpp_act_aux}, sm120_unified::Exl3OutAux, "
            f"{'true' if self.pre_had else 'false'}{act_kind_tail}>"
        )
        self.prepare()


def exl3_decode_kernel_spec(
    fmt_name: str,
    act_dtype: torch.dtype,
    *,
    shape_n: int,
    shape_k: int,
    tile_n: int,
    kT: int,
    split_k: int,
    act_mul: bool = False,
    direct: bool,
    fuse_finalize: bool = False,
    pre_had: bool = False,
    act_kind: int = -1,
) -> KernelSpec:
    """EXL3 direct or grouped decode kernel for ``act_dtype`` activations."""
    eff_act_kind = _resolve_exl3_act_kind(act_mul, act_kind)
    return ExactWireExl3DecodeKernel, {
        "fmt_name": resolve_exl3_spec(fmt_name).name,
        "act_dtype": _act_cpp_and_tag(act_dtype)[1],
        "shape_n": shape_n,
        "shape_k": shape_k,
        "tile_n": tile_n,
        "kT": kT,
        "split_k": split_k,
        "act_mul": eff_act_kind == 1,
        "direct": direct,
        "fuse_finalize": fuse_finalize,
        "pre_had": pre_had,
        "act_kind": eff_act_kind,
    }


@dataclasses.dataclass(kw_only=True)
class ExactWireExl3Had128InKernel(_ExactWireKernelBase):
    """EXL3 prefill input transform kernel (``sm120_moe_had128_in_grouped``)."""

    name: ClassVar[str] = "sm120_moe_had128_in_grouped"
    act_dtype: str = "fp16"
    shape_k: int
    kT: int
    act_mul: bool = False
    grouped: bool
    per_chunk: bool = False
    act_kind: int = -1

    def init_kernel(self) -> None:
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        eff_act_kind = _resolve_exl3_act_kind(self.act_mul, self.act_kind)
        has_act = eff_act_kind != 0
        _require(
            self.shape_k > 0 and self.shape_k % 256 == 0,
            f"EXL3 had128_in requires shape_k % 256 == 0, got {self.shape_k}",
        )
        _require(
            self.kT in VALID_EXL3_HAD128_KTS,
            f"EXL3 had128_in kT must be in {VALID_EXL3_HAD128_KTS}, got {self.kT}",
        )
        _require(
            not has_act or self.grouped,
            "EXL3 had128_in act_kind != 0 (w2 activation) requires grouped=True",
        )
        self.dynamic_smem = 0
        self.block_threads = exl3_had128_in_warps(self.shape_k, grouped=self.grouped) * 32
        grouped_cpp = "true" if self.grouped else "false"
        self.code = (
            f"{_csrc_include('prefill_exl3_engine.cuh')}\n"
            f"static_assert(sm120_unified::exl3_had128_warps({self.shape_k}u, {grouped_cpp}) * 32u "
            f'== {self.block_threads}u, "had128_in block_threads mismatch");\n'
            "using sm120_unified::sm120_moe_had128_in_grouped;\n"
        )
        self.kernel_expr = (
            f"sm120_moe_had128_in_grouped<{cpp_act}, {self.shape_k}u, {self.kT}u, "
            f"{eff_act_kind}u, "
            f"{'true' if self.grouped else 'false'}, "
            f"{'true' if self.per_chunk else 'false'}>"
        )
        self.prepare()


def exl3_had128_in_kernel_spec(
    act_dtype: torch.dtype,
    *,
    shape_k: int,
    kT: int,
    act_mul: bool = False,
    grouped: bool,
    per_chunk: bool = False,
    act_kind: int = -1,
) -> KernelSpec:
    """EXL3 input Hadamard kernel for ``act_dtype`` activations."""
    eff_act_kind = _resolve_exl3_act_kind(act_mul, act_kind)
    return ExactWireExl3Had128InKernel, {
        "act_dtype": _act_cpp_and_tag(act_dtype)[1],
        "shape_k": shape_k,
        "kT": kT,
        "act_mul": eff_act_kind == 1,
        "grouped": grouped,
        "per_chunk": per_chunk,
        "act_kind": eff_act_kind,
    }


@dataclasses.dataclass(kw_only=True)
class ExactWireExl3PrefillKernel(_ExactWireKernelBase):
    """EXL3 native FP16-MMA grouped MoE prefill kernel (``p1_prefill_exl3_kernel``)."""

    name: ClassVar[str] = "p1_prefill_exl3_kernel"
    fmt_name: str
    act_dtype: str = "fp16"
    shape_n: int
    shape_k: int
    tile_n: int
    kT: int
    grouped_src: bool
    warps_m: int = 1
    warps_n: int = 8

    def init_kernel(self) -> None:
        spec = resolve_exl3_spec(self.fmt_name)
        cpp_act, _ = _act_dtype_from_tag(self.act_dtype)
        _require(
            self.sm_version >= 80,
            f"ExactWireExl3PrefillKernel requires SM80+, got sm_{self.sm_version}",
        )
        _require(self.tile_n in (128, 256), f"EXL3 prefill tile_n must be 128 or 256, got {self.tile_n}")
        _require(
            self.shape_n > 0
            and self.shape_n % self.tile_n == 0
            and self.shape_k > 0
            and self.shape_k % 256 == 0,
            f"EXL3 prefill bad dims shape_n={self.shape_n}, shape_k={self.shape_k}, tile_n={self.tile_n}",
        )
        _require(
            self.kT in VALID_EXL3_PREFILL_KTS,
            f"EXL3 prefill kT must be in {VALID_EXL3_PREFILL_KTS}, got {self.kT}",
        )
        _require(
            self.warps_m * self.warps_n == 8 and self.warps_m in (1, 2) and self.warps_n in (4, 8),
            f"EXL3 prefill requires 8 warps (1x8 or 2x4), got {self.warps_m}x{self.warps_n}",
        )
        _require(
            not (self.tile_n == 256 and self.warps_n == 4),
            "256-wide EXL3 prefill requires warps_n=8",
        )
        _require(
            self.kT % (16 * self.warps_m) == 0,
            f"EXL3 prefill requires kT % (16 * warps_m) == 0 (paired MMA even kMT_warp >= 2), "
            f"got kT={self.kT}, warps_m={self.warps_m}",
        )
        self.dynamic_smem = 0
        self.block_threads = self.warps_m * self.warps_n * 32
        self.code = (
            f"{_csrc_include('prefill_exl3_engine.cuh')}\n"
            f"{_csrc_include('traits_exl3.cuh')}\n"
            f"{_exl3_trait_static_asserts(spec)}"
            "using sm120_unified::p1_prefill_exl3_kernel;\n"
        )
        self.kernel_expr = (
            f"p1_prefill_exl3_kernel<sm120_unified::{spec.cpp_trait}, {cpp_act}, "
            f"{self.shape_n}u, {self.shape_k}u, {self.tile_n}u, {self.kT}u, "
            f"{'true' if self.grouped_src else 'false'}, {self.warps_m}u, {self.warps_n}u>"
        )
        self.prepare()


def exl3_prefill_kernel_spec(
    fmt_name: str,
    act_dtype: torch.dtype,
    *,
    shape_n: int,
    shape_k: int,
    tile_n: int,
    kT: int,
    grouped_src: bool,
    warps_m: int = 1,
    warps_n: int = 8,
) -> KernelSpec:
    """EXL3 grouped FP16-MMA prefill kernel for ``act_dtype`` outputs."""
    return ExactWireExl3PrefillKernel, {
        "fmt_name": resolve_exl3_spec(fmt_name).name,
        "act_dtype": _act_cpp_and_tag(act_dtype)[1],
        "shape_n": shape_n,
        "shape_k": shape_k,
        "tile_n": tile_n,
        "kT": kT,
        "grouped_src": grouped_src,
        "warps_m": warps_m,
        "warps_n": warps_n,
    }
