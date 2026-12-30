"""Shared NVRTC/KernelRuntime primitives, CUDA header paths, and buffer validation helpers
for all exact_wire dense and MoE kernels."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import torch

from ora_vllm.kernels.formats.gguf.exact_wire import FormatWireSpec
from ora_vllm.kernels.jit import KernelRuntime

CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc" / "exact_wire"

# One kernel build: (kernel class, constructor kwargs), the input of ``KernelRuntime.compile_many``.
# ``KernelRuntime`` caches an instance by its exact kwargs, so launchers build from the spec helpers.
KernelSpec = tuple[type[KernelRuntime], dict[str, object]]
MAX_ROUTE_EXPERTS = 512


def _require(cond: bool, msg: str | Callable[[], str]) -> None:
    """Unconditional runtime check (never stripped by ``python -O``)."""
    if not cond:
        raise ValueError(msg() if callable(msg) else msg)


_ALIGN_BYTES = 256


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _act_cpp_and_tag(act_dtype: torch.dtype) -> tuple[str, str]:
    if act_dtype == torch.bfloat16:
        return "__nv_bfloat16", "bf16"
    if act_dtype == torch.float16:
        return "__half", "fp16"
    raise ValueError(f"unsupported activation dtype {act_dtype}; expected torch.bfloat16 or torch.float16")


def _act_dtype_from_tag(tag: str) -> tuple[str, torch.dtype]:
    if tag == "bf16":
        return "__nv_bfloat16", torch.bfloat16
    if tag == "fp16":
        return "__half", torch.float16
    raise ValueError(f"unsupported act_dtype tag {tag!r}; expected 'bf16' or 'fp16'")


def _record_route_signature(
    meta: torch.Tensor,
    m: int,
    topk: int,
    max_tiles: int,
    kT: int,
    e_off: int = 0,
    e_local: int = 1,
) -> None:
    """Stamp host-side 6-word shard-bound route signature onto ``meta`` for zero-sync checks."""
    sig = (int(m), int(topk), int(max_tiles), int(kT), int(e_off), int(e_local))
    meta._p1_route_sig = sig  # type: ignore[attr-defined]
    meta._p1_route_kt = int(kT)  # type: ignore[attr-defined]


def _check_route_signature(
    meta: torch.Tensor,
    m: int,
    topk: int,
    max_tiles: int,
    kT: int,
    e_off: int,
    e_local: int,
    caller: str,
) -> None:
    """Verify ``meta`` matches ``(m, topk, max_tiles, kT, e_off, e_local)`` when stamped."""
    expected = (int(m), int(topk), int(max_tiles), int(kT), int(e_off), int(e_local))
    sig = getattr(meta, "_p1_route_sig", None)
    if sig is not None:
        _require(
            sig == expected,
            f"{caller}: meta route signature mismatch: routed for "
            f"(m, topk, max_tiles, kT, e_off, e_local)={sig}, but launched with {expected}",
        )
        return
    kt_prev = getattr(meta, "_p1_route_kt", None)
    if kt_prev is not None:
        _require(
            int(kt_prev) == int(kT),
            f"{caller}: meta kT mismatch: routed for kT={kt_prev}, but launched with kT={kT}",
        )


def _csrc_include(filename: str) -> str:
    return f'#include "{(CSRC_DIR / filename).resolve().as_posix()}"'


def _trait_static_asserts(spec: FormatWireSpec) -> str:
    """Compile-time static_asserts binding Python :class:`FormatWireSpec` to its C++ FormatTrait."""
    t = f"sm120_unified::{spec.cpp_trait}"
    kord = (
        "sm120_unified::KOrder::kQuad0213"
        if spec.act_k_order == "quad0213"
        else "sm120_unified::KOrder::kNatural"
    )
    has_ds = "true" if spec.has_dscale else "false"
    needs_tbl = "true" if spec.needs_table else "false"
    return (
        f'static_assert({t}::kWords == {spec.words}u, "kWords mismatch");\n'
        f'static_assert({t}::kUnits == {spec.units}u, "kUnits mismatch");\n'
        f'static_assert({t}::kTail == {spec.tail}u, "kTail mismatch");\n'
        f'static_assert({t}::kHasDscale == {has_ds}, "kHasDscale mismatch");\n'
        f'static_assert({t}::kActKOrder == {kord}, "kActKOrder mismatch");\n'
        f'static_assert({t}::kMinGroups == {spec.min_groups}u, "kMinGroups mismatch");\n'
        f'static_assert({t}::kNeedsTable == {needs_tbl}, "kNeedsTable mismatch");\n'
        f'static_assert({t}::kTableEntries == {spec.table_entries}u, "kTableEntries mismatch");\n'
        f"static_assert({t}::kTableBytesPerCopy == {spec.table_bytes_per_copy}u, "
        '"kTableBytesPerCopy mismatch");\n'
    )


def _validate_copies(spec: FormatWireSpec, copies: int) -> int:
    eff = copies if spec.needs_table else 0
    _require(eff in (0, 1, 2, 4, 8, 16), f"copies={eff} invalid for {spec.name}")
    if spec.table_entry_bytes == 8:
        _require(eff <= 8, f"8B LUT format {spec.name} supports copies <= 8, got {eff}")
    return eff


def _check_expert_range(e_off: int, e_local: int, caller: str) -> None:
    _require(
        0 <= e_off <= 0x7FFFFFFF
        and 1 <= e_local <= MAX_ROUTE_EXPERTS
        and e_off + e_local <= 0x7FFFFFFF,
        f"{caller}: bad expert range e_off={e_off}, e_local={e_local} "
        f"(need 1 <= e_local <= {MAX_ROUTE_EXPERTS}, e_off + e_local <= 0x7FFFFFFF)",
    )


def _require_same_cuda_device(
    tensors: list[tuple[str, torch.Tensor | None]],
    *,
    allow_cpu: bool = False,
) -> torch.device:
    dev: torch.device | None = None
    for name, t in tensors:
        if t is None:
            continue
        if not allow_cpu and not t.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor, got {t.device}")
        if dev is None:
            dev = t.device
        elif t.device != dev:
            raise ValueError(f"{name} device {t.device} != expected {dev}")
    _require(dev is not None, "no tensors provided")
    return dev  # type: ignore[return-value]


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Return inclusive-start, exclusive-end ``[lo, hi)`` byte span covering all elements of ``t``,
    accounting for arbitrary non-contiguous strides."""
    base = int(t.data_ptr())
    if t.is_contiguous():
        return base, base + t.nbytes
    elem = int(t.element_size())
    min_off = 0
    max_off = 0
    for sz, st in zip(t.shape, t.stride(), strict=True):
        if sz > 1:
            delta = (int(sz) - 1) * int(st)
            if delta < 0:
                min_off += delta
            else:
                max_off += delta
    return base + min_off * elem, base + (max_off + 1) * elem


def _require_disjoint_buffers(
    mutables: list[tuple[str, torch.Tensor | None]],
    all_tensors: list[tuple[str, torch.Tensor | None]],
) -> None:
    # Keep each argument name even if two names refer to the same tensor.
    writes = [
        (name, *_tensor_byte_span(t), t.device)
        for name, t in mutables
        if t is not None and t.numel() != 0
    ]
    if not writes:
        return
    others = [
        (name, *_tensor_byte_span(t), t.device)
        for name, t in all_tensors
        if t is not None and t.numel() != 0
    ]
    for m_name, m_lo, m_hi, dev in writes:
        for o_name, o_lo, o_hi, o_dev in others:
            if m_hi > o_lo and o_hi > m_lo and o_name != m_name and dev == o_dev:
                raise ValueError(
                    f"Buffer aliasing forbidden: mutable {m_name} [{m_lo:#x},{m_hi:#x}) "
                    f"overlaps {o_name} [{o_lo:#x},{o_hi:#x})"
                )


def _check_grid_block(grid: tuple[int, int, int], block: tuple[int, int, int]) -> None:
    _require(
        grid[0] >= 1 and 1 <= grid[1] <= 65535 and 1 <= grid[2] <= 65535,
        lambda: f"CUDA grid {grid} exceeds hardware limits (grid.y, grid.z <= 65535)",
    )
    _require(
        1 <= block[0] * block[1] * block[2] <= 1024,
        lambda: f"CUDA block {block} exceeds 1024 threads",
    )


class _ExactWireKernelBase(KernelRuntime):
    """Shared base for exact_wire kernels: strict IEEE math (no FTZ) and PR-0 SMEM opt-in."""

    disable_fast_math: ClassVar[bool] = True

    def _carveout_percent(self) -> int | None:
        """Optional preferred SMEM carveout percentage applied once per CUDA context."""
        return None

    def _ready_function(self, device_index: int):
        return self._ready_smem_function(
            int(device_index),
            dynamic_smem=int(self.dynamic_smem),
            ctas_per_sm=1,
            carveout_percent=self._carveout_percent(),
        )


def build_kernel(spec: KernelSpec) -> _ExactWireKernelBase:
    """The canonical kernel instance of ``spec`` on the current device (cached by ``KernelRuntime``)."""
    kernel_cls, kwargs = spec
    if isinstance(kernel_cls, type) and hasattr(kernel_cls, "_for_launch"):
        return kernel_cls._for_launch(**kwargs)
    inst = kernel_cls(**kwargs)
    sig = getattr(inst, "_instance_signature", None)
    if isinstance(sig, tuple) and isinstance(getattr(kernel_cls, "_instances", None), dict):
        with kernel_cls._instances_lock:
            return kernel_cls._instances.get(sig, inst)
    return inst


def _check_expert_remap(
    expert_remap: torch.Tensor | None,
    e_off: int,
    name: str,
) -> int:
    """Validate optional ``expert_remap`` 1D int32 table; returns ``remap_len`` (0 when None)."""
    if expert_remap is None:
        return 0
    _require(
        expert_remap.is_contiguous()
        and expert_remap.dtype == torch.int32
        and expert_remap.ndim == 1
        and 1 <= int(expert_remap.numel()) <= MAX_ROUTE_EXPERTS
        and expert_remap.data_ptr() % 4 == 0,
        f"{name}: expert_remap must be contiguous 1D int32 of length in [1, {MAX_ROUTE_EXPERTS}], "
        f"got {tuple(expert_remap.shape)} {expert_remap.dtype}",
    )
    remap_len = int(expert_remap.numel())
    _check_expert_range(e_off, remap_len, f"{name}.expert_remap")
    return remap_len


def _check_expert_wire_ptrs(
    expert_wire_ptrs: torch.Tensor | None,
    wire: torch.Tensor,
    e_local: int,
    exp_tail: tuple[int, int, int],
    name: str,
) -> None:
    """Validate ``wire`` and optional per-expert 64-bit base pointer table ``expert_wire_ptrs``."""
    _require(
        wire.is_contiguous() and wire.dtype == torch.int32 and wire.data_ptr() % 16 == 0,
        f"{name} bad wire {tuple(wire.shape)} {wire.dtype} (need contiguous 16B-aligned int32)",
    )
    if expert_wire_ptrs is None:
        exp_wire = (e_local, *exp_tail)
        _require(
            tuple(wire.shape) == exp_wire,
            f"{name} bad wire {tuple(wire.shape)} != {exp_wire}",
        )
        return
    _require(
        expert_wire_ptrs.is_contiguous()
        and expert_wire_ptrs.dtype == torch.int64
        and expert_wire_ptrs.ndim == 1
        and int(expert_wire_ptrs.numel()) == e_local
        and expert_wire_ptrs.data_ptr() % 8 == 0,
        f"{name} bad expert_wire_ptrs {tuple(expert_wire_ptrs.shape)} {expert_wire_ptrs.dtype} "
        f"(need contiguous 1D int64 of len {e_local})",
    )
    _require(
        wire.ndim == 4 and tuple(wire.shape[1:]) == exp_tail and 1 <= int(wire.shape[0]) <= e_local,
        f"{name} bad split wire {tuple(wire.shape)} (need (1..{e_local}, *{exp_tail}))",
    )
    owner_sig = getattr(expert_wire_ptrs, "_ora_wire_owner_sig", None)
    expected_sig = (int(wire.data_ptr()), tuple(wire.shape), int(e_local), tuple(exp_tail))
    _require(
        owner_sig == expected_sig,
        f"{name} expert_wire_ptrs ownership mismatch: got {owner_sig!r}, expected {expected_sig!r}",
    )


def _check_y_view(
    y: torch.Tensor,
    max_slots: int,
    shape_n: int,
    y_col_offset: int,
    name: str,
    *,
    expected_dtype: torch.dtype | None = None,
) -> None:
    """Validate 2D contiguous output ``y`` with optional column offset and stride alignment."""
    _require(
        y.is_contiguous()
        and y.ndim == 2
        and y.shape[0] >= max_slots
        and y.data_ptr() % 16 == 0,
        f"{name} bad y {tuple(y.shape)} {y.dtype} (need >= {max_slots} rows, 16B aligned)",
    )
    if expected_dtype is not None:
        _require(y.dtype == expected_dtype, f"{name} bad y dtype {y.dtype} != {expected_dtype}")
    y_stride = int(y.shape[1])
    _require(
        y_col_offset >= 0
        and y_col_offset + shape_n <= y_stride
        and y_stride <= 0xFFFFFFFF
        and y_stride % 8 == 0
        and (y_col_offset * y.element_size()) % 16 == 0,
        f"{name} bad y_col_offset={y_col_offset} / y_stride={y_stride} for shape_n={shape_n}",
    )
