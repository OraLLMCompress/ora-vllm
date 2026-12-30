"""Split GPU+UVA expert pointer tables and state-dict safety guards for exact_wire MoE."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ora_vllm.kernels.exact_wire.common import _require


def _guard_uva_load_state_dict(
    module: torch.nn.Module,
    local_metadata: Mapping[str, object] | None,
) -> None:
    """Reject ``assign=True`` or parameter-swap conversion modes before mutation on any MoE
    holder that owns a persistent UVA-offloaded buffer.

    Checking unconditionally on UVA ownership (independent of incoming key names) closes both
    load-pre-hook key renames and partial-dict sibling rebinds. Rejecting PyTorch's
    ``swap_module_params_on_conversion`` prevents in-place swaps from stripping
    ``_vllm_is_uva_offloaded`` and ``_ora_uva_cpu_backing``.
    """
    has_uva_or_split = any(
        buf is not None
        and buf_name not in module._non_persistent_buffers_set
        and (
            getattr(buf, "_vllm_is_uva_offloaded", False)
            or buf_name.endswith("_uva")
            or buf_name.endswith("_gpu_experts")
        )
        for buf_name, buf in module._buffers.items()
    )
    if not has_uva_or_split:
        return
    assign = (
        bool(local_metadata.get("assign_to_params_buffers", False))
        if isinstance(local_metadata, Mapping)
        else False
    )
    if assign:
        raise ValueError(
            f"{type(module).__name__} refuses assign=True on a module with UVA or split-wire "
            "buffers; reload with a fresh state_dict and assign=False to copy into the "
            "existing allocations"
        )
    if torch.__future__.get_swap_module_params_on_conversion():
        raise ValueError(
            f"{type(module).__name__} refuses load_state_dict while "
            "torch.__future__.get_swap_module_params_on_conversion() is True on a module "
            "with UVA or split-wire buffers"
        )


def _build_split_wire_ptrs(
    wire: torch.Tensor,
    wire_uva: torch.Tensor,
    gpu_experts_buf: torch.Tensor,
    e_local: int,
) -> torch.Tensor:
    """Build contiguous GPU int64 per-expert wire base pointers from owned split tensors."""
    _require(
        wire.is_contiguous() and wire.dtype == torch.int32,
        f"split wire must be contiguous int32, got {tuple(wire.shape)} {wire.dtype} strides={tuple(wire.stride())}",
    )
    _require(
        wire_uva.is_contiguous() and wire_uva.dtype == torch.int32 and wire_uva.device == wire.device,
        f"split wire_uva must be contiguous int32 on {wire.device}, got {tuple(wire_uva.shape)} "
        f"{wire_uva.dtype} {wire_uva.device} strides={tuple(wire_uva.stride())}",
    )
    if wire.is_meta:
        out = torch.empty((e_local,), dtype=torch.int64, device=wire.device)
        out._ora_wire_owner_sig = (int(wire.data_ptr()), tuple(wire.shape), int(e_local), tuple(wire.shape[1:]))
        out._ora_split_ptrs_state = (
            int(wire.data_ptr()),
            tuple(wire.stride()),
            wire.dtype,
            int(wire_uva.data_ptr()),
            tuple(wire_uva.stride()),
            wire_uva.dtype,
            wire.device,
        )
        return out
    gpu_ids = [int(x) for x in gpu_experts_buf.detach().cpu().tolist()]
    gpu_set = set(gpu_ids)
    expert_bytes = int(math.prod(wire.shape[1:]) * wire.element_size())
    gpu_base = int(wire.data_ptr())
    uva_base = int(wire_uva.data_ptr())
    _require(
        gpu_base % 16 == 0 and uva_base % 16 == 0 and expert_bytes % 16 == 0,
        f"split wire pointers must be 16B aligned (gpu={hex(gpu_base)}, uva={hex(uva_base)}, stride={expert_bytes})",
    )
    ptrs: list[int] = []
    g_idx = 0
    u_idx = 0
    for e in range(e_local):
        if e in gpu_set:
            ptrs.append(gpu_base + g_idx * expert_bytes)
            g_idx += 1
        else:
            ptrs.append(uva_base + u_idx * expert_bytes)
            u_idx += 1
    _require(
        g_idx == int(wire.shape[0]) and u_idx == int(wire_uva.shape[0]),
        f"split pointer table mismatch: g_idx={g_idx} vs {wire.shape[0]}, u_idx={u_idx} vs {wire_uva.shape[0]}",
    )
    out = torch.tensor(ptrs, dtype=torch.int64, device=wire.device)
    out._ora_wire_owner_sig = (gpu_base, tuple(wire.shape), int(e_local), tuple(wire.shape[1:]))
    out._ora_split_ptrs_state = (
        gpu_base,
        tuple(wire.stride()),
        wire.dtype,
        uva_base,
        tuple(wire_uva.stride()),
        wire_uva.dtype,
        wire.device,
    )
    return out


def _refresh_split_wire_ptrs(
    existing: torch.Tensor | None,
    wire: torch.Tensor,
    wire_uva: torch.Tensor,
    gpu_experts_buf: torch.Tensor,
    e_local: int,
    *,
    force: bool = False,
) -> torch.Tensor:
    """Return ``existing`` untouched when owned storage addresses, layout, and device are unchanged."""
    cur_state = (
        int(wire.data_ptr()),
        tuple(wire.stride()),
        wire.dtype,
        int(wire_uva.data_ptr()),
        tuple(wire_uva.stride()),
        wire_uva.dtype,
        wire.device,
    )
    if (
        not force
        and existing is not None
        and existing.device == wire.device
        and wire.is_contiguous()
        and wire_uva.is_contiguous()
        and getattr(existing, "_ora_split_ptrs_state", None) == cur_state
    ):
        return existing
    return _build_split_wire_ptrs(wire, wire_uva, gpu_experts_buf, e_local)


def _has_uva_buffer(module: torch.nn.Module) -> bool:
    return any(
        buf is not None and getattr(buf, "_vllm_is_uva_offloaded", False)
        for buf in module._buffers.values()
    )


def _encode_format_sig(payload: dict[str, Any], device: torch.device) -> torch.Tensor:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return torch.tensor(list(raw), dtype=torch.uint8, device=device)


def _validate_format_sig_state_dict(
    state_dict: Mapping[str, Any],
    prefix: str,
    expected_sig: torch.Tensor,
    module_name: str,
) -> None:
    sig_key = f"{prefix}_ora_format_sig"
    incoming = state_dict.get(sig_key)
    _require(
        isinstance(incoming, torch.Tensor)
        and not incoming.is_meta
        and incoming.layout == torch.strided
        and incoming.dtype == torch.uint8
        and bool(torch.equal(incoming.detach().cpu(), expected_sig.detach().cpu())),
        f"{module_name}: state_dict format signature {sig_key!r} does not match target module codec",
    )


def _validate_and_build_split_wire(
    wire: torch.Tensor,
    wire_uva: torch.Tensor | None,
    gpu_experts: Sequence[int] | None,
    e_local: int,
    tail: tuple[int, int, int],
    name: str,
    *,
    build_ptrs: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    _require(
        wire.is_contiguous() and wire.dtype == torch.int32 and (wire.is_meta or wire.data_ptr() % 16 == 0),
        f"{name} must be contiguous 16B-aligned int32, got {tuple(wire.shape)} {wire.dtype}",
    )
    if wire_uva is None:
        _require(gpu_experts is None, f"{name}_gpu_experts requires {name}_uva")
        exp = (e_local, *tail)
        _require(tuple(wire.shape) == exp, f"{name} {tuple(wire.shape)} != expected {exp}")
        return None, None
    _require(gpu_experts is not None, f"{name}_uva requires {name}_gpu_experts")
    _require(
        wire_uva.is_contiguous()
        and wire_uva.dtype == torch.int32
        and (wire_uva.is_meta or wire_uva.data_ptr() % 16 == 0)
        and wire_uva.device == wire.device,
        f"{name}_uva invalid ({tuple(wire_uva.shape)} {wire_uva.dtype} {wire_uva.device})",
    )
    _require(
        wire.ndim == 4
        and wire_uva.ndim == 4
        and tuple(wire.shape[1:]) == tail
        and tuple(wire_uva.shape[1:]) == tail
        and wire.shape[0] >= 1
        and wire_uva.shape[0] >= 1
        and int(wire.shape[0]) + int(wire_uva.shape[0]) == e_local,
        f"{name} split shapes {tuple(wire.shape)} + {tuple(wire_uva.shape)} != ({e_local}, *{tail})",
    )
    ids = [int(x) for x in gpu_experts]
    _require(
        len(ids) == int(wire.shape[0])
        and ids == sorted(set(ids))
        and all(0 <= e < e_local for e in ids),
        f"{name}_gpu_experts must be {int(wire.shape[0])} sorted unique IDs in [0, {e_local}), got {ids!r}",
    )
    gpu_buf = (
        torch.empty((len(ids),), dtype=torch.int32, device=wire.device)
        if wire.is_meta
        else torch.tensor(ids, dtype=torch.int32, device=wire.device)
    )
    ptrs_buf = _build_split_wire_ptrs(wire, wire_uva, gpu_buf, e_local) if build_ptrs else None
    return gpu_buf, ptrs_buf


def _validate_split_state_dict(
    state_dict: Mapping[str, Any],
    prefix: str,
    planes: Sequence[tuple[str, torch.Tensor | None]],
) -> None:
    """Validate split placement metadata BEFORE super()._load_from_state_dict mutates live buffers."""
    for name, expected_gpu in planes:
        gkey = f"{prefix}{name}_gpu_experts"
        ukey = f"{prefix}{name}_uva"
        if expected_gpu is None:
            _require(
                gkey not in state_dict and ukey not in state_dict,
                f"cannot load split-wire checkpoint keys ({gkey!r}/{ukey!r}) into unsplit {name}",
            )
            continue
        inc = state_dict.get(gkey)
        _require(
            isinstance(inc, torch.Tensor)
            and not inc.is_meta
            and inc.layout == torch.strided
            and inc.dtype == torch.int32
            and bool(torch.equal(inc.detach().cpu(), expected_gpu.detach().cpu())),
            f"{name}: loaded split expert placement {gkey!r} does not match target module layout",
        )
