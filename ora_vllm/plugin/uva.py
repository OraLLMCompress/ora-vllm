"""Pinned host UVA mapping and chunked wire-packing mechanics for ``ora-vllm``."""

from __future__ import annotations

import dataclasses
import logging
import math
import mmap
import os
import sys
import weakref
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from ora_vllm.kernels.config import switches
from ora_vllm.kernels.formats.schemas import ModeloptBlockQuantWeightSchema


def _make_logger(name: str) -> logging.Logger:
    try:
        from vllm.logger import init_logger

        return init_logger(name)
    except Exception:
        return logging.getLogger(name)


logger = _make_logger("vllm.ora_vllm.uva")

_THP_MIN_BYTES = 4 * 1024 * 1024  # Use exact-size THP mmap + cudaHostRegister above 4 MiB
_PACK_CHUNK_TARGET_BYTES = 128 * 1024 * 1024  # Target raw/packed chunk <= 128 MiB during packing
_LEAKED_THP_MAPPINGS: list[mmap.mmap] = []
_THP_ACTIVE_COUNT: int = 0


def available_host_ram_bytes() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            return int(pages) * int(page_sz)
    except (AttributeError, ValueError, OSError):
        pass
    return 0


def _clear_cuda_last_error() -> None:
    try:
        torch.cuda.cudart().cudaGetLastError()
    except Exception:
        pass


def _unregister_thp_mapping(mapping: mmap.mmap, ptr: int, *, close_now: bool = False) -> None:
    global _THP_ACTIVE_COUNT
    try:
        err = int(torch.cuda.cudart().cudaHostUnregister(ptr))
    except Exception as exc:  # noqa: BLE001
        logger.warning("ora-vllm: cudaHostUnregister raised (%s); retaining host mapping", exc)
        _clear_cuda_last_error()
        _LEAKED_THP_MAPPINGS.append(mapping)
        return
    if err != 0:
        logger.warning(
            "ora-vllm: cudaHostUnregister returned %s; retaining host mapping to avoid munmap of registered pages",
            err,
        )
        _clear_cuda_last_error()
        _LEAKED_THP_MAPPINGS.append(mapping)
        return
    _THP_ACTIVE_COUNT = max(0, _THP_ACTIVE_COUNT - 1)
    if close_now:
        try:
            mapping.close()
        except Exception:
            pass


def _allocate_pinned_cpu_empty(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    expected_device: torch.device | str | None = None,
) -> torch.Tensor:
    """Allocate an exact-size pinned CPU tensor, preferring THP ``mmap`` + ``cudaHostRegister``.

    Avoids PyTorch ``CachingHostAllocator``'s power-of-two size rounding (which wastes up to
    2x host RAM on large MoE wires), guarantees immediate ``munmap`` reclaim on GC, and backs
    UVA reads with 2 MiB transparent huge pages on Linux. Falls back cleanly to
    ``torch.empty(..., pin_memory=True)`` for small tensors or unsupported platforms.
    """
    nbytes = math.prod(shape) * dtype.itemsize
    if sys.platform == "linux" and nbytes >= _THP_MIN_BYTES and torch.cuda.is_available():
        mapping: mmap.mmap | None = None
        registered_ptr: int | None = None
        owner: np.ndarray | None = None
        raw_u8: torch.Tensor | None = None
        try:
            mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            try:
                mapping.madvise(mmap.MADV_HUGEPAGE)
            except OSError:
                pass
            owner = np.frombuffer(mapping, dtype=np.uint8)
            # Prefault pages before CUDA pins them so the kernel backs them with 2 MiB THP pages.
            owner[:: mmap.PAGESIZE] = 0
            raw_u8 = torch.from_numpy(owner)
            ptr = int(raw_u8.data_ptr())
            if expected_device is not None:
                dev = torch.device(expected_device)
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        err = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
                else:
                    err = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
            else:
                err = torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
            if int(err) == 0:
                registered_ptr = ptr
                if raw_u8.is_pinned():
                    global _THP_ACTIVE_COUNT
                    _THP_ACTIVE_COUNT += 1
                    # Do not call mapping.close() inside the finalizer: weakref callbacks on
                    # `owner` run before np.ndarray's tp_dealloc releases its buffer view on
                    # `mapping`. Once unregistered, dropping `mapping` lets mmap_dealloc munmap
                    # cleanly right after `owner` finishes deallocation.
                    finalizer = weakref.finalize(owner, _unregister_thp_mapping, mapping, ptr)
                    finalizer.atexit = False  # type: ignore[misc]
                    out_t = raw_u8.view(dtype).reshape(shape)
                    out_t._ora_uva_thp = True  # type: ignore[attr-defined]
                    return out_t
                logger.warning(
                    "ora-vllm: CUDA did not recognize THP host registration (%.1f MiB); "
                    "falling back to pin_memory=True",
                    nbytes / (1024 * 1024),
                )
            else:
                _clear_cuda_last_error()
                logger.warning(
                    "ora-vllm: cudaHostRegister failed (%s) for %.1f MiB; falling back to pin_memory=True",
                    err,
                    nbytes / (1024 * 1024),
                )
        except Exception as exc:  # noqa: BLE001
            _clear_cuda_last_error()
            logger.warning(
                "ora-vllm: THP pinned host allocation failed (%s); falling back to pin_memory=True",
                exc,
            )
        # Drop NumPy / PyTorch buffer exports BEFORE closing the mmap so BufferError never leaks it.
        raw_u8 = None
        owner = None
        if registered_ptr is not None and mapping is not None:
            _unregister_thp_mapping(mapping, registered_ptr, close_now=True)
        elif mapping is not None:
            try:
                mapping.close()
            except Exception:
                pass
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)


def is_uva_offloaded(tensor: Any) -> bool:
    return bool(tensor is not None and getattr(tensor, "_vllm_is_uva_offloaded", False))


def uva_unavailable_reason() -> str | None:
    import vllm.envs as vllm_envs
    import vllm.model_executor.offloader.base as vllm_offload_base
    import vllm.utils.platform_utils as vllm_platform_utils

    if vllm_envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA:
        return "disabled via VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1"
    if vllm_envs.VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY:
        return "pinned host memory disabled via VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1"
    if not vllm_platform_utils.is_uva_available():
        return "UVA is not available on this platform"
    if not vllm_offload_base.should_pin_memory():
        return "pinned host memory is unavailable on this platform"
    return None


def uva_available() -> bool:
    return uva_unavailable_reason() is None


def _map_pinned_cpu_view(
    cpu_t: torch.Tensor,
    *,
    expected_device: torch.device | str,
    align_bytes: int = 16,
) -> torch.Tensor:
    import vllm.utils.torch_utils as vllm_torch_utils

    if cpu_t.device.type != "cpu" or not cpu_t.is_pinned():
        raise ValueError(
            f"map_pinned_cpu_to_uva requires a pinned CPU tensor, "
            f"got device={cpu_t.device} pinned={cpu_t.is_pinned()}"
        )
    if cpu_t.numel() == 0 or not cpu_t.is_contiguous():
        raise ValueError("map_pinned_cpu_to_uva requires a non-empty contiguous tensor")
    reason = uva_unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"pinned host UVA unavailable ({reason})")

    target_dev = torch.device(expected_device)
    if target_dev.type != "cuda":
        raise ValueError(f"expected_device must be CUDA, got {target_dev}")
    if target_dev.index is None:
        target_dev = torch.device("cuda", torch.cuda.current_device())
    with torch.cuda.device(target_dev):
        uva_t = vllm_torch_utils.get_accelerator_view_from_cpu_tensor(cpu_t)
    if (
        uva_t.device != target_dev
        or uva_t.dtype != cpu_t.dtype
        or tuple(uva_t.shape) != tuple(cpu_t.shape)
        or not uva_t.is_contiguous()
    ):
        raise RuntimeError(f"UVA view mismatch: got {uva_t.device} {uva_t.dtype} {tuple(uva_t.shape)}")
    if align_bytes > 1 and (uva_t.data_ptr() % align_bytes) != 0:
        raise RuntimeError(f"UVA view pointer {hex(uva_t.data_ptr())} not {align_bytes}B aligned")
    return uva_t


def map_pinned_cpu_to_uva(
    cpu_t: torch.Tensor,
    *,
    expected_device: torch.device | str,
    align_bytes: int = 16,
) -> torch.Tensor:
    uva_t = _map_pinned_cpu_view(cpu_t, expected_device=expected_device, align_bytes=align_bytes)
    uva_t._ora_uva_cpu_backing = cpu_t
    uva_t._vllm_is_uva_offloaded = True
    uva_t._ora_uva_thp = bool(getattr(cpu_t, "_ora_uva_thp", False))  # type: ignore[attr-defined]
    return uva_t


def pin_tensor_to_uva(
    tensor: torch.Tensor,
    *,
    align_bytes: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not tensor.is_cuda or tensor.numel() == 0 or not tensor.is_contiguous():
        raise ValueError("pin_tensor_to_uva requires a non-empty contiguous CUDA tensor")
    reason = uva_unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"pinned host UVA unavailable ({reason})")
    cpu_t = _allocate_pinned_cpu_empty(
        tuple(tensor.shape), tensor.dtype, expected_device=tensor.device
    )
    cpu_t.copy_(tensor)
    uva_t = _map_pinned_cpu_view(cpu_t, expected_device=tensor.device, align_bytes=align_bytes)
    return uva_t, cpu_t


def allocate_pinned_uva_empty(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    expected_device: torch.device | str,
    align_bytes: int = 16,
) -> torch.Tensor:
    """Allocate a pinned host tensor and return its CUDA UVA view without touching GPU VRAM."""
    cpu_t = _allocate_pinned_cpu_empty(shape, dtype, expected_device=expected_device)
    return map_pinned_cpu_to_uva(cpu_t, expected_device=expected_device, align_bytes=align_bytes)


def _slice_tensor_to_device(
    tensor: torch.Tensor, e0: int, e1: int, dev: torch.device, num_experts: int
) -> torch.Tensor:
    """Extract expert slice ``[e0:e1]`` onto ``dev`` (preserving 1D shared scale vectors)."""
    src = getattr(tensor, "_ora_uva_cpu_backing", None)
    if src is None:
        src = tensor
    if src.ndim >= 2 and int(src.shape[0]) == num_experts:
        return src[e0:e1].contiguous().to(dev, non_blocking=False)
    return src.contiguous().to(dev, non_blocking=False)


@dataclasses.dataclass(frozen=True)
class PackedMoeWire:
    """Result of bounded-chunk MoE exact-wire packing (all-GPU, all-UVA, or split GPU+UVA)."""

    wire: torch.Tensor
    wire_uva: torch.Tensor | None = None
    gpu_experts: tuple[int, ...] | None = None
    dscale: torch.Tensor | None = None
    su: torch.Tensor | None = None
    sv: torch.Tensor | None = None


def _clamp_pack_step_to_free_vram(
    dev: torch.device,
    step: int,
    est_expert_bytes: int,
    *,
    explicit_chunk: bool,
) -> int:
    """Ensure chunked packing transient scratch (raw + packed + conversion) fits in live free VRAM."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return step
    per_e_transient = max(1, 3 * int(est_expert_bytes))
    free_now, _ = torch.cuda.mem_get_info(dev)
    if free_now < per_e_transient:
        torch.cuda.empty_cache()
        free_now, _ = torch.cuda.mem_get_info(dev)
    if free_now < per_e_transient:
        raise RuntimeError(
            f"Insufficient free VRAM ({free_now / (1024**2):.1f} MiB) to pack even 1 expert "
            f"(needs ~{per_e_transient / (1024**2):.1f} MiB transient scratch)"
        )
    if explicit_chunk:
        return step
    return max(1, min(step, int(free_now // per_e_transient)))


def pack_moe_exact_wire_chunked(
    *,
    family: str,
    schema: Any,
    raw_tensors: Mapping[str, torch.Tensor],
    shape_n: int,
    shape_k: int,
    device: torch.device | str,
    gpu_experts: tuple[int, ...] | None = None,
    chunk_experts: int | None = None,
    max_chunk_bytes: int = _PACK_CHUNK_TARGET_BYTES,
) -> PackedMoeWire:
    """Pack a GGUF or EXL3 MoE expert stack in byte-bounded chunks into GPU VRAM, THP UVA, or split.

    ``gpu_experts``:
      - ``None`` (or all ``num_experts``): all experts in GPU VRAM (``wire_uva=None, gpu_experts=None``).
      - ``()``: all experts in THP pinned host UVA (``wire_uva=None, gpu_experts=None``; ``wire`` is UVA).
      - Partial non-empty tuple: compact GPU ``wire`` + compact THP ``wire_uva`` + sorted ``gpu_experts``
        tuple. Aux scales (``dscale``/``su``/``sv``) remain in GPU VRAM.
    """
    from ora_vllm.kernels.formats.exl3 import pack_moe_exl3_exact_wire_from_checkpoint
    from ora_vllm.kernels.formats.gguf.exact_wire import (
        CHUNK_K,
        ROWS,
        get_exact_wire_spec,
        pack_moe_exact_wire_from_checkpoint,
    )

    dev = torch.device(device)
    raw_w = raw_tensors["weight"]
    num_experts = int(raw_w.shape[0])
    est_expert_bytes = max(1, int(math.prod(raw_w.shape[1:]) * raw_w.element_size()))
    if chunk_experts is not None:
        step = max(1, min(int(chunk_experts), num_experts))
    else:
        step = max(1, min(num_experts, int(max_chunk_bytes) // est_expert_bytes))

    if gpu_experts is None or len(gpu_experts) >= num_experts:
        mode = "all_gpu"
        gpu_slot: dict[int, int] = {}
        uva_slot: dict[int, int] = {}
        n_gpu, n_uva = num_experts, 0
    elif len(gpu_experts) == 0:
        mode = "all_uva"
        reason = uva_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"pinned host UVA unavailable ({reason})")
        gpu_slot, uva_slot = {}, {}
        n_gpu, n_uva = 0, num_experts
    else:
        mode = "split"
        reason = uva_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"pinned host UVA unavailable ({reason})")
        gpu_sorted = tuple(sorted(set(int(e) for e in gpu_experts)))
        gpu_set = set(gpu_sorted)
        gpu_experts = gpu_sorted
        n_gpu = len(gpu_sorted)
        n_uva = num_experts - n_gpu
        gpu_slot = {e: i for i, e in enumerate(gpu_sorted)}
        uva_slot = {e: i for i, e in enumerate(e for e in range(num_experts) if e not in gpu_set)}

    def _scatter_chunk(
        w_c: torch.Tensor, e0: int, e1: int, gpu_w: torch.Tensor | None, cpu_w: torch.Tensor | None
    ) -> None:
        if mode == "all_gpu":
            assert gpu_w is not None
            gpu_w[e0:e1].copy_(w_c)
        elif mode == "all_uva":
            assert cpu_w is not None
            cpu_w[e0:e1].copy_(w_c)
        else:
            assert gpu_w is not None and cpu_w is not None
            g_src, g_dst, u_src, u_dst = [], [], [], []
            for loc, e in enumerate(range(e0, e1)):
                if e in gpu_slot:
                    g_src.append(loc)
                    g_dst.append(gpu_slot[e])
                else:
                    u_src.append(loc)
                    u_dst.append(uva_slot[e])
            if g_src:
                src_idx = torch.tensor(g_src, dtype=torch.long, device=dev)
                dst_idx = torch.tensor(g_dst, dtype=torch.long, device=dev)
                gpu_w.index_copy_(0, dst_idx, w_c.index_select(0, src_idx))
            if u_src:
                # Copy contiguous runs directly into pinned host destination without an intermediate pageable copy.
                for loc, dst_e in zip(u_src, u_dst, strict=True):
                    cpu_w[dst_e].copy_(w_c[loc], non_blocking=False)

    if family == "gguf":
        sp = get_exact_wire_spec(schema.block_format)
        tail = (shape_n // ROWS, shape_k // CHUNK_K, sp.words * ROWS)
        gpu_wire = torch.empty((n_gpu, *tail), dtype=torch.int32, device=dev) if n_gpu > 0 else None
        cpu_wire = (
            _allocate_pinned_cpu_empty((n_uva, *tail), torch.int32, expected_device=dev)
            if n_uva > 0
            else None
        )
        dscale = (
            torch.empty(
                (num_experts, shape_n // ROWS, shape_k // CHUNK_K, ROWS),
                dtype=torch.float16,
                device=dev,
            )
            if sp.has_dscale
            else None
        )
        eff_step = _clamp_pack_step_to_free_vram(
            dev, step, est_expert_bytes, explicit_chunk=(chunk_experts is not None)
        )
        for e0 in range(0, num_experts, eff_step):
            e1 = min(num_experts, e0 + eff_step)
            sub = {tn: _slice_tensor_to_device(t, e0, e1, dev, num_experts) for tn, t in raw_tensors.items()}
            w_c, ds_c = pack_moe_exact_wire_from_checkpoint(schema, sub, shape_n, shape_k)
            _scatter_chunk(w_c, e0, e1, gpu_wire, cpu_wire)
            if dscale is not None and ds_c is not None:
                dscale[e0:e1].copy_(ds_c)
            del w_c, ds_c, sub
        if mode == "all_gpu":
            assert gpu_wire is not None
            return PackedMoeWire(wire=gpu_wire, dscale=dscale)
        assert cpu_wire is not None
        wire_uva = map_pinned_cpu_to_uva(cpu_wire, expected_device=dev, align_bytes=16)
        if mode == "all_uva":
            return PackedMoeWire(wire=wire_uva, dscale=dscale)
        assert gpu_wire is not None and gpu_experts is not None
        return PackedMoeWire(wire=gpu_wire, wire_uva=wire_uva, gpu_experts=gpu_experts, dscale=dscale)

    if family == "exl3":
        from ora_vllm.kernels.formats.exl3 import resolve_checkpoint_exl3_exact_wire_spec

        ex_sp = resolve_checkpoint_exl3_exact_wire_spec(schema)
        ex_tail = (shape_n // ROWS, shape_k // CHUNK_K, ex_sp.words * ROWS) if ex_sp is not None else None
        gpu_wire = (
            torch.empty((n_gpu, *ex_tail), dtype=torch.int32, device=dev)
            if (n_gpu > 0 and ex_tail is not None)
            else None
        )
        cpu_wire = (
            _allocate_pinned_cpu_empty((n_uva, *ex_tail), torch.int32, expected_device=dev)
            if (n_uva > 0 and ex_tail is not None)
            else None
        )
        su_all = None
        sv_all = None
        eff_step = _clamp_pack_step_to_free_vram(
            dev, step, est_expert_bytes, explicit_chunk=(chunk_experts is not None)
        )
        for e0 in range(0, num_experts, eff_step):
            e1 = min(num_experts, e0 + eff_step)
            sub = {tn: _slice_tensor_to_device(t, e0, e1, dev, num_experts) for tn, t in raw_tensors.items()}
            w_c, su_c, sv_c = pack_moe_exl3_exact_wire_from_checkpoint(
                schema, sub, shape_n, shape_k, validate_unit_scale=True
            )
            if gpu_wire is None and n_gpu > 0:
                gpu_wire = torch.empty((n_gpu, *w_c.shape[1:]), dtype=w_c.dtype, device=dev)
            if cpu_wire is None and n_uva > 0:
                cpu_wire = _allocate_pinned_cpu_empty(
                    (n_uva, *w_c.shape[1:]), w_c.dtype, expected_device=dev
                )
            _scatter_chunk(w_c, e0, e1, gpu_wire, cpu_wire)
            if su_c is not None:
                if su_c.ndim == 1:
                    if su_all is None:
                        su_all = su_c.clone()
                else:
                    if su_all is None:
                        su_all = torch.empty((num_experts, *su_c.shape[1:]), dtype=su_c.dtype, device=dev)
                    su_all[e0:e1].copy_(su_c)
            if sv_c is not None:
                if sv_all is None:
                    sv_all = torch.empty((num_experts, *sv_c.shape[1:]), dtype=sv_c.dtype, device=dev)
                sv_all[e0:e1].copy_(sv_c)
            del w_c, su_c, sv_c, sub
        if mode == "all_gpu":
            assert gpu_wire is not None
            return PackedMoeWire(wire=gpu_wire, su=su_all, sv=sv_all)
        assert cpu_wire is not None
        wire_uva = map_pinned_cpu_to_uva(cpu_wire, expected_device=dev, align_bytes=16)
        if mode == "all_uva":
            return PackedMoeWire(wire=wire_uva, su=su_all, sv=sv_all)
        assert gpu_wire is not None and gpu_experts is not None
        return PackedMoeWire(wire=gpu_wire, wire_uva=wire_uva, gpu_experts=gpu_experts, su=su_all, sv=sv_all)

    raise ValueError(f"Unsupported MoE family {family!r} for chunked packing")


def pack_moe_exact_wire_chunked_uva(
    *,
    family: str,
    schema: Any,
    raw_tensors: Mapping[str, torch.Tensor],
    shape_n: int,
    shape_k: int,
    device: torch.device | str,
    chunk_experts: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pack a GGUF or EXL3 MoE expert stack directly into pinned host RAM (UVA) in bounded chunks."""
    res = pack_moe_exact_wire_chunked(
        family=family,
        schema=schema,
        raw_tensors=raw_tensors,
        shape_n=shape_n,
        shape_k=shape_k,
        device=device,
        gpu_experts=(),
        chunk_experts=chunk_experts,
    )
    return res.wire, res.dscale, res.su, res.sv


def pin_buffer_to_uva(tensor: torch.Tensor, *, align_bytes: int = 16) -> torch.Tensor:
    uva_t, cpu_t = pin_tensor_to_uva(tensor, align_bytes=align_bytes)
    uva_t._ora_uva_cpu_backing = cpu_t
    uva_t._vllm_is_uva_offloaded = True
    return uva_t


def effective_load_device(fallback_device: torch.device | str | None) -> torch.device | None:
    from vllm.config import get_current_vllm_config_or_none

    vcfg = get_current_vllm_config_or_none()
    load_dev = getattr(getattr(vcfg, "load_config", None), "device", None)
    if load_dev is not None:
        return torch.device(load_dev)
    return None if fallback_device is None else torch.device(fallback_device)


def contributing_moe_wire_keys(
    weight_schema: Any,
    raw_params: dict[str, torch.nn.Parameter],
    family: str,
) -> tuple[str, ...]:
    if family == "exl3" or isinstance(weight_schema, ModeloptBlockQuantWeightSchema):
        return ("weight",) if "weight" in raw_params else ()
    return tuple(k for k in ("weight", "weight_scale", "zero_point") if k in raw_params)


def resolve_moe_wire_offload(
    raw_params: dict[str, torch.nn.Parameter],
    contributing_keys: tuple[str, ...],
    *,
    label: str,
    expected_device: torch.device | str | None = None,
) -> bool:
    load_dev = effective_load_device(expected_device)
    expect_cuda = (load_dev is not None and load_dev.type == "cuda") or any(
        p.is_cuda for p in raw_params.values()
    )
    if expect_cuda:
        for name, param in raw_params.items():
            if param.device.type == "cpu" and not getattr(param, "_ora_cpu_staged", False):
                raise RuntimeError(
                    f"{label}: raw MoE parameter {name!r} is on CPU; exact_wire MoE CPU "
                    "offloading requires UVA"
                )
    offloaded = [k for k in contributing_keys if is_uva_offloaded(raw_params[k])]
    if switches.on("ORA_MOE_OFFLOAD"):
        reason = uva_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"{label}: ORA_MOE_OFFLOAD=1 requires UVA ({reason})")
        return True
    if not offloaded:
        return False
    if len(offloaded) == len(contributing_keys):
        reason = uva_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"{label}: pinned host UVA unavailable ({reason})")
        return True
    logger.warning(
        "ora-vllm: %s: partial UVA selection (%s); keeping packed wire on GPU",
        label,
        offloaded,
    )
    return False


def uva_wire_summary(module: torch.nn.Module) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    for buf in module.buffers():
        if buf is not None and is_uva_offloaded(buf):
            count += 1
            total_bytes += buf.numel() * buf.element_size()
    return count, total_bytes
