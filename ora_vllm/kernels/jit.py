# SPDX-License-Identifier: Apache-2.0
# Derived in part from vllm-project/humming (Apache-2.0) humming/jit/runtime.py.
# Modified by Ora Computing (2026) to add transitive .cuh SHA-256 invalidation,
# safe CUresult checks, dynamic SMEM opt-in, L1/SMEM carveout, and PDL launch.

"""Standalone CUDA NVRTC compilation and launch runtime for ``ora_vllm.kernels``.

Reuses unmodified upstream ``humming-kernels``'s prebuilt NVRTC compiler
binary and cubin cache while guaranteeing:
1. Transitive SHA-256 hashing of ``ora_vllm/kernels/csrc/**/*.cuh`` injected into
   the generated CUDA source so header edits always invalidate cached cubins.
2. Safe ``CUresult`` checks (never ``assert``), dynamic SMEM opt-in, L1/SMEM
   carveout configuration, cached ``CUlaunchAttribute`` (cluster + PDL), and
   parallel multi-kernel compilation.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import dataclasses
import functools
import hashlib
import os
import re
import threading
from pathlib import Path
from typing import Any

import cuda.bindings.driver as cbd
import torch
from humming import dtypes
from humming.device import DeviceInfo, current_device, get_device_index
from humming.jit.compiler import NVRTCCompiler
from humming.jit.runtime import KernelRuntime as _UpstreamKernelRuntime
from humming.utils.cpu import get_parallel_build_workers
from humming.utils.cubin import get_cubin_kernel_names

from ora_vllm.kernels.arch import Arch

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_FILE_HASH_LOCK = threading.Lock()
_FILE_HASH_CACHE: dict[str, tuple[int, int, str]] = {}


def _check_cu(result: Any, context: str) -> None:
    status = result[0] if isinstance(result, tuple) else result
    if status != 0:
        raise RuntimeError(f"{context} failed: {status!r}")


def _file_sha256(path: Path) -> str:
    key = str(path)
    st = os.stat(key)
    with _FILE_HASH_LOCK:
        cached = _FILE_HASH_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with _FILE_HASH_LOCK:
        _FILE_HASH_CACHE[key] = (st.st_mtime_ns, st.st_size, digest)
    return digest


def transitive_header_digest(source: str) -> str:
    """Compute a deterministic SHA-256 digest of all quoted ``#include`` files reachable from ``source``."""
    visited: set[Path] = set()
    entries: list[tuple[str, str]] = []

    def _walk(text: str, base_dir: Path | None) -> None:
        for match in _INCLUDE_RE.finditer(text):
            raw = match.group(1)
            cand = Path(raw)
            if not cand.is_absolute():
                if base_dir is None:
                    continue
                cand = (base_dir / raw).resolve()
            else:
                cand = cand.resolve()
            if cand in visited or not cand.is_file():
                continue
            visited.add(cand)
            entries.append((cand.as_posix(), _file_sha256(cand)))
            _walk(cand.read_text(encoding="utf-8", errors="replace"), cand.parent)

    _walk(source, None)
    if not entries:
        return "none"
    h = hashlib.sha256()
    for p_str, digest in sorted(entries):
        h.update(p_str.encode("utf-8"))
        h.update(b"\0")
        h.update(digest.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


@functools.lru_cache(maxsize=None)
def _launch_attrs(cluster: tuple[int, int, int] | None, pdl: bool) -> tuple[Any, ...]:
    attrs = []
    if cluster is not None:
        attr = cbd.CUlaunchAttribute()
        attr.id = cbd.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        dim = attr.value.clusterDim
        dim.x, dim.y, dim.z = (int(c) for c in cluster)
        attrs.append(attr)
    if pdl:
        attr = cbd.CUlaunchAttribute()
        attr.id = cbd.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        attrs.append(attr)
    return tuple(attrs)


def launch_kernel(
    kernel: Any,
    args: tuple[Any, ...] | list[Any],
    *,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    shared_bytes: int = 0,
    pdl: bool = False,
    cluster: tuple[int, int, int] | None = None,
    device_index: int | None = None,
) -> None:
    """Launch a CUDA driver ``CUfunction`` using ``cuLaunchKernelEx``."""
    gx, gy, gz = (int(v) for v in grid)
    bx, by, bz = (int(v) for v in block)
    if gx <= 0 or gy <= 0 or gz <= 0:
        raise ValueError(f"grid dims must be positive, got {grid}")
    if bx <= 0 or by <= 0 or bz <= 0:
        raise ValueError(f"block dims must be positive, got {block}")
    if shared_bytes < 0:
        raise ValueError(f"shared_bytes must be non-negative, got {shared_bytes}")

    dev = torch.cuda.current_device() if device_index is None else int(device_index)
    stream_ptr = torch._C._cuda_getCurrentRawStream(dev)
    eff_pdl = bool(pdl) and Arch.of(dev).sm_major >= 9

    kernel_params = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
    attrs = _launch_attrs(cluster, eff_pdl)
    if attrs:
        cfg = cbd.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = gx, gy, gz
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = bx, by, bz
        cfg.sharedMemBytes = int(shared_bytes)
        cfg.hStream = cbd.CUstream(stream_ptr)
        cfg.attrs = list(attrs)
        cfg.numAttrs = len(attrs)
        _check_cu(
            cbd.cuLaunchKernelEx(cfg, kernel, ctypes.addressof(kernel_params), 0),
            "cuLaunchKernelEx",
        )
    else:
        _check_cu(
            cbd.cuLaunchKernel(
                kernel, gx, gy, gz, bx, by, bz, int(shared_bytes),
                cbd.CUstream(stream_ptr), ctypes.addressof(kernel_params), 0,
            ),
            "cuLaunchKernel",
        )


def get_stream_k_locks_numel(device: Any = None) -> int:
    """Device-sized Stream-K lock count compatible with upstream ``humming-kernels``."""
    dev_idx = get_device_index(device) if device is not None else get_device_index(None)
    info = DeviceInfo(dev_idx)
    num_sms = int(getattr(info, "sm_count", getattr(info, "num_sms", 128)))
    # Upstream humming allocates 4 CTAs/SM * num_sms, minimum 1024 locks.
    return max(1024, num_sms * 8)


def weight_shape_n(layer_config: Any) -> int:
    """Row count of the B weight tensor expected by unmodified upstream ``humming-kernels``."""
    return int(layer_config.shape_n)


def max_active_blocks_per_sm(func: Any, block_threads: int, dynamic_smem: int) -> int:
    """Query ``cuOccupancyMaxActiveBlocksPerMultiprocessor`` for Stream-K safety clamping."""
    res = cbd.cuOccupancyMaxActiveBlocksPerMultiprocessor(func, int(block_threads), int(dynamic_smem))
    _check_cu(res, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
    return int(res[1])


_EXACT_CARVEOUT_CTX: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "ora_vllm_carveout_percent", default=None
)


@contextlib.contextmanager
def carveout_context(percent: int | None):
    token = _EXACT_CARVEOUT_CTX.set(percent)
    try:
        yield
    finally:
        _EXACT_CARVEOUT_CTX.reset(token)


@dataclasses.dataclass
class KernelRuntime(_UpstreamKernelRuntime):
    """Subclass of upstream ``humming.jit.runtime.KernelRuntime`` adding:
    - Transitive ``ora_vllm/kernels/csrc`` header SHA-256 cache-busting comment.
    - ``request_dynamic_smem`` + ``_ready_smem_function`` with L1/SMEM carveout.
    """

    def _inject_header_digest(self) -> None:
        code = getattr(self, "code", "")
        if code and "// ora_vllm_csrc_sha256:" not in code:
            digest = transitive_header_digest(code)
            self.code = f"// ora_vllm_csrc_sha256: {digest}\n{code}"

    def prepare(self) -> None:
        self._inject_header_digest()
        super().prepare()

    def request_dynamic_smem(
        self,
        func: Any,
        dynamic_smem: int,
        *,
        static_smem: int = 0,
        carveout_percent: int | None = None,
    ) -> None:
        """Configure dynamic shared memory opt-in and optional carveout on ``func`` (cached per ctx)."""
        ctx = self._ensure_cuda_context()
        eff_carve = _EXACT_CARVEOUT_CTX.get() if carveout_percent is None else carveout_percent
        carve_key = -1 if eff_carve is None else int(eff_carve)
        cache = self.__dict__.setdefault("_smem_ready", {})
        cache_key = (int(ctx), int(dynamic_smem), carve_key)
        if cache.get(cache_key):
            return
        if dynamic_smem > 0:
            _check_cu(
                cbd.cuFuncSetAttribute(
                    func,
                    cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    int(dynamic_smem),
                ),
                f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={dynamic_smem}, static={static_smem})",
            )
        if eff_carve is not None:
            _check_cu(
                cbd.cuFuncSetAttribute(
                    func,
                    cbd.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    int(eff_carve),
                ),
                f"cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT={eff_carve})",
            )
        cache[cache_key] = True

    def _ready_smem_function(
        self,
        device_index: int,
        *,
        dynamic_smem: int = 0,
        ctas_per_sm: int = 1,
        static_smem: int = 0,
        carveout_percent: int | None = None,
        min_carveout_ctas: int | None = None,
    ) -> Any:
        del ctas_per_sm, min_carveout_ctas
        with torch.cuda.device(int(device_index)):
            func = self.load_cubin()
            self.request_dynamic_smem(
                func,
                int(dynamic_smem),
                static_smem=int(static_smem),
                carveout_percent=carveout_percent,
            )
            return func


__all__ = [
    "Arch",
    "DeviceInfo",
    "KernelRuntime",
    "NVRTCCompiler",
    "carveout_context",
    "current_device",
    "dtypes",
    "get_cubin_kernel_names",
    "get_device_index",
    "get_parallel_build_workers",
    "get_stream_k_locks_numel",
    "launch_kernel",
    "max_active_blocks_per_sm",
    "transitive_header_digest",
    "weight_shape_n",
]
