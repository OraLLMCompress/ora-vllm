"""Standalone wire-native Q8_0 decode GEMV kernel (M <= 8).

Consumes the resident wire tensors produced by unmodified upstream
``humming-kernels==0.1.19`` ``HummingMethod.transform_humming_layer`` without
storing a second weight copy.
"""

from __future__ import annotations

import ctypes
import dataclasses
import functools
from pathlib import Path
from typing import ClassVar

import torch

from ora_vllm.kernels.arch import Arch
from ora_vllm.kernels.jit import KernelRuntime, launch_kernel
from ora_vllm.kernels.ops.workspace import SplitKWorkspace

_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc" / "decode_gemv_q8"
Q8_GEMV_MAX_M = 8
Q8_GEMV_MIN_CARVEOUT_CTAS = 4


def q8_gemv_rows(shape_m: int) -> int:
    """Activation rows per CTA: all ``M`` rows up to 8 (weights read once), else 1."""
    return int(shape_m) if 1 <= shape_m <= Q8_GEMV_MAX_M else 1


_STATIC_SMEM_LIMIT_BYTES = 48 * 1024 - 64  # CUDA static shared-memory ceiling per block


def q8_gemv_static_smem_bytes(shape_k: int, split_k: int, k_rows: int) -> int:
    """Exact static shared-memory footprint of ``decode_gemv_q8`` in bytes."""
    chunk_slabs = (shape_k // 16) // split_k
    row_words = chunk_slabs * 4
    chunk_groups = chunk_slabs // 2
    return int(k_rows) * (row_words * 4 + chunk_groups * 4) + 16


@functools.lru_cache(maxsize=256)
def choose_q8_gemv_plan(
    shape_n: int, shape_k: int, rows: int, sm_version: int, num_sms: int
) -> tuple[int, int, int] | None:
    """Return ``(split_k, min_blocks, k_rows)`` for ``DecodeGemvQ8Kernel``, or ``None`` if no
    specialization fits within the 48 KiB static shared-memory limit."""
    if shape_n <= 0 or shape_n % 64 != 0 or shape_k <= 0 or shape_k % 64 != 0:
        return None
    k_rows = q8_gemv_rows(rows)
    tiles_n = shape_n // 64
    tiles_m = rows // k_rows
    base_ctas = tiles_n * tiles_m
    # Kernel requires kShapeK % (64 * kSplitK) == 0 (kChunkSlabs % 4 == 0, slab = 16).
    max_split = min(16, max(1, shape_k // 64))
    legal_splits = [
        sk
        for sk in range(1, max_split + 1)
        if shape_k % (64 * sk) == 0
        and q8_gemv_static_smem_bytes(shape_k, sk, k_rows) <= _STATIC_SMEM_LIMIT_BYTES
    ]
    if not legal_splits:
        return None
    # Prefer the smallest power-of-two legal split that fills at least 2 waves (up to 8),
    # or the smallest legal split that satisfies the static SMEM ceiling.
    pow2_splits = [sk for sk in legal_splits if (sk & (sk - 1)) == 0 and sk <= 8]
    pool = pow2_splits if pow2_splits else legal_splits
    split_k = pool[0]
    for sk in pool:
        split_k = sk
        if base_ctas * sk >= num_sms * 2:
            break
    min_blocks = 2 if sm_version >= 89 else 1
    return split_k, min_blocks, k_rows


@dataclasses.dataclass(kw_only=True)
class DecodeGemvQ8Kernel(KernelRuntime):
    """NVRTC-compiled Q8_0 wire-native decode GEMV (M <= 8)."""

    name: ClassVar[str] = "decode_gemv_q8"
    shape_k: int
    split_k: int
    min_blocks: int
    k_rows: int
    disable_fast_math: bool = False

    def init_kernel(self) -> None:
        hdr = (_CSRC_DIR / "decode_gemv_q8.cuh").resolve().as_posix()
        self.code = f'#include "{hdr}"\nextern "C" __constant__ uint32_t NUM_THREADS = 256;\n'
        self.kernel_expr = (
            f"decode_gemv_q8<{int(self.shape_k)}u, {int(self.split_k)}u, "
            f"{int(self.min_blocks)}u, {int(self.k_rows)}u>"
        )
        self.prepare()

    def _ready_function(self, device_index: int, carveout_percent: int | None):
        if carveout_percent is None:
            return self.load_cubin()
        return self._ready_smem_function(
            int(device_index),
            dynamic_smem=0,
            ctas_per_sm=int(self.min_blocks),
            carveout_percent=int(carveout_percent),
            min_carveout_ctas=Q8_GEMV_MIN_CARVEOUT_CTAS,
        )

    def run(
        self,
        x: torch.Tensor,
        b: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        *,
        slot: int = 0,
        carveout_percent: int | None = None,
    ) -> None:
        rows = int(x.shape[0])
        shape_n = int(out.shape[1])
        if rows % self.k_rows != 0:
            raise ValueError(f"decode_gemv_q8: rows={rows} not divisible by k_rows={self.k_rows}")
        if shape_n % 64 != 0:
            raise ValueError(f"decode_gemv_q8: shape_n={shape_n} must be a multiple of 64")
        if scales.dtype != torch.bfloat16:
            raise ValueError(f"decode_gemv_q8 requires bf16 group scales, got {scales.dtype}")
        if not x.is_contiguous():
            x = x.contiguous()
        dst = out if out.is_contiguous() else torch.empty((rows, shape_n), dtype=out.dtype, device=out.device)
        dev_idx = int(x.device.index or 0)
        if self.split_k > 1:
            partials, counters = SplitKWorkspace.get(dev_idx, self.split_k, shape_n, rows=rows, slot=slot)
            partials_ptr = ctypes.c_void_p(partials.data_ptr())
            counters_ptr = ctypes.c_void_p(counters.data_ptr())
        else:
            partials_ptr = ctypes.c_void_p(0)
            counters_ptr = ctypes.c_void_p(0)

        with torch.cuda.device(dev_idx):
            func = self._ready_function(dev_idx, carveout_percent)
            grid = (shape_n // 64, self.split_k, rows // self.k_rows)
            args = (
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(b.data_ptr()),
                ctypes.c_void_p(scales.data_ptr()),
                partials_ptr,
                counters_ptr,
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_uint32(shape_n),
            )
            launch_kernel(func, args, grid=grid, block=(256, 1, 1), shared_bytes=0, pdl=False, device_index=dev_idx)
        if dst is not out:
            out.copy_(dst)


@functools.lru_cache(maxsize=128)
def _cached_q8_kernel(
    shape_k: int, split_k: int, min_blocks: int, k_rows: int, device_index: int
) -> DecodeGemvQ8Kernel:
    with torch.cuda.device(device_index):
        return DecodeGemvQ8Kernel(
            shape_k=shape_k,
            split_k=split_k,
            min_blocks=min_blocks,
            k_rows=k_rows,
        )


def run_decode_gemv_q8(
    x: torch.Tensor,
    b: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    slot: int = 0,
    carveout_percent: int | None = None,
    shape_n: int | None = None,
) -> torch.Tensor:
    """Dispatch Q8_0 wire-native decode GEMV for ``1 <= M <= 8``."""
    rows, shape_k = int(x.shape[0]), int(x.shape[1])
    if out is None:
        if shape_n is None:
            shape_n = int(scales.shape[1])
        out = torch.empty((rows, int(shape_n)), dtype=torch.bfloat16, device=x.device)
    else:
        shape_n = int(out.shape[1])
    dev_idx = int(x.device.index or 0)
    arch = Arch.of(dev_idx)
    if carveout_percent is None:
        carveout_percent = arch.ora_policy.q8_decode_gemv_carveout_percent
    plan = choose_q8_gemv_plan(shape_n, shape_k, rows, arch.sm_version, arch.num_sms)
    if plan is None:
        raise ValueError(
            f"decode_gemv_q8: no legal specialization for M={rows}, N={shape_n}, K={shape_k} "
            "fits within 48 KiB static shared memory"
        )
    split_k, min_blocks, k_rows = plan
    k = _cached_q8_kernel(shape_k, split_k, min_blocks, k_rows, dev_idx)
    k.run(x, b, scales, out, slot=slot, carveout_percent=carveout_percent)
    return out
