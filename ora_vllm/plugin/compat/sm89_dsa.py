"""Isolated SM89-only Triton fallback for DeepGEMM DSA MQA-logits kernels.

On SM89 (Ada Lovelace), stock vLLM gates ``SparseAttnIndexer`` and
``DeepseekV32IndexerMetadataBuilder`` on three DeepGEMM MQA-logits entry points
in ``vllm.utils.deep_gemm``: ``fp8_fp4_mqa_logits``,
``fp8_fp4_paged_mqa_logits``, and ``get_paged_mqa_logits_metadata``. This module provides an SM89-only BF16-MMA
Triton fallback for those three entry points.

Activation runs lazily inside the GPU worker (after CUDA device selection) ONLY
when all of the following hold:
- the active target or speculative draft model declares an active FP8 DSA indexer,
- ``current_platform.is_cuda()`` and the worker's selected CUDA device has
  compute capability ``(8, 9)``,
- ``vllm.utils.deep_gemm.is_deep_gemm_supported()`` is ``False`` (auto-disables
  if upstream adds native SM89 support),
- ``vllm.utils.deep_gemm.mqa_logits_use_mx_scales()`` is ``False``,
- ``vllm.utils.deep_gemm.has_deep_gemm()`` is ``True`` and ``get_num_sms()``
  succeeds,
- the three wrapper signatures (parameter names, kinds, and defaults) and
  ``_impl`` attributes on ``vllm.utils.deep_gemm`` match the verified contract.

On SM90, SM100, SM120, SM121, and non-DSA models, this module is a strict no-op.
"""

from __future__ import annotations

import inspect
import logging
import weakref
from typing import Any

import torch

logger = logging.getLogger("ora_vllm.compat.sm89_dsa")

_NO_DEFAULT = inspect.Parameter.empty
_POS_OR_KW = inspect.Parameter.POSITIONAL_OR_KEYWORD

_EXPECTED_WRAPPER_SPECS: dict[str, tuple[tuple[str, inspect._ParameterKind, Any], ...]] = {
    "fp8_fp4_mqa_logits": (
        ("q", _POS_OR_KW, _NO_DEFAULT),
        ("kv", _POS_OR_KW, _NO_DEFAULT),
        ("weights", _POS_OR_KW, _NO_DEFAULT),
        ("cu_seqlen_ks", _POS_OR_KW, _NO_DEFAULT),
        ("cu_seqlen_ke", _POS_OR_KW, _NO_DEFAULT),
        ("max_seqlen_k", _POS_OR_KW, _NO_DEFAULT),
        ("logits_dtype", _POS_OR_KW, torch.float32),
    ),
    "fp8_fp4_paged_mqa_logits": (
        ("q", _POS_OR_KW, _NO_DEFAULT),
        ("kv_cache", _POS_OR_KW, _NO_DEFAULT),
        ("weights", _POS_OR_KW, _NO_DEFAULT),
        ("context_lens", _POS_OR_KW, _NO_DEFAULT),
        ("block_tables", _POS_OR_KW, _NO_DEFAULT),
        ("schedule_metadata", _POS_OR_KW, _NO_DEFAULT),
        ("max_model_len", _POS_OR_KW, _NO_DEFAULT),
        ("logits_dtype", _POS_OR_KW, torch.float32),
        ("indices", _POS_OR_KW, None),
    ),
    "get_paged_mqa_logits_metadata": (
        ("context_lens", _POS_OR_KW, _NO_DEFAULT),
        ("block_size", _POS_OR_KW, _NO_DEFAULT),
        ("num_sms", _POS_OR_KW, _NO_DEFAULT),
        ("indices", _POS_OR_KW, None),
    ),
}

_REQUIRED_IMPL_ATTRS: tuple[str, ...] = (
    "_fp8_fp4_mqa_logits_impl",
    "_fp8_fp4_paged_mqa_logits_impl",
    "_get_paged_mqa_logits_metadata_impl",
)

_TRITON_KERNELS: tuple[Any, Any] | None = None
_FAILED_INSTALL_DGS: weakref.WeakSet[Any] = weakref.WeakSet()


def _is_failed_dg(dg_mod: Any) -> bool:
    try:
        return dg_mod in _FAILED_INSTALL_DGS
    except TypeError:
        return False


def _mark_failed_dg(dg_mod: Any) -> None:
    try:
        _FAILED_INSTALL_DGS.add(dg_mod)
    except TypeError:
        pass


def _get_triton_kernels():
    """Lazily define and cache the SM89 FP8 E4M3 DSA MQA-logits Triton kernels."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS

    from vllm.triton_utils import tl, triton

    @triton.jit(
        do_not_specialize=(
            "q_s0",
            "k_s0",
            "w_s0",
            "out_s0",
            "num_k",
            "max_seqlen_k",
            "splits",
        )
    )
    def _sm89_fp8_mqa_logits_kernel(
        q_ptr,
        q_s0,
        q_s1,
        q_s2,
        k_ptr,
        k_s0,
        k_s1,
        kscale_ptr,
        kscale_s0,
        w_ptr,
        w_s0,
        w_s1,
        ks_ptr,
        ke_ptr,
        out_ptr,
        out_s0,
        num_k,
        max_seqlen_k,
        splits,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)

        ks = tl.load(ks_ptr + row).to(tl.int64)
        ke = tl.load(ke_ptr + row).to(tl.int64)
        row_len = tl.minimum(tl.maximum(ke - ks, 0), max_seqlen_k)
        if row_len <= 0:
            return

        row_tiles = (row_len + BLOCK_N - 1) // BLOCK_N
        tiles_per_split = (row_tiles + splits - 1) // splits
        t_start = split_id * tiles_per_split
        t_end = tl.minimum(row_tiles, t_start + tiles_per_split)
        if t_start >= t_end:
            return

        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
        h_mask = h_offs < H
        d_mask = d_offs < D

        q_ptrs = q_ptr + row * q_s0 + h_offs[:, None] * q_s1 + d_offs[None, :] * q_s2
        q_bf16 = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0).to(tl.bfloat16)
        w_vec = tl.load(w_ptr + row * w_s0 + h_offs * w_s1, mask=h_mask, other=0.0).to(tl.float32)

        neg_inf = tl.full((BLOCK_N,), float("-inf"), dtype=tl.float32)
        out_row_ptr = out_ptr + row * out_s0

        for tile_idx in range(t_start, t_end):
            c_offs = tile_idx * BLOCK_N + n_offs
            c_mask = c_offs < row_len
            k_idx = ks + c_offs
            k_valid = c_mask & (k_idx >= 0) & (k_idx < num_k)

            k_ptrs = k_ptr + k_idx[:, None] * k_s0 + d_offs[None, :] * k_s1
            k_bf16 = tl.load(
                k_ptrs, mask=k_valid[:, None] & d_mask[None, :], other=0.0
            ).to(tl.bfloat16)
            k_scale = tl.load(kscale_ptr + k_idx * kscale_s0, mask=k_valid, other=0.0).to(
                tl.float32
            )

            dot = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)
            scores = tl.sum(w_vec[:, None] * tl.maximum(dot, 0.0), axis=0) * k_scale
            scores = tl.where(k_valid, scores, neg_inf)
            tl.store(
                out_row_ptr + c_offs,
                scores.to(out_ptr.dtype.element_ty),
                mask=c_mask,
            )

    @triton.jit(
        do_not_specialize=(
            "q_s0",
            "q_s1",
            "page_stride_bytes",
            "num_blocks",
            "w_s0",
            "ctx_s0",
            "bt_s0",
            "max_blocks",
            "out_s0",
            "max_model_len",
            "splits",
        )
    )
    def _sm89_fp8_paged_mqa_logits_kernel(
        q_ptr,
        q_s0,
        q_s1,
        q_s2,
        q_s3,
        kv_fp8_ptr,
        kv_scale_ptr,
        page_stride_bytes,
        num_blocks,
        w_ptr,
        w_s0,
        w_s1,
        ctx_ptr,
        ctx_s0,
        ctx_s1,
        bt_ptr,
        bt_s0,
        bt_s1,
        max_blocks,
        out_ptr,
        out_s0,
        max_model_len,
        splits,
        NEXT_N: tl.constexpr,
        CTX_IS_2D: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1).to(tl.int64)
        b = row // NEXT_N
        j = row % NEXT_N

        if CTX_IS_2D:
            raw_len = tl.load(ctx_ptr + b * ctx_s0 + j * ctx_s1).to(tl.int64)
        else:
            raw_len = tl.load(ctx_ptr + b * ctx_s0).to(tl.int64) - NEXT_N + j + 1
        seq_len = tl.minimum(tl.maximum(raw_len, 0), max_model_len)
        if seq_len <= 0:
            return

        row_tiles = (seq_len + BLOCK_N - 1) // BLOCK_N
        tiles_per_split = (row_tiles + splits - 1) // splits
        t_start = split_id * tiles_per_split
        t_end = tl.minimum(row_tiles, t_start + tiles_per_split)
        if t_start >= t_end:
            return

        h_offs = tl.arange(0, BLOCK_H).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
        h_mask = h_offs < H
        d_mask = d_offs < D

        q_ptrs = (
            q_ptr
            + b * q_s0
            + j * q_s1
            + h_offs[:, None] * q_s2
            + d_offs[None, :] * q_s3
        )
        q_bf16 = tl.load(q_ptrs, mask=h_mask[:, None] & d_mask[None, :], other=0.0).to(tl.bfloat16)
        w_vec = tl.load(w_ptr + row * w_s0 + h_offs * w_s1, mask=h_mask, other=0.0).to(tl.float32)

        neg_inf = tl.full((BLOCK_N,), float("-inf"), dtype=out_ptr.dtype.element_ty)
        out_row_ptr = out_ptr + row * out_s0
        scale_page_off_bytes = BLOCK_N * D

        for page_idx in range(t_start, t_end):
            c_offs = page_idx * BLOCK_N + n_offs
            c_mask = c_offs < seq_len
            in_bt = page_idx < max_blocks
            blk_idx = tl.load(
                bt_ptr + b * bt_s0 + page_idx * bt_s1, mask=in_bt, other=-1
            ).to(tl.int64)
            if (blk_idx >= 0) & (blk_idx < num_blocks):
                page_base = blk_idx * page_stride_bytes
                k_ptrs = kv_fp8_ptr + page_base + n_offs[:, None] * D + d_offs[None, :]
                k_bf16 = tl.load(
                    k_ptrs, mask=c_mask[:, None] & d_mask[None, :], other=0.0
                ).to(tl.bfloat16)
                s_base_f32 = (page_base + scale_page_off_bytes) // 4
                k_scale = tl.load(
                    kv_scale_ptr + s_base_f32 + n_offs, mask=c_mask, other=0.0
                ).to(tl.float32)

                dot = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32)
                scores = tl.sum(w_vec[:, None] * tl.maximum(dot, 0.0), axis=0) * k_scale
                tl.store(
                    out_row_ptr + c_offs,
                    scores.to(out_ptr.dtype.element_ty),
                    mask=c_mask,
                )
            else:
                # Never leave stale logits in live context columns when a page slot is invalid.
                tl.store(out_row_ptr + c_offs, neg_inf, mask=c_mask)

    _TRITON_KERNELS = (_sm89_fp8_mqa_logits_kernel, _sm89_fp8_paged_mqa_logits_kernel)
    return _TRITON_KERNELS


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _check_logits_dtype(logits_dtype: torch.dtype) -> None:
    if logits_dtype not in (torch.float32, torch.bfloat16):
        raise NotImplementedError(
            f"SM89 DSA MQA-logits compat supports float32/bfloat16 logits, got {logits_dtype}"
        )


def sm89_fp8_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute prefill FP8 E4M3 DSA MQA logits on SM89 using BF16-MMA Triton."""
    _check_logits_dtype(logits_dtype)
    if not isinstance(q, tuple) or len(q) != 2:
        raise TypeError("sm89_fp8_mqa_logits expects q=(q_fp8, q_scale)")
    if not isinstance(kv, tuple) or len(kv) != 2:
        raise TypeError("sm89_fp8_mqa_logits expects kv=(k_fp8, k_scale)")
    q_fp8, q_scale = q
    k_fp8, k_scale = kv
    if q_scale is not None:
        raise NotImplementedError(
            "SM89 DSA MQA-logits compat does not support MXFP4/MXFP8 block-scaled Q"
        )
    if q_fp8.dtype != torch.float8_e4m3fn or k_fp8.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"SM89 DSA MQA-logits compat requires float8_e4m3fn Q/K, got {q_fp8.dtype}/{k_fp8.dtype}"
        )
    if k_scale.dtype != torch.float32:
        raise NotImplementedError(
            f"SM89 DSA MQA-logits compat requires float32 k_scale, got {k_scale.dtype}"
        )
    if q_fp8.ndim != 3 or k_fp8.ndim != 2 or k_scale.ndim != 1 or weights.ndim != 2:
        raise ValueError(
            f"Unexpected ranks: q={tuple(q_fp8.shape)}, k={tuple(k_fp8.shape)}, "
            f"k_scale={tuple(k_scale.shape)}, weights={tuple(weights.shape)}"
        )
    m, num_heads, head_dim = (int(q_fp8.shape[0]), int(q_fp8.shape[1]), int(q_fp8.shape[2]))
    num_k = int(k_fp8.shape[0])
    max_seqlen_k = int(max_seqlen_k)
    if int(k_fp8.shape[1]) != head_dim or int(k_scale.shape[0]) != num_k:
        raise ValueError(
            f"K/scale mismatch: k={tuple(k_fp8.shape)}, k_scale={tuple(k_scale.shape)}, head_dim={head_dim}"
        )
    if tuple(weights.shape) != (m, num_heads):
        raise ValueError(f"weights shape {tuple(weights.shape)} != ({m}, {num_heads})")
    if tuple(cu_seqlen_ks.shape) != (m,) or tuple(cu_seqlen_ke.shape) != (m,):
        raise ValueError(
            f"cu_seqlen shapes {tuple(cu_seqlen_ks.shape)}/{tuple(cu_seqlen_ke.shape)} != ({m},)"
        )
    if head_dim <= 0 or head_dim > 256 or num_heads <= 0 or num_heads > 128:
        raise NotImplementedError(
            f"Unsupported SM89 DSA shape H={num_heads}, D={head_dim}"
        )
    if max_seqlen_k < 0:
        raise ValueError(f"max_seqlen_k must be >= 0, got {max_seqlen_k}")
    if not q_fp8.is_cuda:
        raise ValueError("sm89_fp8_mqa_logits requires CUDA tensors")

    out = torch.empty((m, max_seqlen_k), dtype=logits_dtype, device=q_fp8.device)
    if m == 0 or max_seqlen_k == 0:
        return out

    ks_c = cu_seqlen_ks.contiguous()
    ke_c = cu_seqlen_ke.contiguous()
    block_n = 64
    block_h = max(16, _next_pow2(num_heads))
    block_d = max(16, _next_pow2(head_dim))
    max_tiles = (max_seqlen_k + block_n - 1) // block_n
    num_sms = int(torch.cuda.get_device_properties(q_fp8.device).multi_processor_count)
    splits = min(max_tiles, max(1, (num_sms * 4) // max(1, m)))

    prefill_kernel, _ = _get_triton_kernels()
    # Rows on grid X (limit 2^31 - 1) and splits on grid Y (bounded by max_tiles / 4*SMs).
    prefill_kernel[(m, splits)](
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        k_fp8,
        k_fp8.stride(0),
        k_fp8.stride(1),
        k_scale,
        k_scale.stride(0),
        weights,
        weights.stride(0),
        weights.stride(1),
        ks_c,
        ke_c,
        out,
        out.stride(0),
        num_k,
        max_seqlen_k,
        splits,
        H=num_heads,
        D=head_dim,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def sm89_fp8_paged_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor | None],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    logits_dtype: torch.dtype = torch.float32,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute paged decode FP8 E4M3 DSA MQA logits on SM89 using BF16-MMA Triton."""
    del schedule_metadata
    _check_logits_dtype(logits_dtype)
    if indices is not None:
        raise NotImplementedError(
            "SM89 DSA paged MQA-logits compat does not support SM100 varlen indices"
        )
    if not isinstance(q, tuple) or len(q) != 2:
        raise TypeError("sm89_fp8_paged_mqa_logits expects q=(q_fp8, q_scale)")
    q_fp8, q_scale = q
    if q_scale is not None:
        raise NotImplementedError(
            "SM89 DSA paged MQA-logits compat does not support MXFP4/MXFP8 block-scaled Q"
        )
    if q_fp8.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            f"SM89 DSA paged MQA-logits compat requires float8_e4m3fn Q, got {q_fp8.dtype}"
        )
    if q_fp8.ndim != 4 or kv_cache.ndim != 4 or weights.ndim != 2 or block_tables.ndim != 2:
        raise ValueError(
            f"Unexpected ranks: q={tuple(q_fp8.shape)}, kv_cache={tuple(kv_cache.shape)}, "
            f"weights={tuple(weights.shape)}, block_tables={tuple(block_tables.shape)}"
        )

    batch_size, next_n, num_heads, head_dim = (
        int(q_fp8.shape[0]),
        int(q_fp8.shape[1]),
        int(q_fp8.shape[2]),
        int(q_fp8.shape[3]),
    )
    num_rows = batch_size * next_n
    num_blocks, block_size, kv_heads, entry_bytes = (
        int(kv_cache.shape[0]),
        int(kv_cache.shape[1]),
        int(kv_cache.shape[2]),
        int(kv_cache.shape[3]),
    )
    max_model_len = int(max_model_len)
    if kv_cache.element_size() != 1 or kv_heads != 1 or entry_bytes != head_dim + 4:
        raise NotImplementedError(
            f"SM89 DSA paged compat expects planar FP8 kv_cache [num_blocks, block_size, 1, D+4] "
            f"byte tensor, got shape={tuple(kv_cache.shape)} dtype={kv_cache.dtype}"
        )
    if block_size not in (32, 64):
        raise NotImplementedError(
            f"SM89 DSA paged compat supports block_size in (32, 64), got {block_size}"
        )
    if head_dim <= 0 or head_dim > 256 or head_dim % 4 != 0 or num_heads <= 0 or num_heads > 128:
        raise NotImplementedError(
            f"Unsupported SM89 DSA paged shape H={num_heads}, D={head_dim}"
        )
    if tuple(weights.shape) != (num_rows, num_heads):
        raise ValueError(f"weights shape {tuple(weights.shape)} != ({num_rows}, {num_heads})")
    if int(block_tables.shape[0]) < batch_size:
        raise ValueError(
            f"block_tables batch dim {int(block_tables.shape[0])} < batch_size {batch_size}"
        )
    if context_lens.ndim == 2:
        if tuple(context_lens.shape) != (batch_size, next_n):
            raise ValueError(
                f"2D context_lens shape {tuple(context_lens.shape)} != ({batch_size}, {next_n})"
            )
        ctx_is_2d = True
        ctx_s0, ctx_s1 = context_lens.stride(0), context_lens.stride(1)
    elif context_lens.ndim == 1:
        if int(context_lens.shape[0]) != batch_size:
            raise ValueError(
                f"1D context_lens shape {tuple(context_lens.shape)} != ({batch_size},)"
            )
        ctx_is_2d = False
        ctx_s0, ctx_s1 = context_lens.stride(0), 0
    else:
        raise ValueError(f"context_lens must be 1D or 2D, got {tuple(context_lens.shape)}")
    if max_model_len < 0:
        raise ValueError(f"max_model_len must be >= 0, got {max_model_len}")
    if not q_fp8.is_cuda:
        raise ValueError("sm89_fp8_paged_mqa_logits requires CUDA tensors")

    page_stride_bytes = int(kv_cache.stride(0)) * kv_cache.element_size()
    if (
        kv_cache.stride(-1) != 1
        or kv_cache.stride(1) != entry_bytes
        or page_stride_bytes < block_size * entry_bytes
        or page_stride_bytes % 4 != 0
        or kv_cache.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"Unsupported kv_cache strides {tuple(kv_cache.stride())} for planar page layout "
            f"(block_size={block_size}, entry_bytes={entry_bytes})"
        )

    out = torch.empty((num_rows, max_model_len), dtype=logits_dtype, device=q_fp8.device)
    if num_rows == 0 or max_model_len == 0:
        return out

    kv_u8 = kv_cache.view(torch.uint8)
    kv_fp8 = kv_u8.view(torch.float8_e4m3fn)
    kv_scale_f32 = kv_u8.view(torch.float32)

    block_h = max(16, _next_pow2(num_heads))
    block_d = max(16, _next_pow2(head_dim))
    max_tiles = (max_model_len + block_size - 1) // block_size
    num_sms = int(torch.cuda.get_device_properties(q_fp8.device).multi_processor_count)
    splits = min(max_tiles, max(1, (num_sms * 8) // max(1, num_rows)))

    _, paged_kernel = _get_triton_kernels()
    paged_kernel[(num_rows, splits)](
        q_fp8,
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        q_fp8.stride(3),
        kv_fp8,
        kv_scale_f32,
        page_stride_bytes,
        num_blocks,
        weights,
        weights.stride(0),
        weights.stride(1),
        context_lens,
        ctx_s0,
        ctx_s1,
        block_tables,
        block_tables.stride(0),
        block_tables.stride(1),
        int(block_tables.shape[1]),
        out,
        out.stride(0),
        max_model_len,
        splits,
        NEXT_N=next_n,
        CTX_IS_2D=ctx_is_2d,
        H=num_heads,
        D=head_dim,
        BLOCK_H=block_h,
        BLOCK_N=block_size,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def sm89_get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_size: int,
    num_slots: int,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a CUDA-graph-safe zeroed schedule buffer matching DeepGEMM's shape."""
    del block_size
    if indices is not None:
        raise NotImplementedError(
            "SM89 DSA paged metadata compat does not support SM100 varlen indices"
        )
    if int(num_slots) < 0:
        raise ValueError(f"num_slots must be >= 0, got {num_slots}")
    return torch.zeros((int(num_slots) + 1, 2), dtype=torch.int32, device=context_lens.device)


sm89_fp8_mqa_logits._ora_sm89_dsa_compat = True  # type: ignore[attr-defined]
sm89_fp8_paged_mqa_logits._ora_sm89_dsa_compat = True  # type: ignore[attr-defined]
sm89_get_paged_mqa_logits_metadata._ora_sm89_dsa_compat = True  # type: ignore[attr-defined]


_MISTRAL5_DSA_ARCHITECTURES = frozenset(
    f"Mistral5{suffix}" for suffix in ("ForCausalLM", "ForConditionalGeneration", "MTP")
)


def _fallback_has_active_indexer(hf_text: Any) -> bool:
    layer_types = getattr(hf_text, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and not any(
        lt == "full_attention" for lt in layer_types
    ):
        return False
    idx_pat = getattr(hf_text, "index_topk_pattern", None)
    if isinstance(idx_pat, (list, tuple)) and not any(str(m) == "F" for m in idx_pat):
        return False
    idx_share = getattr(hf_text, "index_sharing", None)
    if isinstance(idx_share, (list, tuple)) and not any(str(m) == "full" for m in idx_share):
        return False
    return True


def _model_config_has_active_fp8_dsa_indexer(mc: Any) -> bool:
    """Return True when one Mistral 5 ModelConfig declares an active FP8 DSA MQA indexer."""
    if mc is None:
        return False
    hf_cfg = getattr(mc, "hf_config", None)
    hf_text = getattr(mc, "hf_text_config", None) or hf_cfg
    if hf_text is None:
        return False

    # Scope strictly to architectures that execute `vllm.models.mistral.mistral5.nvidia.indexer`.
    # Give resolved `mc.architecture` precedence, then declared `architectures` lists, and only
    # fall back to `model_type` when no architecture is declared at all.
    resolved_arch = getattr(mc, "architecture", None)
    if isinstance(resolved_arch, str) and resolved_arch.strip():
        if resolved_arch.strip() not in _MISTRAL5_DSA_ARCHITECTURES:
            return False
    else:
        archs = (
            tuple(getattr(mc, "architectures", None) or ())
            or tuple(getattr(hf_cfg, "architectures", None) or ())
            or tuple(getattr(hf_text, "architectures", None) or ())
        )
        if archs:
            if not any(a in _MISTRAL5_DSA_ARCHITECTURES for a in archs):
                return False
        else:
            model_type = str(getattr(hf_text, "model_type", "") or "").lower()
            if model_type not in ("mistral5", "mistral5_mtp"):
                return False

    index_topk = getattr(hf_text, "index_topk", None)
    if index_topk is None or int(index_topk) <= 0:
        return False
    if int(getattr(hf_text, "index_n_heads", 0) or 0) <= 0:
        return False
    if getattr(hf_text, "dsa_fp8_indexer", True) is False:
        return False
    idx_kv_dtype = getattr(hf_text, "index_kv_dtype", None)
    if isinstance(idx_kv_dtype, str) and idx_kv_dtype.strip():
        low_dt = idx_kv_dtype.strip().lower()
        if "fp8" not in low_dt and low_dt != "auto":
            return False

    # When layer specs are declared, confirm at least one layer actually builds an indexer.
    has_layer_spec_fields = (
        getattr(hf_text, "layer_types", None) is not None
        or getattr(hf_text, "hybrid_layer_pattern", None) is not None
    )
    if has_layer_spec_fields:
        try:
            from vllm.models.mistral.common.layer_pattern import get_mistral5_layer_specs
        except ImportError:
            if not _fallback_has_active_indexer(hf_text):
                return False
        else:
            try:
                specs = get_mistral5_layer_specs(hf_text)
            except (AssertionError, AttributeError, TypeError, ValueError):
                if not _fallback_has_active_indexer(hf_text):
                    return False
            else:
                if not any(spec.has_indexer for spec in specs):
                    return False
    return True


def _has_active_fp8_dsa_config(vllm_config: Any) -> bool:
    """Return True when either the target or speculative draft declares an active FP8 DSA indexer."""
    if vllm_config is None:
        return False
    if _model_config_has_active_fp8_dsa_indexer(getattr(vllm_config, "model_config", None)):
        return True
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    draft_mc = getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    return _model_config_has_active_fp8_dsa_indexer(draft_mc)


def _resolve_worker_device_id(vllm_config: Any) -> int:
    """Return the worker's selected CUDA device index without defaulting blindly to device 0."""
    dev_cfg = getattr(vllm_config, "device_config", None)
    dev = getattr(dev_cfg, "device", None) if dev_cfg is not None else None
    if isinstance(dev, torch.device) and dev.type == "cuda" and dev.index is not None:
        return int(dev.index)
    if torch.cuda.is_initialized():
        return int(torch.cuda.current_device())
    return 0


def _validate_deep_gemm_module(dg_mod: Any) -> str | None:
    """Return None if ``dg_mod`` matches the exact verified wrapper and ``_impl`` contract."""
    for helper in (
        "is_deep_gemm_supported",
        "mqa_logits_use_mx_scales",
        "has_deep_gemm",
        "_lazy_init",
        "get_num_sms",
    ):
        if not callable(getattr(dg_mod, helper, None)):
            return f"missing callable {helper}"
    for fn_name, expected_specs in _EXPECTED_WRAPPER_SPECS.items():
        fn = getattr(dg_mod, fn_name, None)
        if not callable(fn):
            return f"missing callable {fn_name}"
        try:
            params = tuple(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError) as exc:
            return f"uninspectable {fn_name}: {exc}"
        got_specs = tuple((p.name, p.kind, p.default) for p in params)
        if got_specs != expected_specs:
            return f"{fn_name} signature drift: got {got_specs!r}, expected {expected_specs!r}"
    for attr in _REQUIRED_IMPL_ATTRS:
        if not hasattr(dg_mod, attr):
            return f"missing module attribute {attr}"
    return None


def should_activate_sm89_dsa_compat(
    vllm_config: Any,
    *,
    platform: Any = None,
    dg_mod: Any = None,
    device_id: int | None = None,
) -> bool:
    """Pure activation predicate: True only for active FP8-DSA target/draft on SM89 without native DeepGEMM."""
    if not _has_active_fp8_dsa_config(vllm_config):
        return False
    if platform is None:
        from vllm.platforms import current_platform

        platform = current_platform
    if not platform.is_cuda():
        return False
    dev_idx = _resolve_worker_device_id(vllm_config) if device_id is None else int(device_id)
    cap = platform.get_device_capability(dev_idx)
    if cap is None or (int(cap[0]), int(cap[1])) != (8, 9):
        return False
    if dg_mod is None:
        import vllm.utils.deep_gemm as dg_mod
    for helper in ("is_deep_gemm_supported", "mqa_logits_use_mx_scales", "has_deep_gemm"):
        if not callable(getattr(dg_mod, helper, None)):
            logger.warning("ora-vllm: SM89 DSA compat skipped (missing callable %s)", helper)
            return False
    # vLLM's is_deep_gemm_supported() and mqa_logits_use_mx_scales() inspect visible device 0.
    # Only treat them as describing this SM89 worker when device 0 is also SM89; on heterogeneous
    # hosts (e.g. {0: SM90, 1: SM89}), device 0's SM90 capability must not suppress device 1's fallback.
    dev0_cap = platform.get_device_capability(0) if dev_idx != 0 else cap
    if dev0_cap is not None and (int(dev0_cap[0]), int(dev0_cap[1])) == (8, 9):
        if dg_mod.is_deep_gemm_supported():
            return False
        if dg_mod.mqa_logits_use_mx_scales():
            return False
    if not dg_mod.has_deep_gemm():
        logger.warning(
            "ora-vllm: SM89 DSA compat skipped because vllm.utils.deep_gemm.has_deep_gemm() "
            "is False (vLLM's SparseAttnIndexer requires the vendored deep_gemm package)"
        )
        return False
    return True


def _install_sm89_dsa_compat(*, dg_mod: Any = None) -> bool:
    """Validate ``vllm.utils.deep_gemm`` and bind the three SM89 MQA-logits ``_impl`` slots.

    Initializes stock DeepGEMM bindings first via ``_lazy_init()`` so unrelated symbols
    are preserved untouched. Returns ``True`` if active after this call, ``False`` if
    skipped due to contract mismatch or unavailable DeepGEMM runtime.
    """
    if dg_mod is None:
        import vllm.utils.deep_gemm as dg_mod

    if _is_failed_dg(dg_mod):
        return False

    err = _validate_deep_gemm_module(dg_mod)
    if err is not None:
        _mark_failed_dg(dg_mod)
        logger.warning("ora-vllm: SM89 DSA compat auto-disabled (%s)", err)
        return False

    cur = tuple(getattr(dg_mod, a) for a in _REQUIRED_IMPL_ATTRS)
    if all(getattr(fn, "_ora_sm89_dsa_compat", False) for fn in cur):
        return True

    # Initialize stock DeepGEMM bindings first so unrelated symbols (e.g. alignment helpers)
    # remain populated and get_num_sms() is verified before mutating the three MQA slots.
    try:
        dg_mod._lazy_init()
        num_sms = int(dg_mod.get_num_sms())
        if num_sms <= 0:
            raise RuntimeError(f"invalid num_sms={num_sms}")
    except Exception as exc:
        _mark_failed_dg(dg_mod)
        logger.warning(
            "ora-vllm: SM89 DSA compat auto-disabled (DeepGEMM runtime check failed: %s)", exc
        )
        return False

    dg_mod._fp8_fp4_mqa_logits_impl = sm89_fp8_mqa_logits
    dg_mod._fp8_fp4_paged_mqa_logits_impl = sm89_fp8_paged_mqa_logits
    dg_mod._get_paged_mqa_logits_metadata_impl = sm89_get_paged_mqa_logits_metadata
    logger.warning(
        "ora-vllm: activated SM89 Triton DSA MQA-logits compatibility shim (num_sms=%d)",
        num_sms,
    )
    return True


def maybe_install_sm89_dsa_compat(
    vllm_config: Any = None,
    *,
    platform: Any = None,
    dg_mod: Any = None,
    device_id: int | None = None,
) -> bool:
    """Install the SM89 DSA compat shim only when ``should_activate_sm89_dsa_compat`` is True."""
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    if not should_activate_sm89_dsa_compat(
        vllm_config, platform=platform, dg_mod=dg_mod, device_id=device_id
    ):
        return False
    return _install_sm89_dsa_compat(dg_mod=dg_mod)
