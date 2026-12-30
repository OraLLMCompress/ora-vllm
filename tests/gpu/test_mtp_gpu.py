"""GPU unit tests for MTP primitives: strided Q8_0 RowParallelLinear and SM89 DSA next_n."""

from __future__ import annotations

import pytest
import torch
from vllm.model_executor.layers.linear import RowParallelLinear

from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS
from ora_vllm.plugin.compat.sm89_dsa import (
    sm89_fp8_paged_mqa_logits,
    sm89_get_paged_mqa_logits_metadata,
)
from ora_vllm.plugin.linear import OraLinearMethod
from ora_vllm.plugin.recipe import HummingBlockSpec

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _quantize_q8_0_rows(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact GGML Q8_0 superblocks (34 bytes per 32 values: fp16 d + 32 int8 qs) + dequant ref."""
    rows, cols = w_f32.shape
    assert cols % 32 == 0
    nb = cols // 32
    blk = w_f32.reshape(rows, nb, 32)
    amax = blk.abs().amax(dim=-1, keepdim=True)
    d = (amax / 127.0).to(torch.float16)
    d_f32 = d.to(torch.float32)
    inv_d = torch.where(d_f32 > 0, 1.0 / d_f32, torch.zeros_like(d_f32))
    qs = torch.clamp(torch.round(blk * inv_d), -127, 127).to(torch.int8)
    d_u8 = d.reshape(rows, nb, 1).view(torch.uint8).reshape(rows, nb, 2)
    q_u8 = qs.view(torch.uint8).reshape(rows, nb, 32)
    raw_u8 = torch.cat([d_u8, q_u8], dim=-1).reshape(rows, nb * 34).contiguous()
    deq = BLOCK_QUANT_FORMATS["Q8_0"].dequantize({"blocks": raw_u8.cpu()}, shape=(rows, cols))
    return raw_u8, deq


class _MockRowLinear(RowParallelLinear):
    def __init__(self, *, tp_size: int = 1, tp_rank: int = 0):
        torch.nn.Module.__init__(self)
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.prefix = "model.eagle_linear"


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("m", [1, 8, 9, 128])
def test_q8_0_row_parallel_eagle_linear_strided_and_tp_parity(tp_size: int, m: int) -> None:
    """Verify Q8_0 RowParallelLinear matches dequant ref on contiguous and TP=4 strided [e, h] views."""
    torch.manual_seed(1234 + tp_size * 100 + m)
    hidden = 512
    in_k = 2 * hidden  # [inputs_embeds, hidden_states]
    out_n = 512
    shard_k = in_k // tp_size
    dev = torch.device("cuda")

    # Deliberately asymmetric e vs h distributions so swapping [e, h] fails immediately.
    e = torch.randn((m, hidden), dtype=torch.bfloat16, device=dev) * 2.5 + 1.0
    h = torch.randn((m, hidden), dtype=torch.bfloat16, device=dev) * 0.4 - 0.8
    w_f32 = torch.randn((out_n, in_k), dtype=torch.float32) * 0.2
    w_f32[:, :hidden] += 0.35
    w_f32[:, hidden:] -= 0.25
    raw_u8, deq_f32 = _quantize_q8_0_rows(w_f32)
    deq_bf16 = deq_f32.to(device=dev, dtype=torch.bfloat16)

    full_in = torch.cat([e, h], dim=-1)
    ref = (full_in.float() @ deq_bf16.float().T).to(torch.bfloat16)
    swapped_ref = (torch.cat([h, e], dim=-1).float() @ deq_bf16.float().T).to(torch.bfloat16)
    assert (ref.float() - swapped_ref.float()).abs().max().item() > 5.0

    tp_sum = torch.zeros((m, out_n), dtype=torch.float32, device=dev)
    for rank in range(tp_size):
        start = rank * shard_k
        end = start + shard_k
        # Match stock Mistral5MTP _shard_eagle_inputs: non-contiguous strided slice at TP>=4!
        if end <= hidden:
            x_rank = e[:, start:end]
        elif start >= hidden:
            x_rank = h[:, start - hidden : end - hidden]
        else:
            x_rank = torch.cat([e[:, start:], h[:, : end - hidden]], dim=-1)
        if tp_size >= 4 and m > 1:
            assert not x_rank.is_contiguous()

        # Exercise OraLinearMethod's real RowParallelLinear weight_loader + TP K-slicing path.
        layer = _MockRowLinear(tp_size=tp_size, tp_rank=rank)
        method = OraLinearMethod(
            [("eagle_linear", HummingBlockSpec("Q8_0"))],
            prefix="model.eagle_linear",
            track_completeness=True,
        )
        with dev:
            method.create_weights(
                layer,
                input_size_per_partition=shard_k,
                output_partition_sizes=[out_n],
                input_size=in_k,
                output_size=out_n,
                params_dtype=torch.bfloat16,
            )
        layer.weight.weight_loader(layer.weight, raw_u8.to(dev))
        method.process_weights_after_loading(layer)
        y_rank = method.apply(layer, x_rank)
        assert y_rank.shape == (m, out_n)
        tp_sum += y_rank.float()

    max_err = (tp_sum - ref.float()).abs().max().item()
    rel_err = max_err / max(1e-6, ref.float().abs().max().item())
    assert rel_err < 0.025, f"TP={tp_size} M={m} Q8_0 rel_err={rel_err:.4f} max_err={max_err:.4f}"


def _pack_paged_fp8_kv(
    k_fp8: torch.Tensor, k_scale: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Pack [num_blocks, block_size, D] FP8 keys + [num_blocks, block_size] FP32 scales into planar page layout."""
    num_blocks, _, d = k_fp8.shape
    entry_bytes = d + 4
    page_bytes = block_size * entry_bytes
    raw = torch.zeros((num_blocks, page_bytes), dtype=torch.uint8, device=k_fp8.device)
    raw[:, : block_size * d] = k_fp8.view(torch.uint8).reshape(num_blocks, block_size * d)
    raw[:, block_size * d :] = (
        k_scale.to(torch.float32).contiguous().view(torch.uint8).reshape(num_blocks, block_size * 4)
    )
    return raw.reshape(num_blocks, block_size, 1, entry_bytes)


@pytest.mark.parametrize("next_n", [1, 2, 4])
@pytest.mark.parametrize("ctx_2d", [False, True])
def test_sm89_dsa_paged_mqa_logits_mtp_next_n_and_graph_replay(next_n: int, ctx_2d: bool) -> None:
    """Verify SM89 paged DSA kernel across MTP next_n=1,2,4, 1D/2D context_lens, 0-length rows, and graph replay."""
    torch.manual_seed(777 + next_n * 17 + int(ctx_2d))
    dev = torch.device("cuda")
    bsz, n_heads, head_dim = 4, 4, 128
    block_size = 64
    max_blocks_per_req = 4
    max_model_len = max_blocks_per_req * block_size
    num_blocks = bsz * max_blocks_per_req

    q_fp8 = (torch.randn((bsz, next_n, n_heads, head_dim), device=dev) * 0.5).to(torch.float8_e4m3fn)
    k_fp8 = (torch.randn((num_blocks, block_size, head_dim), device=dev) * 0.5).to(torch.float8_e4m3fn)
    k_scale = torch.rand((num_blocks, block_size), device=dev, dtype=torch.float32) * 0.8 + 0.2
    kv_cache = _pack_paged_fp8_kv(k_fp8, k_scale, block_size)
    weights = torch.randn((bsz * next_n, n_heads), device=dev, dtype=torch.float32)
    block_tables = torch.arange(num_blocks, device=dev, dtype=torch.int32).reshape(
        bsz, max_blocks_per_req
    )

    if ctx_2d:
        ctx_lens = torch.tensor(
            [
                [max(0, 130 - next_n + j + 1) for j in range(next_n)],
                [0 for _ in range(next_n)],  # zero-length padding row
                [max(0, 64 - next_n + j + 1) for j in range(next_n)],  # exact page boundary
                [max(0, 5 - next_n + j + 1) for j in range(next_n)],
            ],
            device=dev,
            dtype=torch.int32,
        )
    else:
        ctx_lens = torch.tensor([130, 0, 64, 5], device=dev, dtype=torch.int32)

    meta = sm89_get_paged_mqa_logits_metadata(ctx_lens, block_size, 128)
    out = sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx_lens, block_tables, meta, max_model_len
    )

    # Reference computation in FP32.
    q_f32 = q_fp8.to(torch.float32)
    k_f32 = k_fp8.to(torch.float32) * k_scale.unsqueeze(-1)
    for b in range(bsz):
        bt = block_tables[b].tolist()
        k_req = torch.cat([k_f32[blk] for blk in bt], dim=0)  # [max_model_len, D]
        for j in range(next_n):
            row = b * next_n + j
            valid = (
                int(ctx_lens[b, j].item())
                if ctx_2d
                else max(0, int(ctx_lens[b].item()) - next_n + j + 1)
            )
            valid = min(valid, max_model_len)
            got = out[row]
            if valid > 0:
                dots = torch.relu(q_f32[b, j] @ k_req[:valid].T)  # [H, valid]
                ref_valid = (dots * weights[row].unsqueeze(-1)).sum(dim=0)
                max_diff = (got[:valid] - ref_valid).abs().max().item()
                assert max_diff < 5e-2, f"next_n={next_n} b={b} j={j} valid={valid} max_diff={max_diff}"

    # CUDA graph capture + replay with MUTATED context_lens (including shrinking to 0).
    ctx_buf = ctx_lens.clone()
    out_ref_static = sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx_buf, block_tables, meta, max_model_len
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = sm89_fp8_paged_mqa_logits(
            (q_fp8, None), kv_cache, weights, ctx_buf, block_tables, meta, max_model_len
        )
    g.replay()
    torch.cuda.synchronize()
    for b in range(bsz):
        for j in range(next_n):
            row = b * next_n + j
            valid = (
                int(ctx_buf[b, j].item())
                if ctx_2d
                else max(0, int(ctx_buf[b].item()) - next_n + j + 1)
            )
            if valid > 0:
                assert torch.equal(g_out[row, :valid], out_ref_static[row, :valid])

    # Mutate context lengths (shrink row 0 from 130 -> 3, grow row 1 from 0 -> 70) and replay.
    if ctx_2d:
        ctx_buf[0] = 3
        ctx_buf[1] = 70
        ctx_buf[2] = 0
    else:
        ctx_buf.copy_(torch.tensor([3, 70, 0, 12], device=dev, dtype=torch.int32))
    g.replay()
    torch.cuda.synchronize()
    eager_after = sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx_buf, block_tables, meta, max_model_len
    )
    for b in range(bsz):
        for j in range(next_n):
            row = b * next_n + j
            valid = (
                int(ctx_buf[b, j].item())
                if ctx_2d
                else max(0, int(ctx_buf[b].item()) - next_n + j + 1)
            )
            if valid > 0:
                assert torch.equal(g_out[row, :valid], eager_after[row, :valid])
