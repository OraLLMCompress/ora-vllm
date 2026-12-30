"""GPU numerical-parity, top-k ranking, CUDA-graph, and SM89-PTX codegen tests for SM89 DSA compat."""

from __future__ import annotations

import pytest
import torch

from ora_vllm.plugin.compat import sm89_dsa

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_NEED_SM89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="Triton fp8e4nv execution requires SM89+ (offline sm_89 PTX test still runs on SM80/SM86)",
)


def _ref_mqa_logits_f64(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    q = q_fp8.to(torch.float64)
    k = k_fp8.to(torch.float64)
    ks_f = k_scale.to(torch.float64)
    w = weights.to(torch.float64)
    m = q.shape[0]
    out = torch.full((m, max_seqlen_k), float("-inf"), dtype=torch.float64, device=q.device)
    for row in range(m):
        s = int(ks[row].item())
        e = int(ke[row].item())
        length = min(max(0, e - s), max_seqlen_k)
        if length == 0:
            continue
        k_sub = k[s : s + length]  # [L, D]
        dot = torch.matmul(q[row], k_sub.transpose(0, 1))  # [H, L]
        scores = (w[row, :, None] * torch.clamp(dot, min=0.0)).sum(dim=0) * ks_f[s : s + length]
        out[row, :length] = scores
    return out


def _pack_planar_indexer_kv_cache(
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    block_size: int,
    *,
    num_blocks: int,
    page_assignments: list[int],
    extra_stride_bytes: int = 0,
) -> torch.Tensor:
    """Pack FP8 keys + FP32 scales into vLLM's planar page layout (optionally with BLHNC-like stride)."""
    head_dim = int(k_fp8.shape[1])
    entry_bytes = head_dim + 4
    page_bytes = block_size * entry_bytes
    stride_bytes = page_bytes + extra_stride_bytes
    assert stride_bytes % 4 == 0
    raw = torch.zeros((num_blocks, stride_bytes), dtype=torch.uint8, device=k_fp8.device)
    n_tok = int(k_fp8.shape[0])
    for logical_page, phys_blk in enumerate(page_assignments):
        t0 = logical_page * block_size
        t1 = min(n_tok, t0 + block_size)
        if t1 <= t0:
            continue
        cnt = t1 - t0
        raw[phys_blk, : cnt * head_dim] = k_fp8[t0:t1].view(torch.uint8).reshape(-1)
        scale_off = block_size * head_dim
        raw[phys_blk, scale_off : scale_off + cnt * 4] = (
            k_scale[t0:t1].contiguous().view(torch.uint8).reshape(-1)
        )
    return torch.as_strided(
        raw,
        size=(num_blocks, block_size, 1, entry_bytes),
        stride=(stride_bytes, entry_bytes, entry_bytes, 1),
    )


def _assert_topk_parity(got: torch.Tensor, ref: torch.Tensor, k: int, seq_len: int) -> None:
    """Assert exact top-k set match up to tiny boundary ties."""
    g_row = got[:seq_len].float()
    r_row = ref[:seq_len].float()
    _, g_idx = torch.topk(g_row, k)
    r_vals, r_idx = torch.topk(r_row, k)
    g_set = set(g_idx.tolist())
    r_set = set(r_idx.tolist())
    overlap = len(g_set & r_set) / k
    assert overlap >= 0.998, f"Top-{k} overlap {overlap:.4f} too low"
    # Any symmetric-difference element must sit within 5e-3 of the k-th threshold.
    kth = float(r_vals[-1].item())
    for idx in g_set ^ r_set:
        assert abs(float(r_row[idx].item()) - kth) < 5e-3, (
            f"Non-tie top-{k} mismatch at pos {idx}: score={r_row[idx].item():.5f} vs kth={kth:.5f}"
        )


@_NEED_SM89
@pytest.mark.parametrize("num_heads", [4, 32])
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_sm89_dsa_prefill_parity_and_topk_long_seq_gpu(
    num_heads: int, logits_dtype: torch.dtype
) -> None:
    """Verify prefill SM89 Triton MQA logits vs FP64 oracle at seq_len > 2048."""
    torch.manual_seed(42 + num_heads)
    head_dim = 128
    # Mix long (>2048) sequence, short sequence, zero-length row, and non-contiguous slices.
    lens = [3072, 137, 0, 2500]
    total_k = sum(lens) + 64
    m = len(lens)
    max_seqlen_k = 3072

    q_full = (torch.randn((m + 2, num_heads, head_dim), device="cuda", dtype=torch.bfloat16) * 1.5).to(
        torch.float8_e4m3fn
    )
    q_fp8 = q_full[1 : 1 + m]
    k_fp8 = (torch.randn((total_k, head_dim), device="cuda", dtype=torch.bfloat16) * 1.5).to(
        torch.float8_e4m3fn
    )
    k_scale = torch.rand((total_k,), device="cuda", dtype=torch.float32) * 0.5 + 0.05
    w_full = torch.randn((m, num_heads + 4), device="cuda", dtype=torch.float32)
    weights = w_full[:, :num_heads]  # non-contiguous row stride

    starts = [0, 3072, 3209, 3209]
    ends = [s + length for s, length in zip(starts, lens, strict=True)]
    ks = torch.tensor(starts, device="cuda", dtype=torch.int32)
    ke = torch.tensor(ends, device="cuda", dtype=torch.int32)

    got = sm89_dsa.sm89_fp8_mqa_logits(
        (q_fp8, None), (k_fp8, k_scale), weights, ks, ke, max_seqlen_k, logits_dtype=logits_dtype
    )
    assert got.shape == (m, max_seqlen_k) and got.dtype == logits_dtype
    ref = _ref_mqa_logits_f64(q_fp8, k_fp8, k_scale, weights, ks, ke, max_seqlen_k)

    tol = 2e-3 if logits_dtype == torch.float32 else 5e-2
    for row, length in enumerate(lens):
        if length == 0:
            continue
        diff = (got[row, :length].to(torch.float64) - ref[row, :length]).abs()
        rel = float(diff.max().item()) / max(1.0, float(ref[row, :length].abs().max().item()))
        assert rel < tol, f"row={row} H={num_heads} dtype={logits_dtype} max_rel={rel:.4e}"
        if length > 2048 and logits_dtype == torch.float32:
            _assert_topk_parity(got[row], ref[row], 2048, length)


@_NEED_SM89
def test_sm89_dsa_deepgemm_parity_gpu() -> None:
    """Compare SM89 Triton prefill & paged decode directly against native DeepGEMM (explicit skip if unavailable)."""
    import vllm.utils.deep_gemm as dg

    if not dg.is_deep_gemm_supported() or dg.mqa_logits_use_mx_scales():
        pytest.skip("Native FP32-scale DeepGEMM not supported on this GPU/environment")

    torch.manual_seed(2026)
    head_dim = 128
    # Prefill H=4 (zero-padded to 32 for DeepGEMM) at seq_len=3072 (>2048 top-k).
    q_p = (torch.randn((2, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 1.3).to(torch.float8_e4m3fn)
    k_p = (torch.randn((3200, head_dim), device="cuda", dtype=torch.bfloat16) * 1.3).to(torch.float8_e4m3fn)
    ks_p = torch.rand((3200,), device="cuda", dtype=torch.float32) * 0.4 + 0.1
    w_p = torch.randn((2, 4), device="cuda", dtype=torch.float32)
    ks = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    ke = torch.tensor([3072, 2600], device="cuda", dtype=torch.int32)
    got_p = sm89_dsa.sm89_fp8_mqa_logits((q_p, None), (k_p, ks_p), w_p, ks, ke, 3072)
    q_pad = torch.zeros((2, 32, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
    q_pad[:, :4] = q_p
    w_pad = torch.zeros((2, 32), device="cuda", dtype=torch.float32)
    w_pad[:, :4] = w_p
    dg_p = dg.fp8_fp4_mqa_logits((q_pad, None), (k_p, ks_p), w_pad, ks, ke, 3072)
    for r, length in enumerate((3072, 2536)):
        rel = float((got_p[r, :length] - dg_p[r, :length]).abs().max().item()) / max(
            1.0, float(dg_p[r, :length].abs().max().item())
        )
        assert rel < 2e-2
        _assert_topk_parity(got_p[r], dg_p[r], 2048, length)

    # Paged decode H=4 vs DeepGEMM at seq_len=3072, next_n=2.
    kv_c = _pack_planar_indexer_kv_cache(k_p[:3072], ks_p[:3072], 64, num_blocks=48, page_assignments=list(range(48)))
    q_d = (torch.randn((1, 2, 4, head_dim), device="cuda", dtype=torch.bfloat16) * 1.2).to(torch.float8_e4m3fn)
    w_d = torch.randn((2, 4), device="cuda", dtype=torch.float32)
    ctx_d = torch.tensor([[3071, 3072]], device="cuda", dtype=torch.int32)
    bt_d = torch.arange(48, device="cuda", dtype=torch.int32).unsqueeze(0)
    got_d = sm89_dsa.sm89_fp8_paged_mqa_logits(
        (q_d, None), kv_c, w_d, ctx_d, bt_d, sm89_dsa.sm89_get_paged_mqa_logits_metadata(ctx_d, 64, 64), 4096
    )
    qd_pad = torch.zeros((1, 2, 32, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
    qd_pad[:, :, :4] = q_d
    wd_pad = torch.zeros((2, 32), device="cuda", dtype=torch.float32)
    wd_pad[:, :4] = w_d
    dg_d = dg.fp8_fp4_paged_mqa_logits(
        (qd_pad, None), kv_c, wd_pad, ctx_d, bt_d, dg.get_paged_mqa_logits_metadata(ctx_d, 64, dg.get_num_sms()), 4096
    )
    for j, length in enumerate((3071, 3072)):
        rel = float((got_d[j, :length] - dg_d[j, :length]).abs().max().item()) / max(
            1.0, float(dg_d[j, :length].abs().max().item())
        )
        assert rel < 2e-2
        _assert_topk_parity(got_d[j], dg_d[j], 2048, length)


@_NEED_SM89
def test_sm89_dsa_edge_bounds_zero_dims_and_strided_bf16_gpu() -> None:
    """Cover invalid prefill key bounds, ke-ks > max_seqlen_k, zero dims, strided decode, and paged BF16."""
    torch.manual_seed(99)
    head_dim = 128
    # 1. Zero dimensions (M=0, max_seqlen_k=0) return valid empty tensors without launching.
    q0 = torch.empty((0, 4, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
    k0 = torch.empty((8, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
    ks0 = torch.ones((8,), device="cuda", dtype=torch.float32)
    w0 = torch.empty((0, 4), device="cuda", dtype=torch.float32)
    i0 = torch.empty((0,), device="cuda", dtype=torch.int32)
    assert sm89_dsa.sm89_fp8_mqa_logits((q0, None), (k0, ks0), w0, i0, i0, 64).shape == (0, 64)
    q1 = torch.zeros((2, 4, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
    assert sm89_dsa.sm89_fp8_mqa_logits(
        (q1, None), (k0, ks0), torch.ones((2, 4), device="cuda"), torch.zeros(2, device="cuda", dtype=torch.int32),
        torch.zeros(2, device="cuda", dtype=torch.int32), 0
    ).shape == (2, 0)

    # 2. Prefill invalid key bounds (ks < 0, ke > num_k, ke - ks > max_seqlen_k) clamp cleanly and write -inf.
    q_p = torch.randn((3, 4, head_dim), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k_p = torch.randn((16, head_dim), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k_s = torch.ones((16,), device="cuda", dtype=torch.float32)
    w_p = torch.ones((3, 4), device="cuda", dtype=torch.float32)
    ks_bad = torch.tensor([-2, 12, 0], device="cuda", dtype=torch.int32)
    ke_bad = torch.tensor([6, 20, 40], device="cuda", dtype=torch.int32)
    got_bad = sm89_dsa.sm89_fp8_mqa_logits((q_p, None), (k_p, k_s), w_p, ks_bad, ke_bad, 10)
    assert torch.all(torch.isneginf(got_bad[0, :2]))  # k_idx in {-2, -1}
    assert torch.all(torch.isfinite(got_bad[0, 2:8]))  # k_idx in [0..5]
    assert torch.all(torch.isfinite(got_bad[1, :4]))  # k_idx in [12..15]
    assert torch.all(torch.isneginf(got_bad[1, 4:8]))  # k_idx in [16..19] >= num_k=16
    assert torch.all(torch.isfinite(got_bad[2, :10]))  # clamped at max_seqlen_k=10

    # 3. Paged decode: zero dims, genuinely strided Q/weights/block_tables, positive out-of-range page, and BF16 logits.
    kv_cache = _pack_planar_indexer_kv_cache(
        k_p, k_s, 64, num_blocks=2, page_assignments=[1], extra_stride_bytes=256
    )
    sched = sm89_dsa.sm89_get_paged_mqa_logits_metadata(torch.zeros((1, 1), device="cuda", dtype=torch.int32), 64, 16)
    assert sm89_dsa.sm89_fp8_paged_mqa_logits(
        (torch.empty((0, 1, 4, head_dim), device="cuda", dtype=torch.float8_e4m3fn), None),
        kv_cache,
        torch.empty((0, 4), device="cuda", dtype=torch.float32),
        torch.empty((0, 1), device="cuda", dtype=torch.int32),
        torch.empty((0, 2), device="cuda", dtype=torch.int32),
        sched,
        128,
    ).shape == (0, 128)

    q_big = torch.randn((2, 1, 6, head_dim), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    q_strided = q_big[:, :, :4, :]  # non-contiguous head stride
    w_big = torch.randn((2, 6), device="cuda", dtype=torch.float32)
    w_strided = w_big[:, :4]  # non-contiguous weight stride
    bt_big = torch.full((2, 6), 99, device="cuda", dtype=torch.int32)  # positive out-of-range (>= num_blocks=2)
    bt_big[0, 0] = 1
    bt_strided = bt_big[:, ::2]  # non-unit bt_s1 stride!
    ctx_s = torch.tensor([[16], [70]], device="cuda", dtype=torch.int32)
    got_bf16 = sm89_dsa.sm89_fp8_paged_mqa_logits(
        (q_strided, None), kv_cache, w_strided, ctx_s, bt_strided, sched, 128, logits_dtype=torch.bfloat16
    )
    assert got_bf16.dtype == torch.bfloat16
    ref_0 = _ref_mqa_logits_f64(
        q_strided[0], k_p[:16], k_s[:16], w_strided[:1],
        torch.tensor([0], device="cuda", dtype=torch.int32),
        torch.tensor([16], device="cuda", dtype=torch.int32), 16,
    )[0]
    diff = (got_bf16[0, :16].to(torch.float64) - ref_0).abs().max().item()
    assert diff / max(1.0, float(ref_0.abs().max().item())) < 5e-2
    # Row 1 has positive out-of-range block id 99 >= num_blocks=2 -> must write -inf across live context.
    assert torch.all(torch.isneginf(got_bf16[1, :70]))

    # 4. Regression guard for >65,535 query rows (grid X) and single compiled Triton variant
    #    across varied dynamic shapes (do_not_specialize).
    prefill_k, _ = sm89_dsa._get_triton_kernels()
    q_many = torch.zeros((65600, 4, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
    w_many = torch.ones((65600, 4), device="cuda", dtype=torch.float32)
    ks_many = torch.zeros((65600,), device="cuda", dtype=torch.int32)
    ke_many = torch.zeros((65600,), device="cuda", dtype=torch.int32)
    ke_many[-1] = 8
    out_many = sm89_dsa.sm89_fp8_mqa_logits((q_many, None), (k_p, k_s), w_many, ks_many, ke_many, 16)
    assert out_many.shape == (65600, 16) and torch.all(torch.isfinite(out_many[-1, :8]))
    def _compiled_count(fn) -> int:
        dc = getattr(fn, "device_caches", None)
        dev = torch.cuda.current_device()
        if dc is not None:
            return len(dc[dev][0])
        return len(fn.cache[dev])

    cache_before = _compiled_count(prefill_k)
    for dyn_k, dyn_max in ((16, 16), (32, 32), (48, 24), (64, 64)):
        k_dyn = torch.zeros((dyn_k, head_dim), device="cuda", dtype=torch.float8_e4m3fn)
        s_dyn = torch.ones((dyn_k,), device="cuda", dtype=torch.float32)
        _ = sm89_dsa.sm89_fp8_mqa_logits(
            (q_p, None),
            (k_dyn, s_dyn),
            w_p,
            torch.zeros(3, device="cuda", dtype=torch.int32),
            torch.full((3,), min(dyn_k, dyn_max), device="cuda", dtype=torch.int32),
            dyn_max,
        )
    assert _compiled_count(prefill_k) == cache_before


@_NEED_SM89
@pytest.mark.parametrize("block_size", [64, 32])
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize("ctx_1d", [False, True])
def test_sm89_dsa_paged_decode_parity_blhnc_stride_and_invalid_page_gpu(
    block_size: int, next_n: int, ctx_1d: bool
) -> None:
    """Verify paged decode vs FP64 oracle with H=4, seq>2048, BLHNC stride, and -inf guard."""
    torch.manual_seed(101 + block_size + next_n)
    batch_size = 3
    num_heads = 4  # Exact NemoChonk head count
    head_dim = 128
    max_model_len = 4096

    req_lens = [3072, 193, 0]
    total_pages = sum((length + block_size - 1) // block_size for length in req_lens) + 8
    perm = torch.randperm(total_pages).tolist()
    cursor = 0
    max_blocks = max_model_len // block_size
    bt = torch.full((batch_size, max_blocks), -1, device="cuda", dtype=torch.int32)

    all_k_fp8 = []
    all_k_scale = []
    page_assignments = []
    for b, length in enumerate(req_lens):
        n_pages = (length + block_size - 1) // block_size
        k_b = (torch.randn((n_pages * block_size, head_dim), device="cuda", dtype=torch.bfloat16) * 1.2).to(
            torch.float8_e4m3fn
        )
        s_b = torch.rand((n_pages * block_size,), device="cuda", dtype=torch.float32) * 0.4 + 0.1
        all_k_fp8.append(k_b)
        all_k_scale.append(s_b)
        for p in range(n_pages):
            phys = perm[cursor]
            cursor += 1
            bt[b, p] = phys
            page_assignments.append(phys)

    cat_k = torch.cat(all_k_fp8, dim=0)
    cat_s = torch.cat(all_k_scale, dim=0)
    kv_cache = _pack_planar_indexer_kv_cache(
        cat_k,
        cat_s,
        block_size,
        num_blocks=total_pages,
        page_assignments=page_assignments,
        extra_stride_bytes=512,
    )

    q_fp8 = (
        torch.randn((batch_size, next_n, num_heads, head_dim), device="cuda", dtype=torch.bfloat16) * 1.2
    ).to(torch.float8_e4m3fn)
    weights = torch.randn((batch_size * next_n, num_heads), device="cuda", dtype=torch.float32)

    eff_lens = [
        [max(0, req_lens[b] - next_n + j + 1) for j in range(next_n)]
        for b in range(batch_size)
    ]
    ctx = (
        torch.tensor(req_lens, device="cuda", dtype=torch.int32)
        if ctx_1d
        else torch.tensor(eff_lens, device="cuda", dtype=torch.int32)
    )

    sched = sm89_dsa.sm89_get_paged_mqa_logits_metadata(ctx, block_size, 128)
    got = sm89_dsa.sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx, bt, sched, max_model_len, logits_dtype=torch.float32
    )
    assert got.shape == (batch_size * next_n, max_model_len)

    for b in range(batch_size):
        k_b = all_k_fp8[b]
        s_b = all_k_scale[b]
        for j in range(next_n):
            row = b * next_n + j
            length = eff_lens[b][j]
            if length == 0:
                continue
            ref = _ref_mqa_logits_f64(
                q_fp8[b, j : j + 1],
                k_b[:length],
                s_b[:length],
                weights[row : row + 1],
                torch.tensor([0], device="cuda", dtype=torch.int32),
                torch.tensor([length], device="cuda", dtype=torch.int32),
                length,
            )[0]
            diff = (got[row, :length].to(torch.float64) - ref).abs()
            rel = float(diff.max().item()) / max(1.0, float(ref.abs().max().item()))
            assert rel < 2e-3, f"b={b} j={j} bs={block_size} max_rel={rel:.4e}"
            if length > 2048:
                _assert_topk_parity(got[row], ref, 2048, length)

    # Live-context negative block slot must write -inf (never expose stale values).
    bt_bad = bt.clone()
    bt_bad[1, 1] = -1
    got_bad = sm89_dsa.sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx, bt_bad, sched, max_model_len, logits_dtype=torch.float32
    )
    assert torch.all(torch.isneginf(got_bad[next_n, block_size : min(2 * block_size, eff_lens[1][0])]))


@_NEED_SM89
def test_sm89_dsa_cudagraph_replay_and_sm120_noop_gpu() -> None:
    """Verify CUDA-graph replay with mutated context lengths/pages and zero-op guard on SM90+."""
    from types import SimpleNamespace

    import vllm.utils.deep_gemm as dg

    cap = torch.cuda.get_device_capability()
    if cap >= (9, 0):
        vcfg = SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["Mistral5ForCausalLM"],
                hf_text_config=SimpleNamespace(
                    model_type="mistral5", index_topk=2048, index_n_heads=4, dsa_fp8_indexer=True
                ),
            )
        )
        before_impl = dg._fp8_fp4_mqa_logits_impl
        assert sm89_dsa.maybe_install_sm89_dsa_compat(vcfg) is False
        assert dg._fp8_fp4_mqa_logits_impl is before_impl

    torch.manual_seed(77)
    batch_size, block_size, head_dim, max_model_len = 2, 64, 128, 1024
    num_blocks = 32
    k_fp8 = torch.randn((num_blocks * block_size, head_dim), device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    k_scale = torch.rand((num_blocks * block_size,), device="cuda", dtype=torch.float32) * 0.3 + 0.1
    kv_cache = _pack_planar_indexer_kv_cache(
        k_fp8, k_scale, block_size, num_blocks=num_blocks, page_assignments=list(range(num_blocks))
    )
    q_fp8 = torch.randn((batch_size, 1, 4, head_dim), device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn((batch_size, 4), device="cuda", dtype=torch.float32)
    ctx = torch.tensor([[130], [70]], device="cuda", dtype=torch.int32)
    bt = torch.zeros((batch_size, max_model_len // block_size), device="cuda", dtype=torch.int32)
    bt[0, :8] = torch.tensor([5, 2, 9, 1, 7, 3, 11, 4], dtype=torch.int32)
    bt[1, :8] = torch.tensor([12, 6, 8, 0, 14, 10, 15, 13], dtype=torch.int32)
    sched = sm89_dsa.sm89_get_paged_mqa_logits_metadata(ctx, block_size, 128)

    eager_0 = sm89_dsa.sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx, bt, sched, max_model_len
    )
    cap_out = torch.empty_like(eager_0)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cap_out.copy_(
            sm89_dsa.sm89_fp8_paged_mqa_logits(
                (q_fp8, None), kv_cache, weights, ctx, bt, sched, max_model_len
            )
        )
    cap_out.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_out[0, :130], eager_0[0, :130])
    assert torch.equal(cap_out[1, :70], eager_0[1, :70])

    # Mutate context lengths across page boundaries and shuffle block tables, then replay.
    ctx.copy_(torch.tensor([[320], [15]], device="cuda", dtype=torch.int32))
    bt[0, :8] = torch.tensor([9, 4, 1, 5, 2, 11, 3, 7], dtype=torch.int32)
    eager_1 = sm89_dsa.sm89_fp8_paged_mqa_logits(
        (q_fp8, None), kv_cache, weights, ctx, bt, sched, max_model_len
    )
    cap_out.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_out[0, :320], eager_1[0, :320])
    assert torch.equal(cap_out[1, :15], eager_1[1, :15])


def test_sm89_dsa_triton_sm89_ptx_codegen_gpu() -> None:
    """Compile both Triton kernels explicitly for GPUTarget('cuda', 89, 32) and assert .target sm_89 PTX."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    prefill_k, paged_k = sm89_dsa._get_triton_kernels()
    sm89_target = GPUTarget("cuda", 89, 32)

    for out_sig in ("*fp32", "*bf16"):
        src_prefill = ASTSource(
            fn=prefill_k,
            signature={
                "q_ptr": "*fp8e4nv",
                "q_s0": "i64",
                "q_s1": "i64",
                "q_s2": "i64",
                "k_ptr": "*fp8e4nv",
                "k_s0": "i64",
                "k_s1": "i64",
                "kscale_ptr": "*fp32",
                "kscale_s0": "i64",
                "w_ptr": "*fp32",
                "w_s0": "i64",
                "w_s1": "i64",
                "ks_ptr": "*i32",
                "ke_ptr": "*i32",
                "out_ptr": out_sig,
                "out_s0": "i64",
                "num_k": "i64",
                "max_seqlen_k": "i64",
                "splits": "i64",
            },
            constexprs={"H": 4, "D": 128, "BLOCK_H": 16, "BLOCK_N": 64, "BLOCK_D": 128},
        )
        compiled_p = triton_compile(src_prefill, target=sm89_target, options={"num_warps": 4})
        ptx_p = compiled_p.asm["ptx"]
        assert ".target sm_89" in ptx_p, f"Prefill PTX did not target sm_89:\n{ptx_p[:400]}"
        assert compiled_p.asm["cubin"], "Prefill sm_89 cubin is empty"

        src_paged = ASTSource(
            fn=paged_k,
            signature={
                "q_ptr": "*fp8e4nv",
                "q_s0": "i64",
                "q_s1": "i64",
                "q_s2": "i64",
                "q_s3": "i64",
                "kv_fp8_ptr": "*fp8e4nv",
                "kv_scale_ptr": "*fp32",
                "page_stride_bytes": "i64",
                "num_blocks": "i64",
                "w_ptr": "*fp32",
                "w_s0": "i64",
                "w_s1": "i64",
                "ctx_ptr": "*i32",
                "ctx_s0": "i64",
                "ctx_s1": "i64",
                "bt_ptr": "*i32",
                "bt_s0": "i64",
                "bt_s1": "i64",
                "max_blocks": "i64",
                "out_ptr": out_sig,
                "out_s0": "i64",
                "max_model_len": "i64",
                "splits": "i64",
            },
            constexprs={
                "NEXT_N": 1,
                "CTX_IS_2D": True,
                "H": 4,
                "D": 128,
                "BLOCK_H": 16,
                "BLOCK_N": 64,
                "BLOCK_D": 128,
            },
        )
        compiled_d = triton_compile(src_paged, target=sm89_target, options={"num_warps": 4})
        ptx_d = compiled_d.asm["ptx"]
        assert ".target sm_89" in ptx_d, f"Paged PTX did not target sm_89:\n{ptx_d[:400]}"
        assert compiled_d.asm["cubin"], "Paged sm_89 cubin is empty"
