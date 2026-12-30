"""GPU tests for dense EXL3 FP32/FP16-accum and bounded FP16 scratch prefill."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _rel_l2,
)

from ora_vllm.kernels.exact_wire.dense_exl3 import launch_dense_exl3_exact_wire
from ora_vllm.kernels.formats.exl3 import (
    decode_exl3_exact_wire_cpu,
    pack_exl3_exact_wire,
    resolve_exl3_spec,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



def test_exl3_dense_fp32_and_fp16_accum() -> None:
    torch.manual_seed(13)

    def _fwh_128(x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        y = x.reshape(-1, 128).float()
        h = 1
        while h < 128:
            y = y.reshape(-1, 128 // (2 * h), 2, h)
            a, b = y[:, :, 0, :], y[:, :, 1, :]
            y = torch.stack([a + b, a - b], dim=2).reshape(-1, 128)
            h *= 2
        return (y * (128.0**-0.5)).reshape(s)

    for fmt in ("K3:mul1", "K2.5:mul1"):
        spec = resolve_exl3_spec(fmt)
        n, k = 1024, 2048
        words = 16 * spec.k2 // 2
        trellis = torch.randint(-32768, 32768, (k // 16, n // 16, words), device="cuda", dtype=torch.int16)
        su = torch.where(torch.rand(k, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
        sv = torch.where(torch.rand(n, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
        wire = pack_exl3_exact_wire(trellis, spec.k2)
        w_core = decode_exl3_exact_wire_cpu(wire, spec.k2, spec.codebook).cuda().float()
        for m, pm in ((1, "fp32_accum"), (512, "fp32_accum"), (512, "fp16_accum")):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.2
            y = launch_dense_exl3_exact_wire(x, wire, su, sv, fmt_name=fmt, prefill_mode=pm)
            yref = _fwh_128(_fwh_128(x.float() * su.float()) @ w_core.T) * sv.float()
            assert _rel_l2(y, yref) < 0.015


def test_exl3_dense_fp16_scratch_parity_and_cudagraph() -> None:
    """Verify exact-precision EXL3 FP16 scratch matches fused fp32_accum across rates, long K,
    extreme exponents, optional su/sv/bias, strided out, plan= bypass, unequal panels/subchunks,
    and CUDA graph replay with mutated inputs."""
    from ora_vllm.kernels.exact_wire.dense_exl3 import DenseExl3Plan
    from ora_vllm.kernels.exact_wire.dense_exl3_ws import (
        launch_dense_exl3_ws_prefill,
        plan_dense_exl3_ws_chunks,
    )
    from ora_vllm.kernels.ops.routes import torch_mm_supports_out_dtype

    if not torch_mm_supports_out_dtype():
        pytest.skip("torch.mm(..., out_dtype=torch.float32) requires PyTorch >= 2.8")

    torch.manual_seed(77)

    def _fwh_128(x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        y = x.reshape(-1, 128).float()
        h = 1
        while h < 128:
            y = y.reshape(-1, 128 // (2 * h), 2, h)
            a, b = y[:, :, 0, :], y[:, :, 1, :]
            y = torch.stack([a + b, a - b], dim=2).reshape(-1, 128)
            h *= 2
        return (y * (128.0**-0.5)).reshape(s)

    # 1. Pre-BF16-rounding FP16 parity across integer + half-bit rates (including K3.5 kLW=3)
    for fmt in ("K1:3inst", "K2.5:mul1", "K3.5:mul1", "K8:mul1"):
        spec = resolve_exl3_spec(fmt)
        n, k, m = 512, 1024, 1024
        trellis = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * spec.k2 // 2), device="cuda", dtype=torch.int16)
        su = torch.where(torch.rand(k, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
        sv = torch.where(torch.rand(n, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
        wire = pack_exl3_exact_wire(trellis, spec.k2)
        w_core = decode_exl3_exact_wire_cpu(wire, spec.k2, spec.codebook).cuda().float()
        x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.25
        bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.1
        y_ws = launch_dense_exl3_exact_wire(x, wire, su, sv, fmt_name=fmt, bias=bias)
        y_fu = launch_dense_exl3_exact_wire(x, wire, su, sv, fmt_name=fmt, bias=bias, allow_scratch=False)
        y_ref = _fwh_128(_fwh_128(x.float() * su.float()) @ w_core.T) * sv.float() + bias.float()
        assert _rel_l2(y_ws, y_ref) < 0.002
        assert _rel_l2(y_ws, y_fu) < 5e-4

    # 2. Extreme exponents [2^-120, 2^126] checked against independent unit-magnitude CPU/FP32 ref
    spec = resolve_exl3_spec("K2:mul1")
    n, k, m = 512, 1024, 1024
    trellis = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * spec.k2 // 2), device="cuda", dtype=torch.int16)
    wire = pack_exl3_exact_wire(trellis, spec.k2)
    w_core = decode_exl3_exact_wire_cpu(wire, spec.k2, spec.codebook).cuda().float()
    su = torch.where(torch.rand(k, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv = torch.where(torch.rand(n, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.1
    x_unit = torch.where(torch.rand(m, k, device="cuda") > 0.5, 1.0, -1.0)
    y_unit_ref = _fwh_128(_fwh_128(x_unit * su.float()) @ w_core.T) * sv.float()
    assert float(y_unit_ref.norm()) > 1.0
    for exp, sv_mul in ((-120, 1.0), (126, 2.0**-10)):
        x_ext = (x_unit * (2.0**exp)).to(torch.bfloat16)
        sv_use = (sv * sv_mul).to(torch.float16)
        y_ws = launch_dense_exl3_ws_prefill(x_ext, wire, su, sv_use, fmt_name="K2:mul1")
        assert torch.isfinite(y_ws).all()
        inv = (2.0 ** (-exp)) / sv_mul
        assert _rel_l2(y_ws.float() * inv, y_unit_ref) < 0.006

    # Direct scratch launcher rejects decode M < min_m and allow_scratch=False
    x_bf = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.2
    with pytest.raises(ValueError, match="requires m >="):
        launch_dense_exl3_ws_prefill(x_bf[:1], wire, su, sv, fmt_name="K2:mul1")
    with pytest.raises(ValueError, match="disabled"):
        launch_dense_exl3_ws_prefill(x_bf, wire, su, sv, fmt_name="K2:mul1", allow_scratch=False)

    for su_a, sv_a in ((None, None), (su, None), (None, sv)):
        y_ws = launch_dense_exl3_ws_prefill(x_bf, wire, su_a, sv_a, fmt_name="K2:mul1", bias=bias)
        y_fu = launch_dense_exl3_exact_wire(x_bf, wire, su_a, sv_a, fmt_name="K2:mul1", bias=bias, allow_scratch=False)
        assert _rel_l2(y_ws, y_fu) < 0.005
    y_z = launch_dense_exl3_ws_prefill(x_bf, wire, su, torch.zeros_like(sv), fmt_name="K2:mul1", bias=bias)
    assert torch.allclose(y_z, bias.unsqueeze(0).expand_as(y_z), atol=1e-3, rtol=1e-3)

    explicit_plan = DenseExl3Plan(kind="prefill", direct=False, kT=64, split_k=1)
    assert torch.equal(
        launch_dense_exl3_exact_wire(x_bf, wire, su, sv, fmt_name="K2:mul1", plan=explicit_plan),
        launch_dense_exl3_exact_wire(
            x_bf, wire, su, sv, fmt_name="K2:mul1", plan=explicit_plan, allow_scratch=False
        ),
    )

    # 3. Explicit plan= with split_k > 1 stays inside split workspace even when 32 MiB allows larger chunk
    n_sp, k_sp, m_sp = 4096, 19968, 768
    t_sp = torch.randint(-32768, 32768, (k_sp // 16, n_sp // 16, 16 * spec.k2 // 2), device="cuda", dtype=torch.int16)
    w_sp = pack_exl3_exact_wire(t_sp, spec.k2)
    su_sp = torch.where(torch.rand(k_sp, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv_sp = torch.where(torch.rand(n_sp, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    x_sp = torch.randn(m_sp, k_sp, device="cuda", dtype=torch.bfloat16) * 0.2
    y_sp = launch_dense_exl3_exact_wire(
        x_sp, w_sp, su_sp, sv_sp, fmt_name="K2:mul1", plan=DenseExl3Plan("prefill", False, 64, 2)
    )
    y_sp_ref = launch_dense_exl3_exact_wire(
        x_sp, w_sp, su_sp, sv_sp, fmt_name="K2:mul1", allow_scratch=False
    )
    assert _rel_l2(y_sp, y_sp_ref) < 0.005

    # 4. Unequal panels (3200 -> 1280, 1280, 640) + multi-xh-chunk + strided out + mutated-input CUDA graph
    n3, k3, m3 = 3200, 19968, 2560
    t3 = torch.randint(-32768, 32768, (k3 // 16, n3 // 16, 16 * spec.k2 // 2), device="cuda", dtype=torch.int16)
    w3 = pack_exl3_exact_wire(t3, spec.k2)
    su3 = torch.where(torch.rand(k3, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv3 = torch.where(torch.rand(n3, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    b3 = torch.randn(n3, device="cuda", dtype=torch.bfloat16) * 0.1
    x3 = torch.randn(m3, k3, device="cuda", dtype=torch.bfloat16) * 0.2
    big = torch.full((m3, n3 + 256), -77.0, device="cuda", dtype=torch.bfloat16)
    strided = big[:, 128 : 128 + n3]
    launch_dense_exl3_exact_wire(x3, w3, su3, sv3, fmt_name="K2:mul1", bias=b3, out=strided)
    y3_fu = launch_dense_exl3_exact_wire(x3, w3, su3, sv3, fmt_name="K2:mul1", bias=b3, allow_scratch=False)
    assert (big[:, :128] == -77.0).all() and (big[:, 128 + n3 :] == -77.0).all()
    assert _rel_l2(strided, y3_fu) < 0.005

    y3_g = torch.empty((m3, n3), device="cuda", dtype=torch.bfloat16)
    launch_dense_exl3_exact_wire(x3, w3, su3, sv3, fmt_name="K2:mul1", bias=b3, out=y3_g)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch_dense_exl3_exact_wire(x3, w3, su3, sv3, fmt_name="K2:mul1", bias=b3, out=y3_g)
    # Mutate input in place before replay to prove graph executes on live inputs.
    x3.mul_(-0.75)
    y3_g.zero_()
    g.replay()
    torch.cuda.synchronize()
    y3_mut_ref = launch_dense_exl3_exact_wire(x3, w3, su3, sv3, fmt_name="K2:mul1", bias=b3, allow_scratch=False)
    assert _rel_l2(y3_g, y3_mut_ref) < 0.005

    # 5. Nonzero yh sub-chunk offset (sub0 > 0) + CUDA graph replay with mutated input
    n4, k4, m4 = 8192, 256, 4096
    xh_c4, max_yh4 = plan_dense_exl3_ws_chunks(m4, k4, n4)
    assert len(xh_c4) == 1 and max_yh4 < m4, f"Expected nonzero yh sub-chunk, got {xh_c4}, {max_yh4}"
    t4 = torch.randint(-32768, 32768, (k4 // 16, n4 // 16, 16 * spec.k2 // 2), device="cuda", dtype=torch.int16)
    w4 = pack_exl3_exact_wire(t4, spec.k2)
    su4 = torch.where(torch.rand(k4, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16)
    sv4 = torch.where(torch.rand(n4, device="cuda") > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    b4 = torch.randn(n4, device="cuda", dtype=torch.bfloat16) * 0.1
    x4 = torch.randn(m4, k4, device="cuda", dtype=torch.bfloat16) * 0.2
    y4_g = torch.empty((m4, n4), device="cuda", dtype=torch.bfloat16)
    launch_dense_exl3_exact_wire(x4, w4, su4, sv4, fmt_name="K2:mul1", bias=b4, out=y4_g)
    torch.cuda.synchronize()
    g4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g4):
        launch_dense_exl3_exact_wire(x4, w4, su4, sv4, fmt_name="K2:mul1", bias=b4, out=y4_g)
    x4.copy_(torch.randn_like(x4) * 0.2)
    y4_g.zero_()
    g4.replay()
    torch.cuda.synchronize()
    y4_ref = launch_dense_exl3_exact_wire(x4, w4, su4, sv4, fmt_name="K2:mul1", bias=b4, allow_scratch=False)
    assert _rel_l2(y4_g, y4_ref) < 0.005

    # 6. Strided 2D and transposed 3D inputs through humming_exl3_exact_gemm (bounded staging within 96 MiB)
    from ora_vllm.kernels.ops.exl3_exact import humming_exl3_exact_gemm

    x_padded = torch.randn(m, k + 16, device="cuda", dtype=torch.bfloat16) * 0.2
    x_strided_2d = x_padded[:, 4 : 4 + k]  # strided & non-16B-aligned
    y_strided_2d = humming_exl3_exact_gemm(x_strided_2d, wire, su, sv, bias=bias, fmt="K2:mul1")
    y_contig_ref = launch_dense_exl3_exact_wire(
        x_strided_2d.contiguous(), wire, su, sv, fmt_name="K2:mul1", bias=bias, allow_scratch=False
    )
    assert _rel_l2(y_strided_2d, y_contig_ref) < 0.005

    x_3d_t = torch.randn(32, 32, k, device="cuda", dtype=torch.bfloat16).transpose(0, 1) * 0.2
    y_3d_t = humming_exl3_exact_gemm(x_3d_t, wire, su, sv, bias=bias, fmt="K2:mul1")
    y_3d_ref = launch_dense_exl3_exact_wire(
        x_3d_t.contiguous().reshape(-1, k), wire, su, sv, fmt_name="K2:mul1", bias=bias, allow_scratch=False
    ).view(32, 32, n)
    assert _rel_l2(y_3d_t, y_3d_ref) < 0.005


@pytest.mark.parametrize("rate", [1.5, 2])
def test_exl3_padded_lm_head_tp1_vs_tp2_and_cudagraph_gpu(
    rate: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify padded EXL3 ParallelLMHead TP=1 vs TP=2 parity (K1.5 + K2), padded partition, chunked apply, and CUDA graphs."""
    from types import SimpleNamespace

    from gpu_helpers import _exl3_linear_ref_cpu

    from ora_vllm.kernels.formats.exl3 import pack_exl3_from_canonical_humming
    from ora_vllm.plugin import lm_head as lm_head_mod
    from ora_vllm.plugin.lm_head import OraExl3LMHeadMethod, resolve_lm_head_trellis_spec

    torch.manual_seed(2026)
    k2 = int(round(rate * 2))
    logical_n, padded_n, hidden = 704, 768, 512  # 704/2=352 (352%128==96 overlap [256,384) + 64 tail pad rows)
    cfg = {
        "quant_method": "ora",
        "ora_format_version": 1,
        "lm_head_trellis": {
            "logical_vocab_size": logical_n,
            "padded_vocab_size": padded_n,
            "padding_rows": padded_n - logical_n,
            "hidden_size": hidden,
            "rate": rate,
            "codebook": "mul1",
        },
    }
    trellis_spec = resolve_lm_head_trellis_spec(cfg, "lm_head")
    assert trellis_spec is not None and trellis_spec.exl3_spec.k2 == k2

    g_cpu = torch.Generator(device="cpu").manual_seed(55 + k2)
    trellis_i16 = torch.randint(-32768, 32768, (hidden // 16, padded_n // 16, 8 * k2), dtype=torch.int16, generator=g_cpu)
    w_global = trellis_i16.view(torch.int32).reshape(hidden // 16, (padded_n * k2) // 4).contiguous()
    ws_global = torch.ones((padded_n, 1), dtype=torch.float16)
    su_global = torch.where(torch.rand(hidden, generator=g_cpu) > 0.5, 1.0, -1.0).to(torch.float16)
    sv_global = torch.where(torch.rand(padded_n, generator=g_cpu) > 0.5, 1.0, -1.0).to(torch.float16) * 0.25
    sv_global[logical_n:] = 0.0  # Match padded lm_head_trellis convention (zeroed padding sv)

    def _build_head(start: int, end: int, part_size: int) -> tuple[torch.nn.Module, OraExl3LMHeadMethod]:
        qm = OraExl3LMHeadMethod(trellis_spec, prefix="lm_head")
        layer = torch.nn.Module()
        layer.org_vocab_size = logical_n
        layer.has_bias = False
        layer.shard_indices = SimpleNamespace(
            org_vocab_start_index=start, org_vocab_end_index=end, num_added_elements=0
        )
        with torch.device("cuda"):
            qm.create_weights(layer, hidden, [part_size], hidden, logical_n, torch.bfloat16)
        layer.weight.weight_loader(layer.weight, w_global)
        layer.weight_scale.weight_loader(layer.weight_scale, ws_global)
        layer.qtip_su.weight_loader(layer.qtip_su, su_global)
        layer.qtip_sv.weight_loader(layer.qtip_sv, sv_global)
        qm.process_weights_after_loading(layer)
        return layer, qm

    l_tp1, qm_tp1 = _build_head(0, logical_n, logical_n)
    l_r0, qm_r0 = _build_head(0, 352, 352)
    # Exercise padded partition (part_size=384 > logical_n=352, verifying zero-filled tail columns).
    l_r1, qm_r1 = _build_head(352, logical_n, 384)

    wire_full = pack_exl3_from_canonical_humming(w_global.cuda(), padded_n, hidden, rate)
    for m_tok in (1, 32):
        x = torch.randn(m_tok, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
        y_tp1 = qm_tp1.apply(l_tp1, x)
        y_r0 = qm_r0.apply(l_r0, x)
        y_r1 = qm_r1.apply(l_r1, x)
        assert y_tp1.is_contiguous() and y_r0.is_contiguous() and y_r1.is_contiguous()
        assert y_tp1.shape == (m_tok, logical_n)
        assert y_r0.shape == (m_tok, 352) and y_r1.shape == (m_tok, 384)
        assert torch.all(y_r1[:, 352:] == 0)
        y_tp2 = torch.cat([y_r0, y_r1[:, :352]], dim=-1)
        assert torch.equal(y_tp1, y_tp2), f"TP=1 vs TP=2 mismatch at rate={rate} M={m_tok}"

        # Independent CPU FP32 reference across full padded vocab (including overlap & tail rows).
        ref_full = _exl3_linear_ref_cpu(x, wire_full, su_global, sv_global, k2, "mul1").cuda()
        assert _rel_l2(y_tp1, ref_full[:, :logical_n]) < 0.015

    # Bounded-chunk path: force small temp cap so M=20 splits across multiple chunks cleanly,
    # and assert peak temporary allocation stays within one reused chunk buffer + Hadamard scratch.
    x_chunk = torch.randn(20, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    y_single = qm_tp1.apply(l_tp1, x_chunk).clone()
    cap_bytes = (padded_n * 2 + hidden * 2 + 4) * 6
    monkeypatch.setattr(lm_head_mod, "_LM_HEAD_TEMP_CAP_BYTES", cap_bytes)
    y_chunked = qm_tp1.apply(l_tp1, x_chunk)
    assert _rel_l2(y_chunked, y_single) < 1e-3
    assert torch.equal(y_chunked, qm_tp1.apply(l_tp1, x_chunk))
    # Measure peak temporary memory across 4 prefill chunks (chunk_m=32, M=128): reusing a single
    # padded logits buffer keeps peak temp <= cap_bytes + 32 KiB (double-buffering would exceed it).
    prefill_cap = (padded_n * 2 + hidden * 2 + 4) * 32
    monkeypatch.setattr(lm_head_mod, "_LM_HEAD_TEMP_CAP_BYTES", prefill_cap)
    x_big = torch.randn(128, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    warm = qm_tp1.apply(l_tp1, x_big)
    del warm
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y_big = qm_tp1.apply(l_tp1, x_big)
    torch.cuda.synchronize()
    after_bytes = torch.cuda.memory_allocated()
    peak_temp = torch.cuda.max_memory_allocated() - before_bytes - y_big.nbytes
    # Under compute-sanitizer memcheck, freed blocks stay quarantined in memory_allocated().
    if after_bytes == before_bytes + y_big.nbytes:
        assert peak_temp <= prefill_cap + 32 * 1024, (
            f"Chunked lm_head peak temp {peak_temp} B exceeded cap {prefill_cap} B"
        )
    del y_big, x_big
    monkeypatch.undo()

    # CUDA-graph capture & replay on rank 1 (exercises non-zero local_off=96 slice + padded zero tail).
    x_g = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    eager_r1 = qm_r1.apply(l_r1, x_g).clone()
    cap_out = torch.empty_like(eager_r1)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cap_out.copy_(qm_r1.apply(l_r1, x_g))
    cap_out.zero_()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_out, eager_r1)
