"""GPU tests for dense GGUF exact-wire kernels, INT8 scratch prefill, native C++ launcher, Q8 GEMV, and mixed QKV."""

from __future__ import annotations

import time

import pytest
import torch
from gpu_helpers import (
    _make_safe_gguf_blocks,
    _rel_l2,
)
from humming import dtypes
from humming.layer import HummingMethod
from humming.schema.humming import HummingInputSchema

from ora_vllm.kernels.exact_wire.dense import launch_dense_exact_wire
from ora_vllm.kernels.exact_wire.dense_ws import launch_dense_ws_prefill
from ora_vllm.kernels.exact_wire.native import ensure_ready as ensure_native_ready
from ora_vllm.kernels.exact_wire.q8_gemv import run_decode_gemv_q8
from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS, pack_exact_from_blocks
from ora_vllm.kernels.formats.schemas import (
    ModeloptBlockQuantWeightSchema,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



@pytest.mark.parametrize("fmt", sorted(EXACT_WIRE_SPECS))
def test_all_gguf_exact_wire_dense_gpu(fmt: str) -> None:
    torch.manual_seed(11)
    n, k = 512, 1024
    raw, ref_w = _make_safe_gguf_blocks(fmt, n, k, seed=11)
    wire, dscale = pack_exact_from_blocks(raw, fmt, n, k)
    for m in (1, 64):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
        y = launch_dense_exact_wire(x, wire, dscale, fmt_name=fmt, allow_scratch=False)
        ref = x.float() @ ref_w.T
        err = _rel_l2(y, ref)
        assert err < 0.015, f"{fmt} M={m} rel_L2={err}"


def test_strided_multipanel_ws_i8_python_cpp_and_cudagraph() -> None:
    """Verify multi-panel strided ws_i8 with unequal tail, sentinels, C++ launcher, and CUDA graph."""
    torch.manual_seed(3)
    ensure_native_ready()
    fmt = "IQ2_XS"
    wire_n, valid_n, k, m = 19968, 19904, 4096, 1024
    raw, ref_w_full = _make_safe_gguf_blocks(fmt, wire_n, k, seed=3)
    wire, dscale = pack_exact_from_blocks(raw, fmt, wire_n, k)
    ref_w = ref_w_full[:valid_n]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.2
    ref = x.float() @ ref_w.T

    left_pad, right_pad = 64, 128
    sentinel = -1234.0

    # 1. Python launch_dense_ws_prefill strided
    buf_py = torch.full((m, left_pad + valid_n + right_pad), sentinel, device="cuda", dtype=torch.bfloat16)
    dst_py = buf_py[:, left_pad : left_pad + valid_n]
    launch_dense_ws_prefill(x, wire, dscale, fmt_name=fmt, mode="int8", valid_n=valid_n, out=dst_py)
    assert _rel_l2(dst_py, ref) < 0.02
    assert (buf_py[:, :left_pad] == sentinel).all() and (buf_py[:, left_pad + valid_n :] == sentinel).all()

    # 2. C++ libora_vllm_launcher.so -> upstream humming::launch_kernel.out + cuMemcpy2DAsync
    from ora_vllm.kernels.exact_wire.native import (
        encode_allow_scratch_mode,
        encode_fmt_id,
        encode_prefill_mode_id,
        ensure_native_dense_plan,
    )

    dev_idx = int(x.device.index or 0)
    published = ensure_native_dense_plan(
        fmt=fmt,
        wire_n=wire_n,
        shape_k=k,
        valid_n=valid_n,
        has_bias=False,
        prefill_mode="int8",
        allow_scratch=True,
        device_index=dev_idx,
    )
    assert published, "Native C++ ws_i8 plan failed to publish"
    fmt_id = encode_fmt_id(fmt)
    pm_id = encode_prefill_mode_id("int8")
    sc_id = encode_allow_scratch_mode(True)
    assert torch.ops.ora_vllm.has_gguf_exact_dense_plan(
        dev_idx, fmt_id, wire_n, k, valid_n, False, pm_id, True
    )

    locks = torch.zeros((1024 * 1024,), dtype=torch.int32, device="cuda")
    buf_cpp = torch.full((m, left_pad + valid_n + right_pad), sentinel, device="cuda", dtype=torch.bfloat16)
    dst_cpp = buf_cpp[:, left_pad : left_pad + valid_n]
    torch.ops.ora_vllm.launch_gguf_exact_dense.out(
        x, wire, dscale, None, locks, fmt_id, pm_id, sc_id, valid_n, 0, dst_cpp
    )
    assert _rel_l2(dst_cpp, ref) < 0.02
    assert (buf_cpp[:, :left_pad] == sentinel).all() and (buf_cpp[:, left_pad + valid_n :] == sentinel).all()

    # 3. CUDA graph capture and replay of C++ strided multi-panel ws_i8!
    dst_cpp.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.ora_vllm.launch_gguf_exact_dense.out(
            x, wire, dscale, None, locks, fmt_id, pm_id, sc_id, valid_n, 0, dst_cpp
        )
    dst_cpp.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert _rel_l2(dst_cpp, ref) < 0.02
    assert (buf_cpp[:, :left_pad] == sentinel).all() and (buf_cpp[:, left_pad + valid_n :] == sentinel).all()


def test_native_cpp_launcher_host_dispatch_overhead() -> None:
    """Verify eager C++ launcher warm host dispatch completes well under Python wrapper cost."""
    from ora_vllm.kernels.exact_wire.native import (
        encode_allow_scratch_mode,
        encode_fmt_id,
        encode_prefill_mode_id,
    )

    ensure_native_ready()
    fmt = "IQ2_XS"
    n, k = 4096, 4096
    raw, _ = _make_safe_gguf_blocks(fmt, n, k, seed=7)
    wire, dscale = pack_exact_from_blocks(raw, fmt, n, k)
    x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((1, n), device="cuda", dtype=torch.bfloat16)
    locks = torch.zeros((1024 * 1024,), dtype=torch.int32, device="cuda")
    fmt_id = encode_fmt_id(fmt)
    pm_id = encode_prefill_mode_id("bf16")
    sc_id = encode_allow_scratch_mode(None)

    for _ in range(10):
        torch.ops.ora_vllm.launch_gguf_exact_dense.out(
            x, wire, dscale, None, locks, fmt_id, pm_id, sc_id, n, 0, out
        )
    torch.cuda.synchronize()

    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.ops.ora_vllm.launch_gguf_exact_dense.out(
            x, wire, dscale, None, locks, fmt_id, pm_id, sc_id, n, 0, out
        )
    host_us = (time.perf_counter() - t0) * 1e6 / iters
    torch.cuda.synchronize()
    assert host_us <= 150.0, f"Eager C++ host dispatch too slow: {host_us:.1f} us"


def test_q8_shared_wire_parity_with_upstream_humming() -> None:
    """DecodeGemvQ8Kernel consumes unmodified upstream 0.1.19 Q8_0 wire bit-for-bit."""
    torch.manual_seed(5)
    n, k = 1024, 2048
    nb = k // 32
    raw_s = torch.randn(n, nb, device="cuda", dtype=torch.float16) * 0.05
    raw_q = torch.randint(-127, 128, (n, nb, 32), device="cuda", dtype=torch.int8)
    raw_q8 = torch.cat([raw_s.view(torch.uint8).reshape(n, nb, 2), raw_q.view(torch.uint8)], dim=-1).reshape(n, nb * 34)
    ref_w = (raw_q.float() * raw_s.float().unsqueeze(-1)).reshape(n, k)

    q8_schema = ModeloptBlockQuantWeightSchema(block_format="Q8_0")
    h_ws, h_tensors = q8_schema.convert_humming({"weight": raw_q8}, [n], [k], torch.bfloat16)
    sub = torch.nn.Module()
    sub.weight = torch.nn.Parameter(h_tensors["weight"], requires_grad=False)
    sub.weight_scale = torch.nn.Parameter(h_tensors["weight_scale"], requires_grad=False)
    sub.locks = torch.nn.Parameter(torch.zeros((1024 * 1024,), dtype=torch.int32, device="cuda"), requires_grad=False)
    HummingMethod.prepare_layer_meta(
        sub, shape_n=n, shape_k=k, weight_schema=h_ws,
        input_schema=HummingInputSchema(a_dtype=dtypes.bfloat16), torch_dtype=torch.bfloat16,
    )
    HummingMethod.transform_humming_layer(sub)

    for m in (1, 4, 8):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        ref = x.float() @ ref_w.T
        y_up = HummingMethod.forward_layer(sub, x)
        y_q8 = run_decode_gemv_q8(x, sub.weight, sub.weight_scale)
        assert _rel_l2(y_up, ref) < 0.01
        assert _rel_l2(y_q8, ref) < 0.01


def test_mixed_qkv_segmented_linear_m1_m8_m9_m128() -> None:
    """Mixed QKV (IQ2_XS Q + Q8_0 K/V) segmented linear across M=1, 8, 9, 128."""
    from ora_vllm.plugin.linear import OraLinearMethod
    from ora_vllm.plugin.recipe import ExactWireGgufSpec, HummingBlockSpec

    torch.manual_seed(9)
    k = 2048
    nq, nk, nv = 1024, 256, 256
    raw_q, ref_q = _make_safe_gguf_blocks("IQ2_XS", nq, k, seed=91)
    nb = k // 32
    s_k = torch.randn(nk, nb, device="cuda", dtype=torch.float16) * 0.05
    q_k = torch.randint(-127, 128, (nk, nb, 32), device="cuda", dtype=torch.int8)
    raw_k = torch.cat([s_k.view(torch.uint8).reshape(nk, nb, 2), q_k.view(torch.uint8)], dim=-1).reshape(nk, nb * 34)
    ref_k = (q_k.float() * s_k.float().unsqueeze(-1)).reshape(nk, k)
    s_v = torch.randn(nv, nb, device="cuda", dtype=torch.float16) * 0.05
    q_v = torch.randint(-127, 128, (nv, nb, 32), device="cuda", dtype=torch.int8)
    raw_v = torch.cat([s_v.view(torch.uint8).reshape(nv, nb, 2), q_v.view(torch.uint8)], dim=-1).reshape(nv, nb * 34)
    ref_v = (q_v.float() * s_v.float().unsqueeze(-1)).reshape(nv, k)
    ref_w = torch.cat([ref_q, ref_k, ref_v], dim=0)

    class _FakeQKV(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = "test.layers.0.self_attn.qkv_proj"
            self.tp_size = 1
            self.tp_rank = 0
            self.num_kv_head_replicas = 1

    # Pretend QKVParallelLinear shard_ids via method subclass or MergedColumnParallelLinear ids (0, 1, 2)
    layer = _FakeQKV()
    method = OraLinearMethod(
        [
            ("q_proj", ExactWireGgufSpec("IQ2_XS")),
            ("k_proj", HummingBlockSpec("Q8_0")),
            ("v_proj", HummingBlockSpec("Q8_0")),
        ],
        prefix=layer.prefix,
    )
    # Create weights using explicit partition sizes; MergedColumnParallelLinear uses shard_ids 0,1,2
    # Patch _layer_shard_ids for fake layer by passing 3 partitions as MergedColumnParallelLinear
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    layer.__class__ = type("_FakeMerged", (MergedColumnParallelLinear,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
    layer.tp_size = 1
    layer.tp_rank = 0
    method.create_weights(layer, k, [nq, nk, nv], k, nq + nk + nv, torch.bfloat16)
    layer.cuda()
    assert len(method.segments) == 2  # Q (IQ2_XS) + merged KV (Q8_0)!
    layer.weight.weight_loader(layer.weight, raw_q, 0)
    layer.weight.weight_loader(layer.weight, raw_k, 1)
    layer.weight.weight_loader(layer.weight, raw_v, 2)
    method.process_weights_after_loading(layer)

    for m in (1, 8, 9, 128):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.25
        y = method.apply(layer, x)
        ref = x.float() @ ref_w.T
        assert _rel_l2(y, ref) < 0.015, f"Mixed QKV M={m} failed"
