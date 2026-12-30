"""GPU tests for GGUF row-gather embeddings and direct UVA host-RAM embedding offload."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _make_safe_gguf_blocks,
    _rel_l2,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



@pytest.mark.parametrize(
    "fmt",
    [
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q8_0",
        "Q2_0",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_NL",
        "IQ4_XS",
        "MXFP4",
    ],
)
def test_gguf_embedding_row_gather_and_cudagraph(fmt: str) -> None:
    """Verify every GPU-native GGUF embedding format decodes accurately inside CUDA graph capture."""
    import numpy as np
    from gguf import quants

    from ora_vllm.kernels.formats._specs.gguf_specs import LATTICES, prewarm_gguf_spec_luts
    from ora_vllm.plugin.embedding import gguf_embedding_op

    torch.manual_seed(21)
    vocab, hidden = 256, 512
    prewarm_gguf_spec_luts(torch.device("cuda"))
    if fmt == "Q8_0":
        nb = hidden // 32
        s = torch.randn(vocab, nb, device="cuda", dtype=torch.float16) * 0.05
        q = torch.randint(-127, 128, (vocab, nb, 32), device="cuda", dtype=torch.int8)
        raw = torch.cat([s.view(torch.uint8).reshape(vocab, nb, 2), q.view(torch.uint8)], dim=-1).reshape(vocab, nb * 34)
        ref_w = (q.float() * s.float().unsqueeze(-1)).reshape(vocab, hidden)
    elif fmt == "Q2_0":
        nb = hidden // 64
        s = torch.randn(vocab, nb, device="cuda", dtype=torch.float16) * 0.05
        u = torch.randint(0, 4, (vocab, nb, 16, 4), device="cuda", dtype=torch.uint8)
        qs = u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)
        raw = torch.cat([s.view(torch.uint8).reshape(vocab, nb, 2), qs], dim=-1).reshape(vocab, nb * 18)
        ref_w = ((u.reshape(vocab, nb, 64).float() - 1.0) * s.float().unsqueeze(-1)).reshape(vocab, hidden)
    elif fmt in LATTICES:
        # Independent gguf.quants CPU oracle (never circular through LatticeFormat.dequantize).
        raw, _ = _make_safe_gguf_blocks(fmt, vocab, hidden, seed=21)
        cls = getattr(quants, fmt)
        cls.init_grid()
        ref_np = np.array(
            cls.dequantize_blocks(raw.cpu().numpy().reshape(-1, LATTICES[fmt].block_bytes)),
            dtype=np.float32,
        )
        ref_w = torch.from_numpy(ref_np).reshape(vocab, hidden).cuda()
    else:
        raw, ref_w = _make_safe_gguf_blocks(fmt, vocab, hidden, seed=21)

    ids = torch.randint(0, vocab, (4, 16), device="cuda", dtype=torch.long)
    out = gguf_embedding_op(raw, ids, fmt, hidden, 0)
    ref = ref_w.index_select(0, ids.reshape(-1)).reshape(4, 16, hidden)
    assert _rel_l2(out, ref) < 0.015
    if fmt in LATTICES:
        out_f32 = gguf_embedding_op(raw, ids, fmt, hidden, 2)
        assert torch.equal(out_f32, ref), f"{fmt} GPU lattice decode not bit-exact vs gguf.quants"

    # Verify CUDA-graph capture and replay with mutated token IDs (zero host-to-device copies).
    buf = torch.empty_like(out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        buf.copy_(gguf_embedding_op(raw, ids, fmt, hidden, 0))
    buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, out)

    ids.copy_(torch.randint(0, vocab, (4, 16), device="cuda", dtype=torch.long))
    expected_mut = gguf_embedding_op(raw, ids, fmt, hidden, 0)
    buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, expected_mut)


def test_host_embedding_direct_uva_zero_vram_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    """ORA_HOST_EMBEDDING=1 allocates untied BF16 embedding directly in pinned host RAM (0 B VRAM peak)."""
    from ora_vllm.plugin.embedding import _HostUnquantizedEmbeddingMethod
    from ora_vllm.plugin.uva import uva_available

    if not uva_available():
        pytest.skip("UVA unavailable on this device")

    monkeypatch.setenv("ORA_HOST_EMBEDDING", "1")
    vocab, hidden = 65536, 1024  # 128 MiB BF16 table — unmistakable if allocated on GPU
    layer = torch.nn.Module()
    layer.prefix = "model.embed_tokens"
    method = _HostUnquantizedEmbeddingMethod()

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    before_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.device("cuda"):
        method.create_weights(layer, hidden, [vocab], hidden, vocab, torch.bfloat16)
    peak_delta = torch.cuda.max_memory_allocated() - before_alloc
    assert getattr(layer.weight, "_vllm_is_uva_offloaded", False)
    assert getattr(layer.weight, "output_dim", None) == 0
    assert getattr(layer.weight, "input_dim", None) == 1
    assert peak_delta < 4 * 1024 * 1024, f"Expected ~0 B VRAM peak, got {peak_delta / (1024 * 1024):.1f} MiB"

    src = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    layer.weight._ora_host_embed_cpu.copy_(src)
    ids = torch.tensor([0, 17, 4095, 65535], device="cuda", dtype=torch.long)
    got = method.embedding(layer, ids)
    ref = src.index_select(0, ids.cpu()).cuda()
    assert torch.equal(got, ref)

    # CUDA-graph replay of UVA embedding gather
    buf = torch.empty_like(got)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        buf.copy_(method.embedding(layer, ids))
    buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(buf, ref)


@pytest.mark.parametrize("use_uva", [False, True])
def test_had128_iq2_xxs_embedding_cudagraph_and_uva_gpu(
    monkeypatch: pytest.MonkeyPatch, use_uva: bool
) -> None:
    """Verify HAD128_IQ2_XXS embedding matches independent gguf.quants + FWHT-128 + su under CUDA graphs and UVA."""
    import numpy as np
    from gguf import quants
    from gpu_helpers import _fwht128_rows_f32

    from ora_vllm.kernels.formats._specs.gguf_specs import LATTICES
    from ora_vllm.plugin.embedding import OraGGUFEmbeddingMethod
    from ora_vllm.plugin.uva import uva_available

    if use_uva and not uva_available():
        pytest.skip("UVA unavailable on this device")

    monkeypatch.setenv("ORA_HOST_EMBEDDING", "1" if use_uva else "0")
    vocab, hidden = 256, 512
    spec = {
        "ggml_type": 16,
        "ggml_type_name": "HAD128_IQ2_XXS",
        "base_ggml_type_name": "IQ2_XXS",
        "had128": True,
        "su_tensor": "model.language_model.embed_tokens.had128_su",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "row_bytes": (hidden // 256) * LATTICES["IQ2_XXS"].block_bytes,
        "shape": [vocab, hidden],
    }
    raw_gpu, _ = _make_safe_gguf_blocks("IQ2_XXS", vocab, hidden, seed=88)
    su_cpu = torch.where(torch.arange(hidden) % 3 == 0, -1.0, 1.0).to(torch.float16)

    # Independent CPU FP32 oracle: gguf.quants.IQ2_XXS -> FWHT-128 -> * su -> BF16
    quants.IQ2_XXS.init_grid()
    ref_raw = torch.from_numpy(
        np.array(
            quants.IQ2_XXS.dequantize_blocks(
                raw_gpu.cpu().numpy().reshape(-1, LATTICES["IQ2_XXS"].block_bytes)
            ),
            dtype=np.float32,
        )
    ).reshape(vocab, hidden)
    ref_table = (_fwht128_rows_f32(ref_raw) * su_cpu.float()).to(torch.bfloat16).cuda()

    layer = torch.nn.Module()
    layer.prefix = "model.embed_tokens"
    method = OraGGUFEmbeddingMethod(spec, prefix="model.embed_tokens")
    with torch.device("cuda"):
        method.create_weights(layer, hidden, [vocab], hidden, vocab, torch.bfloat16)
    if use_uva:
        assert getattr(layer.weight, "_vllm_is_uva_offloaded", False)
    layer.weight.weight_loader(layer.weight, raw_gpu.cpu() if use_uva else raw_gpu)
    assert not getattr(layer.had128_su, "_vllm_is_uva_offloaded", False)
    layer.had128_su.weight_loader(layer.had128_su, su_cpu)
    method.process_weights_after_loading(layer)

    ids = torch.tensor([[0, 17, 128, 255], [3, 64, 199, 254]], device="cuda", dtype=torch.long)
    got = method.embedding(layer, ids)
    ref = ref_table.index_select(0, ids.reshape(-1)).reshape(2, 4, hidden)
    assert _rel_l2(got, ref) < 1e-4

    # CUDA-graph capture + replay with mutated token IDs
    buf = torch.empty_like(got)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        buf.copy_(method.embedding(layer, ids))
    ids.copy_(torch.tensor([[255, 1, 2, 3], [127, 128, 129, 130]], device="cuda", dtype=torch.long))
    ref2 = ref_table.index_select(0, ids.reshape(-1)).reshape(2, 4, hidden)
    buf.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert _rel_l2(buf, ref2) < 1e-4
