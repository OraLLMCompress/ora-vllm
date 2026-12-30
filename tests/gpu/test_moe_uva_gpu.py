"""GPU tests for split GPU+UVA GGUF and EXL3 MoE parity, CUDA-graph replay, and budgeted plugin flow."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _make_safe_gguf_blocks,
)

from ora_vllm.kernels.formats.schemas import (
    ModeloptBlockQuantWeightSchema,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



@pytest.mark.parametrize("activation,fmt", [("silu", "IQ1_S"), ("clamped_relu2", "IQ2_XXS")])
def test_moe_split_gpu_uva_gguf_parity_and_cudagraph(activation: str, fmt: str) -> None:
    """Split GPU+UVA GgufExactMoeExperts is bit-equal to full-GPU across decode/grouped/prefill, reload, and CUDA graphs."""
    from ora_vllm.kernels.exact_wire.moe import GgufExactMoeExperts, GgufExactMoeWorkspace
    from ora_vllm.kernels.formats.gguf.exact_wire import pack_moe_exact_wire
    from ora_vllm.plugin.uva import pack_moe_exact_wire_chunked, uva_available, uva_wire_summary

    if not uva_available():
        pytest.skip("UVA unavailable on this device")

    torch.manual_seed(91)
    e_cnt, hidden, inter, topk = 8, 512, 512, 2
    w13_n = (2 * inter) if activation == "silu" else inter
    clamp = 7.0 if activation == "clamped_relu2" else 0.0
    raw13 = torch.stack([_make_safe_gguf_blocks(fmt, w13_n, hidden, seed=100 + e)[0] for e in range(e_cnt)], dim=0)
    raw2 = torch.stack([_make_safe_gguf_blocks(fmt, hidden, inter, seed=200 + e)[0] for e in range(e_cnt)], dim=0)

    w13_full, ds13_full = pack_moe_exact_wire(raw13, fmt)
    w2_full, ds2_full = pack_moe_exact_wire(raw2, fmt)
    ref_mod = GgufExactMoeExperts(
        fmt_13=fmt, fmt_2=fmt, wire13=w13_full, dscale13=ds13_full, wire2=w2_full, dscale2=ds2_full,
        hidden=hidden, inter=inter, num_experts=e_cnt, clamp_limit=clamp, activation=activation,  # type: ignore[arg-type]
    )

    schema = ModeloptBlockQuantWeightSchema(block_format=fmt)
    gpu_ids = (0, 3, 5)
    p13 = pack_moe_exact_wire_chunked(
        family="gguf", schema=schema, raw_tensors={"weight": raw13.cpu()},
        shape_n=w13_n, shape_k=hidden, device=torch.device("cuda"), gpu_experts=gpu_ids, chunk_experts=3,
    )
    p2 = pack_moe_exact_wire_chunked(
        family="gguf", schema=schema, raw_tensors={"weight": raw2.cpu()},
        shape_n=hidden, shape_k=inter, device=torch.device("cuda"), gpu_experts=gpu_ids, chunk_experts=3,
    )
    assert p13.wire.shape[0] == len(gpu_ids) and p13.wire_uva is not None and p13.wire_uva.shape[0] == e_cnt - len(gpu_ids)
    assert p13.gpu_experts == gpu_ids
    split_mod = GgufExactMoeExperts(
        fmt_13=fmt, fmt_2=fmt, wire13=p13.wire, dscale13=p13.dscale, wire2=p2.wire, dscale2=p2.dscale,
        hidden=hidden, inter=inter, num_experts=e_cnt, clamp_limit=clamp, activation=activation,  # type: ignore[arg-type]
        wire13_uva=p13.wire_uva, wire13_gpu_experts=p13.gpu_experts,
        wire2_uva=p2.wire_uva, wire2_gpu_experts=p2.gpu_experts,
    )

    # state_dict safety: ptrs non-persistent, gpu_experts persisted, assign=True blocked,
    # same-placement reload succeeds, different-placement reload fails atomically.
    sd = split_mod.state_dict()
    assert "wire13_ptrs" not in sd and "wire2_ptrs" not in sd
    assert "wire13_uva" in sd and "wire13_gpu_experts" in sd
    uva_cnt, uva_bytes = uva_wire_summary(split_mod)
    assert uva_cnt == 2 and uva_bytes > 0
    with pytest.raises(ValueError, match="assign=True"):
        split_mod.load_state_dict(sd, strict=False, assign=True)
    # Same-placement reload with a fresh state_dict succeeds cleanly
    sd_fresh = split_mod.state_dict()
    split_mod.load_state_dict(sd_fresh, strict=True, assign=False)
    # Mismatched placement reload is rejected BEFORE mutating live buffers
    bad_sd = dict(sd)
    bad_sd["wire13_gpu_experts"] = torch.tensor([1, 2, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="split expert placement"):
        split_mod.load_state_dict(bad_sd, strict=True, assign=False)

    for m in (1, 4, 16, 128, 1024):
        xm = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.3
        ids = torch.stack(
            [
                torch.tensor([gpu_ids[i % len(gpu_ids)] for i in range(m)], device="cuda", dtype=torch.int32),
                torch.tensor([(i * 2 + 1) % e_cnt for i in range(m)], device="cuda", dtype=torch.int32),
            ],
            dim=1,
        )
        wts = torch.full((m, topk), 0.5, device="cuda", dtype=torch.float32)
        assert torch.equal(split_mod(xm, ids, wts), ref_mod(xm, ids, wts)), f"split mismatch at M={m}"

    # CUDA graph capture & replay on split GPU+UVA layer including dynamic expert-ID mutation between replays
    x_g = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16) * 0.3
    ids_g = torch.tensor([[0, 1], [3, 2], [5, 6], [4, 7]], device="cuda", dtype=torch.int32)
    wts_g = torch.full((4, 2), 0.5, device="cuda", dtype=torch.float32)
    ws = GgufExactMoeWorkspace.allocate(
        hidden=hidden, inter=inter, topk=topk, e_local=e_cnt, max_tokens=4,
        device=x_g.device, activation=activation,  # type: ignore[arg-type]
    )
    eager = split_mod(x_g, ids_g, wts_g, workspace=ws)
    cap_out = torch.empty_like(eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap_out.copy_(split_mod(x_g, ids_g, wts_g, workspace=ws))
    cap_out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_out, eager)
    # Mutate routed IDs in-place (swap GPU vs UVA experts) and replay same graph
    ids_g.copy_(torch.tensor([[7, 5], [2, 0], [1, 3], [6, 4]], device="cuda", dtype=torch.int32))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cap_out, ref_mod(x_g, ids_g, wts_g))

    # Post-capture in-place reload with DIFFERENT weights + allocator churn must preserve pointer-table
    # addresses so the already-captured CUDA graph reads the new weights cleanly with zero UAF.
    import copy

    p13_addr = int(split_mod.wire13_ptrs.data_ptr())
    p2_addr = int(split_mod.wire2_ptrs.data_ptr())
    split_mod.to("cuda")
    assert int(split_mod.wire13_ptrs.data_ptr()) == p13_addr and int(split_mod.wire2_ptrs.data_ptr()) == p2_addr
    with pytest.raises(RuntimeError, match="deepcopy"):
        copy.deepcopy(split_mod)

    raw13_new = torch.stack([_make_safe_gguf_blocks(fmt, w13_n, hidden, seed=500 + e)[0] for e in range(e_cnt)], dim=0)
    raw2_new = torch.stack([_make_safe_gguf_blocks(fmt, hidden, inter, seed=600 + e)[0] for e in range(e_cnt)], dim=0)
    p13_n = pack_moe_exact_wire_chunked(
        family="gguf", schema=schema, raw_tensors={"weight": raw13_new.cpu()},
        shape_n=w13_n, shape_k=hidden, device=torch.device("cuda"), gpu_experts=gpu_ids, chunk_experts=3,
    )
    p2_n = pack_moe_exact_wire_chunked(
        family="gguf", schema=schema, raw_tensors={"weight": raw2_new.cpu()},
        shape_n=hidden, shape_k=inter, device=torch.device("cuda"), gpu_experts=gpu_ids, chunk_experts=3,
    )
    split_new = GgufExactMoeExperts(
        fmt_13=fmt, fmt_2=fmt, wire13=p13_n.wire, dscale13=p13_n.dscale, wire2=p2_n.wire, dscale2=p2_n.dscale,
        hidden=hidden, inter=inter, num_experts=e_cnt, clamp_limit=clamp, activation=activation,  # type: ignore[arg-type]
        wire13_uva=p13_n.wire_uva, wire13_gpu_experts=p13_n.gpu_experts,
        wire2_uva=p2_n.wire_uva, wire2_gpu_experts=p2_n.gpu_experts,
    )
    split_mod.load_state_dict(split_new.state_dict(), strict=True, assign=False)
    assert int(split_mod.wire13_ptrs.data_ptr()) == p13_addr and int(split_mod.wire2_ptrs.data_ptr()) == p2_addr
    del split_new, p13_n, p2_n
    # Allocator churn to expose any freed pointer table
    churn = [torch.full((64,), 0xDEAD, dtype=torch.int64, device="cuda") for _ in range(32)]
    del churn
    torch.cuda.synchronize()
    cap_out.zero_()
    g.replay()
    torch.cuda.synchronize()
    eager_after = split_mod(x_g, ids_g, wts_g, workspace=ws)
    assert torch.equal(cap_out, eager_after)
    assert not torch.equal(eager_after, ref_mod(x_g, ids_g, wts_g))


def test_moe_split_gpu_uva_exl3_parity_and_budgeted_plugin_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split GPU+UVA EXL3 (including shared 1D su & uniform plugin), GGUF 3-layer budget + retry, and bucketed parity."""
    from humming import dtypes as fmt_dtypes
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    from ora_vllm.kernels.exact_wire.moe import Exl3ExactMoeExperts
    from ora_vllm.kernels.formats.exl3 import pack_exl3_from_canonical_humming
    from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec
    from ora_vllm.plugin.moe import (
        OraExactWireMoEMethod,
        OraExpertBucketsMoEMethod,
        _moe_sublayer_wire_and_meta_bytes,
    )
    from ora_vllm.plugin.moe.budget import MoeVramBudget
    from ora_vllm.plugin.recipe import ExactWireExl3Spec, ExactWireGgufSpec
    from ora_vllm.plugin.uva import pack_moe_exact_wire_chunked, uva_available

    if not uva_available():
        pytest.skip("UVA unavailable on this device")
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))

    # 1. Split GPU+UVA EXL3 via pack_moe_exact_wire_chunked (including shared 1D qtip_su) + uniform plugin flow
    torch.manual_seed(92)
    e_cnt, hidden, inter, topk = 6, 512, 256, 2
    ex_schema = Exl3CheckpointSpec(b_dtype=fmt_dtypes.uint2, qtip_codebook="mcg")
    # Canonical humming int32 wire shape: (E, K // 16, (N * k2) // 4) with k2=4 for K2
    raw13_ex = torch.randint(-2**31, 2**31 - 1, (e_cnt, hidden // 16, (2 * inter) * 4 // 4), dtype=torch.int32)
    raw2_ex = torch.randint(-2**31, 2**31 - 1, (e_cnt, inter // 16, hidden * 4 // 4), dtype=torch.int32)
    su13_1d = torch.where(torch.randn(hidden) >= 0, 1.0, -1.0).half()  # shared 1D su
    sv13 = torch.where(torch.randn(e_cnt, 2 * inter) >= 0, 1.0, -1.0).half()
    su2 = torch.where(torch.randn(e_cnt, inter) >= 0, 1.0, -1.0).half()
    sv2 = torch.where(torch.randn(e_cnt, hidden) >= 0, 1.0, -1.0).half()
    ws13_unit = torch.ones((e_cnt, 2 * inter, 1), dtype=torch.float16)
    ws2_unit = torch.ones((e_cnt, hidden, 1), dtype=torch.float16)

    w13_full = pack_exl3_from_canonical_humming(raw13_ex.cuda(), 2 * inter, hidden, 2)
    w2_full = pack_exl3_from_canonical_humming(raw2_ex.cuda(), hidden, inter, 2)
    ref_ex = Exl3ExactMoeExperts(
        fmt_13="K2:mcg", fmt_2="K2:mcg", wire13=w13_full, su13=su13_1d.cuda(), sv13=sv13.cuda(),
        wire2=w2_full, su2=su2.cuda(), sv2=sv2.cuda(), hidden=hidden, inter=inter, num_experts=e_cnt,
        act_dtype=torch.bfloat16,
    )
    gpu_ids = (1, 4)
    p13_ex = pack_moe_exact_wire_chunked(
        family="exl3", schema=ex_schema,
        raw_tensors={"weight": raw13_ex, "weight_scale": ws13_unit, "qtip_su": su13_1d, "qtip_sv": sv13},
        shape_n=2 * inter, shape_k=hidden, device="cuda", gpu_experts=gpu_ids, chunk_experts=2,
    )
    p2_ex = pack_moe_exact_wire_chunked(
        family="exl3", schema=ex_schema,
        raw_tensors={"weight": raw2_ex, "weight_scale": ws2_unit, "qtip_su": su2, "qtip_sv": sv2},
        shape_n=hidden, shape_k=inter, device="cuda", gpu_experts=gpu_ids, chunk_experts=2,
    )
    assert p13_ex.su is not None and p13_ex.su.ndim == 1
    split_ex = Exl3ExactMoeExperts(
        fmt_13="K2:mcg", fmt_2="K2:mcg", wire13=p13_ex.wire, su13=p13_ex.su, sv13=p13_ex.sv,
        wire2=p2_ex.wire, su2=p2_ex.su, sv2=p2_ex.sv, hidden=hidden, inter=inter, num_experts=e_cnt,
        act_dtype=torch.bfloat16,
        wire13_uva=p13_ex.wire_uva, wire13_gpu_experts=p13_ex.gpu_experts,
        wire2_uva=p2_ex.wire_uva, wire2_gpu_experts=p2_ex.gpu_experts,
    )
    for m in (1, 4, 16, 128):
        xm = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
        ids = torch.tensor([[1, 2], [4, 0], [3, 5], [1, 4]] * ((m + 3) // 4), device="cuda", dtype=torch.int32)[:m]
        wts = torch.full((m, topk), 0.5, device="cuda", dtype=torch.float32)
        assert torch.equal(split_ex(xm, ids, wts), ref_ex(xm, ids, wts)), f"EXL3 split mismatch at M={m}"

    # Post-capture in-place reload + allocator churn on split EXL3 preserves pointer-table addresses
    from ora_vllm.kernels.exact_wire.moe import Exl3ExactMoeWorkspace

    ex_ws = Exl3ExactMoeWorkspace.allocate(
        hidden=hidden, inter=inter, topk=topk, e_local=e_cnt, max_tokens=4,
        device=torch.device("cuda"), act_dtype=torch.bfloat16, shared_su13=True,
    )
    x_eg = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    ids_eg = torch.tensor([[1, 2], [4, 0], [3, 5], [1, 4]], device="cuda", dtype=torch.int32)
    wts_eg = torch.full((4, topk), 0.5, device="cuda", dtype=torch.float32)
    ex_cap = torch.empty((4, hidden), device="cuda", dtype=torch.bfloat16)
    ex_p13_addr = int(split_ex.wire13_ptrs.data_ptr())
    ex_p2_addr = int(split_ex.wire2_ptrs.data_ptr())
    ex_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ex_g):
        ex_cap.copy_(split_ex(x_eg, ids_eg, wts_eg, workspace=ex_ws))
    split_ex.load_state_dict(split_ex.state_dict(), strict=True, assign=False)
    assert int(split_ex.wire13_ptrs.data_ptr()) == ex_p13_addr
    assert int(split_ex.wire2_ptrs.data_ptr()) == ex_p2_addr
    churn_ex = [torch.full((64,), 0xBEEF, dtype=torch.int64, device="cuda") for _ in range(32)]
    del churn_ex
    ex_cap.zero_()
    ex_g.replay()
    torch.cuda.synchronize()
    assert torch.equal(ex_cap, ref_ex(x_eg, ids_eg, wts_eg))

    # Uniform EXL3 through OraExactWireMoEMethod (verifies prewarm_tables fix & budgeted split end-to-end)
    ex_bpe13, _ = _moe_sublayer_wire_and_meta_bytes("exl3", ex_schema, 2 * inter, hidden, e_cnt)
    ex_bpe2, _ = _moe_sublayer_wire_and_meta_bytes("exl3", ex_schema, hidden, inter, e_cnt)
    ex_budget = MoeVramBudget((2 * (ex_bpe13 + ex_bpe2) + 4096) / (1024**3))
    ex_moe_cfg = FusedMoEConfig(
        num_experts=e_cnt, experts_per_token=2, hidden_dim=hidden, intermediate_size=inter,
        num_local_experts=e_cnt, num_logical_experts=e_cnt, activation=MoEActivation.SILU,
        device=torch.device("cuda"), routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    )
    ex_spec = ExactWireExl3Spec(ex_schema)
    ex_meth = OraExactWireMoEMethod(
        {"w13": ex_spec, "w2": ex_spec}, ex_moe_cfg, prefix="model.layers.0.mlp.experts", moe_vram_budget=ex_budget
    )
    ex_lyr = torch.nn.Module()
    with torch.device("cuda"):
        ex_meth.create_weights(ex_lyr, e_cnt, hidden, inter, torch.bfloat16, weight_loader=lambda *a, **kw: None)
    ex_lyr.w13_weight._ora_uva_cpu_backing.copy_(raw13_ex)
    ex_lyr.w13_weight_scale.data.copy_(ws13_unit.cuda())
    ex_lyr.w13_qtip_su.data.copy_(su13_1d.unsqueeze(0).expand(e_cnt, hidden).cuda())
    ex_lyr.w13_qtip_sv.data.copy_(sv13.cuda())
    ex_lyr.w2_weight._ora_uva_cpu_backing.copy_(raw2_ex)
    ex_lyr.w2_weight_scale.data.copy_(ws2_unit.cuda())
    ex_lyr.w2_qtip_su.data.copy_(su2.cuda())
    ex_lyr.w2_qtip_sv.data.copy_(sv2.cuda())
    ex_meth.process_weights_after_loading(ex_lyr)
    assert ex_budget.layers_split == 1 and ex_budget.gpu_experts_placed == 2
    x_ex = torch.randn(2, hidden, device="cuda", dtype=torch.bfloat16) * 0.25
    ids_ex = torch.tensor([[0, 3], [1, 5]], device="cuda", dtype=torch.int32)
    wts_ex = torch.full((2, 2), 0.5, device="cuda", dtype=torch.float32)
    assert torch.equal(ex_meth.apply(ex_lyr, x_ex, wts_ex, ids_ex), ref_ex(x_ex, ids_ex, wts_ex))

    # 2. End-to-end OraExactWireMoEMethod 3-layer budgeted packing + retry idempotency + bit-equal parity
    fmt = "Q1_0"
    e_n, h_n, i_n = 4, 512, 256
    schema = ModeloptBlockQuantWeightSchema(block_format=fmt)
    bpe13, _ = _moe_sublayer_wire_and_meta_bytes("gguf", schema, 2 * i_n, h_n, e_n)
    bpe2, _ = _moe_sublayer_wire_and_meta_bytes("gguf", schema, h_n, i_n, e_n)
    layer_bytes = e_n * (bpe13 + bpe2)
    budget = MoeVramBudget((1.5 * layer_bytes + 4096) / (1024**3))

    moe_cfg = FusedMoEConfig(
        num_experts=e_n, experts_per_token=2, hidden_dim=h_n, intermediate_size=i_n,
        num_local_experts=e_n, num_logical_experts=e_n, activation=MoEActivation.SILU,
        device=torch.device("cuda"), routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    )
    methods_and_layers = []
    ref_methods_and_layers = []
    for li in range(3):
        meth = OraExactWireMoEMethod(
            {"w13": ExactWireGgufSpec(fmt), "w2": ExactWireGgufSpec(fmt)},
            moe_cfg, prefix=f"model.layers.{li}.mlp.experts", moe_vram_budget=budget,
        )
        ref_meth = OraExactWireMoEMethod(
            {"w13": ExactWireGgufSpec(fmt), "w2": ExactWireGgufSpec(fmt)},
            moe_cfg, prefix=f"ref.layers.{li}.mlp.experts",
        )
        lyr, rlyr = torch.nn.Module(), torch.nn.Module()
        with torch.device("cuda"):
            meth.create_weights(lyr, e_n, h_n, i_n, torch.bfloat16, weight_loader=lambda *a, **kw: None)
            ref_meth.create_weights(rlyr, e_n, h_n, i_n, torch.bfloat16, weight_loader=lambda *a, **kw: None)
        assert getattr(lyr.w13_weight, "_ora_cpu_staged", False)
        r13 = torch.stack([_make_safe_gguf_blocks(fmt, 2 * i_n, h_n, seed=300 + 10 * li + e)[0] for e in range(e_n)], dim=0)
        r2 = torch.stack([_make_safe_gguf_blocks(fmt, h_n, i_n, seed=400 + 10 * li + e)[0] for e in range(e_n)], dim=0)
        lyr.w13_weight._ora_uva_cpu_backing.copy_(r13.cpu())
        lyr.w2_weight._ora_uva_cpu_backing.copy_(r2.cpu())
        rlyr.w13_weight.data.copy_(r13)
        rlyr.w2_weight.data.copy_(r2)
        methods_and_layers.append((meth, lyr))
        ref_methods_and_layers.append((ref_meth, rlyr))

    # Inject a one-shot failure via Ora's own seam on layer 0 (never monkey-patching stock vLLM).
    meth0 = methods_and_layers[0][0]
    orig_build = meth0._build_fused_moe_kernel
    failed_once = {"flag": False}

    def flaky_build(lyr_arg):
        if not failed_once["flag"]:
            failed_once["flag"] = True
            raise RuntimeError("injected transient kernel init failure")
        return orig_build(lyr_arg)

    monkeypatch.setattr(meth0, "_build_fused_moe_kernel", flaky_build)
    with pytest.raises(RuntimeError, match="injected transient"):
        meth0.process_weights_after_loading(methods_and_layers[0][1])
    assert budget.layers_full_gpu == 0 and budget.gpu_wire_bytes_placed == 0
    monkeypatch.setattr(meth0, "_build_fused_moe_kernel", orig_build)

    for (meth, lyr), (rmeth, rlyr) in zip(methods_and_layers, ref_methods_and_layers, strict=True):
        meth.process_weights_after_loading(lyr)
        rmeth.process_weights_after_loading(rlyr)

    assert (budget.layers_full_gpu, budget.layers_split, budget.layers_full_uva) == (1, 1, 1)
    assert methods_and_layers[0][1].exact_wire_experts.wire13_ptrs is None
    assert methods_and_layers[1][1].exact_wire_experts.wire13_ptrs is not None
    assert methods_and_layers[2][1].exact_wire_experts.wire13_ptrs is None
    assert getattr(methods_and_layers[2][1].exact_wire_experts.wire13, "_vllm_is_uva_offloaded", False)

    x_t = torch.randn(2, h_n, device="cuda", dtype=torch.bfloat16) * 0.2
    ids_t = torch.tensor([[0, 3], [1, 2]], device="cuda", dtype=torch.int32)
    wts_t = torch.full((2, 2), 0.5, device="cuda", dtype=torch.float32)
    for (meth, lyr), (rmeth, rlyr) in zip(methods_and_layers, ref_methods_and_layers, strict=True):
        assert torch.equal(meth.apply(lyr, x_t, wts_t, ids_t), rmeth.apply(rlyr, x_t, wts_t, ids_t))

    # 3. End-to-end OraExpertBucketsMoEMethod budgeted split: preserves bucket count AND bit-equal parity
    entry = {
        "formats": {"Q1_0": {"quant_algo": "Q1_0"}, "IQ2_XXS": {"quant_algo": "IQ2_XXS"}},
        "gate_proj": ["Q1_0", "Q1_0", "IQ2_XXS", "IQ2_XXS"],
        "up_proj": ["Q1_0", "Q1_0", "IQ2_XXS", "IQ2_XXS"],
        "down_proj": ["Q1_0", "IQ2_XXS", "Q1_0", "IQ2_XXS"],
    }
    schema_q1 = ModeloptBlockQuantWeightSchema(block_format="Q1_0")
    schema_iq2 = ModeloptBlockQuantWeightSchema(block_format="IQ2_XXS")
    q1_gu, _ = _moe_sublayer_wire_and_meta_bytes("gguf", schema_q1, i_n, h_n, 1)
    q1_dn, _ = _moe_sublayer_wire_and_meta_bytes("gguf", schema_q1, h_n, i_n, 1)
    iq2_dn, _ = _moe_sublayer_wire_and_meta_bytes("gguf", schema_iq2, h_n, i_n, 1)
    b_budget = MoeVramBudget((2 * q1_gu + q1_dn + 2 * q1_gu + iq2_dn + 4096) / (1024**3))
    bmeth = OraExpertBucketsMoEMethod(moe_cfg, "model.layers.0.mlp.experts", entry, moe_vram_budget=b_budget)
    bref = OraExpertBucketsMoEMethod(moe_cfg, "ref.layers.0.mlp.experts", entry)
    blyr, brlyr = torch.nn.Module(), torch.nn.Module()
    with torch.device("cuda"):
        bmeth.create_weights(blyr, e_n, h_n, i_n, torch.bfloat16)
        bref.create_weights(brlyr, e_n, h_n, i_n, torch.bfloat16)
    stream = []
    for e in range(e_n):
        for proj, (sn, sk) in (("gate_proj", (i_n, h_n)), ("up_proj", (i_n, h_n)), ("down_proj", (h_n, i_n))):
            f = entry[proj][e]
            blk, _ = _make_safe_gguf_blocks(f, sn, sk, seed=900 + e * 3 + len(proj))
            stream.append((f"{e}.{proj}.weight", blk.cpu()))
    list(bmeth.load_expert_weights(blyr, stream))
    list(bref.load_expert_weights(brlyr, [(k, v.cuda()) for k, v in stream]))
    bmeth.process_weights_after_loading(blyr)
    bref.process_weights_after_loading(brlyr)
    assert b_budget.layers_split == 1 and b_budget.gpu_experts_placed == 2 and b_budget.uva_experts_placed == 2
    # Bucket count MUST stay invariant (2 down_proj buckets, split internally via wire_ptrs)
    assert len(blyr.exact_wire_buckets._proj_meta["down_proj"]) == len(brlyr.exact_wire_buckets._proj_meta["down_proj"])
    assert torch.equal(bmeth.apply(blyr, x_t, wts_t, ids_t), bref.apply(brlyr, x_t, wts_t, ids_t))

    # Bucketed split post-capture reload preserves pointer-table addresses across replay + churn
    b_mod = blyr.exact_wire_buckets
    b_ptr_addrs = {
        f"{tag}_wire_ptrs": int(getattr(b_mod, f"{tag}_wire_ptrs").data_ptr())
        for proj in ("gate_proj", "up_proj", "down_proj")
        for _, _, tag in b_mod._proj_meta[proj]
        if getattr(b_mod, f"{tag}_wire_ptrs", None) is not None
    }
    assert b_ptr_addrs
    b_cap_out = torch.empty_like(x_t)
    bg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(bg):
        b_cap_out.copy_(bmeth.apply(blyr, x_t, wts_t, ids_t))
    b_mod.load_state_dict(b_mod.state_dict(), strict=True, assign=False)
    for k_ptr, addr in b_ptr_addrs.items():
        assert int(getattr(b_mod, k_ptr).data_ptr()) == addr
    b_cap_out.zero_()
    bg.replay()
    torch.cuda.synchronize()
    assert torch.equal(b_cap_out, bref.apply(brlyr, x_t, wts_t, ids_t))

    # 4. THP pinned host path (> 4 MiB wire) explicitly verifies THP registration + clean unregistration
    import gc
    import os

    import ora_vllm.plugin.uva as uva_mod

    gc.collect()
    active_before = uva_mod._THP_ACTIVE_COUNT
    leaked_before = len(uva_mod._LEAKED_THP_MAPPINGS)

    def _exercise_thp() -> None:
        big_n, big_k, big_e = 1024, 1024, 32  # ~5.3 MiB Q1_0 -> exercises mmap(MADV_HUGEPAGE) + cudaHostRegister
        big_raw = torch.stack(
            [_make_safe_gguf_blocks("Q1_0", big_n, big_k, seed=1100 + (e % 4))[0] for e in range(big_e)],
            dim=0,
        )
        big_res = pack_moe_exact_wire_chunked(
            family="gguf", schema=schema_q1, raw_tensors={"weight": big_raw.cpu()},
            shape_n=big_n, shape_k=big_k, device="cuda", gpu_experts=(0, 1),
        )
        assert big_res.wire_uva is not None and big_res.wire_uva.nbytes > 4 * 1024 * 1024
        assert getattr(big_res.wire_uva, "_vllm_is_uva_offloaded", False)
        assert getattr(big_res.wire_uva, "_ora_uva_thp", False)
        assert uva_mod._THP_ACTIVE_COUNT == active_before + 1

    _exercise_thp()
    torch.cuda.synchronize()
    gc.collect()
    # compute-sanitizer's libsanitizer-collection.so retains CPython frames for backtraces;
    # verify immediate GC unregistration whenever not running under NV sanitizer injection.
    if not os.environ.get("NV_SANITIZER_INJECTION_TRANSPORT_TYPE"):
        assert uva_mod._THP_ACTIVE_COUNT == active_before
    assert len(uva_mod._LEAKED_THP_MAPPINGS) == leaked_before
