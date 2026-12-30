"""End-to-end GPU tests for native ExLlamaV3 safetensors ingestion across dense, LM head, MoE, and UVA."""

from __future__ import annotations

import pytest
import torch
from gpu_helpers import (
    _exl3_linear_ref_cpu,
)

from ora_vllm.kernels.formats.exl3 import (
    pack_exl3_exact_wire,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")



def test_native_exl3_end_to_end_dense_lmhead_moe_and_uva(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end native ExLlamaV3 safetensors ingestion: dense (single/RowParallel TP=2/QKV TP=2/whole-fused/MergedColumn TP=2), ParallelLMHead TP=2, mixed-rate & TP=2 gated MoE with unequal gate/up suh (resident + UVA + DeepSeekV2 dispatch + CPU ref), and clamped_relu2 w1/w2 MoE."""
    from types import SimpleNamespace

    from safetensors.torch import load_file, save_file
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.models.utils import WeightsMapper
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    from ora_vllm.plugin.exl3_native import EXL3_MARKER_VALUES, OraExl3Config
    from ora_vllm.plugin.moe import OraExactWireMoEMethod, OraExpertBucketsMoEMethod

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))
    torch.manual_seed(2026)

    def _u32_i32(v: int) -> int:
        return v - (1 << 32) if v >= (1 << 31) else v

    def _mk_native(k: int, n: int, k2: int, mk: str | None) -> dict[str, torch.Tensor]:
        d = {
            "trellis": torch.randint(-32768, 32767, (k // 16, n // 16, 8 * k2), dtype=torch.int16),
            "suh": torch.where(torch.rand(k) > 0.5, 1.0, -1.0).to(torch.float16),
            "svh": (torch.where(torch.rand(n) > 0.5, 1.0, -1.0) * 0.25).to(torch.float16),
        }
        if mk is not None:
            d[mk] = torch.tensor(_u32_i32(EXL3_MARKER_VALUES[mk]), dtype=torch.int32)
        return d

    ckpt = tmp_path / "e2e_native_exl3"
    ckpt.mkdir()
    raw_tensors: dict[str, torch.Tensor] = {}

    # Dense: RowParallel TP=2 (o_proj K=512), QKV TP=2 (mixed codebooks: mcg/mul1/3inst),
    # whole-fused gate_up_proj (K=256, N=512), and ParallelLMHead TP=2 (N=512).
    defs: list[tuple[str, int, int, int, str | None]] = [
        ("model.layers.0.self_attn.o_proj", 512, 256, 5, "mul1"),
        ("model.layers.0.self_attn.q_proj", 256, 256, 4, "mcg"),
        ("model.layers.0.self_attn.k_proj", 256, 256, 6, "mul1"),
        ("model.layers.0.self_attn.v_proj", 256, 256, 8, None),
        ("model.layers.0.mlp.gate_up_proj", 256, 512, 5, "mul1"),
        ("lm_head", 256, 512, 8, "mul1"),
    ]
    # Layer 0: Mixed-rate gated MoE (E=4, H=256, I=256, unequal gate/up suh)
    e_cnt, h_dim, i_dim = 4, 256, 256
    l0_rates: dict[tuple[int, str], tuple[int, str]] = {}
    for e in range(e_cnt):
        g_k2, g_mk = (4, "mul1") if e < 2 else (6, "mcg")
        u_k2, u_mk = (5, "mul1") if e % 2 == 0 else (4, "mul1")
        d_k2, d_mk = (6, "mul1") if e < 3 else (4, None)
        l0_rates[(e, "gate_proj")] = (g_k2, g_mk or "3inst")
        l0_rates[(e, "up_proj")] = (u_k2, u_mk or "3inst")
        l0_rates[(e, "down_proj")] = (d_k2, d_mk or "3inst")
        defs.append((f"model.layers.0.mlp.experts.{e}.gate_proj", h_dim, i_dim, g_k2, g_mk))
        defs.append((f"model.layers.0.mlp.experts.{e}.up_proj", h_dim, i_dim, u_k2, u_mk))
        defs.append((f"model.layers.0.mlp.experts.{e}.down_proj", i_dim, h_dim, d_k2, d_mk))
    # Layer 1: Gated MoE at TP=2 (H=512, global I=512 -> local I=256) with genuinely DIFFERENT gate/up suh
    for e in range(e_cnt):
        defs.append((f"model.layers.1.mlp.experts.{e}.gate_proj", 512, 512, 5, "mul1"))
        defs.append((f"model.layers.1.mlp.experts.{e}.up_proj", 512, 512, 5, "mul1"))
        defs.append((f"model.layers.1.mlp.experts.{e}.down_proj", 512, 512, 4, "mcg"))
    # Layer 2: Non-gated clamped_relu2 MoE (w1/w2, H=256, I=256)
    for e in range(e_cnt):
        defs.append((f"model.layers.2.mlp.experts.{e}.w1", 256, 256, 5, "mul1"))
        defs.append((f"model.layers.2.mlp.experts.{e}.w2", 256, 256, 4, "mcg"))

    for pfx, k, n, k2, mk in defs:
        for sfx, t in _mk_native(k, n, k2, mk).items():
            raw_tensors[f"{pfx}.{sfx}"] = t
    # Guarantee layer 1 gate.suh != up.suh on every expert (matches real ExLlamaV3 files).
    for e in range(e_cnt):
        raw_tensors[f"model.layers.1.mlp.experts.{e}.up_proj.suh"] = -raw_tensors[
            f"model.layers.1.mlp.experts.{e}.gate_proj.suh"
        ]

    sf_path = ckpt / "model.safetensors"
    save_file(raw_tensors, str(sf_path))
    loaded_disk = load_file(str(sf_path))
    dev = torch.device("cuda", torch.cuda.current_device())

    def _fresh_rank_cfg(model_mapper: WeightsMapper | None = None):
        cfg = OraExl3Config.from_config({"quant_method": "exl3"})
        cfg.maybe_update_config(str(ckpt), hf_config=SimpleNamespace(tie_word_embeddings=False))
        if model_mapper is not None:
            cfg.apply_vllm_mapper(model_mapper)
            comb = model_mapper | cfg.get_checkpoint_weight_mapper()
        else:
            comb = cfg.get_checkpoint_weight_mapper()
        return cfg, list(comb.apply(loaded_disk.items()))

    # 1. RowParallelLinear TP=2 (o_proj: K=512 -> local K=256 per rank, sum matches CPU ref)
    x_row = torch.randn(16, 512, device=dev, dtype=torch.bfloat16) * 0.25
    y_row_sum = torch.zeros((16, 256), dtype=torch.float32)
    for rank in (0, 1):
        qc_r, stream_r = _fresh_rank_cfg()
        mapped_r = dict(stream_r)
        o_mod = torch.nn.Module()
        o_mod.__class__ = type("FakeRow", (RowParallelLinear,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        o_mod.tp_size = 2
        o_mod.tp_rank = rank
        o_mod.input_size = 512
        o_mod.output_size = 256
        qm_o = qc_r.get_quant_method(o_mod, "model.layers.0.self_attn.o_proj")
        qm_o.create_weights(o_mod, 256, [256], 512, 256, torch.bfloat16)
        o_mod.to(dev)
        for pn in ("weight", "qtip_su", "qtip_sv"):
            p = getattr(o_mod, pn)
            p.weight_loader(p, mapped_r[f"model.layers.0.self_attn.o_proj.{pn}"])
        qm_o.process_weights_after_loading(o_mod)
        y_row_sum += qm_o.apply(o_mod, x_row[:, rank * 256 : (rank + 1) * 256]).cpu().float()
    ref_o = _exl3_linear_ref_cpu(
        x_row,
        pack_exl3_exact_wire(raw_tensors["model.layers.0.self_attn.o_proj.trellis"], 5),
        raw_tensors["model.layers.0.self_attn.o_proj.suh"],
        raw_tensors["model.layers.0.self_attn.o_proj.svh"],
        5, "mul1",
    )
    assert torch.nn.functional.cosine_similarity(y_row_sum.reshape(-1), ref_o.reshape(-1), dim=0).item() > 0.999

    # 2. QKVParallelLinear TP=2 via stock WeightsMapper stacked routing (mixed codebooks: mcg/mul1/3inst)
    x_d = torch.randn(16, 256, device=dev, dtype=torch.bfloat16) * 0.25
    qkv_mapper = WeightsMapper(
        orig_to_new_stacked={".q_proj": (".qkv_proj", "q"), ".k_proj": (".qkv_proj", "k"), ".v_proj": (".qkv_proj", "v")}
    )
    qkv_parts: dict[str, list[torch.Tensor]] = {"q": [], "k": [], "v": []}
    for rank in (0, 1):
        qc_r, stream_r = _fresh_rank_cfg(qkv_mapper)
        qkv_mod = torch.nn.Module()
        qkv_mod.__class__ = type("FakeQKV", (QKVParallelLinear,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        qkv_mod.tp_size = 2
        qkv_mod.tp_rank = rank
        qkv_mod.num_kv_head_replicas = 1
        qkv_mod.input_size = 256
        qkv_mod.output_size = 768
        qkv_mod.total_num_heads = 4
        qkv_mod.total_num_kv_heads = 4
        qkv_mod.head_size = 64
        qm_qkv = qc_r.get_quant_method(qkv_mod, "model.layers.0.self_attn.qkv_proj")
        qm_qkv.create_weights(qkv_mod, 256, [128, 128, 128], 256, 768, torch.bfloat16)
        qkv_mod.to(dev)
        for name, tensor in stream_r:
            if name.startswith("model.layers.0.self_attn.qkv_proj."):
                pn = name.rsplit(".", 1)[-1]
                p = getattr(qkv_mod, pn)
                p.weight_loader(p, tensor, getattr(tensor, "shard_id", None))
        qm_qkv.process_weights_after_loading(qkv_mod)
        yr = qm_qkv.apply(qkv_mod, x_d).cpu().float()
        qkv_parts["q"].append(yr[:, :128])
        qkv_parts["k"].append(yr[:, 128:256])
        qkv_parts["v"].append(yr[:, 256:])
    y_qkv_full = torch.cat([torch.cat(qkv_parts[s], dim=-1) for s in ("q", "k", "v")], dim=-1)
    ref_qkv = torch.cat(
        [
            _exl3_linear_ref_cpu(
                x_d,
                pack_exl3_exact_wire(raw_tensors[f"model.layers.0.self_attn.{lf}.trellis"], k2),
                raw_tensors[f"model.layers.0.self_attn.{lf}.suh"],
                raw_tensors[f"model.layers.0.self_attn.{lf}.svh"],
                k2, cb,
            )
            for lf, k2, cb in (("q_proj", 4, "mcg"), ("k_proj", 6, "mul1"), ("v_proj", 8, "3inst"))
        ],
        dim=-1,
    )
    assert torch.nn.functional.cosine_similarity(y_qkv_full.reshape(-1), ref_qkv.reshape(-1), dim=0).item() > 0.9995

    # 3. Whole-fused MergedColumnParallelLinear (gate_up_proj.trellis) at TP=2
    gu_parts: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    for rank in (0, 1):
        qc_r, stream_r = _fresh_rank_cfg()
        mapped_r = dict(stream_r)
        gu_mod = torch.nn.Module()
        gu_mod.__class__ = type("FakeMerged", (MergedColumnParallelLinear,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        gu_mod.tp_size = 2
        gu_mod.tp_rank = rank
        gu_mod.input_size = 256
        gu_mod.output_size = 512
        gu_mod.output_sizes = [256, 256]
        qm_gu = qc_r.get_quant_method(gu_mod, "model.layers.0.mlp.gate_up_proj")
        qm_gu.create_weights(gu_mod, 256, [128, 128], 256, 512, torch.bfloat16)
        gu_mod.to(dev)
        for pn in ("weight", "qtip_su", "qtip_sv"):
            p = getattr(gu_mod, pn)
            p.weight_loader(p, mapped_r[f"model.layers.0.mlp.gate_up_proj.{pn}"], None)
        qm_gu.process_weights_after_loading(gu_mod)
        y_r = qm_gu.apply(gu_mod, x_d).cpu().float()
        gu_parts[0].append(y_r[:, :128])
        gu_parts[1].append(y_r[:, 128:])
    y_gu_full = torch.cat([torch.cat(gu_parts[0], dim=-1), torch.cat(gu_parts[1], dim=-1)], dim=-1)
    ref_gu = _exl3_linear_ref_cpu(
        x_d,
        pack_exl3_exact_wire(raw_tensors["model.layers.0.mlp.gate_up_proj.trellis"], 5),
        raw_tensors["model.layers.0.mlp.gate_up_proj.suh"],
        raw_tensors["model.layers.0.mlp.gate_up_proj.svh"],
        5, "mul1",
    )
    assert torch.nn.functional.cosine_similarity(y_gu_full.reshape(-1), ref_gu.reshape(-1), dim=0).item() > 0.9995

    # 4. ParallelLMHead at TP=2 (cat of ranks 0 + 1 matches CPU ref)
    lm_shards: list[torch.Tensor] = []
    for rank in (0, 1):
        qc_r, stream_r = _fresh_rank_cfg()
        mapped_r = dict(stream_r)
        lm_mod = torch.nn.Module()
        lm_mod.__class__ = type("FakeLMHead", (ParallelLMHead,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        lm_mod.tp_size = 2
        lm_mod.tp_rank = rank
        lm_mod.num_embeddings_padded = 512
        lm_mod.embedding_dim = 256
        lm_mod.prefix = "lm_head"
        qm_lm = qc_r.get_quant_method(lm_mod, "lm_head")
        qm_lm.create_weights(lm_mod, 256, [256], 256, 512, torch.bfloat16)
        lm_mod.to(dev)
        for pn in ("weight", "qtip_su", "qtip_sv"):
            p = getattr(lm_mod, pn)
            p.weight_loader(p, mapped_r[f"lm_head.{pn}"])
        qm_lm.process_weights_after_loading(lm_mod)
        lm_shards.append(qm_lm.apply(lm_mod, x_d).cpu().float())
    y_lm_full = torch.cat(lm_shards, dim=-1)
    ref_lm = _exl3_linear_ref_cpu(
        x_d,
        pack_exl3_exact_wire(raw_tensors["lm_head.trellis"], 8),
        raw_tensors["lm_head.suh"],
        raw_tensors["lm_head.svh"],
        8, "mul1",
    )
    assert torch.nn.functional.cosine_similarity(y_lm_full.reshape(-1), ref_lm.reshape(-1), dim=0).item() > 0.9995

    # 5. Mixed-rate gated MoE (resident GPU vs UVA bit-equal AND independent CPU reference parity)
    moe_pfx = "model.layers.0.mlp.experts"
    x_m = torch.randn(4, h_dim, device=dev, dtype=torch.bfloat16) * 0.25
    ids_m = torch.tensor([[0, 2], [1, 3], [2, 0], [3, 1]], device=dev, dtype=torch.int32)
    wts_m = torch.full((4, 2), 0.5, device=dev, dtype=torch.float32)

    outs_mr: list[torch.Tensor] = []
    for offload in ("0", "1"):
        with monkeypatch.context() as mp:
            mp.setenv("ORA_MOE_OFFLOAD", offload)
            mp.delenv("ORA_MOE_VRAM_GB", raising=False)
            qc_r, stream_r = _fresh_rank_cfg()
            moe_weights = [(k.removeprefix(f"{moe_pfx}."), v) for k, v in stream_r if k.startswith(f"{moe_pfx}.")]
            pcfg = FusedMoEParallelConfig.make_no_parallel()
            mcfg = FusedMoEConfig(
                num_experts=e_cnt, experts_per_token=2, hidden_dim=h_dim, intermediate_size=i_dim,
                num_local_experts=e_cnt, num_logical_experts=e_cnt, activation=MoEActivation.SILU,
                device=dev, routing_method=RoutingMethodType.Default,
                in_dtype=torch.bfloat16, moe_parallel_config=pcfg,
            )
            fake_moe = torch.nn.Module()
            fake_moe.__class__ = type("FakeRE", (RoutedExperts,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
            fake_moe.moe_config = mcfg
            qm_moe = qc_r.get_quant_method(fake_moe, moe_pfx)
            assert isinstance(qm_moe, OraExpertBucketsMoEMethod)
            with torch.device(dev):
                qm_moe.create_weights(fake_moe, e_cnt, h_dim, i_dim, torch.bfloat16)
            list(qm_moe.load_expert_weights(fake_moe, moe_weights))
            qm_moe.process_weights_after_loading(fake_moe)
            outs_mr.append(qm_moe.apply(fake_moe, x_m, wts_m, ids_m))
    assert torch.equal(outs_mr[0], outs_mr[1]), "Native EXL3 mixed-rate MoE resident vs UVA mismatch"
    ref_mr = torch.zeros((4, h_dim), dtype=torch.float32)
    for tok in range(4):
        for slot in range(2):
            e = int(ids_m[tok, slot].item())
            wt = float(wts_m[tok, slot].item())
            gk2, gcb = l0_rates[(e, "gate_proj")]
            uk2, ucb = l0_rates[(e, "up_proj")]
            dk2, dcb = l0_rates[(e, "down_proj")]
            yg = _exl3_linear_ref_cpu(
                x_m[tok : tok + 1],
                pack_exl3_exact_wire(raw_tensors[f"{moe_pfx}.{e}.gate_proj.trellis"], gk2),
                raw_tensors[f"{moe_pfx}.{e}.gate_proj.suh"],
                raw_tensors[f"{moe_pfx}.{e}.gate_proj.svh"],
                gk2, gcb,
            )
            yu = _exl3_linear_ref_cpu(
                x_m[tok : tok + 1],
                pack_exl3_exact_wire(raw_tensors[f"{moe_pfx}.{e}.up_proj.trellis"], uk2),
                raw_tensors[f"{moe_pfx}.{e}.up_proj.suh"],
                raw_tensors[f"{moe_pfx}.{e}.up_proj.svh"],
                uk2, ucb,
            )
            act = torch.nn.functional.silu(yg.to(torch.bfloat16).float()) * yu.to(torch.bfloat16).float()
            y2 = _exl3_linear_ref_cpu(
                act.to(torch.bfloat16),
                pack_exl3_exact_wire(raw_tensors[f"{moe_pfx}.{e}.down_proj.trellis"], dk2),
                raw_tensors[f"{moe_pfx}.{e}.down_proj.suh"],
                raw_tensors[f"{moe_pfx}.{e}.down_proj.svh"],
                dk2, dcb,
            )
            ref_mr[tok] += wt * y2.squeeze(0)
    assert torch.nn.functional.cosine_similarity(outs_mr[0].cpu().float().reshape(-1), ref_mr.reshape(-1), dim=0).item() > 0.999

    # 6. Gated native EXL3 MoE at TP=2 with UNEQUAL gate/up suh (routed to OraExpertBucketsMoEMethod,
    # loaded via DeepSeekV2 direct w13_*/w2_* dispatch params; ranks 0 + 1 sum matches CPU reference)
    moe1_pfx = "model.layers.1.mlp.experts"
    x_tp = torch.randn(4, 512, device=dev, dtype=torch.bfloat16) * 0.2
    ids_tp = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0]], device=dev, dtype=torch.int32)
    wts_tp = torch.full((4, 2), 0.5, device=dev, dtype=torch.float32)
    tp_sum = torch.zeros((4, 512), dtype=torch.float32)
    for rank in (0, 1):
        qc_r, stream_r = _fresh_rank_cfg()
        mapped_r = dict(stream_r)
        pcfg2 = FusedMoEParallelConfig.make_no_parallel()
        pcfg2.tp_size = 2
        pcfg2.tp_rank = rank
        mcfg2 = FusedMoEConfig(
            num_experts=e_cnt, experts_per_token=2, hidden_dim=512, intermediate_size=512,
            num_local_experts=e_cnt, num_logical_experts=e_cnt, activation=MoEActivation.SILU,
            device=dev, routing_method=RoutingMethodType.Default,
            in_dtype=torch.bfloat16, moe_parallel_config=pcfg2,
        )
        assert mcfg2.intermediate_size_per_partition == 256
        fake_re2 = torch.nn.Module()
        fake_re2.__class__ = type("FakeRE2", (RoutedExperts,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        fake_re2.moe_config = mcfg2
        qm2 = qc_r.get_quant_method(fake_re2, moe1_pfx)
        assert isinstance(qm2, OraExpertBucketsMoEMethod)
        with torch.device(dev):
            qm2.create_weights(fake_re2, e_cnt, 512, mcfg2.intermediate_size_per_partition, torch.bfloat16)
        params_dict2 = dict(fake_re2.named_parameters())
        for e in range(e_cnt):
            for proj, sub, sid in (("gate_proj", "w13", "w1"), ("up_proj", "w13", "w3"), ("down_proj", "w2", "w2")):
                for pn in ("weight", "qtip_su", "qtip_sv"):
                    p = params_dict2[f"{sub}_{pn}"]
                    ok = p.weight_loader(
                        p,
                        mapped_r[f"{moe1_pfx}.{e}.{proj}.{pn}"],
                        f"{e}.{proj}.{pn}",
                        shard_id=sid,
                        expert_id=e,
                        return_success=True,
                    )
                    assert ok is True
        qm2.process_weights_after_loading(fake_re2)
        assert not hasattr(fake_re2, "w13_weight")
        tp_sum += qm2.apply(fake_re2, x_tp, wts_tp, ids_tp).cpu().float()

    ref_tp = torch.zeros((4, 512), dtype=torch.float32)
    for tok in range(4):
        for slot in range(2):
            e = int(ids_tp[tok, slot].item())
            wt = float(wts_tp[tok, slot].item())
            yg = _exl3_linear_ref_cpu(
                x_tp[tok : tok + 1],
                pack_exl3_exact_wire(raw_tensors[f"{moe1_pfx}.{e}.gate_proj.trellis"], 5),
                raw_tensors[f"{moe1_pfx}.{e}.gate_proj.suh"],
                raw_tensors[f"{moe1_pfx}.{e}.gate_proj.svh"],
                5, "mul1",
            )
            yu = _exl3_linear_ref_cpu(
                x_tp[tok : tok + 1],
                pack_exl3_exact_wire(raw_tensors[f"{moe1_pfx}.{e}.up_proj.trellis"], 5),
                raw_tensors[f"{moe1_pfx}.{e}.up_proj.suh"],
                raw_tensors[f"{moe1_pfx}.{e}.up_proj.svh"],
                5, "mul1",
            )
            act = torch.nn.functional.silu(yg.to(torch.bfloat16).float()) * yu.to(torch.bfloat16).float()
            y2 = _exl3_linear_ref_cpu(
                act.to(torch.bfloat16),
                pack_exl3_exact_wire(raw_tensors[f"{moe1_pfx}.{e}.down_proj.trellis"], 4),
                raw_tensors[f"{moe1_pfx}.{e}.down_proj.suh"],
                raw_tensors[f"{moe1_pfx}.{e}.down_proj.svh"],
                4, "mcg",
            )
            ref_tp[tok] += wt * y2.squeeze(0)
    assert torch.nn.functional.cosine_similarity(tp_sum.reshape(-1), ref_tp.reshape(-1), dim=0).item() > 0.999

    # 7. Native w1/w2 clamped_relu2 MoE load & parity (when vLLM exposes CLAMPED_RELU2_NO_MUL)
    clamped_act = getattr(MoEActivation, "CLAMPED_RELU2_NO_MUL", None)
    if clamped_act is not None:
        moe2_pfx = "model.layers.2.mlp.experts"
        qc_r2, stream_r2 = _fresh_rank_cfg()
        mapped_r2 = dict(stream_r2)
        mcfg_r2 = FusedMoEConfig(
            num_experts=e_cnt, experts_per_token=2, hidden_dim=256, intermediate_size=256,
            num_local_experts=e_cnt, num_logical_experts=e_cnt, activation=clamped_act,
            device=dev, routing_method=RoutingMethodType.Default,
            in_dtype=torch.bfloat16, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation_clamped_relu2_limit=7.0,
        )
        fake_r2 = torch.nn.Module()
        fake_r2.__class__ = type("FakeRE3", (RoutedExperts,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        fake_r2.moe_config = mcfg_r2
        fake_r2._map_global_expert_id_to_local_expert_id = lambda e: e
        qm_r2 = qc_r2.get_quant_method(fake_r2, moe2_pfx)
        assert isinstance(qm_r2, OraExactWireMoEMethod)
        with torch.device(dev):
            qm_r2.create_weights(fake_r2, e_cnt, 256, 256, torch.bfloat16, weight_loader=lambda *a, **kw: True)
        for e in range(e_cnt):
            for proj, sub, sid in (("w1", "w13", "w1"), ("w2", "w2", "w2")):
                for pn in ("weight", "qtip_su", "qtip_sv"):
                    p = getattr(fake_r2, f"{sub}_{pn}")
                    p.weight_loader(
                        p, mapped_r2[f"{moe2_pfx}.{e}.{proj}.{pn}"],
                        f"{e}.{proj}.{pn}", shard_id=sid, expert_id=e, return_success=True,
                    )
        qm_r2.process_weights_after_loading(fake_r2)
        y_r2 = qm_r2.apply(fake_r2, x_m, wts_m, ids_m).cpu().float()
        ref_r2 = torch.zeros((4, 256), dtype=torch.float32)
        for tok in range(4):
            for slot in range(2):
                e = int(ids_m[tok, slot].item())
                wt = float(wts_m[tok, slot].item())
                y1 = _exl3_linear_ref_cpu(
                    x_m[tok : tok + 1],
                    pack_exl3_exact_wire(raw_tensors[f"{moe2_pfx}.{e}.w1.trellis"], 5),
                    raw_tensors[f"{moe2_pfx}.{e}.w1.suh"],
                    raw_tensors[f"{moe2_pfx}.{e}.w1.svh"],
                    5, "mul1",
                ).to(torch.bfloat16).float()
                c = torch.where(y1 > 0, (7.0 * torch.tanh(y1 / 7.0)).to(torch.bfloat16).float(), torch.zeros_like(y1))
                act = (c * c).to(torch.bfloat16)
                y2 = _exl3_linear_ref_cpu(
                    act,
                    pack_exl3_exact_wire(raw_tensors[f"{moe2_pfx}.{e}.w2.trellis"], 4),
                    raw_tensors[f"{moe2_pfx}.{e}.w2.suh"],
                    raw_tensors[f"{moe2_pfx}.{e}.w2.svh"],
                    4, "mcg",
                )
                ref_r2[tok] += wt * y2.squeeze(0)
        assert torch.nn.functional.cosine_similarity(y_r2.reshape(-1), ref_r2.reshape(-1), dim=0).item() > 0.999

    # 8. Missing codebook marker in weight stream fails closed in process_weights_after_loading
    qc_miss = OraExl3Config.from_config({"quant_method": "exl3"})
    qc_miss.maybe_update_config(str(ckpt), hf_config=SimpleNamespace(tie_word_embeddings=False))
    o_miss = torch.nn.Module()
    o_miss.__class__ = type("FakeRow2", (RowParallelLinear,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
    o_miss.tp_size = 1
    o_miss.tp_rank = 0
    o_miss.input_size = 512
    o_miss.output_size = 256
    qm_miss = qc_miss.get_quant_method(o_miss, "model.layers.0.self_attn.o_proj")
    qm_miss.create_weights(o_miss, 512, [256], 512, 256, torch.bfloat16)
    o_miss.to(dev)
    o_miss.weight.weight_loader(o_miss.weight, raw_tensors["model.layers.0.self_attn.o_proj.trellis"])
    o_miss.qtip_su.weight_loader(o_miss.qtip_su, raw_tensors["model.layers.0.self_attn.o_proj.suh"])
    o_miss.qtip_sv.weight_loader(o_miss.qtip_sv, raw_tensors["model.layers.0.self_attn.o_proj.svh"])
    with pytest.raises(ValueError, match="codebook marker"):
        qm_miss.process_weights_after_loading(o_miss)
