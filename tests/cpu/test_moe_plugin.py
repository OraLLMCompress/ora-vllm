"""CPU tests for exact_wire MoE scheduling, VRAM budgeting, multi-rate EXL3 lifecycle, and clamped ReLU2."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ora_vllm.kernels.formats.schemas import (
    Exl3CheckpointSpec,
)


def test_choose_moe_decode_split_k_and_schedule_fields() -> None:
    """Wave-balanced MoE decode split-K uses exact non-power-of-2 divisors and respects caps."""
    from ora_vllm.kernels.exact_wire.kernels import choose_moe_decode_split_k
    from ora_vllm.kernels.exact_wire.moe import (
        ExactWireSchedule,
        GgufExactMoeWorkspace,
        plan_schedule,
    )

    assert choose_moe_decode_split_k(16, 1, 188) == 1
    assert choose_moe_decode_split_k(0, 20, 188) == 1
    # DeepSeek-V4.1 K=5120 (20 chunks) / K=2304 (9 chunks) pick exact non-power-of-2 divisors.
    sk_w13 = choose_moe_decode_split_k(64, 20, 188, occ=4, bpw=1.06, has_lut=False, max_sk=16)
    sk_w2 = choose_moe_decode_split_k(240, 9, 188, occ=4, bpw=1.06, has_lut=False, max_sk=16)
    assert sk_w13 in (5, 10)
    assert sk_w2 == 3
    assert choose_moe_decode_split_k(64, 20, 188, max_sk=4) <= 4
    # Cross-architecture SM scaling: fewer SMs needs less splitting on large base_ctas.
    sk_small_sm = choose_moe_decode_split_k(320, 12, 80, occ=4, max_sk=16)
    sk_large_sm = choose_moe_decode_split_k(320, 12, 188, occ=4, max_sk=16)
    assert 1 <= sk_small_sm <= sk_large_sm

    sched = plan_schedule(
        m=1, topk=6, hidden=5120, inter=2304, e_local=256,
        fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12,
    )
    assert sched.engine == "option_b" and sched.tn13 == 128 and sched.tn2 == 128
    assert sched.eff_mode_13 == sched.mode and sched.eff_mode_2 == sched.mode
    assert sched.eff_kt_13 == sched.kT and sched.eff_kt_2 == sched.kT
    sched_split = ExactWireSchedule(
        **{**sched.__dict__, "mode2": 0, "kt2": 8, "cp13": 1, "cp2": 0}
    )
    assert sched_split.eff_mode_2 == 0 and sched_split.eff_kt_2 == 8

    # Words workspace must be sized for smallest legal decode tile_n=32:
    # sc13 (4096 B) + sc2 (4096 B) + rb_done (stride 16: 8 * 32 * 16 * 4 = 16384 B) = 24576 B.
    _, words_bytes = GgufExactMoeWorkspace.nbytes(
        hidden=1024, inter=512, topk=4, e_local=16, max_tokens=8, direct_max_m=8
    )
    assert words_bytes == 24576


def test_moe_vram_budget_and_cli_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """MoeVramBudget plans layer-first GPU/split/UVA placement, reserves pending scales, and CLI validates --moe-vram-gb."""
    from ora_vllm import cli
    from ora_vllm.plugin.moe.budget import MoeVramBudget, parse_moe_vram_budget_spec

    monkeypatch.delenv("ORA_MOE_VRAM_GB", raising=False)
    monkeypatch.delenv("ORA_MOE_OFFLOAD", raising=False)
    assert parse_moe_vram_budget_spec() is None

    monkeypatch.setenv("ORA_MOE_OFFLOAD", "1")
    assert parse_moe_vram_budget_spec() == 0.0
    b_off = MoeVramBudget.from_env()
    assert b_off is not None and b_off.spec == 0.0
    # ORA_MOE_OFFLOAD=1 + hot_experts keeps hot experts on GPU
    assert b_off.plan_layer_experts(
        num_experts=8, bytes_per_expert=1024, meta_bytes=0, device=torch.device("cpu"), hot_experts=frozenset({2, 5})
    ) == (2, 5)

    # Explicit ORA_MOE_VRAM_GB=0 strictly keeps 0 experts on GPU even with hot_experts
    monkeypatch.setenv("ORA_MOE_VRAM_GB", "0")
    b_zero = MoeVramBudget.from_env()
    assert b_zero is not None and b_zero.spec == 0.0
    assert b_zero.plan_layer_experts(
        num_experts=8, bytes_per_expert=1024, meta_bytes=0, device=torch.device("cpu"), hot_experts=frozenset({2, 5})
    ) == ()

    monkeypatch.setenv("ORA_MOE_VRAM_GB", "auto")
    assert parse_moe_vram_budget_spec() == "auto"
    monkeypatch.setenv("ORA_MOE_VRAM_GB", "72.5")
    assert parse_moe_vram_budget_spec() == 72.5
    for bad in ("-1", "nan", "inf", "bogus"):
        monkeypatch.setenv("ORA_MOE_VRAM_GB", bad)
        with pytest.raises(ValueError, match="ORA_MOE_VRAM_GB"):
            parse_moe_vram_budget_spec()
    monkeypatch.delenv("ORA_MOE_VRAM_GB", raising=False)
    monkeypatch.delenv("ORA_MOE_OFFLOAD", raising=False)

    # Explicit budget layer-first packing: 1 full GPU, 1 split (honouring hot_experts), 1 full UVA.
    gib = 1024**3
    bpe = 256 * 1024 * 1024  # 256 MiB/expert -> 1.0 GiB per 4-expert layer
    budget = MoeVramBudget(1.5)
    budget.register_pending_meta_bytes(3 * 64 * 1024 * 1024)
    mem_ok = (40 * gib, 48 * gib)
    # Layer 0: 1.5 GiB remaining >= 1.0 GiB -> all GPU (None)
    p0 = budget.plan_layer_experts(
        num_experts=4, bytes_per_expert=bpe, meta_bytes=64 * 1024 * 1024, device=torch.device("cpu"), mem_info=mem_ok
    )
    assert p0 is None
    budget.record_layer(num_experts=4, n_gpu=4, gpu_wire_bytes=4 * bpe, uva_wire_bytes=0, meta_bytes=64 * 1024 * 1024)
    # Layer 1: 0.5 GiB remaining -> 2 experts fit; hot_experts {3, 1} take priority
    p1 = budget.plan_layer_experts(
        num_experts=4, bytes_per_expert=bpe, meta_bytes=64 * 1024 * 1024, device=torch.device("cpu"),
        hot_experts=frozenset({3, 1}), mem_info=mem_ok,
    )
    assert p1 == (1, 3)
    budget.record_layer(num_experts=4, n_gpu=2, gpu_wire_bytes=2 * bpe, uva_wire_bytes=2 * bpe, meta_bytes=64 * 1024 * 1024)
    # Layer 2: 0 remaining -> all UVA (())
    p2 = budget.plan_layer_experts(
        num_experts=4, bytes_per_expert=bpe, meta_bytes=64 * 1024 * 1024, device=torch.device("cpu"), mem_info=mem_ok
    )
    assert p2 == ()
    budget.record_layer(num_experts=4, n_gpu=0, gpu_wire_bytes=0, uva_wire_bytes=4 * bpe, meta_bytes=64 * 1024 * 1024)
    assert (budget.layers_full_gpu, budget.layers_split, budget.layers_full_uva) == (1, 1, 1)

    # Auto budget must NOT initialize CUDA in __init__ (runs in vLLM parent before worker fork).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CUDA called in __init__")))
    b_auto = MoeVramBudget("auto", gpu_memory_utilization=0.92)
    avail = b_auto.available_wire_bytes(
        torch.device("cpu"), meta_bytes=1 * gib, mem_info=(85 * gib, 96 * gib), process_reserved_bytes=11 * gib
    )
    assert 65 * gib <= avail <= 72 * gib

    # Multi-instance GPU sharing: 40 GiB used by another process must not zero out a 0.45 util instance.
    b_multi = MoeVramBudget("auto", gpu_memory_utilization=0.45)
    avail_m = b_multi.available_wire_bytes(
        torch.device("cpu"), meta_bytes=0, mem_info=(46 * gib, 96 * gib), process_reserved_bytes=10 * gib
    )
    assert avail_m > 25 * gib

    # Explicit KV cache reserve + packing headroom + util ceiling clamp prevent OOM on tight explicit budgets.
    b_tight = MoeVramBudget(16.0, gpu_memory_utilization=0.95, kv_cache_memory_bytes=8 * gib)
    avail_t = b_tight.available_wire_bytes(
        torch.device("cpu"), meta_bytes=0, max_expert_bytes=36 * 1024**2,
        mem_info=(20 * gib, 24 * gib), process_reserved_bytes=4 * gib,
    )
    assert 9.5 * gib <= avail_t <= 10.5 * gib

    # Single boundary layer enforcement: once layer 0 splits, layer 1 must overflow fully to UVA.
    b_one = MoeVramBudget(1.5)
    p_a = b_one.plan_layer_experts(
        num_experts=2, bytes_per_expert=[1024**3, 1024**3], meta_bytes=0,
        device=torch.device("cpu"), mem_info=mem_ok,
    )
    assert p_a == (0,)
    b_one.record_layer(num_experts=2, n_gpu=1, gpu_wire_bytes=1024**3, uva_wire_bytes=1024**3)
    p_b = b_one.plan_layer_experts(
        num_experts=3, bytes_per_expert=[256 * 1024**2] * 3, meta_bytes=0,
        device=torch.device("cpu"), mem_info=mem_ok,
    )
    assert p_b == ()

    # Host RAM staging guard rejects raw + largest concurrent packed UVA destination > 90% of MemAvailable.
    b_ram = MoeVramBudget("auto")
    with pytest.raises(RuntimeError, match="Host RAM staging"):
        b_ram.register_layer_requirements(
            staged_host_bytes=6 * gib, packed_uva_bytes=2 * gib, available_host_ram_bytes_override=8 * gib
        )

    # Ranked hot-expert profile preserves descending count order under tight budget,
    # while pure ORA_MOE_OFFLOAD=1 rejects a count-only profile without hot_count/hot_fraction.
    from ora_vllm.plugin.moe.budget import HotExpertProfile

    prof = HotExpertProfile(counts_by_layer={0: (1.0, 50.0, 5.0, 99.0)})
    ranked = prof.ranked_for_layer("model.layers.0.mlp.experts", 4)
    assert ranked == (3, 1, 2, 0)
    with pytest.raises(ValueError, match="hot_count"):
        prof.explicit_hot_for_layer("model.layers.0.mlp.experts", 4)
    prof_cut = HotExpertProfile(counts_by_layer={0: (1.0, 50.0, 5.0, 99.0)}, hot_count=2)
    assert prof_cut.explicit_hot_for_layer("model.layers.0.mlp.experts", 4) == frozenset({1, 3})
    b_hot = MoeVramBudget(0.55)
    assert b_hot.plan_layer_experts(
        num_experts=4, bytes_per_expert=bpe, meta_bytes=0, device=torch.device("cpu"),
        hot_experts=ranked, mem_info=mem_ok,
    ) == (1, 3)

    # Engram MXFP4 host RAM check fails early when even MXFP4 + staged MoE + scratch exceeds available RAM.
    from ora_vllm.plugin.gguf_pack.engram import resolve_engram_embed_quant

    with pytest.raises(RuntimeError, match="Insufficient host RAM for MXFP4"):
        resolve_engram_embed_quant(
            "auto", total_rows=768_022_850, dim=256,
            available_ram_bytes=180 * gib, extra_host_bytes=90 * gib, supports_mxfp4=True,
        )

    # Weighted per-expert bytes (heterogeneous bucketed MoE)
    b_w = MoeVramBudget(1.0)
    pw = b_w.plan_layer_experts(
        num_experts=4,
        bytes_per_expert=[400 * 1024**2, 500 * 1024**2, 400 * 1024**2, 300 * 1024**2],
        meta_bytes=0,
        device=torch.device("cpu"),
        hot_experts=(3,),
        mem_info=mem_ok,
    )
    # Priority order [3 (300 MiB), 0 (400 MiB), 1 (500 MiB -> skip), 2 (400 MiB -> skip)] => (0, 3)
    assert pw == (0, 3)

    # EXL3 TP=2 fused w13 loader slices along output_dim=1 (not dim 0) cleanly for rank 0 and rank 1.
    from humming import dtypes as fmt_dtypes
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    from ora_vllm.kernels.arch import Arch
    from ora_vllm.plugin.moe import OraExactWireMoEMethod
    from ora_vllm.plugin.moe import buckets as moe_buckets_mod
    from ora_vllm.plugin.moe import uniform as moe_uniform_mod
    from ora_vllm.plugin.recipe import ExactWireExl3Spec

    monkeypatch.setattr(moe_uniform_mod, "_current_arch", lambda: Arch.for_sm(120))
    monkeypatch.setattr(moe_buckets_mod, "_current_arch", lambda: Arch.for_sm(120))

    ex_sc = Exl3CheckpointSpec(b_dtype=fmt_dtypes.uint2, qtip_codebook="mcg")
    ex_sp = ExactWireExl3Spec(ex_sc)
    full_w13 = torch.arange(32 * 1024, dtype=torch.int32).reshape(32, 1024)
    for rank in (0, 1):
        pcfg = FusedMoEParallelConfig.make_no_parallel()
        pcfg.tp_size = 2
        pcfg.tp_rank = rank
        mcfg = FusedMoEConfig(
            num_experts=2, experts_per_token=1, hidden_dim=512, intermediate_size=256,
            num_local_experts=2, num_logical_experts=2, activation=MoEActivation.SILU,
            device=torch.device("cpu"), routing_method=RoutingMethodType.Default,
            in_dtype=torch.bfloat16, moe_parallel_config=pcfg,
        )
        m_tp = OraExactWireMoEMethod({"w13": ex_sp, "w2": ex_sp}, mcfg, prefix="model.layers.0.mlp.experts")
        l_tp = torch.nn.Module()
        l_tp._map_global_expert_id_to_local_expert_id = lambda e: e
        m_tp.create_weights(l_tp, 2, 512, 256, torch.bfloat16, weight_loader=lambda *a, **kw: None)
        l_tp.w13_weight.weight_loader(l_tp.w13_weight, full_w13, "0.w13.weight", "w13", expert_id=0)
        exp_g = full_w13[:, rank * 256 : (rank + 1) * 256]
        exp_u = full_w13[:, 512 + rank * 256 : 512 + (rank + 1) * 256]
        assert torch.equal(l_tp.w13_weight.data[0], torch.cat([exp_g, exp_u], dim=1))

    # CLI --moe-vram-gb / --offload-experts wiring, validation, and mutual env clearing
    captured: list[dict[str, str]] = []
    from ora_vllm.cli import serve as cli_serve

    monkeypatch.setattr(cli_serve.subprocess, "call", lambda cmd, env=None: captured.append(dict(env or {})) or 0)
    monkeypatch.setenv("ORA_MOE_OFFLOAD", "1")
    assert cli.main(["serve", str(tmp_path), "--moe-vram-gb", "auto"]) == 0
    assert captured[-1]["ORA_MOE_VRAM_GB"] == "auto" and "ORA_MOE_OFFLOAD" not in captured[-1]
    monkeypatch.setenv("ORA_MOE_VRAM_GB", "auto")
    assert cli.main(["serve", str(tmp_path), "--offload-experts"]) == 0
    assert captured[-1]["ORA_MOE_OFFLOAD"] == "1" and "ORA_MOE_VRAM_GB" not in captured[-1]
    assert cli.main(["serve", str(tmp_path), "--moe-vram-gb", "72"]) == 0
    assert captured[-1]["ORA_MOE_VRAM_GB"] == "72"
    with pytest.raises(SystemExit):
        cli.main(["serve", str(tmp_path), "--moe-vram-gb", "-2"])
    with pytest.raises(SystemExit):
        cli.main(["serve", str(tmp_path), "--offload-experts", "--moe-vram-gb", "auto"])


def test_exl3_multirate_moe_lifecycle_and_precompile() -> None:
    """Verify uniform EXL3 cutoff=8 and ExactWireBucketedMoe multi-rate lifecycle, dedup, and checks."""
    import copy

    from ora_vllm.kernels.exact_wire.exl3_kernels import check_exl3_multirate_decode_args
    from ora_vllm.kernels.exact_wire.moe import (
        DEFAULT_EXL3_DIRECT_MAX_M,
        ExactWireBucketedMoe,
        ExactWireBucketSpec,
        plan_exl3_schedule,
    )
    from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec

    assert DEFAULT_EXL3_DIRECT_MAX_M == 8
    s8 = plan_exl3_schedule(
        m=8, topk=8, hidden=4096, inter=768, e_local=256,
        fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", sm_count=188, sm_major=12,
    )
    s9 = plan_exl3_schedule(
        m=9, topk=8, hidden=4096, inter=768, e_local=256,
        fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", sm_count=188, sm_major=12,
    )
    assert s8.direct and s8.fuse_finalize and not s9.direct and s9.engine == "p1_grouped"

    h, inter, e_tot = 256, 256, 4
    sp2 = resolve_exl3_spec("K2:mul1")
    sp3 = resolve_exl3_spec("K3:mul1")

    def _mk_bkt(fmt: str, exps: tuple[int, ...], sn: int, sk: int, *, su_val: float | None = 1.0, sv_val: float | None = 1.0):
        sp = resolve_exl3_spec(fmt)
        w = torch.zeros((len(exps), sn // 128, sk // 256, sp.words * 128), dtype=torch.int32)
        su = None if su_val is None else torch.full((len(exps), sk), su_val, dtype=torch.float16)
        sv = None if sv_val is None else torch.full((len(exps), sn), sv_val, dtype=torch.float16)
        return ExactWireBucketSpec(fmt_name=fmt, experts=exps, wire=w, su=su, sv=sv)

    # Mixed su=None / non-None and sv=None / non-None encode per-virtual-expert skip bits in fmt_slots.
    m_mix = ExactWireBucketedMoe(
        family="exl3",
        gate_buckets=[_mk_bkt("K2:mul1", (0, 1), inter, h, su_val=None, sv_val=None), _mk_bkt("K3:mul1", (2, 3), inter, h, su_val=1.0, sv_val=1.0)],
        up_buckets=[_mk_bkt("K3:mul1", (0, 1, 2, 3), inter, h, su_val=1.0, sv_val=None)],
        down_buckets=[_mk_bkt("K2:mul1", (0, 1), h, inter, su_val=None, sv_val=1.0), _mk_bkt("K3:mul1", (2, 3), h, inter, su_val=1.0, sv_val=None)],
        hidden=h, inter=inter, num_experts=e_tot,
    )
    assert not m_mix.shared_su13 and not m_mix.su_gate_eq_up
    assert (int(m_mix.fmt_slots_w13[0].item()) & 0xC0) == 0xC0  # gate e=0 skips both su and sv
    assert (int(m_mix.fmt_slots_w13[2].item()) & 0xC0) == 0x00  # gate e=2 uses both su and sv
    assert (int(m_mix.fmt_slots_w13[e_tot + 0].item()) & 0xC0) == 0x80  # up e=0 uses su, skips sv
    assert (int(m_mix.fmt_slots_down[0].item()) & 0xC0) == 0x40  # down e=0 skips su, uses sv
    assert (int(m_mix.fmt_slots_down[2].item()) & 0xC0) == 0x80  # down e=2 uses su, skips sv

    # Two layers with different per-bucket expert counts but identical format sets share kernel_shape.
    m1 = ExactWireBucketedMoe(
        family="exl3",
        gate_buckets=[_mk_bkt("K2:mul1", (0,), inter, h, su_val=1.0), _mk_bkt("K3:mul1", (1, 2, 3), inter, h, su_val=1.0)],
        up_buckets=[_mk_bkt("K3:mul1", (0, 1), inter, h, su_val=-1.0), _mk_bkt("K2:mul1", (2, 3), inter, h, su_val=-1.0)],
        down_buckets=[_mk_bkt("K2:mul1", (0, 1), h, inter), _mk_bkt("K3:mul1", (2, 3), h, inter)],
        hidden=h, inter=inter, num_experts=e_tot,
    )
    m2 = ExactWireBucketedMoe(
        family="exl3",
        gate_buckets=[_mk_bkt("K3:mul1", (0, 1), inter, h, su_val=1.0), _mk_bkt("K2:mul1", (2, 3), inter, h, su_val=1.0)],
        up_buckets=[_mk_bkt("K2:mul1", (0,), inter, h, su_val=-1.0), _mk_bkt("K3:mul1", (1, 2, 3), inter, h, su_val=-1.0)],
        down_buckets=[_mk_bkt("K3:mul1", (0,), h, inter), _mk_bkt("K2:mul1", (1, 2, 3), h, inter)],
        hidden=h, inter=inter, num_experts=e_tot,
    )
    assert not m1.su_gate_eq_up and not m2.su_gate_eq_up
    assert m1.kernel_shape == m2.kernel_shape
    assert m1._plan_schedule(1, 2, 188, 12).fuse_finalize is True

    # Format-slot signature binds the ordered per-expert assignment AND launch format order,
    # and detects in-place mutation of fmt_slots without GPU sync.
    with pytest.raises(ValueError, match="fmt_slots signature mismatch"):
        check_exl3_multirate_decode_args(
            torch.empty((1, h), dtype=torch.bfloat16),
            m1.wire_ptrs_w13,
            m2.fmt_slots_w13,
            m1.su_global_w13,
            m1.sv_global_w13,
            torch.zeros((1, 2), dtype=torch.int32),
            None,
            torch.empty((2, 2 * inter), dtype=torch.bfloat16),
            None,
            None,
            fmt_names=m1._w13_fmts,
            shape_n=2 * inter,
            shape_k=h,
            m=1,
            topk=2,
            e_local=e_tot,
            max_tiles=2,
            proj_rb=inter // 128,
            allow_cpu=True,
            expected_wire_sig=m1._exl3_owner_sig("w13"),
            expected_fmt_sig=m1._w13_fmt_sig,
        )
    with pytest.raises(ValueError, match="does not match launch fmt_names"):
        check_exl3_multirate_decode_args(
            torch.empty((1, h), dtype=torch.bfloat16),
            m1.wire_ptrs_w13,
            m1.fmt_slots_w13,
            m1.su_global_w13,
            m1.sv_global_w13,
            torch.zeros((1, 2), dtype=torch.int32),
            None,
            torch.empty((2, 2 * inter), dtype=torch.bfloat16),
            None,
            None,
            fmt_names=tuple(reversed(m1._w13_fmts)),
            shape_n=2 * inter,
            shape_k=h,
            m=1,
            topk=2,
            e_local=e_tot,
            max_tiles=2,
            proj_rb=inter // 128,
            allow_cpu=True,
            expected_wire_sig=m1._exl3_owner_sig("w13"),
            expected_fmt_sig=m1._w13_fmt_sig,
        )
    m_mut = copy.deepcopy(m1)
    m_mut.fmt_slots_w13[0] ^= 1
    with pytest.raises(ValueError, match="mutated in place"):
        check_exl3_multirate_decode_args(
            torch.empty((1, h), dtype=torch.bfloat16),
            m_mut.wire_ptrs_w13,
            m_mut.fmt_slots_w13,
            m_mut.su_global_w13,
            m_mut.sv_global_w13,
            torch.zeros((1, 2), dtype=torch.int32),
            None,
            torch.empty((2, 2 * inter), dtype=torch.bfloat16),
            None,
            None,
            fmt_names=m_mut._w13_fmts,
            shape_n=2 * inter,
            shape_k=h,
            m=1,
            topk=2,
            e_local=e_tot,
            max_tiles=2,
            proj_rb=inter // 128,
            allow_cpu=True,
            expected_wire_sig=m_mut._exl3_owner_sig("w13"),
            expected_fmt_sig=m_mut._w13_fmt_sig,
        )

    # Same-device .to("cpu") preserves pointer-table and su storage identity (CUDA-graph safe).
    wp13_addr = int(m1.wire_ptrs_w13.data_ptr())
    wp2_addr = int(m1.wire_ptrs_down.data_ptr())
    su13_addr = int(m1.su_global_w13.data_ptr())
    m1.to("cpu")
    assert int(m1.wire_ptrs_w13.data_ptr()) == wp13_addr
    assert int(m1.wire_ptrs_down.data_ptr()) == wp2_addr
    assert int(m1.su_global_w13.data_ptr()) == su13_addr

    # load_state_dict(..., assign=True) updates wire_ptrs IN PLACE to the new wire allocations.
    sd_new = {k: v.clone() for k, v in m1.state_dict().items()}
    sd_new["b_up_proj_0_su"] = torch.ones_like(sd_new["b_up_proj_0_su"])
    sd_new["b_up_proj_1_su"] = torch.ones_like(sd_new["b_up_proj_1_su"])
    m1.load_state_dict(sd_new, strict=True, assign=True)
    assert int(m1.wire_ptrs_w13.data_ptr()) == wp13_addr
    assert int(m1.wire_ptrs_down.data_ptr()) == wp2_addr
    assert int(m1.wire_ptrs_w13[0].item()) == int(m1.b_gate_proj_0_wire.data_ptr())
    assert int(m1.wire_ptrs_w13[e_tot + 0].item()) == int(m1.b_up_proj_0_wire.data_ptr())
    assert m1.su_gate_eq_up is True

    # Meta construction, .to("meta") with su, to_empty + assign=True, and direct meta assign=True
    # (including under `with torch.device("meta")`) all work, while partial meta materialization fails atomically.
    def _mk_meta_bkt(fmt: str, exps: tuple[int, ...], sn: int, sk: int):
        sp = resolve_exl3_spec(fmt)
        return ExactWireBucketSpec(
            fmt_name=fmt,
            experts=exps,
            wire=torch.empty((len(exps), sn // 128, sk // 256, sp.words * 128), dtype=torch.int32, device="meta"),
            su=torch.empty((len(exps), sk), dtype=torch.float16, device="meta"),
            sv=torch.empty((len(exps), sn), dtype=torch.float16, device="meta"),
        )

    m_meta = ExactWireBucketedMoe(
        family="exl3",
        gate_buckets=[_mk_meta_bkt("K2:mul1", (0,), inter, h), _mk_meta_bkt("K3:mul1", (1, 2, 3), inter, h)],
        up_buckets=[_mk_meta_bkt("K3:mul1", (0, 1), inter, h), _mk_meta_bkt("K2:mul1", (2, 3), inter, h)],
        down_buckets=[_mk_meta_bkt("K2:mul1", (0, 1), h, inter), _mk_meta_bkt("K3:mul1", (2, 3), h, inter)],
        hidden=h, inter=inter, num_experts=e_tot,
    )
    assert m_meta.su_global_w13.is_meta and not m_meta.su_gate_eq_up
    # Partial meta materialization (one meta tensor mixed with real tensors) must fail atomically.
    sd_partial_meta = {k: v.clone() for k, v in m1.state_dict().items()}
    sd_partial_meta["b_down_proj_0_su"] = torch.empty_like(sd_partial_meta["b_down_proj_0_su"], device="meta")
    with pytest.raises(ValueError, match="mismatch"):
        m_meta.load_state_dict(sd_partial_meta, strict=True, assign=True)
    assert m_meta.b_gate_proj_0_wire.is_meta and m_meta.wire_ptrs_w13.is_meta
    # Direct meta -> CPU materialization via assign=True even inside `with torch.device("meta"):`
    sd_real = {k: v.clone() for k, v in m1.state_dict().items()}
    with torch.device("meta"):
        m_meta.load_state_dict(sd_real, strict=True, assign=True)
    assert not m_meta.su_global_w13.is_meta and m_meta.su_gate_eq_up is True
    assert int(m_meta.wire_ptrs_w13[0].item()) == int(m_meta.b_gate_proj_0_wire.data_ptr())
    # .to("meta") -> .to_empty(device="cpu") -> assign=True (must ignore uninitialized destination bytes)
    m_meta2 = copy.deepcopy(m1)
    m_meta2.to("meta")
    assert m_meta2.su_global_w13.is_meta
    m_meta2.to_empty(device="cpu")
    m_meta2.load_state_dict({k: v.clone() for k, v in m1.state_dict().items()}, strict=True, assign=True)
    assert m_meta2.su_gate_eq_up is True
    assert int(m_meta2.wire_ptrs_w13[0].item()) == int(m_meta2.b_gate_proj_0_wire.data_ptr())

    # Non-contiguous _apply (e.g. channels_last on 4D wire) fails transactionally, preserving original owners & table.
    m_bad = copy.deepcopy(m1)
    orig_w0 = m_bad.b_gate_proj_0_wire
    orig_wp0 = int(m_bad.wire_ptrs_w13[0].item())
    with pytest.raises(ValueError, match="contiguous int32"):
        m_bad.to(memory_format=torch.channels_last)
    assert m_bad.b_gate_proj_0_wire is orig_w0 and m_bad.b_gate_proj_0_wire.is_contiguous()
    assert int(m_bad.wire_ptrs_w13[0].item()) == orig_wp0

    # Aliased gate/down su or load pre-hook cannot silently break su_gate_eq_up on a captured module.
    m_alias = copy.deepcopy(m1)
    m_alias._su_eq_graph_captured = True
    m_alias.b_gate_proj_0_su.set_(m_alias.b_down_proj_0_su.untyped_storage(), 0, m_alias.b_gate_proj_0_su.shape)
    sd_alias = {k: v.clone() for k, v in m_alias.state_dict().items()}
    sd_alias["b_down_proj_0_su"].fill_(-3.0)
    with pytest.raises(ValueError, match="alias|overlap"):
        m_alias.load_state_dict(sd_alias, strict=True, assign=False)
    m_hook = copy.deepcopy(m1)
    m_hook._su_eq_graph_captured = True
    m_hook.register_load_state_dict_pre_hook(lambda sd, *a: sd.__setitem__("b_up_proj_0_su", -sd["b_up_proj_0_su"]))
    with pytest.raises(ValueError, match="pre-hooks"):
        m_hook.load_state_dict({k: v.clone() for k, v in m_hook.state_dict().items()}, strict=True, assign=False)

    # Mixed meta/real wires in a group fail loudly instead of publishing uninitialized pointers.
    m_mixdev = copy.deepcopy(m1)
    m_mixdev.b_up_proj_0_wire = torch.empty_like(m_mixdev.b_up_proj_0_wire, device="meta")
    with pytest.raises(ValueError, match="contiguous int32 on one device"):
        m_mixdev._rebuild_derived_exl3(force=True)

    # Bucketed EXL3 metadata accounting includes both canonical + derived su/sv and pointer/slot tables.
    from humming import dtypes as h_dtypes

    from ora_vllm.plugin.moe import _moe_sublayer_wire_and_meta_bytes

    ex_sc = Exl3CheckpointSpec(b_dtype=h_dtypes.uint2, qtip_half_rate=True, qtip_codebook="mul1")
    _, meta_unif = _moe_sublayer_wire_and_meta_bytes("exl3", ex_sc, inter, h, e_tot, is_bucketed=False)
    _, meta_bkt = _moe_sublayer_wire_and_meta_bytes("exl3", ex_sc, inter, h, e_tot, is_bucketed=True)
    assert meta_bkt == 2 * meta_unif + e_tot * 9

    # copy.deepcopy rebuilds wire_ptrs to point at the copy's own wires (even without UVA).
    dup = copy.deepcopy(m1)
    assert int(dup.wire_ptrs_w13[0].item()) == int(dup.b_gate_proj_0_wire.data_ptr())
    assert int(dup.wire_ptrs_w13[0].item()) != int(m1.b_gate_proj_0_wire.data_ptr())
    assert int(dup.wire_ptrs_down[0].item()) == int(dup.b_down_proj_0_wire.data_ptr())
    assert int(dup.wire_ptrs_down[0].item()) != int(m1.b_down_proj_0_wire.data_ptr())

    # Ownership check rejects passing down_proj pointer table to w13.
    assert sp2.words < sp3.words
    with pytest.raises(ValueError, match="ownership mismatch"):
        check_exl3_multirate_decode_args(
            torch.empty((1, h), dtype=torch.bfloat16),
            m1.wire_ptrs_down,
            m1.fmt_slots_down,
            m1.su_global_down_proj,
            m1.sv_global_down_proj,
            torch.zeros((1, 2), dtype=torch.int32),
            None,
            torch.empty((2, h), dtype=torch.bfloat16),
            None,
            None,
            fmt_names=m1._down_fmts,
            shape_n=h,
            shape_k=inter,
            m=1,
            topk=2,
            e_local=e_tot,
            max_tiles=2,
            allow_cpu=True,
            expected_wire_sig=m1._exl3_owner_sig("w13"),
        )


def test_exl3_clamped_relu2_schedule_workspace_and_keys() -> None:
    """Clamped-ReLU2 EXL3 MoE sizes smaller w13 workspace, separates tuning keys, and rejects bad clamp."""
    from ora_vllm.kernels.exact_wire.exl3_kernels import (
        check_exl3_decode_args,
        check_exl3_had128_in_args,
    )
    from ora_vllm.kernels.exact_wire.moe import (
        Exl3ExactMoeExperts,
        Exl3ExactMoeWorkspace,
        moe_kernel_specs,
        plan_exl3_schedule,
    )
    from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
    from ora_vllm.kernels.tune.store import exact_moe_exl3_key

    h, inter, e_cnt, topk = 512, 512, 8, 2
    s_silu, w_silu = Exl3ExactMoeWorkspace.nbytes(
        hidden=h, inter=inter, topk=topk, e_local=e_cnt, max_tokens=16,
        act_dtype=torch.bfloat16, activation="silu",
    )
    s_cr2, w_cr2 = Exl3ExactMoeWorkspace.nbytes(
        hidden=h, inter=inter, topk=topk, e_local=e_cnt, max_tokens=16,
        act_dtype=torch.bfloat16, activation="clamped_relu2",
    )
    assert s_cr2 < s_silu and w_cr2 < w_silu

    # Tuning key backward compatibility (am0/am1 unchanged) and am2 separation.
    k0 = exact_moe_exl3_key("K2.5:mul1", inter, h, topk, torch.bfloat16, False, False)
    k1 = exact_moe_exl3_key("K2.5:mul1", h, inter, topk, torch.bfloat16, True, True)
    k2 = exact_moe_exl3_key("K2.5:mul1", h, inter, topk, torch.bfloat16, False, True, act_kind=2)
    assert "|am0|ff0" in k0 and "|am1|ff1" in k1 and "|am2|ff1" in k2

    sched_dir = plan_exl3_schedule(
        m=4, topk=topk, hidden=h, inter=inter, e_local=e_cnt,
        fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", sm_count=128, sm_major=12,
        activation="clamped_relu2",
    )
    assert sched_dir.direct and sched_dir.w13_n == inter and sched_dir.act_kind == 2

    sp = resolve_exl3_spec("K2.5:mul1")
    w13 = torch.zeros((e_cnt, inter // 128, h // 256, sp.words * 128), dtype=torch.int32)
    w2 = torch.zeros((e_cnt, h // 128, inter // 256, sp.words * 128), dtype=torch.int32)
    su13 = torch.ones((e_cnt, h), dtype=torch.float16)
    sv13 = torch.ones((e_cnt, inter), dtype=torch.float16)
    su2 = torch.ones((e_cnt, inter), dtype=torch.float16)
    sv2 = torch.ones((e_cnt, h), dtype=torch.float16)

    for bad_clamp in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="clamp_limit > 0"):
            Exl3ExactMoeExperts(
                fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", wire13=w13, su13=su13, sv13=sv13,
                wire2=w2, su2=su2, sv2=sv2, hidden=h, inter=inter, num_experts=e_cnt,
                act_dtype=torch.bfloat16, clamp_limit=bad_clamp, activation="clamped_relu2",
            )

    mod = Exl3ExactMoeExperts(
        fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", wire13=w13, su13=su13, sv13=sv13,
        wire2=w2, su2=su2, sv2=sv2, hidden=h, inter=inter, num_experts=e_cnt,
        act_dtype=torch.bfloat16, clamp_limit=7.0, activation="clamped_relu2",
    )
    assert mod.activation == "clamped_relu2" and mod.act_kind == 2 and mod.w13_n == inter
    specs = moe_kernel_specs(mod.kernel_shape, topk, (1, 12, 24, 128), sm_count=128, sm_major=12)
    assert any(kw.get("act_kind") == 2 for _, kw in specs)

    # Low-level validators also reject non-positive clamp_limit for act_kind=2.
    with pytest.raises(ValueError, match="clamp_limit > 0"):
        check_exl3_decode_args(
            torch.empty((2, inter), dtype=torch.bfloat16), w2, su2, sv2,
            torch.zeros((1, 2), dtype=torch.int32), None,
            torch.empty((2, h), dtype=torch.bfloat16), None, None,
            spec=sp, shape_n=h, shape_k=inter, m=1, topk=2, e_local=e_cnt,
            max_tiles=2, act_kind=2, clamp_limit=0.0, allow_cpu=True,
        )
    with pytest.raises(ValueError, match="clamp_limit > 0"):
        check_exl3_had128_in_args(
            torch.empty((8, inter), dtype=torch.bfloat16), su2,
            torch.zeros((128,), dtype=torch.int32),
            torch.empty((8, inter), dtype=torch.float16),
            torch.empty((8,), dtype=torch.float32),
            shape_k=inter, m=1, topk=2, e_local=e_cnt, max_tiles=1, kT=8,
            act_kind=2, grouped=True, clamp_limit=-2.0, allow_cpu=True,
        )
