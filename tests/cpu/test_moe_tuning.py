"""CPU tests for MoE tuning-store resolution and CLI checkpoint discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch


def test_moe_tuning_store_resolution_and_cli_discovery(tmp_path: Path) -> None:
    """MoE tuning keys round-trip, validate workspace bounds, invalidate cleanly, and CLI discovers MoE cells."""
    from ora_vllm import cli
    from ora_vllm.kernels.exact_wire.moe import (
        moe_kernel_specs,
        plan_schedule,
        resolve_exl3_schedule,
        resolve_schedule,
        validate_moe_gguf_decode_knobs,
        validate_moe_pass_knobs,
    )
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell
    from ora_vllm.kernels.tune.store import (
        TuningStore,
        exact_moe_exl3_key,
        exact_moe_gguf_key,
        exact_moe_pass_key,
        reset_store,
        set_store,
    )

    # Validation rejects oversized split_k, mismatched kT, and workspace-overflowing pass knobs.
    assert validate_moe_gguf_decode_knobs(
        {"mode": 2, "tile_n": 128, "kT": 2, "split_k": 99, "copies": 0},
        fmt_name="Q1_0", shape_n=5120, shape_k=2304, act_kind=1,
    ) is None
    assert validate_moe_gguf_decode_knobs(
        {"mode": 2, "tile_n": 128, "kT": 8, "split_k": 3, "copies": 0},
        fmt_name="Q1_0", shape_n=5120, shape_k=2304, act_kind=1,
    ) is None
    assert validate_moe_pass_knobs(
        {"engine": "prefill_bf16", "kT": 64, "tn13": 128, "tn2": 128},
        family="gguf", m=16, topk=6, hidden=2048, inter=512, e_local=256,
        fmt_13="IQ2_XXS", fmt_2="IQ2_XS", sm_major=12, direct_max_m=8, prefill_min_m=128,
    ) is None

    st = TuningStore()
    k13 = exact_moe_gguf_key("Q1_0", 4608, 5120, 6, 0, False)
    k2 = exact_moe_gguf_key("Q1_0", 5120, 2304, 6, 1, True)
    kp = exact_moe_pass_key("gguf", "Q1_0", "Q1_0", 5120, 2304, 256, 6, "silu", torch.bfloat16)
    ke = exact_moe_exl3_key("K2.5:mul1", 1024, 2048, 8, torch.bfloat16, False, False)
    st.put_exact_dense(120, k13, 1, {"mode": 2, "tile_n": 128, "kT": 2, "split_k": 5, "copies": 0})
    st.put_exact_dense(120, k2, 1, {"mode": 0, "tile_n": 128, "kT": 8, "split_k": 3, "copies": 0})
    st.put_exact_dense(120, kp, 128, {"engine": "prefill_bf16", "kT": 16, "tn13": 128, "tn2": 128})
    st.put_exact_dense(120, ke, 1, {"split_k": 4})

    saved = st.save(tmp_path / "moe_tune.json")
    loaded = TuningStore.load(saved)
    try:
        set_store(loaded)
        sched = resolve_schedule(
            m=1, topk=6, hidden=5120, inter=2304, e_local=256,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
        )
        assert sched.sk13 == 5 and sched.eff_mode_2 == 0 and sched.eff_kt_2 == 8 and sched.sk2 == 3
        sched_pf = resolve_schedule(
            m=128, topk=6, hidden=5120, inter=2304, e_local=256,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
        )
        assert sched_pf.engine == "prefill_bf16" and sched_pf.kT == 16
        sched_ex = resolve_exl3_schedule(
            m=1, topk=8, hidden=2048, inter=512, e_local=256,
            fmt_13="K2.5:mul1", fmt_2="K2.5:mul1", sm_count=188, sm_major=12, sm_version=120,
            act_dtype=torch.bfloat16,
        )
        assert sched_ex.sk13 == 4
        # Precompile specs include tuned Mode 0 w2 kernel alongside heuristic Mode 2.
        specs = moe_kernel_specs(
            ("gguf", "Q1_0", "Q1_0", 5120, 2304, 256, 8, 128, "silu"),
            6, [1], sm_count=188, sm_major=12, sm_version=120,
        )
        modes_seen = {kw.get("mode") for _, kw in specs if "mode" in kw}
        assert {0, 2}.issubset(modes_seen)
    finally:
        reset_store()

    # After reset_store, resolve_schedule returns baseline heuristic cleanly.
    base = plan_schedule(
        m=1, topk=6, hidden=5120, inter=2304, e_local=256,
        fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12,
    )
    assert resolve_schedule(
        m=1, topk=6, hidden=5120, inter=2304, e_local=256,
        fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
    ) == base

    # CLI checkpoint discovery finds uniform MoE, bucketed EXL3 MoE, dense shared experts, and lm_head.
    ckpt_dir = tmp_path / "ckpt_moe"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quantization": {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": {
                            "model.layers.0.mlp.experts.gate_up_proj": {"quant_algo": "IQ2_XXS"},
                            "model.layers.0.mlp.experts.down_proj": {"quant_algo": "IQ2_XS"},
                            "model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "IQ3_S"},
                            "model.layers.0.mlp.shared_expert.up_proj": {"quant_algo": "IQ3_S"},
                            "model.layers.0.mlp.shared_expert.down_proj": {"quant_algo": "IQ4_XS"},
                        },
                    },
                    "moe_expert_formats": {
                        "model.layers.1.mlp.experts": {
                            "formats": {
                                "K2.5:mul1": {
                                    "use_qtip_trellis": True,
                                    "b_dtype": "uint2",
                                    "qtip_codebook": "mul1",
                                    "qtip_hadamard_block": 128,
                                    "qtip_half_rate": True,
                                },
                                "K3:mul1": {
                                    "use_qtip_trellis": True,
                                    "b_dtype": "uint3",
                                    "qtip_codebook": "mul1",
                                    "qtip_hadamard_block": 128,
                                },
                            },
                            "gate_proj": ["K2.5:mul1", "K2.5:mul1", "K2.5:mul1", "K3:mul1"],
                            "up_proj": ["K2.5:mul1", "K2.5:mul1", "K2.5:mul1", "K3:mul1"],
                            "down_proj": ["K2.5:mul1", "K2.5:mul1", "K3:mul1", "K3:mul1"],
                        }
                    },
                    "gguf_embeddings": {
                        "lm_head": {"ggml_type_name": "Q5_K", "shape": [65536, 2048]}
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cells = cli._discover_cells_from_checkpoint(ckpt_dir)
    assert any(isinstance(c, MoeDecodeTuneCell) and c.family == "gguf" and c.fmt == "IQ2_XXS" for c in cells)
    assert any(isinstance(c, MoeDecodeTuneCell) and c.family == "gguf" and c.fmt == "IQ2_XS" and c.fuse_finalize for c in cells)
    # Mixed-rate EXL3 uses single-launch multi-rate dispatch (no per-bucket split-K cells).
    assert not any(isinstance(c, MoeDecodeTuneCell) and c.family == "exl3" and c.is_bucketed for c in cells)
    assert any(isinstance(c, MoePassTuneCell) and c.family == "gguf" and c.e_local == 4 for c in cells)
    assert any(isinstance(c, TuneCell) and c.fmt == "Q5_K" and c.shape_n == 65536 for c in cells)
    # Tier ordering: MoeDecodeTuneCell first, TuneCell second, MoePassTuneCell last.
    tiers = [0 if isinstance(c, MoeDecodeTuneCell) else (1 if isinstance(c, TuneCell) else 2) for c in cells]
    assert tiers == sorted(tiers)

    # Regression checks: W13-only override must NOT leak into W2, larger-M winners must NOT
    # override smaller M with different heuristic or across prefill_min_m, and malformed store rows fail cleanly.
    st2 = TuningStore()
    st2.put_exact_dense(120, exact_moe_gguf_key("Q1_0", 4608, 5120, 6, 0, False), 1, {"mode": 0, "tile_n": 128, "kT": 8, "split_k": 4, "copies": 0})
    st2.put_exact_dense(120, exact_moe_gguf_key("Q1_0", 5120, 2304, 6, 1, True), 4, {"mode": 0, "tile_n": 128, "kT": 8, "split_k": 1, "copies": 0})
    st2.put_exact_dense(120, exact_moe_pass_key("gguf", "Q1_0", "Q1_0", 4096, 4096, 4, 2, "silu", torch.bfloat16), 128, {"engine": "prefill_bf16", "kT": 16, "tn13": 128, "tn2": 128})
    try:
        set_store(st2)
        s_w13_only = resolve_schedule(
            m=1, topk=6, hidden=5120, inter=2304, e_local=256,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
        )
        # W13 took Mode 0; W2 MUST stay Mode 2 (kT=2) with its M=1 heuristic split_k (not M=4's sk=1!)
        assert s_w13_only.eff_mode_13 == 0 and s_w13_only.sk13 == 4
        assert s_w13_only.eff_mode_2 == 2 and s_w13_only.eff_kt_2 == 2 and s_w13_only.sk2 == 3
        # M=16 grouped decode MUST NOT take M=128 prefill_bf16 winner
        s_m16 = resolve_schedule(
            m=16, topk=2, hidden=4096, inter=4096, e_local=4,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=128, sm_major=12, sm_version=120,
        )
        assert s_m16.engine == "p1_grouped"
        # Explicit {"_base": True} barrier at M=1 blocks M=4 even if heuristic matches
        st2.put_exact_dense(120, exact_moe_gguf_key("Q1_0", 5120, 2304, 6, 1, True), 1, {"_base": True})
        assert resolve_schedule(
            m=1, topk=6, hidden=5120, inter=2304, e_local=256,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
        ).eff_mode_2 == 2
        # Oversized stored M=32768 pass row must NOT crash valid M=128 request; M=8 must NOT override M=4/M=7.
        st2.put_exact_dense(
            120,
            exact_moe_pass_key("gguf", "Q1_0", "Q1_0", 5120, 2304, 256, 8, "silu", torch.bfloat16),
            32768,
            {"engine": "prefill_bf16", "kT": 16, "tn13": 128, "tn2": 128},
        )
        s_m128_safe = resolve_schedule(
            m=128, topk=8, hidden=5120, inter=2304, e_local=256,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
        )
        assert s_m128_safe.engine == "prefill_bf16"
        st2.put_exact_dense(
            120,
            exact_moe_gguf_key("Q1_0", 4608, 5120, 6, 0, False),
            8,
            {"mode": 0, "tile_n": 128, "kT": 8, "split_k": 1, "copies": 0},
        )
        s_m4_exact = resolve_schedule(
            m=4, topk=6, hidden=5120, inter=2304, e_local=256,
            fmt_13="Q1_0", fmt_2="Q1_0", sm_count=188, sm_major=12, sm_version=120,
        )
        assert s_m4_exact.eff_mode_13 == 2
    finally:
        reset_store()

    # Cross-format strict reload (equal-shape codecs MXFP4 vs IQ4_XS and K2:mul1 vs K2:mcg) must fail atomically,
    # and check_decode_args rejects mismatched expert_wire_ptrs (e.g. W2 table passed to W13).
    from ora_vllm.kernels.exact_wire.moe import Exl3ExactMoeExperts, GgufExactMoeExperts
    from ora_vllm.kernels.formats.exl3 import resolve_exl3_spec
    from ora_vllm.kernels.formats.gguf.exact_wire import get_exact_wire_spec

    sp_mx = get_exact_wire_spec("MXFP4")
    w_mx13 = torch.zeros((2, 4, 1, sp_mx.words * 128), dtype=torch.int32)
    w_mx2 = torch.zeros((2, 2, 1, sp_mx.words * 128), dtype=torch.int32)
    m_mx = GgufExactMoeExperts(
        fmt_13="MXFP4", fmt_2="MXFP4", wire13=w_mx13.clone(), dscale13=None,
        wire2=w_mx2.clone(), dscale2=None, hidden=256, inter=256, num_experts=2,
    )
    m_iq4 = GgufExactMoeExperts(
        fmt_13="IQ4_XS", fmt_2="IQ4_XS", wire13=w_mx13.clone(), dscale13=None,
        wire2=w_mx2.clone(), dscale2=None, hidden=256, inter=256, num_experts=2,
    )
    with pytest.raises(ValueError, match="format signature"):
        m_iq4.load_state_dict(m_mx.state_dict(), strict=True)

    sp_k2 = resolve_exl3_spec("K2:mul1")
    ew13 = torch.zeros((2, 4, 1, sp_k2.words * 128), dtype=torch.int32)
    ew2 = torch.zeros((2, 2, 1, sp_k2.words * 128), dtype=torch.int32)
    m_mul1 = Exl3ExactMoeExperts(
        fmt_13="K2:mul1", fmt_2="K2:mul1", wire13=ew13.clone(), su13=None, sv13=None,
        wire2=ew2.clone(), su2=None, sv2=None, hidden=256, inter=256, num_experts=2,
    )
    m_mcg = Exl3ExactMoeExperts(
        fmt_13="K2:mcg", fmt_2="K2:mcg", wire13=ew13.clone(), su13=None, sv13=None,
        wire2=ew2.clone(), su2=None, sv2=None, hidden=256, inter=256, num_experts=2,
    )
    with pytest.raises(ValueError, match="format signature"):
        m_mcg.load_state_dict(m_mul1.state_dict(), strict=True)

    from ora_vllm.kernels.exact_wire.kernels import check_decode_args

    m_split_cpu = GgufExactMoeExperts(
        fmt_13="MXFP4", fmt_2="MXFP4",
        wire13=w_mx13[:1].clone(), dscale13=None, wire13_uva=w_mx13[1:].clone(), wire13_gpu_experts=(0,),
        wire2=w_mx2[:1].clone(), dscale2=None, wire2_uva=w_mx2[1:].clone(), wire2_gpu_experts=(0,),
        hidden=256, inter=256, num_experts=2,
    )
    # Same-device .to("cpu") must preserve pointer-table storage identity
    p13_before = int(m_split_cpu.wire13_ptrs.data_ptr())
    m_split_cpu.to("cpu")
    assert int(m_split_cpu.wire13_ptrs.data_ptr()) == p13_before
    # Passing W2's pointer table to W13 check must fail ownership validation
    with pytest.raises(ValueError, match="ownership mismatch"):
        check_decode_args(
            torch.empty((1, 256), dtype=torch.bfloat16),
            m_split_cpu.wire13,
            None,
            torch.zeros((1, 2), dtype=torch.int32),
            None,
            torch.empty((2, 512), dtype=torch.bfloat16),
            None,
            None,
            spec=sp_mx, shape_n=512, shape_k=256, m=1, topk=2, e_local=2,
            max_tiles=2, tile_n=128, mode=2, split_k=1, act_mul=False, direct=True,
            copies=0, allow_cpu=True, expert_wire_ptrs=m_split_cpu.wire2_ptrs,
        )

    # Strict validation rejects string bools, non-finite values, duplicate M, and unknown schema versions.
    assert validate_moe_pass_knobs(
        {"engine": "p1_grouped", "kT": 8, "tn13": 128, "tn2": 128, "pre_had": "false"},
        family="exl3", m=16, topk=2, hidden=1024, inter=512, e_local=8,
        fmt_13="K2:mcg", fmt_2="K2:mcg", sm_major=12, direct_max_m=5, prefill_min_m=128,
    ) is None
    with pytest.raises(ValueError, match="Duplicate tuning M=1"):
        TuningStore({"120": {"k": [[1, {"mode": 2}], [1, {"mode": 0}]]}})
    bad_ver = tmp_path / "bad_ver.json"
    bad_ver.write_text(json.dumps({"schema_version": 99, "entries": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        TuningStore.load(bad_ver)

    # check_decode_args rejects clamped_relu2 with clamp_limit <= 0
    from ora_vllm.kernels.exact_wire.kernels import check_decode_args
    from ora_vllm.kernels.formats.gguf.exact_wire import get_exact_wire_spec

    sp_q1 = get_exact_wire_spec("Q1_0")
    with pytest.raises(ValueError, match="clamp_limit > 0"):
        check_decode_args(
            torch.empty((2, 256), dtype=torch.bfloat16),
            torch.empty((2, 2, 1, sp_q1.words * 128), dtype=torch.int32),
            None,
            torch.zeros((1, 2), dtype=torch.int32),
            None,
            torch.empty((2, 256), dtype=torch.bfloat16),
            None,
            None,
            spec=sp_q1, shape_n=256, shape_k=256, m=1, topk=2, e_local=2,
            max_tiles=2, tile_n=128, mode=2, split_k=1, act_mul=False, direct=True,
            copies=0, allow_cpu=True, act_kind=2, clamp_limit=0.0,
        )

    # Packed NemoChonk (moe_latent_size) + uniform EXL3 + DeepSeek-V4.1 MLA/engram discovery
    nemo_dir = tmp_path / "nemo_packed"
    nemo_dir.mkdir()
    (nemo_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mistral5",
                "hidden_size": 4096,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "top_k": 50,  # sampling top_k must NOT override num_experts_per_tok
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quantization": {
                        "quant_algo": "MIXED_PRECISION",
                        "quantized_layers": {
                            "model.layers.0.mlp.experts.w1": {"quant_algo": "IQ2_XXS"},
                            "model.layers.0.mlp.experts.w2": {"quant_algo": "IQ2_XXS"},
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    nemo_cells = cli._discover_cells_from_checkpoint(nemo_dir)
    assert any(
        isinstance(c, MoeDecodeTuneCell) and c.shape_n == 4096 and c.shape_k == 768 and c.topk == 10 and c.act_kind == 0
        for c in nemo_cells
    )
    assert any(
        isinstance(c, MoeDecodeTuneCell) and c.shape_n == 768 and c.shape_k == 4096 and c.topk == 10 and c.act_kind == 2
        for c in nemo_cells
    )

    exl3_dir = tmp_path / "uniform_exl3"
    exl3_dir.mkdir()
    (exl3_dir / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 16,
                "num_experts_per_tok": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "quantization_config": {
                    "quant_method": "humming",
                    "use_qtip_trellis": True,
                    "b_dtype": "uint2",
                    "qtip_codebook": "mcg",
                    "qtip_hadamard_block": 128,
                    "ignore": ["*self_attn*"],
                },
            }
        ),
        encoding="utf-8",
    )
    ex_cells = cli._discover_cells_from_checkpoint(exl3_dir)
    assert any(isinstance(c, MoeDecodeTuneCell) and c.family == "exl3" and c.fmt == "K2:mcg" for c in ex_cells)
    assert any(isinstance(c, MoePassTuneCell) and c.family == "exl3" and c.fmt_13 == "K2:mcg" for c in ex_cells)
    # Excluded self_attn projections must NOT be emitted as EXL3 dense cells.
    assert not any(isinstance(c, TuneCell) and c.family == "exl3" for c in ex_cells)

    # GGUF bucketed cells colliding on the same store key deduplicate to ONE cell keeping the heaviest representative.
    b_dedup = tmp_path / "bucket_dedup"
    b_dedup.mkdir()
    (b_dedup / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "num_experts": 128,
                "num_experts_per_tok": 4,
                "quantization_config": {
                    "quant_method": "modelopt",
                    "moe_expert_formats": {
                        "model.layers.0.mlp.experts": {
                            "formats": {
                                "IQ2_XXS": {"quant_algo": "IQ2_XXS"},
                                "IQ2_XS": {"quant_algo": "IQ2_XS"},
                            },
                            "gate_proj": ["IQ2_XXS"] * 40 + ["IQ2_XS"] * 88,
                            "up_proj": ["IQ2_XXS"] * 40 + ["IQ2_XS"] * 88,
                            "down_proj": ["IQ2_XXS"] * 40 + ["IQ2_XS"] * 88,
                        },
                        "model.layers.1.mlp.experts": {
                            "formats": {
                                "IQ2_XXS": {"quant_algo": "IQ2_XXS"},
                                "IQ2_XS": {"quant_algo": "IQ2_XS"},
                            },
                            "gate_proj": ["IQ2_XXS"] * 60 + ["IQ2_XS"] * 68,
                            "up_proj": ["IQ2_XXS"] * 60 + ["IQ2_XS"] * 68,
                            "down_proj": ["IQ2_XXS"] * 60 + ["IQ2_XS"] * 68,
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    dd_cells = [
        c for c in cli._discover_cells_from_checkpoint(b_dedup)
        if isinstance(c, MoeDecodeTuneCell) and c.fmt == "IQ2_XXS" and c.act_kind == 0
    ]
    assert len(dd_cells) == 1 and dd_cells[0].e_local == 60


def test_search_m_point_strict_deadlines_default_check_and_stage2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict deadline boundaries, default rel_l2 validation, and Stage-2 refinement."""
    import ora_vllm.kernels.tune.quick.timing as timing_mod
    from ora_vllm.kernels.tune.quick.search import SearchResult, SearchStatus, search_m_point

    ones = torch.ones(4, 4)
    bad = torch.full((4, 4), 5.0)
    times = {"base": 100.0, "c1": 80.0, "c1_s2": 60.0, "base_s2": 70.0}

    with pytest.raises(ValueError, match="WINNER"):
        SearchResult(SearchStatus.WINNER, plan=None)

    now = [0.0]
    monkeypatch.setattr(timing_mod.time, "monotonic", lambda: now[0])

    # 1. Expired before base -> TIMED_OUT with zero run_once calls.
    now[0] = 10.0
    events: list[str] = []
    res = search_m_point(
        label="dense",
        m=1,
        base="base",
        cands=["c1"],
        run_once=lambda p: events.append(f"run:{p}") or ones,
        make_timer=lambda p: lambda: events.append(f"time:{p}") or times[p],
        min_gain=0.05,
        deadline=10.0,
        strict_deadline=True,
    )
    assert res.status is SearchStatus.TIMED_OUT and events == []

    # 2. Default _rel_l2 rejects numerically bad candidate; Stage 2 still refines base on empty Stage 1.
    now[0] = 0.0
    res_bad_s2 = search_m_point(
        label="dense",
        m=16,
        base="base",
        cands=["bad"],
        run_once=lambda p: bad if p == "bad" else ones,
        make_timer=lambda p: lambda: times[p],
        min_gain=0.05,
        deadline=10.0,
        stage2_cands=lambda p: [f"{p}_s2"],
        strict_deadline=True,
    )
    assert res_bad_s2.status is SearchStatus.WINNER and res_bad_s2.plan == "base_s2"

    # 3. Stage 2 refines Stage-1 winner with no extra post-filter clock read.
    reads = [0]

    def _counting_clock() -> float:
        reads[0] += 1
        return 0.0

    monkeypatch.setattr(timing_mod.time, "monotonic", _counting_clock)
    res_s2 = search_m_point(
        label="dense",
        m=64,
        base="base",
        cands=["c1"],
        run_once=lambda _p: ones,
        make_timer=lambda p: lambda: times[p],
        min_gain=0.05,
        deadline=10.0,
        stage2_cands=lambda p: [f"{p}_s2"],
        strict_deadline=True,
    )
    assert res_s2.status is SearchStatus.WINNER and res_s2.plan == "c1_s2"
    # Expected clock reads: 1 pre-base + 1 s1-val + 1 post-s1 + 1 s1-time + 1 pre-s2 + 1 s2-val +
    # 1 s2-time + 1 pre-abba + 5 inside _abba_confirm_status + 1 post-abba = 14.
    assert reads[0] == 14

    # 3b. Failed ABBA (gain too small) does not read the clock again after _abba_confirm_status;
    #     validation expiry still runs the strict post-validation clock check.
    reads[0] = 0
    res_fail_abba = search_m_point(
        label="dense",
        m=1,
        base="base",
        cands=["c1"],
        run_once=lambda _p: ones,
        make_timer=lambda p: lambda: 99.0 if p == "c1" else 100.0,
        min_gain=0.05,
        deadline=10.0,
        strict_deadline=True,
    )
    assert res_fail_abba.status is SearchStatus.NO_WINNER
    # 1 pre-base + 1 s1-val + 1 post-s1 + 1 s1-time + 1 pre-abba + 5 inside _abba_confirm_status = 10.
    assert reads[0] == 10

    val_reads = [0]

    def _expire_on_second_read() -> float:
        val_reads[0] += 1
        return 0.0 if val_reads[0] == 1 else 10.0

    monkeypatch.setattr(timing_mod.time, "monotonic", _expire_on_second_read)
    res_val_exp = search_m_point(
        label="dense",
        m=1,
        base="base",
        cands=["c1"],
        run_once=lambda _p: ones,
        make_timer=lambda p: lambda: times[p],
        min_gain=0.05,
        deadline=10.0,
        strict_deadline=True,
    )
    assert res_val_exp.status is SearchStatus.TIMED_OUT
    # 1 pre-base (0.0) + 1 s1-val (10.0 -> break) + 1 strict post-s1 check (10.0) = 3.
    assert val_reads[0] == 3

    # 3c. Deadline expiring before Stage 2 while base is still best reports TIMED_OUT, not NO_WINNER.
    now[0] = 0.0
    monkeypatch.setattr(timing_mod.time, "monotonic", lambda: now[0])

    def _expire_on_s1_time(p: str):
        def _t() -> float:
            if p == "c1":
                now[0] = 10.0
            return 100.0

        return _t

    res_s2_skip = search_m_point(
        label="dense",
        m=64,
        base="base",
        cands=["c1"],
        run_once=lambda _p: ones,
        make_timer=_expire_on_s1_time,
        min_gain=0.05,
        deadline=10.0,
        stage2_cands=lambda p: [f"{p}_s2"],
        strict_deadline=True,
    )
    assert res_s2_skip.status is SearchStatus.TIMED_OUT

    # 4. Deadline hits inside ABBA (call 4) and right after ABBA final sample (call 6) -> TIMED_OUT.
    monkeypatch.setattr(timing_mod.time, "monotonic", lambda: now[0])
    for expire_at in (4, 6):
        now[0] = 0.0
        ticks = [0]

        def _tick(p: str, _exp=expire_at, _ticks=ticks):
            def _t() -> float:
                _ticks[0] += 1
                if _ticks[0] == _exp:
                    now[0] = 10.0
                return times[p]

            return _t

        r = search_m_point(
            label="dense",
            m=1,
            base="base",
            cands=["c1"],
            run_once=lambda _p: ones,
            make_timer=_tick,
            min_gain=0.05,
            deadline=10.0,
            strict_deadline=True,
        )
        assert r.status is SearchStatus.TIMED_OUT and ticks[0] == expire_at


def test_search_m_point_moe_deadlines_validation_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-strict MoE deadlines, custom check_candidate on valid outputs, and cleanup hooks."""
    import ora_vllm.kernels.tune.quick.timing as timing_mod
    from ora_vllm.kernels.tune.quick.search import SearchStatus, search_m_point

    ones = torch.ones(4, 4)
    times = {"base": 100.0, "c1": 80.0, "c2": 70.0}
    now = [0.0]
    monkeypatch.setattr(timing_mod.time, "monotonic", lambda: now[0])

    # 1. Clock crosses deadline DURING the last candidate's coarse timing -> ABBA runs to completion.
    moe_ticks: list[str] = []

    def _moe_timer(p: str):
        def _t() -> float:
            moe_ticks.append(p)
            if len(moe_ticks) == 2:
                now[0] = 10.0
            return times[p]

        return _t

    res_win = search_m_point(
        label="moe",
        m=1,
        base="base",
        cands=["c1"],
        run_once=lambda _p: ones,
        make_timer=_moe_timer,
        min_gain=0.05,
        deadline=10.0,
        strict_deadline=False,
    )
    assert res_win.status is SearchStatus.WINNER and res_win.plan == "c1"
    assert moe_ticks == ["base", "c1", "base", "c1", "c1", "base"]

    # 2. Clock crosses deadline BEFORE second candidate's coarse timing -> TIMED_OUT with no ABBA.
    now[0] = 0.0
    moe_to_ticks: list[str] = []

    def _moe_to_timer(p: str):
        def _t() -> float:
            moe_to_ticks.append(p)
            if len(moe_to_ticks) == 2:
                now[0] = 10.0
            return times[p]

        return _t

    res_to = search_m_point(
        label="moe",
        m=1,
        base="base",
        cands=["c1", "c2"],
        run_once=lambda _p: ones,
        make_timer=_moe_to_timer,
        min_gain=0.05,
        deadline=10.0,
        strict_deadline=False,
    )
    assert res_to.status is SearchStatus.TIMED_OUT and moe_to_ticks == ["base", "c1"]

    # 3. Clock expires DURING final candidate validation (all rejected) -> NO_WINNER, not TIMED_OUT.
    now[0] = 0.0
    cleanups = [0]

    def _run_expire_last(p: str) -> torch.Tensor:
        if p == "raise":
            raise RuntimeError("boom")
        if p == "valid_but_rejected":
            now[0] = 10.0
        # Return numerically identical `ones` so ONLY check_candidate can reject it!
        return ones

    res_rej = search_m_point(
        label="moe",
        m=1,
        base="base",
        cands=["raise", "valid_but_rejected"],
        run_once=_run_expire_last,
        make_timer=lambda p: lambda: times.get(p, 50.0),
        min_gain=0.05,
        deadline=10.0,
        check_candidate=lambda _p, _got, _ref: False,
        cleanup_candidate=lambda: cleanups.__setitem__(0, cleanups[0] + 1),
        strict_deadline=False,
    )
    assert res_rej.status is SearchStatus.NO_WINNER and cleanups[0] == 2


def test_moe_pass_caller_policies_and_clone_before_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run real search_m_point through tune_moe_pass_cell to verify empty-cand, _base, winner, and sync order."""
    from types import SimpleNamespace

    import ora_vllm.kernels.tune.quick.moe_pass as moe_pass_mod
    import ora_vllm.kernels.tune.quick.timing as timing_mod
    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.tune.quick.cells import MoePassTuneCell
    from ora_vllm.kernels.tune.store import TuningStore, exact_moe_pass_key

    sm120 = Arch(120, Arch.for_sm(120).heuristics, name="Fake SM120", num_sms=188)
    pass_cell = MoePassTuneCell("gguf", "IQ2_XS", "IQ2_XS", 512, 512, 8, 2, activation="silu")
    pass_key = exact_moe_pass_key("gguf", "IQ2_XS", "IQ2_XS", 512, 512, 8, 2, "silu", torch.bfloat16)
    cpu_dev = torch.device("cpu")

    with monkeypatch.context() as mp:
        mp.setattr(Arch, "of", staticmethod(lambda _idx=0: sm120))
        mp.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (16 * 1024**3, 24 * 1024**3))
        mp.setattr(torch.cuda, "empty_cache", lambda: None)
        mp.setattr(torch, "device", lambda *_a, **_kw: cpu_dev)
        mp.setattr(moe_pass_mod, "_synthetic_moe_gguf_wire", lambda *_a, **_kw: (torch.zeros(1), None))
        mp.setattr(moe_pass_mod.GgufExactMoeWorkspace, "allocate", staticmethod(lambda **_kw: object()))

        # 1. Empty candidates -> writes NOTHING; merging into saved store preserves existing winner.
        mp.setattr(moe_pass_mod, "GgufExactMoeExperts", lambda **_kw: SimpleNamespace(prewarm_tables=lambda: None))
        mp.setattr(moe_pass_mod, "_moe_pass_candidates", lambda *_a, **_kw: [])
        saved = TuningStore()
        saved.put_exact_dense(120, pass_key, 16, {"engine": "p1_grouped", "kT": 8})
        fresh = TuningStore()
        moe_pass_mod.tune_moe_pass_cell(pass_cell, fresh, m_grid=(16,))
        assert fresh.get_exact_dense(120, pass_key, 16) is None
        saved.merge_from(fresh)
        assert saved.get_exact_dense(120, pass_key, 16) == {"engine": "p1_grouped", "kT": 8}

        # 2. Real search_m_point: clone happens BEFORE synchronize on base ref so an async ref copy
        #    crossing the deadline during synchronize aborts before candidate validation (preserving
        #    a saved winner instead of writing {"_base": True}).
        now = [0.0]
        trace: list[str] = []

        class _SyncTrackedTensor(torch.Tensor):
            def clone(self, *args, **kwargs):
                trace.append("clone")
                return super().clone(*args, **kwargs)

        def _fake_sync(_dev=None):
            trace.append("sync")
            if trace == ["base", "clone", "sync"]:
                now[0] = 10.0

        class _FakeExperts:
            def prewarm_tables(self):
                pass

            def __call__(self, x, ids, wts, *, outputs, workspace, schedule):
                del x, ids, wts, workspace
                if schedule == "cand_bad":
                    trace.append("cand_bad")
                    outputs.fill_(5.0)
                    return outputs
                trace.append("base")
                outputs.fill_(1.0)
                return outputs.as_subclass(_SyncTrackedTensor)

        mp.setattr(timing_mod.time, "monotonic", lambda: now[0])
        mp.setattr(torch.cuda, "synchronize", _fake_sync)
        mp.setattr(moe_pass_mod, "GgufExactMoeExperts", lambda **_kw: _FakeExperts())
        mp.setattr(moe_pass_mod, "plan_schedule", lambda **_kw: "base_sched")
        mp.setattr(moe_pass_mod, "_moe_pass_candidates", lambda *_a, **_kw: [({"engine": "bad"}, "cand_bad")])
        st_sync = TuningStore()
        moe_pass_mod.tune_moe_pass_cell(pass_cell, st_sync, m_grid=(16,), deadline=10.0)
        assert trace == ["base", "clone", "sync"]
        assert st_sync.get_exact_dense(120, pass_key, 16) is None

        # 3. Real search_m_point: winner persisted; rejected candidate writes {"_base": True}.
        mp.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
        now[0] = 0.0

        last_sched = ["base_sched"]

        class _GoodExperts:
            def prewarm_tables(self):
                pass

            def __call__(self, x, ids, wts, *, outputs, workspace, schedule):
                del x, ids, wts, workspace
                last_sched[0] = schedule
                outputs.fill_(1.0 if schedule != "cand_bad" else 9.0)
                return outputs

        mp.setattr(moe_pass_mod, "GgufExactMoeExperts", lambda **_kw: _GoodExperts())
        mp.setattr(moe_pass_mod, "_moe_pass_candidates", lambda *_a, **_kw: [({"engine": "fast"}, "cand_fast")])
        sched_times = {"base_sched": 100.0, "cand_fast": 70.0}

        def _fake_time(make_call, **_kw):
            make_call(0)()
            return sched_times[last_sched[0]]

        mp.setattr(moe_pass_mod, "_time_graphed_l2_cold", _fake_time)
        st_win = TuningStore()
        w = moe_pass_mod.tune_moe_pass_cell(pass_cell, st_win, m_grid=(16,), min_gain=0.05)
        assert st_win.get_exact_dense(120, pass_key, 16) == {"engine": "fast"}
        assert w[16]["plan"] == {"engine": "fast"}

        mp.setattr(moe_pass_mod, "_moe_pass_candidates", lambda *_a, **_kw: [({"engine": "bad"}, "cand_bad")])
        st_nw = TuningStore()
        moe_pass_mod.tune_moe_pass_cell(pass_cell, st_nw, m_grid=(16,), min_gain=0.05)
        assert st_nw.get_exact_dense(120, pass_key, 16) == {"_base": True}

        # 4. Non-strict deadline in moe_pass: expiring during the final candidate's coarse timing
        #    still runs ABBA to completion and persists the winner.
        now[0] = 0.0
        pass_ticks = [0]

        def _fake_time_expire_last(make_call, **_kw):
            pass_ticks[0] += 1
            make_call(0)()
            if pass_ticks[0] == 2:
                now[0] = 10.0
            return sched_times[last_sched[0]]

        mp.setattr(moe_pass_mod, "_moe_pass_candidates", lambda *_a, **_kw: [({"engine": "fast"}, "cand_fast")])
        mp.setattr(moe_pass_mod, "_time_graphed_l2_cold", _fake_time_expire_last)
        st_pass_nonstrict = TuningStore()
        w_ns = moe_pass_mod.tune_moe_pass_cell(
            pass_cell, st_pass_nonstrict, m_grid=(16,), min_gain=0.05, deadline=10.0
        )
        assert pass_ticks[0] == 6
        assert st_pass_nonstrict.get_exact_dense(120, pass_key, 16) == {"engine": "fast"}
        assert w_ns[16]["plan"] == {"engine": "fast"}

        # 5. Per-M workspace is released immediately after search_m_point (even when all candidates
        #    fail validation), before the next M point allocates its inputs and outputs.
        import gc
        import weakref

        class _TrackableWs:
            pass

        ws_refs: list[weakref.ref[_TrackableWs]] = []
        m1_released_before_m2_alloc = [False]

        def _alloc_trackable(**_kw):
            if ws_refs:
                gc.collect()
                m1_released_before_m2_alloc[0] = ws_refs[0]() is None
            obj = _TrackableWs()
            ws_refs.append(weakref.ref(obj))
            return obj

        mp.setattr(moe_pass_mod.GgufExactMoeWorkspace, "allocate", staticmethod(_alloc_trackable))
        mp.setattr(moe_pass_mod, "_moe_pass_candidates", lambda *_a, **_kw: [({"engine": "bad"}, "cand_bad")])
        st_ws = TuningStore()
        moe_pass_mod.tune_moe_pass_cell(pass_cell, st_ws, m_grid=(16, 32), min_gain=0.05)
        assert len(ws_refs) == 2
        assert m1_released_before_m2_alloc[0], "Previous M-point workspace leaked into next M allocation"


def test_moe_decode_and_dense_caller_policies_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run real search_m_point through tune_moe_decode_cell (GGUF & EXL3) and tune_cell."""
    from types import SimpleNamespace

    import ora_vllm.kernels.tune.quick.dense as dense_mod
    import ora_vllm.kernels.tune.quick.moe_decode as moe_dec_mod
    import ora_vllm.kernels.tune.quick.timing as timing_mod
    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.dense import DenseExactWirePlan
    from ora_vllm.kernels.tune.quick.cells import MoeDecodeTuneCell, TuneCell
    from ora_vllm.kernels.tune.store import (
        TuningStore,
        exact_dense_key,
        exact_moe_exl3_key,
        exact_moe_gguf_key,
    )

    sm120 = Arch(120, Arch.for_sm(120).heuristics, name="Fake SM120", num_sms=188)
    cpu_dev = torch.device("cpu")

    with monkeypatch.context() as mp:
        mp.setattr(Arch, "of", staticmethod(lambda _idx=0: sm120))
        mp.setattr(torch.cuda, "get_device_properties", lambda _idx=0: SimpleNamespace(L2_cache_size=64 * 1024 * 1024))
        mp.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (16 * 1024**3, 24 * 1024**3))
        mp.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
        mp.setattr(torch, "device", lambda *_a, **_kw: cpu_dev)
        mp.setattr(moe_dec_mod, "_synthetic_moe_gguf_wire", lambda *_a, **_kw: (torch.zeros(1), None))
        mp.setattr(moe_dec_mod, "_synthetic_moe_exl3_wire", lambda *_a, **_kw: (torch.zeros(1), torch.zeros(1), torch.zeros(1)))

        # 1. GGUF bucketed MoE decode: subtle dirty unowned row (< MMA_TOL) & dirty split counter
        #    are rejected (never timed) AND cleaned up, while clean faster candidate wins even if
        #    deadline crosses during its coarse timing!
        gguf_bkt = MoeDecodeTuneCell(
            "gguf", "IQ2_XS", 512, 512, 2, act_kind=0, fuse_finalize=False,
            e_local=4, num_experts=16, is_bucketed=True,
        )
        gguf_bkt_key = exact_moe_gguf_key("IQ2_XS", 512, 512, 2, 0, False, e_local=4, num_experts=16)
        cand_dirty_row = (0, 128, 8, 2, 0)
        cand_dirty_cnt = (0, 128, 8, 3, 0)
        cand_good = (0, 128, 8, 4, 0)
        observed_counters: list[int] = []
        in_timing = [False]
        timed_bkt_splits: list[int] = []

        def _fake_launch_p1(x, wire, ds, ids, aux, y, sp, sc, **kw):
            del x, wire, ds, ids, aux, sp
            sk = kw["split_k"]
            if in_timing[0]:
                timed_bkt_splits.append(sk)
                return
            if sc is not None:
                observed_counters.append(int(sc.abs().sum().item()))
            if kw["mode"] == 2:
                # Base writes only owned rows (row 0 in bucketed M=1, topk=2, e_local=4/16 -> 1 hit, 1 unowned).
                y[0].fill_(1.0)
            elif sk == 2:
                # Unowned row error 0.005 < MMA_TOL (0.015), so ONLY the unowned-row guard catches it.
                y[0].fill_(1.0)
                y[1].fill_(0.005)
            elif sk == 3:
                y[0].fill_(1.0)
                if sc is not None:
                    sc.fill_(1)  # Leaves nonzero counter!
            elif sk == 4:
                y[0].fill_(1.0)

        now = [0.0]
        time_calls = [0]

        def _fake_dec_time(make_call, **_kw):
            time_calls[0] += 1
            in_timing[0] = True
            try:
                make_call(0)()
            finally:
                in_timing[0] = False
            if time_calls[0] == 2:
                # Expire deadline during final candidate's coarse timing -> strict_deadline=False runs ABBA!
                now[0] = 10.0
            # Call 1 (base coarse), 3/6 (ABBA base) = 100.0; Call 2 (cand coarse), 4/5 (ABBA cand) = 70.0.
            return 100.0 if time_calls[0] in (1, 3, 6) else 70.0

        mp.setattr(timing_mod.time, "monotonic", lambda: now[0])
        mp.setattr(moe_dec_mod, "launch_p1_decode", _fake_launch_p1)
        mp.setattr(moe_dec_mod, "_moe_gguf_decode_candidates", lambda *_a, **_kw: [cand_dirty_row, cand_dirty_cnt, cand_good])
        mp.setattr(moe_dec_mod, "_time_graphed_l2_cold", _fake_dec_time)
        st_bkt = TuningStore()
        w_bkt = moe_dec_mod.tune_moe_decode_cell(gguf_bkt, st_bkt, m_grid=(1,), min_gain=0.05, deadline=10.0)
        assert observed_counters == [0, 0, 0], f"Counter was not zeroed between candidates: {observed_counters}"
        assert 2 not in timed_bkt_splits and 3 not in timed_bkt_splits
        assert 4 in timed_bkt_splits
        assert st_bkt.get_exact_dense(120, gguf_bkt_key, 1) == {
            "mode": 0, "tile_n": 128, "kT": 8, "split_k": 4, "copies": 0,
        }
        assert w_bkt[1]["plan"]["split_k"] == 4

        # 1b. GGUF fused finalize: dirty rb_done counter is rejected (never timed) & zeroed before next cand.
        gguf_fused = MoeDecodeTuneCell("gguf", "IQ2_XS", 512, 512, 2, act_kind=1, fuse_finalize=True)
        gguf_fused_key = exact_moe_gguf_key("IQ2_XS", 512, 512, 2, 1, True)
        cand_dirty_rb = (0, 128, 8, 2, 0)
        cand_clean_rb = (0, 128, 8, 4, 0)
        observed_rb: list[int] = []
        timed_rb_splits: list[int] = []

        def _fake_launch_p1_fused(x, wire, ds, ids, aux, y, sp, sc, **kw):
            del x, wire, ds, ids, aux, y, sp, sc
            sk = kw["split_k"]
            rb = kw["rb_done"]
            out = kw["out"]
            if in_timing[0]:
                timed_rb_splits.append(sk)
                return
            observed_rb.append(int(rb.abs().sum().item()))
            out.fill_(1.0)
            if kw["mode"] != 2 and sk == 2:
                rb.fill_(1)  # Leaves nonzero rb_done counter!

        now[0] = 0.0
        time_calls[0] = 0
        mp.setattr(moe_dec_mod, "launch_p1_decode", _fake_launch_p1_fused)
        mp.setattr(moe_dec_mod, "_moe_gguf_decode_candidates", lambda *_a, **_kw: [cand_dirty_rb, cand_clean_rb])
        st_fused = TuningStore()
        w_fused = moe_dec_mod.tune_moe_decode_cell(gguf_fused, st_fused, m_grid=(1,), min_gain=0.05)
        assert observed_rb == [0, 0, 0], f"rb_done was not zeroed between candidates: {observed_rb}"
        assert 2 not in timed_rb_splits and 4 in timed_rb_splits
        assert st_fused.get_exact_dense(120, gguf_fused_key, 1)["split_k"] == 4
        assert w_fused[1]["plan"]["split_k"] == 4

        # 2. EXL3 MoE decode: empty -> {"_base": True}; distinct bad split_k counter rejection
        #    (never timed, cleaned up) -> {"_base": True}; distinct winner + strict_deadline=False.
        exl3_dec = MoeDecodeTuneCell("exl3", "K2:mul1", 512, 512, 2, act_kind=0, fuse_finalize=False)
        exl3_key = exact_moe_exl3_key("K2:mul1", 512, 512, 2, torch.bfloat16, False, False, act_kind=0)
        mp.setattr(moe_dec_mod, "_moe_exl3_decode_candidates", lambda *_a, **_kw: [])
        st_ex_empty = TuningStore()
        moe_dec_mod.tune_moe_decode_cell(exl3_dec, st_ex_empty, m_grid=(1,))
        assert st_ex_empty.get_exact_dense(120, exl3_key, 1) == {"_base": True}

        exl3_base_seen: list[int] = []
        exl3_timed_splits: list[int] = []
        exl3_obs_sc: list[int] = []

        def _fake_launch_exl3_rej(x, wire, su, sv, ids, aux, y, sp, sc, **kw):
            del x, wire, su, sv, ids, aux, sp
            sk = kw["split_k"]
            if in_timing[0]:
                exl3_timed_splits.append(sk)
                return
            if not exl3_base_seen:
                exl3_base_seen.append(sk)
            if sc is not None:
                exl3_obs_sc.append(int(sc.abs().sum().item()))
            y.fill_(1.0)
            if sk == 4 and sc is not None:
                sc.fill_(3)

        now[0] = 0.0
        time_calls[0] = 0
        mp.setattr(moe_dec_mod, "launch_exl3_decode", _fake_launch_exl3_rej)
        mp.setattr(moe_dec_mod, "_moe_exl3_decode_candidates", lambda *_a, **_kw: [4])
        st_ex_rej = TuningStore()
        moe_dec_mod.tune_moe_decode_cell(exl3_dec, st_ex_rej, m_grid=(1,), min_gain=0.05)
        assert exl3_base_seen and exl3_base_seen[0] != 4
        assert exl3_timed_splits == [], f"Rejected EXL3 candidate reached timing: {exl3_timed_splits}"
        assert st_ex_rej.get_exact_dense(120, exl3_key, 1) == {"_base": True}

        # EXL3 decode winner (distinct from base_sk) + cleanup after dirty sk=3 + strict_deadline=False.
        exl3_obs_sc.clear()
        exl3_timed_splits.clear()

        def _fake_launch_exl3_win(x, wire, su, sv, ids, aux, y, sp, sc, **kw):
            del x, wire, su, sv, ids, aux, sp
            sk = kw["split_k"]
            if in_timing[0]:
                exl3_timed_splits.append(sk)
                return
            if sc is not None:
                exl3_obs_sc.append(int(sc.abs().sum().item()))
            y.fill_(1.0)
            if sk == 3 and sc is not None:
                sc.fill_(2)

        now[0] = 0.0
        time_calls[0] = 0
        mp.setattr(moe_dec_mod, "launch_exl3_decode", _fake_launch_exl3_win)
        mp.setattr(moe_dec_mod, "_moe_exl3_decode_candidates", lambda *_a, **_kw: [3, 4])
        st_ex_win = TuningStore()
        w_ex_win = moe_dec_mod.tune_moe_decode_cell(
            exl3_dec, st_ex_win, m_grid=(1,), min_gain=0.05, deadline=10.0
        )
        assert len(exl3_obs_sc) >= 2 and all(v == 0 for v in exl3_obs_sc)
        assert 3 not in exl3_timed_splits and 4 in exl3_timed_splits
        assert time_calls[0] == 6
        assert st_ex_win.get_exact_dense(120, exl3_key, 1) == {"split_k": 4}
        assert w_ex_win[1]["plan"] == {"split_k": 4}

        # 2b. Decode timeout during validation writes NOTHING to store (GGUF and EXL3),
        #     so merge_from cannot overwrite a saved winner with {"_base": True}.
        mp.setattr(moe_dec_mod, "launch_p1_decode", _fake_launch_p1)
        mp.setattr(moe_dec_mod, "_moe_gguf_decode_candidates", lambda *_a, **_kw: [cand_good])
        for fam, cell_to, key_to in (
            ("gguf", gguf_bkt, gguf_bkt_key),
            ("exl3", exl3_dec, exl3_key),
        ):
            ticks_to = [0]

            def _expire_on_val(_ticks=ticks_to) -> float:
                _ticks[0] += 1
                # Call 1 is loop-entry check (pass); Call 2 is first validation candidate (expire).
                return 0.0 if _ticks[0] == 1 else 10.0

            mp.setattr(timing_mod.time, "monotonic", _expire_on_val)
            st_to = TuningStore()
            moe_dec_mod.tune_moe_decode_cell(cell_to, st_to, m_grid=(1,), deadline=10.0)
            assert st_to.get_exact_dense(120, key_to, 1) is None, f"{fam} decode timeout wrote to store"
        mp.setattr(timing_mod.time, "monotonic", lambda: 0.0)

        # 3. Dense tune_cell: winner persisted, NO_WINNER never writes {"_base": True}.
        dense_cell = TuneCell("gguf", "IQ2_XS", 512, 512)
        dense_key = exact_dense_key("IQ2_XS", 512, 512)
        cand_plan = DenseExactWirePlan("decode", 0, 128, 8, 2, 0)
        mp.setattr(dense_mod, "_synthetic_gguf_wire", lambda *_a, **_kw: (torch.zeros(1), None))
        mp.setattr(dense_mod, "_gguf_candidates", lambda *_a, **_kw: [cand_plan])
        mp.setattr(dense_mod, "launch_dense_exact_wire", lambda x, *a, **kw: torch.ones((x.shape[0], 512), dtype=x.dtype))
        d_calls = [0]

        def _fake_dense_time(_make_call, **_kw):
            d_calls[0] += 1
            return 100.0 if d_calls[0] in (1, 3, 6) else 70.0

        mp.setattr(dense_mod, "_time_graphed_l2_cold", _fake_dense_time)
        st_dw = TuningStore()
        w_dw = dense_mod.tune_cell(dense_cell, st_dw, m_grid=(1,), min_gain=0.05)
        assert st_dw.get_exact_dense(120, dense_key, 1)["split_k"] == 2
        assert w_dw[1]["plan"] == st_dw.get_exact_dense(120, dense_key, 1)

        mp.setattr(dense_mod, "_time_graphed_l2_cold", lambda *_a, **_kw: 100.0)
        st_dnw = TuningStore()
        dense_mod.tune_cell(dense_cell, st_dnw, m_grid=(1,), min_gain=0.05)
        assert st_dnw.get_exact_dense(120, dense_key, 1) is None
