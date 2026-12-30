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
