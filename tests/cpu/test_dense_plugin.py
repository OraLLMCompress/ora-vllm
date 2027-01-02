"""CPU tests for compile-cache keying, vendor ModelOpt passthrough, dense linear & EXL3 prefill routes."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_compile_cache_keying_and_pinned_cache_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from ora_vllm.plugin.compile_cache import key_compile_cache

    class _FakeVllmConfig:
        def __init__(self, cache_dir: str = "", compile_mm_encoder: bool = False):
            self.additional_config: dict = {}
            self.compilation_config = SimpleNamespace(
                cache_dir=cache_dir,
                compile_mm_encoder=compile_mm_encoder,
                inductor_compile_config={},
            )

        def compile_factors(self):
            return [self.additional_config]

    cfg = _FakeVllmConfig()
    assert key_compile_cache(cfg) is True
    assert "ora_param_set" in cfg.additional_config
    assert cfg.additional_config["ora_param_set"]["ORA_PREFILL_MODE"] == "bf16"

    # Non-default switch with pinned cache_dir must disable compile cache rather than replay stale
    monkeypatch.setenv("ORA_PREFILL_MODE", "int8")
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE", raising=False)
    pinned = _FakeVllmConfig(cache_dir="/tmp/pinned_cache")
    assert key_compile_cache(pinned) is False
    assert pinned.compilation_config.inductor_compile_config.get("force_disable_caches") is True
    assert os.environ.get("VLLM_DISABLE_COMPILE_CACHE") == "1"


def test_compile_cache_includes_ora_vllm_version() -> None:
    import ora_vllm
    from ora_vllm.plugin.compile_cache import non_default_param_set_factors, resolved_param_set_factors

    resolved = resolved_param_set_factors()
    assert resolved["ora_vllm_version"] == ora_vllm.__version__
    assert "ora_vllm_version" not in non_default_param_set_factors()


def test_vendor_modelopt_fp8_and_nvfp4_passthrough() -> None:
    """Pure vendor ModelOpt FP8/NVFP4/MIXED_PRECISION checkpoints stay on stock vLLM."""
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptFp8Config,
        ModelOptMixedPrecisionConfig,
        ModelOptNvFp4Config,
    )

    from ora_vllm.plugin.quant_config import OraModelOptMixedConfig, _OraModelOptGgufRuntimeConfig
    from ora_vllm.plugin.register import register

    register()

    fp8_cfg = {"quant_method": "modelopt", "quantization": {"quant_algo": "FP8"}}
    assert ModelOptFp8Config.override_quantization_method(fp8_cfg, None) == "modelopt"
    assert OraModelOptMixedConfig.override_quantization_method(fp8_cfg, None) is None

    nvfp4_cfg = {"quant_method": "modelopt", "quantization": {"quant_algo": "NVFP4"}}
    assert ModelOptNvFp4Config.override_quantization_method(nvfp4_cfg, None) == "modelopt_fp4"
    assert OraModelOptMixedConfig.override_quantization_method(nvfp4_cfg, None) is None

    vendor_mixed = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "FP8"}},
        },
    }
    inst = OraModelOptMixedConfig.from_config(vendor_mixed)
    assert isinstance(inst, ModelOptMixedPrecisionConfig)

    # A quant_method="humming" EXL3 checkpoint that also declares gguf_embeddings must stay OraHummingConfig
    from ora_vllm.plugin.quant_config import OraHummingConfig

    humming_with_gguf_emb = {
        "quant_method": "humming",
        "gguf_embeddings": {"lm_head": {"ggml_type_name": "Q5_K", "shape": [248320, 2048]}},
        "dynamic": {},
    }
    h_inst = OraHummingConfig.from_config(humming_with_gguf_emb)
    assert type(h_inst) is OraHummingConfig and not isinstance(h_inst, _OraModelOptGgufRuntimeConfig)
    assert not isinstance(inst, _OraModelOptGgufRuntimeConfig)

    ora_mixed = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "IQ2_XS"}},
        },
    }
    from ora_vllm.plugin.quant_config import OraHummingConfig

    assert OraModelOptMixedConfig.override_quantization_method(ora_mixed, None) is None
    assert OraHummingConfig.override_quantization_method(ora_mixed, None) == "humming"
    ora_inst = OraHummingConfig.from_config(ora_mixed)
    assert isinstance(ora_inst, _OraModelOptGgufRuntimeConfig)
    assert ora_inst.get_name() == "humming"


def test_tp2_fused_whole_weight_load_preserves_projection_layout() -> None:
    """Whole fused gate_up weight under TP=2 must slice per projection (GGUU, not GGGG)."""
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    from ora_vllm.plugin.linear import OraLinearMethod
    from ora_vllm.plugin.recipe import ExactWireGgufSpec

    class _FakeMergedTP2(MergedColumnParallelLinear):
        def __init__(self, tp_rank: int):
            torch.nn.Module.__init__(self)
            self.prefix = "model.layers.0.mlp.gate_up_proj"
            self.tp_size = 2
            self.tp_rank = tp_rank
            self.num_kv_head_replicas = 1

    # Full unsharded gate_up has 256 gate rows + 256 up rows = 512 rows, K=256 (IQ2_XS: 74 B/row)
    full_gate = torch.arange(256, dtype=torch.uint8).unsqueeze(1).expand(256, 74).contiguous()
    full_up = (torch.arange(256, dtype=torch.uint8) + 100).unsqueeze(1).expand(256, 74).contiguous()
    fused_full = torch.cat([full_gate, full_up], dim=0)

    for rank in (0, 1):
        layer = _FakeMergedTP2(rank)
        method = OraLinearMethod(
            [("0", ExactWireGgufSpec("IQ2_XS")), ("1", ExactWireGgufSpec("IQ2_XS"))],
            prefix=layer.prefix,
        )
        method.create_weights(
            layer,
            input_size_per_partition=256,
            output_partition_sizes=[128, 128],
            input_size=256,
            output_size=512,
            params_dtype=torch.bfloat16,
        )
        layer.weight.weight_loader(layer.weight, fused_full, None)
        expected = torch.cat(
            [full_gate[rank * 128 : (rank + 1) * 128], full_up[rank * 128 : (rank + 1) * 128]],
            dim=0,
        )
        assert torch.equal(layer.weight.data, expected)


def test_segment_registry_unique_keys_for_duplicate_prefixes() -> None:
    """Two live layers with identical prefixes receive distinct keys and do not collide."""
    from ora_vllm.plugin import segments as seg_mod

    class _DummyMethod:
        def __init__(self, shape_n: int):
            self.segments = [
                SimpleNamespace(
                    shape_n=shape_n,
                    supports_strided_outputs=False,
                    decode_max_m=0,
                    is_exact_wire=False,
                )
            ]

    l1 = torch.nn.Module()
    l1.prefix = "model.layers.0.self_attn.qkv_proj"
    l2 = torch.nn.Module()
    l2.prefix = "model.layers.0.self_attn.qkv_proj"
    m1, m2 = _DummyMethod(128), _DummyMethod(256)
    k1 = seg_mod.register_layer(l1, m1)
    k2 = seg_mod.register_layer(l2, m2)
    assert k1 != k2
    assert seg_mod._REGISTRY[k1].resolve() == (l1, m1)
    assert seg_mod._REGISTRY[k2].resolve() == (l2, m2)


def test_humming_passthrough_without_weights_mapper() -> None:
    """OraHummingConfig does not pre-populate hf_to_vllm_mapper=None before apply_vllm_mapper."""
    from ora_vllm.plugin.quant_config import OraHummingConfig

    cfg = OraHummingConfig(full_config={"quant_method": "humming", "weight_dtype": "uint4"})
    assert not hasattr(cfg, "hf_to_vllm_mapper")


def test_missing_ora_tuning_file_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit ORA_TUNING_FILE pointing to a missing path raises FileNotFoundError."""
    from ora_vllm.kernels.tune import store as tune_store

    tune_store.reset_store()
    monkeypatch.setenv("ORA_TUNING_FILE", "/nonexistent/ora_vllm_missing_tuning.json")
    try:
        with pytest.raises(FileNotFoundError):
            tune_store.get_store()
    finally:
        tune_store.reset_store()


def test_qkv_per_shard_alias_resolution() -> None:
    """Explicit qkv_proj.q must not suppress wk/wv Mistral alias resolution on K/V."""
    from ora_vllm.plugin.recipe import ExactWireGgufSpec, resolve_dense_specs

    cfg = {
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.self_attn.qkv_proj.q": {"quant_algo": "Q5_K"},
                "model.layers.0.self_attn.wk": {"quant_algo": "Q4_K"},
                "model.layers.0.self_attn.wv": {"quant_algo": "Q4_K"},
            },
        }
    }

    from vllm.model_executor.layers.linear import QKVParallelLinear

    class _DummyQKV(QKVParallelLinear):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    specs = resolve_dense_specs(
        cfg,
        _DummyQKV(),
        "model.layers.0.self_attn.qkv_proj",
        is_modelopt=True,
        packed_modules_mapping={"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
    )
    assert specs == [
        ("q", ExactWireGgufSpec("Q5_K")),
        ("k", ExactWireGgufSpec("Q4_K")),
        ("v", ExactWireGgufSpec("Q4_K")),
    ]


def test_exl3_prefill_mode_auto_resolution() -> None:
    """ORA_EXL3_PREFILL_MODE='auto' resolves fp16_accum on half-rate GeForce GPUs, works in fake ops and precompile."""
    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.precompile import dense_exl3_kernel_specs
    from ora_vllm.kernels.ops.exl3_exact import (
        _humming_exl3_exact_gemm_fake,
        _humming_exl3_exact_gemm_out_fake,
    )
    from ora_vllm.kernels.ops.routes import (
        EXL3_EXACT_GEMV,
        EXL3_EXACT_PREFILL,
        EXL3_EXACT_PREFILL_F16ACC,
        exl3_exact_route,
        resolve_exl3_exact_prefill_policy,
    )

    geforce_4090 = Arch(89, Arch.for_sm(89).heuristics, name="NVIDIA GeForce RTX 4090", num_sms=128)
    pro_6000 = Arch(120, Arch.for_sm(120).heuristics, name="NVIDIA RTX PRO 6000 Blackwell", num_sms=188)

    assert resolve_exl3_exact_prefill_policy("auto", geforce_4090) == "fp16_accum"
    assert resolve_exl3_exact_prefill_policy("auto", pro_6000) == "fp32_accum"
    assert resolve_exl3_exact_prefill_policy("fp32_accum", geforce_4090) == "fp32_accum"
    assert resolve_exl3_exact_prefill_policy("fp16_accum", pro_6000) == "fp16_accum"

    # Boundary rows M=8, 9, 127, 128
    assert exl3_exact_route(8, "auto", arch=geforce_4090) == EXL3_EXACT_GEMV
    assert exl3_exact_route(9, "auto", arch=geforce_4090) == EXL3_EXACT_PREFILL
    assert exl3_exact_route(127, "auto", arch=geforce_4090) == EXL3_EXACT_PREFILL
    assert exl3_exact_route(128, "auto", arch=geforce_4090) == EXL3_EXACT_PREFILL_F16ACC
    assert exl3_exact_route(128, "auto", arch=pro_6000) == EXL3_EXACT_PREFILL
    with pytest.raises(ValueError, match="needs arch"):
        exl3_exact_route(256, "auto")

    # Fake ops accept prefill_mode="auto" on CPU without querying CUDA.
    x_fake = torch.empty((16, 256), dtype=torch.bfloat16)
    w_fake = torch.empty((2, 1, 1024), dtype=torch.int32)
    y_fake = _humming_exl3_exact_gemm_fake(x_fake, w_fake, None, None, fmt="K2:mul1", prefill_mode="auto")
    assert y_fake.shape == (16, 256)
    assert _humming_exl3_exact_gemm_out_fake(
        x_fake, w_fake, None, None, y_fake, fmt="K2:mul1", prefill_mode="auto"
    ) is None

    # Precompile specs match runtime auto routing on half-rate vs full-rate GPUs.
    specs_4090 = dense_exl3_kernel_specs("K2:mul1", torch.bfloat16, 2048, 2048, "auto", (1, 128, 512), geforce_4090)
    specs_6000 = dense_exl3_kernel_specs("K2:mul1", torch.bfloat16, 2048, 2048, "auto", (1, 128, 512), pro_6000)
    assert any("f16acc" in s[0].__name__.lower() for s in specs_4090)
    assert not any("f16acc" in s[0].__name__.lower() for s in specs_6000)


def test_exl3_dense_scratch_route_budget_and_wave_chunking() -> None:
    """Verify EXL3 FP16 scratch route gating, 96 MiB chunk budgeting, long-K had128 warps, and wave chunking."""
    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.dense_exl3 import (
        DENSE_EXL3_XH_MAX_BUDGET_BYTES,
        dense_exl3_chunk_m,
        dense_exl3_wave_chunk_m,
        plan_dense_exl3_exact_wire,
    )
    from ora_vllm.kernels.exact_wire.dense_exl3_ws import (
        DENSE_EXL3_WS_ACT_CAP_BYTES,
        DENSE_EXL3_WS_WEIGHT_CAP_BYTES,
        DenseExactWireExl3DequantFp16Kernel,
        DenseExl3Had128OutKernel,
        plan_dense_exl3_ws_chunks,
    )
    from ora_vllm.kernels.exact_wire.dense_ws import dense_ws_panels
    from ora_vllm.kernels.exact_wire.exl3_kernels import exl3_had128_in_warps
    from ora_vllm.kernels.exact_wire.precompile import dense_exl3_kernel_specs
    from ora_vllm.kernels.ops.routes import (
        EXL3_EXACT_PREFILL,
        EXL3_EXACT_PREFILL_F16ACC,
        EXL3_EXACT_SCRATCH_FP16,
        exl3_exact_route,
        torch_mm_supports_out_dtype,
    )

    pro_6000 = Arch(120, Arch.for_sm(120).heuristics, name="NVIDIA RTX PRO 6000 Blackwell", num_sms=188)
    geforce_4090 = Arch(89, Arch.for_sm(89).heuristics, name="NVIDIA GeForce RTX 4090", num_sms=128)
    can_scratch = torch_mm_supports_out_dtype()
    expected_large = EXL3_EXACT_SCRATCH_FP16 if can_scratch else EXL3_EXACT_PREFILL

    # Route thresholds & allow_scratch toggle
    assert exl3_exact_route(1023, "fp32_accum", arch=pro_6000, shape_k=6656, allow_scratch=True) == EXL3_EXACT_PREFILL
    assert exl3_exact_route(1024, "fp32_accum", arch=pro_6000, shape_k=6656, allow_scratch=True) == expected_large
    assert exl3_exact_route(1024, "fp32_accum", arch=pro_6000, shape_k=6656, allow_scratch=False) == EXL3_EXACT_PREFILL
    assert exl3_exact_route(1024, "fp32_accum", arch=pro_6000, shape_k=262_400, allow_scratch=True) == EXL3_EXACT_PREFILL
    assert exl3_exact_route(1024, "auto", arch=geforce_4090, shape_k=6656, allow_scratch=True) == EXL3_EXACT_PREFILL_F16ACC
    assert exl3_exact_route(1024, "auto", arch=pro_6000, shape_k=6656, allow_scratch=True) == expected_large

    # Long-K had128_in warps: grouped MoE & K<=8192 stay 8 warps; dense K>8192 scales up to 32 even warps.
    assert exl3_had128_in_warps(6656, grouped=False) == 8
    assert exl3_had128_in_warps(8192, grouped=False) == 8
    assert exl3_had128_in_warps(19968, grouped=False) == 20
    assert exl3_had128_in_warps(19968, grouped=True) == 8
    assert exl3_had128_in_warps(32768, grouped=False) == 32

    # Scratch chunk budgeting strictly respects 64 MiB weight panel and 96 MiB activation/output cap.
    for m, shape_n, shape_k in (
        (4096, 6144, 6656),
        (4096, 39936, 6656),
        (4096, 6656, 19968),
        (4096, 128, 262_144),
        (4096, 131_072, 256),
    ):
        panels = dense_ws_panels("bf16", shape_n, shape_n, shape_k)
        max_panel_n = max(p.panel_n for p in panels)
        assert max_panel_n * shape_k * 2 <= DENSE_EXL3_WS_WEIGHT_CAP_BYTES
        xh_chunks, max_yh = plan_dense_exl3_ws_chunks(m, shape_k, max_panel_n)
        assert xh_chunks[0][0] == 0 and xh_chunks[-1][1] == m
        peak_xh = max(b - a for a, b in xh_chunks)
        assert 1 <= max_yh <= peak_xh
        total_act = peak_xh * (2 * shape_k + 4) + max_yh * max_panel_n * 4
        assert total_act <= DENSE_EXL3_WS_ACT_CAP_BYTES

    # Wave-aware fused chunking splits Muse-down M=512 to 448+64 (avoiding 416>376 wave-2 tail) within 32 MiB.
    cm_down = dense_exl3_wave_chunk_m("K2.5:mul1", 512, 6656, 19968, 188, 120)
    assert cm_down == 448
    assert cm_down <= dense_exl3_chunk_m(19968) and cm_down * 19968 * 2 <= DENSE_EXL3_XH_MAX_BUDGET_BYTES

    # Precompile includes scratch dequant + output Hadamard kernels when M >= 1024 and backend supports out_dtype.
    specs_ws = dense_exl3_kernel_specs(
        "K2.5:mul1", torch.bfloat16, 6656, 19968, "fp32_accum", (1, 512, 4096), pro_6000, allow_scratch=True
    )
    spec_classes = {cls for cls, _ in specs_ws}
    assert (DenseExactWireExl3DequantFp16Kernel in spec_classes) is can_scratch
    assert (DenseExl3Had128OutKernel in spec_classes) is can_scratch
    specs_no_ws = dense_exl3_kernel_specs(
        "K2.5:mul1", torch.bfloat16, 6656, 19968, "fp32_accum", (1, 512, 4096), pro_6000, allow_scratch=False
    )
    assert DenseExactWireExl3DequantFp16Kernel not in {cls for cls, _ in specs_no_ws}

    # Qwen4-o_proj M=16 avoids over-splitting down to q=1 (sk <= k_chunks//2 = 8).
    p_o = plan_dense_exl3_exact_wire("K3:mul1", 16, 2048, 4096, 188, 120)
    assert p_o.kT == 16 and p_o.split_k <= 8

    # Zero rows in precompile must not raise ZeroDivisionError and must preserve valid rows.
    specs_zero = dense_exl3_kernel_specs(
        "K2.5:mul1", torch.bfloat16, 6144, 6656, "fp32_accum", (0, 16), pro_6000, allow_scratch=True
    )
    assert len(specs_zero) >= 2

    # allow_fp16_accumulation=True disables EXL3 FP16->FP32 scratch route so dispatch & precompile fall back.
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        prev_f16 = torch.backends.cuda.matmul.allow_fp16_accumulation
        try:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            assert (
                exl3_exact_route(1024, "fp32_accum", arch=pro_6000, shape_k=6656, allow_scratch=True)
                == EXL3_EXACT_PREFILL
            )
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_f16

    # _exl3_candidates keeps base.kT within the top-12 truncated list on large-K prefill shapes.
    from ora_vllm.kernels.tune.quick import _exl3_candidates

    for m_t, n_t, k_t in ((64, 6656, 19968), (256, 2048, 65536)):
        base_p = plan_dense_exl3_exact_wire("K2.5:mul1", m_t, n_t, k_t, 188, 120)
        cands_12 = _exl3_candidates(m_t, n_t, k_t, base_p, 188, 120)[:12]
        assert any(p.kT == base_p.kT for p in cands_12), f"base.kT={base_p.kT} dropped from top 12!"


def test_dense_tuner_candidates_grid_and_stage2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify dense tuner candidate top-12 coverage, serving-aligned M filtering, Stage 2, and deadlines."""
    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.dense import DENSE_SCHEDULE_DEFAULT, plan_dense_exact_wire
    from ora_vllm.kernels.exact_wire.dense_exl3 import plan_dense_exl3_exact_wire
    from ora_vllm.kernels.tune.quick import TuneCell, _exl3_candidates, _gguf_candidates
    from ora_vllm.kernels.tune.quick.dense import _dense_m_grid, _tune_m_point

    # EXL3 prefill preserves both base.kT and neighboring kT in top 12; decode exposes 24/32 splits
    # even when base.split_k is well below them and emits only legal direct/kT plans.
    for m_t, n_t, k_t in ((64, 6656, 19968), (256, 2048, 65536)):
        base_p = plan_dense_exl3_exact_wire("K2.5:mul1", m_t, n_t, k_t, 188, 120)
        cands_all = _exl3_candidates(m_t, n_t, k_t, base_p, 188, 120)
        cands_12 = cands_all[:12]
        assert base_p not in cands_all
        assert any(p.kT == base_p.kT for p in cands_12)
        assert any(p.kT != base_p.kT for p in cands_12)

    for m_d in (1, 4):
        base_d = plan_dense_exl3_exact_wire("K2.5:mul1", m_d, 4096, 8192, 188, 120)
        assert base_d.split_k < 20
        cands_d = _exl3_candidates(m_d, 4096, 8192, base_d, 188, 120)
        assert cands_d
        assert all(p.direct == (m_d == 1) and p.kT == 8 for p in cands_d)
        top12_sk = {p.split_k for p in cands_d[:12]}
        assert {24, 32} <= top12_sk, f"Expected {{24, 32}} in top-12 EXL3 decode splits, got {top12_sk}"

    # GGUF decode top-12 covers legal mode transitions & tile_n=256 (no illegal mode=1); prefill stays on
    # DENSE_SCHEDULE_DEFAULT while covering tile_n=256, kT=256, and neighbor kT even on shared-tile bases.
    for m_g, n_g, k_g, sm_c, sm_v in (
        (1, 6656, 19968, 128, 89),
        (4, 6656, 19968, 188, 120),
    ):
        base_g = plan_dense_exact_wire("IQ2_XS", m_g, n_g, k_g, sm_c, sm_v)
        cands_g = _gguf_candidates("IQ2_XS", m_g, n_g, k_g, base_g, sm_c, sm_v)
        top12_g = cands_g[:12]
        assert base_g not in cands_g
        assert all(p.mode in (0, 2) for p in cands_g)
        assert any(p.tile_n == 256 for p in top12_g)
        if m_g == 1:
            assert any(p.mode == 0 for p in top12_g)

    for m_pf, n_pf, k_pf, sm_c, sm_v in (
        (16, 6656, 19968, 188, 120),
        (64, 6656, 19968, 188, 120),
        (128, 6656, 19968, 188, 120),
        (256, 3072, 65536, 128, 89),
    ):
        base_pf = plan_dense_exact_wire("IQ2_XS", m_pf, n_pf, k_pf, sm_c, sm_v)
        cands_pf = _gguf_candidates("IQ2_XS", m_pf, n_pf, k_pf, base_pf, sm_c, sm_v)
        top12_pf = cands_pf[:12]
        assert base_pf not in cands_pf
        assert all(p.schedule == DENSE_SCHEDULE_DEFAULT for p in cands_pf)
        assert any(p.tile_n == 256 for p in top12_pf)
        assert any(p.kT != base_pf.kT for p in top12_pf)
        if m_pf == 128:
            assert any(p.kT == 256 for p in top12_pf) or base_pf.kT == 256

    # _dense_m_grid honours allow_scratch=False (lm_head), ORA_PREFILL_SCRATCH=0, alignment fallback, and modes.
    sm89 = Arch(89, Arch.for_sm(89).heuristics, name="NVIDIA GeForce RTX 4090", num_sms=128)
    grid_big = (1, 16, 256, 512, 1024)
    with monkeypatch.context() as mp:
        mp.setenv("ORA_PREFILL_MODE", "int8")
        mp.setenv("ORA_PREFILL_SCRATCH", "1")
        mp.setenv("ORA_EXL3_PREFILL_MODE", "fp32_accum")
        assert _dense_m_grid(TuneCell("gguf", "IQ2_XS", 6656, 6656), grid_big, sm89) == [1, 16]
        assert _dense_m_grid(TuneCell("gguf", "mxfp4", 6656, 6656), grid_big, sm89) == [1, 16, 256]
        assert _dense_m_grid(TuneCell("gguf", "IQ2_XS", 6656, 6656, allow_scratch=False), grid_big, sm89) == list(grid_big)
        assert _dense_m_grid(TuneCell("gguf", "IQ2_XS", 4097, 6656), grid_big, sm89) == [1, 16, 256, 512]
        mp.setenv("ORA_PREFILL_MODE", "bf16")
        mp.setenv("ORA_PREFILL_SCRATCH", "0")
        assert _dense_m_grid(TuneCell("gguf", "IQ2_XS", 6656, 6656), grid_big, sm89) == list(grid_big)
        exl3_no_sc = _dense_m_grid(TuneCell("exl3", "K2.5", 6656, 6656), (1, 1024), sm89)
        assert len(exl3_no_sc) >= 2
        mp.setenv("ORA_EXL3_PREFILL_MODE", "fp16_accum")
        assert _dense_m_grid(TuneCell("exl3", "K2.5:mul1", 6656, 6656), (1, 16, 128, 256), sm89) == [1, 16]

    # _tune_m_point: Stage 2 refines Stage-1 winner (and runs when Stage 1 is empty), and expired
    # deadline stops validation/timing/ABBA cleanly without returning a winner.
    ones = torch.ones(4, 4)
    times = {"base": 100.0, "c1": 80.0, "c1_s2": 60.0, "base_s2": 75.0}
    res_s2 = _tune_m_point(
        label="unit",
        m=64,
        base="base",
        cands=["c1"],
        run_once=lambda _p: ones,
        make_timer=lambda p: lambda: times[p],
        min_gain=0.05,
        deadline=None,
        stage2_cands=lambda p: [f"{p}_s2"],
    )
    assert res_s2 is not None and res_s2[0] == "c1_s2"
    res_empty_s1 = _tune_m_point(
        label="unit",
        m=64,
        base="base",
        cands=[],
        run_once=lambda _p: ones,
        make_timer=lambda p: lambda: times[p],
        min_gain=0.05,
        deadline=None,
        stage2_cands=lambda p: [f"{p}_s2"],
    )
    assert res_empty_s1 is not None and res_empty_s1[0] == "base_s2"
    calls: list[str] = []
    res_expired = _tune_m_point(
        label="unit",
        m=64,
        base="base",
        cands=["c1"],
        run_once=lambda p: calls.append(f"run:{p}") or ones,
        make_timer=lambda p: lambda: calls.append(f"time:{p}") or times[p],
        min_gain=0.05,
        deadline=0.0,
        stage2_cands=lambda p: [f"{p}_s2"],
    )
    assert res_expired is None and calls == []


def test_ora_config_registration_and_vision_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Verify quant_method='ora' routing, version validation, and missing-vision-weight guard."""
    import json
    from types import SimpleNamespace

    from ora_vllm.plugin import quant_config as qc_mod
    from ora_vllm.plugin.quant_config import (
        OraConfig,
        OraHummingConfig,
        OraModelOptMixedConfig,
    )
    from ora_vllm.plugin.recipe import is_modelopt_gguf_config

    ora_cfg = {
        "quant_method": "ora",
        "ora_format_version": 1,
        "use_qtip_trellis": True,
        "b_dtype": "uint2",
        "gguf_embeddings": {
            "model.embed_tokens": {
                "ggml_type": 16,
                "ggml_type_name": "HAD128_IQ2_XXS",
                "base_ggml_type_name": "IQ2_XXS",
                "had128": True,
                "shape": [202048, 6656],
            }
        },
    }
    humming_cfg = {
        "quant_method": "humming",
        "b_dtype": "uint2",
        "gguf_embeddings": {"model.embed_tokens": {"ggml_type": 12, "shape": [1024, 512]}},
    }
    modelopt_gguf_cfg = {
        "quant_method": "modelopt",
        "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {"model.layers.0.mlp.down_proj": {"block_format": "IQ2_XS"}}},
    }
    vendor_modelopt_cfg = {
        "quant_method": "modelopt",
        "quantization": {"quant_algo": "FP8"},
    }

    assert is_modelopt_gguf_config(ora_cfg) is False
    assert is_modelopt_gguf_config(humming_cfg) is False
    assert is_modelopt_gguf_config(modelopt_gguf_cfg) is True
    assert is_modelopt_gguf_config(vendor_modelopt_cfg) is False

    # Method selection: OraConfig claims only "ora"; OraHummingConfig never steals "ora".
    assert OraConfig.override_quantization_method(ora_cfg, None) == "ora"
    assert OraConfig.override_quantization_method(ora_cfg, "ora") == "ora"
    assert OraConfig.override_quantization_method(ora_cfg, "humming") is None
    assert OraConfig.override_quantization_method(humming_cfg, None) is None
    assert OraHummingConfig.override_quantization_method(ora_cfg, None) is None
    assert OraHummingConfig.override_quantization_method(humming_cfg, None) == "humming"
    assert OraHummingConfig.override_quantization_method(modelopt_gguf_cfg, None) == "humming"
    assert OraModelOptMixedConfig.override_quantization_method(ora_cfg, None) is None
    assert OraModelOptMixedConfig.override_quantization_method(modelopt_gguf_cfg, None) is None

    # Format version checks
    assert isinstance(OraConfig.from_config(ora_cfg), OraConfig)
    assert isinstance(OraConfig.from_config({"quant_method": "ora"}), OraConfig)
    for bad_ver in (0, 2, True, "1"):
        with pytest.raises(ValueError, match="ora_format_version"):
            OraConfig.from_config({"quant_method": "ora", "ora_format_version": bad_ver})

    # Vision guard: uses strict local safetensors header reads (and revision-aware Hub metadata),
    # gates on vision_config, checks vision encoder components (including Qwen-VL/GLM `visual.*`),
    # rejects standalone projectors, supports Hub IDs, and never caches a failed check.
    from safetensors.torch import save_file

    def _write_indexed(dirname: str, weight_map: dict[str, str]) -> Path:
        d = tmp_path / dirname
        d.mkdir()
        by_shard: dict[str, dict[str, torch.Tensor]] = {}
        for k, shard_name in weight_map.items():
            by_shard.setdefault(shard_name, {})[k] = torch.zeros(1, dtype=torch.bfloat16)
        for shard_name, tensors in by_shard.items():
            save_file(tensors, str(d / shard_name))
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}), encoding="utf-8"
        )
        return d

    no_vis_dir = _write_indexed(
        "text_only_ora",
        {"model.language_model.embed_tokens.weight": "model-00001.safetensors"},
    )
    proj_only_dir = _write_indexed(
        "proj_only_ora",
        {
            "model.language_model.embed_tokens.weight": "s1.safetensors",
            "model.multi_modal_projector.linear.weight": "s2.safetensors",
        },
    )
    vis_dir = _write_indexed(
        "full_mm_ora",
        {
            "model.language_model.embed_tokens.weight": "s1.safetensors",
            "model.vision_tower.patch_embed.weight": "s2.safetensors",
        },
    )
    qwen_vl_dir = _write_indexed(
        "qwen_vl_ora",
        {
            "model.language_model.embed_tokens.weight": "s1.safetensors",
            "model.visual.blocks.0.attn.qkv.weight": "s2.safetensors",
        },
    )

    def _fake_meta(model_ref: str, *, revision: str | None = None):
        if model_ref == "org/text-only-hub":
            assert revision == "rev1"
            return {"model.language_model.embed_tokens.weight": {"shape": [16, 16]}}
        if model_ref == "org/visual-hub":
            return {"visual.blocks.0.weight": {"shape": [16, 16]}}
        return {}

    monkeypatch.setattr(qc_mod, "get_safetensors_params_metadata", _fake_meta)
    vis_hf = SimpleNamespace(vision_config={"hidden_size": 1152})
    audio_hf = SimpleNamespace(audio_config={"d_model": 128})
    dummy_layer = torch.nn.Module()

    # Text-only multimodal checkpoint with vision_config must fail — and a second call on the
    # same OraConfig instance must STILL fail (never cached on failure).
    monkeypatch.setattr(
        qc_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                is_multimodal_model=True, hf_config=vis_hf, model=str(no_vis_dir), revision=None
            ),
            scheduler_config=None,
        ),
    )
    failing_qc = OraConfig.from_config(ora_cfg)
    with pytest.raises(ValueError, match="--language-model-only"):
        failing_qc.get_quant_method(dummy_layer, "model.layers.0")
    with pytest.raises(ValueError, match="--language-model-only"):
        failing_qc.get_quant_method(dummy_layer, "model.layers.0")

    # Standalone projector AND Qwen-VL visual.merger connector without an encoder must fail,
    # as must empty/unverifiable metadata and an index-excluded stray vision shard.
    merger_only_dir = _write_indexed(
        "merger_only_ora",
        {
            "model.language_model.embed_tokens.weight": "s1.safetensors",
            "visual.merger.mlp.0.weight": "s2.safetensors",
        },
    )
    # Stray unindexed vision shard in a local dir whose index only lists text weights must still fail.
    (no_vis_dir / "unreferenced_vision.safetensors").write_bytes(b"")
    empty_meta_dir = tmp_path / "empty_meta_ora"
    empty_meta_dir.mkdir()
    for bad_model_ref in (str(proj_only_dir), str(merger_only_dir), str(empty_meta_dir), ""):
        monkeypatch.setattr(
            qc_mod,
            "get_current_vllm_config_or_none",
            lambda _m=bad_model_ref: SimpleNamespace(
                model_config=SimpleNamespace(
                    is_multimodal_model=True, hf_config=vis_hf, model=_m, revision=None
                ),
                scheduler_config=None,
            ),
        )
        with pytest.raises(ValueError, match="--language-model-only"):
            OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")

    # Remote Hub ID without vision weights fails; Hub ID with visual.* passes.
    monkeypatch.setattr(
        qc_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                is_multimodal_model=True, hf_config=vis_hf, model="org/text-only-hub", revision="rev1"
            ),
            scheduler_config=None,
        ),
    )
    with pytest.raises(ValueError, match="--language-model-only"):
        OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")

    monkeypatch.setattr(
        qc_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                is_multimodal_model=True, hf_config=vis_hf, model="org/visual-hub", revision=None
            ),
            scheduler_config=None,
        ),
    )
    OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")

    # Audio-only multimodal model (no vision_config) must pass without false vision error.
    monkeypatch.setattr(
        qc_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                is_multimodal_model=True, hf_config=audio_hf, model=str(no_vis_dir), revision=None
            ),
            scheduler_config=None,
        ),
    )
    OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")

    # Passes when --language-model-only sets multimodal_config.language_model_only=True
    # (even while is_multimodal_model stays True!), zero modality limits, or encoder tensors exist.
    monkeypatch.setattr(
        qc_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                is_multimodal_model=True,
                hf_config=vis_hf,
                multimodal_config=SimpleNamespace(language_model_only=True),
                model=str(no_vis_dir),
                revision=None,
            ),
            scheduler_config=None,
        ),
    )
    OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")

    monkeypatch.setattr(
        qc_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                is_multimodal_model=True,
                hf_config=vis_hf,
                multimodal_config=SimpleNamespace(
                    language_model_only=False, get_limit_per_prompt=lambda _m: 0
                ),
                model=str(no_vis_dir),
                revision=None,
            ),
            scheduler_config=None,
        ),
    )
    OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")

    for ok_dir in (vis_dir, qwen_vl_dir):
        monkeypatch.setattr(
            qc_mod,
            "get_current_vllm_config_or_none",
            lambda _d=ok_dir: SimpleNamespace(
                model_config=SimpleNamespace(
                    is_multimodal_model=True, hf_config=vis_hf, model=str(_d), revision=None
                ),
                scheduler_config=None,
            ),
        )
        OraConfig.from_config(ora_cfg).get_quant_method(dummy_layer, "model.layers.0")


def test_had128_embedding_spec_validation_and_loader() -> None:
    """Verify strict HAD128 GGUF embedding validation, FP32 H_128 inverse math, and loader contracts."""
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    from ora_vllm.plugin.embedding import (
        OraGGUFEmbeddingMethod,
        _dequant_gguf_rows,
        _parse_embedding_spec,
        gguf_embedding_op,
    )

    valid_spec = {
        "ggml_type": 16,
        "ggml_type_name": "HAD128_IQ2_XXS",
        "base_ggml_type_name": "IQ2_XXS",
        "had128": True,
        "su_tensor": "model.language_model.embed_tokens.had128_su",
        "vocab_size": 32,
        "hidden_size": 512,
        "row_bytes": 132,
        "shape": [32, 512],
    }
    assert _parse_embedding_spec(valid_spec, prefix="embed") == ("IQ2_XXS", 16, True, 32, 512)

    # Silent-drop regression guard: HAD128_IQ2_XXS without had128=True MUST raise (never fall back to ggml_type=16).
    with pytest.raises(ValueError, match="unsupported GGUF embedding format"):
        _parse_embedding_spec(
            {"ggml_type": 16, "ggml_type_name": "HAD128_IQ2_XXS", "shape": [32, 512]}
        )
    # Mismatched metadata must raise.
    with pytest.raises(ValueError, match="conflicts with"):
        _parse_embedding_spec({**valid_spec, "base_ggml_type_name": "IQ2_XS"})
    with pytest.raises(ValueError, match="does not match format"):
        _parse_embedding_spec({**valid_spec, "ggml_type": 17})
    with pytest.raises(ValueError, match="row_bytes"):
        _parse_embedding_spec({**valid_spec, "row_bytes": 999})
    with pytest.raises(ValueError, match="su_tensor"):
        _parse_embedding_spec({**valid_spec, "su_tensor": "model.embed_tokens.bad_name"})
    with pytest.raises(ValueError, match="ggml_type must be int"):
        _parse_embedding_spec({**valid_spec, "ggml_type": 16.5})
    with pytest.raises(ValueError, match="cannot be tied"):
        _parse_embedding_spec({**valid_spec, "tied": True})

    # Parameter registration, completeness tracking (both weight & had128_su), duplicate rejection,
    # direct apply() rejection (for models that alias lm_head = embed_tokens), and ParallelLMHead rejection.
    qm = OraGGUFEmbeddingMethod(valid_spec, prefix="model.embed_tokens")
    layer = torch.nn.Module()
    qm.create_weights(layer, 512, [32], 512, 32, torch.bfloat16)
    assert hasattr(layer, "had128_su")
    assert layer.had128_su.shape == (512,) and layer.had128_su.dtype == torch.float16
    assert getattr(layer.had128_su, "output_dim", "MISSING") is None

    su_vals = torch.where(torch.arange(512) % 2 == 0, 1.0, -1.0).to(torch.float16)
    layer.had128_su.weight_loader(layer.had128_su, su_vals)
    # Missing embedding table MUST fail even when had128_su is loaded.
    with pytest.raises(ValueError, match="'weight' was not loaded"):
        qm.process_weights_after_loading(layer)

    g = torch.Generator().manual_seed(7)
    raw = torch.randint(0, 256, (32, 2, 66), dtype=torch.uint8, generator=g)
    raw[:, :, 0:2] = torch.tensor([0x00, 0x28], dtype=torch.uint8)
    layer.weight.weight_loader(layer.weight, raw.reshape(32, 132))
    with pytest.raises(ValueError, match="duplicate load"):
        layer.had128_su.weight_loader(layer.had128_su, su_vals)
    qm.process_weights_after_loading(layer)

    # Unloaded had128_su with loaded weight must also fail.
    qm_missing_su = OraGGUFEmbeddingMethod(valid_spec, prefix="model.embed_tokens")
    layer_missing_su = torch.nn.Module()
    qm_missing_su.create_weights(layer_missing_su, 512, [32], 512, 32, torch.bfloat16)
    layer_missing_su.weight.weight_loader(layer_missing_su.weight, raw.reshape(32, 132))
    with pytest.raises(ValueError, match="had128_su"):
        qm_missing_su.process_weights_after_loading(layer_missing_su)

    # Direct apply() on a HAD128 embedding (bypassing tie_weights) must fail loudly.
    with pytest.raises(ValueError, match="cannot be used for ParallelLMHead"):
        qm.apply(layer, torch.zeros((2, 512), dtype=torch.bfloat16))

    # Verify CPU HAD128 inverse math against independent FWHT-128 in FP32.
    ids = torch.tensor([[0, 5, 31]], dtype=torch.long)
    got = qm.embedding(layer, ids)
    got_op = gguf_embedding_op(layer.weight, ids, "IQ2_XXS", 512, 0, layer.had128_su)
    assert torch.equal(got, got_op)
    raw_f32 = _dequant_gguf_rows(layer.weight.index_select(0, ids.reshape(-1)), "IQ2_XXS", 512, torch.float32)
    y = raw_f32.reshape(-1, 128).clone()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a, b = y[:, :, 0, :].clone(), y[:, :, 1, :].clone()
        y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
        y = y.reshape(-1, 128)
        h *= 2
    ref = ((y * (128.0**-0.5)).reshape(1, 3, 512) * su_vals.float()).to(torch.bfloat16)
    assert float((got.float() - ref.float()).abs().max().item()) <= 1e-3

    # Malformed embedding tensors (wrong dtype, broadcastable [32, 1], wrong rows, duplicate)
    # must fail BEFORE delegating to stock vLLM's VocabParallelEmbedding.weight_loader.
    delegated_calls: list[tuple[int, ...]] = []

    def _mock_vllm_loader(param: torch.nn.Parameter, loaded_weight: torch.Tensor) -> None:
        delegated_calls.append(tuple(loaded_weight.shape))
        param.data.copy_(loaded_weight)

    qm_val = OraGGUFEmbeddingMethod(valid_spec, prefix="model.embed_tokens")
    layer_val = torch.nn.Module()
    layer_val.org_vocab_size = 32
    qm_val.create_weights(layer_val, 512, [32], 512, 32, torch.bfloat16, weight_loader=_mock_vllm_loader)
    with pytest.raises(ValueError, match="expected uint8"):
        layer_val.weight.weight_loader(layer_val.weight, torch.zeros((32, 132), dtype=torch.float32))
    with pytest.raises(ValueError, match="row_bytes=132"):
        layer_val.weight.weight_loader(layer_val.weight, torch.zeros((32, 1), dtype=torch.uint8))
    with pytest.raises(ValueError, match="expected global shape"):
        layer_val.weight.weight_loader(layer_val.weight, torch.zeros((16, 132), dtype=torch.uint8))
    assert delegated_calls == []
    # Lossy had128_su FP32->FP16 cast must fail.
    with pytest.raises(ValueError, match="lossy conversion"):
        layer_val.had128_su.weight_loader(layer_val.had128_su, torch.full((512,), 1.0001, dtype=torch.float32))
    layer_val.weight.weight_loader(layer_val.weight, raw.reshape(32, 132))
    assert delegated_calls == [(32, 132)]
    with pytest.raises(ValueError, match="duplicate load"):
        layer_val.weight.weight_loader(layer_val.weight, raw.reshape(32, 132))

    # Plain tied GGUF lm_head sharing embed_tokens.weight must pass completeness tracking once
    # embed_tokens.weight is loaded.
    plain_spec = {"ggml_type": 16, "ggml_type_name": "IQ2_XXS", "shape": [32, 512], "tied": True}
    emb_plain = torch.nn.Module()
    qm_emb_plain = OraGGUFEmbeddingMethod(plain_spec, prefix="model.embed_tokens", track_completeness=True)
    qm_emb_plain.create_weights(emb_plain, 512, [32], 512, 32, torch.bfloat16)
    head_plain = torch.nn.Module()
    qm_head_plain = OraGGUFEmbeddingMethod(plain_spec, prefix="lm_head", track_completeness=True)
    qm_head_plain.create_weights(head_plain, 512, [32], 512, 32, torch.bfloat16)
    head_plain.weight = emb_plain.weight  # Simulates tie_weights() sharing the Parameter
    emb_plain.weight.weight_loader(emb_plain.weight, raw.reshape(32, 132))
    qm_emb_plain.process_weights_after_loading(emb_plain)
    qm_head_plain.process_weights_after_loading(head_plain)

    # ParallelLMHead with had128=True must fail cleanly.
    lm_dummy = object.__new__(ParallelLMHead)
    torch.nn.Module.__init__(lm_dummy)
    with pytest.raises(ValueError, match="not supported on ParallelLMHead"):
        OraGGUFEmbeddingMethod(valid_spec, prefix="lm_head").create_weights(
            lm_dummy, 512, [32], 512, 32, torch.bfloat16
        )


def test_exl3_padded_lm_head_span_and_tp_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify aligned vocab span math (TP1/2/4), metadata errors, TP2 loading, and DFlash isolation."""
    from types import SimpleNamespace

    from vllm import envs as vllm_envs
    from vllm.compilation.backends import set_model_tag

    from ora_vllm.plugin import embedding as emb_mod
    from ora_vllm.plugin.lm_head import (
        AlignedVocabSpan,
        OraExl3LMHeadMethod,
        compute_aligned_vocab_span,
        resolve_lm_head_trellis_spec,
    )
    from ora_vllm.plugin.quant_config import OraConfig

    # Exact span geometry for a 202,048-token vocab padded to 202,112 (128-row aligned):
    assert compute_aligned_vocab_span(0, 202048, 202112) == AlignedVocabSpan(0, 202112, 0, 202048)
    # TP=2 (101024 % 128 == 32): rank 0 and rank 1 overlap on [100992, 101120).
    s2_0 = compute_aligned_vocab_span(0, 101024, 202112)
    s2_1 = compute_aligned_vocab_span(101024, 202048, 202112)
    assert s2_0 == AlignedVocabSpan(0, 101120, 0, 101024) and s2_0.phys_n == 101120
    assert s2_1 == AlignedVocabSpan(100992, 202112, 32, 101024) and s2_1.phys_n == 101120
    # TP=4 produces unequal spans (50560 vs 50688) and still tiles [0, 202048) cleanly.
    spans_tp4 = [compute_aligned_vocab_span(r * 50512, (r + 1) * 50512, 202112) for r in range(4)]
    assert [s.phys_n for s in spans_tp4] == [50560, 50688, 50560, 50688]
    assert [s.local_off for s in spans_tp4] == [0, 80, 32, 112]
    with pytest.raises(ValueError):
        compute_aligned_vocab_span(0, 100, 200)  # padded_n not divisible by 128

    # Metadata resolution & malformed rejection (never silently falls back to unquantized).
    good_cfg = {
        "quant_method": "ora",
        "ora_format_version": 1,
        "lm_head_trellis": {
            "logical_vocab_size": 704,
            "padded_vocab_size": 768,
            "padding_rows": 64,
            "hidden_size": 512,
            "rate": 2,
            "codebook": "mul1",
        },
    }
    trellis = resolve_lm_head_trellis_spec(good_cfg, "lm_head")
    assert trellis is not None and trellis.exl3_spec.format_label == "K2:mul1"
    for bad_trellis in (
        {**good_cfg["lm_head_trellis"], "padding_rows": 128},
        {**good_cfg["lm_head_trellis"], "padded_vocab_size": 704, "padding_rows": 0},
        {**good_cfg["lm_head_trellis"], "rate": 4.5, "codebook": "mul1"},
        {**good_cfg["lm_head_trellis"], "rate": 1.5, "codebook": "mcg"},
        {**good_cfg["lm_head_trellis"], "codebook": None},
    ):
        with pytest.raises(ValueError):
            resolve_lm_head_trellis_spec({"lm_head_trellis": bad_trellis}, "lm_head")
    # Dynamic rule with rate omitted must STILL validate explicit codebook (reject None/bad/conflicting).
    dyn_base = {
        "use_qtip_trellis": True,
        "dynamic": {"+:^lm_head$": {"b_dtype": "uint2", "qtip_codebook": "mul1"}},
    }
    no_rate_trellis = {k: v for k, v in good_cfg["lm_head_trellis"].items() if k not in ("rate", "codebook")}
    assert resolve_lm_head_trellis_spec({**dyn_base, "lm_head_trellis": no_rate_trellis}, "lm_head") is not None
    assert (
        resolve_lm_head_trellis_spec(
            {**dyn_base, "lm_head_trellis": {**no_rate_trellis, "codebook": "mul1"}}, "lm_head"
        )
        is not None
    )
    for bad_cb in (None, "bogus", "mcg"):
        with pytest.raises(ValueError):
            resolve_lm_head_trellis_spec(
                {**dyn_base, "lm_head_trellis": {**no_rate_trellis, "codebook": bad_cb}}, "lm_head"
            )
    # has_ora_exl3_lm_head must surface malformed metadata rather than hiding it.
    bad_qc = OraConfig.from_config({"quant_method": "ora", "lm_head_trellis": {**good_cfg["lm_head_trellis"], "padding_rows": 128}})
    with pytest.raises(ValueError, match="mismatch"):
        bad_qc.has_ora_exl3_lm_head("lm_head", 704, 512)

    # VLLM_BATCH_INVARIANT=1 must fail fast.
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", True)
    with pytest.raises(ValueError, match="VLLM_BATCH_INVARIANT"):
        OraExl3LMHeadMethod(trellis, prefix="lm_head")
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)

    # TP=2 loading contract across BOTH integer rate=2 (k2=4) and half-rate=1.5 (k2=3, where
    # (phys_lo * k2) // 4 != phys_lo so ignoring k2 is caught!).
    for rate, k2 in ((1.5, 3), (2, 4)):
        t_spec = resolve_lm_head_trellis_spec(
            {"lm_head_trellis": {**good_cfg["lm_head_trellis"], "rate": rate, "codebook": "mul1"}},
            "lm_head",
        )
        assert t_spec is not None and t_spec.exl3_spec.k2 == k2
        w_cols = (768 * k2) // 4
        w_global = torch.arange(32 * w_cols, dtype=torch.int32).reshape(32, w_cols)
        ws_global = torch.ones((768, 1), dtype=torch.float16)
        su_global = torch.arange(512, dtype=torch.float16)
        sv_global = torch.arange(768, dtype=torch.float16)

        for lo, hi, want_phys_lo, want_phys_hi, want_off in (
            (0, 352, 0, 384, 0),
            (352, 704, 256, 768, 96),
        ):
            qm = OraExl3LMHeadMethod(t_spec, prefix="lm_head")
            layer = torch.nn.Module()
            layer.org_vocab_size = 704
            layer.has_bias = False
            layer.shard_indices = SimpleNamespace(
                org_vocab_start_index=lo, org_vocab_end_index=hi, num_added_elements=0
            )
            qm.create_weights(layer, 512, [352], 512, 704, torch.bfloat16)
            assert qm.span == AlignedVocabSpan(want_phys_lo, want_phys_hi, want_off, 352)
            # Missing weights must raise before serving.
            with pytest.raises(ValueError, match="incomplete"):
                qm.process_weights_after_loading(layer)
            # Wrong global shape must raise.
            with pytest.raises(ValueError, match="expected global shape"):
                layer.weight.weight_loader(layer.weight, w_global[:, :128])
            # Non-unit FP32 weight_scale (1.0001 rounds to 1.0 in FP16) must raise BEFORE cast!
            ws_bad = torch.full((768, 1), 1.0001, dtype=torch.float32)
            with pytest.raises(ValueError, match="non-unit weight_scale"):
                layer.weight_scale.weight_loader(layer.weight_scale, ws_bad)
            layer.weight.weight_loader(layer.weight, w_global)
            layer.weight_scale.weight_loader(layer.weight_scale, ws_global)
            layer.qtip_su.weight_loader(layer.qtip_su, su_global)
            layer.qtip_sv.weight_loader(layer.qtip_sv, sv_global)
            # Duplicate load must raise.
            with pytest.raises(ValueError, match="duplicate load"):
                layer.qtip_su.weight_loader(layer.qtip_su, su_global)
            c_lo, c_hi = (want_phys_lo * k2) // 4, (want_phys_hi * k2) // 4
            assert torch.equal(layer.weight.data, w_global[:, c_lo:c_hi])
            assert torch.equal(layer.qtip_sv.data, sv_global[want_phys_lo:want_phys_hi])
            assert torch.equal(layer.qtip_su.data, su_global)

    # Bias rejection.
    bias_layer = torch.nn.Module()
    bias_layer.org_vocab_size = 704
    bias_layer.has_bias = True
    with pytest.raises(ValueError, match="bias"):
        OraExl3LMHeadMethod(trellis, prefix="lm_head").create_weights(
            bias_layer, 512, [704], 512, 704, torch.bfloat16
        )

    # DFlash shared-head isolation via stock vLLM's set_model_tag() context manager (default tag is "backbone").
    ora_qc = OraConfig.from_config(good_cfg)
    monkeypatch.setattr(emb_mod, "_current_quant_config", lambda: ora_qc)
    assert emb_mod._declared_vocab_quant_config("lm_head", 704, 512) is ora_qc
    with set_model_tag("dflash_head"):
        assert (
            emb_mod._declared_vocab_quant_config("lm_head", 704, 512, allow_dflash_placeholder=True)
            is None
        )


def test_exl3_dense_weight_scale_precast_and_moe_completeness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dense EXL3 rejects FP32 1.0001 weight_scale before FP16 cast, and MoE tracks delegated loads."""
    from types import SimpleNamespace

    from humming import dtypes

    from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec
    from ora_vllm.plugin.linear import OraLinearMethod
    from ora_vllm.plugin.moe import uniform as moe_uniform
    from ora_vllm.plugin.moe.uniform import OraExactWireMoEMethod
    from ora_vllm.plugin.recipe import ExactWireExl3Spec

    exl3_spec = Exl3CheckpointSpec(
        b_dtype=dtypes.uint2,
        qtip_codebook="mul1",
        qtip_hadamard_block=128,
        qtip_output_hadamard=True,
    )
    # 1. Dense EXL3 linear rejects FP32 weight_scale=1.0001 before FP16 rounding.
    lin_qm = OraLinearMethod(
        [("0", ExactWireExl3Spec(exl3_spec))],
        prefix="model.layers.0.self_attn.o_proj",
        track_completeness=True,
    )
    lin_layer = torch.nn.Module()
    lin_qm.create_weights(lin_layer, 256, [128], 256, 128, torch.bfloat16)
    with pytest.raises(ValueError, match="non-unit weight_scale"):
        lin_layer.weight_scale.weight_loader(
            lin_layer.weight_scale, torch.full((128, 1), 1.0001, dtype=torch.float32)
        )

    # 2. MoE track_completeness=True records delegated base_loader loads (weights + scales)
    #    and catches missing/duplicate tensors cleanly.
    from vllm.model_executor.layers.fused_moe.config import MoEActivation

    from ora_vllm.kernels.arch import Arch

    monkeypatch.setattr(moe_uniform, "_current_arch", lambda: Arch.for_sm(89))
    monkeypatch.setattr(moe_uniform, "exact_wire_mma_sm_supported", lambda _a: True)
    moe_cfg = SimpleNamespace(
        tp_size=1,
        tp_rank=0,
        experts_per_token=1,
        in_dtype=torch.bfloat16,
        has_bias=False,
        activation=MoEActivation.SILU,
        moe_parallel_config=SimpleNamespace(ep_size=1, dp_size=1, pcp_size=1),
    )
    moe_qm = OraExactWireMoEMethod(
        {"w13": ExactWireExl3Spec(exl3_spec), "w2": ExactWireExl3Spec(exl3_spec)},
        moe_cfg,
        prefix="model.layers.0.mlp.experts",
        track_completeness=True,
    )
    moe_layer = torch.nn.Module()
    moe_layer._map_global_expert_id_to_local_expert_id = lambda eid: 0 if eid == 0 else -1

    def _base_loader(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int | None = None,
        return_success: bool = False,
        **_kw,
    ):
        del param, loaded_weight, weight_name, shard_id
        ok = expert_id == 0
        return ok if return_success else None

    moe_qm.create_weights(
        moe_layer,
        num_experts=1,
        hidden_size=256,
        intermediate_size_per_partition=256,
        params_dtype=torch.bfloat16,
        weight_loader=_base_loader,
    )
    # Load all 12 EXL3 tensors for expert 0: w1, w3, w2 x (weight, weight_scale, qtip_su, qtip_sv).
    w_t = torch.zeros((16, 256), dtype=torch.int32)
    ws_t = torch.ones((256, 1), dtype=torch.float16)
    su_t = torch.ones((256,), dtype=torch.float16)
    sv_t = torch.ones((256,), dtype=torch.float16)
    for sub, sids in (("w13", ("w1", "w3")), ("w2", ("w2",))):
        for sid in sids:
            getattr(moe_layer, f"{sub}_weight").weight_loader(
                getattr(moe_layer, f"{sub}_weight"), w_t, f"e0.{sid}.weight", shard_id=sid, expert_id=0
            )
            getattr(moe_layer, f"{sub}_weight_scale").weight_loader(
                getattr(moe_layer, f"{sub}_weight_scale"),
                ws_t,
                f"e0.{sid}.weight_scale",
                shard_id=sid,
                expert_id=0,
            )
            getattr(moe_layer, f"{sub}_qtip_su").weight_loader(
                getattr(moe_layer, f"{sub}_qtip_su"), su_t, f"e0.{sid}.qtip_su", shard_id=sid, expert_id=0
            )
            getattr(moe_layer, f"{sub}_qtip_sv").weight_loader(
                getattr(moe_layer, f"{sub}_qtip_sv"), sv_t, f"e0.{sid}.qtip_sv", shard_id=sid, expert_id=0
            )
    # All 12 expected shards must be recorded, and a non-local expert must not alter tracking.
    moe_layer.w2_weight.weight_loader(
        moe_layer.w2_weight, w_t, "e1.w2.weight", shard_id="w2", expert_id=1
    )
    assert len(moe_qm._loaded_moe_shards) == 12
    # Duplicate delegated load must raise.
    with pytest.raises(ValueError, match="duplicate MoE tensor load"):
        moe_layer.w2_weight.weight_loader(
            moe_layer.w2_weight, w_t, "e0.w2.weight", shard_id="w2", expert_id=0
        )
    # Removing one delegated tensor must trigger the completeness error in process_weights_after_loading.
    moe_qm._loaded_moe_shards.remove(("w2", "weight_scale", 0, "w2"))
    with pytest.raises(ValueError, match="missing 1 required MoE tensors"):
        moe_qm.process_weights_after_loading(moe_layer)


@pytest.mark.parametrize("rx_mod_name", ["re", "regex"])
def test_prefix_variants_inverts_compiled_regex_and_chained_mappers(rx_mod_name: str) -> None:
    """Compiled regex keys, flags, suffixes, repeated substrs, and chained rules invert safely."""
    import importlib

    from ora_vllm.plugin.recipe import prefix_variants

    rx_mod = importlib.import_module(rx_mod_name)
    rx_rules = {
        rx_mod.compile(r"\.attn\.proj(?=\.|$)"): ".attn.o_proj",
        rx_mod.compile(r"\.mlp\.fc1(?=\.|$)"): ".mlp.c_fc",
        rx_mod.compile(r"^(model\.vision_tower\..+)\.weight_scale_inv$"): r"\1.weight_scale",
        rx_mod.compile(r"\Afoo(?=\.|$)"): "bar",
        rx_mod.compile(r"\.case_rule(?=\.|$)", rx_mod.IGNORECASE): ".case_out",
    }
    if hasattr(rx_mod, "REVERSE"):
        rx_rules[rx_mod.compile(r"\.rev_rule(?=\.|$)", rx_mod.REVERSE)] = ".rev_out"
    mapper = SimpleNamespace(
        orig_to_new_prefix={
            "model.vision_tower.patch_embedder.patch_embedding.": "model.vision_tower.conv1_linear.",
            "model.vision_tower.": "vision_encoder.",
            "model.vision_adapter.fc1.": "model.vision_adapter.c_fc.",
            "model.vision_adapter.": "vision_adapter.",
        },
        orig_to_new_substr={
            "model.vision_tower.layers.": "model.vision_tower.transformer.",
            ".x.": ".y.",
        },
        orig_to_new_suffix={
            "head.weight": "language_model.lm_head.weight",
        },
        orig_to_new_regex=rx_rules,
    )
    assert "model.vision_tower.layers.4.attn.proj" in prefix_variants(
        "vision_encoder.transformer.4.attn.o_proj", mapper
    )
    assert "model.vision_tower.layers.4.mlp.fc1" in prefix_variants(
        "vision_encoder.transformer.4.mlp.c_fc", mapper
    )
    assert "model.vision_adapter.fc1" in prefix_variants("vision_adapter.c_fc", mapper)
    assert "model.vision_tower.patch_embedder.patch_embedding" in prefix_variants(
        "vision_encoder.conv1_linear", mapper
    )
    # `.weight` suffix rules (e.g. DeepSeek `head.weight -> language_model.lm_head.weight`) invert.
    assert "head" in prefix_variants("language_model.lm_head", mapper)
    # Repeated destination substrings recover non-first occurrences with forward verification.
    assert "a.y.x" in prefix_variants("a.y.y", mapper)
    # Boundary lookaheads must not match partial suffixes; \A, IGNORECASE, and REVERSE stay skipped.
    assert "model.vision_tower.layers.4.attn.proj_extra" not in prefix_variants(
        "vision_encoder.transformer.4.attn.o_proj_extra", mapper
    )
    assert "Afoo" not in prefix_variants("bar", mapper)
    assert "x.case_rule" not in prefix_variants("x.case_out", mapper)
    if hasattr(rx_mod, "REVERSE"):
        assert "x.rev_rule" not in prefix_variants("x.rev_out", mapper)


def test_prefix_variants_on_installed_muse_glimmer_mapper() -> None:
    """Exercise prefix_variants against the real installed vLLM MuseGlimmer mapper."""
    import importlib

    from ora_vllm.plugin.recipe import prefix_variants

    mapper = None
    for mod_name in ("vllm.models.muse_glimmer", "vllm.model_executor.models.muse_glimmer"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, "MuseGlimmerForCausalLM", None)
        if cls is not None and hasattr(cls, "hf_to_vllm_mapper"):
            mapper = cls.hf_to_vllm_mapper
            break
    if mapper is None:
        pytest.skip("MuseGlimmerForCausalLM not present in installed vLLM")

    assert "model.vision_tower.layers.4.mlp.fc1" in prefix_variants(
        "vision_encoder.transformer.4.mlp.c_fc", mapper
    )
    assert "model.vision_tower.layers.4.attn.proj" in prefix_variants(
        "vision_encoder.transformer.4.attn.o_proj", mapper
    )
    assert "model.vision_adapter.fc1" in prefix_variants("vision_adapter.c_fc", mapper)
    assert "model.vision_tower.patch_embedder.patch_embedding" in prefix_variants(
        "vision_encoder.conv1_linear", mapper
    )


def test_unified_vision_exclusion_protects_unlisted_layers_and_respects_explicit_rules() -> None:
    """Unlisted vision modules stay unquantized under Ora defaults, while explicit rules and
    pure upstream humming passthrough stay intact."""
    import re

    from vllm.model_executor.layers.linear import LinearBase

    from ora_vllm.plugin.quant_config import OraConfig
    from ora_vllm.plugin.recipe import (
        ExactWireExl3Spec,
        ExactWireGgufSpec,
        UnquantizedSpec,
        UpstreamHummingSpec,
        is_vision_prefix,
        resolve_dense_specs,
    )

    assert is_vision_prefix("vision_encoder.transformer.0.mlp.c_fc")
    assert is_vision_prefix("model.visual.blocks.0.attn.qkv")
    assert is_vision_prefix("vision_adapter.c_fc")
    # Component-level matching must not false-match unrelated text layers.
    assert not is_vision_prefix("model.layers.0.mlp.supervision_proj")

    ora_cfg = {
        "quant_method": "ora",
        "ora_format_version": 1,
        "b_dtype": "uint2",
        "use_qtip_trellis": True,
        "qtip_codebook": "mul1",
        "qtip_hadamard_block": 128,
        "qtip_output_hadamard": True,
        "dynamic": {
            "+:^model\\.vision_tower\\.layers\\.0\\.mlp\\.fc1$": {
                "b_dtype": "uint3",
                "use_qtip_trellis": True,
                "qtip_codebook": "mul1",
            },
            "+:^model\\.vision_tower\\.layers\\.2\\.mlp\\.fc1$": {
                "b_dtype": "uint8",
                "use_qtip_trellis": False,
            },
        },
    }
    mapper = SimpleNamespace(
        orig_to_new_prefix={"model.vision_tower.": "vision_encoder."},
        orig_to_new_substr={"model.vision_tower.layers.": "model.vision_tower.transformer."},
        orig_to_new_suffix={},
        orig_to_new_regex={re.compile(r"\.mlp\.fc1(?=\.|$)"): ".mlp.c_fc"},
    )
    plain_layer = torch.nn.Linear(16, 16, bias=False)

    # Unlisted vision layers stay unquantized instead of inheriting the top-level uint2 default.
    for v_pfx in (
        "vision_encoder.transformer.1.mlp.c_fc",
        "model.visual.blocks.0.mlp.fc1",
        "vision_adapter.c_fc",
    ):
        res = resolve_dense_specs(
            ora_cfg, plain_layer, v_pfx, is_modelopt=False, hf_to_vllm_mapper=mapper
        )
        assert res is not None and isinstance(res[0][1], UnquantizedSpec)

    # Explicit +: EXL3 dynamic rule on a vision layer still quantizes that layer.
    res_q = resolve_dense_specs(
        ora_cfg,
        plain_layer,
        "vision_encoder.transformer.0.mlp.c_fc",
        is_modelopt=False,
        hf_to_vllm_mapper=mapper,
    )
    assert res_q is not None and isinstance(res_q[0][1], ExactWireExl3Spec)

    # Explicit +: upstream humming (non-EXL3 uint8) rule under quant_method="ora" fails loudly.
    class _BareLinear(LinearBase):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    ora_qc = OraConfig.from_config(ora_cfg)
    ora_qc.apply_vllm_mapper(mapper)
    ora_qc._vision_checked = True
    with pytest.raises(ValueError, match="does not support upstream humming"):
        ora_qc.get_quant_method(_BareLinear(), "vision_encoder.transformer.2.mlp.c_fc")

    # Ordinary text layer still inherits the top-level default quantization block.
    res_txt = resolve_dense_specs(
        ora_cfg,
        plain_layer,
        "model.layers.0.mlp.down_proj",
        is_modelopt=False,
        hf_to_vllm_mapper=mapper,
    )
    assert res_txt is not None and isinstance(res_txt[0][1], ExactWireExl3Spec)

    # Pure upstream humming checkpoints (uniform int4 or empty online config) keep vision untouched.
    pure_humming_uniform = {"quant_method": "humming", "b_dtype": "uint4", "group_size": 128}
    res_hum = resolve_dense_specs(
        pure_humming_uniform,
        plain_layer,
        "vision_encoder.transformer.0.mlp.c_fc",
        is_modelopt=False,
        hf_to_vllm_mapper=mapper,
    )
    assert res_hum is not None and isinstance(res_hum[0][1], UpstreamHummingSpec)

    pure_humming_online = {"quant_method": "humming"}
    assert (
        resolve_dense_specs(
            pure_humming_online,
            plain_layer,
            "vision_encoder.transformer.0.mlp.c_fc",
            is_modelopt=False,
            hf_to_vllm_mapper=mapper,
        )
        is None
    )

    # ModelOpt GGUF honors explicit vision entries while keeping unlisted vision unquantized.
    modelopt_cfg = {
        "quant_method": "modelopt_mixed",
        "quantization": {
            "quantized_layers": {
                "visual.blocks.0.attn.proj": {"block_format": "Q4_K"},
            }
        },
    }
    res_mo_q = resolve_dense_specs(
        modelopt_cfg, plain_layer, "visual.blocks.0.attn.proj", is_modelopt=True
    )
    assert res_mo_q is not None and isinstance(res_mo_q[0][1], ExactWireGgufSpec)
    assert res_mo_q[0][1].fmt == "Q4_K"
    assert (
        resolve_dense_specs(
            modelopt_cfg, plain_layer, "visual.blocks.1.attn.proj", is_modelopt=True
        )
        is None
    )


def test_ora_config_validates_strict_safetensors_headers_and_post_load_vision_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OraConfig verifies real local shard headers (incl. DeepSeek vision_n_layers) and enforces
    post-load weight & stacked-shard delivery on real vLLM linear layers."""
    import json

    from safetensors.torch import save_file
    from vllm.distributed import parallel_state as ps
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        UnquantizedLinearMethod,
    )

    from ora_vllm.plugin import quant_config as qc_mod
    from ora_vllm.plugin.quant_config import OraConfig, _TrackedUnquantizedLinearMethod

    monkeypatch.setattr(ps, "_TP", SimpleNamespace(rank_in_group=0, world_size=1))

    ora_cfg = {
        "quant_method": "ora",
        "ora_format_version": 1,
        "b_dtype": "uint2",
        "use_qtip_trellis": True,
        "qtip_codebook": "mul1",
        "dynamic": {},
    }

    def _write_ckpt(
        name: str,
        actual_keys: list[str],
        *,
        indexed_keys: list[str] | None = None,
    ) -> Path:
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        shard = d / "model-00001-of-00001.safetensors"
        save_file({k: torch.zeros(2, 2, dtype=torch.bfloat16) for k in actual_keys}, str(shard))
        if indexed_keys is not None:
            (d / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard.name for k in indexed_keys}}),
                encoding="utf-8",
            )
        return d

    def _bind_vcfg(
        ckpt_dir: Path,
        *,
        hf_config: object,
        load_format: str = "auto",
    ) -> None:
        mc = SimpleNamespace(
            is_multimodal_model=True,
            hf_config=hf_config,
            model=str(ckpt_dir),
            revision=None,
        )
        lc = SimpleNamespace(load_format=load_format)
        kc = SimpleNamespace(linear_backend="auto")
        monkeypatch.setattr(
            qc_mod,
            "get_current_vllm_config_or_none",
            lambda _mc=mc, _lc=lc, _kc=kc: SimpleNamespace(
                model_config=_mc, load_config=_lc, kernel_config=_kc, scheduler_config=None
            ),
        )

    # 1. Stale model.safetensors.index.json listing a vision key absent from the real shard fails.
    stale_dir = _write_ckpt(
        "stale_index",
        actual_keys=["model.language_model.layers.0.mlp.down_proj.weight"],
        indexed_keys=[
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.vision_tower.layers.0.mlp.fc1.weight",
        ],
    )
    _bind_vcfg(stale_dir, hf_config=SimpleNamespace(vision_config={"hidden_size": 1152}))
    qc_stale = OraConfig.from_config(ora_cfg)
    with pytest.raises(ValueError, match="missing 1 keys declared in model.safetensors.index.json"):
        qc_stale._validate_multimodal_weights_once()

    # 2. DeepSeek V4.1 flattened vision_n_layers > 0 (without vision_config) rejects text-only ckpt.
    text_only_dir = _write_ckpt(
        "ds_text_only",
        actual_keys=["model.language_model.layers.0.mlp.down_proj.weight"],
    )
    _bind_vcfg(text_only_dir, hf_config=SimpleNamespace(vision_config=None, vision_n_layers=24))
    qc_ds = OraConfig.from_config(ora_cfg)
    with pytest.raises(ValueError, match="contains no vision encoder weights"):
        qc_ds._validate_multimodal_weights_once()

    # 3. Symlinked local shards AND symlinked HF snapshot dirs work (while `..` traversal fails).
    ext_dir = tmp_path / "external_shards"
    ext_dir.mkdir()
    ext_shard = ext_dir / "model-00001-of-00001.safetensors"
    save_file(
        {
            "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
            "model.vision_tower.layers.0.mlp.fc1.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
        },
        str(ext_shard),
    )
    sym_ckpt = tmp_path / "symlinked_shards_ckpt"
    sym_ckpt.mkdir()
    (sym_ckpt / ext_shard.name).symlink_to(ext_shard)
    (sym_ckpt / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.language_model.layers.0.mlp.down_proj.weight": ext_shard.name,
                    "model.vision_tower.layers.0.mlp.fc1.weight": ext_shard.name,
                }
            }
        ),
        encoding="utf-8",
    )
    _bind_vcfg(sym_ckpt, hf_config=SimpleNamespace(vision_config={"hidden_size": 1152}))
    OraConfig.from_config(ora_cfg)._validate_multimodal_weights_once()

    # Symlink to a Hugging Face snapshot dir (`snapshots/<rev>` -> `../../blobs/<digest>`).
    hf_cache = tmp_path / "hf_hub" / "models--org--demo"
    blobs = hf_cache / "blobs"
    snap = hf_cache / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    blob_file = blobs / "deadbeef"
    save_file({"model.vision_tower.layers.0.mlp.fc1.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(blob_file))
    (snap / "model.safetensors").symlink_to(blob_file)
    snap_link = tmp_path / "snap_link"
    snap_link.symlink_to(snap)
    _bind_vcfg(snap_link, hf_config=SimpleNamespace(vision_config={"hidden_size": 1152}))
    OraConfig.from_config(ora_cfg)._validate_multimodal_weights_once()

    # `..` traversal in weight_map is still rejected even with symlinked shards allowed.
    trav_dir = tmp_path / "traversal_ckpt"
    trav_dir.mkdir()
    (trav_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.vision_tower.layers.0.mlp.fc1.weight": "../external_shards/model-00001-of-00001.safetensors"}}),
        encoding="utf-8",
    )
    _bind_vcfg(trav_dir, hf_config=SimpleNamespace(vision_config={"hidden_size": 1152}))
    with pytest.raises(ValueError, match="escapes"):
        OraConfig.from_config(ora_cfg)._validate_multimodal_weights_once()

    # 4. Real local vision checkpoint -> post-load runtime verification on real vLLM layers.
    ok_dir = _write_ckpt(
        "ok_vision",
        actual_keys=[
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.vision_tower.layers.0.mlp.fc1.weight",
        ],
        indexed_keys=[
            "model.language_model.layers.0.mlp.down_proj.weight",
            "model.vision_tower.layers.0.mlp.fc1.weight",
        ],
    )
    _bind_vcfg(ok_dir, hf_config=SimpleNamespace(vision_config={"hidden_size": 1152}))
    qc_ok = OraConfig.from_config(ora_cfg)

    # 4a. Plain vision ColumnParallelLinear (has_bias=True): unloaded weight fails; loaded passes;
    # reload without re-loading fails again.
    c_fc = ColumnParallelLinear(
        8,
        8,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=qc_ok,
        prefix="vision_encoder.transformer.0.mlp.c_fc",
        disable_tp=True,
    )
    assert isinstance(c_fc.quant_method, _TrackedUnquantizedLinearMethod)
    assert isinstance(c_fc.quant_method, UnquantizedLinearMethod)
    assert c_fc.has_bias is True
    with pytest.raises(RuntimeError, match="did not load required vision weight"):
        c_fc.quant_method.process_weights_after_loading(c_fc)

    c_fc.weight.weight_loader(c_fc.weight, torch.ones(8, 8, dtype=torch.bfloat16))
    c_fc.bias.weight_loader(c_fc.bias, torch.ones(8, dtype=torch.bfloat16))
    c_fc.quant_method.process_weights_after_loading(c_fc)
    # State resets after processing so a broken reload is caught too.
    with pytest.raises(RuntimeError, match="did not load required vision weight"):
        c_fc.quant_method.process_weights_after_loading(c_fc)

    # 4b. Stacked QKVParallelLinear (covers Muse, Qwen3.5 split attn.q/k/v -> attn.qkv, etc.):
    # missing V weight shard, ALL biases missing, and missing V bias shard all fail;
    # complete split & fused weight+bias loads pass.
    qkv = QKVParallelLinear(
        8,
        4,
        2,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=qc_ok,
        prefix="visual.blocks.0.attn.qkv",
        disable_tp=True,
    )
    assert isinstance(qkv.quant_method, _TrackedUnquantizedLinearMethod)
    for sid in ("q", "k"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
    with pytest.raises(RuntimeError, match=r"weight\.v"):
        qkv.quant_method.process_weights_after_loading(qkv)

    # All 3 weight shards loaded, ALL biases missing -> fails loudly on missing 'bias'!
    for sid in ("q", "k", "v"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
    with pytest.raises(RuntimeError, match=r"'bias'"):
        qkv.quant_method.process_weights_after_loading(qkv)

    # All 3 weight shards + only q & k bias shards -> fails on missing bias.v!
    for sid in ("q", "k", "v"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
    for sid in ("q", "k"):
        qkv.bias.weight_loader(qkv.bias, torch.ones(8, dtype=torch.bfloat16), sid)
    with pytest.raises(RuntimeError, match=r"bias\.v"):
        qkv.quant_method.process_weights_after_loading(qkv)

    # Complete split weight + bias shards pass.
    for sid in ("q", "k", "v"):
        qkv.weight.weight_loader(qkv.weight, torch.ones(8, 8, dtype=torch.bfloat16), sid)
        qkv.bias.weight_loader(qkv.bias, torch.ones(8, dtype=torch.bfloat16), sid)
    qkv.quant_method.process_weights_after_loading(qkv)

    # Whole-fused QKV weight + bias (shard_id=None) passes.
    qkv.weight.weight_loader(qkv.weight, torch.ones(24, 8, dtype=torch.bfloat16))
    qkv.bias.weight_loader(qkv.bias, torch.ones(24, dtype=torch.bfloat16))
    qkv.quant_method.process_weights_after_loading(qkv)

    # 4c. Tuple shard spans (0, 1) + 2 on MergedColumnParallelLinear pass natively.
    merged = MergedColumnParallelLinear(
        8,
        [4, 4, 4],
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=qc_ok,
        prefix="visual.blocks.0.mlp.merged",
        disable_tp=True,
    )
    merged.weight.weight_loader(merged.weight, torch.ones(8, 8, dtype=torch.bfloat16), (0, 1))
    with pytest.raises(RuntimeError, match=r"weight\.2"):
        merged.quant_method.process_weights_after_loading(merged)
    merged.weight.weight_loader(merged.weight, torch.ones(8, 8, dtype=torch.bfloat16), (0, 1))
    merged.weight.weight_loader(merged.weight, torch.ones(4, 8, dtype=torch.bfloat16), 2)
    merged.quant_method.process_weights_after_loading(merged)
