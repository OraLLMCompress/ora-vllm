"""CPU tests for compile-cache keying, dense linear routes, EXL3 prefill, and dense tuning."""

from __future__ import annotations

import os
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
