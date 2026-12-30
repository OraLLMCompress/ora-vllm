"""CPU unit tests for the isolated SM89 DSA MQA-logits compatibility shim."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ora_vllm.plugin.compat import maybe_install_sm89_dsa_compat, sm89_dsa


def _make_fake_dg(*, supported: bool = False, mx: bool = False, has_dg: bool = True, num_sms: int = 128):
    class FakeDG:
        _fp8_fp4_mqa_logits_impl = None
        _fp8_fp4_paged_mqa_logits_impl = None
        _get_paged_mqa_logits_metadata_impl = None
        _unrelated_impl = None
        lazy_init_calls = 0

        @staticmethod
        def is_deep_gemm_supported() -> bool:
            return supported

        @staticmethod
        def mqa_logits_use_mx_scales() -> bool:
            return mx

        @staticmethod
        def has_deep_gemm() -> bool:
            return has_dg

        @classmethod
        def _lazy_init(cls) -> None:
            cls.lazy_init_calls += 1
            cls._unrelated_impl = "stock_unrelated"
            cls._fp8_fp4_mqa_logits_impl = "stock_mqa"
            cls._fp8_fp4_paged_mqa_logits_impl = "stock_paged"
            cls._get_paged_mqa_logits_metadata_impl = "stock_meta"

        @staticmethod
        def get_num_sms() -> int:
            if num_sms < 0:
                raise RuntimeError("deep_gemm init failed")
            return num_sms

        @classmethod
        def fp8_fp4_mqa_logits(
            cls, q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=torch.float32
        ):
            return cls._fp8_fp4_mqa_logits_impl(
                q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=logits_dtype
            )

        @classmethod
        def fp8_fp4_paged_mqa_logits(
            cls,
            q,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            logits_dtype=torch.float32,
            indices=None,
        ):
            return cls._fp8_fp4_paged_mqa_logits_impl(
                q,
                kv_cache,
                weights,
                context_lens,
                block_tables,
                schedule_metadata,
                max_model_len,
                logits_dtype=logits_dtype,
                indices=indices,
            )

        @classmethod
        def get_paged_mqa_logits_metadata(cls, context_lens, block_size, num_sms, indices=None):
            return cls._get_paged_mqa_logits_metadata_impl(
                context_lens, block_size, num_sms, indices=indices
            )

    return FakeDG


def _mistral5_vcfg(
    *,
    architecture: str | None = None,
    architectures: list[str] | None = None,
    model_type: str = "mistral5",
    index_topk: int | None = 2048,
    index_n_heads: int = 4,
    dsa_fp8_indexer: bool = True,
    device_index: int | None = None,
    layer_types: list[str] | None = None,
    ffn_layer_types: list[str] | None = None,
    num_hidden_layers: int | None = None,
):
    if architectures is None:
        architectures = ["Mistral5ForCausalLM"]
    dev_cfg = (
        SimpleNamespace(device=torch.device("cuda", device_index))
        if device_index is not None
        else None
    )
    hf_text = SimpleNamespace(
        model_type=model_type,
        index_topk=index_topk,
        index_n_heads=index_n_heads,
        dsa_fp8_indexer=dsa_fp8_indexer,
    )
    if layer_types is not None:
        hf_text.layer_types = layer_types
        hf_text.ffn_layer_types = ffn_layer_types or ["moe"] * len(layer_types)
        hf_text.num_hidden_layers = num_hidden_layers or len(layer_types)
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=architecture,
            architectures=architectures,
            hf_text_config=hf_text,
            dtype=torch.bfloat16,
            is_multimodal_model=False,
        ),
        device_config=dev_cfg,
        scheduler_config=None,
    )


def test_sm89_dsa_activation_predicate_and_worker_device() -> None:
    """Activate strictly for Mistral 5 FP8-DSA on the worker's selected SM89 CUDA device."""
    vcfg = _mistral5_vcfg()
    dg = _make_fake_dg()

    for cap, want in (
        ((8, 0), False),
        ((8, 6), False),
        ((8, 9), True),
        ((9, 0), False),
        ((10, 0), False),
        ((12, 0), False),
        ((12, 1), False),
    ):
        seen_dev: list[int] = []

        def _cap(dev_id: int = 0, _c=cap, _s=seen_dev):
            _s.append(dev_id)
            return _c

        plat = SimpleNamespace(is_cuda=lambda: True, get_device_capability=_cap)
        assert sm89_dsa.should_activate_sm89_dsa_compat(vcfg, platform=plat, dg_mod=dg) is want
        assert seen_dev == [0]

    # Heterogeneous multi-GPU checks in BOTH orders:
    # (a) {0: SM89, 1: SM90}: worker on GPU 1 (SM90) stays False, GPU 0 (SM89) activates.
    caps_a = {0: (8, 9), 1: (9, 0)}
    het_a = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda d=0: caps_a[d])
    assert (
        sm89_dsa.should_activate_sm89_dsa_compat(
            _mistral5_vcfg(device_index=1), platform=het_a, dg_mod=dg
        )
        is False
    )
    assert (
        sm89_dsa.should_activate_sm89_dsa_compat(
            _mistral5_vcfg(device_index=0), platform=het_a, dg_mod=dg
        )
        is True
    )
    # (b) {0: SM90, 1: SM89}: upstream dg.is_deep_gemm_supported() inspects device 0 (SM90 -> True),
    #     yet worker on GPU 1 (SM89) MUST STILL activate while GPU 0 stays False!
    caps_b = {0: (9, 0), 1: (8, 9)}
    het_b = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda d=0: caps_b[d])
    dg_dev0_sm90 = _make_fake_dg(supported=True)
    assert (
        sm89_dsa.should_activate_sm89_dsa_compat(
            _mistral5_vcfg(device_index=0), platform=het_b, dg_mod=dg_dev0_sm90
        )
        is False
    )
    assert (
        sm89_dsa.should_activate_sm89_dsa_compat(
            _mistral5_vcfg(device_index=1), platform=het_b, dg_mod=dg_dev0_sm90
        )
        is True
    )

    sm89_plat = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda _d=0: (8, 9))
    cpu_plat = SimpleNamespace(is_cuda=lambda: False, get_device_capability=lambda _d=0: (8, 9))
    assert sm89_dsa.should_activate_sm89_dsa_compat(None, platform=sm89_plat, dg_mod=dg) is False
    assert sm89_dsa.should_activate_sm89_dsa_compat(vcfg, platform=cpu_plat, dg_mod=dg) is False
    # Reject non-Mistral5 architectures (even with index_topk set, e.g. DeepSeek) and Mistral5
    # configs without an active FP8 DSA indexer (index_topk=None/0, index_n_heads=0,
    # dsa_fp8_indexer=False, BF16 index_kv_dtype, 0 full-attention layers, or all indexers disabled).
    no_indexer_vcfg = _mistral5_vcfg(layer_types=["full_attention", "full_attention"])
    no_indexer_vcfg.model_config.hf_text_config.index_topk_pattern = ["N", "N"]
    for bad_vcfg in (
        _mistral5_vcfg(
            architectures=["OtherMistral5Model"], model_type="mistral5", index_topk=2048
        ),
        _mistral5_vcfg(
            architectures=["DeepseekV32ForCausalLM"], model_type="deepseek_v32", index_topk=2048
        ),
        _mistral5_vcfg(
            architectures=["MuseGlimmerForCausalLM"], model_type="muse_glimmer", index_topk=None
        ),
        _mistral5_vcfg(
            architecture="LlamaForCausalLM",
            architectures=["Mistral5ForCausalLM"],
            model_type="mistral5",
            index_topk=2048,
        ),
        _mistral5_vcfg(index_topk=None),
        _mistral5_vcfg(index_topk=0),
        _mistral5_vcfg(index_n_heads=0),
        _mistral5_vcfg(dsa_fp8_indexer=False),
        _mistral5_vcfg(layer_types=["linear_attention", "linear_attention"]),
        no_indexer_vcfg,
    ):
        assert sm89_dsa.should_activate_sm89_dsa_compat(bad_vcfg, platform=sm89_plat, dg_mod=dg) is False
    # Explicit BF16 index_kv_dtype must not activate the FP8 shim.
    bf16_vcfg = _mistral5_vcfg()
    bf16_vcfg.model_config.hf_text_config.index_kv_dtype = "bf16"
    assert sm89_dsa.should_activate_sm89_dsa_compat(bf16_vcfg, platform=sm89_plat, dg_mod=dg) is False
    # Draft-only FP8 DSA indexer (e.g. Mistral5MTP) activates cleanly by capability.
    draft_only_vcfg = _mistral5_vcfg(index_topk=None)
    draft_only_vcfg.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            architectures=["Mistral5MTP"],
            hf_text_config=SimpleNamespace(
                model_type="mistral5_mtp",
                index_topk=2048,
                index_n_heads=4,
                dsa_fp8_indexer=True,
                index_kv_dtype="fp8",
                layer_types=["full_attention"],
            ),
        )
    )
    assert sm89_dsa.should_activate_sm89_dsa_compat(draft_only_vcfg, platform=sm89_plat, dg_mod=dg) is True
    # Active indexer present in layer_types passes cleanly.
    assert (
        sm89_dsa.should_activate_sm89_dsa_compat(
            _mistral5_vcfg(layer_types=["linear_attention", "full_attention"]),
            platform=sm89_plat,
            dg_mod=dg,
        )
        is True
    )

    # Auto-disables if upstream natively supports SM89 DeepGEMM, uses MX scales, or lacks deep_gemm.
    for bad_dg in (
        _make_fake_dg(supported=True),
        _make_fake_dg(mx=True),
        _make_fake_dg(has_dg=False),
        SimpleNamespace(),  # Missing helper callables must skip cleanly without AttributeError
    ):
        assert (
            sm89_dsa.should_activate_sm89_dsa_compat(vcfg, platform=sm89_plat, dg_mod=bad_dg)
            is False
        )


def test_sm89_dsa_install_preserves_unrelated_symbols_and_rejects_drift() -> None:
    """Verify _lazy_init runs first, unrelated symbols survive, and signature/default/kind drift skips."""
    import vllm.utils.deep_gemm as real_dg

    # Installed vLLM must match the verified contract cleanly.
    assert sm89_dsa._validate_deep_gemm_module(real_dg) is None

    dg = _make_fake_dg()
    assert sm89_dsa._install_sm89_dsa_compat(dg_mod=dg) is True
    assert dg.lazy_init_calls == 1
    assert dg._unrelated_impl == "stock_unrelated"
    assert dg._fp8_fp4_mqa_logits_impl is sm89_dsa.sm89_fp8_mqa_logits
    assert dg._fp8_fp4_paged_mqa_logits_impl is sm89_dsa.sm89_fp8_paged_mqa_logits
    assert dg._get_paged_mqa_logits_metadata_impl is sm89_dsa.sm89_get_paged_mqa_logits_metadata
    # Idempotent second install does not re-run _lazy_init.
    assert sm89_dsa._install_sm89_dsa_compat(dg_mod=dg) is True
    assert dg.lazy_init_calls == 1

    # Name drift, default drift, and parameter-kind drift must all reject atomically.
    for mutator in (
        lambda m: setattr(m, "fp8_fp4_mqa_logits", lambda q, kv: None),
        lambda m: setattr(
            m,
            "fp8_fp4_mqa_logits",
            lambda q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, max_seqlen_k, logits_dtype=torch.bfloat16: None,
        ),
        lambda m: setattr(
            m,
            "get_paged_mqa_logits_metadata",
            lambda context_lens, block_size, num_sms, *, indices=None: None,
        ),
    ):
        drifted = _make_fake_dg()
        mutator(drifted)
        assert sm89_dsa._install_sm89_dsa_compat(dg_mod=drifted) is False
        assert drifted.lazy_init_calls == 0
        assert drifted._fp8_fp4_mqa_logits_impl is None

    # Failing get_num_sms skips cleanly without installing partial bindings and caches the failure
    # so subsequent layers do not retry _lazy_init().
    broken_rt = _make_fake_dg(num_sms=-1)
    assert sm89_dsa._install_sm89_dsa_compat(dg_mod=broken_rt) is False
    assert broken_rt._fp8_fp4_mqa_logits_impl == "stock_mqa"
    assert broken_rt.lazy_init_calls == 1
    assert sm89_dsa._install_sm89_dsa_compat(dg_mod=broken_rt) is False
    assert broken_rt.lazy_init_calls == 1


def test_sm89_dsa_activation_through_quant_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real get_quant_method wiring across all three Ora quantization config classes."""
    from ora_vllm.plugin import quant_config as qc_mod
    from ora_vllm.plugin.quant_config import (
        OraConfig,
        OraHummingConfig,
        _OraModelOptGgufRuntimeConfig,
    )

    vcfg = _mistral5_vcfg(device_index=0)
    sm89_plat = SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda _d=0: (8, 9))
    monkeypatch.setattr(qc_mod, "get_current_vllm_config_or_none", lambda: vcfg)
    monkeypatch.setattr(qc_mod, "key_compile_cache", lambda: None)
    dummy_layer = torch.nn.Module()

    configs = [
        OraHummingConfig(full_config={"quant_method": "humming", "dynamic": {"-:.*": {}}}),
        OraConfig(full_config={"quant_method": "ora", "ora_format_version": 1}),
        _OraModelOptGgufRuntimeConfig(
            full_config={"quant_method": "modelopt", "quantization": {"quant_algo": "MIXED_PRECISION"}}
        ),
    ]
    for cfg in configs:
        fake_dg = _make_fake_dg()
        monkeypatch.setattr(
            qc_mod,
            "maybe_install_sm89_dsa_compat",
            lambda _vc, _dg=fake_dg: maybe_install_sm89_dsa_compat(
                _vc, platform=sm89_plat, dg_mod=_dg
            ),
        )
        cfg.get_quant_method(dummy_layer, "model.layers.0.self_attn.indexer.wq_b")
        assert fake_dg._fp8_fp4_mqa_logits_impl is sm89_dsa.sm89_fp8_mqa_logits
        assert fake_dg._fp8_fp4_paged_mqa_logits_impl is sm89_dsa.sm89_fp8_paged_mqa_logits
        assert fake_dg._get_paged_mqa_logits_metadata_impl is sm89_dsa.sm89_get_paged_mqa_logits_metadata
        # Exercise the bound metadata wrapper end-to-end.
        meta = fake_dg.get_paged_mqa_logits_metadata(torch.zeros((2, 1), dtype=torch.int32), 64, 128)
        assert meta.shape == (129, 2) and meta.dtype == torch.int32


def test_sm89_dsa_input_validation_and_metadata() -> None:
    """Reject MX-scaled Q, varlen indices, wrong dtypes, and mismatched weight rows loudly."""
    ctx = torch.zeros((2, 1), dtype=torch.int32)
    meta = sm89_dsa.sm89_get_paged_mqa_logits_metadata(ctx, 64, 128)
    assert meta.shape == (129, 2) and meta.dtype == torch.int32 and int(meta.sum().item()) == 0
    with pytest.raises(NotImplementedError, match="indices"):
        sm89_dsa.sm89_get_paged_mqa_logits_metadata(ctx, 64, 128, indices=torch.zeros(2, dtype=torch.int32))

    q_fp8 = torch.zeros((2, 4, 128), dtype=torch.float8_e4m3fn)
    k_fp8 = torch.zeros((8, 128), dtype=torch.float8_e4m3fn)
    ks_f32 = torch.ones((8,), dtype=torch.float32)
    w = torch.ones((2, 4), dtype=torch.float32)
    ks = torch.zeros((2,), dtype=torch.int32)
    ke = torch.full((2,), 8, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="MXFP4"):
        sm89_dsa.sm89_fp8_mqa_logits((q_fp8, torch.ones((2, 4), dtype=torch.int32)), (k_fp8, ks_f32), w, ks, ke, 8)
    with pytest.raises(NotImplementedError, match="float8_e4m3fn"):
        sm89_dsa.sm89_fp8_mqa_logits((torch.zeros((2, 4, 128)), None), (k_fp8, ks_f32), w, ks, ke, 8)
    with pytest.raises(NotImplementedError, match="float32 k_scale"):
        sm89_dsa.sm89_fp8_mqa_logits((q_fp8, None), (k_fp8, torch.ones((8,), dtype=torch.int32)), w, ks, ke, 8)
    with pytest.raises(ValueError, match="weights shape"):
        sm89_dsa.sm89_fp8_mqa_logits((q_fp8, None), (k_fp8, ks_f32), torch.ones((1, 4)), ks, ke, 8)

    q_dec = torch.zeros((2, 2, 4, 128), dtype=torch.float8_e4m3fn)
    kv_cache = torch.zeros((4, 64, 1, 132), dtype=torch.uint8)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="indices"):
        sm89_dsa.sm89_fp8_paged_mqa_logits(
            (q_dec, None),
            kv_cache,
            torch.ones((4, 4)),
            torch.ones((2, 2), dtype=torch.int32),
            bt,
            meta,
            256,
            indices=torch.zeros(4, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="weights shape"):
        sm89_dsa.sm89_fp8_paged_mqa_logits(
            (q_dec, None),
            kv_cache,
            torch.ones((3, 4)),
            torch.ones((2, 2), dtype=torch.int32),
            bt,
            meta,
            256,
        )
