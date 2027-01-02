"""CPU tests for HAD128 GGUF embeddings and padded EXL3 ParallelLMHead TP spans."""

from __future__ import annotations

import pytest
import torch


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
