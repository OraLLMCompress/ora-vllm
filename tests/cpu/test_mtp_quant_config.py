"""CPU unit tests for generic MTP and quantized-MTP plugin plumbing."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.compilation.backends import set_model_tag
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper

from ora_vllm.plugin import quant_config as qc_mod
from ora_vllm.plugin.embedding import (
    OraGGUFEmbeddingMethod,
    _HostUnquantizedEmbeddingMethod,
    _LazyDraftVocabMethod,
)
from ora_vllm.plugin.exl3_native import OraExl3Config
from ora_vllm.plugin.exl3_native.manifest import NativeExl3Manifest, NativeExl3TensorSpec
from ora_vllm.plugin.linear import OraLinearMethod
from ora_vllm.plugin.lm_head import OraExl3LMHeadMethod, resolve_lm_head_trellis_spec
from ora_vllm.plugin.moe.budget import MoeVramBudget
from ora_vllm.plugin.moe.draft_reserve import estimate_draft_moe_reserve_bytes
from ora_vllm.plugin.quant_config import (
    OraConfig,
    OraHummingConfig,
    _OraModelOptGgufRuntimeConfig,
)
from ora_vllm.plugin.recipe import (
    ExactWireGgufSpec,
    HummingBlockSpec,
    _is_excluded,
    forward_map_exclusions,
    forward_map_quantized_layers,
)


class _DummyLinear(LinearBase):
    def __init__(self, in_f: int = 256, out_f: int = 256):
        torch.nn.Module.__init__(self)
        self.input_size = in_f
        self.output_size = out_f
        self.has_bias = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyEmbed(VocabParallelEmbedding):
    def __init__(self, vocab: int = 128, hidden: int = 256):
        torch.nn.Module.__init__(self)
        self.org_vocab_size = vocab
        self.num_embeddings = vocab
        self.embedding_dim = hidden
        self.num_embeddings_padded = vocab


class _DummyLMHead(ParallelLMHead):
    def __init__(self, vocab: int = 128, hidden: int = 256):
        torch.nn.Module.__init__(self)
        self.org_vocab_size = vocab
        self.num_embeddings = vocab
        self.embedding_dim = hidden
        self.num_embeddings_padded = vocab
        self.has_bias = False


def test_exclusion_whole_segment_does_not_leak_layer4_to_layer40() -> None:
    """Excluding model.layers.4 must never exclude model.layers.40 (MTP layer 40)."""
    exclusions = ("model.layers.4", "lm_head", "re:^mtp\\.norm$")
    assert _is_excluded("model.layers.4", exclusions) is True
    assert _is_excluded("model.layers.4.self_attn.q_proj", exclusions) is True
    assert _is_excluded("model.layers.40", exclusions) is False
    assert _is_excluded("model.layers.40.self_attn.q_proj", exclusions) is False
    assert _is_excluded("model.layers.49.mlp.down_proj", exclusions) is False
    assert _is_excluded("lm_head", exclusions) is True
    assert _is_excluded("model.lm_head", exclusions) is True
    assert _is_excluded("mtp.norm", exclusions) is True
    assert _is_excluded("mtp.norm_e", exclusions) is False
    # Glob wildcards match both full paths and dot-anchored suffixes, and forward mapping keeps `*`.
    assert _is_excluded("model.layers.0.self_attn.q_proj", ("*self_attn*",)) is True
    assert _is_excluded("model.layers.0.mlp.gate", ("mlp.gate*",)) is True
    assert _is_excluded("model.layers.0.mlp.gate_proj", ("mlp.gate*",)) is True
    mapped_excl = forward_map_exclusions(
        ["q_proj*"], WeightsMapper(orig_to_new_prefix={"mtp.": "model."})
    )
    assert mapped_excl == ["q_proj*"]
    assert _is_excluded("model.layers.0.self_attn.q_proj_extra", mapped_excl) is True


def test_modelopt_runtime_config_honors_mutated_and_cleared_attributes() -> None:
    """Reassigned quantized_layers / exclude_modules (including empty {}) override full_config."""
    cfg = _OraModelOptGgufRuntimeConfig(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "mtp.layers.0.self_attn.q_proj": {"quant_algo": "Q4_K"},
                    "mtp.fc": {"quant_algo": "Q8_0"},
                },
            },
            "exclude_modules": ["mtp.layers.0.mlp.gate"],
        }
    )
    assert not hasattr(cfg, "ignored_layers")

    # Use stock Qwen4ExpMTP remappers when installed (vLLM 0.36+), else mirror their exact shift.
    try:
        from vllm.models.qwen4_exp.nvidia.mtp import (
            _remap_ignored_layers,
            _remap_quantized_layers,
        )

        cfg.quantized_layers = _remap_quantized_layers(cfg.quantized_layers, 40)
        cfg.exclude_modules = _remap_ignored_layers(cfg.exclude_modules, 40)
    except ImportError:
        cfg.quantized_layers = {
            "mtp.layers.40.self_attn.q_proj": {"quant_algo": "Q4_K"},
            "mtp.fc": {"quant_algo": "Q8_0"},
        }
        cfg.exclude_modules = ["mtp.layers.40.mlp.gate"]

    layer = _DummyLinear()
    m_old = cfg.get_quant_method(layer, "mtp.layers.0.self_attn.q_proj")
    assert isinstance(m_old, UnquantizedLinearMethod)

    m_shifted = cfg.get_quant_method(layer, "mtp.layers.40.self_attn.q_proj")
    assert isinstance(m_shifted, OraLinearMethod)
    assert m_shifted.shard_specs[0][1] == ExactWireGgufSpec("Q4_K")

    m_fc = cfg.get_quant_method(layer, "mtp.fc")
    assert isinstance(m_fc, OraLinearMethod)
    assert m_fc.shard_specs[0][1] == HummingBlockSpec("Q8_0")

    m_excl = cfg.get_quant_method(layer, "mtp.layers.40.mlp.gate")
    assert isinstance(m_excl, UnquantizedLinearMethod)

    # Explicitly clearing quantized_layers to {} must NOT fall back to full_config.
    cfg.quantized_layers = {}
    assert isinstance(cfg.get_quant_method(layer, "mtp.fc"), UnquantizedLinearMethod)
    assert isinstance(
        cfg.get_quant_method(layer, "mtp.layers.0.self_attn.q_proj"), UnquantizedLinearMethod
    )


def test_sequential_vllm_mappers_and_regex_offset_composition() -> None:
    """Multiple apply_vllm_mapper calls compose sequentially (including orig_to_new_regex)."""
    cfg = _OraModelOptGgufRuntimeConfig(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "mtp.layers.0.self_attn.q_proj": {"quant_algo": "IQ2_XS"},
                    "mtp.layers.1.self_attn.q_proj": {"quant_algo": "Q4_K"},
                },
            },
            "exclude_modules": ["mtp.layers.0.mlp.gate"],
        }
    )
    # Step 1: rename mtp. -> model.
    cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"mtp.": "model."}))
    # Step 2: regex shift layers.1 -> layers.41 and layers.0 -> layers.40 (offset=40).
    cfg.apply_vllm_mapper(
        WeightsMapper(
            orig_to_new_regex={
                re.compile(r"^(model\.)layers\.1(?=\.|$)"): r"\g<1>layers.41",
                re.compile(r"^(model\.)layers\.0(?=\.|$)"): r"\g<1>layers.40",
            }
        )
    )
    layer = _DummyLinear()
    m40 = cfg.get_quant_method(layer, "model.layers.40.self_attn.q_proj")
    m41 = cfg.get_quant_method(layer, "model.layers.41.self_attn.q_proj")
    assert isinstance(m40, OraLinearMethod) and m40.shard_specs[0][1] == ExactWireGgufSpec("IQ2_XS")
    assert isinstance(m41, OraLinearMethod) and m41.shard_specs[0][1] == ExactWireGgufSpec("Q4_K")
    assert "model.layers.40.mlp.gate" in cfg.exclude_modules

    # Conflicting collision in forward_map_quantized_layers raises loudly.
    with pytest.raises(ValueError, match="Conflicting quantized_layers mapping"):
        forward_map_quantized_layers(
            {
                "a.proj": {"quant_algo": "Q4_K"},
                "b.proj": {"quant_algo": "Q8_0"},
            },
            WeightsMapper(orig_to_new_prefix={"a.": "x.", "b.": "x."}),
        )

    # Sequential reverse inversion on humming dynamic rules (m2 then m1).
    h_cfg = OraHummingConfig(
        {
            "quant_method": "humming",
            "dynamic": {
                "+:^ckpt\\.layers\\.0\\.self_attn\\.gate_proj$": {
                    "quant_method": "gguf_kquant",
                    "block_format": "Q4_K",
                },
                "-:.*": {},
            },
        }
    )
    h_cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"ckpt.": "model."}))
    h_cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_substr={".gate_proj": ".output_gate_proj"}))
    m_h = h_cfg.get_quant_method(layer, "model.layers.0.self_attn.output_gate_proj")
    assert isinstance(m_h, OraLinearMethod) and m_h.shard_specs[0][1] == ExactWireGgufSpec(
        "Q4_K", source="kquant_sidecar"
    )


def test_packed_modules_mapping_is_isolated_per_config_instance() -> None:
    """Target and draft configs must never share a class-level packed_modules_mapping dict."""
    c_target = OraHummingConfig({"quant_method": "humming"})
    c_draft = OraHummingConfig({"quant_method": "humming"})
    c_target.packed_modules_mapping["qkv_proj"] = ["q_proj", "k_proj", "v_proj"]
    c_draft.packed_modules_mapping["qkv_proj"] = ["wq", "wk", "wv"]
    assert c_target.packed_modules_mapping["qkv_proj"] == ["q_proj", "k_proj", "v_proj"]
    assert c_draft.packed_modules_mapping["qkv_proj"] == ["wq", "wk", "wv"]
    assert c_target.packed_modules_mapping is not c_draft.packed_modules_mapping


def test_ora_config_draft_skips_vision_validation_without_poisoning_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A text-only draft must not fail backbone vision checks or flip _vision_checked=True."""
    vcfg = SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=True,
            hf_config=SimpleNamespace(vision_config={"hidden_size": 1024}),
            multimodal_config=None,
            model="",  # Would raise ValueError if validated on backbone.
            dtype=torch.bfloat16,
        ),
        scheduler_config=None,
    )
    monkeypatch.setattr(qc_mod, "get_current_vllm_config_or_none", lambda: vcfg)
    monkeypatch.setattr(qc_mod, "key_compile_cache", lambda: None)
    monkeypatch.setattr(qc_mod, "maybe_install_sm89_dsa_compat", lambda _vc: False)

    cfg = OraConfig({"quant_method": "ora", "ora_format_version": 1})
    with set_model_tag("eagle_head"):
        m = cfg.get_quant_method(_DummyLinear(), "model.eagle_linear")
        assert isinstance(m, UnquantizedLinearMethod)
        assert cfg._vision_checked is False

    # Now on backbone, validation still runs and raises because model_config.model is empty.
    with pytest.raises(ValueError, match="vision_config"):
        cfg.get_quant_method(_DummyLinear(), "model.layers.0.self_attn.q_proj")


def test_lazy_draft_vocab_placeholder_zero_bytes_and_lazy_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-backbone vocab placeholders allocate 0 bytes upfront, materialize on load, and guard unloaded apply."""
    monkeypatch.setenv("ORA_HOST_EMBEDDING", "1")
    cfg = _OraModelOptGgufRuntimeConfig(
        {
            "quant_method": "modelopt",
            "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {}},
        }
    )

    emb = _DummyEmbed(vocab=1024, hidden=256)
    lmh = _DummyLMHead(vocab=1024, hidden=256)
    with set_model_tag("eagle_head"):
        m_emb = cfg.get_quant_method(emb, "model.embed_tokens")
        m_lmh = cfg.get_quant_method(lmh, "lm_head")
    assert isinstance(m_emb, _LazyDraftVocabMethod)
    assert isinstance(m_lmh, _LazyDraftVocabMethod)

    m_emb.create_weights(emb, 256, [1024], 256, 1024, torch.bfloat16)
    m_lmh.create_weights(lmh, 256, [1024], 256, 1024, torch.bfloat16)
    assert emb.weight.numel() == 0 and emb.weight.shape == (0, 256)
    assert lmh.weight.numel() == 0 and lmh.weight.shape == (0, 256)

    # process_weights_after_loading is a no-op on unloaded placeholder.
    m_emb.process_weights_after_loading(emb)
    m_lmh.process_weights_after_loading(lmh)
    assert emb.weight.numel() == 0

    # Calling embedding() or apply() before load/replacement fails loudly.
    with pytest.raises(RuntimeError, match="unloaded draft placeholder"):
        m_emb.embedding(emb, torch.tensor([0, 1], dtype=torch.long))
    with pytest.raises(RuntimeError, match="unloaded draft placeholder"):
        m_lmh.apply(lmh, torch.zeros((2, 256), dtype=torch.bfloat16))

    # Materializing on first weight_loader call works for owned draft vocab tables.
    src = torch.randn((1024, 256), dtype=torch.bfloat16)
    emb.weight.weight_loader(emb.weight, src)
    assert emb.weight.shape == (1024, 256)
    assert torch.equal(emb.weight.data, src)
    out = m_emb.embedding(emb, torch.tensor([3, 7], dtype=torch.long))
    assert torch.equal(out, src[[3, 7]])

    # Backbone still gets _HostUnquantizedEmbeddingMethod when ORA_HOST_EMBEDDING=1.
    m_bb = cfg.get_quant_method(_DummyEmbed(vocab=1024, hidden=256), "model.embed_tokens")
    assert isinstance(m_bb, _HostUnquantizedEmbeddingMethod)


def test_draft_quantized_gguf_and_exl3_vocab_placeholders() -> None:
    """Quantized GGUF and padded EXL3 vocab methods allocate 0 B on drafts unless actually loaded."""
    with set_model_tag("eagle_head"):
        qm_gguf = OraGGUFEmbeddingMethod(
            {"ggml_type": 8, "ggml_type_name": "Q8_0", "shape": [64, 256]},
            prefix="lm_head",
            track_completeness=True,
        )
        lmh = _DummyLMHead(vocab=64, hidden=256)
        qm_gguf.create_weights(lmh, 256, [64], 256, 64, torch.bfloat16)
        assert lmh.weight.numel() == 0
        # Does not fail completeness on unloaded placeholder.
        qm_gguf.process_weights_after_loading(lmh)
        with pytest.raises(RuntimeError, match="unloaded draft GGUF LM head placeholder"):
            qm_gguf.apply(lmh, torch.zeros((1, 256), dtype=torch.bfloat16))

        # EXL3 padded lm_head placeholder.
        full_cfg = {
            "quant_method": "ora",
            "ora_format_version": 1,
            "lm_head_trellis": {
                "logical_vocab_size": 128,
                "padded_vocab_size": 128,
                "padding_rows": 0,
                "hidden_size": 256,
                "rate": 2,
                "codebook": "mul1",
            },
        }
        trellis = resolve_lm_head_trellis_spec(full_cfg, "lm_head")
        assert trellis is not None
        qm_exl3 = OraExl3LMHeadMethod(trellis, prefix="lm_head")
        lmh2 = _DummyLMHead(vocab=128, hidden=256)
        qm_exl3.create_weights(lmh2, 256, [128], 256, 128, torch.bfloat16)
        assert lmh2.weight.numel() == 0
        qm_exl3.process_weights_after_loading(lmh2)
        assert qm_exl3._processed is False
        with pytest.raises(RuntimeError, match="before weights were processed"):
            qm_exl3.apply(lmh2, torch.zeros((1, 256), dtype=torch.bfloat16))


def test_exl3_native_sequential_mappers_and_draft_placeholders() -> None:
    """OraExl3Config composes sequential mappers and returns lazy placeholders for shared draft vocab."""
    spec = NativeExl3TensorSpec(
        prefix="ckpt.layers.0.self_attn.q_proj",
        k2=4,
        codebook="mul1",
        shape_k=256,
        shape_n=256,
        marker="mul1",
    )
    manifest = NativeExl3Manifest(
        tensors={spec.prefix: spec},
        plain_weights=frozenset(),
        plain_biases=frozenset(),
        plain_bare_keys=frozenset(),
        digest="deadbeef",
    )
    cfg = OraExl3Config(manifest=manifest)
    cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={"ckpt.": "model."}))
    cfg.apply_vllm_mapper(
        WeightsMapper(orig_to_new_regex={re.compile(r"^model\.layers\.0(?=\.|$)"): "model.layers.40"})
    )
    m = cfg.get_quant_method(_DummyLinear(256, 256), "model.layers.40.self_attn.q_proj")
    assert isinstance(m, OraLinearMethod)

    # On non-backbone draft, missing vocab weights return _LazyDraftVocabMethod instead of raising.
    with set_model_tag("eagle_head"):
        assert isinstance(
            cfg.get_quant_method(_DummyEmbed(128, 256), "model.embed_tokens"),
            _LazyDraftVocabMethod,
        )
        assert isinstance(
            cfg.get_quant_method(_DummyLMHead(128, 256), "lm_head"),
            _LazyDraftVocabMethod,
        )


def test_combined_draft_first_moe_vram_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """--moe-vram-gb enforces one combined target+draft cap with draft-first reservation."""
    from vllm import config as vllm_config_mod
    from vllm.config.speculative import SpeculativeConfig

    draft_hf = SimpleNamespace(
        num_hidden_layers=1,
        ffn_layer_types=["moe"],
        n_routed_experts=512,
        moe_latent_size=768,
        moe_intermediate_size=4096,
        hidden_size=3072,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        dsa_fp8_kv_cache=False,
        quantization_config={
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.40.mlp.experts.w1": {"quant_algo": "MXFP4"},
                    "model.layers.40.mlp.experts.w2": {"quant_algo": "MXFP4"},
                },
            },
        },
    )
    draft_mc = SimpleNamespace(
        model="/tmp/mtp-mxfp4",
        hf_config=draft_hf,
        hf_text_config=draft_hf,
        max_model_len=8192,
    )
    target_hf = SimpleNamespace(
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
    )
    target_mc = SimpleNamespace(
        model="/tmp/target-iq2xxs",
        hf_config=target_hf,
        hf_text_config=target_hf,
        max_model_len=8192,
    )

    # Use a real vLLM SpeculativeConfig (unhashable mutable Pydantic dataclass!).
    spec_cfg = SpeculativeConfig.__new__(SpeculativeConfig)
    spec_cfg.method = "mtp"
    spec_cfg.draft_model_config = draft_mc
    spec_cfg.draft_tensor_parallel_size = 1
    spec_cfg.kv_cache_dtype = None
    with pytest.raises(TypeError):
        hash(spec_cfg)

    vcfg = SimpleNamespace(
        model_config=target_mc,
        speculative_config=spec_cfg,
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.90,
            resolved_gpu_memory_utilization=0.90,
            kv_cache_memory_bytes=None,
            cache_dtype="fp8",
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
    )

    draft_wire, draft_extra, draft_stock = estimate_draft_moe_reserve_bytes(vcfg)
    # 2 * 512 * 4096 * 768 * 17 / 32 = 1,711,276,032 B (1.59375 GiB) exact.
    assert draft_wire == 2 * 512 * 4096 * 768 * 17 // 32
    assert draft_extra == 256 * 1024 * 1024
    assert draft_stock == 0

    monkeypatch.setenv("ORA_MOE_VRAM_GB", "13")
    # Build target quant config BEFORE set_current_vllm_config (matching VllmConfig.__post_init__),
    # then enter the worker context and confirm target + draft resolve the EXACT same budget.
    active_vcfg: list[object] = [None]
    monkeypatch.setattr(vllm_config_mod, "get_current_vllm_config_or_none", lambda: active_vcfg[0])
    monkeypatch.setattr(qc_mod, "get_current_vllm_config_or_none", lambda: active_vcfg[0])
    target_qc = _OraModelOptGgufRuntimeConfig(
        {
            "quant_method": "modelopt",
            "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": {}},
        }
    )
    active_vcfg[0] = vcfg
    draft_qc = _OraModelOptGgufRuntimeConfig(draft_hf.quantization_config)

    b_target = target_qc._resolve_moe_vram_budget()
    b_draft = draft_qc._resolve_moe_vram_budget()
    assert b_target is not None and b_target is b_draft

    # Backbone sees at most 13 GiB - 1.59375 GiB = 11.40625 GiB (leaving full 1.59375 GiB for draft).
    big_mem = (90 * 1024**3, 96 * 1024**3)
    dev = torch.device("cpu")
    b_target.begin_consumer("backbone")
    avail_bb = b_target.available_wire_bytes(dev, mem_info=big_mem, process_reserved_bytes=2 * 1024**3)
    cap_bytes = int(13 * 1024**3)
    assert avail_bb == cap_bytes - draft_wire

    # Fixed-budget physical headroom clamp must also hold out draft_wire_hold so target cannot
    # starve the draft of live physical VRAM.
    tight_mem = (10 * 1024**3, 24 * 1024**3)
    avail_tight = b_target.available_wire_bytes(
        dev, mem_info=tight_mem, process_reserved_bytes=14 * 1024**3
    )
    assert avail_tight <= 10 * 1024**3 - draft_wire - draft_extra

    # Simulate target exhausting its 11.40625 GiB share and hitting boundary overflow to UVA.
    b_target.record_layer(
        num_experts=512,
        n_gpu=512,
        gpu_wire_bytes=avail_bb,
        uva_wire_bytes=0,
    )
    b_target.record_layer(
        num_experts=512,
        n_gpu=0,
        gpu_wire_bytes=0,
        uva_wire_bytes=500 * 1024**2,
    )
    assert b_target._boundary_closed is True

    # Transition to draft resets boundary and makes the exact reserved 1.59375 GiB available!
    b_draft.begin_consumer("draft")
    assert b_draft._boundary_closed is False
    avail_draft = b_draft.available_wire_bytes(
        dev, mem_info=big_mem, process_reserved_bytes=14 * 1024**3
    )
    assert avail_draft == draft_wire
    b_draft.record_layer(
        num_experts=512,
        n_gpu=512,
        gpu_wire_bytes=draft_wire,
        uva_wire_bytes=0,
    )
    assert b_draft.gpu_wire_bytes_placed == cap_bytes
    assert b_draft.backbone_gpu_wire_bytes == cap_bytes - draft_wire
    assert b_draft.draft_gpu_wire_bytes == draft_wire

    # EXL3 draft reserve uses Exl3CheckpointSpec (no .bpw AttributeError).
    exl3_hf = SimpleNamespace(
        num_hidden_layers=1,
        ffn_layer_types=["moe"],
        n_routed_experts=8,
        hidden_size=256,
        moe_intermediate_size=256,
        quantization_config={
            "quant_method": "ora",
            "use_qtip_trellis": True,
            "b_dtype": "int2",
            "qtip_codebook": "mul1",
        },
    )
    exl3_vcfg = SimpleNamespace(
        model_config=target_mc,
        speculative_config=SimpleNamespace(
            method="mtp",
            draft_model_config=SimpleNamespace(
                model="/tmp/exl3-mtp", hf_config=exl3_hf, hf_text_config=exl3_hf
            ),
            draft_tensor_parallel_size=1,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    exl3_wire, exl3_extra, exl3_stock = estimate_draft_moe_reserve_bytes(exl3_vcfg)
    assert exl3_wire > 0 and exl3_extra > 0 and exl3_stock == 0

    # Embedded DeepSeek-style draft (draft.model == target.model, num_hidden_layers=61,
    # num_nextn_predict_layers=1) must count ONLY 1 MTP layer, never 61 backbone layers!
    ds_qcfg = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.experts.gate_proj": {"quant_algo": "IQ2_XXS"},
                "model.layers.0.mlp.experts.down_proj": {"quant_algo": "IQ2_XXS"},
                "model.layers.61.mlp.experts.gate_proj": {"quant_algo": "Q4_K"},
                "model.layers.61.mlp.experts.down_proj": {"quant_algo": "Q4_K"},
                "model.layers.61.mlp.shared_experts.gate_proj": {"quant_algo": "Q8_0"},
            },
        },
    }
    ds_hf = SimpleNamespace(
        num_hidden_layers=61,
        num_nextn_predict_layers=1,
        n_routed_experts=16,
        hidden_size=256,
        moe_intermediate_size=256,
        quantization_config=ds_qcfg,
    )
    ds_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model="/tmp/ds", hf_config=ds_hf, hf_text_config=ds_hf),
        speculative_config=SimpleNamespace(
            method="mtp",
            draft_model_config=SimpleNamespace(model="/tmp/ds", hf_config=ds_hf, hf_text_config=ds_hf),
            draft_tensor_parallel_size=1,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    ds_wire, _, _ = estimate_draft_moe_reserve_bytes(ds_vcfg)
    assert 0 < ds_wire < 4 * 1024 * 1024

    # N-gram / aliased draft_mc is target_mc -> 0 reserve.
    ngram_vcfg = SimpleNamespace(
        model_config=target_mc,
        speculative_config=SimpleNamespace(method="ngram", draft_model_config=target_mc),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    assert estimate_draft_moe_reserve_bytes(ngram_vcfg) == (0, 0, 0)

    # A brand new engine gets an independent budget; old engine entry is GC'd via weakref.finalize.
    from ora_vllm.plugin.moe import budget as budget_mod

    spec_key = id(spec_cfg)
    assert spec_key in budget_mod._ENGINE_BUDGETS

    spec_cfg_2 = SpeculativeConfig.__new__(SpeculativeConfig)
    spec_cfg_2.method = "mtp"
    spec_cfg_2.draft_model_config = draft_mc
    spec_cfg_2.draft_tensor_parallel_size = 1
    spec_cfg_2.kv_cache_dtype = None
    vcfg_2 = SimpleNamespace(**{**vcfg.__dict__, "speculative_config": spec_cfg_2})
    active_vcfg[0] = vcfg_2
    b_new = MoeVramBudget.for_current_engine()
    assert b_new is not None and b_new is not b_target
    assert b_new.gpu_wire_bytes_placed == 0

    del vcfg, spec_cfg, b_target, b_draft
    gc.collect()
    assert spec_key not in budget_mod._ENGINE_BUDGETS


def test_lazy_draft_vocab_passthrough_non_streaming_tp_and_owned_head_sharing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy vocab skips vendor ModelOpt & dummy loaders, disables TP fused bypass, and protects owned heads."""
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from ora_vllm.plugin import embedding as emb_mod

    # 1. _LazyDraftVocabMethod is NOT an UnquantizedEmbeddingMethod -> TP>1 CUDA cannot bypass guard.
    assert not issubclass(_LazyDraftVocabMethod, UnquantizedEmbeddingMethod)

    # 2. Pure vendor ModelOpt FP8 speculative deployment -> _should_use_lazy_draft_vocab() is False!
    vendor_vcfg = SimpleNamespace(
        quant_config=SimpleNamespace(),
        load_config=SimpleNamespace(load_format="auto"),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"})
        ),
        speculative_config=SimpleNamespace(
            draft_load_config=None,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(quantization_config={"quant_method": "fp8"})
            ),
        ),
    )
    monkeypatch.setattr(emb_mod, "get_current_vllm_config_or_none", lambda: vendor_vcfg)
    with set_model_tag("eagle_head"):
        assert emb_mod._should_use_lazy_draft_vocab() is False

    # 3. Ora deployment with non-streaming load_format='dummy' -> False!
    ora_qc = OraHummingConfig({"quant_method": "humming"})
    dummy_vcfg = SimpleNamespace(
        quant_config=ora_qc,
        load_config=SimpleNamespace(load_format="dummy"),
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        speculative_config=SimpleNamespace(
            draft_load_config=None,
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        ),
    )
    monkeypatch.setattr(emb_mod, "get_current_vllm_config_or_none", lambda: dummy_vcfg)
    with set_model_tag("eagle_head"):
        assert emb_mod._should_use_lazy_draft_vocab() is False

    # 4. Ora deployment with streaming load_format='auto' -> True on eagle_head, False on backbone!
    dummy_vcfg.load_config.load_format = "auto"
    with set_model_tag("eagle_head"):
        assert emb_mod._should_use_lazy_draft_vocab() is True
    assert emb_mod._should_use_lazy_draft_vocab() is False

    # 5. Real OraLinearMethod-backed ParallelLMHead (native EXL3 path) protects owned draft heads
    # against stock eagle _should_share (torch.equal on 0-element probes).
    from ora_vllm.plugin.linear import OraLinearMethod
    from ora_vllm.plugin.recipe import ExactWireGgufSpec

    class _MockLMHead(ParallelLMHead):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.tp_size = 1
            self.tp_rank = 0

    target_lmh = _MockLMHead()
    draft_lmh = _MockLMHead()
    t_meth = OraLinearMethod([("lm_head", ExactWireGgufSpec("Q6_K"))], prefix="lm_head")
    d_meth = OraLinearMethod([("lm_head", ExactWireGgufSpec("Q6_K"))], prefix="lm_head")
    t_meth.create_weights(
        target_lmh,
        input_size_per_partition=256,
        output_partition_sizes=[128],
        input_size=256,
        output_size=128,
        params_dtype=torch.bfloat16,
    )
    with set_model_tag("eagle_head"):
        d_meth.create_weights(
            draft_lmh,
            input_size_per_partition=256,
            output_partition_sizes=[128],
            input_size=256,
            output_size=128,
            params_dtype=torch.bfloat16,
        )
    # Remove real uint8 block weights to simulate post-pack empty probe shape on both heads.
    target_lmh.weight = torch.nn.Parameter(torch.empty((0,), dtype=torch.bfloat16), requires_grad=False)
    assert d_meth._is_draft_lm_head is True
    # Also verify non-weight multi-segment probe path directly (e.g. EXL3 / kquant sidecar).
    target_probe = _MockLMHead()
    draft_probe = _MockLMHead()
    from ora_vllm.kernels.formats.schemas import Exl3CheckpointSpec
    from ora_vllm.plugin.recipe import ExactWireExl3Spec

    exl3_cfg = Exl3CheckpointSpec.from_config_dict(
        {"use_qtip_trellis": True, "b_dtype": "int2", "qtip_codebook": "mul1"}
    )
    assert exl3_cfg is not None
    exl3_sp = ExactWireExl3Spec(
        Exl3CheckpointSpec(
            b_dtype=exl3_cfg.b_dtype, qtip_codebook="mul1", storage_layout="native_trellis"
        )
    )
    t_exl = OraLinearMethod([("lm_head", exl3_sp)], prefix="lm_head")
    d_exl = OraLinearMethod([("lm_head", exl3_sp)], prefix="lm_head")
    t_exl.create_weights(target_probe, 256, [128], 256, 128, torch.bfloat16)
    with set_model_tag("eagle_head"):
        d_exl.create_weights(draft_probe, 256, [128], 256, 128, torch.bfloat16)
    for mod in (target_probe, draft_probe):
        mod.weight.data.zero_()
        mod.qtip_su.data.fill_(1.0)
        mod.qtip_sv.data.fill_(1.0)
        if hasattr(mod, "weight_scale"):
            mod.weight_scale.data.fill_(1.0)
    from ora_vllm.plugin import linear as linear_mod

    monkeypatch.setattr(linear_mod, "get_stream_k_locks_numel", lambda *a, **kw: 1)
    t_exl.process_weights_after_loading(target_probe)
    d_exl.process_weights_after_loading(draft_probe)
    assert tuple(target_probe.weight.shape) == (0,)
    assert tuple(draft_probe.weight.shape) == (0, 1)
    try:
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import _should_share
    except ImportError:
        return
    eagle = SimpleNamespace(has_own_lm_head=True)
    assert _should_share(eagle, "has_own_lm_head", draft_probe, target_probe) is False


def test_draft_budget_shared_under_replaced_model_config_and_gc_reentry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drafts replacing vcfg.model_config with draft_mc share one budget; GC during reserve never deadlocks."""
    import gc

    from vllm.config.speculative import SpeculativeConfig

    from ora_vllm.plugin import quant_config as qc_mod
    from ora_vllm.plugin.moe import budget as budget_mod

    monkeypatch.setenv("ORA_MOE_VRAM_GB", "13")
    target_hf = SimpleNamespace(num_hidden_layers=61, hidden_size=4096, num_key_value_heads=8, head_dim=128)
    draft_hf = SimpleNamespace(
        num_hidden_layers=61,
        num_nextn_predict_layers=1,
        n_routed_experts=4,
        hidden_size=256,
        moe_intermediate_size=256,
        num_key_value_heads=8,
        head_dim=128,
        quantization_config={
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.61.mlp.experts.0.gate_proj": {"quant_algo": "MXFP4"},
                    "model.layers.61.mlp.experts.0.up_proj": {"quant_algo": "MXFP4"},
                    "model.layers.61.mlp.experts.0.down_proj": {"quant_algo": "MXFP4"},
                },
            },
        },
    )
    target_mc = SimpleNamespace(model="/tmp/deepseek", max_model_len=4096, hf_config=target_hf, hf_text_config=target_hf)
    draft_mc = SimpleNamespace(model="/tmp/deepseek", max_model_len=4096, hf_config=draft_hf, hf_text_config=draft_hf)
    spec_cfg = SpeculativeConfig.__new__(SpeculativeConfig)
    spec_cfg.method = "mtp"
    spec_cfg.target_model_config = target_mc
    spec_cfg.draft_model_config = draft_mc
    spec_cfg.draft_tensor_parallel_size = 1
    spec_cfg.kv_cache_dtype = None

    cc = SimpleNamespace(cache_dtype="auto", gpu_memory_utilization=0.90, kv_cache_memory_bytes=None)
    pc = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1)
    vcfg_target = SimpleNamespace(
        model_config=target_mc, speculative_config=spec_cfg, cache_config=cc, parallel_config=pc
    )
    # Qwen4ExpMTP / StandaloneAR replace vcfg.model_config with draft_model_config during draft init!
    vcfg_draft_replaced = SimpleNamespace(
        model_config=draft_mc, speculative_config=spec_cfg, cache_config=cc, parallel_config=pc
    )
    active = [vcfg_target]
    monkeypatch.setattr(qc_mod, "get_current_vllm_config_or_none", lambda: active[0])
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: active[0])

    # Create and drop an earlier engine config so GC runs _drop_engine_budget while estimating next reserve.
    old_spec = SpeculativeConfig.__new__(SpeculativeConfig)
    old_spec.method = "mtp"
    old_spec.target_model_config = target_mc
    old_spec.draft_model_config = draft_mc
    old_spec.draft_tensor_parallel_size = 1
    old_spec.kv_cache_dtype = None
    active[0] = SimpleNamespace(
        model_config=target_mc, speculative_config=old_spec, cache_config=cc, parallel_config=pc
    )
    old_b = budget_mod.MoeVramBudget.for_current_engine()
    assert old_b is not None
    del old_spec, old_b

    orig_est = budget_mod.estimate_draft_moe_reserve_bytes

    def _est_with_gc(vc, **kw):
        gc.collect()
        return orig_est(vc, **kw)

    monkeypatch.setattr(budget_mod, "estimate_draft_moe_reserve_bytes", _est_with_gc)
    active[0] = vcfg_target
    t_cfg = OraHummingConfig({"quant_method": "humming"})
    d_cfg = OraHummingConfig({"quant_method": "humming"})
    b_t = t_cfg._resolve_moe_vram_budget()
    active[0] = vcfg_draft_replaced
    b_d = d_cfg._resolve_moe_vram_budget()
    assert b_t is not None and b_t is b_d

    # Embedded DeepSeek 61-layer + 1-MTP KV estimate must count 62 layers, NOT 122 (even with trailing slash)!
    _, _, one_seq_kv = b_t._resolve_vllm_memory_config()
    per_layer_kv = 4096 * 2 * 8 * 128 * 2
    assert one_seq_kv == 62 * per_layer_kv
    draft_mc.model = "/tmp/deepseek/"
    _, _, one_seq_kv_slash = b_t._resolve_vllm_memory_config()
    assert one_seq_kv_slash == 62 * per_layer_kv
    draft_mc.model = "/tmp/deepseek"

    # Recomputing budget for an already-registered engine without target_model_config under
    # draft-replaced model_config must still reserve draft MoE bytes (not return 0).
    legacy_spec = SpeculativeConfig.__new__(SpeculativeConfig)
    legacy_spec.method = "mtp"
    legacy_spec.draft_model_config = draft_mc
    legacy_spec.draft_tensor_parallel_size = 1
    legacy_spec.kv_cache_dtype = None
    active[0] = SimpleNamespace(
        model_config=target_mc, speculative_config=legacy_spec, cache_config=cc, parallel_config=pc
    )
    b_leg_13 = budget_mod.MoeVramBudget.for_current_engine()
    assert b_leg_13 is not None and b_leg_13._draft_wire_reserve_bytes > 0
    monkeypatch.setenv("ORA_MOE_VRAM_GB", "auto")
    active[0] = SimpleNamespace(
        model_config=draft_mc, speculative_config=legacy_spec, cache_config=cc, parallel_config=pc
    )
    b_leg_auto = budget_mod.MoeVramBudget.for_current_engine()
    assert (
        b_leg_auto is not None
        and b_leg_auto is not b_leg_13
        and b_leg_auto.spec == "auto"
        and b_leg_auto._draft_wire_reserve_bytes == b_leg_13._draft_wire_reserve_bytes
    )


def test_standalone_ar_draft_prefix_qwen4_model_mtp_and_regex_shift_and_bucket_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover StandaloneAR draft_model., Qwen4Exp model.mtp. normalization, regex shift, bucket reserve, sharded_state."""
    from ora_vllm.plugin import embedding as emb_mod
    from ora_vllm.plugin.embedding import OraGGUFEmbeddingMethod
    from ora_vllm.plugin.moe.draft_reserve import estimate_draft_moe_reserve_bytes
    from ora_vllm.plugin.recipe import _is_excluded, prefix_variants

    # 1. StandaloneAR passes prefix="draft_model" -> must match checkpoint model.layers.0.*.
    assert "model.layers.0.self_attn.o_proj" in prefix_variants("draft_model.model.layers.0.self_attn.o_proj")

    # 2. Qwen4Exp checkpoint with model.mtp.layers.0.* normalizes to mtp.layers.0.* so stock
    # _remap_quantized_layers shifts it to mtp.layers.40.*.
    q4_cfg = OraHummingConfig.from_config(
        {
            "quant_method": "modelopt",
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {"model.mtp.layers.0.mlp.gate_proj": {"quant_algo": "IQ2_XS"}},
            },
        }
    )
    assert "mtp.layers.0.mlp.gate_proj" in q4_cfg.quantized_layers
    shifted = {
        (k.replace("mtp.layers.0.", "mtp.layers.40.") if k.startswith("mtp.") else k): v
        for k, v in q4_cfg.quantized_layers.items()
    }
    assert "mtp.layers.40.mlp.gate_proj" in shifted

    # 3. Anchored regex exclusion matches across orig_to_new_regex shift.
    rx_mapper = WeightsMapper(orig_to_new_regex={r"^mtp\.layers\.0\.": "model.layers.40."})
    assert _is_excluded("model.layers.40.mlp.gate", [r"re:^mtp\.layers\.0\."], rx_mapper) is True
    assert _is_excluded("model.layers.41.mlp.gate", [r"re:^mtp\.layers\.0\."], rx_mapper) is False

    # 4. Bucketed moe_expert_formats reserve uses plan_buckets (gate_proj/up_proj/down_proj lists).
    bucket_hf = SimpleNamespace(
        num_hidden_layers=1,
        n_routed_experts=4,
        hidden_size=256,
        moe_intermediate_size=256,
        quantization_config={
            "quant_method": "humming",
            "moe_expert_formats": {
                "model.layers.0.mlp.experts": {
                    "formats": {"mxfp4": {"quant_algo": "MXFP4"}, "q4k": {"quant_algo": "Q4_K"}},
                    "gate_proj": ["mxfp4", "mxfp4", "q4k", "q4k"],
                    "up_proj": ["mxfp4", "mxfp4", "q4k", "q4k"],
                    "down_proj": ["mxfp4", "q4k", "q4k", "q4k"],
                }
            },
        },
    )
    bvcfg = SimpleNamespace(
        model_config=SimpleNamespace(model="/t"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=SimpleNamespace(model="/t"),
            draft_model_config=SimpleNamespace(model="/d", hf_config=bucket_hf, hf_text_config=bucket_hf),
            draft_tensor_parallel_size=1,
        ),
    )
    bw, be, bs = estimate_draft_moe_reserve_bytes(bvcfg)
    assert bw > 0 and be >= 256 * 1024 * 1024 and bs == 0

    # 5. Non-streaming load_format="sharded_state" must NOT allocate 0-row quantized draft vocab placeholders!
    ss_vcfg = SimpleNamespace(
        quant_config=OraHummingConfig({"quant_method": "humming"}),
        load_config=SimpleNamespace(load_format="sharded_state"),
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        speculative_config=SimpleNamespace(
            draft_load_config=SimpleNamespace(load_format="sharded_state"),
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        ),
    )
    monkeypatch.setattr(emb_mod, "get_current_vllm_config_or_none", lambda: ss_vcfg)
    with set_model_tag("eagle_head"):
        m = OraGGUFEmbeddingMethod(
            {"ggml_type": 8, "ggml_type_name": "Q8_0", "shape": [64, 256]},
            prefix="model.embed_tokens",
        )
        assert m._lazy_draft_placeholder is False
        layer = torch.nn.Module()
        layer.org_vocab_size = 64
        m.create_weights(layer, 256, [64], 256, 64, torch.bfloat16)
        assert tuple(layer.weight.shape) == (64, (256 // 32) * 34)


def _add_native_exl3_tensor(
    dst: dict[str, torch.Tensor], pfx: str, k: int, n: int, k2: int, marker: str
) -> None:
    from ora_vllm.plugin.exl3_native import EXL3_MARKER_VALUES

    val = EXL3_MARKER_VALUES[marker]
    i32 = val - (1 << 32) if val >= (1 << 31) else val
    dst[f"{pfx}.trellis"] = torch.zeros((k // 16, n // 16, 8 * k2), dtype=torch.int16)
    dst[f"{pfx}.suh"] = torch.ones((k,), dtype=torch.float16)
    dst[f"{pfx}.svh"] = torch.ones((n,), dtype=torch.float16)
    dst[f"{pfx}.{marker}"] = torch.tensor(i32, dtype=torch.int32)


def test_native_exl3_draft_moe_reserve_standalone_and_tp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone gated SiLU (TP=1/TP=2, non-square H=512, I=1024) and clamped_relu2 EXL3 draft reserves."""
    from safetensors.torch import save_file
    from vllm.config.speculative import SpeculativeConfig

    from ora_vllm.plugin.exl3_native import NativeExl3Manifest
    from ora_vllm.plugin.moe import budget as budget_mod
    from ora_vllm.plugin.moe.workspace import _moe_sublayer_wire_and_meta_bytes

    # 1. Mixed-rate gated SiLU with H=512, I=1024 (so TP=2 keeps local K/N >= CHUNK_K=256).
    gated_dir = tmp_path / "exl3_gated_draft"
    gated_dir.mkdir()
    gated_tensors: dict[str, torch.Tensor] = {}
    # Expert 0: K2 (k2=4) gate/up, K3 (k2=6) down. Expert 1: K2.5 (k2=5) gate/up, K2 (k2=4) down.
    for e_idx, (k2_gu, mk_gu, k2_dn, mk_dn) in ((0, (4, "mul1", 6, "mcg")), (1, (5, "mul1", 4, "mul1"))):
        _add_native_exl3_tensor(gated_tensors, f"model.layers.0.mlp.experts.{e_idx}.gate_proj", 512, 1024, k2_gu, mk_gu)
        _add_native_exl3_tensor(gated_tensors, f"model.layers.0.mlp.experts.{e_idx}.up_proj", 512, 1024, k2_gu, mk_gu)
        _add_native_exl3_tensor(gated_tensors, f"model.layers.0.mlp.experts.{e_idx}.down_proj", 1024, 512, k2_dn, mk_dn)
    save_file(gated_tensors, str(gated_dir / "model.safetensors"))

    # Independent literal wire byte calculation: sum(H * I * k2 / 16) across all 6 projections.
    # Expert 0: 512*1024*(4+4+6)/16 = 458,752 B; Expert 1: 512*1024*(5+5+4)/16 = 458,752 B -> 917,504 B.
    expected_tp1_wire = 917_504
    target_hf = SimpleNamespace(num_hidden_layers=2, hidden_size=512)
    target_mc = SimpleNamespace(model="/tmp/target", hf_config=target_hf, hf_text_config=target_hf)
    # Also exercise GLM/MiniMax-style config (num_hidden_layers=0, num_local_experts).
    draft_hf = SimpleNamespace(
        num_hidden_layers=0,
        num_local_experts=2,
        hidden_size=512,
        moe_intermediate_size=1024,
        quantization_config={"quant_method": "exl3"},
    )
    draft_mc = SimpleNamespace(model=str(gated_dir), hf_config=draft_hf, hf_text_config=draft_hf)
    manifest_gated = NativeExl3Manifest.from_model(str(gated_dir))

    wires: dict[int, int] = {}
    for tp in (1, 2):
        vcfg = SimpleNamespace(
            model_config=target_mc,
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
            speculative_config=SimpleNamespace(
                method="mtp",
                target_model_config=target_mc,
                draft_model_config=draft_mc,
                draft_tensor_parallel_size=tp,
            ),
        )
        got_w, got_e, got_s = estimate_draft_moe_reserve_bytes(vcfg)
        wires[tp] = got_w
        exp_m = sum(
            _moe_sublayer_wire_and_meta_bytes(
                "exl3",
                entry.to_checkpoint_spec(),
                512 if pfx.endswith(".down_proj") else 1024 // tp,
                1024 // tp if pfx.endswith(".down_proj") else 512,
                1,
                is_bucketed=True,
            )[1]
            for pfx, entry in manifest_gated.tensors.items()
        )
        assert got_w == expected_tp1_wire // tp
        assert got_e == 256 * 1024 * 1024 + exp_m
        assert got_s == 0
    assert wires[2] == wires[1] // 2

    # MoeVramBudget.for_current_engine() populates _draft_wire_reserve_bytes from the manifest.
    monkeypatch.setenv("ORA_MOE_VRAM_GB", "13")
    spec_cfg = SpeculativeConfig.__new__(SpeculativeConfig)
    spec_cfg.method = "mtp"
    spec_cfg.target_model_config = target_mc
    spec_cfg.draft_model_config = draft_mc
    spec_cfg.draft_tensor_parallel_size = 1
    spec_cfg.kv_cache_dtype = None
    live_vcfg = SimpleNamespace(
        model_config=target_mc,
        speculative_config=spec_cfg,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: live_vcfg)
    b_exl3 = budget_mod.MoeVramBudget.for_current_engine()
    assert b_exl3 is not None and b_exl3._draft_wire_reserve_bytes == expected_tp1_wire

    # 2. Non-gated clamped_relu2 ('w1'/'w2' -> is_bucketed=False).
    relu2_dir = tmp_path / "exl3_relu2_draft"
    relu2_dir.mkdir()
    relu2_tensors: dict[str, torch.Tensor] = {}
    for e_idx in (0, 1):
        _add_native_exl3_tensor(relu2_tensors, f"model.layers.0.mlp.experts.{e_idx}.w1", 512, 512, 4, "mul1")
        _add_native_exl3_tensor(relu2_tensors, f"model.layers.0.mlp.experts.{e_idx}.w2", 512, 512, 4, "mul1")
    save_file(relu2_tensors, str(relu2_dir / "model.safetensors"))
    r2_hf = SimpleNamespace(
        num_hidden_layers=1,
        moe_num_experts=2,
        hidden_size=512,
        moe_latent_size=512,
        moe_intermediate_size=512,
        quantization_config={"quant_method": "exl3"},
    )
    r2_vcfg = SimpleNamespace(
        model_config=target_mc,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=target_mc,
            draft_model_config=SimpleNamespace(model=str(relu2_dir), hf_config=r2_hf, hf_text_config=r2_hf),
            draft_tensor_parallel_size=1,
        ),
    )
    r2_w, r2_e, r2_s = estimate_draft_moe_reserve_bytes(r2_vcfg)
    assert r2_w == 4 * (512 * 512 * 4 // 16)
    assert r2_e == 256 * 1024 * 1024 + 4 * ((512 + 512) * 2)
    assert r2_s == 0


def test_native_exl3_draft_moe_reserve_embedded_paths_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Embedded MTP filters backbone layers across path spellings/separate full checkpoints; probe logs & forwards."""
    import logging

    from safetensors.torch import save_file

    from ora_vllm.plugin.exl3_native import NativeExl3Manifest
    from ora_vllm.plugin.moe.draft_reserve import _is_draft_layer_key

    # Numeric layer indices never match as draft keys when target_num_layers == 0; mtp.* always matches.
    assert _is_draft_layer_key("model.layers.0.mlp.experts.0.w1", target_num_layers=0) is False
    assert _is_draft_layer_key("mtp.layers.0.mlp.experts.0.w1", target_num_layers=0) is True

    # Embedded checkpoint with backbone layers 0..1 (K2) and MTP layer 2 (K3).
    emb_dir = tmp_path / "exl3_embedded_mtp"
    emb_dir.mkdir()
    emb_tensors: dict[str, torch.Tensor] = {}
    for lyr in (0, 1, 2):
        k2_l = 4 if lyr < 2 else 6
        for e_idx in (0, 1):
            _add_native_exl3_tensor(emb_tensors, f"model.layers.{lyr}.mlp.experts.{e_idx}.gate_proj", 512, 512, k2_l, "mul1")
            _add_native_exl3_tensor(emb_tensors, f"model.layers.{lyr}.mlp.experts.{e_idx}.up_proj", 512, 512, k2_l, "mul1")
            _add_native_exl3_tensor(emb_tensors, f"model.layers.{lyr}.mlp.experts.{e_idx}.down_proj", 512, 512, k2_l, "mul1")
    save_file(emb_tensors, str(emb_dir / "model.safetensors"))

    symlink_dir = tmp_path / "exl3_embedded_link"
    symlink_dir.symlink_to(emb_dir)
    expected_layer2_wire = 6 * (512 * 512 * 6 // 16)
    emb_hf = SimpleNamespace(
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        n_routed_experts=2,
        hidden_size=512,
        moe_intermediate_size=512,
        quantization_config={"quant_method": "exl3"},
    )
    # 1. Exact path, trailing slash, symlink, AND separate target path with full-checkpoint MTP draft.
    for target_ref, draft_ref in (
        (str(emb_dir), str(emb_dir)),
        (str(emb_dir), f"{emb_dir}/"),
        (str(emb_dir), str(symlink_dir)),
        ("/tmp/different_target_ckpt", str(emb_dir)),
    ):
        t_mc = SimpleNamespace(model=target_ref, hf_config=emb_hf, hf_text_config=emb_hf)
        d_mc = SimpleNamespace(model=draft_ref, hf_config=emb_hf, hf_text_config=emb_hf)
        vcfg = SimpleNamespace(
            model_config=t_mc,
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            speculative_config=SimpleNamespace(
                method="mtp",
                target_model_config=t_mc,
                draft_model_config=d_mc,
                draft_tensor_parallel_size=1,
            ),
        )
        got_w, _got_e, got_s = estimate_draft_moe_reserve_bytes(vcfg)
        assert got_w == expected_layer2_wire and got_s == 0

    # 2. Separate full checkpoint with MoE backbone (layers 0..1) + dense/attention-only MTP (layer 2) -> (0, 0, 0).
    dense_mtp_dir = tmp_path / "exl3_dense_mtp_full"
    dense_mtp_dir.mkdir()
    dense_mtp_tensors: dict[str, torch.Tensor] = {}
    for lyr in (0, 1):
        for e_idx in (0, 1):
            _add_native_exl3_tensor(dense_mtp_tensors, f"model.layers.{lyr}.mlp.experts.{e_idx}.gate_proj", 512, 512, 4, "mul1")
            _add_native_exl3_tensor(dense_mtp_tensors, f"model.layers.{lyr}.mlp.experts.{e_idx}.up_proj", 512, 512, 4, "mul1")
            _add_native_exl3_tensor(dense_mtp_tensors, f"model.layers.{lyr}.mlp.experts.{e_idx}.down_proj", 512, 512, 4, "mul1")
    _add_native_exl3_tensor(dense_mtp_tensors, "model.layers.2.self_attn.q_proj", 512, 512, 4, "mul1")
    save_file(dense_mtp_tensors, str(dense_mtp_dir / "model.safetensors"))
    dm_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model="/tmp/other_target", hf_config=emb_hf, hf_text_config=emb_hf),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=SimpleNamespace(model="/tmp/other_target", hf_config=emb_hf, hf_text_config=emb_hf),
            draft_model_config=SimpleNamespace(model=str(dense_mtp_dir), hf_config=emb_hf, hf_text_config=emb_hf),
            draft_tensor_parallel_size=1,
        ),
    )
    assert estimate_draft_moe_reserve_bytes(dm_vcfg) == (0, 0, 0)

    # 3. Embedded checkpoint with only backbone experts (no layer-2 keys): _same_model_ref must still return (0, 0, 0)
    # under trailing slash and symlink spellings, and dense drafts with list-valued intermediate_size must not crash.
    bb_only_dir = tmp_path / "exl3_bb_only"
    bb_only_dir.mkdir()
    bb_only_tensors = {k: v for k, v in dense_mtp_tensors.items() if not k.startswith("model.layers.2.")}
    save_file(bb_only_tensors, str(bb_only_dir / "model.safetensors"))
    bb_link = tmp_path / "exl3_bb_only_link"
    bb_link.symlink_to(bb_only_dir)
    for d_ref in (f"{bb_only_dir}/", str(bb_link)):
        t_bb = SimpleNamespace(model=str(bb_only_dir), hf_config=emb_hf, hf_text_config=emb_hf)
        d_bb = SimpleNamespace(model=d_ref, hf_config=emb_hf, hf_text_config=emb_hf)
        bb_vcfg = SimpleNamespace(
            model_config=t_bb,
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            speculative_config=SimpleNamespace(
                method="mtp",
                target_model_config=t_bb,
                draft_model_config=d_bb,
                draft_tensor_parallel_size=1,
            ),
        )
        assert estimate_draft_moe_reserve_bytes(bb_vcfg) == (0, 0, 0)

    list_inter_hf = SimpleNamespace(num_hidden_layers=4, hidden_size=512, intermediate_size=[1024, 2048])
    list_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model="/tmp/t", hf_config=emb_hf, hf_text_config=emb_hf),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="draft_model",
            target_model_config=SimpleNamespace(model="/tmp/t", hf_config=emb_hf, hf_text_config=emb_hf),
            draft_model_config=SimpleNamespace(model="/tmp/gemma3n_draft", hf_config=list_inter_hf, hf_text_config=list_inter_hf),
            draft_tensor_parallel_size=1,
        ),
    )
    assert estimate_draft_moe_reserve_bytes(list_vcfg) == (0, 0, 0)

    # 4. revision & draft_load_config.load_format forwarding + WARNING on probe failure.
    seen_calls: list[tuple[str, str | None, str | None]] = []

    def _failing_from_model(model_name: str, *, revision=None, load_format=None):
        seen_calls.append((model_name, revision, load_format))
        raise ValueError("corrupt shard header")

    monkeypatch.setattr(NativeExl3Manifest, "from_model", classmethod(lambda cls, *a, **kw: _failing_from_model(*a, **kw)))
    fwd_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model="/tmp/t", hf_config=emb_hf, hf_text_config=emb_hf),
        load_config=SimpleNamespace(load_format="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=SimpleNamespace(model="/tmp/t", hf_config=emb_hf, hf_text_config=emb_hf),
            draft_model_config=SimpleNamespace(
                model=str(emb_dir), revision="rev-42", hf_config=emb_hf, hf_text_config=emb_hf
            ),
            draft_load_config=SimpleNamespace(load_format="mistral"),
            draft_tensor_parallel_size=1,
        ),
    )
    with caplog.at_level(logging.WARNING, logger="vllm.ora_vllm.uva"):
        assert estimate_draft_moe_reserve_bytes(fwd_vcfg) == (0, 0, 0)
    assert seen_calls == [(str(emb_dir), "rev-42", "mistral")]
    assert "corrupt shard header" in caplog.text


@pytest.mark.parametrize(
    ("layout", "proj_mult", "tp", "expert_attr"),
    [
        ("gated_split", 3, 1, "n_routed_experts"),
        ("gated_split", 3, 2, "num_local_experts"),
        ("gated_bare", 3, 1, "moe_num_experts"),
        ("relu2_w1w2", 2, 1, "num_experts"),
        ("nemotron_updown", 2, 1, "n_routed_experts"),
    ],
)
def test_native_exl3_draft_moe_reserve_plain_bf16_mtp_layouts(
    tmp_path: Path, layout: str, proj_mult: int, tp: int, expert_attr: str
) -> None:
    """Embedded BF16 MTP MoE layers inside a native EXL3 checkpoint reserve exact stock_resident bytes."""
    from safetensors.torch import save_file

    ckpt = tmp_path / f"exl3_plain_{layout}_tp{tp}"
    ckpt.mkdir()
    tensors: dict[str, torch.Tensor] = {}
    for e_idx in (0, 1):
        _add_native_exl3_tensor(tensors, f"model.layers.0.mlp.experts.{e_idx}.gate_proj", 512, 512, 4, "mul1")
        _add_native_exl3_tensor(tensors, f"model.layers.0.mlp.experts.{e_idx}.up_proj", 512, 512, 4, "mul1")
        _add_native_exl3_tensor(tensors, f"model.layers.0.mlp.experts.{e_idx}.down_proj", 512, 512, 4, "mul1")
    if layout == "gated_split":
        for e_idx in (0, 1):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tensors[f"model.layers.2.mlp.experts.{e_idx}.{proj}.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
    elif layout == "gated_bare":
        tensors["model.layers.2.mlp.experts.gate_up_proj"] = torch.zeros((2, 8, 4), dtype=torch.bfloat16)
        tensors["model.layers.2.mlp.experts.down_proj"] = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
    elif layout == "relu2_w1w2":
        for e_idx in (0, 1):
            for proj in ("w1", "w2"):
                tensors[f"model.layers.2.mlp.experts.{e_idx}.{proj}.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
    elif layout == "nemotron_updown":
        for e_idx in (0, 1):
            for proj in ("up_proj", "down_proj"):
                tensors[f"model.layers.2.mlp.experts.{e_idx}.{proj}.weight"] = torch.zeros((4, 4), dtype=torch.bfloat16)
    save_file(tensors, str(ckpt / "model.safetensors"))

    emb_hf = SimpleNamespace(
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        hidden_size=512,
        moe_intermediate_size=1024,
        quantization_config={"quant_method": "exl3"},
        **{expert_attr: 2},
    )
    t_mc = SimpleNamespace(model=str(ckpt), hf_config=emb_hf, hf_text_config=emb_hf)
    d_mc = SimpleNamespace(model=str(ckpt), hf_config=emb_hf, hf_text_config=emb_hf)
    vcfg = SimpleNamespace(
        model_config=t_mc,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=t_mc,
            draft_model_config=d_mc,
            draft_tensor_parallel_size=tp,
        ),
    )
    assert estimate_draft_moe_reserve_bytes(vcfg) == (0, 0, 2 * proj_mult * 512 * (1024 // tp) * 2)
