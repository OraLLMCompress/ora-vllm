"""CPU tests for OraConfig vision guards, compiled regex mapper inversion, and shard checks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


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
