"""CPU tests for native ExLlamaV3 safetensors manifest scanning, mappers, TP sharding, and loader contracts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_native_exl3_manifest_mapper_compile_cache_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Native ExLlamaV3 manifest parsing, fail-closed checks, marker mapper, compile-cache digest, and CLI tune discovery."""
    from safetensors.torch import save_file

    from ora_vllm import cli
    from ora_vllm.kernels.formats.exl3 import (
        pack_dense_exl3_exact_wire_from_checkpoint,
        pack_exl3_exact_wire,
        pack_moe_exl3_exact_wire_from_checkpoint,
    )
    from ora_vllm.plugin.compile_cache import (
        key_compile_cache,
        non_default_param_set_factors,
        resolved_param_set_factors,
    )
    from ora_vllm.plugin.exl3_native import (
        EXL3_MARKER_VALUES,
        NativeExl3Manifest,
        OraExl3Config,
    )
    from ora_vllm.plugin.linear import OraLinearMethod

    def _u32_to_i32(val: int) -> int:
        return val - (1 << 32) if val >= (1 << 31) else val

    mul1_t = torch.tensor(_u32_to_i32(EXL3_MARKER_VALUES["mul1"]), dtype=torch.int32)
    mcg_t = torch.tensor(_u32_to_i32(EXL3_MARKER_VALUES["mcg"]), dtype=torch.int32)

    def _mk_native(k: int, n: int, k2: int, marker: str | None) -> dict[str, torch.Tensor]:
        d = {
            "trellis": torch.randint(-32768, 32767, (k // 16, n // 16, 8 * k2), dtype=torch.int16),
            "suh": torch.ones((k,), dtype=torch.float16),
            "svh": torch.ones((n,), dtype=torch.float16),
        }
        if marker == "mul1":
            d["mul1"] = mul1_t.clone()
        elif marker == "mcg":
            d["mcg"] = mcg_t.clone()
        return d

    # 1. Multi-shard local directory with model.safetensors.index.json
    ckpt = tmp_path / "native_exl3_ckpt"
    ckpt.mkdir()
    shard0: dict[str, torch.Tensor] = {}
    shard1: dict[str, torch.Tensor] = {}
    for pfx, (k, n, k2, mk), target in (
        ("model.layers.0.self_attn.q_proj", (256, 256, 5, "mul1"), shard0),
        ("model.layers.0.self_attn.k_proj", (256, 128, 4, "mcg"), shard0),
        ("model.layers.0.self_attn.v_proj", (256, 128, 8, None), shard0),
        ("model.layers.0.self_attn.o_proj", (256, 256, 6, "mul1"), shard0),
        ("lm_head", (256, 512, 8, "mul1"), shard1),
        ("model.layers.0.mlp.experts.0.gate_proj", (256, 256, 4, "mul1"), shard1),
        ("model.layers.0.mlp.experts.0.up_proj", (256, 256, 4, "mul1"), shard1),
        ("model.layers.0.mlp.experts.0.down_proj", (256, 256, 6, "mcg"), shard1),
        ("model.layers.0.mlp.experts.1.gate_proj", (256, 256, 4, "mul1"), shard1),
        ("model.layers.0.mlp.experts.1.up_proj", (256, 256, 4, "mul1"), shard1),
        ("model.layers.0.mlp.experts.1.down_proj", (256, 256, 6, "mcg"), shard1),
    ):
        for sfx, t in _mk_native(k, n, k2, mk).items():
            target[f"{pfx}.{sfx}"] = t
    shard0["model.embed_tokens.weight"] = torch.zeros((512, 256), dtype=torch.bfloat16)
    save_file(shard0, str(ckpt / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(ckpt / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard0}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 256,
                "intermediate_size": 256,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 512,
                "tie_word_embeddings": False,
                "quantization_config": {"quant_method": "exl3"},
            }
        ),
        encoding="utf-8",
    )

    manifest = NativeExl3Manifest.from_model(str(ckpt))
    assert manifest.tensors["model.layers.0.self_attn.q_proj"].format_label == "K2.5:mul1"
    assert manifest.tensors["model.layers.0.self_attn.k_proj"].format_label == "K2:mcg"
    assert manifest.tensors["model.layers.0.self_attn.v_proj"].format_label == "K4:3inst"
    assert manifest.tensors["lm_head"].format_label == "K4:mul1"

    # Native dense & MoE checkpoint packers match pack_exl3_exact_wire bit-for-bit.
    q_spec = manifest.tensors["model.layers.0.self_attn.q_proj"].to_checkpoint_spec()
    w_dense, su_d, sv_d = pack_dense_exl3_exact_wire_from_checkpoint(
        q_spec,
        {
            "weight": shard0["model.layers.0.self_attn.q_proj.trellis"],
            "qtip_su": shard0["model.layers.0.self_attn.q_proj.suh"],
            "qtip_sv": shard0["model.layers.0.self_attn.q_proj.svh"],
        },
        256,
        256,
    )
    assert torch.equal(w_dense, pack_exl3_exact_wire(shard0["model.layers.0.self_attn.q_proj.trellis"], 5))
    assert su_d.shape == (256,) and sv_d.shape == (256,)
    m_spec = manifest.tensors["model.layers.0.mlp.experts.0.down_proj"].to_checkpoint_spec()
    tr_moe = torch.stack(
        [
            shard1["model.layers.0.mlp.experts.0.down_proj.trellis"],
            shard1["model.layers.0.mlp.experts.1.down_proj.trellis"],
        ],
        dim=0,
    )
    w_moe, _, _ = pack_moe_exl3_exact_wire_from_checkpoint(
        m_spec,
        {"weight": tr_moe, "qtip_su": torch.ones((2, 256), dtype=torch.float16), "qtip_sv": torch.ones((2, 256), dtype=torch.float16)},
        256,
        256,
    )
    assert torch.equal(w_moe, pack_exl3_exact_wire(tr_moe, 6))

    # 2. Compile-cache digest keys VllmConfig and changes whenever a tensor rate changes.
    qc = OraExl3Config.from_config({"quant_method": "exl3"})
    qc.maybe_update_config(str(ckpt), hf_config=SimpleNamespace(tie_word_embeddings=False))
    fake_vcfg = SimpleNamespace(
        quant_config=qc,
        additional_config={},
        compilation_config=SimpleNamespace(compile_mm_encoder=False, cache_dir=None),
        compile_factors=lambda: [],
    )
    assert key_compile_cache(fake_vcfg) is True
    assert fake_vcfg.additional_config["ora_param_set"]["exl3_manifest_digest"] == manifest.digest
    assert resolved_param_set_factors(fake_vcfg)["exl3_manifest_digest"] == manifest.digest
    assert non_default_param_set_factors(fake_vcfg)["exl3_manifest_digest"] == manifest.digest

    # Changing one rate produces a distinct manifest digest.
    alt_meta = {
        "p.trellis": {"dtype": "I16", "shape": [16, 8, 32]},
        "p.suh": {"dtype": "F16", "shape": [256]},
        "p.svh": {"dtype": "F16", "shape": [128]},
        "p.mul1": {"dtype": "I32", "shape": []},
    }
    alt_meta2 = {**alt_meta, "p.trellis": {"dtype": "I16", "shape": [16, 8, 40]}}
    assert (
        NativeExl3Manifest.from_safetensors_metadata(alt_meta).digest
        != NativeExl3Manifest.from_safetensors_metadata(alt_meta2).digest
    )

    # 3. tie_word_embeddings=True with lm_head.trellis fails closed, while outer False overrides
    # a nested text_config default of True (matching vLLM multimodal config semantics, e.g. Qwen3-VL).
    qc_tied = OraExl3Config.from_config({"quant_method": "exl3"})
    with pytest.raises(ValueError, match="tie_word_embeddings=true"):
        qc_tied.maybe_update_config(str(ckpt), hf_config=SimpleNamespace(tie_word_embeddings=True))
    qc_nested_tied = OraExl3Config.from_config({"quant_method": "exl3"})
    with pytest.raises(ValueError, match="tie_word_embeddings=true"):
        qc_nested_tied.maybe_update_config(
            str(ckpt),
            hf_config=SimpleNamespace(text_config=SimpleNamespace(tie_word_embeddings=True)),
        )
    qc_mm_untied = OraExl3Config.from_config({"quant_method": "exl3"})
    qc_mm_untied.maybe_update_config(
        str(ckpt),
        hf_config=SimpleNamespace(
            tie_word_embeddings=False,
            text_config=SimpleNamespace(tie_word_embeddings=True),
        ),
    )
    assert qc_mm_untied._ties_embeddings is False

    # 4. Duplicate keys and missing indexed shards fail closed on local directories.
    dup_dir = tmp_path / "dup_shards"
    dup_dir.mkdir()
    save_file(shard0, str(dup_dir / "a.safetensors"))
    save_file({"model.layers.0.self_attn.q_proj.trellis": shard0["model.layers.0.self_attn.q_proj.trellis"]}, str(dup_dir / "b.safetensors"))
    with pytest.raises(ValueError, match="Duplicate safetensors key"):
        NativeExl3Manifest.from_model(str(dup_dir))

    miss_dir = tmp_path / "miss_shard"
    miss_dir.mkdir()
    save_file(shard0, str(miss_dir / "a.safetensors"))
    (miss_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x.trellis": "missing.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing"):
        NativeExl3Manifest.from_model(str(miss_dir))

    # 5. All fail-closed metadata checks.
    base_ok = {
        "a.trellis": {"dtype": "I16", "shape": [16, 8, 32]},
        "a.suh": {"dtype": "F16", "shape": [256]},
        "a.svh": {"dtype": "F16", "shape": [128]},
        "a.mul1": {"dtype": "I32", "shape": []},
    }
    bad_cases = [
        ({}, "empty"),
        ({"x.weight": {"dtype": "BF16", "shape": [128, 256]}}, "No EXL3"),
        ({**base_ok, "stray.suh": {"dtype": "F16", "shape": [256]}}, "without matching"),
        ({**base_ok, "a.weight": {"dtype": "BF16", "shape": [128, 256]}}, "conflicting"),
        ({**base_ok, "a.su": {"dtype": "I32", "shape": [8]}}, "packed"),
        (
            {
                "model.embed_tokens.trellis": {"dtype": "I16", "shape": [16, 8, 32]},
                "model.embed_tokens.suh": {"dtype": "F16", "shape": [256]},
                "model.embed_tokens.svh": {"dtype": "F16", "shape": [128]},
            },
            "token embeddings",
        ),
        (
            {
                "a.trellis": {"dtype": "I16", "shape": [16, 8, 40]},
                "a.suh": {"dtype": "F16", "shape": [256]},
                "a.svh": {"dtype": "F16", "shape": [128]},
            },
            "fractional",
        ),
        ({**base_ok, "a.mcg": {"dtype": "I32", "shape": []}}, "conflicting"),
        ({**base_ok, "a.trellis": {"dtype": "I16", "shape": [16, 8, 72]}}, "unsupported last dim"),
        ({**base_ok, "a.trellis": {"dtype": "I16", "shape": [16, 8, 144]}}, "unsupported last dim"),
        ({**base_ok, "a.trellis": {"dtype": "I16", "shape": [8, 8, 32]}, "a.suh": {"dtype": "F16", "shape": [128]}}, "K % 256"),
        ({"a.trellis": base_ok["a.trellis"], "a.suh": base_ok["a.suh"]}, "missing required"),
    ]
    for bad_meta, pat in bad_cases:
        with pytest.raises(ValueError, match=pat):
            NativeExl3Manifest.from_safetensors_metadata(bad_meta)

    # 6. WeightsMapper validates & strips markers and renames .trellis/.suh/.svh; corrupt marker raises.
    mapper = qc.get_checkpoint_weight_mapper()
    mapped = list(mapper.apply(list(shard0.items())))
    mapped_names = {k for k, _ in mapped}
    assert "model.layers.0.self_attn.q_proj.weight" in mapped_names
    assert "model.layers.0.self_attn.q_proj.qtip_su" in mapped_names
    assert "model.layers.0.self_attn.q_proj.qtip_sv" in mapped_names
    assert not any(k.endswith((".mul1", ".mcg", ".trellis", ".suh", ".svh")) for k in mapped_names)

    with pytest.raises(ValueError, match="invalid EXL3"):
        list(mapper.apply([("model.layers.0.self_attn.q_proj.mul1", torch.tensor(0x12345678, dtype=torch.int32))]))
    with pytest.raises(ValueError, match="1-element integer"):
        list(mapper.apply([("model.layers.0.self_attn.q_proj.mul1", torch.tensor([1.0], dtype=torch.float32))]))

    # 7. Completeness tracking & local TP alignment in OraLinearMethod.
    q_ls = manifest.tensors["model.layers.0.self_attn.q_proj"].to_layer_spec()
    m_lin = OraLinearMethod([("q_proj", q_ls)], prefix="model.layers.0.self_attn.q_proj", track_completeness=True)
    fake_layer = torch.nn.Module()
    fake_layer.tp_size = 1
    fake_layer.tp_rank = 0
    m_lin.create_weights(fake_layer, 256, [256], 256, 256, torch.bfloat16)
    fake_layer.weight.weight_loader(fake_layer.weight, shard0["model.layers.0.self_attn.q_proj.trellis"])
    fake_layer.qtip_su.weight_loader(fake_layer.qtip_su, shard0["model.layers.0.self_attn.q_proj.suh"])
    with pytest.raises(ValueError, match="missing 1 required dense tensors"):
        m_lin.process_weights_after_loading(fake_layer)
    # Duplicate shard load also fails closed.
    with pytest.raises(ValueError, match="duplicate"):
        fake_layer.qtip_su.weight_loader(fake_layer.qtip_su, shard0["model.layers.0.self_attn.q_proj.suh"])

    # Unaligned post-TP local N fails fast in create_weights.
    m_bad_tp = OraLinearMethod([("k_proj", manifest.tensors["model.layers.0.self_attn.k_proj"].to_layer_spec())], prefix="k_proj")
    with pytest.raises(ValueError, match="local N % 128 == 0"):
        m_bad_tp.create_weights(torch.nn.Module(), 256, [64], 256, 128, torch.bfloat16)

    # 8. CLI tune cell discovery: dense EXL3 cells discovered; gated SiLU MoE skipped with log,
    # while uniform clamped_relu2 MoE (w1/w2) emits uniform EXL3 MoE cells.
    import logging

    with caplog.at_level(logging.INFO, logger="ora_vllm.cli"):
        cells = cli._discover_cells_from_checkpoint(ckpt)
    assert any(getattr(c, "family", None) == "exl3" and getattr(c, "fmt", None) == "K2.5:mul1" for c in cells)
    assert not any(getattr(c, "fmt_2", None) == "K3:mcg" for c in cells)
    assert "skipping 1 gated native EXL3 MoE layer" in caplog.text

    relu2_ckpt = tmp_path / "native_exl3_relu2"
    relu2_ckpt.mkdir()
    r2_tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros((512, 256), dtype=torch.bfloat16),
    }
    for e in range(2):
        for sfx, t in _mk_native(256, 256, 5, "mul1").items():
            r2_tensors[f"model.layers.0.mlp.experts.{e}.w1.{sfx}"] = t
        for sfx, t in _mk_native(256, 256, 6, "mcg").items():
            r2_tensors[f"model.layers.0.mlp.experts.{e}.w2.{sfx}"] = t
    save_file(r2_tensors, str(relu2_ckpt / "model.safetensors"))
    (relu2_ckpt / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 256,
                "moe_intermediate_size": 256,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "hidden_act": "clamped_relu2",
                "quantization_config": {"quant_method": "exl3"},
            }
        ),
        encoding="utf-8",
    )
    r2_cells = cli._discover_cells_from_checkpoint(relu2_ckpt)
    assert any(
        getattr(c, "family", None) == "exl3"
        and getattr(c, "fmt_13", None) == "K2.5:mul1"
        and getattr(c, "fmt_2", None) == "K3:mcg"
        and getattr(c, "activation", None) == "clamped_relu2"
        for c in r2_cells
    )


def test_native_exl3_loader_contracts_mappers_tp_and_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native EXL3 loader contracts: fail-closed missing weights, strict TP shapes, Mixtral/DeepSeekV2/MistralLarge3 mappers, whole-fused dense, DFlash head isolation, router-weight guard, marker scoping, and shard security."""
    import inspect
    import re

    from safetensors.torch import save_file
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.linear import (
        QKVParallelLinear,
        ReplicatedLinear,
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.models.utils import WeightsMapper

    from ora_vllm.kernels.arch import Arch
    from ora_vllm.kernels.exact_wire.exl3_kernels import (
        _launch_exl3_decode_unchecked,
        _launch_exl3_multirate_decode_unchecked,
        _resolve_exl3_act_kind,
    )
    from ora_vllm.plugin import embedding as emb_mod
    from ora_vllm.plugin.exl3_native import EXL3_MARKER_VALUES, NativeExl3Manifest, OraExl3Config
    from ora_vllm.plugin.linear import OraLinearMethod
    from ora_vllm.plugin.moe import OraExactWireMoEMethod, OraExpertBucketsMoEMethod
    from ora_vllm.plugin.moe import buckets as moe_buckets_mod
    from ora_vllm.plugin.moe import uniform as moe_uniform_mod

    monkeypatch.setattr(moe_uniform_mod, "_current_arch", lambda: Arch.for_sm(120))
    monkeypatch.setattr(moe_buckets_mod, "_current_arch", lambda: Arch.for_sm(120))

    def _u32_i32(v: int) -> int:
        return v - (1 << 32) if v >= (1 << 31) else v

    def _mk(pfx: str, k: int, n: int, k2: int, mk: str | None) -> dict[str, torch.Tensor]:
        d = {
            f"{pfx}.trellis": torch.randint(-100, 100, (k // 16, n // 16, 8 * k2), dtype=torch.int16),
            f"{pfx}.suh": torch.where(torch.rand(k) > 0.5, 1.0, -1.0).to(torch.float16),
            f"{pfx}.svh": torch.ones((n,), dtype=torch.float16),
        }
        if mk is not None:
            d[f"{pfx}.{mk}"] = torch.tensor(_u32_i32(EXL3_MARKER_VALUES[mk]), dtype=torch.int32)
        return d

    # 1. Activation conflict & required launcher kwargs in exl3_kernels/
    with pytest.raises(ValueError, match="Conflicting"):
        _resolve_exl3_act_kind(True, 0)
    with pytest.raises(ValueError, match="Conflicting"):
        _resolve_exl3_act_kind(True, 2)
    assert _resolve_exl3_act_kind(True, 1) == 1
    for fn in (_launch_exl3_decode_unchecked, _launch_exl3_multirate_decode_unchecked):
        sig = inspect.signature(fn)
        for req in ("direct", "kT", "grid_z"):
            assert sig.parameters[req].default is inspect.Parameter.empty

    # 2. Missing dense/fused/untied LM head fails closed; plain .weight resolves to unquantized
    base_meta = {
        "model.layers.0.self_attn.q_proj.trellis": {"dtype": "I16", "shape": [16, 16, 40]},
        "model.layers.0.self_attn.q_proj.suh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.q_proj.svh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.q_proj.mul1": {"dtype": "I32", "shape": []},
        "model.layers.0.self_attn.k_proj.weight": {"dtype": "BF16", "shape": [128, 256]},
        "model.layers.0.self_attn.o_proj.weight": {"dtype": "BF16", "shape": [256, 256]},
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [512, 256]},
    }
    mf = NativeExl3Manifest.from_safetensors_metadata(base_meta)
    qc = OraExl3Config(manifest=mf)

    def _fake_linear(cls, **attrs):
        m = torch.nn.Module()
        m.__class__ = type(f"Fake{cls.__name__}", (cls,), {"__init__": lambda self: torch.nn.Module.__init__(self)})
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    o_ok = _fake_linear(RowParallelLinear, input_size=256, output_size=256, tp_size=1, tp_rank=0)
    assert isinstance(qc.get_quant_method(o_ok, "model.layers.0.self_attn.o_proj"), UnquantizedLinearMethod)
    o_missing = _fake_linear(RowParallelLinear, input_size=256, output_size=256, tp_size=1, tp_rank=0)
    with pytest.raises(ValueError, match="missing checkpoint weight"):
        qc.get_quant_method(o_missing, "model.layers.0.self_attn.absent_proj")

    qkv_missing_v = _fake_linear(
        QKVParallelLinear,
        input_size=256, output_size=512, total_num_heads=4, total_num_kv_heads=2,
        head_size=64, tp_size=1, tp_rank=0, num_kv_head_replicas=1,
    )
    with pytest.raises(ValueError, match="missing checkpoint weight"):
        qc.get_quant_method(qkv_missing_v, "model.layers.0.self_attn.qkv_proj")

    lm_untied = _fake_linear(ParallelLMHead, num_embeddings_padded=512, embedding_dim=256, tp_size=1, tp_rank=0)
    with pytest.raises(ValueError, match="missing both"):
        qc.get_quant_method(lm_untied, "lm_head")
    qc_tied = OraExl3Config(manifest=mf)
    qc_tied._ties_embeddings = True
    assert qc_tied.get_quant_method(lm_untied, "lm_head") is None

    # 3. Strict TP shape checks reject undersized replication & oversized truncation; ReplicatedLinear passes
    q_meta = {
        "model.layers.0.self_attn.o_proj.trellis": {"dtype": "I16", "shape": [32, 16, 40]},
        "model.layers.0.self_attn.o_proj.suh": {"dtype": "F16", "shape": [512]},
        "model.layers.0.self_attn.o_proj.svh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.o_proj.mul1": {"dtype": "I32", "shape": []},
        "model.layers.0.self_attn.q_a_proj.trellis": {"dtype": "I16", "shape": [16, 16, 40]},
        "model.layers.0.self_attn.q_a_proj.suh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.q_a_proj.svh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.q_a_proj.mul1": {"dtype": "I32", "shape": []},
    }
    qc_tp = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(q_meta))
    row_tp2 = _fake_linear(RowParallelLinear, input_size=512, output_size=256, tp_size=2, tp_rank=0, prefix="o_proj")
    qm_row = qc_tp.get_quant_method(row_tp2, "model.layers.0.self_attn.o_proj")
    assert isinstance(qm_row, OraLinearMethod)
    qm_row.create_weights(row_tp2, 256, [256], 512, 256, torch.bfloat16)
    with pytest.raises(ValueError, match="TP global dim"):
        row_tp2.weight.weight_loader(row_tp2.weight, torch.zeros((16, 16, 40), dtype=torch.int16))
    with pytest.raises(ValueError, match="TP global dim"):
        row_tp2.weight.weight_loader(row_tp2.weight, torch.zeros((48, 16, 40), dtype=torch.int16))

    rep_tp2 = _fake_linear(ReplicatedLinear, input_size=256, output_size=256, tp_size=2, tp_rank=1, prefix="q_a_proj")
    qm_rep = qc_tp.get_quant_method(rep_tp2, "model.layers.0.self_attn.q_a_proj")
    assert isinstance(qm_rep, OraLinearMethod)
    qm_rep.create_weights(rep_tp2, 256, [256], 256, 256, torch.bfloat16)
    rep_tp2.weight.weight_loader(rep_tp2.weight, torch.zeros((16, 16, 40), dtype=torch.int16))

    # 4. Whole-fused qkv_proj.trellis loads at TP=1 and TP=2, and rejects unaligned TP=2 partition
    wf_t = _mk("model.layers.0.self_attn.qkv_proj", 256, 768, 5, "mul1")
    wf_meta = {
        "model.layers.0.self_attn.qkv_proj.trellis": {"dtype": "I16", "shape": [16, 48, 40]},
        "model.layers.0.self_attn.qkv_proj.suh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.qkv_proj.svh": {"dtype": "F16", "shape": [768]},
        "model.layers.0.self_attn.qkv_proj.mul1": {"dtype": "I32", "shape": []},
    }
    for tp_sz, local_parts in ((1, [256, 256, 256]), (2, [128, 128, 128])):
        qc_wf = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(wf_meta))
        qkv_wf = _fake_linear(
            QKVParallelLinear,
            input_size=256, output_size=768, total_num_heads=4, total_num_kv_heads=4,
            head_size=64, tp_size=tp_sz, tp_rank=tp_sz - 1, num_kv_head_replicas=1,
            prefix="model.layers.0.self_attn.qkv_proj",
        )
        qm_wf = qc_wf.get_quant_method(qkv_wf, "model.layers.0.self_attn.qkv_proj")
        assert isinstance(qm_wf, OraLinearMethod)
        qm_wf.create_weights(qkv_wf, 256, local_parts, 256, 768, torch.bfloat16)
        assert len(qm_wf.segments) == 1
        mapped_wf = dict(qc_wf.get_checkpoint_weight_mapper().apply(wf_t.items()))
        for pn in ("weight", "qtip_su", "qtip_sv"):
            p = getattr(qkv_wf, pn)
            p.weight_loader(p, mapped_wf[f"model.layers.0.self_attn.qkv_proj.{pn}"], None)
        assert qm_wf._post_load_validator is not None
        qm_wf._post_load_validator()

    # Unaligned local partition at TP=2 (64 not % 128) rejected
    qkv_bad = _fake_linear(
        QKVParallelLinear,
        input_size=256, output_size=768, total_num_heads=8, total_num_kv_heads=2,
        head_size=64, tp_size=2, tp_rank=0, num_kv_head_replicas=1,
    )
    qc_wf2 = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(wf_meta))
    qm_wf2 = qc_wf2.get_quant_method(qkv_bad, "model.layers.0.self_attn.qkv_proj")
    with pytest.raises(ValueError, match="local partition width % 128 == 0"):
        qm_wf2.create_weights(qkv_bad, 256, [256, 64, 64], 256, 768, torch.bfloat16)

    # 5. Gated native EXL3 MoE with unequal gate/up suh: TP=2, DP=2, Mixtral mapper, DeepSeekV2 dispatch, router-weight guard
    moe_t: dict[str, torch.Tensor] = {}
    for e in range(2):
        g = _mk(f"model.layers.0.mlp.experts.{e}.gate_proj", 512, 512, 5, "mul1")
        u = _mk(f"model.layers.0.mlp.experts.{e}.up_proj", 512, 512, 5, "mul1")
        u[f"model.layers.0.mlp.experts.{e}.up_proj.suh"] = -g[f"model.layers.0.mlp.experts.{e}.gate_proj.suh"]
        d = _mk(f"model.layers.0.mlp.experts.{e}.down_proj", 512, 512, 4, "mcg")
        moe_t.update(g)
        moe_t.update(u)
        moe_t.update(d)
    moe_meta = {
        k: {"dtype": "I16" if k.endswith(".trellis") else ("F16" if k.endswith((".suh", ".svh")) else "I32"), "shape": list(v.shape)}
        for k, v in moe_t.items()
    }
    moe_mf = NativeExl3Manifest.from_safetensors_metadata(moe_meta)

    # 5a. TP=2 + DeepSeekV2 direct w13_*/w2_* parameter lookup + oversized truncation rejection
    # (and verify DP=2 is rejected fail-closed on both OraExpertBucketsMoEMethod and OraExactWireMoEMethod)
    pcfg_dp = FusedMoEParallelConfig.make_no_parallel()
    pcfg_dp.dp_size = 2
    mcfg_dp = FusedMoEConfig(
        num_experts=2, experts_per_token=1, hidden_dim=512, intermediate_size=512,
        num_local_experts=2, num_logical_experts=2, activation=MoEActivation.SILU,
        device=torch.device("cpu"), routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16, moe_parallel_config=pcfg_dp,
    )
    with pytest.raises(ValueError, match="DP=1"):
        OraExl3Config(manifest=moe_mf).get_quant_method(
            _fake_linear(RoutedExperts, moe_config=mcfg_dp, apply_router_weight_on_input=False),
            "model.layers.0.mlp.experts",
        )
    with pytest.raises(ValueError, match="DP=1"):
        OraExactWireMoEMethod(
            {"w13": moe_mf.tensors["model.layers.0.mlp.experts.0.gate_proj"].to_layer_spec(),
             "w2": moe_mf.tensors["model.layers.0.mlp.experts.0.down_proj"].to_layer_spec()},
            mcfg_dp,
            prefix="model.layers.0.mlp.experts",
        )

    for rank in (0, 1):
        qc_ds = OraExl3Config(manifest=moe_mf)
        pcfg = FusedMoEParallelConfig.make_no_parallel()
        pcfg.tp_size = 2
        pcfg.tp_rank = rank
        mcfg = FusedMoEConfig(
            num_experts=2, experts_per_token=1, hidden_dim=512, intermediate_size=512,
            num_local_experts=2, num_logical_experts=2, activation=MoEActivation.SILU,
            device=torch.device("cpu"), routing_method=RoutingMethodType.Default,
            in_dtype=torch.bfloat16, moe_parallel_config=pcfg,
        )
        re_mod = _fake_linear(RoutedExperts, moe_config=mcfg, apply_router_weight_on_input=False)
        qm_ds = qc_ds.get_quant_method(re_mod, "model.layers.0.mlp.experts")
        assert isinstance(qm_ds, OraExpertBucketsMoEMethod)
        qm_ds.create_weights(re_mod, 2, 512, 256, torch.bfloat16)
        params_dict = dict(re_mod.named_parameters())
        for req_p in ("w13_weight", "w13_qtip_su", "w13_qtip_sv", "w2_weight", "w2_qtip_su", "w2_qtip_sv"):
            assert req_p in params_dict
        # Oversized global trellis (48 tiles vs expected 32) rejected fail-closed!
        with pytest.raises(ValueError, match="global dim 1"):
            params_dict["w13_weight"].weight_loader(
                params_dict["w13_weight"],
                torch.zeros((32, 48, 40), dtype=torch.int16),
                "0.gate_proj.weight",
                shard_id="w1",
                expert_id=0,
                return_success=True,
            )
        mapped_ds = dict(qc_ds.get_checkpoint_weight_mapper().apply(moe_t.items()))
        for e in range(2):
            for proj, sub, sid in (("gate_proj", "w13", "w1"), ("up_proj", "w13", "w3"), ("down_proj", "w2", "w2")):
                for pn in ("weight", "qtip_su", "qtip_sv"):
                    p = params_dict[f"{sub}_{pn}"]
                    ok = p.weight_loader(
                        p,
                        mapped_ds[f"model.layers.0.mlp.experts.{e}.{proj}.{pn}"],
                        f"model.layers.0.mlp.experts.routed_experts.{sub}_{pn}",
                        shard_id=sid,
                        expert_id=e,
                        return_success=True,
                    )
                    assert ok is True
        assert qm_ds._post_load_validator is not None
        qm_ds._post_load_validator()

    # 5b. Mixtral hf_to_vllm_mapper (.gate_proj. -> .w1., .up_proj. -> .w3., .down_proj. -> .w2.)
    mix_mapper = WeightsMapper(
        orig_to_new_substr={".gate_proj.": ".w1.", ".up_proj.": ".w3.", ".down_proj.": ".w2."},
    )
    qc_mix = OraExl3Config(manifest=moe_mf)
    qc_mix.apply_vllm_mapper(mix_mapper)
    mcfg1 = FusedMoEConfig(
        num_experts=2, experts_per_token=1, hidden_dim=512, intermediate_size=512,
        num_local_experts=2, num_logical_experts=2, activation=MoEActivation.SILU,
        device=torch.device("cpu"), routing_method=RoutingMethodType.Default,
        in_dtype=torch.bfloat16, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    )
    re_mix = _fake_linear(RoutedExperts, moe_config=mcfg1, apply_router_weight_on_input=False)
    qm_mix = qc_mix.get_quant_method(re_mix, "model.layers.0.mlp.experts")
    assert isinstance(qm_mix, OraExpertBucketsMoEMethod)
    qm_mix.create_weights(re_mix, 2, 512, 512, torch.bfloat16)
    combined_mix = mix_mapper | qc_mix.get_checkpoint_weight_mapper()
    mix_stream = [
        (k.removeprefix("model.layers.0.mlp.experts."), v)
        for k, v in combined_mix.apply(moe_t.items())
    ]
    loaded_mix = list(qm_mix.load_expert_weights(re_mix, mix_stream))
    assert len(loaded_mix) == 2 * 3 * 3
    assert qm_mix._post_load_validator is not None
    qm_mix._post_load_validator()

    # 5c. apply_router_weight_on_input=True rejected in both selection and apply
    re_rwi = _fake_linear(RoutedExperts, moe_config=mcfg1, apply_router_weight_on_input=True)
    with pytest.raises(ValueError, match="apply_router_weight_on_input"):
        qc_mix.get_quant_method(re_rwi, "model.layers.0.mlp.experts")
    with pytest.raises(NotImplementedError, match="apply_router_weight_on_input"):
        qm_mix.apply(
            re_rwi,
            torch.zeros((1, 512), dtype=torch.bfloat16),
            torch.ones((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.int32),
        )

    # 6. MistralLarge3 forward regex mapper + output.trellis -> lm_head.weight/qtip_su/qtip_sv
    ml3_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"\Alayers\.(\d+)\.attention\.wo\.(\w+)\Z"): r"model.layers.\1.self_attn.o_proj.\2",
            re.compile(r"\Aoutput\.weight\Z"): "lm_head.weight",
        }
    )
    ml3_t = {
        **_mk("layers.0.attention.wo", 256, 256, 5, "mul1"),
        **_mk("output", 256, 512, 8, "mul1"),
    }
    ml3_meta = {
        k: {"dtype": "I16" if k.endswith(".trellis") else ("F16" if k.endswith((".suh", ".svh")) else "I32"), "shape": list(v.shape)}
        for k, v in ml3_t.items()
    }
    qc_ml3 = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(ml3_meta))
    qc_ml3.apply_vllm_mapper(ml3_mapper)
    o_ml3 = _fake_linear(RowParallelLinear, input_size=256, output_size=256, tp_size=1, tp_rank=0)
    lm_ml3 = _fake_linear(ParallelLMHead, num_embeddings_padded=512, embedding_dim=256, tp_size=1, tp_rank=0)
    assert isinstance(qc_ml3.get_quant_method(o_ml3, "model.layers.0.self_attn.o_proj"), OraLinearMethod)
    assert isinstance(qc_ml3.get_quant_method(lm_ml3, "lm_head"), OraLinearMethod)
    ml3_mapped = dict((ml3_mapper | qc_ml3.get_checkpoint_weight_mapper()).apply(ml3_t.items()))
    assert {
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.o_proj.qtip_su",
        "model.layers.0.self_attn.o_proj.qtip_sv",
        "lm_head.weight",
        "lm_head.qtip_su",
        "lm_head.qtip_sv",
    }.issubset(ml3_mapped.keys())

    # 7. Target backbone Qwen3Next ParallelLMHead recovers OraExl3Config on exact shape match,
    # while draft models (DFlash model_tag="dflash_head") and mismatched shapes do NOT.
    from vllm.compilation import backends as vllm_backends

    monkeypatch.setattr(emb_mod, "_current_quant_config", lambda: qc_ml3)
    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "backbone")
        assert emb_mod._declared_vocab_quant_config("lm_head", 512, 256) is qc_ml3
        assert emb_mod._declared_vocab_quant_config("lm_head", 1024, 256) is None
    with monkeypatch.context() as mp:
        mp.setattr(vllm_backends, "model_tag", "dflash_head")
        assert emb_mod._declared_vocab_quant_config("lm_head", 512, 256) is None

    # 8. Marker validation: 64-bit invalid payload, duplicates + rollback on failed stream, and second-load failure
    m1_meta = {
        "a.trellis": {"dtype": "I16", "shape": [16, 8, 40]},
        "a.suh": {"dtype": "F16", "shape": [256]},
        "a.svh": {"dtype": "F16", "shape": [128]},
        "a.mul1": {"dtype": "I32", "shape": []},
    }
    qc_mk = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(m1_meta))
    m_stream = qc_mk.get_checkpoint_weight_mapper()
    val_mk1 = qc_mk._marker_validator((qc_mk._manifest.tensors["a"],))
    assert val_mk1 is not None
    with pytest.raises(ValueError, match="invalid EXL3"):
        list(m_stream.apply([("a.mul1", torch.tensor(0x1_83DCD12D, dtype=torch.int64))]))
    valid_mk = torch.tensor(_u32_i32(EXL3_MARKER_VALUES["mul1"]), dtype=torch.int32)
    with pytest.raises(ValueError, match="duplicate EXL3 codebook marker"):
        list(m_stream.apply([("a.mul1", valid_mk), ("a.mul1", valid_mk)]))
    # Rollback ensures an empty stream after a failed load fails closed AND a clean retry succeeds!
    with pytest.raises(ValueError, match="never loaded"):
        val_mk1()
    list(m_stream.apply([("a.mul1", valid_mk)]))
    val_mk1()  # consumes receipt
    with pytest.raises(ValueError, match="never loaded"):
        val_mk1()  # second load with empty stream fails closed

    # 9. Shard path traversal rejection, consolidated*.safetensors precedence, and active VllmConfig load_format refresh
    esc_dir = tmp_path / "escape_idx"
    esc_dir.mkdir()
    save_file(_mk("a", 256, 128, 5, "mul1"), str(tmp_path / "outside.safetensors"))
    (esc_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a.trellis": "../outside.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes"):
        NativeExl3Manifest.from_model(str(esc_dir))

    both_dir = tmp_path / "both_layouts"
    both_dir.mkdir()
    hf_t = _mk("hf_only", 256, 128, 4, "mcg")
    save_file(hf_t, str(both_dir / "model.safetensors"))
    (both_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in hf_t}}), encoding="utf-8"
    )
    save_file(_mk("cons_only", 256, 128, 6, "mul1"), str(both_dir / "consolidated.safetensors"))
    mf_auto = NativeExl3Manifest.from_model(str(both_dir), load_format="auto")
    assert "cons_only" in mf_auto.tensors and "hf_only" not in mf_auto.tensors
    mf_hf = NativeExl3Manifest.from_model(str(both_dir), load_format="hf")
    assert "hf_only" in mf_hf.tensors and "cons_only" not in mf_hf.tensors

    # Production flow: maybe_update_config runs before VllmConfig is active (sees "auto"), then
    # active VllmConfig.load_config.load_format == "hf" refreshes manifest cleanly in _require_manifest.
    from types import SimpleNamespace

    from ora_vllm.plugin.exl3_native import manifest as exl3_manifest_mod

    qc_dyn = OraExl3Config.from_config({"quant_method": "exl3"})
    with monkeypatch.context() as mp:
        mp.setattr(exl3_manifest_mod, "get_current_vllm_config_or_none", lambda: None)
        qc_dyn.maybe_update_config(str(both_dir))
        assert "cons_only" in qc_dyn._manifest.tensors
    with monkeypatch.context() as mp:
        fake_v = SimpleNamespace(load_config=SimpleNamespace(load_format="hf"))
        mp.setattr(exl3_manifest_mod, "get_current_vllm_config_or_none", lambda: fake_v)
        assert "hf_only" in qc_dyn._require_manifest().tensors
        assert qc_dyn.compile_cache_factors()["exl3_manifest_digest"] == mf_hf.digest

    # 10. Partial unquantized MoE fallback rejected, missing bias shard rejected, Llama empty-prefix
    # embedding supported, MLA kv_b_proj.trellis rejected, Qwen3.5 in_proj_qkvz physical width validated,
    # and unified activation validation across store & moe knob validator.
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

    from ora_vllm.kernels.exact_wire.moe import validate_moe_exl3_decode_knobs
    from ora_vllm.kernels.tune.store import exact_moe_exl3_key

    with pytest.raises(ValueError, match="Conflicting"):
        exact_moe_exl3_key("K2.5:mul1", 256, 256, 2, torch.bfloat16, act_mul=True, act_kind=0)
    with pytest.raises(ValueError, match="Conflicting"):
        validate_moe_exl3_decode_knobs({"split_k": 1}, shape_k=256, act_mul=True, act_kind=0)

    part_meta = {
        **base_meta,
        "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [512, 512]},
        "model.layers.0.self_attn.v_proj.weight": {"dtype": "BF16", "shape": [128, 256]},
        "model.layers.0.self_attn.q_proj.bias": {"dtype": "BF16", "shape": [256]},
        "model.layers.0.self_attn.v_proj.bias": {"dtype": "BF16", "shape": [128]},
        "model.layers.0.self_attn.kv_b_proj.trellis": {"dtype": "I16", "shape": [16, 16, 40]},
        "model.layers.0.self_attn.kv_b_proj.suh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.kv_b_proj.svh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.self_attn.kv_b_proj.mul1": {"dtype": "I32", "shape": []},
        "model.layers.0.linear_attn.in_proj_qkv.trellis": {"dtype": "I16", "shape": [16, 32, 40]},
        "model.layers.0.linear_attn.in_proj_qkv.suh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.linear_attn.in_proj_qkv.svh": {"dtype": "F16", "shape": [512]},
        "model.layers.0.linear_attn.in_proj_qkv.mul1": {"dtype": "I32", "shape": []},
        "model.layers.0.linear_attn.in_proj_z.trellis": {"dtype": "I16", "shape": [16, 16, 40]},
        "model.layers.0.linear_attn.in_proj_z.suh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.linear_attn.in_proj_z.svh": {"dtype": "F16", "shape": [256]},
        "model.layers.0.linear_attn.in_proj_z.mul1": {"dtype": "I32", "shape": []},
    }
    qc_p = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(part_meta))
    with pytest.raises(ValueError, match="missing complete"):
        qc_p.get_quant_method(_fake_linear(RoutedExperts, moe_config=mcfg1), "model.layers.0.mlp.experts")
    qkv_bias_miss = _fake_linear(
        QKVParallelLinear,
        input_size=256, output_size=512, total_num_heads=4, total_num_kv_heads=2,
        head_size=64, tp_size=1, tp_rank=0, num_kv_head_replicas=1, has_bias=True,
    )
    with pytest.raises(ValueError, match="missing required '.bias'"):
        qc_p.get_quant_method(qkv_bias_miss, "model.layers.0.self_attn.qkv_proj")
    kv_b_mod = _fake_linear(RowParallelLinear, input_size=256, output_size=256, tp_size=1, tp_rank=0)
    with pytest.raises(ValueError, match="kv_b_proj"):
        qc_p.get_quant_method(kv_b_mod, "model.layers.0.self_attn.kv_b_proj")
    emb_llama = _fake_linear(VocabParallelEmbedding)
    assert qc_p.get_quant_method(emb_llama, "") is None  # Llama empty prefix succeeds when embed_tokens exists
    qc_no_emb = OraExl3Config(manifest=NativeExl3Manifest.from_safetensors_metadata(m1_meta))
    with pytest.raises(ValueError, match="token embedding"):
        qc_no_emb.get_quant_method(emb_llama, "")
    # Qwen3.5 in_proj_qkvz: physical in_proj_qkv (N=512) covers logical shards (0,1,2) [128,128,256]
    qkvz = _fake_linear(
        MergedColumnParallelLinear,
        input_size=256, output_size=768, output_sizes=[128, 128, 256, 256], tp_size=1, tp_rank=0,
    )
    qm_qkvz = qc_p.get_quant_method(qkvz, "model.layers.0.linear_attn.in_proj_qkvz")
    assert isinstance(qm_qkvz, OraLinearMethod)
    qm_qkvz.create_weights(qkvz, 256, [128, 128, 256, 256], 256, 768, torch.bfloat16)
    assert len(qm_qkvz.segments) == 2 and qm_qkvz.segments[0].shard_ids == (0, 1, 2) and qm_qkvz.segments[1].shard_ids == (3,)


def test_safetensors_io_and_exl3_native_import_without_cycle() -> None:
    """Importing ``safetensors_io`` or ``exl3_native`` first must not cycle through ``gguf_pack``."""
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    for mod_name in ("ora_vllm.plugin.safetensors_io", "ora_vllm.plugin.exl3_native"):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Fresh import of {mod_name} failed:\n{proc.stdout}\n{proc.stderr}"
