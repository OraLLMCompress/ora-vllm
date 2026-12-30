"""CPU tests for generic GGUF MTP draft-only/combined archives, filtered streaming, and CLI wiring."""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ora_vllm.cli import _cmd_serve
from ora_vllm.plugin import gguf_direct as gd
from ora_vllm.plugin.gguf_pack import (
    build_prepared_config,
    iter_prepared_tensors,
    pack_gguf_to_modelopt,
    prepare_gguf_stream,
)
from ora_vllm.plugin.gguf_pack import writer as writer_mod
from ora_vllm.plugin.gguf_pack.reader import GGML_TYPE_INFO

# Minimal GGUF v3 synthetic writer for standalone / combined / backbone-only MTP tests.
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8


def _write_synthetic_gguf(
    path: Path,
    metadata: dict[str, int | str],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> Path:
    """Write a valid GGUF v3 archive from ``(name, shape_hf, ggml_type, raw_bytes)`` entries."""
    alignment = 32
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(metadata))

    def _put_str(s: str) -> None:
        raw = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    for k, v in metadata.items():
        _put_str(k)
        if isinstance(v, str):
            buf.extend(struct.pack("<I", _GGUF_TYPE_STRING))
            _put_str(v)
        else:
            buf.extend(struct.pack("<II", _GGUF_TYPE_UINT32, int(v)))

    data_parts: list[bytes] = []
    cur_off = 0
    for name, shape_hf, gtype, payload in tensors:
        # GGUF stores dims reversed (innermost first).
        gguf_dims = tuple(reversed(shape_hf))
        _put_str(name)
        buf.extend(struct.pack("<I", len(gguf_dims)))
        for d in gguf_dims:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", int(gtype), cur_off))
        pad = (alignment - (len(payload) % alignment)) % alignment
        data_parts.append(payload + b"\x00" * pad)
        cur_off += len(payload) + pad

    hdr_pad = (alignment - (len(buf) % alignment)) % alignment
    buf.extend(b"\x00" * hdr_pad)
    for part in data_parts:
        buf.extend(part)
    path.write_bytes(bytes(buf))
    return path


def _zero_payload(shape_hf: tuple[int, ...], gtype: int) -> bytes:
    spec = GGML_TYPE_INFO[gtype]
    rows = 1
    for d in shape_hf[:-1]:
        rows *= d
    blocks = (shape_hf[-1] // spec.block_size) * rows
    return b"\x00" * (blocks * spec.block_bytes)


def _nemochonk_tiny_base(tmp_path: Path, *, shortcut_moe: bool = True) -> Path:
    """Create a tiny valid Mistral 5 / NemoChonk base directory (1 backbone block '*E' + 1 MTP)."""
    base = tmp_path / "nemochonk_base"
    base.mkdir(parents=True, exist_ok=True)
    h, lat, inter, e, vocab = 256, 256, 256, 2, 128
    cfg = {
        "model_type": "pixtral",
        "architectures": ["Mistral5ForConditionalGeneration"],
        "vision_config": {"hidden_size": 64},
        "text_config": {
            "model_type": "mistral5",
            "architectures": ["Mistral5ForCausalLM"],
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "v_head_dim": 64,
            "vocab_size": vocab,
            "tie_word_embeddings": False,
            "hybrid_layer_pattern": "*E",
            "n_routed_experts": e,
            "num_experts_per_tok": 1,
            "n_shared_experts": 1,
            "use_load_balancing_bias": True,
            "moe_intermediate_size": inter,
            "moe_latent_size": lat,
            "num_residual_streams": 3,
            "wide_residual_max_forget": 0.1,
            "linear_num_householder": 3,
            "index_topk": 64,
            "index_n_heads": 2,
            "index_head_dim": 64,
            "torch_dtype": "bfloat16",
            "mtp_config": {
                "n_layers": 1,
                "depth": 3,
                "norm_strategy": "megatron",
                "is_moe": True,
                "shortcut_moe": shortcut_moe,
                "dsa": {
                    "topk": 64,
                    "n_heads": 2,
                    "head_dim": 64,
                    "fp8_indexer": True,
                    "fp8_kv_cache": False,
                },
            },
        },
    }
    (base / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return base


def _nemochonk_tiny_metadata(*, total_blocks: int, nextn: int) -> dict[str, int | str]:
    h, lat, inter, e = 256, 256, 256, 2
    return {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": total_blocks,
        "nemochonk.nextn_predict_layers": nextn,
        "nemochonk.embedding_length": h,
        "nemochonk.attention.head_count": 4,
        "nemochonk.attention.head_count_kv": 2,
        "nemochonk.attention.key_length": 64,
        "nemochonk.attention.value_length": 64,
        "nemochonk.feed_forward_length": inter,
        "nemochonk.hyper_connection.count": 3,
        "nemochonk.expert_count": e,
        "nemochonk.moe_latent_size": lat,
        "nemochonk.expert_feed_forward_length": inter,
        "nemochonk.expert_shared_count": 1,
        "nemochonk.ssm.group_count": 2,
        "nemochonk.ssm.time_step_rank": 2,
        "nemochonk.ssm.state_size": 32,
        "nemochonk.ssm.inner_size": 64,
        "nemochonk.ssm.conv_kernel": 4,
        "nemochonk.attention.indexer.head_count": 2,
        "nemochonk.attention.indexer.key_length": 64,
    }


def _nemochonk_mtp_block_tensors(
    bid: int, *, linear_type: int = 8, expert_type: int = 39, include_shortcut: bool = True
) -> list[tuple[str, tuple[int, ...], int, bytes]]:
    h, lat, inter, e = 256, 256, 256, 2
    f32 = 0
    out: list[tuple[str, tuple[int, ...], int, bytes]] = [
        (f"blk.{bid}.nextn.eh_proj.weight", (h, 2 * h), linear_type, _zero_payload((h, 2 * h), linear_type)),
        (f"blk.{bid}.nextn.enorm.weight", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.nextn.hnorm.weight", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.nextn.shared_head_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.attn_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.attn_q.weight", (256, h), linear_type, _zero_payload((256, h), linear_type)),
        (f"blk.{bid}.attn_k.weight", (128, h), linear_type, _zero_payload((128, h), linear_type)),
        (f"blk.{bid}.attn_v.weight", (128, h), linear_type, _zero_payload((128, h), linear_type)),
        (f"blk.{bid}.attn_output.weight", (h, 256), linear_type, _zero_payload((h, 256), linear_type)),
        (f"blk.{bid}.indexer.attn_q_b.weight", (128, h), linear_type, _zero_payload((128, h), linear_type)),
        (f"blk.{bid}.indexer.attn_k.weight", (64, h), linear_type, _zero_payload((64, h), linear_type)),
        (f"blk.{bid}.indexer.proj.weight", (2, h), f32, _zero_payload((2, h), f32)),
        (f"blk.{bid}.indexer.q_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.indexer.q_norm.bias", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.indexer.k_norm.weight", (64,), f32, _zero_payload((64,), f32)),
        (f"blk.{bid}.indexer.k_norm.bias", (64,), f32, _zero_payload((64,), f32)),
        (f"blk.{bid}.ffn_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        (f"blk.{bid}.ffn_gate_inp.weight", (e, h), f32, _zero_payload((e, h), f32)),
        (f"blk.{bid}.exp_probs_b.bias", (e,), f32, _zero_payload((e,), f32)),
        (f"blk.{bid}.ffn_latent_down.weight", (lat, h), linear_type, _zero_payload((lat, h), linear_type)),
        (f"blk.{bid}.ffn_routed_norm.weight", (lat,), f32, _zero_payload((lat,), f32)),
        (f"blk.{bid}.ffn_latent_up.weight", (h, lat), linear_type, _zero_payload((h, lat), linear_type)),
        (f"blk.{bid}.ffn_up_shexp.weight", (inter, h), linear_type, _zero_payload((inter, h), linear_type)),
        (f"blk.{bid}.ffn_down_shexp.weight", (h, inter), linear_type, _zero_payload((h, inter), linear_type)),
        (f"blk.{bid}.ffn_up_exps.weight", (e, inter, lat), expert_type, _zero_payload((e, inter, lat), expert_type)),
        (f"blk.{bid}.ffn_down_exps.weight", (e, lat, inter), expert_type, _zero_payload((e, lat, inter), expert_type)),
    ]
    if include_shortcut:
        out.append((f"blk.{bid}.ffn_pre_exp_norm.weight", (h,), f32, _zero_payload((h,), f32)))
    return out


def _nemochonk_backbone_tensors() -> list[tuple[str, tuple[int, ...], int, bytes]]:
    h, lat, inter, e, vocab = 256, 256, 256, 2, 128
    f32, q8, mxfp4 = 0, 8, 39
    nr = 3
    diag = torch.diag(torch.full((nr,), 0.95, dtype=torch.float32)).numpy().tobytes()
    prob = torch.full((nr,), 0.5, dtype=torch.float32).numpy().tobytes()
    return [
        ("token_embd.weight", (vocab, h), q8, _zero_payload((vocab, h), q8)),
        ("output.weight", (vocab, h), q8, _zero_payload((vocab, h), q8)),
        ("output_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        ("hc_head_read.weight", (nr,), f32, prob),
        ("blk.0.attn_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        ("blk.0.hc_attn_read.weight", (nr,), f32, prob),
        ("blk.0.hc_attn_write.weight", (nr,), f32, prob),
        ("blk.0.hc_attn_mix.weight", (nr, nr), f32, diag),
        ("blk.0.attn_q.weight", (256, h), q8, _zero_payload((256, h), q8)),
        ("blk.0.attn_k.weight", (128, h), q8, _zero_payload((128, h), q8)),
        ("blk.0.attn_v.weight", (128, h), q8, _zero_payload((128, h), q8)),
        ("blk.0.attn_output.weight", (h, 256), q8, _zero_payload((h, 256), q8)),
        ("blk.0.indexer.attn_q_b.weight", (128, h), q8, _zero_payload((128, h), q8)),
        ("blk.0.indexer.attn_k.weight", (64, h), q8, _zero_payload((64, h), q8)),
        ("blk.0.indexer.proj.weight", (2, h), f32, _zero_payload((2, h), f32)),
        ("blk.0.indexer.q_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        ("blk.0.indexer.q_norm.bias", (h,), f32, _zero_payload((h,), f32)),
        ("blk.0.indexer.k_norm.weight", (64,), f32, _zero_payload((64,), f32)),
        ("blk.0.indexer.k_norm.bias", (64,), f32, _zero_payload((64,), f32)),
        ("blk.0.ffn_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        ("blk.0.hc_ffn_read.weight", (nr,), f32, prob),
        ("blk.0.hc_ffn_write.weight", (nr,), f32, prob),
        ("blk.0.hc_ffn_mix.weight", (nr, nr), f32, diag),
        ("blk.0.hc_moe_read.weight", (nr,), f32, prob),
        ("blk.0.ffn_pre_exp_norm.weight", (h,), f32, _zero_payload((h,), f32)),
        ("blk.0.ffn_gate_inp.weight", (e, h), f32, _zero_payload((e, h), f32)),
        ("blk.0.exp_probs_b.bias", (e,), f32, _zero_payload((e,), f32)),
        ("blk.0.ffn_latent_down.weight", (lat, h), q8, _zero_payload((lat, h), q8)),
        ("blk.0.ffn_routed_norm.weight", (lat,), f32, _zero_payload((lat,), f32)),
        ("blk.0.ffn_latent_up.weight", (h, lat), q8, _zero_payload((h, lat), q8)),
        ("blk.0.ffn_up_shexp.weight", (inter, h), q8, _zero_payload((inter, h), q8)),
        ("blk.0.ffn_down_shexp.weight", (h, inter), q8, _zero_payload((h, inter), q8)),
        ("blk.0.ffn_up_exps.weight", (e, inter, lat), mxfp4, _zero_payload((e, inter, lat), mxfp4)),
        ("blk.0.ffn_down_exps.weight", (e, lat, inter), mxfp4, _zero_payload((e, lat, inter), mxfp4)),
    ]


def test_draft_only_mtp_gguf_plan_pack_and_bf16_float_draft(tmp_path: Path) -> None:
    """Draft-only quantized and all-BF16 MTP GGUFs plan, validate, and pack without base vision shards."""
    base = _nemochonk_tiny_base(tmp_path)
    # Include unused token_embd/output (matching ISTA's standalone MXFP4 MTP GGUF) and no vision weights!
    vocab_tensors = [
        ("token_embd.weight", (128, 256), 8, _zero_payload((128, 256), 8)),
        ("output.weight", (128, 256), 8, _zero_payload((128, 256), 8)),
    ]
    mtp_gguf = _write_synthetic_gguf(
        tmp_path / "mtp-mxfp4.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        vocab_tensors + _nemochonk_mtp_block_tensors(1, linear_type=8, expert_type=39),
    )
    prep = prepare_gguf_stream(mtp_gguf, base, skip_base_weights=False)
    assert prep.layout.archive_kind == "draft_only"
    assert prep.layout.is_draft_only is True
    assert prep.base_weight_slices == {}  # Vision weights suppressed automatically!

    cfg = build_prepared_config(prep)
    ql = cfg["quantization_config"]["quantization"]["quantized_layers"]
    assert ql["model.eagle_linear"] == {"quant_algo": "Q8_0"}
    assert ql["model.layers.1.self_attn.wq"] == {"quant_algo": "Q8_0"}
    assert ql["model.layers.1.self_attn.o_proj"] == {"quant_algo": "Q8_0"}
    assert ql["model.layers.1.self_attn.indexer.wq_b"] == {"quant_algo": "Q8_0"}
    assert ql["model.layers.1.mlp.shared_experts.w1"] == {"quant_algo": "Q8_0"}
    assert ql["model.layers.1.mlp.experts.w1"] == {"quant_algo": "MXFP4"}
    assert ql["model.layers.1.mlp.experts.w2"] == {"quant_algo": "MXFP4"}
    assert "model.layers.1.self_attn.indexer.wk" not in ql  # dequant_to_fp=True
    assert "model.layers.1.mlp.routed_expert_down_proj" not in ql  # dequant_to_fp=True
    assert cfg["text_config"]["tie_word_embeddings"] is False

    # Pack standalone MTP GGUF to safetensors dir and check emitted config mirrors quantization_config.
    out_dir = pack_gguf_to_modelopt(mtp_gguf, base, tmp_path / "packed_mtp")
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors").is_file()
    packed_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert packed_cfg["text_config"]["quantization_config"]["quantization"]["quantized_layers"][
        "model.eagle_linear"
    ] == {"quant_algo": "Q8_0"}

    # Pure BF16 draft-only GGUF (no output.weight, no quantized layers) must NOT fail, set tie=True,
    # or miss its own cache sentinel.
    bf16_gguf = _write_synthetic_gguf(
        tmp_path / "mtp-bf16.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        _nemochonk_mtp_block_tensors(1, linear_type=30, expert_type=30),
    )
    prep_bf16 = prepare_gguf_stream(
        bf16_gguf, base, skip_base_weights=False, compute_fingerprint=True
    )
    assert prep_bf16.layout.is_draft_only
    cfg_bf16 = build_prepared_config(prep_bf16)
    assert "quantization_config" not in cfg_bf16
    assert cfg_bf16["text_config"]["tie_word_embeddings"] is False
    bf16_packed = pack_gguf_to_modelopt(bf16_gguf, base, tmp_path / "packed_bf16")
    assert writer_mod._sentinel_matches(
        bf16_packed, prep_bf16.fingerprint, expect_quantized=False
    )

    # Multi-block i>0 nextn.eh_proj must raise explicitly instead of fabricating nonexistent names.
    bad_multi_gguf = _write_synthetic_gguf(
        tmp_path / "bad-multi.gguf",
        _nemochonk_tiny_metadata(total_blocks=3, nextn=2),
        _nemochonk_mtp_block_tensors(1) + _nemochonk_mtp_block_tensors(2),
    )
    with pytest.raises(ValueError, match="single root input projection"):
        prepare_gguf_stream(bad_multi_gguf, base, skip_base_weights=True)

    # shortcut_moe=False rejects unexpected ffn_pre_exp_norm.weight loudly.
    base_no_sc = _nemochonk_tiny_base(tmp_path / "nosc", shortcut_moe=False)
    with pytest.raises(ValueError, match="shortcut_moe=False"):
        prepare_gguf_stream(mtp_gguf, base_no_sc, skip_base_weights=True)


def test_packed_mistral_params_mtp_roundtrips_through_stock_vllm_get_config(
    tmp_path: Path,
) -> None:
    """Packing a Mistral params.json MTP GGUF reloads cleanly via stock vLLM get_config('auto')."""
    try:
        from vllm.transformers_utils.config import get_config
        from vllm.transformers_utils.configs.mistral import get_mistral5_mtp_config
    except ImportError:
        pytest.skip("vLLM Mistral5Config not available in this vLLM version")

    # Build a minimal Mistral-native params.json base (with vendor converted + vision_encoder).
    params_dir = tmp_path / "mistral_base"
    params_dir.mkdir()
    params = {
        "dim": 256,
        "n_layers": 2,
        "head_dim": 64,
        "v_head_dim": 64,
        "hidden_dim": 256,
        "n_heads": 4,
        "n_kv_heads": 2,
        "norm_eps": 1e-6,
        "vocab_size": 128,
        "tied_embeddings": False,
        "max_position_embeddings": 4096,
        "rope_theta": 10000.0,
        "nope": "nope",
        "hybrid_layer_pattern": "*E",
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "converted": {"PackMxfp4RoutedExperts": True},
        "gdp": {
            "n_qk_heads": 4,
            "n_v_heads": 4,
            "qk_head_dim": 64,
            "v_head_dim": 64,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": 2,
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 2,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            },
        },
        "moe": {
            "route_every_n": 1,
            "first_k_dense_replace": 0,
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "routed_scale": 1.0,
            "expert_hidden_dim": 256,
            "expert_latent_dim": 256,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "num_shared_experts": 1,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "score",
        },
        "dsa": {
            "topk": 64,
            "n_heads": 2,
            "head_dim": 64,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "sharing": "full,off",
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": True,
            "dsa": {
                "topk": 64,
                "n_heads": 2,
                "head_dim": 64,
                "rope_head_dim": 0,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
        "vision_encoder": {
            "image_token_id": 10,
            "hidden_size": 64,
            "num_channels": 3,
            "image_size": 64,
            "max_image_size": 64,
            "patch_size": 16,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        },
    }
    (params_dir / "params.json").write_text(json.dumps(params), encoding="utf-8")

    mtp_gguf = _write_synthetic_gguf(
        tmp_path / "mtp-mistral.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        _nemochonk_mtp_block_tensors(1, linear_type=8, expert_type=39),
    )
    out_dir = pack_gguf_to_modelopt(mtp_gguf, params_dir, tmp_path / "packed_mistral_mtp")
    assert (out_dir / "params.json").is_file()
    assert (out_dir / "consolidated.safetensors").is_file()

    # Reload through real stock vLLM get_config(..., config_format="auto") + get_mistral5_mtp_config!
    reloaded = get_config(str(out_dir), trust_remote_code=False, config_format="auto")
    assert reloaded.model_type == "mistral5"
    mtp_cfg = get_mistral5_mtp_config(reloaded.get_text_config())
    assert mtp_cfg.model_type == "mistral5_mtp"
    assert mtp_cfg.architectures == ["Mistral5MTP"]
    qcfg = getattr(mtp_cfg, "quantization_config", None)
    assert isinstance(qcfg, dict) and qcfg.get("quant_method") == "modelopt"
    assert qcfg["quantization"]["quantized_layers"]["model.eagle_linear"] == {"quant_algo": "Q8_0"}

    # Combined multimodal Mistral 5 pack (with vision_encoder preserved in params.json) must ALSO
    # retain Ora's quantization_config on text_config and get_mistral5_mtp_config!
    import safetensors.torch as st_torch

    st_torch.save_file(
        {"vision_encoder.patch_conv.weight": torch.zeros((4, 4), dtype=torch.bfloat16)},
        str(params_dir / "consolidated.safetensors"),
    )
    comb_gguf = _write_synthetic_gguf(
        tmp_path / "combined-mistral.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        _nemochonk_backbone_tensors() + _nemochonk_mtp_block_tensors(1, linear_type=8, expert_type=39),
    )
    comb_dir = pack_gguf_to_modelopt(comb_gguf, params_dir, tmp_path / "packed_mistral_combined")
    comb_reloaded = get_config(str(comb_dir), trust_remote_code=False, config_format="auto")
    assert getattr(comb_reloaded, "vision_config", None) is not None
    comb_text = comb_reloaded.get_text_config()
    comb_mtp = get_mistral5_mtp_config(comb_text)
    comb_qcfg = getattr(comb_mtp, "quantization_config", None)
    assert isinstance(comb_qcfg, dict) and comb_qcfg.get("quant_method") == "modelopt"
    assert comb_qcfg["quantization"]["quantized_layers"]["model.eagle_linear"] == {"quant_algo": "Q8_0"}

    # Packing a 1-block MTP GGUF against a base declaring mtp.n_layers=2 must fail loudly at pack time.
    two_layer_dir = tmp_path / "mistral_params_2mtp"
    two_layer_dir.mkdir()
    params2 = json.loads(json.dumps(params))
    params2["mtp"]["n_layers"] = 2
    (two_layer_dir / "params.json").write_text(json.dumps(params2), encoding="utf-8")
    with pytest.raises(ValueError, match="declares 2 MTP draft layer"):
        pack_gguf_to_modelopt(mtp_gguf, two_layer_dir, tmp_path / "packed_bad_2mtp")

    # Header-only raw .gguf draft reserve must match packed recipe reserve byte-for-byte (MXFP4)
    # and reserve exact BF16 stock bytes for an all-float draft!
    from ora_vllm.plugin.moe.draft_reserve import estimate_draft_moe_reserve_bytes

    raw_hf = SimpleNamespace(_ora_gguf_path=str(mtp_gguf), _ora_base_dir=str(params_dir), _ora_rope_layout="auto")
    raw_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model=str(params_dir)),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=SimpleNamespace(model=str(params_dir)),
            draft_model_config=SimpleNamespace(model=str(mtp_gguf), hf_config=raw_hf, hf_text_config=raw_hf),
            draft_tensor_parallel_size=1,
        ),
    )
    packed_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model=str(params_dir)),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=SimpleNamespace(model=str(params_dir)),
            draft_model_config=SimpleNamespace(model=str(out_dir), hf_config=mtp_cfg, hf_text_config=mtp_cfg),
            draft_tensor_parallel_size=1,
        ),
    )
    raw_w, raw_e, raw_s = estimate_draft_moe_reserve_bytes(raw_vcfg)
    pk_w, pk_e, pk_s = estimate_draft_moe_reserve_bytes(packed_vcfg)
    assert raw_w > 0 and raw_w == pk_w and raw_e == pk_e and raw_s == 0 and pk_s == 0

    bf16_mtp_gguf = _write_synthetic_gguf(
        tmp_path / "mtp-mistral-bf16.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        _nemochonk_mtp_block_tensors(1, linear_type=30, expert_type=30),
    )
    bf16_hf = SimpleNamespace(_ora_gguf_path=str(bf16_mtp_gguf), _ora_base_dir=str(params_dir), _ora_rope_layout="auto")
    bf16_vcfg = SimpleNamespace(
        model_config=SimpleNamespace(model=str(params_dir)),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="mtp",
            target_model_config=SimpleNamespace(model=str(params_dir)),
            draft_model_config=SimpleNamespace(model=str(bf16_mtp_gguf), hf_config=bf16_hf, hf_text_config=bf16_hf),
            draft_tensor_parallel_size=1,
        ),
    )
    bw, be, bs = estimate_draft_moe_reserve_bytes(bf16_vcfg)
    assert bw == 0 and be == 0 and bs == 2 * 2 * 256 * 256 * 2


def test_combined_gguf_pre_read_filtering_and_missing_draft_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-read filtering skips unused backbone/vocab reads; backbone-only GGUF fails loudly for draft."""
    from vllm.config.load import LoadConfig

    base = _nemochonk_tiny_base(tmp_path)
    combined_gguf = _write_synthetic_gguf(
        tmp_path / "combined.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        _nemochonk_backbone_tensors() + _nemochonk_mtp_block_tensors(1),
    )
    prep = prepare_gguf_stream(combined_gguf, base, skip_base_weights=True)
    assert prep.layout.archive_kind == "backbone_and_draft"

    # Instrument read_tensor_bytes to prove skipped backbone and vocab tensors are NEVER read!
    read_names: list[str] = []
    orig_read = writer_mod.read_tensor_bytes

    def _spy_read(rec, *, fh=None):
        read_names.append(rec.name)
        return orig_read(rec, fh=fh)

    monkeypatch.setattr(writer_mod, "read_tensor_bytes", _spy_read)
    yielded: set[str] = set()
    draft_items = list(
        iter_prepared_tensors(
            prep,
            consumer_filter=lambda c: c in ("draft", "shared"),
            name_filter=lambda n: n.startswith("mtp_"),
            yielded_names_out=yielded,
        )
    )
    assert len(draft_items) == 27
    assert all(not r.startswith("blk.0.") for r in read_names)
    assert "token_embd.weight" not in read_names
    assert "output.weight" not in read_names
    assert "mtp_linear.weight" in yielded
    assert "mtp_layers.0.shortcut_moe_pre_norm.weight" in yielded

    # Backbone-only archive MUST fail loudly when OraGGUFModelLoader loads runner='draft'.
    bb_gguf = _write_synthetic_gguf(
        tmp_path / "backbone_only.gguf",
        _nemochonk_tiny_metadata(total_blocks=1, nextn=0),
        _nemochonk_backbone_tensors(),
    )
    loader = gd.OraGGUFModelLoader(LoadConfig(load_format="ora_gguf"))
    fake_draft_mc = SimpleNamespace(
        model=str(bb_gguf),
        runner="draft",
        revision=None,
        hf_config=SimpleNamespace(
            _ora_gguf_path=str(bb_gguf),
            _ora_base_dir=str(base),
            _ora_rope_layout="auto",
        ),
    )

    class _DummyMTP(torch.nn.Module):
        def is_checkpoint_tensor_used(self, name: str) -> bool:
            return name.startswith("mtp_")

        def load_weights(self, weights):
            return {"model.embed_tokens.weight", "lm_head.weight"}

    with pytest.raises(ValueError, match="contains no MTP/draft tensors"):
        loader.load_weights(_DummyMTP(), fake_draft_mc)  # type: ignore[arg-type]

    # Standalone non-MTP full-model .gguf draft (distinct from target) streams backbone tensors cleanly.
    class _DummyStandaloneDraft(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
            self.seen: list[str] = []

        def load_weights(self, weights):
            for name, _ in weights:
                self.seen.append(name)
            return {"p"}

    standalone_draft = _DummyStandaloneDraft()
    fake_ar_draft_mc = SimpleNamespace(
        model=str(bb_gguf),
        runner="draft",
        revision=None,
        hf_config=SimpleNamespace(
            model_type="mistral5",
            _ora_gguf_path=str(bb_gguf),
            _ora_base_dir=str(base),
            _ora_rope_layout="auto",
        ),
    )
    monkeypatch.delenv("ORA_GGUF_MODEL_PATH", raising=False)
    loader.load_weights(standalone_draft, fake_ar_draft_mc)  # type: ignore[arg-type]
    assert any("layers.0." in n for n in standalone_draft.seen)

    # Archive with 1 MTP block vs draft model expecting 2 layers must fail loudly (no uninitialized layer 2).
    fake_two_layer_mc = SimpleNamespace(
        model=str(combined_gguf),
        runner="draft",
        revision=None,
        hf_config=SimpleNamespace(
            model_type="mistral5_mtp",
            num_hidden_layers=2,
            _ora_gguf_path=str(combined_gguf),
            _ora_base_dir=str(base),
            _ora_rope_layout="auto",
        ),
    )
    with pytest.raises(ValueError, match="provides 1 draft layer"):
        loader.load_weights(_DummyMTP(), fake_two_layer_mc)  # type: ignore[arg-type]

    # Runtime parameter-level completeness rejects drafts leaving a plain parameter unloaded.
    class _IncompleteMTP(torch.nn.Module):
        has_own_embed_tokens = False
        has_own_lm_head = False

        def __init__(self):
            super().__init__()
            self.norm = torch.nn.Parameter(torch.zeros(4), requires_grad=False)

        def is_checkpoint_tensor_used(self, name: str) -> bool:
            return name.startswith("mtp_")

        def load_weights(self, weights):
            for _ in weights:
                pass
            return {"model.embed_tokens.weight", "lm_head.weight"}

    fake_one_layer_mc = SimpleNamespace(
        model=str(combined_gguf),
        runner="draft",
        revision=None,
        hf_config=SimpleNamespace(
            model_type="mistral5_mtp",
            num_hidden_layers=1,
            _ora_gguf_path=str(combined_gguf),
            _ora_base_dir=str(base),
            _ora_rope_layout="auto",
        ),
    )
    with pytest.raises(RuntimeError, match="runtime parameters unloaded"):
        loader.load_weights(_IncompleteMTP(), fake_one_layer_mc)  # type: ignore[arg-type]


def test_gguf_config_parser_stashes_path_on_text_config_for_deepcopy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_ora_gguf_path survives deep-copying hf_cfg.text_config (including get_mistral5_mtp_config)."""
    from transformers import PreTrainedConfig

    base = _nemochonk_tiny_base(tmp_path)
    mtp_gguf = _write_synthetic_gguf(
        tmp_path / "mtp-mxfp4.gguf",
        _nemochonk_tiny_metadata(total_blocks=2, nextn=1),
        _nemochonk_mtp_block_tensors(1),
    )
    monkeypatch.setenv("ORA_GGUF_BASE_MODEL", str(base))
    parser = gd.OraGGUFConfigParser()
    # 1. Dict text_config fallback (e.g. generic AutoConfig) does not crash and stashes on root.
    _cfg_dict, hf_cfg_plain = parser.parse(mtp_gguf, trust_remote_code=False)
    assert getattr(hf_cfg_plain, "_ora_gguf_path", None) == str(mtp_gguf)

    # 2. PreTrainedConfig with nested PreTrainedConfig text_config (Mistral/vLLM multimodal wrapper).
    import vllm.transformers_utils.config as vllm_cfg_mod

    nested_text = PreTrainedConfig(
        model_type="mistral5",
        num_hidden_layers=1,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": 64, "n_heads": 2, "head_dim": 64, "fp8_indexer": True},
        },
    )
    nested_root = PreTrainedConfig(model_type="pixtral", text_config=nested_text)
    monkeypatch.setattr(vllm_cfg_mod, "get_config", lambda *_a, **_kw: nested_root)
    _cfg_dict2, hf_cfg = parser.parse(mtp_gguf, trust_remote_code=False)
    assert getattr(hf_cfg, "_ora_gguf_path", None) == str(mtp_gguf)
    assert getattr(hf_cfg.text_config, "_ora_gguf_path", None) == str(mtp_gguf)

    draft_cfg = copy.deepcopy(hf_cfg.text_config)
    assert getattr(draft_cfg, "_ora_gguf_path", None) == str(mtp_gguf)
    assert getattr(draft_cfg, "_ora_base_dir", None) == str(base)
    assert isinstance(draft_cfg.quantization_config, dict)
    assert draft_cfg.quantization_config["quantized_layers"]["model.eagle_linear"] == {
        "quant_algo": "Q8_0"
    }


def test_cli_serve_supports_all_four_raw_and_packed_mtp_pairings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ora-vllm serve generates exact vLLM commands for all 4 raw/packed target x MTP pairings."""
    base = _nemochonk_tiny_base(tmp_path)
    raw_target = tmp_path / "target.gguf"
    raw_target.write_bytes(b"GGUF")
    raw_draft = tmp_path / "mtp.gguf"
    raw_draft.write_bytes(b"GGUF")
    packed_target = tmp_path / "packed_target"
    packed_target.mkdir()
    (packed_target / "config.json").write_text("{}", encoding="utf-8")
    packed_draft = tmp_path / "packed_draft"
    packed_draft.mkdir()
    (packed_draft / "config.json").write_text("{}", encoding="utf-8")

    # 1. Raw target + raw draft (also merging explicit draft_load_config without load_format)
    rc = _cmd_serve([
        str(raw_target),
        "--base-model",
        str(base),
        "--print-command",
        "--speculative-config",
        json.dumps({
            "method": "mtp",
            "model": str(raw_draft),
            "num_speculative_tokens": 3,
            "draft_load_config": {"device": "cuda"},
        }),
    ])
    assert rc == 0
    out1 = capsys.readouterr().out
    assert "--config-format ora_gguf" in out1 and "--load-format ora_gguf" in out1
    assert '"device":"cuda"' in out1 and '"load_format":"ora_gguf"' in out1

    # 2. Raw target + packed draft
    rc = _cmd_serve([
        str(raw_target),
        "--base-model",
        str(base),
        "--print-command",
        "--speculative-config",
        json.dumps({"method": "mtp", "model": str(packed_draft), "num_speculative_tokens": 3}),
    ])
    assert rc == 0
    out_rp = capsys.readouterr().out
    assert "--config-format ora_gguf" in out_rp and "--load-format ora_gguf" in out_rp
    assert "draft_load_config" not in out_rp

    # 3. Packed target + raw .gguf draft (including -sc alias, --config-format auto, and stale ORA_GGUF_MODEL_PATH!)
    monkeypatch.setenv("ORA_GGUF_MODEL_PATH", str(raw_target))
    rc = _cmd_serve([
        str(packed_target),
        "--base-model",
        str(base),
        "--print-command",
        "--config-format",
        "auto",
        "-sc",
        json.dumps({"method": "mtp", "model": str(raw_draft), "num_speculative_tokens": 3}),
    ])
    assert rc == 0
    out2 = capsys.readouterr().out
    assert f"ORA_GGUF_BASE_MODEL={base}" in out2
    assert "-u ORA_GGUF_MODEL_PATH" in out2
    assert "ORA_GGUF_MODEL_PATH=" not in out2
    assert "--config-format ora_gguf" in out2
    assert "--load-format ora_gguf" not in out2
    assert '"draft_load_config":{"load_format":"ora_gguf"}' in out2

    # 3b. Packed target + --spec-model and dotted --speculative-config.model raw .gguf draft
    # verified directly through stock vLLM's FlexibleArgumentParser!
    import shlex

    def _parse_printed_vllm_serve(printed: str):
        toks = shlex.split(printed)
        serve_idx = toks.index("serve")
        serve_args = toks[serve_idx + 1 :]
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.platforms import current_platform
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        ap = FlexibleArgumentParser()
        if getattr(current_platform, "device_type", ""):
            AsyncEngineArgs.add_cli_args(ap)
        else:
            # GPU-less CI runner: register exact options so FlexibleArgumentParser still runs
            # stock dotted-argument folding (--speculative-config.* -> trailing JSON) without
            # instantiating DeviceConfig().
            ap.add_argument("--model", type=str)
            ap.add_argument("--tokenizer", type=str, default=None)
            ap.add_argument("--config-format", type=str, default="auto")
            ap.add_argument("--load-format", type=str, default="auto")
            ap.add_argument("-sc", "--speculative-config", type=json.loads, default=None)
            ap.add_argument("--spec-model", type=str, default=None)
        return ap.parse_args(["--model", serve_args[0], *serve_args[1:]])

    rc = _cmd_serve([
        str(packed_target),
        "--base-model",
        str(base),
        "--print-command",
        "--spec-model",
        str(raw_draft),
    ])
    assert rc == 0
    out2b = capsys.readouterr().out
    assert "--config-format ora_gguf" in out2b
    assert '"draft_load_config":{"load_format":"ora_gguf"}' in out2b

    rc = _cmd_serve([
        str(packed_target),
        "--base-model",
        str(base),
        "--print-command",
        "--speculative-config.model",
        str(raw_draft),
    ])
    assert rc == 0
    out2c = capsys.readouterr().out
    assert "--speculative-config.draft_load_config.load_format ora_gguf" in out2c

    # Raw target + trailing --config-format auto must still parse as config_format="ora_gguf"!
    rc = _cmd_serve([
        str(raw_target),
        "--base-model",
        str(base),
        "--print-command",
        "--config-format",
        "auto",
    ])
    assert rc == 0
    out_raw_cf = capsys.readouterr().out

    try:
        from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: F401
        from vllm.utils.argparse_utils import FlexibleArgumentParser  # noqa: F401
    except ImportError:
        pass
    else:
        for printed in (out2, out2b, out2c):
            ns = _parse_printed_vllm_serve(printed)
            assert ns.config_format == "ora_gguf"
            dlc = (ns.speculative_config or {}).get("draft_load_config") or {}
            assert dlc.get("load_format") == "ora_gguf", f"Lost draft load_format in {ns.speculative_config}"
        ns_raw = _parse_printed_vllm_serve(out_raw_cf)
        assert ns_raw.config_format == "ora_gguf"

    # 4. Packed target + packed draft -> plain stock vLLM serve (no ora_gguf format injection).
    rc = _cmd_serve([
        str(packed_target),
        "--print-command",
        "--speculative-config",
        json.dumps({"method": "mtp", "model": str(packed_draft), "num_speculative_tokens": 3}),
    ])
    assert rc == 0
    out3 = capsys.readouterr().out
    assert "--config-format ora_gguf" not in out3
    assert "--load-format ora_gguf" not in out3
    assert "-u ORA_GGUF_MODEL_PATH" in out3
