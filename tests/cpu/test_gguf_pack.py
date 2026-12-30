"""CPU tests for GGUF architecture layouts, writer parity, and DeepSeek-V4.1 Engram conversion."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from ora_vllm.kernels.formats.gguf.exact_wire import (
    EXACT_WIRE_SPECS,
)
from ora_vllm.kernels.formats.schemas import (
    BLOCK_QUANT_FORMATS,
)


def test_direct_gguf_stream_parity_with_packed_checkpoint() -> None:
    """Streaming a raw .gguf yields exact config and tensor parity with a packed ModelOpt dir."""
    raw_env = os.environ.get("ORA_TEST_GGUF", "").strip()
    packed_env = os.environ.get("ORA_TEST_PACKED_DIR", "").strip()
    if not (raw_env and packed_env):
        pytest.skip("Set ORA_TEST_GGUF and ORA_TEST_PACKED_DIR to run checkpoint parity test")
    raw_gguf = Path(raw_env)
    packed_dir = Path(packed_env)
    if not (raw_gguf.is_file() and packed_dir.is_dir()):
        pytest.skip("Configured GGUF / packed directory not present")

    from safetensors import safe_open

    from ora_vllm.plugin.gguf_pack import (
        build_prepared_config,
        iter_prepared_tensors,
        prepare_gguf_stream,
    )

    prep = prepare_gguf_stream(raw_gguf, packed_dir, skip_base_weights=True)
    stream_cfg = build_prepared_config(prep)
    packed_cfg = json.loads((packed_dir / "config.json").read_text(encoding="utf-8"))
    assert stream_cfg["quantization_config"]["quantization"]["quantized_layers"] == (
        packed_cfg["quantization_config"]["quantization"]["quantized_layers"]
    )
    assert stream_cfg["quantization_config"]["gguf_embeddings"] == (
        packed_cfg["quantization_config"]["gguf_embeddings"]
    )

    # Verify bit-exact tensor equality on a representative subset of streamed tensors (including RoPE-unpermuted q/k!)
    idx = json.loads((packed_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    check_keys = {
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.gate_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "lm_head.weight",
    }
    checked = 0
    for name, tensor in iter_prepared_tensors(prep):
        if name in check_keys:
            with safe_open(str(packed_dir / wm[name]), framework="pt", device="cpu") as f:
                ref = f.get_tensor(name)
            assert tensor.dtype == ref.dtype, f"{name}: dtype {tensor.dtype} != {ref.dtype}"
            assert tensor.shape == ref.shape, f"{name}: shape {tensor.shape} != {ref.shape}"
            assert torch.equal(tensor, ref), f"{name}: streamed bytes differ from packed safetensors"
            checked += 1
            if checked == len(check_keys):
                break
    assert checked == len(check_keys)
    assert set(BLOCK_QUANT_FORMATS) >= set(EXACT_WIRE_SPECS) | {"Q8_0", "Q2_0"}


def test_nemochonk_inverse_transforms_roundtrip() -> None:
    """Verify Mistral 5 NemoChonk GGUF inverse transforms invert llama.cpp forward transforms."""
    from ora_vllm.plugin.gguf_pack.arch import (
        _inv_read_logit,
        _inv_reorder_updates_perm,
        _inv_ssm_a,
        _inv_write_logit,
        _make_inv_retention_logit,
        _make_split_ssm_conv1d,
    )

    # 1. Wide residual read / write / retention logits
    read_logit = torch.tensor([-1.5, 0.2, 2.3], dtype=torch.float32)
    read_p = torch.sigmoid(read_logit)
    assert torch.allclose(_inv_read_logit(read_p), read_logit, atol=1e-5)

    write_logit = torch.tensor([-0.7, 0.0, 1.8], dtype=torch.float32)
    write_w = 2.0 * torch.sigmoid(write_logit)
    assert torch.allclose(_inv_write_logit(write_w), write_logit, atol=1e-5)

    max_forget = 0.1
    ret_logit = torch.tensor([-0.8, 0.4, 1.2], dtype=torch.float32)
    ret_mat = torch.diag(1.0 - max_forget * torch.sigmoid(-ret_logit))
    inv_ret = _make_inv_retention_logit(max_forget)(ret_mat)
    assert torch.allclose(inv_ret, ret_logit, atol=1e-5)

    # 2. GDP decay A_log = log(-ssm_a)
    a_log = torch.tensor([-4.2, -0.5, 2.1, 5.0], dtype=torch.float32)
    ssm_a = -torch.exp(a_log)
    assert torch.allclose(_inv_ssm_a(ssm_a), a_log, atol=1e-5)

    # 3. _reorder_updates inverse permutation on (H, U, D) -> (U, H, D)
    h_cnt, u_cnt, d_cnt = 4, 3, 2
    orig = torch.arange(h_cnt * u_cnt * d_cnt, dtype=torch.float32).reshape(h_cnt, u_cnt, d_cnt)
    gguf_flat = orig.transpose(0, 1).reshape(h_cnt * u_cnt * d_cnt)
    inv_perm = _inv_reorder_updates_perm(h_cnt, u_cnt, d_cnt)
    assert torch.equal(gguf_flat[inv_perm], orig.reshape(-1))

    # 4. ssm_conv1d split + inverse perm + unsqueeze(1)
    q_dim, k_dim, v_dim, conv_k = 6, 4 * 3 * 2, 4 * 3 * 2, 4
    q_orig = torch.randn(q_dim, conv_k)
    k_orig = torch.randn(h_cnt, u_cnt, d_cnt, conv_k)
    v_orig = torch.randn(h_cnt, u_cnt, d_cnt, conv_k)
    gguf_conv = torch.cat(
        [
            q_orig,
            k_orig.transpose(0, 1).reshape(k_dim, conv_k),
            v_orig.transpose(0, 1).reshape(v_dim, conv_k),
        ],
        dim=0,
    )
    split_fn = _make_split_ssm_conv1d(
        "model.layers.0.", q_dim, k_dim, v_dim, inv_perm, inv_perm, torch.bfloat16
    )
    parts = dict(split_fn(gguf_conv))
    assert set(parts) == {
        "model.layers.0.self_attn.q_conv1d.weight",
        "model.layers.0.self_attn.k_conv1d.weight",
        "model.layers.0.self_attn.v_conv1d.weight",
    }
    assert torch.equal(parts["model.layers.0.self_attn.q_conv1d.weight"], q_orig.to(torch.bfloat16))
    assert torch.equal(
        parts["model.layers.0.self_attn.k_conv1d.weight"],
        k_orig.reshape(k_dim, conv_k).to(torch.bfloat16),
    )
    assert torch.equal(
        parts["model.layers.0.self_attn.v_conv1d.weight"],
        v_orig.reshape(v_dim, conv_k).to(torch.bfloat16),
    )


def test_qkv_mistral_fallback_under_outer_pixtral_mapping() -> None:
    """QKVParallelLinear resolves Mistral wq/wk/wv when outer wrapper exposes q_proj/k_proj/v_proj."""
    from vllm.model_executor.layers.linear import QKVParallelLinear

    from ora_vllm.plugin.recipe import HummingBlockSpec, UnquantizedSpec, resolve_dense_specs

    class _FakeQKV(QKVParallelLinear):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    full_cfg = {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "language_model.model.layers.3.self_attn.wq": {"quant_algo": "Q8_0"},
            },
        },
    }
    specs = resolve_dense_specs(
        full_cfg,
        _FakeQKV(),
        "language_model.model.layers.3.self_attn.qkv_proj",
        is_modelopt=True,
        packed_modules_mapping={"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
    )
    assert specs is not None
    assert [sid for sid, _ in specs] == ["q", "k", "v"]
    assert specs[0][1] == HummingBlockSpec("Q8_0")
    assert isinstance(specs[1][1], UnquantizedSpec)
    assert isinstance(specs[2][1], UnquantizedSpec)


def test_build_output_config_quantized_lm_head_sets_head_dtype_model() -> None:
    """Quantized lm_head rewrites float32 head_dtype -> 'model'; unquantized preserves it."""
    from ora_vllm.plugin.gguf_pack.writer import _build_output_config

    base = {
        "model_type": "pixtral",
        "head_dtype": "float32",
        "text_config": {"model_type": "mistral5", "head_dtype": "float32"},
    }
    out_q = _build_output_config(
        base,
        has_output_weight=True,
        quantized_layers={"a": {"quant_algo": "IQ2_XXS"}},
        gguf_embeddings={"lm_head": {"ggml_type": 21, "ggml_type_name": "IQ3_S", "shape": [262144, 3072]}},
    )
    assert out_q["head_dtype"] == "model"
    assert out_q["text_config"]["head_dtype"] == "model"

    out_fp = _build_output_config(
        base,
        has_output_weight=True,
        quantized_layers={"a": {"quant_algo": "IQ2_XXS"}},
        gguf_embeddings={},
    )
    assert out_fp["head_dtype"] == "float32"
    assert out_fp["text_config"]["head_dtype"] == "float32"


def test_deepseek41_layout_and_packed_modules_mapping() -> None:
    """_DeepseekV41Layout maps native DeepSeek-V4.1 tensors and packed_modules_mapping wins on gate_up_proj."""
    from pathlib import Path

    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    from ora_vllm.plugin.gguf_pack.arch import resolve_arch_layout, validate_planned_checkpoint
    from ora_vllm.plugin.gguf_pack.reader import GgufArchive, GgufTensorRecord
    from ora_vllm.plugin.recipe import ExactWireGgufSpec, resolve_dense_specs

    h, q_r, o_r, o_g, nh, hd, e, inter = 512, 256, 128, 4, 8, 64, 4, 256
    ih, ihd, hc, vocab = 4, 32, 4, 1024
    mix_hc = (2 + hc) * hc
    engram_in = 3 * 4 * 64
    base_cfg = {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "dtype": "bfloat16",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab,
            "hidden_size": h,
            "moe_intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": nh,
            "num_key_value_heads": 1,
            "head_dim": hd,
            "q_lora_rank": q_r,
            "o_lora_rank": o_r,
            "o_groups": o_g,
            "n_routed_experts": e,
            "n_shared_experts": 1,
            "hc_mult": hc,
            "kv_source_layer_ids": [0],
            "index_source_layer_ids": [0, 1],
            "compress_ratios": [2, 2],
            "index_n_heads": ih,
            "index_head_dim": ihd,
            "engram_layer_ids": [1],
            "engram_max_ngram_size": 4,
            "engram_n_heads": 4,
            "engram_head_dim": 64,
        },
        "vision_config": {"num_hidden_layers": 2},
    }
    meta = {
        "general.architecture": "deepseek41",
        "deepseek41.block_count": 2,
        "deepseek41.embedding_length": h,
        "deepseek41.attention.head_count": nh,
        "deepseek41.attention.head_count_kv": 1,
        "deepseek41.attention.key_length": hd,
        "deepseek41.attention.q_lora_rank": q_r,
        "deepseek41.attention.output_lora_rank": o_r,
        "deepseek41.attention.output_group_count": o_g,
        "deepseek41.expert_count": e,
        "deepseek41.expert_feed_forward_length": inter,
        "deepseek41.expert_shared_count": 1,
        "deepseek41.hyper_connection.count": hc,
        "deepseek41.attention.indexer.head_count": ih,
        "deepseek41.attention.indexer.key_length": ihd,
    }
    dummy = Path("/tmp/dummy.gguf")
    recs: dict[str, GgufTensorRecord] = {}

    def _add(name: str, shape: tuple[int, ...], tid: int) -> None:
        recs[name] = GgufTensorRecord(name, shape, tid, dummy, 0, 0)

    _add("token_embd.weight", (vocab, h), 13)  # Q5_K
    _add("output.weight", (vocab, h), 13)
    _add("output_norm.weight", (h,), 0)
    for b in range(2):
        _add(f"blk.{b}.attn_norm.weight", (h,), 0)
        _add(f"blk.{b}.ffn_norm.weight", (h,), 0)
        _add(f"blk.{b}.attn_q_a_norm.weight", (q_r,), 0)
        _add(f"blk.{b}.attn_kv_a_norm.weight", (hd,), 0)
        _add(f"blk.{b}.attn_sinks.weight", (nh,), 0)
        _add(f"blk.{b}.attn_q_a.weight", (q_r, h), 8)  # Q8_0
        _add(f"blk.{b}.attn_kv.weight", (hd, h), 8)
        _add(f"blk.{b}.attn_q_b.weight", (nh * hd, q_r), 13)
        _add(f"blk.{b}.attn_output_a.weight", (o_g, o_r, (nh * hd) // o_g), 13)
        _add(f"blk.{b}.attn_output_b.weight", (h, o_g * o_r), 13)
        _add(f"blk.{b}.hc_attn_fn.weight", (mix_hc, hc * h), 0)
        _add(f"blk.{b}.hc_attn_base.weight", (mix_hc,), 0)
        _add(f"blk.{b}.hc_attn_scale.weight", (3,), 0)
        _add(f"blk.{b}.hc_ffn_fn.weight", (mix_hc, hc * h), 0)
        _add(f"blk.{b}.hc_ffn_base.weight", (mix_hc,), 0)
        _add(f"blk.{b}.hc_ffn_scale.weight", (3,), 0)
        _add(f"blk.{b}.ffn_gate_inp.weight", (e, h), 30)
        _add(f"blk.{b}.exp_probs_b.bias", (e,), 0)
        _add(f"blk.{b}.exp_probs_b_vl.bias", (e,), 0)
        _add(f"blk.{b}.ffn_gate_shexp.weight", (inter, h), 13)
        _add(f"blk.{b}.ffn_up_shexp.weight", (inter, h), 13)
        _add(f"blk.{b}.ffn_down_shexp.weight", (h, inter), 13)
        _add(f"blk.{b}.ffn_gate_exps.weight", (e, inter, h), 41)  # Q1_0
        _add(f"blk.{b}.ffn_up_exps.weight", (e, inter, h), 41)
        _add(f"blk.{b}.ffn_down_exps.weight", (e, h, inter), 41)
        _add(f"blk.{b}.indexer.attn_q_b.weight", (ih * ihd, q_r), 30)
        _add(f"blk.{b}.indexer.proj.weight", (ih, h), 30)
    _add("blk.0.attn_compressor_kv.weight", (hd, h), 30)
    _add("blk.0.attn_compressor_gate.weight", (hd, h), 30)
    _add("blk.0.attn_compressor_norm.weight", (hd,), 0)
    _add("blk.0.indexer.attn_k.weight", (ihd, hd), 30)
    _add("blk.0.indexer.k_norm.weight", (ihd,), 0)
    _add("blk.1.engram_kv.weight", ((hc + 1) * h, engram_in), 13)
    _add("blk.1.engram_gate.weight", (hc, h), 0)

    arch = GgufArchive(shards=(dummy,), metadata=meta, tensors=recs)
    layout = resolve_arch_layout(arch, base_cfg)
    plans = {k: layout.plan_tensor(r) for k, r in recs.items()}
    ql, emb = validate_planned_checkpoint(arch, layout, plans)
    assert ql["layers.0.ffn.experts.w1"] == {"quant_algo": "Q1_0"}
    assert ql["layers.0.ffn.shared_experts.w1"] == {"quant_algo": "Q5_K"}
    assert ql["layers.0.ffn.shared_experts.down_proj"] == {"quant_algo": "Q5_K"}
    assert "layers.0.attn.wo_a" not in ql  # dequant_to_fp for torch.bmm
    assert set(emb) == {"model.embed_tokens", "lm_head"}

    # Verify engram_gate splits exact bf16*bf16 products bit-identically into (q_weight, k_weight)
    q_orig = torch.randn(hc, h, dtype=torch.bfloat16)
    k_orig = torch.randn(hc, h, dtype=torch.bfloat16)
    g_in = q_orig.float() * k_orig.float()
    split_fn = plans["blk.1.engram_gate.weight"].fp_transform
    assert split_fn is not None
    parts = dict(split_fn(g_in))
    assert torch.equal(
        parts["layers.1.engram.q_weight"].float() * parts["layers.1.engram.k_weight"].float(),
        g_in,
    )

    # Verify packed_modules_mapping resolves shared_experts gate_up_proj -> w1/w3
    class _FakeMerged(MergedColumnParallelLinear):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.output_sizes = [inter, inter]

    full_cfg = {"quant_method": "modelopt", "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": ql}}
    specs = resolve_dense_specs(
        full_cfg,
        _FakeMerged(),
        "language_model.model.layers.0.ffn.shared_experts.gate_up_proj",
        is_modelopt=True,
        packed_modules_mapping={"gate_up_proj": ["w1", "w3"]},
    )
    assert specs == [("0", ExactWireGgufSpec("Q5_K")), ("1", ExactWireGgufSpec("Q5_K"))]


def test_engram_converter_cpu_parity_and_quant_selection() -> None:
    """IQ4_NL -> (fp8/mxfp4, ue8m0) converter matches vLLM _engram_lookup_kernel decode math."""
    from ora_vllm.kernels.formats._specs import IQ4_NL
    from ora_vllm.plugin.gguf_pack.engram import convert_gguf_engram_chunk, resolve_engram_embed_quant

    assert resolve_engram_embed_quant(
        "auto", total_rows=768_022_850, dim=256, available_ram_bytes=450 * 1024**3, supports_mxfp4=True
    ) == "fp8"
    assert resolve_engram_embed_quant(
        "auto", total_rows=768_022_850, dim=256, available_ram_bytes=180 * 1024**3, supports_mxfp4=True
    ) == "mxfp4"
    # With MoE offload headroom, 310 GiB available is below fp8 (~189 GiB) + 96 GiB + 90 GiB MoE -> mxfp4
    assert resolve_engram_embed_quant(
        "auto",
        total_rows=768_022_850,
        dim=256,
        available_ram_bytes=310 * 1024**3,
        extra_host_bytes=90 * 1024**3,
        supports_mxfp4=True,
    ) == "mxfp4"
    with pytest.raises(RuntimeError, match="packed_fp4"):
        resolve_engram_embed_quant("mxfp4", supports_mxfp4=False)
    with pytest.raises(RuntimeError, match="Insufficient host RAM"):
        resolve_engram_embed_quant(
            "auto", total_rows=768_022_850, dim=256, available_ram_bytes=100 * 1024**3, supports_mxfp4=False
        )

    g = torch.Generator(device="cpu").manual_seed(17)
    rows, dim = 64, 256
    raw = torch.randint(0, 256, (rows, dim // 32, 18), dtype=torch.uint8, generator=g)
    raw[:, :, 0:2] = torch.tensor([0x00, 0x2C], dtype=torch.uint8)  # fp16 = 0.0625
    # Zero out one row to test zero-block handling (scale byte 0 -> 0.0)
    raw[0, :, :] = 0
    raw_2d = raw.reshape(rows, -1)
    ref = IQ4_NL.dequantize({"blocks": raw_2d}, shape=(rows, dim))

    for mode, tol in (("fp8", 0.03), ("mxfp4", 0.13)):
        qw, qs = convert_gguf_engram_chunk(raw_2d, "IQ4_NL", dim, mode)
        assert (qs[0] == 0).all()
        scale = (qs.to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=-1)
        if mode == "fp8":
            dec = qw.to(torch.float32) * scale
        else:
            nibs = torch.stack([(qw & 0xF).to(torch.int32), ((qw >> 4) & 0xF).to(torch.int32)], dim=-1).reshape(rows, dim)
            e = (nibs & 0x7) >> 1
            m = (nibs & 0x1).float()
            pow2 = ((e - 2 + 127) << 23).view(torch.float32)
            mag = torch.where(e == 0, m * 0.5, (2.0 + m) * pow2)
            dec = torch.where((nibs & 0x8) != 0, -mag, mag) * scale
        assert torch.equal(dec[0], torch.zeros(dim))
        rel = float((dec - ref).norm() / ref.norm())
        assert rel < tol, f"{mode}: rel_L2={rel}"


def test_engram_gate_exact_bf16_pair_factorization() -> None:
    """_make_split_engram_gate recovers exact FP32 products of arbitrary BF16 (q, k) pairs."""
    from ora_vllm.plugin.gguf_pack.arch import _make_split_engram_gate

    g = torch.Generator(device="cpu").manual_seed(42)
    q_orig = (torch.randn(4, 512, generator=g) * 0.7).to(torch.bfloat16)
    k_orig = (torch.randn(4, 512, generator=g) * 1.3).to(torch.bfloat16)
    prod = q_orig.float() * k_orig.float()
    out = dict(_make_split_engram_gate("layers.1.")(prod))
    q_rec = out["layers.1.engram.q_weight"]
    k_rec = out["layers.1.engram.k_weight"]
    assert q_rec.dtype == torch.bfloat16 and k_rec.dtype == torch.bfloat16
    assert torch.equal(q_rec.float() * k_rec.float(), prod)


def test_writer_rejects_engram_pack_and_finds_consolidated_base_index(tmp_path: Path) -> None:
    """Engram models reject `pack` with a clear error; consolidated.safetensors.index.json is resolved."""
    import json

    from ora_vllm.plugin.gguf_pack.writer import _needed_base_shard_names, _reject_engram_pack

    class _FakePrep:
        base_config = {"text_config": {"engram_layer_ids": [1, 14]}}

    with pytest.raises(NotImplementedError, match="ora-vllm serve"):
        _reject_engram_pack(_FakePrep())  # type: ignore[arg-type]

    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"vision_tower.w": "consolidated-00001.safetensors", "lm.w": "consolidated-00002.safetensors"}}),
        encoding="utf-8",
    )
    assert _needed_base_shard_names(tmp_path, ("vision_tower.",)) == ["consolidated-00001.safetensors"]


def test_engram_stream_error_does_not_deadlock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Injected conversion failure during Engram streaming must raise promptly instead of hanging."""
    from ora_vllm.kernels.formats._specs import IQ4_NL
    from ora_vllm.plugin.gguf_pack import engram
    from ora_vllm.plugin.gguf_pack.reader import GgufTensorRecord

    rows, dim = 32, 256
    row_bytes = (dim // 32) * 18
    p = tmp_path / "engram.gguf"
    p.write_bytes(b"\x00" * (rows * row_bytes))
    rec = GgufTensorRecord(
        name="per_layer_token_embd.weight",
        shape_hf=(rows, dim),
        ggml_type=int(IQ4_NL.ggml_type),
        shard_path=p,
        data_offset=0,
        nbytes=rows * row_bytes,
    )

    class _FakeEmb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty((rows, dim), dtype=torch.float8_e4m3fn), requires_grad=False)
            self.weight_scale_inv = torch.nn.Parameter(torch.empty((rows, dim // 32), dtype=torch.uint8), requires_grad=False)

    class _FakeEngram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_hash_index = 0
            self.embed_tokens = _FakeEmb()

    def boom(*args, **kwargs):
        raise RuntimeError("injected conversion OOM")

    monkeypatch.setattr(engram, "convert_gguf_engram_chunk", boom)
    with pytest.raises(RuntimeError, match="injected conversion OOM"):
        engram.stream_load_engram_tables(
            _FakeEngram(),
            rec,
            {"engram_num_embeddings": [rows], "engram_head_dim": dim},
            target_quant="fp8",
            chunk_rows=4,
        )
