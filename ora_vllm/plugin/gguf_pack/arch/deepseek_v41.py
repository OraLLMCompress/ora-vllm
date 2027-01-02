"""DeepSeek-V4.1 GGUF -> HuggingFace inverse layout."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from ora_vllm.plugin.gguf_pack.arch.base import (
    _BLK_RE,
    ArchLayout,
    RopeLayoutMode,
    TensorPlan,
    TensorRole,
)
from ora_vllm.plugin.gguf_pack.reader import GgufArchive, GgufTensorRecord


def _reshape_wo_a_2d(t: torch.Tensor) -> torch.Tensor:
    """Flatten DeepSeek-V4.1 grouped ``wo_a`` ``(o_groups, o_lora_rank, group_in) -> (o_groups * o_lora_rank, group_in)``."""
    return t.reshape(-1, int(t.shape[-1])).contiguous()


_BF16_PAIR_LUT: dict[int, tuple[int, int, int]] | None = None


def _get_bf16_pair_lut() -> dict[int, tuple[int, int, int]]:
    """Map normalized 16-bit FP32 mantissas of exact ``bf16 * bf16`` products to ``(ma, mb, carry)``."""
    global _BF16_PAIR_LUT
    if _BF16_PAIR_LUT is None:
        lut: dict[int, tuple[int, int, int]] = {}
        for ma in range(128, 256):
            for mb in range(ma, 256):
                p = ma * mb
                norm = (p << 1) if p < 32768 else p
                if norm not in lut:
                    lut[norm] = (ma, mb, 1 if p >= 32768 else 0)
        _BF16_PAIR_LUT = lut
    return _BF16_PAIR_LUT


def _make_split_engram_gate(layer_prefix: str) -> Callable[[torch.Tensor], list[tuple[str, torch.Tensor]]]:
    """Factor FP32 GGUF ``engram_gate.weight`` (``q_weight * k_weight``) into BF16 ``(q_weight, k_weight)``.

    When an entry is an exact product of two normal BF16 values (as written by the GGUF
    exporter), reconstructs a BF16 pair whose FP32 product is bit-identical to the input;
    otherwise falls back to ``(bf16(x), 1.0)``.
    """

    def _fn(t: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        f = t.to(torch.float32).contiguous()
        flat_u = f.reshape(-1).view(torch.int32).tolist()
        lut = _get_bf16_pair_lut()
        qa: list[int] = []
        kb: list[int] = []
        for bits in flat_u:
            u32 = bits & 0xFFFFFFFF
            sign = (u32 >> 31) & 1
            exp = (u32 >> 23) & 0xFF
            mant = u32 & 0x7FFFFF
            if 1 <= exp <= 254 and (mant & 0xFF) == 0:
                hit = lut.get((0x800000 | mant) >> 8)
                if hit is not None:
                    ma, mb, carry = hit
                    e_sum = (exp - 127) - carry
                    ea = e_sum // 2
                    eb = e_sum - ea
                    ea_b = ea + 127
                    eb_b = eb + 127
                    if 1 <= ea_b <= 254 and 1 <= eb_b <= 254:
                        qa.append((sign << 15) | (ea_b << 7) | (ma & 0x7F))
                        kb.append((eb_b << 7) | (mb & 0x7F))
                        continue
            # Fallback: round-to-nearest-even BF16 with unit k_weight (exact for +/-0, inf, nan, bf16 values)
            if exp == 255 and mant != 0:
                bf = ((u32 >> 16) | 0x0040) & 0xFFFF
            else:
                bf = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF
            qa.append(bf)
            kb.append(0x3F80)
        q = torch.tensor(qa, dtype=torch.uint16).view(torch.bfloat16).reshape(f.shape).contiguous()
        k = torch.tensor(kb, dtype=torch.uint16).view(torch.bfloat16).reshape(f.shape).contiguous()
        return [
            (f"{layer_prefix}engram.q_weight", q),
            (f"{layer_prefix}engram.k_weight", k),
        ]

    return _fn


_DEEPSEEK_V41_VISION_PREFIXES = ("vision.", "aligner.", "image_")


class _DeepseekV41Layout(ArchLayout):
    """DeepSeek-V4.1-Flash GGUF -> native DeepSeek-V4.1 checkpoint layout.

    Emits native DeepSeek-V4.1 names (``embed.weight``, ``head.weight``,
    ``norm.weight``, ``layers.{bid}.*``) so both ``DeepseekV41ForCausalLM``
    (multimodal wrapper) and ``DeepseekV41LLMForCausalLM`` (text-only) map
    every tensor through their stock ``hf_to_vllm_mapper`` without double-firing
    non-idempotent suffix rules.
    """

    arch_name = "deepseek41"
    allowed_model_types = ("deepseek_v41", "deepseek_v41_text")
    copy_base_prefixes = _DEEPSEEK_V41_VISION_PREFIXES
    required_base_weight_groups = tuple((p,) for p in _DEEPSEEK_V41_VISION_PREFIXES)
    requires_output_weight = True

    def __init__(
        self,
        archive: GgufArchive,
        base_config: Mapping[str, Any],
        *,
        rope_layout: RopeLayoutMode = "auto",
    ) -> None:
        super().__init__(archive, base_config, rope_layout=rope_layout)
        meta = archive.metadata
        tcfg = self.text_config
        self.q_lora_rank = int(meta.get("deepseek41.attention.q_lora_rank", tcfg.get("q_lora_rank", 1280)))
        self.o_lora_rank = int(meta.get("deepseek41.attention.output_lora_rank", tcfg.get("o_lora_rank", 1024)))
        self.o_groups = int(meta.get("deepseek41.attention.output_group_count", tcfg.get("o_groups", 8)))
        self.num_experts = int(meta.get("deepseek41.expert_count", tcfg.get("n_routed_experts", 384)))
        self.moe_inter = int(
            meta.get("deepseek41.expert_feed_forward_length", tcfg.get("moe_intermediate_size", 2304))
        )
        self.n_shared_experts = int(meta.get("deepseek41.expert_shared_count", tcfg.get("n_shared_experts", 1)))
        self.shexp_inter = self.moe_inter * self.n_shared_experts
        self.hc_mult = int(meta.get("deepseek41.hyper_connection.count", tcfg.get("hc_mult", 4)))
        self.mix_hc = (2 + self.hc_mult) * self.hc_mult
        self.idx_heads = int(meta.get("deepseek41.attention.indexer.head_count", tcfg.get("index_n_heads", 32)))
        self.idx_head_dim = int(
            meta.get("deepseek41.attention.indexer.key_length", tcfg.get("index_head_dim", 128))
        )
        self.kv_source_layers = frozenset(
            int(x) for x in (tcfg.get("kv_source_layer_ids") or meta.get("deepseek41.attention.kv_source_layers") or ())
        )
        self.index_source_layers = frozenset(
            int(x)
            for x in (tcfg.get("index_source_layer_ids") or meta.get("deepseek41.attention.indexer.source_layers") or ())
        )
        self.compress_ratios = tuple(
            int(x) for x in (tcfg.get("compress_ratios") or meta.get("deepseek41.attention.compress_ratios") or ())
        )
        self.engram_layers = frozenset(
            int(x) for x in (tcfg.get("engram_layer_ids") or meta.get("deepseek41.ple.layers") or ())
        )
        self.engram_max_ngram = int(tcfg.get("engram_max_ngram_size", meta.get("deepseek41.ple.ngram_size", 4)))
        self.engram_n_heads = int(tcfg.get("engram_n_heads", meta.get("deepseek41.ple.heads_per_ngram", 8)))
        self.engram_head_dim = int(
            tcfg.get("engram_head_dim", meta.get("deepseek41.embedding_length_per_layer_input", 256))
        )
        self.engram_in_dim = (self.engram_max_ngram - 1) * self.engram_n_heads * self.engram_head_dim
        vcfg = base_config.get("vision_config")
        self.has_vision = bool(
            (isinstance(vcfg, Mapping) and int(vcfg.get("num_hidden_layers", 0)) > 0)
            or int(base_config.get("vision_n_layers", 0) or 0) > 0
        )

    def requires_base_weights(self) -> bool:
        return self.has_vision

    def gguf_embedding_key(self, role: TensorRole, hf_name: str) -> str:
        if role == "lm_head":
            return "lm_head"
        if role == "embedding":
            return "model.embed_tokens"
        return super().gguf_embedding_key(role, hf_name)

    def required_tensor_names(self) -> list[str]:
        req = ["token_embd.weight", "output.weight", "output_norm.weight"]
        for bid in range(self.block_count):
            req.extend([
                f"blk.{bid}.attn_norm.weight",
                f"blk.{bid}.ffn_norm.weight",
                f"blk.{bid}.attn_q_a_norm.weight",
                f"blk.{bid}.attn_kv_a_norm.weight",
                f"blk.{bid}.attn_sinks.weight",
                f"blk.{bid}.attn_q_a.weight",
                f"blk.{bid}.attn_kv.weight",
                f"blk.{bid}.attn_q_b.weight",
                f"blk.{bid}.attn_output_a.weight",
                f"blk.{bid}.attn_output_b.weight",
                f"blk.{bid}.hc_attn_fn.weight",
                f"blk.{bid}.hc_attn_base.weight",
                f"blk.{bid}.hc_attn_scale.weight",
                f"blk.{bid}.hc_ffn_fn.weight",
                f"blk.{bid}.hc_ffn_base.weight",
                f"blk.{bid}.hc_ffn_scale.weight",
                f"blk.{bid}.ffn_gate_inp.weight",
                f"blk.{bid}.exp_probs_b.bias",
                f"blk.{bid}.ffn_gate_shexp.weight",
                f"blk.{bid}.ffn_up_shexp.weight",
                f"blk.{bid}.ffn_down_shexp.weight",
                f"blk.{bid}.ffn_gate_exps.weight",
                f"blk.{bid}.ffn_up_exps.weight",
                f"blk.{bid}.ffn_down_exps.weight",
            ])
            if self.has_vision:
                req.append(f"blk.{bid}.exp_probs_b_vl.bias")
            if bid in self.kv_source_layers:
                req.extend([
                    f"blk.{bid}.attn_compressor_kv.weight",
                    f"blk.{bid}.attn_compressor_norm.weight",
                    f"blk.{bid}.indexer.attn_k.weight",
                    f"blk.{bid}.indexer.k_norm.weight",
                ])
                if bid < len(self.compress_ratios) and self.compress_ratios[bid] > 1:
                    req.append(f"blk.{bid}.attn_compressor_gate.weight")
            if bid in self.index_source_layers:
                req.extend([
                    f"blk.{bid}.indexer.attn_q_b.weight",
                    f"blk.{bid}.indexer.proj.weight",
                ])
            if bid in self.engram_layers:
                req.extend([
                    f"blk.{bid}.engram_kv.weight",
                    f"blk.{bid}.engram_gate.weight",
                ])
        return req

    def plan_tensor(self, rec: GgufTensorRecord) -> TensorPlan:
        name = rec.name
        h = self.hidden_size
        vocab_shape = (self.vocab_size, h) if self.vocab_size is not None else None

        if name == "token_embd.weight":
            return TensorPlan(
                hf_name="embed.weight",
                role="embedding",
                expected_shape=vocab_shape,
                target_fp_dtype=self.text_dtype,
            )
        if name == "output.weight":
            return TensorPlan(
                hf_name="head.weight",
                role="lm_head",
                expected_shape=vocab_shape,
                target_fp_dtype=self.text_dtype,
            )
        if name == "output_norm.weight":
            return TensorPlan(
                hf_name="norm.weight",
                role="norm",
                expected_shape=(h,),
                target_fp_dtype=self.text_dtype,
            )
        if name == "per_layer_token_embd.weight":
            # Streamed directly into ParallelEngramEmbedding by engram.py; never materialized whole in RAM.
            return TensorPlan(hf_name="", role="drop")

        m = _BLK_RE.match(name)
        if m is None:
            raise ValueError(f"Unmapped deepseek41 GGUF tensor: {name!r}")
        bid = int(m.group(1))
        if bid < 0 or bid >= self.block_count:
            raise ValueError(f"Layer index {bid} out of range [0, {self.block_count}) for {name!r}")
        tail = m.group(2)
        bp = f"layers.{bid}."

        # Norms
        if tail == "attn_norm.weight":
            return TensorPlan(hf_name=f"{bp}attn_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype)
        if tail == "ffn_norm.weight":
            return TensorPlan(hf_name=f"{bp}ffn_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype)
        if tail == "attn_q_a_norm.weight":
            return TensorPlan(hf_name=f"{bp}attn.q_norm.weight", role="norm", expected_shape=(self.q_lora_rank,), target_fp_dtype=self.text_dtype)
        if tail == "attn_kv_a_norm.weight":
            return TensorPlan(hf_name=f"{bp}attn.kv_norm.weight", role="norm", expected_shape=(self.head_dim,), target_fp_dtype=self.text_dtype)
        if tail == "attn_compressor_norm.weight":
            return TensorPlan(hf_name=f"{bp}attn.compressor.norm.weight", role="norm", expected_shape=(self.head_dim,), target_fp_dtype=self.text_dtype)
        if tail == "indexer.k_norm.weight":
            return TensorPlan(hf_name=f"{bp}attn.indexer.k_norm.weight", role="norm", expected_shape=(self.idx_head_dim,), target_fp_dtype=self.text_dtype)

        # Attention linears & sinks
        if tail == "attn_sinks.weight":
            return TensorPlan(hf_name=f"{bp}attn.attn_sink", role="other", expected_shape=(self.head_count,), target_fp_dtype=torch.float32)
        if tail == "attn_q_a.weight":
            return TensorPlan(hf_name=f"{bp}attn.wq_a.weight", role="linear", expected_shape=(self.q_lora_rank, h), target_fp_dtype=self.text_dtype)
        if tail == "attn_kv.weight":
            return TensorPlan(hf_name=f"{bp}attn.wkv.weight", role="linear", expected_shape=(self.head_dim, h), target_fp_dtype=self.text_dtype)
        if tail == "attn_q_b.weight":
            return TensorPlan(hf_name=f"{bp}attn.wq_b.weight", role="linear", expected_shape=(self.head_count * self.head_dim, self.q_lora_rank), target_fp_dtype=self.text_dtype)
        if tail == "attn_output_a.weight":
            # DeepseekV4GroupedWoA reads wo_a.weight directly via torch.bmm (not quant_method.apply).
            grp_in = (self.head_count * self.head_dim) // self.o_groups
            return TensorPlan(
                hf_name=f"{bp}attn.wo_a.weight",
                role="other",
                expected_shape=(self.o_groups, self.o_lora_rank, grp_in),
                target_fp_dtype=self.text_dtype,
                dequant_to_fp=True,
                fp_transform=_reshape_wo_a_2d,
            )
        if tail == "attn_output_b.weight":
            return TensorPlan(hf_name=f"{bp}attn.wo_b.weight", role="linear", expected_shape=(h, self.o_groups * self.o_lora_rank), target_fp_dtype=self.text_dtype)

        # Compressor & Lightning Indexer (quant_config=None on compressor, wk, weights_proj)
        if tail == "attn_compressor_kv.weight":
            return TensorPlan(hf_name=f"{bp}attn.compressor.wkv.weight", role="other", expected_shape=(self.head_dim, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
        if tail == "attn_compressor_gate.weight":
            return TensorPlan(hf_name=f"{bp}attn.compressor.wgate.weight", role="other", expected_shape=(self.head_dim, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
        if tail == "indexer.attn_q_b.weight":
            return TensorPlan(hf_name=f"{bp}attn.indexer.wq_b.weight", role="linear", expected_shape=(self.idx_heads * self.idx_head_dim, self.q_lora_rank), target_fp_dtype=self.text_dtype)
        if tail == "indexer.attn_k.weight":
            return TensorPlan(hf_name=f"{bp}attn.indexer.wk.weight", role="other", expected_shape=(self.idx_head_dim, self.head_dim), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
        if tail == "indexer.proj.weight":
            return TensorPlan(hf_name=f"{bp}attn.indexer.weights_proj.weight", role="other", expected_shape=(self.idx_heads, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)

        # Engram projection & folded gate
        if tail == "engram_kv.weight":
            return TensorPlan(hf_name=f"{bp}engram.wkv.weight", role="linear", expected_shape=((self.hc_mult + 1) * h, self.engram_in_dim), target_fp_dtype=self.text_dtype)
        if tail == "engram_gate.weight":
            return TensorPlan(
                hf_name=f"{bp}engram.q_weight",
                role="other",
                expected_shape=(self.hc_mult, h),
                target_fp_dtype=torch.bfloat16,
                fp_transform=_make_split_engram_gate(bp),
            )

        # Hyper-connection (mHC) FP32 parameters
        hc_dim = self.hc_mult * h
        if tail == "hc_attn_fn.weight":
            return TensorPlan(hf_name=f"{bp}hc_attn_fn", role="other", expected_shape=(self.mix_hc, hc_dim), target_fp_dtype=torch.float32)
        if tail == "hc_ffn_fn.weight":
            return TensorPlan(hf_name=f"{bp}hc_ffn_fn", role="other", expected_shape=(self.mix_hc, hc_dim), target_fp_dtype=torch.float32)
        if tail == "hc_attn_base.weight":
            return TensorPlan(hf_name=f"{bp}hc_attn_base", role="other", expected_shape=(self.mix_hc,), target_fp_dtype=torch.float32)
        if tail == "hc_ffn_base.weight":
            return TensorPlan(hf_name=f"{bp}hc_ffn_base", role="other", expected_shape=(self.mix_hc,), target_fp_dtype=torch.float32)
        if tail == "hc_attn_scale.weight":
            return TensorPlan(hf_name=f"{bp}hc_attn_scale", role="other", expected_shape=(3,), target_fp_dtype=torch.float32)
        if tail == "hc_ffn_scale.weight":
            return TensorPlan(hf_name=f"{bp}hc_ffn_scale", role="other", expected_shape=(3,), target_fp_dtype=torch.float32)

        # MoE router, shared experts, and routed experts
        if tail == "ffn_gate_inp.weight":
            return TensorPlan(hf_name=f"{bp}ffn.gate.weight", role="other", expected_shape=(self.num_experts, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
        if tail == "exp_probs_b.bias":
            return TensorPlan(hf_name=f"{bp}ffn.gate.bias", role="other", expected_shape=(self.num_experts,), target_fp_dtype=torch.float32)
        if tail == "exp_probs_b_vl.bias":
            if self.has_vision:
                return TensorPlan(hf_name=f"{bp}ffn.gate.bias_vl", role="other", expected_shape=(self.num_experts,), target_fp_dtype=torch.float32)
            return TensorPlan(hf_name="", role="drop", expected_shape=(self.num_experts,))
        if tail == "ffn_gate_shexp.weight":
            return TensorPlan(hf_name=f"{bp}ffn.shared_experts.w1.weight", role="linear", expected_shape=(self.shexp_inter, h), target_fp_dtype=self.text_dtype)
        if tail == "ffn_up_shexp.weight":
            return TensorPlan(hf_name=f"{bp}ffn.shared_experts.w3.weight", role="linear", expected_shape=(self.shexp_inter, h), target_fp_dtype=self.text_dtype)
        if tail == "ffn_down_shexp.weight":
            return TensorPlan(hf_name=f"{bp}ffn.shared_experts.down_proj.weight", role="linear", expected_shape=(h, self.shexp_inter), target_fp_dtype=self.text_dtype)
        if tail == "ffn_gate_exps.weight":
            return TensorPlan(hf_name=f"{bp}ffn.experts.w1.weight", role="linear", expected_shape=(self.num_experts, self.moe_inter, h), target_fp_dtype=self.text_dtype, split_experts=True)
        if tail == "ffn_up_exps.weight":
            return TensorPlan(hf_name=f"{bp}ffn.experts.w3.weight", role="linear", expected_shape=(self.num_experts, self.moe_inter, h), target_fp_dtype=self.text_dtype, split_experts=True)
        if tail == "ffn_down_exps.weight":
            return TensorPlan(hf_name=f"{bp}ffn.experts.w2.weight", role="linear", expected_shape=(self.num_experts, h, self.moe_inter), target_fp_dtype=self.text_dtype, split_experts=True)

        raise ValueError(f"Unmapped deepseek41 GGUF tensor: {name!r}")
