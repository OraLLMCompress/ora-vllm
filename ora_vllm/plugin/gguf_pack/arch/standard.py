"""Standard decoder GGUF -> HuggingFace layouts (Llama, Qwen2, Qwen3, Qwen3-MoE)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ora_vllm.plugin.gguf_pack.arch.base import (
    _BLK_RE,
    ArchLayout,
    RopeLayoutMode,
    TensorPlan,
    _expected_llama3_rope_factors,
    _make_llama3_rope_freqs_validator,
    _resolve_rope_cfg,
    _resolve_rope_theta,
    _resolve_rope_type,
)
from ora_vllm.plugin.gguf_pack.reader import GgufArchive, GgufTensorRecord


class _StandardDecoderLayout(ArchLayout):
    """Shared base for ``llama``, ``qwen2``, ``qwen3``, and ``qwen3moe``."""

    _INTERLEAVED_ROPE_DEFAULT: bool = False
    _REQUIRE_QK_NORM: bool = False
    _ALLOW_ROPE_FREQS: bool = False
    _ALLOW_MOE: bool = False

    _BLK_LINEAR: dict[str, str] = {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    _BLK_BIAS: dict[str, str] = {
        "attn_q.bias": "self_attn.q_proj.bias",
        "attn_k.bias": "self_attn.k_proj.bias",
        "attn_v.bias": "self_attn.v_proj.bias",
        "attn_output.bias": "self_attn.o_proj.bias",
        "ffn_gate.bias": "mlp.gate_proj.bias",
        "ffn_up.bias": "mlp.up_proj.bias",
        "ffn_down.bias": "mlp.down_proj.bias",
    }
    _BLK_NORM: dict[str, str] = {
        "attn_norm.weight": "input_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
    }
    _BLK_QK_NORM: dict[str, str] = {
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
    }
    _BLK_EXPERTS: dict[str, str] = {
        "ffn_gate_exps.weight": "mlp.experts.gate_proj.weight",
        "ffn_up_exps.weight": "mlp.experts.up_proj.weight",
        "ffn_down_exps.weight": "mlp.experts.down_proj.weight",
    }

    def __init__(
        self,
        archive: GgufArchive,
        base_config: Mapping[str, Any],
        *,
        rope_layout: RopeLayoutMode = "auto",
    ) -> None:
        super().__init__(archive, base_config, rope_layout=rope_layout)
        self.num_experts: int | None = None
        self.moe_ff_length: int | None = None
        if self._ALLOW_MOE:
            g_exp = archive.metadata.get(f"{self.arch_name}.expert_count")
            b_exp = self.text_config.get("num_experts")
            if g_exp is not None and b_exp is not None and int(g_exp) != int(b_exp):
                raise ValueError(
                    f"GGUF/base-model mismatch on num_experts: GGUF has {int(g_exp)}, "
                    f"base config has {int(b_exp)}"
                )
            exp_val = g_exp if g_exp is not None else b_exp
            self.num_experts = int(exp_val) if exp_val is not None else None
            g_mff = archive.metadata.get(f"{self.arch_name}.expert_feed_forward_length")
            b_mff = self.text_config.get("moe_intermediate_size")
            if g_mff is not None and b_mff is not None and int(g_mff) != int(b_mff):
                raise ValueError(
                    f"GGUF/base-model mismatch on moe_intermediate_size: GGUF has {int(g_mff)}, "
                    f"base config has {int(b_mff)}"
                )
            mff_val = g_mff if g_mff is not None else b_mff
            self.moe_ff_length = int(mff_val) if mff_val is not None else None

    def _allowed_bias_tails(self) -> frozenset[str]:
        return frozenset()

    def _required_bias_tails(self) -> frozenset[str]:
        return frozenset()

    def _use_interleaved_rope(self) -> bool:
        if self.rope_layout == "auto":
            return self._INTERLEAVED_ROPE_DEFAULT
        return self.rope_layout == "interleaved"

    def _is_moe_layer(self, bid: int) -> bool:
        if not self._ALLOW_MOE:
            return False
        mlp_only = {int(x) for x in (self.text_config.get("mlp_only_layers") or ())}
        if bid in mlp_only:
            return False
        sparse_step = int(self.text_config.get("decoder_sparse_step", 1))
        if sparse_step <= 0:
            raise ValueError(f"Invalid decoder_sparse_step={sparse_step}")
        return (bid + 1) % sparse_step == 0

    def required_tensor_names(self) -> list[str]:
        req = ["token_embd.weight", "output_norm.weight"]
        for bid in range(self.block_count):
            req.extend(
                [
                    f"blk.{bid}.attn_norm.weight",
                    f"blk.{bid}.ffn_norm.weight",
                    f"blk.{bid}.attn_q.weight",
                    f"blk.{bid}.attn_k.weight",
                    f"blk.{bid}.attn_v.weight",
                    f"blk.{bid}.attn_output.weight",
                ]
            )
            if self._REQUIRE_QK_NORM:
                req.append(f"blk.{bid}.attn_q_norm.weight")
                req.append(f"blk.{bid}.attn_k_norm.weight")
            for btail in sorted(self._required_bias_tails()):
                req.append(f"blk.{bid}.{btail}")
            if self._is_moe_layer(bid):
                req.extend(
                    [
                        f"blk.{bid}.ffn_gate_inp.weight",
                        f"blk.{bid}.ffn_gate_exps.weight",
                        f"blk.{bid}.ffn_up_exps.weight",
                        f"blk.{bid}.ffn_down_exps.weight",
                    ]
                )
            else:
                req.extend(
                    [
                        f"blk.{bid}.ffn_gate.weight",
                        f"blk.{bid}.ffn_up.weight",
                        f"blk.{bid}.ffn_down.weight",
                    ]
                )
        return req

    def validate_archive(self) -> None:
        if not self._ALLOW_MOE:
            exp_cnt = self.archive.metadata.get(f"{self.arch_name}.expert_count")
            if exp_cnt is not None and int(exp_cnt) > 0:
                raise NotImplementedError(
                    f"GGUF architecture {self.arch_name!r} with expert_count={exp_cnt} "
                    "(e.g. Mixtral) is not supported yet"
                )
        elif not any(self._is_moe_layer(bid) for bid in range(self.block_count)):
            raise ValueError(
                f"Base config for {self.arch_name!r} configures zero sparse MoE layers "
                "(vLLM requires at least one MoE layer)"
            )
        super().validate_archive()

    def _expected_linear_shape(self, tail: str) -> tuple[int, int] | None:
        q_dim = self.head_count * self.head_dim
        kv_dim = self.head_count_kv * self.head_dim
        h = self.hidden_size
        if tail == "attn_q.weight":
            return (q_dim, h)
        if tail in ("attn_k.weight", "attn_v.weight"):
            return (kv_dim, h)
        if tail == "attn_output.weight":
            return (h, q_dim)
        if self.ff_length is not None:
            if tail in ("ffn_gate.weight", "ffn_up.weight"):
                return (self.ff_length, h)
            if tail == "ffn_down.weight":
                return (h, self.ff_length)
        return None

    def _expected_bias_shape(self, tail: str) -> tuple[int,] | None:
        if tail == "attn_q.bias":
            return (self.head_count * self.head_dim,)
        if tail in ("attn_k.bias", "attn_v.bias"):
            return (self.head_count_kv * self.head_dim,)
        if tail in ("ffn_gate.bias", "ffn_up.bias"):
            return (self.ff_length,) if self.ff_length is not None else None
        return (self.hidden_size,)

    def _expected_expert_shape(self, tail: str) -> tuple[int, int, int] | None:
        if self.num_experts is None or self.moe_ff_length is None:
            return None
        if tail in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
            return (self.num_experts, self.moe_ff_length, self.hidden_size)
        return (self.num_experts, self.hidden_size, self.moe_ff_length)

    def plan_tensor(self, rec: GgufTensorRecord) -> TensorPlan:
        name = rec.name
        vocab_shape = (
            (self.vocab_size, self.hidden_size) if self.vocab_size is not None else None
        )
        if name == "token_embd.weight":
            return TensorPlan(
                hf_name="model.embed_tokens.weight",
                role="embedding",
                expected_shape=vocab_shape,
                target_fp_dtype=self.text_dtype,
            )
        if name == "output.weight":
            return TensorPlan(
                hf_name="lm_head.weight",
                role="lm_head",
                expected_shape=vocab_shape,
                target_fp_dtype=self.text_dtype,
            )
        if name == "output_norm.weight":
            return TensorPlan(
                hf_name="model.norm.weight",
                role="norm",
                expected_shape=(self.hidden_size,),
                target_fp_dtype=self.text_dtype,
            )
        if name == "rope_freqs.weight" and self._ALLOW_ROPE_FREQS:
            rope_type = _resolve_rope_type(self.base_config)
            if rope_type != "llama3":
                raise ValueError(
                    f"{name!r} is only droppable when base config declares rope_type='llama3', "
                    f"got {rope_type!r}"
                )
            rope_cfg = _resolve_rope_cfg(self.base_config) or {}
            rope_theta = _resolve_rope_theta(self.base_config)
            expected_factors = _expected_llama3_rope_factors(self.head_dim, rope_cfg, rope_theta)
            return TensorPlan(
                hf_name="",
                role="drop",
                expected_shape=(self.head_dim // 2,),
                drop_validator=_make_llama3_rope_freqs_validator(
                    name, expected_factors=expected_factors
                ),
            )

        m = _BLK_RE.match(name)
        if m is None:
            raise ValueError(f"Unmapped {self.arch_name} GGUF tensor: {name!r}")
        bid = int(m.group(1))
        if bid < 0 or bid >= self.block_count:
            raise ValueError(
                f"Layer index {bid} out of range [0, {self.block_count}) for {name!r}"
            )
        tail = m.group(2)

        if self._ALLOW_MOE:
            if tail in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight") and self._is_moe_layer(bid):
                raise ValueError(
                    f"{name!r}: dense FFN tensor found on MoE layer {bid} "
                    "(disagrees with base config decoder_sparse_step/mlp_only_layers)"
                )
            if (tail == "ffn_gate_inp.weight" or tail in self._BLK_EXPERTS) and not self._is_moe_layer(bid):
                raise ValueError(
                    f"{name!r}: MoE tensor found on dense layer {bid} "
                    "(disagrees with base config decoder_sparse_step/mlp_only_layers)"
                )

        if tail in self._BLK_LINEAR:
            perm = None
            if self._use_interleaved_rope():
                if tail == "attn_q.weight":
                    perm = self._q_perm
                elif tail == "attn_k.weight":
                    perm = self._k_perm
            return TensorPlan(
                hf_name=f"model.layers.{bid}.{self._BLK_LINEAR[tail]}",
                role="linear",
                expected_shape=self._expected_linear_shape(tail),
                row_perm=perm,
                target_fp_dtype=self.text_dtype,
            )

        if tail in self._BLK_BIAS:
            if tail not in self._allowed_bias_tails():
                raise ValueError(
                    f"{name!r} is present in the GGUF archive, but base config for "
                    f"{self.arch_name!r} disables this attention bias (vLLM would ignore it)"
                )
            perm = None
            if self._use_interleaved_rope():
                if tail == "attn_q.bias":
                    perm = self._q_perm
                elif tail == "attn_k.bias":
                    perm = self._k_perm
            return TensorPlan(
                hf_name=f"model.layers.{bid}.{self._BLK_BIAS[tail]}",
                role="other",
                expected_shape=self._expected_bias_shape(tail),
                row_perm=perm,
                target_fp_dtype=self.text_dtype,
            )

        if tail in self._BLK_NORM:
            return TensorPlan(
                hf_name=f"model.layers.{bid}.{self._BLK_NORM[tail]}",
                role="norm",
                expected_shape=(self.hidden_size,),
                target_fp_dtype=self.text_dtype,
            )

        if self._REQUIRE_QK_NORM and tail in self._BLK_QK_NORM:
            return TensorPlan(
                hf_name=f"model.layers.{bid}.{self._BLK_QK_NORM[tail]}",
                role="norm",
                expected_shape=(self.head_dim,),
                target_fp_dtype=self.text_dtype,
            )

        if self._ALLOW_MOE:
            if tail == "ffn_gate_inp.weight":
                exp_shape = (
                    (self.num_experts, self.hidden_size) if self.num_experts is not None else None
                )
                return TensorPlan(
                    hf_name=f"model.layers.{bid}.mlp.gate.weight",
                    role="other",
                    expected_shape=exp_shape,
                    target_fp_dtype=self.text_dtype,
                )
            if tail in self._BLK_EXPERTS:
                return TensorPlan(
                    hf_name=f"model.layers.{bid}.{self._BLK_EXPERTS[tail]}",
                    role="linear",
                    expected_shape=self._expected_expert_shape(tail),
                    target_fp_dtype=self.text_dtype,
                    split_experts=True,
                )

        raise ValueError(f"Unmapped {self.arch_name} GGUF tensor: {name!r}")


class _LlamaLayout(_StandardDecoderLayout):
    arch_name = "llama"
    allowed_model_types = ("llama", "mistral")
    _INTERLEAVED_ROPE_DEFAULT = True
    _ALLOW_ROPE_FREQS = True

    def _allowed_bias_tails(self) -> frozenset[str]:
        # Mirror vLLM LlamaDecoderLayer.__init__: attention_bias / bias / qkv_bias / mlp_bias.
        base_attn = bool(self.text_config.get("attention_bias", False)) or bool(
            self.text_config.get("bias", False)
        )
        o_bias = base_attn
        qkv_bias = (
            bool(self.text_config["qkv_bias"])
            if "qkv_bias" in self.text_config
            else base_attn
        )
        mlp_bias = bool(self.text_config.get("mlp_bias", False))
        allowed: set[str] = set()
        if qkv_bias:
            allowed.update({"attn_q.bias", "attn_k.bias", "attn_v.bias"})
        if o_bias:
            allowed.add("attn_output.bias")
        if mlp_bias:
            allowed.update({"ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"})
        return frozenset(allowed)

    def _required_bias_tails(self) -> frozenset[str]:
        return self._allowed_bias_tails()


class _Qwen2Layout(_StandardDecoderLayout):
    arch_name = "qwen2"
    allowed_model_types = ("qwen2",)
    _INTERLEAVED_ROPE_DEFAULT = False
    _DEFAULT_NUM_KV_HEADS = 32

    def _allowed_bias_tails(self) -> frozenset[str]:
        # Qwen2 has QKV biases (o_proj is bias-free in HF/vLLM).
        return frozenset({"attn_q.bias", "attn_k.bias", "attn_v.bias"})

    def _required_bias_tails(self) -> frozenset[str]:
        return self._allowed_bias_tails()


class _Qwen3Layout(_StandardDecoderLayout):
    arch_name = "qwen3"
    allowed_model_types = ("qwen3",)
    _INTERLEAVED_ROPE_DEFAULT = False
    _REQUIRE_QK_NORM = True
    _DEFAULT_NUM_KV_HEADS = 32
    _DEFAULT_HEAD_DIM = 128
    _REJECT_NULL_HEAD_DIM = True

    def _allowed_bias_tails(self) -> frozenset[str]:
        # Qwen3Attention passes attention_bias to qkv_proj only; o_proj has bias=False.
        if bool(self.text_config.get("attention_bias", False)):
            return frozenset({"attn_q.bias", "attn_k.bias", "attn_v.bias"})
        return frozenset()

    def _required_bias_tails(self) -> frozenset[str]:
        return self._allowed_bias_tails()


class _Qwen3MoeLayout(_StandardDecoderLayout):
    arch_name = "qwen3moe"
    allowed_model_types = ("qwen3_moe",)
    _INTERLEAVED_ROPE_DEFAULT = False
    _REQUIRE_QK_NORM = True
    _ALLOW_MOE = True
    _DEFAULT_NUM_KV_HEADS = 4
    _REJECT_NULL_KV_HEADS = True

    def _allowed_bias_tails(self) -> frozenset[str]:
        # Qwen3MoeAttention passes attention_bias to qkv_proj only; o_proj has bias=False.
        if bool(self.text_config.get("attention_bias", False)):
            return frozenset({"attn_q.bias", "attn_k.bias", "attn_v.bias"})
        return frozenset()

    def _required_bias_tails(self) -> frozenset[str]:
        return self._allowed_bias_tails()
