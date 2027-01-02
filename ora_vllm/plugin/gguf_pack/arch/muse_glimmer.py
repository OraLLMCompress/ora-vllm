"""Muse-Glimmer GGUF -> HuggingFace inverse layout."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from ora_vllm.plugin.gguf_pack.arch.base import (
    _BLK_RE,
    ArchLayout,
    TensorPlan,
    _make_constant_norm_validator,
)
from ora_vllm.plugin.gguf_pack.reader import GgufTensorRecord

_MUSE_DEFAULT_QK_SCALE = 3.87

_MUSE_VISION_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "model.vision_encoder.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
    "vision_tower.",
    "vision_encoder.",
    "vision_adapter.",
    "vision_projection.",
)


class _MuseGlimmerLayout(ArchLayout):
    arch_name = "muse-glimmer"
    allowed_model_types = ("muse_glimmer", "muse_glimmer_text")
    copy_base_prefixes = _MUSE_VISION_PREFIXES
    required_base_weight_groups = (
        ("model.vision_tower.", "vision_tower.", "model.vision_encoder.", "vision_encoder."),
        ("model.vision_adapter.", "vision_adapter."),
        ("model.vision_projection.", "vision_projection."),
    )
    requires_output_weight = True

    _BLK_LINEAR: dict[str, str] = {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_gate.weight": "self_attn.gate_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    _BLK_SANDWICH_NORM: dict[str, str] = {
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_norm.weight": "pre_feedforward_layernorm.weight",
        "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    }

    def requires_base_weights(self) -> bool:
        # transformers constructs a default vision tower for MuseGlimmerForConditionalGeneration
        # even if vision_config is omitted from config.json, so any multimodal Muse config needs
        # vision weights copied from --base-model.
        if isinstance(self.base_config.get("vision_config"), Mapping):
            return True
        if isinstance(self.base_config.get("text_config"), Mapping):
            return True
        archs = self.base_config.get("architectures") or ()
        return any("ConditionalGeneration" in str(a) for a in archs)

    def required_tensor_names(self) -> list[str]:
        req = ["token_embd.weight", "output.weight", "output_norm.weight"]
        for bid in range(self.block_count):
            for tail in (*self._BLK_LINEAR, *self._BLK_SANDWICH_NORM):
                req.append(f"blk.{bid}.{tail}")
        return req

    def _expected_linear_shape(self, tail: str) -> tuple[int, int] | None:
        q_dim = self.head_count * self.head_dim
        kv_dim = self.head_count_kv * self.head_dim
        h = self.hidden_size
        if tail in ("attn_q.weight", "attn_gate.weight"):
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

    def _use_interleaved_rope(self) -> bool:
        return self.rope_layout in ("auto", "interleaved")

    def plan_tensor(self, rec: GgufTensorRecord) -> TensorPlan:
        name = rec.name
        vocab_shape = (
            (self.vocab_size, self.hidden_size) if self.vocab_size is not None else None
        )
        if name == "token_embd.weight":
            return TensorPlan(
                hf_name="model.language_model.embed_tokens.weight",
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
            # Muse Glimmer final norm is NOT zero-centered and stays float32 in vLLM.
            return TensorPlan(
                hf_name="model.language_model.norm.weight",
                role="norm",
                expected_shape=(self.hidden_size,),
                fp_offset=0.0,
                target_fp_dtype=torch.float32,
            )

        m = _BLK_RE.match(name)
        if m is None:
            raise ValueError(f"Unmapped muse-glimmer GGUF tensor: {name!r}")
        bid = int(m.group(1))
        if bid < 0 or bid >= self.block_count:
            raise ValueError(
                f"Layer index {bid} out of range [0, {self.block_count}) for {name!r}"
            )
        tail = m.group(2)

        if tail in self._BLK_LINEAR:
            perm = None
            if self._use_interleaved_rope():
                if tail == "attn_q.weight":
                    perm = self._q_perm
                elif tail == "attn_k.weight":
                    perm = self._k_perm
            return TensorPlan(
                hf_name=f"model.language_model.layers.{bid}.{self._BLK_LINEAR[tail]}",
                role="linear",
                expected_shape=self._expected_linear_shape(tail),
                row_perm=perm,
                target_fp_dtype=self.text_dtype,
            )

        if tail in self._BLK_SANDWICH_NORM:
            return TensorPlan(
                hf_name=f"model.language_model.layers.{bid}.{self._BLK_SANDWICH_NORM[tail]}",
                role="norm",
                expected_shape=(self.hidden_size,),
                fp_offset=-1.0,
                target_fp_dtype=self.text_dtype,
            )

        if tail == "attn_q_norm.weight":
            raw_scale = self.text_config.get("qk_scale_factor")
            expected = float(raw_scale) if raw_scale is not None else _MUSE_DEFAULT_QK_SCALE
            return TensorPlan(
                hf_name="",
                role="drop",
                expected_shape=(self.head_dim,),
                drop_validator=_make_constant_norm_validator(
                    name, expected_len=self.head_dim, expected_val=expected
                ),
            )

        if tail == "attn_k_norm.weight":
            return TensorPlan(
                hf_name="",
                role="drop",
                expected_shape=(self.head_dim,),
                drop_validator=_make_constant_norm_validator(
                    name, expected_len=self.head_dim, expected_val=1.0
                ),
            )

        raise ValueError(f"Unmapped muse-glimmer GGUF tensor: {name!r}")
