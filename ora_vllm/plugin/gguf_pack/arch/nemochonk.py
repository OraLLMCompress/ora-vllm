"""Mistral 5 / NemoChonk GGUF -> HuggingFace inverse layout."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

import torch

from ora_vllm.plugin.gguf_pack.arch.base import (
    _BLK_RE,
    ArchiveKind,
    ArchLayout,
    RopeLayoutMode,
    TensorPlan,
    classify_trailing_mtp_archive,
    permute_rows,
    resolve_base_text_dtype,
    text_config_of,
)
from ora_vllm.plugin.gguf_pack.reader import GgufArchive, GgufTensorRecord


def _inv_reorder_updates_perm(n_heads: int, n_householder: int, head_dim: int) -> torch.Tensor:
    """Inverse of llama.cpp ``NemoChonkModel._reorder_updates`` row permutation."""
    return (
        torch.arange(n_heads * n_householder * head_dim, dtype=torch.long)
        .view(n_householder, n_heads, head_dim)
        .transpose(0, 1)
        .reshape(-1)
    )


def _inv_read_logit(t: torch.Tensor) -> torch.Tensor:
    p = t.to(torch.float64).clamp(1e-37, 1.0 - 1e-7)
    return torch.logit(p).to(torch.float32)


def _inv_write_logit(t: torch.Tensor) -> torch.Tensor:
    p = (t.to(torch.float64) * 0.5).clamp(1e-37, 1.0 - 1e-7)
    return torch.logit(p).to(torch.float32)


def _make_inv_retention_logit(max_forget: float) -> Callable[[torch.Tensor], torch.Tensor]:
    def _fn(t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 2 or t.shape[0] != t.shape[1]:
            raise ValueError(f"Expected square diagonal hc_*_mix matrix, got {tuple(t.shape)}")
        d = torch.diagonal(t).to(torch.float64)
        off = (t.to(torch.float64) - torch.diag(d)).abs().max().item()
        if off > 1e-4:
            raise ValueError(f"Non-diagonal hc_*_mix matrix (max off-diagonal {off:.4g})")
        s = ((1.0 - d) / float(max_forget)).clamp(1e-7, 1.0 - 1e-7)
        return (-torch.logit(s)).to(torch.float32)

    return _fn


def _inv_ssm_a(t: torch.Tensor) -> torch.Tensor:
    f = t.to(torch.float64)
    if not bool((f < 0.0).all().item()):
        raise ValueError(f"Expected strictly negative ssm_a = -exp(A_log), got min={float(f.min())}, max={float(f.max())}")
    return torch.log(-f).to(torch.float32)


def _make_split_ssm_conv1d(
    prefix: str,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    k_perm: torch.Tensor,
    v_perm: torch.Tensor,
    target_dtype: torch.dtype,
) -> Callable[[torch.Tensor], list[tuple[str, torch.Tensor]]]:
    def _fn(t: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
        q, k, v = t.split([q_dim, k_dim, v_dim], dim=0)
        q_out = q.to(target_dtype).contiguous()
        k_out = permute_rows(k, k_perm).to(target_dtype).contiguous()
        v_out = permute_rows(v, v_perm).to(target_dtype).contiguous()
        return [
            (f"{prefix}self_attn.q_conv1d.weight", q_out),
            (f"{prefix}self_attn.k_conv1d.weight", k_out),
            (f"{prefix}self_attn.v_conv1d.weight", v_out),
        ]

    return _fn


_NEMOCHONK_VISION_PREFIXES: tuple[str, ...] = (
    "vision_encoder.",
    "vision_language_adapter.",
    "vision_language_projection.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "mm_embeddings.vision_",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
)


class _NemochonkLayout(ArchLayout):
    """Inverse GGUF layout for Mistral 5 / NemoChonk (GDP + Sparse MQA + Wide Residual + Latent MoE)."""

    arch_name = "nemochonk"
    allowed_model_types = ("mistral5", "pixtral")
    copy_base_prefixes = _NEMOCHONK_VISION_PREFIXES
    requires_output_weight = True
    _ALLOW_MIXED_FP_QUANT_FUSED = True

    def __init__(
        self,
        archive: GgufArchive,
        base_config: Mapping[str, Any],
        *,
        rope_layout: RopeLayoutMode = "auto",
    ) -> None:
        if rope_layout not in ("auto", "interleaved", "neox"):
            raise ValueError(
                f"rope_layout must be one of 'auto', 'interleaved', 'neox'; got {rope_layout!r}"
            )
        self.archive = archive
        self.base_config = base_config
        self.text_config = text_config_of(base_config)
        self.rope_layout = rope_layout
        self.text_dtype = resolve_base_text_dtype(base_config)

        meta = archive.metadata
        prefix = self.arch_name
        self.block_count = int(meta[f"{prefix}.block_count"])
        self.hidden_size = int(meta[f"{prefix}.embedding_length"])
        self.head_count = int(meta[f"{prefix}.attention.head_count"])
        kv_meta = meta[f"{prefix}.attention.head_count_kv"]
        if isinstance(kv_meta, (list, tuple)):
            nonzero_kv = [int(x) for x in kv_meta if int(x) > 0]
            self.head_count_kv = nonzero_kv[0] if nonzero_kv else 1
        else:
            self.head_count_kv = int(kv_meta)
        self.head_dim = int(meta[f"{prefix}.attention.key_length"])
        self.v_head_dim = int(meta.get(f"{prefix}.attention.value_length", self.head_dim))

        ff_meta = meta.get(f"{prefix}.feed_forward_length")
        if isinstance(ff_meta, (list, tuple)):
            nz_ff = [int(x) for x in ff_meta if int(x) > 0]
            self.ff_length = nz_ff[0] if nz_ff else None
        elif ff_meta is not None:
            self.ff_length = int(ff_meta)
        else:
            ff_base = self.text_config.get("intermediate_size")
            self.ff_length = int(ff_base) if ff_base is not None else None

        vocab_base = self.text_config.get("vocab_size") or meta.get(f"{prefix}.vocab_size")
        self.vocab_size = int(vocab_base) if vocab_base is not None else None

        # Parse hybrid_layer_pattern into fused blocks (exact match with vLLM & llama.cpp).
        # Combined backbone+MTP GGUF exports append `nextn_predict_layers` '*E' blocks past the backbone.
        pattern = str(self.text_config.get("hybrid_layer_pattern") or "")
        if not pattern:
            raise ValueError("nemochonk base config is missing hybrid_layer_pattern")
        self.backbone_blocks: list[str] = re.findall(r"[M*][-E]?", pattern)
        if "".join(self.backbone_blocks) != pattern:
            raise ValueError(f"Invalid nemochonk hybrid_layer_pattern: {pattern!r}")
        self.backbone_block_count = len(self.backbone_blocks)
        self.nextn_predict_layers = int(meta.get(f"{prefix}.nextn_predict_layers", 0) or 0)
        if self.block_count == self.backbone_block_count:
            self.blocks = list(self.backbone_blocks)
        elif (
            self.nextn_predict_layers > 0
            and self.block_count == self.backbone_block_count + self.nextn_predict_layers
        ):
            self.blocks = list(self.backbone_blocks) + ["*E"] * self.nextn_predict_layers
        else:
            raise ValueError(
                f"nemochonk hybrid_layer_pattern produced {self.backbone_block_count} blocks "
                f"(nextn_predict_layers={self.nextn_predict_layers}), expected {self.block_count}"
            )
        self.archive_kind: ArchiveKind = classify_trailing_mtp_archive(
            archive,
            backbone_block_count=self.backbone_block_count,
            total_block_count=self.block_count,
        )
        mtp_cfg = self.text_config.get("mtp_config")
        if not isinstance(mtp_cfg, Mapping):
            mtp_cfg = self.text_config.get("mtp")
        self._mtp_cfg: Mapping[str, Any] = mtp_cfg if isinstance(mtp_cfg, Mapping) else {}
        # Match stock vLLM `get_mistral5_mtp_config` defaults verbatim.
        self.mtp_norm_strategy = str(self._mtp_cfg.get("norm_strategy", "eagle"))
        self.mtp_is_moe = bool(self._mtp_cfg.get("is_moe", False))
        self.mtp_shortcut_moe = bool(self._mtp_cfg.get("shortcut_moe", False))
        mtp_dsa = self._mtp_cfg.get("dsa")
        self.mtp_has_dsa = bool(mtp_dsa.get("topk")) if isinstance(mtp_dsa, Mapping) else False

        # Wide-residual & MoE & GDP & Indexer dimensions
        self.num_residuals = int(meta[f"{prefix}.hyper_connection.count"])
        self.max_forget = float(self.text_config.get("wide_residual_max_forget", 0.1))
        self.num_experts = int(meta[f"{prefix}.expert_count"])
        self.moe_latent_size = int(meta[f"{prefix}.moe_latent_size"])
        eff_meta = meta[f"{prefix}.expert_feed_forward_length"]
        if isinstance(eff_meta, (list, tuple)):
            nz_eff = [int(x) for x in eff_meta if int(x) > 0]
            self.moe_inter = nz_eff[0] if nz_eff else int(self.text_config["moe_intermediate_size"])
        else:
            self.moe_inter = int(eff_meta)
        self.n_shared_experts = int(
            meta.get(
                f"{prefix}.expert_shared_count",
                self.text_config.get(
                    "n_shared_experts", self.text_config.get("num_shared_experts", 1)
                ),
            )
        )
        self.shexp_inter = self.moe_inter * self.n_shared_experts
        self.use_router_bias = bool(self.text_config.get("use_load_balancing_bias", True))
        self._full_indexer_blocks = self._resolve_full_indexer_blocks()

        self.gdp_qk_heads = int(meta[f"{prefix}.ssm.group_count"])
        self.gdp_v_heads = int(meta[f"{prefix}.ssm.time_step_rank"])
        self.gdp_qk_dim = int(meta[f"{prefix}.ssm.state_size"])
        self.gdp_inner_size = int(meta[f"{prefix}.ssm.inner_size"])
        self.gdp_v_dim = self.gdp_inner_size // self.gdp_v_heads
        self.gdp_conv_k = int(meta[f"{prefix}.ssm.conv_kernel"])
        self.gdp_num_householder = int(self.text_config.get("linear_num_householder", 3))
        self.gdp_q_dim = self.gdp_qk_heads * self.gdp_qk_dim
        self.gdp_k_dim = self.gdp_qk_heads * self.gdp_num_householder * self.gdp_qk_dim
        self.gdp_v_total_dim = self.gdp_v_heads * self.gdp_num_householder * self.gdp_v_dim

        self.idx_heads = int(meta[f"{prefix}.attention.indexer.head_count"])
        self.idx_head_dim = int(meta[f"{prefix}.attention.indexer.key_length"])

        self._is_multimodal = isinstance(base_config.get("vision_config"), Mapping) or any(
            "ConditionalGeneration" in str(a) for a in (base_config.get("architectures") or ())
        )
        self._lm_prefix = "language_model." if self._is_multimodal else ""

        self._inv_k_perm = _inv_reorder_updates_perm(
            self.gdp_qk_heads, self.gdp_num_householder, self.gdp_qk_dim
        )
        self._inv_v_perm = _inv_reorder_updates_perm(
            self.gdp_v_heads, self.gdp_num_householder, self.gdp_v_dim
        )
        self._inv_beta_perm = _inv_reorder_updates_perm(
            self.gdp_v_heads, self.gdp_num_householder, 1
        )
        self._inv_retention_fn = _make_inv_retention_logit(self.max_forget)

        self._validate_nemochonk_base()

    def _resolve_full_indexer_blocks(self) -> frozenset[int]:
        tcfg = self.text_config
        if tcfg.get("index_topk") is None:
            return frozenset()
        pattern = tcfg.get("index_topk_pattern")
        sharing = tcfg.get("index_sharing")
        full_blocks: set[int] = set()
        for bid, blk in enumerate(self.backbone_blocks):
            if "*" not in blk:
                continue
            if isinstance(pattern, (list, tuple)) and bid < len(pattern):
                if pattern[bid] == "F":
                    full_blocks.add(bid)
            elif isinstance(sharing, (list, tuple)) and bid < len(sharing):
                if sharing[bid] == "full":
                    full_blocks.add(bid)
            else:
                full_blocks.add(bid)
        return frozenset(full_blocks)

    def _validate_nemochonk_base(self) -> None:
        tcfg = self.text_config
        mt_candidates = {
            str(v).lower()
            for v in (self.base_config.get("model_type"), tcfg.get("model_type"))
            if isinstance(v, str) and v
        }
        if mt_candidates and not (mt_candidates & set(self.allowed_model_types)):
            raise ValueError(
                f"GGUF architecture 'nemochonk' does not match base model_type {sorted(mt_candidates)}"
            )
        for key, gguf_val in (
            ("num_hidden_layers", self.backbone_block_count),
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.head_count),
            ("num_key_value_heads", self.head_count_kv),
            ("head_dim", self.head_dim),
            ("n_routed_experts", self.num_experts),
            ("moe_latent_size", self.moe_latent_size),
            ("moe_intermediate_size", self.moe_inter),
        ):
            base_val = tcfg.get(key)
            if base_val is not None and int(base_val) != gguf_val:
                raise ValueError(
                    f"nemochonk GGUF/base mismatch on {key}: GGUF={gguf_val}, base={base_val}"
                )

    def requires_base_weights(self) -> bool:
        return self._is_multimodal and not self.is_draft_only

    def required_draft_tensor_names(self) -> list[str]:
        if not self.has_draft_tensors:
            return []
        req: list[str] = []
        for i in range(self.nextn_predict_layers):
            bid = self.backbone_block_count + i
            if i == 0:
                req.extend([
                    f"blk.{bid}.nextn.eh_proj.weight",
                    f"blk.{bid}.nextn.shared_head_norm.weight",
                ])
                if self.mtp_norm_strategy == "megatron":
                    req.extend([
                        f"blk.{bid}.nextn.enorm.weight",
                        f"blk.{bid}.nextn.hnorm.weight",
                    ])
            req.extend([
                f"blk.{bid}.attn_norm.weight",
                f"blk.{bid}.attn_q.weight",
                f"blk.{bid}.attn_k.weight",
                f"blk.{bid}.attn_v.weight",
                f"blk.{bid}.attn_output.weight",
                f"blk.{bid}.ffn_norm.weight",
            ])
            if self.mtp_has_dsa:
                req.extend([
                    f"blk.{bid}.indexer.attn_q_b.weight",
                    f"blk.{bid}.indexer.attn_k.weight",
                    f"blk.{bid}.indexer.proj.weight",
                    f"blk.{bid}.indexer.q_norm.weight",
                    f"blk.{bid}.indexer.q_norm.bias",
                    f"blk.{bid}.indexer.k_norm.weight",
                    f"blk.{bid}.indexer.k_norm.bias",
                ])
            if self.mtp_is_moe:
                if self.mtp_shortcut_moe:
                    req.append(f"blk.{bid}.ffn_pre_exp_norm.weight")
                req.extend([
                    f"blk.{bid}.ffn_gate_inp.weight",
                    f"blk.{bid}.ffn_latent_down.weight",
                    f"blk.{bid}.ffn_routed_norm.weight",
                    f"blk.{bid}.ffn_latent_up.weight",
                    f"blk.{bid}.ffn_up_shexp.weight",
                    f"blk.{bid}.ffn_down_shexp.weight",
                    f"blk.{bid}.ffn_up_exps.weight",
                    f"blk.{bid}.ffn_down_exps.weight",
                ])
                if self.use_router_bias:
                    req.append(f"blk.{bid}.exp_probs_b.bias")
            else:
                req.extend([f"blk.{bid}.ffn_up.weight", f"blk.{bid}.ffn_down.weight"])
        return req

    def required_tensor_names(self) -> list[str]:
        if self.is_draft_only:
            return self.required_draft_tensor_names()
        req = ["token_embd.weight", "output.weight", "output_norm.weight", "hc_head_read.weight"]
        for bid, blk in enumerate(self.backbone_blocks):
            req.extend([
                f"blk.{bid}.attn_norm.weight",
                f"blk.{bid}.hc_attn_read.weight",
                f"blk.{bid}.hc_attn_write.weight",
                f"blk.{bid}.hc_attn_mix.weight",
                f"blk.{bid}.attn_q.weight",
                f"blk.{bid}.attn_k.weight",
                f"blk.{bid}.attn_v.weight",
                f"blk.{bid}.attn_output.weight",
            ])
            if bid in self._full_indexer_blocks:
                req.extend([
                    f"blk.{bid}.indexer.attn_q_b.weight",
                    f"blk.{bid}.indexer.attn_k.weight",
                    f"blk.{bid}.indexer.proj.weight",
                    f"blk.{bid}.indexer.q_norm.weight",
                    f"blk.{bid}.indexer.q_norm.bias",
                    f"blk.{bid}.indexer.k_norm.weight",
                    f"blk.{bid}.indexer.k_norm.bias",
                ])
            if "M" in blk:
                req.extend([
                    f"blk.{bid}.attn_gate.weight",
                    f"blk.{bid}.ssm_alpha.weight",
                    f"blk.{bid}.ssm_beta.weight",
                    f"blk.{bid}.ssm_conv1d.weight",
                    f"blk.{bid}.ssm_a.weight",
                    f"blk.{bid}.ssm_dt.bias",
                    f"blk.{bid}.ssm_norm.weight",
                ])
            if "-" in blk or "E" in blk:
                req.extend([
                    f"blk.{bid}.ffn_norm.weight",
                    f"blk.{bid}.hc_ffn_read.weight",
                    f"blk.{bid}.hc_ffn_write.weight",
                    f"blk.{bid}.hc_ffn_mix.weight",
                ])
            if "-" in blk:
                req.extend([f"blk.{bid}.ffn_up.weight", f"blk.{bid}.ffn_down.weight"])
            if "E" in blk:
                req.extend([
                    f"blk.{bid}.hc_moe_read.weight",
                    f"blk.{bid}.ffn_pre_exp_norm.weight",
                    f"blk.{bid}.ffn_gate_inp.weight",
                    f"blk.{bid}.ffn_latent_down.weight",
                    f"blk.{bid}.ffn_routed_norm.weight",
                    f"blk.{bid}.ffn_latent_up.weight",
                    f"blk.{bid}.ffn_up_shexp.weight",
                    f"blk.{bid}.ffn_down_shexp.weight",
                    f"blk.{bid}.ffn_up_exps.weight",
                    f"blk.{bid}.ffn_down_exps.weight",
                ])
                if self.use_router_bias:
                    req.append(f"blk.{bid}.exp_probs_b.bias")
        if self.has_draft_tensors:
            req.extend(self.required_draft_tensor_names())
        return req

    def _plan_mtp_tensor(self, bid: int, tail: str, name: str) -> TensorPlan:
        """Map trailing ``blk.{backbone+i}.*`` MTP tensors to ``Mistral5MTP`` checkpoint names
        and runtime ``quant_prefix`` paths."""
        i = bid - self.backbone_block_count
        h = self.hidden_size
        mp = f"mtp_layers.{i}."
        rp = f"model.layers.{bid}."
        q_dim = self.head_count * self.head_dim
        kv_dim = self.head_count_kv * self.head_dim
        v_dim = self.head_count_kv * self.v_head_dim

        # Input projection and megatron/eagle norms exist once at the root of Mistral5MTP
        # (block i == 0). Reject per-layer nextn.* tensors on i > 0 rather than inventing names.
        if tail.startswith("nextn.") and i > 0:
            raise ValueError(
                f"Unsupported multi-layer nemochonk MTP tensor blk.{bid}.{tail}: "
                "Mistral5MTP defines a single root input projection and norm on the first MTP block"
            )
        if tail == "nextn.eh_proj.weight":
            return TensorPlan(
                hf_name="mtp_linear.weight",
                quant_prefix="model.eagle_linear",
                role="linear",
                expected_shape=(h, 2 * h),
                target_fp_dtype=self.text_dtype,
                consumer="draft",
            )
        if tail == "nextn.enorm.weight":
            return TensorPlan(
                hf_name="mtp_norm_e.weight",
                role="norm",
                expected_shape=(h,),
                target_fp_dtype=self.text_dtype,
                consumer="draft",
            )
        if tail == "nextn.hnorm.weight":
            return TensorPlan(
                hf_name="mtp_norm_h.weight",
                role="norm",
                expected_shape=(h,),
                target_fp_dtype=self.text_dtype,
                consumer="draft",
            )
        if tail == "nextn.shared_head_norm.weight":
            return TensorPlan(
                hf_name="mtp_norm.weight",
                role="norm",
                expected_shape=(h,),
                target_fp_dtype=self.text_dtype,
                consumer="draft",
            )

        # Sparse MQA + DSA indexer
        if tail == "attn_norm.weight":
            return TensorPlan(hf_name=f"{mp}attention_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "attn_q.weight":
            return TensorPlan(hf_name=f"{mp}attention.wq.weight", quant_prefix=f"{rp}self_attn.wq", role="linear", expected_shape=(q_dim, h), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "attn_k.weight":
            return TensorPlan(hf_name=f"{mp}attention.wk.weight", quant_prefix=f"{rp}self_attn.wk", role="linear", expected_shape=(kv_dim, h), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "attn_v.weight":
            return TensorPlan(hf_name=f"{mp}attention.wv.weight", quant_prefix=f"{rp}self_attn.wv", role="linear", expected_shape=(v_dim, h), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "attn_output.weight":
            return TensorPlan(hf_name=f"{mp}attention.wo.weight", quant_prefix=f"{rp}self_attn.o_proj", role="linear", expected_shape=(h, self.head_count * self.v_head_dim), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "indexer.attn_q_b.weight":
            return TensorPlan(hf_name=f"{mp}attention.indexer.wq_b.weight", quant_prefix=f"{rp}self_attn.indexer.wq_b", role="linear", expected_shape=(self.idx_heads * self.idx_head_dim, h), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "indexer.attn_k.weight":
            return TensorPlan(hf_name=f"{mp}attention.indexer.wk.weight", role="other", expected_shape=(self.idx_head_dim, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True, consumer="draft")
        if tail == "indexer.proj.weight":
            return TensorPlan(hf_name=f"{mp}attention.indexer.weights_proj.weight", role="other", expected_shape=(self.idx_heads, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True, consumer="draft")
        if tail == "indexer.q_norm.weight":
            return TensorPlan(hf_name=f"{mp}attention.indexer.q_input_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "indexer.q_norm.bias":
            return TensorPlan(hf_name=f"{mp}attention.indexer.q_input_norm.bias", role="other", expected_shape=(h,), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "indexer.k_norm.weight":
            return TensorPlan(hf_name=f"{mp}attention.indexer.k_norm.weight", role="norm", expected_shape=(self.idx_head_dim,), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "indexer.k_norm.bias":
            return TensorPlan(hf_name=f"{mp}attention.indexer.k_norm.bias", role="other", expected_shape=(self.idx_head_dim,), target_fp_dtype=self.text_dtype, consumer="draft")

        # FFN / Latent Shortcut MoE
        if tail == "ffn_norm.weight":
            return TensorPlan(hf_name=f"{mp}ffn_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype, consumer="draft")
        if tail == "ffn_pre_exp_norm.weight":
            if not self.mtp_shortcut_moe:
                raise ValueError(
                    f"{name!r}: ffn_pre_exp_norm present in MTP block, but base mtp config sets shortcut_moe=False"
                )
            return TensorPlan(hf_name=f"{mp}shortcut_moe_pre_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype, consumer="draft")
        if self.mtp_is_moe:
            lat = self.moe_latent_size
            inter = self.moe_inter
            e = self.num_experts
            if tail == "ffn_gate_inp.weight":
                return TensorPlan(hf_name=f"{mp}gate.weight", role="other", expected_shape=(e, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True, consumer="draft")
            if tail == "exp_probs_b.bias":
                return TensorPlan(hf_name=f"{mp}router_biases", role="other", expected_shape=(e,), target_fp_dtype=torch.float32, consumer="draft")
            if tail == "ffn_latent_down.weight":
                return TensorPlan(hf_name=f"{mp}routed_expert_down_proj.weight", role="other", expected_shape=(lat, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True, consumer="draft")
            if tail == "ffn_routed_norm.weight":
                return TensorPlan(hf_name=f"{mp}routed_expert_norm.weight", role="norm", expected_shape=(lat,), target_fp_dtype=self.text_dtype, consumer="draft")
            if tail == "ffn_latent_up.weight":
                return TensorPlan(hf_name=f"{mp}routed_expert_up_proj.weight", role="other", expected_shape=(h, lat), target_fp_dtype=self.text_dtype, dequant_to_fp=True, consumer="draft")
            if tail == "ffn_up_shexp.weight":
                return TensorPlan(hf_name=f"{mp}shared_experts.w1.weight", quant_prefix=f"{rp}mlp.shared_experts.w1", role="linear", expected_shape=(self.shexp_inter, h), target_fp_dtype=self.text_dtype, consumer="draft")
            if tail == "ffn_down_shexp.weight":
                return TensorPlan(hf_name=f"{mp}shared_experts.w2.weight", quant_prefix=f"{rp}mlp.shared_experts.w2", role="linear", expected_shape=(h, self.shexp_inter), target_fp_dtype=self.text_dtype, consumer="draft")
            if tail == "ffn_up_exps.weight":
                return TensorPlan(hf_name=f"{mp}experts.w1.weight", quant_prefix=f"{rp}mlp.experts.w1", role="linear", expected_shape=(e, inter, lat), target_fp_dtype=self.text_dtype, stacked_experts=True, consumer="draft")
            if tail == "ffn_down_exps.weight":
                return TensorPlan(hf_name=f"{mp}experts.w2.weight", quant_prefix=f"{rp}mlp.experts.w2", role="linear", expected_shape=(e, lat, inter), target_fp_dtype=self.text_dtype, stacked_experts=True, consumer="draft")
        else:
            ff = self.ff_length
            if tail == "ffn_up.weight":
                return TensorPlan(hf_name=f"{mp}feed_forward.w1.weight", quant_prefix=f"{rp}mlp.w1", role="linear", expected_shape=(ff, h) if ff else None, target_fp_dtype=self.text_dtype, consumer="draft")
            if tail == "ffn_down.weight":
                return TensorPlan(hf_name=f"{mp}feed_forward.w2.weight", quant_prefix=f"{rp}mlp.w2", role="linear", expected_shape=(h, ff) if ff else None, target_fp_dtype=self.text_dtype, consumer="draft")

        raise ValueError(f"Unmapped nemochonk MTP GGUF tensor: {name!r} (block {bid})")

    def plan_tensor(self, rec: GgufTensorRecord) -> TensorPlan:
        name = rec.name
        lp = self._lm_prefix
        h = self.hidden_size
        nr = self.num_residuals
        vocab_shape = (self.vocab_size, h) if self.vocab_size is not None else None

        if name == "token_embd.weight":
            return TensorPlan(
                hf_name=f"{lp}model.embed_tokens.weight",
                role="embedding",
                expected_shape=vocab_shape,
                target_fp_dtype=self.text_dtype,
                consumer="shared",
            )
        if name == "output.weight":
            return TensorPlan(
                hf_name=f"{lp}lm_head.weight",
                role="lm_head",
                expected_shape=vocab_shape,
                target_fp_dtype=self.text_dtype,
                consumer="shared",
            )
        if name == "output_norm.weight":
            return TensorPlan(
                hf_name=f"{lp}model.norm.weight",
                role="norm",
                expected_shape=(h,),
                target_fp_dtype=self.text_dtype,
            )
        if name == "hc_head_read.weight":
            return TensorPlan(
                hf_name=f"{lp}model.wide_residual_readout.read_logit",
                role="other",
                expected_shape=(nr,),
                target_fp_dtype=torch.float32,
                fp_transform=_inv_read_logit,
            )

        m = _BLK_RE.match(name)
        if m is None:
            raise ValueError(f"Unmapped nemochonk GGUF tensor: {name!r}")
        bid = int(m.group(1))
        if bid < 0 or bid >= self.block_count:
            raise ValueError(f"Layer index {bid} out of range [0, {self.block_count}) for {name!r}")
        if bid >= self.backbone_block_count:
            return self._plan_mtp_tensor(bid, m.group(2), name)
        tail = m.group(2)
        blk = self.blocks[bid]
        bp = f"{lp}model.layers.{bid}."

        # Wide-residual & layernorm common tensors
        if tail == "attn_norm.weight":
            return TensorPlan(hf_name=f"{bp}input_layernorm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype)
        if tail == "hc_attn_read.weight":
            return TensorPlan(hf_name=f"{bp}attention_wide_residual.read_logit", role="other", expected_shape=(nr,), target_fp_dtype=torch.float32, fp_transform=_inv_read_logit)
        if tail == "hc_attn_write.weight":
            return TensorPlan(hf_name=f"{bp}attention_wide_residual.write_logit", role="other", expected_shape=(nr,), target_fp_dtype=torch.float32, fp_transform=_inv_write_logit)
        if tail == "hc_attn_mix.weight":
            return TensorPlan(hf_name=f"{bp}attention_wide_residual.retention_logit", role="other", expected_shape=(nr, nr), target_fp_dtype=torch.float32, fp_transform=self._inv_retention_fn)

        # Mixer tensors: GDP ('M') vs Sparse MQA ('*')
        if "M" in blk:
            # Stock vLLM MistralGDPAttention constructs wqkv_gate / o_proj with quant_config=None;
            # dequantize GDP linear weights cleanly to BF16 without patching vLLM.
            if tail == "attn_q.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wq.weight", role="other", expected_shape=(self.gdp_q_dim, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "attn_k.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wk.weight", role="other", expected_shape=(self.gdp_k_dim, h), row_perm=self._inv_k_perm, target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "attn_v.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wv.weight", role="other", expected_shape=(self.gdp_v_total_dim, h), row_perm=self._inv_v_perm, target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "attn_gate.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wo_gate.weight", role="other", expected_shape=(self.gdp_inner_size, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "attn_output.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.o_proj.weight", role="other", expected_shape=(h, self.gdp_inner_size), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "ssm_alpha.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.w_decay.weight", role="other", expected_shape=(self.gdp_v_heads, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "ssm_beta.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.w_beta.weight", role="other", expected_shape=(self.gdp_v_heads * self.gdp_num_householder, h), row_perm=self._inv_beta_perm, target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "ssm_conv1d.weight":
                conv_dim = self.gdp_q_dim + self.gdp_k_dim + self.gdp_v_total_dim
                return TensorPlan(
                    hf_name=f"{bp}self_attn.conv1d.weight",
                    role="other",
                    expected_shape=(conv_dim, self.gdp_conv_k),
                    target_fp_dtype=self.text_dtype,
                    fp_transform=_make_split_ssm_conv1d(
                        bp,
                        self.gdp_q_dim,
                        self.gdp_k_dim,
                        self.gdp_v_total_dim,
                        self._inv_k_perm,
                        self._inv_v_perm,
                        self.text_dtype,
                    ),
                )
            if tail == "ssm_a.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.A_log", role="other", expected_shape=(self.gdp_v_heads,), target_fp_dtype=torch.float32, fp_transform=_inv_ssm_a)
            if tail == "ssm_dt.bias":
                return TensorPlan(hf_name=f"{bp}self_attn.dt_bias", role="other", expected_shape=(self.gdp_v_heads,), target_fp_dtype=torch.float32)
            if tail == "ssm_norm.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.o_norm.weight", role="norm", expected_shape=(self.gdp_inner_size,), target_fp_dtype=self.text_dtype)
        else:
            q_dim = self.head_count * self.head_dim
            kv_dim = self.head_count_kv * self.head_dim
            v_dim = self.head_count_kv * self.v_head_dim
            if tail == "attn_q.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wq.weight", role="linear", expected_shape=(q_dim, h), target_fp_dtype=self.text_dtype)
            if tail == "attn_k.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wk.weight", role="linear", expected_shape=(kv_dim, h), target_fp_dtype=self.text_dtype)
            if tail == "attn_v.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.wv.weight", role="linear", expected_shape=(v_dim, h), target_fp_dtype=self.text_dtype)
            if tail == "attn_output.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.o_proj.weight", role="linear", expected_shape=(h, self.head_count * self.v_head_dim), target_fp_dtype=self.text_dtype)
            if tail == "indexer.attn_q_b.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.wq_b.weight", role="linear", expected_shape=(self.idx_heads * self.idx_head_dim, h), target_fp_dtype=self.text_dtype)
            if tail == "indexer.attn_k.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.wk.weight", role="other", expected_shape=(self.idx_head_dim, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "indexer.proj.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.weights_proj.weight", role="other", expected_shape=(self.idx_heads, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "indexer.q_norm.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.q_input_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype)
            if tail == "indexer.q_norm.bias":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.q_input_norm.bias", role="other", expected_shape=(h,), target_fp_dtype=self.text_dtype)
            if tail == "indexer.k_norm.weight":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.k_norm.weight", role="norm", expected_shape=(self.idx_head_dim,), target_fp_dtype=self.text_dtype)
            if tail == "indexer.k_norm.bias":
                return TensorPlan(hf_name=f"{bp}self_attn.indexer.k_norm.bias", role="other", expected_shape=(self.idx_head_dim,), target_fp_dtype=self.text_dtype)

        # FFN common tensors
        if "-" in blk or "E" in blk:
            if tail == "ffn_norm.weight":
                return TensorPlan(hf_name=f"{bp}post_attention_layernorm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype)
            if tail == "hc_ffn_read.weight":
                return TensorPlan(hf_name=f"{bp}ffn_wide_residual.read_logit", role="other", expected_shape=(nr,), target_fp_dtype=torch.float32, fp_transform=_inv_read_logit)
            if tail == "hc_ffn_write.weight":
                return TensorPlan(hf_name=f"{bp}ffn_wide_residual.write_logit", role="other", expected_shape=(nr,), target_fp_dtype=torch.float32, fp_transform=_inv_write_logit)
            if tail == "hc_ffn_mix.weight":
                return TensorPlan(hf_name=f"{bp}ffn_wide_residual.retention_logit", role="other", expected_shape=(nr, nr), target_fp_dtype=torch.float32, fp_transform=self._inv_retention_fn)

        # Dense ClampedReLU2FeedForward ('-')
        if "-" in blk:
            ff = self.ff_length
            if tail == "ffn_up.weight":
                return TensorPlan(hf_name=f"{bp}mlp.w1.weight", role="linear", expected_shape=(ff, h) if ff else None, target_fp_dtype=self.text_dtype)
            if tail == "ffn_down.weight":
                return TensorPlan(hf_name=f"{bp}mlp.w2.weight", role="linear", expected_shape=(h, ff) if ff else None, target_fp_dtype=self.text_dtype)

        # Latent Shortcut MoE ('E')
        if "E" in blk:
            lat = self.moe_latent_size
            inter = self.moe_inter
            e = self.num_experts
            if tail == "hc_moe_read.weight":
                return TensorPlan(hf_name=f"{bp}mlp.shortcut_wide_residual.read_logit", role="other", expected_shape=(nr,), target_fp_dtype=torch.float32, fp_transform=_inv_read_logit)
            if tail == "ffn_pre_exp_norm.weight":
                return TensorPlan(hf_name=f"{bp}mlp.shortcut_norm.weight", role="norm", expected_shape=(h,), target_fp_dtype=self.text_dtype)
            if tail == "ffn_gate_inp.weight":
                return TensorPlan(hf_name=f"{bp}mlp.gate.weight", role="other", expected_shape=(e, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "exp_probs_b.bias":
                return TensorPlan(hf_name=f"{bp}mlp.router_biases", role="other", expected_shape=(e,), target_fp_dtype=torch.float32)
            if tail == "ffn_latent_down.weight":
                return TensorPlan(hf_name=f"{bp}mlp.routed_expert_down_proj.weight", role="other", expected_shape=(lat, h), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "ffn_routed_norm.weight":
                return TensorPlan(hf_name=f"{bp}mlp.routed_expert_norm.weight", role="norm", expected_shape=(lat,), target_fp_dtype=self.text_dtype)
            if tail == "ffn_latent_up.weight":
                return TensorPlan(hf_name=f"{bp}mlp.routed_expert_up_proj.weight", role="other", expected_shape=(h, lat), target_fp_dtype=self.text_dtype, dequant_to_fp=True)
            if tail == "ffn_up_shexp.weight":
                return TensorPlan(hf_name=f"{bp}mlp.shared_experts.w1.weight", role="linear", expected_shape=(self.shexp_inter, h), target_fp_dtype=self.text_dtype)
            if tail == "ffn_down_shexp.weight":
                return TensorPlan(hf_name=f"{bp}mlp.shared_experts.w2.weight", role="linear", expected_shape=(h, self.shexp_inter), target_fp_dtype=self.text_dtype)
            if tail == "ffn_up_exps.weight":
                return TensorPlan(hf_name=f"{bp}mlp.experts.w1.weight", role="linear", expected_shape=(e, inter, lat), target_fp_dtype=self.text_dtype, stacked_experts=True)
            if tail == "ffn_down_exps.weight":
                return TensorPlan(hf_name=f"{bp}mlp.experts.w2.weight", role="linear", expected_shape=(e, lat, inter), target_fp_dtype=self.text_dtype, stacked_experts=True)

        raise ValueError(f"Unmapped nemochonk GGUF tensor: {name!r} (block {bid} pattern {blk!r})")
