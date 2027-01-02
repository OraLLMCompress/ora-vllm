"""Typed discovery geometry parsed once from a checkpoint ``config.json``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DiscoveryGeometry:
    """Normalized model dimensions and activation metadata for ``ora-vllm tune`` discovery.

    Uses discovery's exact fallback precedence and zero-means-skip semantics; runtime
    VRAM estimators keep their own configuration adapters.
    """

    hidden: int
    inter: int
    moe_hidden: int
    moe_inter: int
    shared_inter: int
    num_experts: int
    topk: int
    n_kv_heads: int
    q_dim: int
    kv_dim: int
    q_lora: int
    kv_lora: int
    qk_rope: int
    o_lora: int
    o_groups: int
    hc_mult: int
    engram_heads: int
    engram_hd: int
    engram_max_ng: int
    idx_heads: int
    idx_hd: int
    lin_k_heads: int
    lin_v_heads: int
    lin_k_hd: int
    lin_v_hd: int
    moe_act: str
    act_kind_w2: int
    act_dtype: Any

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> DiscoveryGeometry:
        import torch

        tcfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        moe_cfg = tcfg.get("moe") if isinstance(tcfg.get("moe"), dict) else {}

        hidden = int(tcfg.get("hidden_size") or tcfg.get("dim") or 0)
        inter = int(tcfg.get("intermediate_size") or tcfg.get("hidden_dim") or 0)
        moe_hidden = int(
            tcfg.get("moe_latent_size") or moe_cfg.get("expert_latent_dim") or hidden
        )
        moe_inter = int(
            tcfg.get("moe_intermediate_size")
            or moe_cfg.get("expert_hidden_dim")
            or inter
        )
        shared_inter = int(
            tcfg.get("shared_expert_intermediate_size") or moe_inter or inter
        )
        num_experts = int(
            tcfg.get("num_experts")
            or tcfg.get("n_routed_experts")
            or tcfg.get("num_local_experts")
            or moe_cfg.get("num_experts")
            or 0
        )
        topk = int(
            tcfg.get("num_experts_per_tok")
            or moe_cfg.get("num_experts_per_tok")
            or tcfg.get("top_k")
            or 0
        )
        n_heads = int(tcfg.get("num_attention_heads") or tcfg.get("n_heads") or 0)
        n_kv_heads = int(
            tcfg.get("num_key_value_heads") or tcfg.get("n_kv_heads") or n_heads
        )
        head_dim = int(tcfg.get("head_dim") or (hidden // max(1, n_heads)))
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim

        act_str = str(tcfg.get("ffn_type") or tcfg.get("hidden_act") or "").lower()
        model_type = str(tcfg.get("model_type") or cfg.get("model_type") or "").lower()
        moe_act = (
            "clamped_relu2"
            if ("squared_relu" in act_str or "relu2" in act_str or "mistral5" in model_type)
            else "silu"
        )
        act_kind_w2 = 1 if moe_act == "silu" else 2
        dtype_name = str(tcfg.get("dtype") or tcfg.get("torch_dtype") or "").lower()
        act_dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16

        return cls(
            hidden=hidden,
            inter=inter,
            moe_hidden=moe_hidden,
            moe_inter=moe_inter,
            shared_inter=shared_inter,
            num_experts=num_experts,
            topk=topk,
            n_kv_heads=n_kv_heads,
            q_dim=q_dim,
            kv_dim=kv_dim,
            q_lora=int(tcfg.get("q_lora_rank") or 0),
            kv_lora=int(tcfg.get("kv_lora_rank") or 0),
            qk_rope=int(tcfg.get("qk_rope_head_dim") or 0),
            o_lora=int(tcfg.get("o_lora_rank") or 0),
            o_groups=int(tcfg.get("o_groups") or 0),
            hc_mult=int(tcfg.get("hc_mult") or 0),
            engram_heads=int(tcfg.get("engram_n_heads") or 0),
            engram_hd=int(tcfg.get("engram_head_dim") or 0),
            engram_max_ng=int(tcfg.get("engram_max_ngram_size") or 0),
            idx_heads=int(tcfg.get("index_n_heads") or 0),
            idx_hd=int(tcfg.get("index_head_dim") or 0),
            lin_k_heads=int(tcfg.get("linear_num_key_heads") or 0),
            lin_v_heads=int(tcfg.get("linear_num_value_heads") or 0),
            lin_k_hd=int(tcfg.get("linear_key_head_dim") or 0),
            lin_v_hd=int(tcfg.get("linear_value_head_dim") or 0),
            moe_act=moe_act,
            act_kind_w2=act_kind_w2,
            act_dtype=act_dtype,
        )
