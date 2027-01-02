"""Checkpoint cell discovery for ``ora-vllm tune``."""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

logger = logging.getLogger("ora_vllm.cli")


def _discover_cells_from_checkpoint(
    ckpt_path: Path,
    *,
    base_model: str | None = None,
    rope_layout: str = "auto",
    tp_size: int = 1,
):
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    from collections import Counter

    import torch

    from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K, EXACT_WIRE_SPECS
    from ora_vllm.kernels.tune.quick import AnyTuneCell, MoeDecodeTuneCell, MoePassTuneCell, TuneCell
    from ora_vllm.plugin.moe import CONFIG_KEY as MOE_BUCKETS_KEY
    from ora_vllm.plugin.moe import plan_buckets
    from ora_vllm.plugin.recipe import (
        ExactWireExl3Spec,
        ExactWireGgufSpec,
        canonical_block_quant_format,
        get_modelopt_quantized_layers,
        spec_from_block_entry,
    )

    prep = None
    if ckpt_path.is_file() and ckpt_path.suffix.lower() == ".gguf":
        from ora_vllm.plugin.gguf_pack.writer import build_prepared_config, prepare_gguf_stream

        base = base_model
        if base is None:
            parent = ckpt_path.parent
            if (parent / "config.json").is_file() or (parent / "params.json").is_file():
                base = str(parent)
            else:
                raise ValueError(
                    f"--base-model is required when tuning a raw .gguf without sibling config.json/params.json ({ckpt_path})"
                )
        prep = prepare_gguf_stream(
            ckpt_path,
            base,
            rope_layout=rope_layout,  # type: ignore[arg-type]
            skip_base_weights=True,
            compute_fingerprint=False,
        )
        cfg = build_prepared_config(prep)
    else:
        cfg = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))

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
    shared_inter = int(tcfg.get("shared_expert_intermediate_size") or moe_inter or inter)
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
    n_kv_heads = int(tcfg.get("num_key_value_heads") or tcfg.get("n_kv_heads") or n_heads)
    head_dim = int(tcfg.get("head_dim") or (hidden // max(1, n_heads)))
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    q_lora = int(tcfg.get("q_lora_rank") or 0)
    kv_lora = int(tcfg.get("kv_lora_rank") or 0)
    qk_rope = int(tcfg.get("qk_rope_head_dim") or 0)
    o_lora = int(tcfg.get("o_lora_rank") or 0)
    o_groups = int(tcfg.get("o_groups") or 0)
    hc_mult = int(tcfg.get("hc_mult") or 0)
    engram_heads = int(tcfg.get("engram_n_heads") or 0)
    engram_hd = int(tcfg.get("engram_head_dim") or 0)
    engram_max_ng = int(tcfg.get("engram_max_ngram_size") or 0)
    idx_heads = int(tcfg.get("index_n_heads") or 0)
    idx_hd = int(tcfg.get("index_head_dim") or 0)
    lin_k_heads = int(tcfg.get("linear_num_key_heads") or 0)
    lin_v_heads = int(tcfg.get("linear_num_value_heads") or 0)
    lin_k_hd = int(tcfg.get("linear_key_head_dim") or 0)
    lin_v_hd = int(tcfg.get("linear_value_head_dim") or 0)
    act_str = str(tcfg.get("ffn_type") or tcfg.get("hidden_act") or "").lower()
    model_type = str(tcfg.get("model_type") or cfg.get("model_type") or "").lower()
    moe_act = (
        "clamped_relu2"
        if ("squared_relu" in act_str or "relu2" in act_str or "mistral5" in model_type)
        else "silu"
    )
    act_kind_w2 = 1 if moe_act == "silu" else 2
    act_dtype = torch.float16 if str(tcfg.get("dtype") or tcfg.get("torch_dtype") or "").lower() == "float16" else torch.bfloat16

    counts: Counter[AnyTuneCell] = Counter()

    def _add(cell: AnyTuneCell, weight: int = 1) -> None:
        if isinstance(cell, TuneCell):
            if cell.shape_n > 0 and cell.shape_k > 0 and cell.shape_k % CHUNK_K == 0:
                counts[cell] += weight
        elif isinstance(cell, MoeDecodeTuneCell):
            if (
                cell.shape_n > 0
                and cell.shape_n % 128 == 0
                and cell.shape_k > 0
                and cell.shape_k % CHUNK_K == 0
                and cell.topk >= 1
            ):
                counts[cell] += weight
        elif isinstance(cell, MoePassTuneCell):
            if (
                cell.hidden > 0
                and cell.hidden % CHUNK_K == 0
                and cell.inter > 0
                and cell.inter % CHUNK_K == 0
                and cell.e_local >= 1
                and cell.topk >= 1
            ):
                counts[cell] += weight

    qcfg = cfg.get("quantization_config") or {}
    ql = get_modelopt_quantized_layers(qcfg)

    # 1. Exact tensor shapes from raw .gguf stream when available (handles latent/MLA/hybrid shapes verbatim).
    gguf_moe_by_layer: dict[str, dict[str, tuple[str, tuple[int, ...]]]] = {}
    gguf_dense_by_parent: dict[str, dict[str, tuple[str, int, int]]] = {}
    if prep is not None:
        from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS

        fmt_by_ggml = {int(f.ggml_type): name for name, f in BLOCK_QUANT_FORMATS.items()}
        for rec_name, rec in prep.archive.tensors.items():
            plan = prep.plans.get(rec_name)
            if plan is None or plan.role == "drop" or plan.dequant_to_fp:
                continue
            fmt = fmt_by_ggml.get(int(rec.ggml_type))
            if fmt is None or fmt not in EXACT_WIRE_SPECS:
                continue
            if plan.split_experts or plan.stacked_experts:
                dst = plan.hf_name.removesuffix(".weight")
                parent, _, leaf = dst.rpartition(".")
                gguf_moe_by_layer.setdefault(parent, {})[leaf] = (fmt, tuple(int(x) for x in rec.shape_hf))
            elif plan.role == "linear" and len(rec.shape_hf) == 2:
                dst = plan.hf_name.removesuffix(".weight")
                parent, _, leaf = dst.rpartition(".")
                n_dim, k_dim = int(rec.shape_hf[0]), int(rec.shape_hf[1])
                gguf_dense_by_parent.setdefault(parent, {})[leaf] = (fmt, n_dim, k_dim)
            elif plan.role == "lm_head" and len(rec.shape_hf) == 2:
                _add(TuneCell("gguf", fmt, int(rec.shape_hf[0]), int(rec.shape_hf[1]), allow_scratch=False))

        for _parent, leaves in gguf_dense_by_parent.items():
            # Coalesce fused QKV and gate_up shards matching OraLinearMethod._merge_shard_specs
            used: set[str] = set()
            for qk_group in (("q_proj", "k_proj", "v_proj"), ("wq", "wk", "wv")):
                if any(k in leaves for k in qk_group):
                    present = [(k, leaves[k]) for k in qk_group if k in leaves]
                    if len(present) == 3 and present[0][1][0] == present[1][1][0] == present[2][1][0] and present[0][1][2] == present[1][1][2] == present[2][1][2]:
                        _add(TuneCell("gguf", present[0][1][0], sum(x[1][1] for x in present), present[0][1][2]))
                        used.update(k for k, _ in present)
            for gu_group in (("gate_proj", "up_proj"), ("w1", "w3"), ("wq_a", "wkv")):
                if gu_group[0] in leaves and gu_group[1] in leaves:
                    g_fmt, g_n, g_k = leaves[gu_group[0]]
                    u_fmt, u_n, u_k = leaves[gu_group[1]]
                    if g_fmt == u_fmt and g_k == u_k:
                        _add(TuneCell("gguf", g_fmt, g_n + u_n, g_k))
                        used.update(gu_group)
            for leaf, (fmt, n_dim, k_dim) in leaves.items():
                if leaf not in used:
                    _add(TuneCell("gguf", fmt, n_dim, k_dim))

        for _parent, leaves in gguf_moe_by_layer.items():
            w13_info = leaves.get("gate_up_proj") or leaves.get("w1") or leaves.get("gate_proj") or leaves.get("w3") or leaves.get("up_proj")
            w2_info = leaves.get("down_proj") or leaves.get("w2")
            if w13_info is None or w2_info is None or topk <= 0:
                continue
            fmt13, s13 = w13_info
            fmt2, s2 = w2_info
            if len(s13) != 3 or len(s2) != 3:
                continue
            e_cnt = int(s2[0])
            h_dim, i_dim = int(s2[1]), int(s2[2])
            w13_n = (2 * i_dim) if moe_act == "silu" else i_dim
            _add(MoeDecodeTuneCell("gguf", fmt13, w13_n, h_dim, topk, act_kind=0, fuse_finalize=False))
            _add(MoeDecodeTuneCell("gguf", fmt2, h_dim, i_dim, topk, act_kind=act_kind_w2, fuse_finalize=True))
            _add(MoePassTuneCell("gguf", fmt13, fmt2, h_dim, i_dim, e_cnt, topk, activation=moe_act))
    else:
        # 2. Packed checkpoint directory (ModelOpt GGUF and/or Humming EXL3 + moe_expert_formats).
        by_parent: dict[str, dict[str, str]] = {}
        for name, entry in ql.items():
            fmt = canonical_block_quant_format(entry)
            if fmt is None or fmt not in EXACT_WIRE_SPECS:
                continue
            parent, _, leaf = name.rpartition(".")
            by_parent.setdefault(parent, {})[leaf] = fmt

        for parent, leaves in by_parent.items():
            if parent.endswith(".experts") or ".experts." in parent:
                fmt13 = (
                    leaves.get("gate_up_proj")
                    or leaves.get("w1")
                    or leaves.get("gate_proj")
                    or leaves.get("w3")
                    or leaves.get("up_proj")
                )
                fmt2 = leaves.get("down_proj") or leaves.get("w2")
                if fmt13 and fmt2 and moe_hidden and moe_inter and num_experts and topk:
                    w13_n = (2 * moe_inter) if moe_act == "silu" else moe_inter
                    _add(MoeDecodeTuneCell("gguf", fmt13, w13_n, moe_hidden, topk, act_kind=0, fuse_finalize=False))
                    _add(MoeDecodeTuneCell("gguf", fmt2, moe_hidden, moe_inter, topk, act_kind=act_kind_w2, fuse_finalize=True))
                    _add(MoePassTuneCell("gguf", fmt13, fmt2, moe_hidden, moe_inter, num_experts, topk, activation=moe_act))
                continue
            if "self_attn" in parent or parent.endswith(".attn"):
                q_fmt = leaves.get("q_proj") or leaves.get("wq")
                k_fmt = leaves.get("k_proj") or leaves.get("wk")
                v_fmt = leaves.get("v_proj") or leaves.get("wv")
                if q_fmt and k_fmt == q_fmt and v_fmt == q_fmt and q_dim and kv_dim and hidden:
                    _add(TuneCell("gguf", q_fmt, q_dim + 2 * kv_dim, hidden))
                else:
                    if q_fmt and q_dim and hidden:
                        _add(TuneCell("gguf", q_fmt, q_dim, hidden))
                    if k_fmt and v_fmt == k_fmt and kv_dim and hidden:
                        _add(TuneCell("gguf", k_fmt, 2 * kv_dim, hidden))
                    else:
                        if k_fmt and kv_dim and hidden:
                            _add(TuneCell("gguf", k_fmt, kv_dim, hidden))
                        if v_fmt and kv_dim and hidden:
                            _add(TuneCell("gguf", v_fmt, kv_dim, hidden))
                if "gate_proj" in leaves and q_dim and hidden:
                    _add(TuneCell("gguf", leaves["gate_proj"], q_dim, hidden))
                o_fmt = leaves.get("o_proj") or leaves.get("wo")
                if o_fmt and hidden and q_dim:
                    _add(TuneCell("gguf", o_fmt, hidden, q_dim))
                if "wq_a" in leaves and "wkv" in leaves and q_lora and hidden:
                    wkv_n = (kv_lora + qk_rope) if kv_lora else kv_dim
                    if wkv_n:
                        if leaves["wq_a"] == leaves["wkv"]:
                            _add(TuneCell("gguf", leaves["wq_a"], q_lora + wkv_n, hidden))
                        else:
                            _add(TuneCell("gguf", leaves["wq_a"], q_lora, hidden))
                            _add(TuneCell("gguf", leaves["wkv"], wkv_n, hidden))
                else:
                    if "wq_a" in leaves and q_lora and hidden:
                        _add(TuneCell("gguf", leaves["wq_a"], q_lora, hidden))
                    if "wkv" in leaves and hidden:
                        wkv_n = (kv_lora + qk_rope) if kv_lora else kv_dim
                        if wkv_n:
                            _add(TuneCell("gguf", leaves["wkv"], wkv_n, hidden))
                if "wq_b" in leaves and q_dim and q_lora:
                    _add(TuneCell("gguf", leaves["wq_b"], q_dim, q_lora))
                if "wo_b" in leaves and hidden and o_groups and o_lora:
                    _add(TuneCell("gguf", leaves["wo_b"], hidden, o_groups * o_lora))
            elif parent.endswith(".indexer") and "wq_b" in leaves and idx_heads and idx_hd and q_lora:
                _add(TuneCell("gguf", leaves["wq_b"], idx_heads * idx_hd, q_lora))
            elif parent.endswith(".engram") and "wkv" in leaves and hc_mult and hidden and engram_heads and engram_hd and engram_max_ng >= 2:
                _add(TuneCell("gguf", leaves["wkv"], (hc_mult + 1) * hidden, (engram_max_ng - 1) * engram_heads * engram_hd))
            elif "linear_attn" in parent:
                if "in_proj_qkvz" in leaves and hidden and lin_k_heads and lin_v_heads and lin_k_hd and lin_v_hd:
                    _add(TuneCell("gguf", leaves["in_proj_qkvz"], 2 * lin_k_heads * lin_k_hd + 2 * lin_v_heads * lin_v_hd, hidden))
                if "in_proj_ba" in leaves and hidden and lin_v_heads:
                    _add(TuneCell("gguf", leaves["in_proj_ba"], 2 * lin_v_heads, hidden))
                if "out_proj" in leaves and hidden and lin_v_heads and lin_v_hd:
                    _add(TuneCell("gguf", leaves["out_proj"], hidden, lin_v_heads * lin_v_hd))
            elif "shared_expert" in parent:
                g_fmt = leaves.get("gate_proj") or leaves.get("w1")
                u_fmt = leaves.get("up_proj") or leaves.get("w3")
                if g_fmt and u_fmt == g_fmt and shared_inter and hidden:
                    _add(TuneCell("gguf", g_fmt, 2 * shared_inter, hidden))
                else:
                    if g_fmt and shared_inter and hidden:
                        _add(TuneCell("gguf", g_fmt, shared_inter, hidden))
                    if u_fmt and shared_inter and hidden:
                        _add(TuneCell("gguf", u_fmt, shared_inter, hidden))
                d_fmt = leaves.get("down_proj") or leaves.get("w2")
                if d_fmt and hidden and shared_inter:
                    _add(TuneCell("gguf", d_fmt, hidden, shared_inter))
            elif "mlp" in parent or parent.endswith(".ffn"):
                g_fmt = leaves.get("gate_proj") or leaves.get("w1")
                u_fmt = leaves.get("up_proj") or leaves.get("w3")
                if g_fmt and u_fmt == g_fmt and inter and hidden:
                    _add(TuneCell("gguf", g_fmt, 2 * inter, hidden))
                else:
                    if g_fmt and inter and hidden:
                        _add(TuneCell("gguf", g_fmt, inter, hidden))
                    if u_fmt and inter and hidden:
                        _add(TuneCell("gguf", u_fmt, inter, hidden))
                d_fmt = leaves.get("down_proj") or leaves.get("w2")
                if d_fmt and hidden and inter:
                    _add(TuneCell("gguf", d_fmt, hidden, inter))

        # 3. Bucketed MoE (moe_expert_formats: EXL3 or GGUF mixed per-expert formats)
        mef = qcfg.get(MOE_BUCKETS_KEY)
        if isinstance(mef, dict) and num_experts and topk and moe_hidden and moe_inter:
            for _prefix, entry in mef.items():
                if not isinstance(entry, dict):
                    continue
                fmts = entry.get("formats") or {}
                try:
                    buckets = plan_buckets(entry, num_experts)
                except ValueError:
                    continue
                for b in buckets:
                    sp = spec_from_block_entry(fmts[b.format_name])
                    is_down = b.projection == "down_proj"
                    sn, sk = (moe_hidden, moe_inter) if is_down else (moe_inter, moe_hidden)
                    if isinstance(sp, ExactWireGgufSpec):
                        _add(
                            MoeDecodeTuneCell(
                                "gguf",
                                sp.fmt,
                                sn,
                                sk,
                                topk,
                                act_kind=1 if is_down else 0,
                                fuse_finalize=False,
                                e_local=len(b.experts),
                                num_experts=num_experts,
                                is_bucketed=True,
                            ),
                            weight=len(b.experts),
                        )

        # 3b. Humming / Ora EXL3 checkpoints (quant_method in {"humming", "ora"})
        # Enumerate actual per-layer projection shapes via vLLM's safetensors metadata reader
        # (reads *.safetensors headers in local dirs, including symlinked shards) so dynamic
        # per-shard EXL3 recipes discover every distinct runtime cell and per-rank TP geometry.
        if str(qcfg.get("quant_method", "")).strip().lower() in ("humming", "ora"):
            from vllm.model_executor.layers.vocab_parallel_embedding import pad_vocab_size
            from vllm.transformers_utils.config import get_safetensors_params_metadata

            from ora_vllm.plugin.lm_head import (
                compute_aligned_vocab_span,
                resolve_lm_head_trellis_spec,
            )
            from ora_vllm.plugin.recipe import _resolve_humming_direct, _resolve_single_humming

            raw_meta = get_safetensors_params_metadata(str(ckpt_path)) if ckpt_path.is_dir() else {}
            tensor_shapes: dict[str, tuple[int, ...]] = {
                k: tuple(int(d) for d in meta["shape"])
                for k, meta in raw_meta.items()
                if k != "__metadata__"
                and isinstance(meta, dict)
                and isinstance(meta.get("shape"), list)
            }

            _HF_TO_VLLM_SHARD_AND_FUSED = (
                (".self_attn.q_proj", ".self_attn.qkv_proj.q", ".self_attn.qkv_proj"),
                (".self_attn.k_proj", ".self_attn.qkv_proj.k", ".self_attn.qkv_proj"),
                (".self_attn.v_proj", ".self_attn.qkv_proj.v", ".self_attn.qkv_proj"),
                (".self_attn.gate_proj", ".self_attn.output_gate_proj", None),
                (".mlp.gate_proj", ".mlp.gate_up_proj.0", ".mlp.gate_up_proj"),
                (".mlp.up_proj", ".mlp.gate_up_proj.1", ".mlp.gate_up_proj"),
                (".self_attn.wq", ".self_attn.qkv_proj.q", ".self_attn.qkv_proj"),
                (".self_attn.wk", ".self_attn.qkv_proj.k", ".self_attn.qkv_proj"),
                (".self_attn.wv", ".self_attn.qkv_proj.v", ".self_attn.qkv_proj"),
                (".mlp.w1", ".mlp.gate_up_proj.0", ".mlp.gate_up_proj"),
                (".mlp.w3", ".mlp.gate_up_proj.1", ".mlp.gate_up_proj"),
            )

            def _resolve_exl3_header_prefix(pfx: str):
                # Match serving precedence (recipe/resolve.py): explicit shard rule -> explicit HF rule ->
                # explicit fused rule -> top-level default.
                direct_cands: list[str] = []
                fused_cands: list[str] = []
                for hf_suf, vllm_suf, fused_suf in _HF_TO_VLLM_SHARD_AND_FUSED:
                    if pfx.endswith(hf_suf):
                        base_pfx = pfx[: -len(hf_suf)]
                        direct_cands.append(base_pfx + vllm_suf)
                        if fused_suf is not None:
                            fused_cands.append(base_pfx + fused_suf)
                direct_cands.append(pfx)
                direct_cands.extend(fused_cands)
                for cand in direct_cands:
                    matched, sp_c = _resolve_humming_direct(qcfg, cand)
                    if matched:
                        return sp_c if isinstance(sp_c, ExactWireExl3Spec) else None
                sp_def = _resolve_single_humming(qcfg, direct_cands[0])
                return sp_def if isinstance(sp_def, ExactWireExl3Spec) else None

            def _local_tp_dims(pfx: str, sn: int, sk: int) -> tuple[int, int]:
                if tp_size == 1:
                    return sn, sk
                leaf = pfx.rsplit(".", 1)[-1]
                if leaf in ("o_proj", "wo", "down_proj", "w2", "out_proj"):
                    return (sn, sk // tp_size) if sk % tp_size == 0 else (sn, sk)
                if leaf in ("k_proj", "v_proj", "wk", "wv"):
                    if n_kv_heads > 0 and tp_size > n_kv_heads and tp_size % n_kv_heads == 0:
                        return (sn // n_kv_heads, sk) if sn % n_kv_heads == 0 else (sn, sk)
                    return (sn // tp_size, sk) if sn % tp_size == 0 else (sn, sk)
                if leaf in ("q_proj", "wq", "gate_proj", "up_proj", "w1", "w3", "output_gate_proj", "qkv_proj", "gate_up_proj"):
                    return (sn // tp_size, sk) if sn % tp_size == 0 else (sn, sk)
                return sn, sk

            def _add_trellis_lm_head(trellis_spec) -> None:
                logical_n = trellis_spec.logical_vocab_size
                # Match stock vLLM VocabParallelEmbedding: pad_vocab_size(org_vocab_size, 64)
                # first, then partition across tp_size ranks.
                padded_part = pad_vocab_size(logical_n)
                if padded_part % tp_size != 0:
                    padded_part = pad_vocab_size(logical_n, pad_to=math.lcm(64, tp_size))
                per_part = padded_part // tp_size
                seen_phys: set[int] = set()
                for rank in range(tp_size):
                    lo = min(rank * per_part, logical_n)
                    hi = min((rank + 1) * per_part, logical_n)
                    if hi <= lo:
                        continue
                    phys_n = compute_aligned_vocab_span(lo, hi, trellis_spec.padded_vocab_size).phys_n
                    if phys_n not in seen_phys:
                        seen_phys.add(phys_n)
                        _add(
                            TuneCell(
                                "exl3",
                                trellis_spec.exl3_spec.format_label,
                                phys_n,
                                trellis_spec.hidden_size,
                                act_dtype=act_dtype,
                                allow_scratch=False,
                            )
                        )

            discovered_from_headers = False
            skipped_unaligned: set[tuple[str, int, int]] = set()
            if tensor_shapes:
                exl3_prefixes = sorted(
                    k[: -len(".qtip_su")] for k in tensor_shapes if k.endswith(".qtip_su")
                )
                for pfx in exl3_prefixes:
                    if ".experts." in pfx:
                        continue
                    w_shape = tensor_shapes.get(f"{pfx}.weight")
                    su_shape = tensor_shapes.get(f"{pfx}.qtip_su")
                    if not w_shape or not su_shape or len(w_shape) != 2 or len(su_shape) != 1:
                        continue
                    if pfx.rsplit(".", 1)[-1] == "lm_head":
                        trellis = resolve_lm_head_trellis_spec(qcfg, pfx)
                        if trellis is not None:
                            _add_trellis_lm_head(trellis)
                            discovered_from_headers = True
                            continue
                    sp = _resolve_exl3_header_prefix(pfx)
                    if isinstance(sp, ExactWireExl3Spec):
                        sk = int(su_shape[0])
                        sv_shape = tensor_shapes.get(f"{pfx}.qtip_sv")
                        ws_shape = tensor_shapes.get(f"{pfx}.weight_scale")
                        if sv_shape and len(sv_shape) == 1:
                            sn = int(sv_shape[0])
                        elif ws_shape and len(ws_shape) >= 1:
                            sn = int(ws_shape[0])
                        else:
                            sn = (int(w_shape[1]) * 4) // sp.spec.k2
                        loc_n, loc_k = _local_tp_dims(pfx, sn, sk)
                        if loc_k % CHUNK_K != 0:
                            key = (pfx.rsplit(".", 1)[-1], loc_n, loc_k)
                            if key not in skipped_unaligned:
                                skipped_unaligned.add(key)
                                print(
                                    f"warning: skipping {key[0]} ({loc_n}x{loc_k}) at --tp {tp_size}: "
                                    f"local K={loc_k} is not a multiple of {CHUNK_K}",
                                    file=sys.stderr,
                                )
                        _add(TuneCell("exl3", sp.fmt, loc_n, loc_k, act_dtype=act_dtype))
                        discovered_from_headers = True

            if not discovered_from_headers:
                if q_dim and kv_dim and hidden:
                    sp_qkv = _resolve_single_humming(qcfg, "model.layers.0.self_attn.qkv_proj")
                    if isinstance(sp_qkv, ExactWireExl3Spec):
                        q_loc = q_dim // tp_size if q_dim % tp_size == 0 else q_dim
                        kv_div = n_kv_heads if (n_kv_heads > 0 and tp_size > n_kv_heads and tp_size % n_kv_heads == 0) else tp_size
                        kv_loc = kv_dim // kv_div if kv_dim % kv_div == 0 else kv_dim
                        _add(TuneCell("exl3", sp_qkv.fmt, q_loc + 2 * kv_loc, hidden, act_dtype=act_dtype))
                    sp_o = _resolve_single_humming(qcfg, "model.layers.0.self_attn.o_proj")
                    if isinstance(sp_o, ExactWireExl3Spec):
                        q_loc = q_dim // tp_size if q_dim % tp_size == 0 else q_dim
                        _add(TuneCell("exl3", sp_o.fmt, hidden, q_loc, act_dtype=act_dtype))
                if not (num_experts and topk and moe_hidden and moe_inter and not isinstance(mef, dict)) and inter and hidden:
                    sp_gu = _resolve_single_humming(qcfg, "model.layers.0.mlp.gate_up_proj")
                    if isinstance(sp_gu, ExactWireExl3Spec):
                        gu_loc = (2 * inter) // tp_size if (2 * inter) % tp_size == 0 else (2 * inter)
                        _add(TuneCell("exl3", sp_gu.fmt, gu_loc, hidden, act_dtype=act_dtype))
                    sp_dn = _resolve_single_humming(qcfg, "model.layers.0.mlp.down_proj")
                    if isinstance(sp_dn, ExactWireExl3Spec):
                        in_loc = inter // tp_size if inter % tp_size == 0 else inter
                        _add(TuneCell("exl3", sp_dn.fmt, hidden, in_loc, act_dtype=act_dtype))
                trellis_cfg = resolve_lm_head_trellis_spec(qcfg, "lm_head")
                if trellis_cfg is not None:
                    _add_trellis_lm_head(trellis_cfg)

            if num_experts and topk and moe_hidden and moe_inter and not isinstance(mef, dict):
                sp_w13 = _resolve_single_humming(qcfg, "model.layers.0.mlp.experts.w13_proj")
                sp_w2 = _resolve_single_humming(qcfg, "model.layers.0.mlp.experts.w2_proj")
                w13_n = (2 * moe_inter) if moe_act == "silu" else moe_inter
                if isinstance(sp_w13, ExactWireExl3Spec):
                    _add(
                        MoeDecodeTuneCell(
                            "exl3", sp_w13.fmt, w13_n, moe_hidden, topk,
                            act_kind=0, fuse_finalize=False, act_dtype=act_dtype,
                        ),
                        weight=num_experts,
                    )
                if isinstance(sp_w2, ExactWireExl3Spec):
                    _add(
                        MoeDecodeTuneCell(
                            "exl3", sp_w2.fmt, moe_hidden, moe_inter, topk,
                            act_kind=act_kind_w2, fuse_finalize=True, act_dtype=act_dtype,
                        ),
                        weight=num_experts,
                    )
                if isinstance(sp_w13, ExactWireExl3Spec) and isinstance(sp_w2, ExactWireExl3Spec):
                    _add(
                        MoePassTuneCell(
                            "exl3", sp_w13.fmt, sp_w2.fmt, moe_hidden, moe_inter,
                            num_experts, topk, activation=moe_act, act_dtype=act_dtype,
                        ),
                        weight=num_experts,
                    )

        # 3c. Native ExLlamaV3 safetensors checkpoints (quant_method == "exl3")
        if str(qcfg.get("quant_method", "")).strip().lower() == "exl3":
            from ora_vllm.plugin.exl3_native import _MOE_EXPERT_LEAF_RE, NativeExl3Manifest

            manifest = NativeExl3Manifest.from_model(str(ckpt_path))
            exl3_moe_by_layer: dict[str, dict[str, set[str]]] = {}
            for pfx, sp in manifest.tensors.items():
                parts = pfx.rsplit(".", 2)
                if len(parts) == 3 and _MOE_EXPERT_LEAF_RE.match(f"{parts[1]}.{parts[2]}"):
                    exl3_moe_by_layer.setdefault(parts[0], {}).setdefault(parts[2], set()).add(sp.format_label)
                else:
                    _add(TuneCell("exl3", sp.format_label, sp.shape_n, sp.shape_k, act_dtype=act_dtype))
            if num_experts and topk and moe_hidden and moe_inter:
                skipped_bucketed = 0
                skipped_mixed = 0
                for _moe_pfx, projs in exl3_moe_by_layer.items():
                    if moe_act != "clamped_relu2":
                        # Gated SiLU native EXL3 MoE serves via OraExpertBucketsMoEMethod,
                        # whose planner does not read uniform exact_moe_exl3_key entries.
                        skipped_bucketed += 1
                        continue
                    w13_fmts = projs.get("w1", set())
                    w2_fmts = projs.get("w2", set())
                    if len(w13_fmts) == 1 and len(w2_fmts) == 1:
                        f13 = next(iter(w13_fmts))
                        f2 = next(iter(w2_fmts))
                        _add(
                            MoeDecodeTuneCell(
                                "exl3", f13, moe_inter, moe_hidden, topk,
                                act_kind=0, fuse_finalize=False, act_dtype=act_dtype,
                            ),
                            weight=num_experts,
                        )
                        _add(
                            MoeDecodeTuneCell(
                                "exl3", f2, moe_hidden, moe_inter, topk,
                                act_kind=act_kind_w2, fuse_finalize=True, act_dtype=act_dtype,
                            ),
                            weight=num_experts,
                        )
                        _add(
                            MoePassTuneCell(
                                "exl3", f13, f2, moe_hidden, moe_inter,
                                num_experts, topk, activation=moe_act, act_dtype=act_dtype,
                            ),
                            weight=num_experts,
                        )
                    else:
                        skipped_mixed += 1
                if skipped_bucketed:
                    logger.info(
                        "ora-vllm tune: skipping %d gated native EXL3 MoE layer(s) "
                        "(bucketed EXL3 MoE does not read uniform EXL3 tuning entries)",
                        skipped_bucketed,
                    )
                if skipped_mixed:
                    logger.info(
                        "ora-vllm tune: skipping %d mixed-rate clamped_relu2 native EXL3 MoE layer(s)",
                        skipped_mixed,
                    )

        # 4. Quantized GGUF lm_head
        gguf_emb = qcfg.get("gguf_embeddings") or {}
        lm_entry = gguf_emb.get("lm_head") if isinstance(gguf_emb, dict) else None
        if isinstance(lm_entry, dict):
            lm_fmt = (
                canonical_block_quant_format(lm_entry)
                or str(lm_entry.get("ggml_type_name") or "").upper()
            )
            lm_shape = lm_entry.get("shape")
            if lm_fmt in EXACT_WIRE_SPECS and isinstance(lm_shape, list) and len(lm_shape) == 2:
                _add(TuneCell("gguf", lm_fmt, int(lm_shape[0]), int(lm_shape[1]), allow_scratch=False))

    # Deduplicate bucketed GGUF MoE decode cells by their persistent store key, keeping the
    # highest-weight representative (e_local, num_experts) per key so distinct buckets
    # never collide and overwrite each other during tuning.
    from ora_vllm.kernels.tune.store import exact_moe_gguf_key

    deduped: Counter[AnyTuneCell] = Counter()
    bucket_groups: dict[str, list[tuple[MoeDecodeTuneCell, int]]] = {}
    for cell, freq in counts.items():
        if isinstance(cell, MoeDecodeTuneCell) and cell.is_bucketed and cell.family == "gguf":
            skey = exact_moe_gguf_key(
                cell.fmt, cell.shape_n, cell.shape_k, cell.topk,
                cell.act_kind, cell.fuse_finalize,
                e_local=cell.e_local, num_experts=cell.num_experts,
            )
            bucket_groups.setdefault(skey, []).append((cell, freq))
        else:
            deduped[cell] += freq
    for grp in bucket_groups.values():
        total_w = sum(f for _, f in grp)
        rep_cell = max(grp, key=lambda item: (item[1], item[0].e_local, repr(item[0])))[0]
        deduped[rep_cell] = total_w

    def _sort_key(item: tuple[AnyTuneCell, int]):
        cell, freq = item
        # Tune hottest MoE decode & dense cells first, then grouped/prefill MoE passes.
        tier = 0 if isinstance(cell, MoeDecodeTuneCell) else (1 if isinstance(cell, TuneCell) else 2)
        return (tier, -freq, repr(cell))

    return [cell for cell, _ in sorted(deduped.items(), key=_sort_key)]
