"""Speculative draft MoE VRAM and KV-cache reserve estimation for ``ora-vllm``."""

from __future__ import annotations

from collections.abc import Container
from pathlib import Path
from typing import Any

from ora_vllm.plugin.recipe import _same_model_ref
from ora_vllm.plugin.uva import _make_logger

logger = _make_logger("vllm.ora_vllm.uva")


def _opt_positive_int(val: Any) -> int:
    """Return a positive ``int`` when ``val`` is a scalar number, else ``0`` (handles list configs)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return int(val) if val > 0 else 0


def _has_separate_draft_model(vcfg: Any, *, known_engine_ids: Container[int] = ()) -> bool:
    """Return True when ``vcfg`` configures a real neural draft model (not ngram/suffix).

    Uses ``spec_cfg.target_model_config`` when available so draft construction contexts that
    replace ``vcfg.model_config`` with ``draft_model_config`` (e.g. ``Qwen4ExpMTP`` and
    ``StandaloneAR``) still resolve the shared per-engine budget.
    """
    spec_cfg = getattr(vcfg, "speculative_config", None) if vcfg is not None else None
    if spec_cfg is None:
        return False
    method = str(getattr(spec_cfg, "method", "") or "").lower()
    if method in ("ngram", "suffix", "prompt_lookup"):
        return False
    draft_mc = getattr(spec_cfg, "draft_model_config", None)
    if draft_mc is None:
        return False
    if id(spec_cfg) in known_engine_ids:
        return True
    target_mc = getattr(spec_cfg, "target_model_config", None)
    if target_mc is None:
        target_mc = getattr(vcfg, "model_config", None)
    return draft_mc is not target_mc


def _embedded_draft_layer_count(hf_cfg: Any, *, target_num_layers: int) -> int:
    raw_mtp_layers = (
        getattr(hf_cfg, "num_nextn_predict_layers", None)
        or getattr(hf_cfg, "num_mtp_layers", None)
        or getattr(hf_cfg, "mtp_num_hidden_layers", None)
        or getattr(hf_cfg, "n_predict", None)
    )
    if raw_mtp_layers is not None and int(raw_mtp_layers) > 0:
        return int(raw_mtp_layers)
    mtp_cfg = getattr(hf_cfg, "mtp_config", None) or getattr(hf_cfg, "mtp", None)
    if isinstance(mtp_cfg, dict) and int(mtp_cfg.get("n_layers", 0) or 0) > 0:
        return int(mtp_cfg["n_layers"])
    ffn_types = getattr(hf_cfg, "ffn_layer_types", None)
    if isinstance(ffn_types, (list, tuple)) and 0 < len(ffn_types) < max(1, target_num_layers):
        return len(ffn_types)
    layer_types = getattr(hf_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and 0 < len(layer_types) < max(1, target_num_layers):
        return len(layer_types)
    return 1


def _count_attention_and_indexer_layers(
    hf_cfg: Any, n_layers: int, *, embedded_draft: bool = False
) -> tuple[int, int]:
    """Return ``(num_attention_layers, num_active_indexer_layers)`` for KV cache estimation."""
    layer_types = getattr(hf_cfg, "layer_types", None)
    if (
        isinstance(layer_types, (list, tuple))
        and layer_types
        and (not embedded_draft or len(layer_types) <= n_layers)
    ):
        attn_layers = sum(
            1
            for lt in layer_types
            if "attention" in str(lt).lower()
            and "linear" not in str(lt).lower()
            and "mamba" not in str(lt).lower()
        )
        attn_layers = max(0, attn_layers)
    else:
        attn_layers = n_layers

    index_topk = getattr(hf_cfg, "index_topk", None)
    if index_topk is None or int(index_topk) <= 0:
        return attn_layers, 0
    if int(getattr(hf_cfg, "index_n_heads", 0) or 0) <= 0:
        return attn_layers, 0
    if not embedded_draft:
        try:
            from vllm.models.mistral.common.layer_pattern import get_mistral5_layer_specs

            specs = get_mistral5_layer_specs(hf_cfg)
            idx_layers = sum(1 for s in specs if s.has_indexer)
            return attn_layers, idx_layers
        except Exception:
            pass
    if (
        isinstance(layer_types, (list, tuple))
        and layer_types
        and (not embedded_draft or len(layer_types) <= n_layers)
    ):
        return attn_layers, sum(1 for lt in layer_types if str(lt) == "full_attention")
    return attn_layers, attn_layers


def _estimate_one_seq_kv_bytes(
    mc: Any,
    cc: Any,
    *,
    tp_size: int,
    pp_size: int,
    kv_dtype_override: str | None = None,
    max_len_override: int | None = None,
    n_layers_override: int | None = None,
    embedded_draft: bool = False,
) -> int:
    if mc is None:
        return 0
    max_len = int(max_len_override or getattr(mc, "max_model_len", 0) or 0)
    hf_cfg = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
    n_layers = (
        int(n_layers_override)
        if n_layers_override is not None
        else (int(getattr(hf_cfg, "num_hidden_layers", 0) or 0) if hf_cfg is not None else 0)
    )
    if max_len <= 0 or n_layers <= 0 or hf_cfg is None:
        return 0
    attn_layers, idx_layers = _count_attention_and_indexer_layers(
        hf_cfg, n_layers, embedded_draft=embedded_draft
    )
    n_attn_local = (attn_layers + pp_size - 1) // pp_size if attn_layers > 0 else 0
    n_idx_local = (idx_layers + pp_size - 1) // pp_size if idx_layers > 0 else 0
    if n_attn_local <= 0 and n_idx_local <= 0:
        return 0

    raw_cache_dt = str(
        kv_dtype_override
        if kv_dtype_override is not None
        else (getattr(cc, "cache_dtype", "auto") or "auto")
    ).lower()
    is_mistral5_dsa = (
        getattr(hf_cfg, "index_topk", None) is not None
        and int(getattr(hf_cfg, "index_topk", 0) or 0) > 0
        and str(getattr(hf_cfg, "model_type", "")).startswith("mistral5")
    )
    if raw_cache_dt == "auto" and is_mistral5_dsa and getattr(hf_cfg, "dsa_fp8_kv_cache", None) is not False:
        # Stock vLLM defaults Mistral 5 DSA to fp8_ds_mla when cache_dtype is auto.
        kv_dt = "fp8_ds_mla"
    elif kv_dtype_override is None and raw_cache_dt == "auto" and getattr(hf_cfg, "dsa_fp8_kv_cache", None) is False:
        kv_dt = "bf16"
    else:
        kv_dt = raw_cache_dt

    kv_elem = 1 if "fp8" in kv_dt else 2
    kv_lora = getattr(hf_cfg, "kv_lora_rank", None)
    if kv_lora is not None and int(kv_lora) > 0:
        rope_d = int(getattr(hf_cfg, "qk_rope_head_dim", 64) or 64)
        bytes_per_layer_tok = (int(kv_lora) + rope_d) * kv_elem
    else:
        n_heads = int(getattr(hf_cfg, "num_attention_heads", 0) or 0)
        n_kv = int(getattr(hf_cfg, "num_key_value_heads", 0) or n_heads)
        n_kv_local = max(1, (n_kv + tp_size - 1) // tp_size)
        hd = int(
            getattr(hf_cfg, "head_dim", 0)
            or (int(getattr(hf_cfg, "hidden_size", 0) or 0) // max(1, n_heads))
        )
        v_hd = int(getattr(hf_cfg, "v_head_dim", 0) or hd)
        bytes_per_layer_tok = n_kv_local * (hd + v_hd) * kv_elem
        if "fp8" in kv_dt and is_mistral5_dsa:
            # DSA FP8 SparseMQA stores one FP32 scale per 128-element tile alongside FP8 K/V.
            bytes_per_layer_tok += n_kv_local * ((hd + v_hd + 127) // 128) * 4

    total = n_attn_local * bytes_per_layer_tok * max_len
    if n_idx_local > 0:
        idx_hd = int(getattr(hf_cfg, "index_head_dim", 128) or 128)
        idx_fp8 = getattr(hf_cfg, "dsa_fp8_indexer", True) is not False
        idx_bytes_tok = (idx_hd + 4) if idx_fp8 else (idx_hd * 2)
        total += n_idx_local * idx_bytes_tok * max_len
    return total


def _wire_bytes_for_moe_sublayer(
    spec_obj: Any,
    shape_n: int,
    shape_k: int,
    num_experts: int,
    *,
    is_bucketed: bool = False,
) -> tuple[int, int]:
    """Return ``(total_wire_bytes, total_gpu_meta_bytes)`` reusing workspace accounting."""
    from ora_vllm.kernels.formats.schemas import ModeloptBlockQuantWeightSchema
    from ora_vllm.plugin.moe.workspace import _moe_sublayer_wire_and_meta_bytes
    from ora_vllm.plugin.recipe import ExactWireExl3Spec, ExactWireGgufSpec

    if shape_n <= 0 or shape_k <= 0 or num_experts <= 0:
        return 0, 0
    if isinstance(spec_obj, ExactWireGgufSpec):
        bpe, meta = _moe_sublayer_wire_and_meta_bytes(
            "gguf",
            ModeloptBlockQuantWeightSchema(block_format=spec_obj.fmt),
            shape_n,
            shape_k,
            num_experts,
            is_bucketed=is_bucketed,
        )
        return bpe * num_experts, meta
    if isinstance(spec_obj, ExactWireExl3Spec):
        bpe, meta = _moe_sublayer_wire_and_meta_bytes(
            "exl3",
            spec_obj.spec,
            shape_n,
            shape_k,
            num_experts,
            is_bucketed=is_bucketed,
        )
        return bpe * num_experts, meta
    return 0, 0


def _is_routed_expert_key(key: str) -> bool:
    parts = key.split(".")
    if "shared_experts" in parts or "shared_expert" in parts:
        return False
    return "experts" in parts


def _is_draft_layer_key(key: str, *, target_num_layers: int) -> bool:
    parts = key.split(".")
    if "mtp" in parts or "mtp_layers" in parts:
        return True
    if target_num_layers <= 0:
        return False
    for i, part in enumerate(parts[:-1]):
        if part == "layers" and parts[i + 1].isdigit():
            if int(parts[i + 1]) >= target_num_layers:
                return True
    return False


def _estimate_gguf_draft_moe_bytes(
    gguf_path: str, base_dir: str, *, draft_tp: int, rope_layout: str = "auto"
) -> tuple[int, int, int] | None:
    """Read only the GGUF header via ``prepare_gguf_stream`` for exact draft MoE byte accounting."""
    from ora_vllm.plugin.gguf_pack.writer import prepare_gguf_stream
    from ora_vllm.plugin.recipe import ExactWireGgufSpec

    try:
        prep = prepare_gguf_stream(
            gguf_path,
            base_dir,
            rope_layout=rope_layout,  # type: ignore[arg-type]
            skip_base_weights=True,
            compute_fingerprint=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("ora-vllm: header-only GGUF draft budget probe failed (%s)", exc)
        return None
    wanted_consumer = "draft" if prep.layout.has_draft_tensors else "backbone"
    total_wire = 0
    total_meta = 0
    stock_resident = 0
    for gname, plan in prep.plans.items():
        if plan.role != "linear" or not (plan.split_experts or plan.stacked_experts):
            continue
        if plan.consumer != wanted_consumer:
            continue
        rec = prep.archive.tensors.get(gname)
        if rec is None or len(rec.shape_hf) != 3:
            continue
        num_exp, rows, cols = (int(x) for x in rec.shape_hf)
        runtime_prefix = (
            plan.quant_prefix
            if plan.quant_prefix is not None
            else plan.hf_name.removesuffix(".weight")
        )
        leaf = runtime_prefix.rsplit(".", 1)[-1]
        if leaf in ("down_proj", "w2", "routed_expert_down_proj"):
            local_n, local_k = rows, max(1, cols // draft_tp)
        else:
            local_n, local_k = max(1, rows // draft_tp), cols
        if plan.dequant_to_fp or rec.is_float:
            stock_resident += num_exp * local_n * local_k * 2
            continue
        sp = ExactWireGgufSpec(fmt=rec.type_name)
        w_b, m_b = _wire_bytes_for_moe_sublayer(sp, local_n, local_k, num_exp)
        total_wire += w_b
        total_meta += m_b
    extra = (256 * 1024 * 1024 + total_meta) if total_wire > 0 else 0
    return total_wire, extra, stock_resident


def _estimate_native_exl3_draft_moe_bytes(
    model_ref: str,
    *,
    draft_tp: int,
    is_embedded: bool,
    target_num_layers: int,
    spec_method: str = "",
    revision: str | None = None,
    load_format: str | None = None,
    plain_proj_stock_bytes: int = 0,
) -> tuple[int, int, int] | None:
    """Inspect a native EXL3 safetensors manifest for exact per-layer routed expert byte accounting."""
    from ora_vllm.plugin.exl3_native.manifest import (
        _MOE_EXPERT_LEAF_RE,
        _MOE_EXPERT_PROJS,
        NativeExl3Manifest,
    )

    model_path = Path(model_ref)
    if not model_path.exists() and (
        model_path.is_absolute() or model_ref.startswith((".", "~")) or "\\" in model_ref
    ):
        return None
    try:
        manifest = NativeExl3Manifest.from_model(
            model_ref, revision=revision, load_format=load_format
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("ora-vllm: native EXL3 draft budget probe failed for %r (%s)", model_ref, exc)
        return None

    # Filter to draft-only layers whenever the draft shares the target checkpoint, OR when a
    # separate MTP checkpoint carries any explicit draft-layer key (including dense/attention-only MTP).
    all_manifest_keys = (
        *manifest.tensors.keys(),
        *manifest.plain_weights,
        *manifest.plain_bare_keys,
    )
    filter_draft_only = is_embedded or (
        "mtp" in spec_method.lower()
        and any(_is_draft_layer_key(k, target_num_layers=target_num_layers) for k in all_manifest_keys)
    )

    exl3_by_layer: dict[str, list[tuple[str, Any]]] = {}
    for prefix, entry in manifest.tensors.items():
        if not _is_routed_expert_key(prefix):
            continue
        if filter_draft_only and not _is_draft_layer_key(prefix, target_num_layers=target_num_layers):
            continue
        parts = prefix.rsplit(".", 2)
        if len(parts) != 3 or _MOE_EXPERT_LEAF_RE.match(f"{parts[1]}.{parts[2]}") is None:
            continue
        exl3_by_layer.setdefault(parts[0], []).append((parts[2], entry))

    total_wire = 0
    total_meta = 0
    for items in exl3_by_layer.values():
        leaves = {leaf for leaf, _ in items}
        # OraExl3Config routes gated SiLU native EXL3 MoE through OraExpertBucketsMoEMethod
        # (is_bucketed=True) and non-gated clamped_relu2 ('w1'/'w2' only) through OraExactWireMoEMethod.
        layer_is_bucketed = not leaves.issubset({"w1", "w2"})
        for leaf, entry in items:
            if leaf in ("down_proj", "w2"):
                local_n, local_k = int(entry.shape_n), max(1, int(entry.shape_k) // draft_tp)
            else:
                local_n, local_k = max(1, int(entry.shape_n) // draft_tp), int(entry.shape_k)
            w_b, m_b = _wire_bytes_for_moe_sublayer(
                entry.to_layer_spec(),
                local_n,
                local_k,
                1,
                is_bucketed=layer_is_bucketed,
            )
            total_wire += w_b
            total_meta += m_b

    stock_resident = 0
    if plain_proj_stock_bytes > 0:
        plain_leaves_by_layer: dict[str, set[str]] = {}
        for key in manifest.plain_weights | manifest.plain_bare_keys:
            if not _is_routed_expert_key(key):
                continue
            if filter_draft_only and not _is_draft_layer_key(key, target_num_layers=target_num_layers):
                continue
            parts = key.split(".")
            leaf = parts[-1]
            if leaf not in _MOE_EXPERT_PROJS:
                continue
            exp_idx = parts.index("experts")
            layer_group = ".".join(parts[: exp_idx + 1])
            if layer_group not in exl3_by_layer:
                plain_leaves_by_layer.setdefault(layer_group, set()).add(leaf)
        for p_leaves in plain_leaves_by_layer.values():
            is_non_gated = p_leaves.issubset({"w1", "w2"}) or p_leaves.issubset({"up_proj", "down_proj"})
            proj_mult = 2 if is_non_gated else 3
            stock_resident += proj_mult * int(plain_proj_stock_bytes)

    if total_wire <= 0 and stock_resident <= 0:
        return None
    extra = (256 * 1024 * 1024 + total_meta) if total_wire > 0 else 0
    return total_wire, extra, stock_resident


def estimate_draft_moe_reserve_bytes(
    vllm_config: Any, *, known_engine_ids: Container[int] = ()
) -> tuple[int, int, int]:
    """Return ``(draft_ora_wire_bytes, draft_extra_bytes, draft_stock_resident_bytes)``.

    Uses exact GGUF header metadata when the draft is a raw ``.gguf`` and exact recipe/layer
    counts for packed/embedded drafts, returning ``(0, 0, 0)`` for model-free speculators
    (such as ngram/suffix where no separate neural draft exists).
    """
    if not _has_separate_draft_model(vllm_config, known_engine_ids=known_engine_ids):
        return 0, 0, 0
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    target_mc = getattr(spec_cfg, "target_model_config", None) or getattr(
        vllm_config, "model_config", None
    )
    draft_mc = getattr(spec_cfg, "draft_model_config", None)
    if draft_mc is None:
        return 0, 0, 0

    hf_root = getattr(draft_mc, "hf_config", None)
    hf_cfg = getattr(draft_mc, "hf_text_config", None) or hf_root
    if hf_cfg is None:
        return 0, 0, 0

    pc = getattr(vllm_config, "parallel_config", None)
    draft_tp = max(
        1,
        int(
            getattr(spec_cfg, "draft_tensor_parallel_size", None)
            or getattr(pc, "tensor_parallel_size", 1)
            or 1
        ),
    )

    # Exact path for raw .gguf drafts: read only GGUF headers (zero tensor payload I/O).
    gguf_path = getattr(hf_cfg, "_ora_gguf_path", None) or getattr(hf_root, "_ora_gguf_path", None)
    if isinstance(gguf_path, str) and gguf_path:
        base_dir = (
            getattr(hf_cfg, "_ora_base_dir", None)
            or getattr(hf_root, "_ora_base_dir", None)
            or str(getattr(draft_mc, "model", "") or "")
        )
        rope_layout = (
            getattr(hf_cfg, "_ora_rope_layout", None)
            or getattr(hf_root, "_ora_rope_layout", None)
            or "auto"
        )
        res = _estimate_gguf_draft_moe_bytes(
            gguf_path, str(base_dir), draft_tp=draft_tp, rope_layout=str(rope_layout)
        )
        if res is not None:
            return res

    target_hf = (
        getattr(target_mc, "hf_text_config", None) or getattr(target_mc, "hf_config", None)
        if target_mc is not None
        else None
    )
    target_num_layers = int(getattr(target_hf, "num_hidden_layers", 0) or 0)
    is_embedded = target_mc is not None and _same_model_ref(
        getattr(draft_mc, "model", None),
        getattr(target_mc, "model", None),
        a_revision=getattr(draft_mc, "revision", None),
        b_revision=getattr(target_mc, "revision", None),
    )

    num_experts = (
        _opt_positive_int(getattr(hf_cfg, "n_routed_experts", None))
        or _opt_positive_int(getattr(hf_cfg, "num_experts", None))
        or _opt_positive_int(getattr(hf_cfg, "num_local_experts", None))
        or _opt_positive_int(getattr(hf_cfg, "moe_num_experts", None))
    )
    hidden = _opt_positive_int(getattr(hf_cfg, "moe_latent_size", None)) or _opt_positive_int(
        getattr(hf_cfg, "hidden_size", None)
    )
    inter = _opt_positive_int(getattr(hf_cfg, "moe_intermediate_size", None)) or _opt_positive_int(
        getattr(hf_cfg, "intermediate_size", None)
    )
    inter_local = max(1, inter // draft_tp) if inter > 0 else 0
    default_gated = getattr(hf_cfg, "moe_latent_size", None) is None

    qcfg = getattr(hf_root, "quantization_config", None)
    if not isinstance(qcfg, dict):
        qcfg = getattr(hf_cfg, "quantization_config", None)

    # Exact path for native EXL3 drafts: read safetensors headers before config-heuristic
    # early exits so checkpoints with num_hidden_layers=0 or alternate expert keys still resolve.
    if isinstance(qcfg, dict) and str(qcfg.get("quant_method", "")).strip().lower() == "exl3":
        draft_model_ref = str(getattr(draft_mc, "model", "") or "")
        if draft_model_ref:
            draft_lc = getattr(spec_cfg, "draft_load_config", None) or getattr(
                vllm_config, "load_config", None
            )
            plain_proj_bytes = (
                num_experts * hidden * inter_local * 2
                if (num_experts > 0 and hidden > 0 and inter_local > 0)
                else 0
            )
            exl3_res = _estimate_native_exl3_draft_moe_bytes(
                draft_model_ref,
                draft_tp=draft_tp,
                is_embedded=is_embedded,
                target_num_layers=target_num_layers,
                spec_method=str(getattr(spec_cfg, "method", "") or ""),
                revision=getattr(draft_mc, "revision", None),
                load_format=getattr(draft_lc, "load_format", None),
                plain_proj_stock_bytes=plain_proj_bytes,
            )
            if exl3_res is not None:
                return exl3_res

    # Count ONLY actual draft MoE layers (never backbone num_hidden_layers on embedded MTP).
    ffn_types = getattr(hf_cfg, "ffn_layer_types", None)
    if is_embedded:
        moe_layers = _embedded_draft_layer_count(hf_cfg, target_num_layers=target_num_layers)
        if isinstance(ffn_types, (list, tuple)) and 0 < len(ffn_types) < max(1, target_num_layers):
            moe_layers = sum(1 for t in ffn_types if str(t).lower() == "moe")
    elif isinstance(ffn_types, (list, tuple)) and ffn_types:
        moe_layers = sum(1 for t in ffn_types if str(t).lower() == "moe")
    else:
        moe_layers = int(getattr(hf_cfg, "num_hidden_layers", 0) or 0)

    if moe_layers <= 0 or num_experts <= 0 or hidden <= 0 or inter <= 0:
        return 0, 0, 0

    if not isinstance(qcfg, dict):
        # All-float (e.g. BF16) MoE draft allocates directly via stock UnquantizedFusedMoEMethod.
        proj_mult = 3 if default_gated else 2
        stock_bytes = moe_layers * num_experts * proj_mult * hidden * inter_local * 2
        return 0, 0, stock_bytes

    from ora_vllm.plugin.moe.bucket_recipe import plan_buckets
    from ora_vllm.plugin.recipe import (
        ExactWireExl3Spec,
        ExactWireGgufSpec,
        get_modelopt_quantized_layers,
        spec_from_block_entry,
    )

    # Check bucketed per-expert MoE recipes first via plan_buckets (exact per-projection assignments).
    bucket_map = qcfg.get("moe_expert_formats")
    if isinstance(bucket_map, dict) and bucket_map:
        total_wire = 0
        total_meta = 0
        matched_layers = 0
        for bkey, bentry in bucket_map.items():
            if is_embedded and not _is_draft_layer_key(bkey, target_num_layers=target_num_layers):
                continue
            if not isinstance(bentry, dict):
                continue
            fmts = bentry.get("formats")
            if not isinstance(fmts, dict):
                continue
            try:
                planned = plan_buckets(bentry, num_experts)
            except ValueError:
                continue
            layer_w = 0
            layer_m = 0
            for b in planned:
                sp = spec_from_block_entry(fmts.get(b.format_name))
                if not isinstance(sp, (ExactWireGgufSpec, ExactWireExl3Spec)):
                    continue
                if b.projection == "down_proj":
                    w_b, m_b = _wire_bytes_for_moe_sublayer(
                        sp, hidden, inter_local, len(b.experts), is_bucketed=True
                    )
                else:
                    w_b, m_b = _wire_bytes_for_moe_sublayer(
                        sp, inter_local, hidden, len(b.experts), is_bucketed=True
                    )
                layer_w += w_b
                layer_m += m_b
            if layer_w > 0:
                total_wire += layer_w
                total_meta += layer_m
                matched_layers += 1
        if matched_layers > 0:
            extra = 256 * 1024 * 1024 + total_meta
            return total_wire, extra, 0

    ql = get_modelopt_quantized_layers(qcfg)
    # Sum exact per-layer routed-expert recipes rather than multiplying the first layer by N.
    layer_projs: dict[str, dict[str, Any]] = {}
    for key, entry in ql.items():
        if not _is_routed_expert_key(key):
            continue
        if is_embedded and not _is_draft_layer_key(key, target_num_layers=target_num_layers):
            continue
        sp = spec_from_block_entry(entry)
        if not isinstance(sp, (ExactWireGgufSpec, ExactWireExl3Spec)):
            continue
        parts = key.split(".")
        leaf = parts[-1]
        exp_idx = parts.index("experts")
        layer_group = ".".join(parts[: exp_idx + 1])
        grp = layer_projs.setdefault(layer_group, {})
        if leaf in ("gate_proj", "up_proj", "w3", "gate_up_proj", "w13"):
            grp["gated"] = True
            grp.setdefault("w13", sp)
        elif leaf in ("w1", "routed_expert_up_proj"):
            grp.setdefault("w13", sp)
        elif leaf in ("down_proj", "w2", "routed_expert_down_proj"):
            grp.setdefault("w2", sp)

    if layer_projs:
        total_wire = 0
        total_meta = 0
        counted = 0
        last_pair: tuple[int, int] = (0, 0)
        for grp in layer_projs.values():
            w13_sp = grp.get("w13")
            w2_sp = grp.get("w2")
            if w13_sp is None or w2_sp is None:
                continue
            w13_n = 2 * inter_local if grp.get("gated", False) else inter_local
            w13_b, m13_b = _wire_bytes_for_moe_sublayer(w13_sp, w13_n, hidden, num_experts)
            w2_b, m2_b = _wire_bytes_for_moe_sublayer(w2_sp, hidden, inter_local, num_experts)
            last_pair = (w13_b + w2_b, m13_b + m2_b)
            total_wire += last_pair[0]
            total_meta += last_pair[1]
            counted += 1
        if counted > 0:
            if counted < moe_layers:
                rem = moe_layers - counted
                total_wire += rem * last_pair[0]
                total_meta += rem * last_pair[1]
            return total_wire, 256 * 1024 * 1024 + total_meta, 0

    base_sp = spec_from_block_entry(qcfg)
    if not isinstance(base_sp, (ExactWireGgufSpec, ExactWireExl3Spec)):
        return 0, 0, 0
    w13_n = 2 * inter_local if default_gated else inter_local
    w13_b, m13_b = _wire_bytes_for_moe_sublayer(base_sp, w13_n, hidden, num_experts)
    w2_b, m2_b = _wire_bytes_for_moe_sublayer(base_sp, hidden, inter_local, num_experts)
    total_wire = moe_layers * (w13_b + w2_b)
    total_meta = moe_layers * (m13_b + m2_b)
    extra_reserve = (256 * 1024 * 1024 + total_meta) if total_wire > 0 else 0
    return total_wire, extra_reserve, 0
