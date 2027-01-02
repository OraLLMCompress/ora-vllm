"""Cumulative Humming/Ora EXL3 and native ExLlamaV3 tuning-cell contributors."""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any

from ora_vllm.cli.tune_discovery.collector import CellCollector
from ora_vllm.cli.tune_discovery.geometry import DiscoveryGeometry

logger = logging.getLogger("ora_vllm.cli")

_HF_TO_VLLM_SHARD_AND_FUSED: tuple[tuple[str, str, str | None], ...] = (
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


def _resolve_exl3_header_prefix(qcfg: dict[str, Any], pfx: str) -> Any:
    """Resolve an EXL3 safetensors prefix with serving precedence (``recipe/resolve.py``).

    Precedence: explicit shard rule -> explicit HF rule -> explicit fused rule ->
    top-level default.
    """
    from ora_vllm.plugin.recipe import (
        ExactWireExl3Spec,
        _resolve_humming_direct,
        _resolve_single_humming,
    )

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


def _local_tp_dims(
    pfx: str, sn: int, sk: int, *, tp_size: int, n_kv_heads: int
) -> tuple[int, int]:
    if tp_size == 1:
        return sn, sk
    leaf = pfx.rsplit(".", 1)[-1]
    if leaf in ("o_proj", "wo", "down_proj", "w2", "out_proj"):
        return (sn, sk // tp_size) if sk % tp_size == 0 else (sn, sk)
    if leaf in ("k_proj", "v_proj", "wk", "wv"):
        if n_kv_heads > 0 and tp_size > n_kv_heads and tp_size % n_kv_heads == 0:
            return (sn // n_kv_heads, sk) if sn % n_kv_heads == 0 else (sn, sk)
        return (sn // tp_size, sk) if sn % tp_size == 0 else (sn, sk)
    if leaf in (
        "q_proj",
        "wq",
        "gate_proj",
        "up_proj",
        "w1",
        "w3",
        "output_gate_proj",
        "qkv_proj",
        "gate_up_proj",
    ):
        return (sn // tp_size, sk) if sn % tp_size == 0 else (sn, sk)
    return sn, sk


def _add_trellis_lm_head(
    collector: CellCollector, trellis_spec: Any, *, tp_size: int, act_dtype: Any
) -> None:
    from vllm.model_executor.layers.vocab_parallel_embedding import pad_vocab_size

    from ora_vllm.kernels.tune.quick import TuneCell
    from ora_vllm.plugin.lm_head import compute_aligned_vocab_span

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
            collector.add(
                TuneCell(
                    "exl3",
                    trellis_spec.exl3_spec.format_label,
                    phys_n,
                    trellis_spec.hidden_size,
                    act_dtype=act_dtype,
                    allow_scratch=False,
                )
            )


def _add_humming_exl3_header_cells(
    collector: CellCollector,
    geom: DiscoveryGeometry,
    ckpt_path: Path,
    qcfg: dict[str, Any],
    *,
    tp_size: int,
) -> bool:
    from vllm.transformers_utils.config import get_safetensors_params_metadata

    from ora_vllm.kernels.formats.gguf.exact_wire import CHUNK_K
    from ora_vllm.kernels.tune.quick import TuneCell
    from ora_vllm.plugin.lm_head import resolve_lm_head_trellis_spec
    from ora_vllm.plugin.recipe import ExactWireExl3Spec

    raw_meta = get_safetensors_params_metadata(str(ckpt_path)) if ckpt_path.is_dir() else {}
    tensor_shapes: dict[str, tuple[int, ...]] = {
        k: tuple(int(d) for d in meta["shape"])
        for k, meta in raw_meta.items()
        if k != "__metadata__"
        and isinstance(meta, dict)
        and isinstance(meta.get("shape"), list)
    }
    discovered_from_headers = False
    skipped_unaligned: set[tuple[str, int, int]] = set()
    if not tensor_shapes:
        return False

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
                _add_trellis_lm_head(collector, trellis, tp_size=tp_size, act_dtype=geom.act_dtype)
                discovered_from_headers = True
                continue
        sp = _resolve_exl3_header_prefix(qcfg, pfx)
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
            loc_n, loc_k = _local_tp_dims(
                pfx, sn, sk, tp_size=tp_size, n_kv_heads=geom.n_kv_heads
            )
            if loc_k % CHUNK_K != 0:
                key = (pfx.rsplit(".", 1)[-1], loc_n, loc_k)
                if key not in skipped_unaligned:
                    skipped_unaligned.add(key)
                    print(
                        f"warning: skipping {key[0]} ({loc_n}x{loc_k}) at --tp {tp_size}: "
                        f"local K={loc_k} is not a multiple of {CHUNK_K}",
                        file=sys.stderr,
                    )
            collector.add(TuneCell("exl3", sp.fmt, loc_n, loc_k, act_dtype=geom.act_dtype))
            discovered_from_headers = True
    return discovered_from_headers


def add_humming_exl3_cells(
    collector: CellCollector,
    geom: DiscoveryGeometry,
    ckpt_path: Path,
    qcfg: dict[str, Any],
    *,
    tp_size: int,
) -> None:
    """Discover dense, trellis-LM-head, and uniform-MoE cells for ``humming`` / ``ora`` EXL3."""
    if str(qcfg.get("quant_method", "")).strip().lower() not in ("humming", "ora"):
        return
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell
    from ora_vllm.plugin.lm_head import resolve_lm_head_trellis_spec
    from ora_vllm.plugin.moe import CONFIG_KEY as MOE_BUCKETS_KEY
    from ora_vllm.plugin.recipe import ExactWireExl3Spec, _resolve_single_humming

    mef = qcfg.get(MOE_BUCKETS_KEY)
    has_uniform_moe = bool(
        geom.num_experts
        and geom.topk
        and geom.moe_hidden
        and geom.moe_inter
        and not isinstance(mef, dict)
    )

    if not _add_humming_exl3_header_cells(
        collector, geom, ckpt_path, qcfg, tp_size=tp_size
    ):
        if geom.q_dim and geom.kv_dim and geom.hidden:
            sp_qkv = _resolve_single_humming(qcfg, "model.layers.0.self_attn.qkv_proj")
            if isinstance(sp_qkv, ExactWireExl3Spec):
                q_loc = geom.q_dim // tp_size if geom.q_dim % tp_size == 0 else geom.q_dim
                kv_div = (
                    geom.n_kv_heads
                    if (
                        geom.n_kv_heads > 0
                        and tp_size > geom.n_kv_heads
                        and tp_size % geom.n_kv_heads == 0
                    )
                    else tp_size
                )
                kv_loc = geom.kv_dim // kv_div if geom.kv_dim % kv_div == 0 else geom.kv_dim
                collector.add(
                    TuneCell("exl3", sp_qkv.fmt, q_loc + 2 * kv_loc, geom.hidden, act_dtype=geom.act_dtype)
                )
            sp_o = _resolve_single_humming(qcfg, "model.layers.0.self_attn.o_proj")
            if isinstance(sp_o, ExactWireExl3Spec):
                q_loc = geom.q_dim // tp_size if geom.q_dim % tp_size == 0 else geom.q_dim
                collector.add(TuneCell("exl3", sp_o.fmt, geom.hidden, q_loc, act_dtype=geom.act_dtype))
        if not has_uniform_moe and geom.inter and geom.hidden:
            sp_gu = _resolve_single_humming(qcfg, "model.layers.0.mlp.gate_up_proj")
            if isinstance(sp_gu, ExactWireExl3Spec):
                gu_loc = (
                    (2 * geom.inter) // tp_size
                    if (2 * geom.inter) % tp_size == 0
                    else (2 * geom.inter)
                )
                collector.add(TuneCell("exl3", sp_gu.fmt, gu_loc, geom.hidden, act_dtype=geom.act_dtype))
            sp_dn = _resolve_single_humming(qcfg, "model.layers.0.mlp.down_proj")
            if isinstance(sp_dn, ExactWireExl3Spec):
                in_loc = geom.inter // tp_size if geom.inter % tp_size == 0 else geom.inter
                collector.add(TuneCell("exl3", sp_dn.fmt, geom.hidden, in_loc, act_dtype=geom.act_dtype))
        trellis_cfg = resolve_lm_head_trellis_spec(qcfg, "lm_head")
        if trellis_cfg is not None:
            _add_trellis_lm_head(collector, trellis_cfg, tp_size=tp_size, act_dtype=geom.act_dtype)

    if has_uniform_moe:
        sp_w13 = _resolve_single_humming(qcfg, "model.layers.0.mlp.experts.w13_proj")
        sp_w2 = _resolve_single_humming(qcfg, "model.layers.0.mlp.experts.w2_proj")
        w13_n = (2 * geom.moe_inter) if geom.moe_act == "silu" else geom.moe_inter
        if isinstance(sp_w13, ExactWireExl3Spec):
            collector.add(
                MoeDecodeTuneCell(
                    "exl3",
                    sp_w13.fmt,
                    w13_n,
                    geom.moe_hidden,
                    geom.topk,
                    act_kind=0,
                    fuse_finalize=False,
                    act_dtype=geom.act_dtype,
                ),
                weight=geom.num_experts,
            )
        if isinstance(sp_w2, ExactWireExl3Spec):
            collector.add(
                MoeDecodeTuneCell(
                    "exl3",
                    sp_w2.fmt,
                    geom.moe_hidden,
                    geom.moe_inter,
                    geom.topk,
                    act_kind=geom.act_kind_w2,
                    fuse_finalize=True,
                    act_dtype=geom.act_dtype,
                ),
                weight=geom.num_experts,
            )
        if isinstance(sp_w13, ExactWireExl3Spec) and isinstance(sp_w2, ExactWireExl3Spec):
            collector.add(
                MoePassTuneCell(
                    "exl3",
                    sp_w13.fmt,
                    sp_w2.fmt,
                    geom.moe_hidden,
                    geom.moe_inter,
                    geom.num_experts,
                    geom.topk,
                    activation=geom.moe_act,
                    act_dtype=geom.act_dtype,
                ),
                weight=geom.num_experts,
            )


def add_native_exl3_cells(
    collector: CellCollector, geom: DiscoveryGeometry, ckpt_path: Path, qcfg: dict[str, Any]
) -> None:
    """Discover dense and uniform clamped-ReLU2 MoE cells for native ExLlamaV3 checkpoints."""
    if str(qcfg.get("quant_method", "")).strip().lower() != "exl3":
        return
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell
    from ora_vllm.plugin.exl3_native import _MOE_EXPERT_LEAF_RE, NativeExl3Manifest

    manifest = NativeExl3Manifest.from_model(str(ckpt_path))
    exl3_moe_by_layer: dict[str, dict[str, set[str]]] = {}
    for pfx, sp in manifest.tensors.items():
        parts = pfx.rsplit(".", 2)
        if len(parts) == 3 and _MOE_EXPERT_LEAF_RE.match(f"{parts[1]}.{parts[2]}"):
            exl3_moe_by_layer.setdefault(parts[0], {}).setdefault(parts[2], set()).add(
                sp.format_label
            )
        else:
            collector.add(
                TuneCell("exl3", sp.format_label, sp.shape_n, sp.shape_k, act_dtype=geom.act_dtype)
            )
    if geom.num_experts and geom.topk and geom.moe_hidden and geom.moe_inter:
        skipped_bucketed = 0
        skipped_mixed = 0
        for _moe_pfx, projs in exl3_moe_by_layer.items():
            if geom.moe_act != "clamped_relu2":
                # Gated SiLU native EXL3 MoE serves via OraExpertBucketsMoEMethod,
                # whose planner does not read uniform exact_moe_exl3_key entries.
                skipped_bucketed += 1
                continue
            w13_fmts = projs.get("w1", set())
            w2_fmts = projs.get("w2", set())
            if len(w13_fmts) == 1 and len(w2_fmts) == 1:
                f13 = next(iter(w13_fmts))
                f2 = next(iter(w2_fmts))
                collector.add(
                    MoeDecodeTuneCell(
                        "exl3",
                        f13,
                        geom.moe_inter,
                        geom.moe_hidden,
                        geom.topk,
                        act_kind=0,
                        fuse_finalize=False,
                        act_dtype=geom.act_dtype,
                    ),
                    weight=geom.num_experts,
                )
                collector.add(
                    MoeDecodeTuneCell(
                        "exl3",
                        f2,
                        geom.moe_hidden,
                        geom.moe_inter,
                        geom.topk,
                        act_kind=geom.act_kind_w2,
                        fuse_finalize=True,
                        act_dtype=geom.act_dtype,
                    ),
                    weight=geom.num_experts,
                )
                collector.add(
                    MoePassTuneCell(
                        "exl3",
                        f13,
                        f2,
                        geom.moe_hidden,
                        geom.moe_inter,
                        geom.num_experts,
                        geom.topk,
                        activation=geom.moe_act,
                        act_dtype=geom.act_dtype,
                    ),
                    weight=geom.num_experts,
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
