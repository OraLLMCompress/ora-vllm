"""Cumulative GGUF and ModelOpt tuning-cell contributors for ``ora-vllm tune``."""

from __future__ import annotations

from typing import Any

from ora_vllm.cli.tune_discovery.collector import CellCollector
from ora_vllm.cli.tune_discovery.geometry import DiscoveryGeometry


def add_gguf_stream_cells(
    collector: CellCollector, geom: DiscoveryGeometry, prep: Any
) -> None:
    """Discover exact tensor shapes from a prepared raw ``.gguf`` archive stream."""
    from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS
    from ora_vllm.kernels.formats.schemas import BLOCK_QUANT_FORMATS
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell

    fmt_by_ggml = {int(f.ggml_type): name for name, f in BLOCK_QUANT_FORMATS.items()}
    gguf_moe_by_layer: dict[str, dict[str, tuple[str, tuple[int, ...]]]] = {}
    gguf_dense_by_parent: dict[str, dict[str, tuple[str, int, int]]] = {}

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
            gguf_moe_by_layer.setdefault(parent, {})[leaf] = (
                fmt,
                tuple(int(x) for x in rec.shape_hf),
            )
        elif plan.role == "linear" and len(rec.shape_hf) == 2:
            dst = plan.hf_name.removesuffix(".weight")
            parent, _, leaf = dst.rpartition(".")
            n_dim, k_dim = int(rec.shape_hf[0]), int(rec.shape_hf[1])
            gguf_dense_by_parent.setdefault(parent, {})[leaf] = (fmt, n_dim, k_dim)
        elif plan.role == "lm_head" and len(rec.shape_hf) == 2:
            collector.add(
                TuneCell(
                    "gguf",
                    fmt,
                    int(rec.shape_hf[0]),
                    int(rec.shape_hf[1]),
                    allow_scratch=False,
                )
            )

    for _parent, leaves in gguf_dense_by_parent.items():
        # Coalesce fused QKV and gate_up shards matching OraLinearMethod._merge_shard_specs.
        used: set[str] = set()
        for qk_group in (("q_proj", "k_proj", "v_proj"), ("wq", "wk", "wv")):
            if any(k in leaves for k in qk_group):
                present = [(k, leaves[k]) for k in qk_group if k in leaves]
                if (
                    len(present) == 3
                    and present[0][1][0] == present[1][1][0] == present[2][1][0]
                    and present[0][1][2] == present[1][1][2] == present[2][1][2]
                ):
                    collector.add(
                        TuneCell(
                            "gguf",
                            present[0][1][0],
                            sum(x[1][1] for x in present),
                            present[0][1][2],
                        )
                    )
                    used.update(k for k, _ in present)
        for gu_group in (("gate_proj", "up_proj"), ("w1", "w3"), ("wq_a", "wkv")):
            if gu_group[0] in leaves and gu_group[1] in leaves:
                g_fmt, g_n, g_k = leaves[gu_group[0]]
                u_fmt, u_n, u_k = leaves[gu_group[1]]
                if g_fmt == u_fmt and g_k == u_k:
                    collector.add(TuneCell("gguf", g_fmt, g_n + u_n, g_k))
                    used.update(gu_group)
        for leaf, (fmt, n_dim, k_dim) in leaves.items():
            if leaf not in used:
                collector.add(TuneCell("gguf", fmt, n_dim, k_dim))

    for _parent, leaves in gguf_moe_by_layer.items():
        w13_info = (
            leaves.get("gate_up_proj")
            or leaves.get("w1")
            or leaves.get("gate_proj")
            or leaves.get("w3")
            or leaves.get("up_proj")
        )
        w2_info = leaves.get("down_proj") or leaves.get("w2")
        if w13_info is None or w2_info is None or geom.topk <= 0:
            continue
        fmt13, s13 = w13_info
        fmt2, s2 = w2_info
        if len(s13) != 3 or len(s2) != 3:
            continue
        e_cnt = int(s2[0])
        h_dim, i_dim = int(s2[1]), int(s2[2])
        w13_n = (2 * i_dim) if geom.moe_act == "silu" else i_dim
        collector.add(
            MoeDecodeTuneCell("gguf", fmt13, w13_n, h_dim, geom.topk, act_kind=0, fuse_finalize=False)
        )
        collector.add(
            MoeDecodeTuneCell(
                "gguf", fmt2, h_dim, i_dim, geom.topk, act_kind=geom.act_kind_w2, fuse_finalize=True
            )
        )
        collector.add(
            MoePassTuneCell("gguf", fmt13, fmt2, h_dim, i_dim, e_cnt, geom.topk, activation=geom.moe_act)
        )


def _add_packed_attn_cells(
    collector: CellCollector, geom: DiscoveryGeometry, leaves: dict[str, str]
) -> None:
    from ora_vllm.kernels.tune.quick import TuneCell

    q_fmt = leaves.get("q_proj") or leaves.get("wq")
    k_fmt = leaves.get("k_proj") or leaves.get("wk")
    v_fmt = leaves.get("v_proj") or leaves.get("wv")
    if q_fmt and k_fmt == q_fmt and v_fmt == q_fmt and geom.q_dim and geom.kv_dim and geom.hidden:
        collector.add(TuneCell("gguf", q_fmt, geom.q_dim + 2 * geom.kv_dim, geom.hidden))
    else:
        if q_fmt and geom.q_dim and geom.hidden:
            collector.add(TuneCell("gguf", q_fmt, geom.q_dim, geom.hidden))
        if k_fmt and v_fmt == k_fmt and geom.kv_dim and geom.hidden:
            collector.add(TuneCell("gguf", k_fmt, 2 * geom.kv_dim, geom.hidden))
        else:
            if k_fmt and geom.kv_dim and geom.hidden:
                collector.add(TuneCell("gguf", k_fmt, geom.kv_dim, geom.hidden))
            if v_fmt and geom.kv_dim and geom.hidden:
                collector.add(TuneCell("gguf", v_fmt, geom.kv_dim, geom.hidden))
    if "gate_proj" in leaves and geom.q_dim and geom.hidden:
        collector.add(TuneCell("gguf", leaves["gate_proj"], geom.q_dim, geom.hidden))
    o_fmt = leaves.get("o_proj") or leaves.get("wo")
    if o_fmt and geom.hidden and geom.q_dim:
        collector.add(TuneCell("gguf", o_fmt, geom.hidden, geom.q_dim))
    if "wq_a" in leaves and "wkv" in leaves and geom.q_lora and geom.hidden:
        wkv_n = (geom.kv_lora + geom.qk_rope) if geom.kv_lora else geom.kv_dim
        if wkv_n:
            if leaves["wq_a"] == leaves["wkv"]:
                collector.add(TuneCell("gguf", leaves["wq_a"], geom.q_lora + wkv_n, geom.hidden))
            else:
                collector.add(TuneCell("gguf", leaves["wq_a"], geom.q_lora, geom.hidden))
                collector.add(TuneCell("gguf", leaves["wkv"], wkv_n, geom.hidden))
    else:
        if "wq_a" in leaves and geom.q_lora and geom.hidden:
            collector.add(TuneCell("gguf", leaves["wq_a"], geom.q_lora, geom.hidden))
        if "wkv" in leaves and geom.hidden:
            wkv_n = (geom.kv_lora + geom.qk_rope) if geom.kv_lora else geom.kv_dim
            if wkv_n:
                collector.add(TuneCell("gguf", leaves["wkv"], wkv_n, geom.hidden))
    if "wq_b" in leaves and geom.q_dim and geom.q_lora:
        collector.add(TuneCell("gguf", leaves["wq_b"], geom.q_dim, geom.q_lora))
    if "wo_b" in leaves and geom.hidden and geom.o_groups and geom.o_lora:
        collector.add(TuneCell("gguf", leaves["wo_b"], geom.hidden, geom.o_groups * geom.o_lora))


def _add_packed_mlp_cells(
    collector: CellCollector, hidden: int, inter_dim: int, leaves: dict[str, str]
) -> None:
    from ora_vllm.kernels.tune.quick import TuneCell

    g_fmt = leaves.get("gate_proj") or leaves.get("w1")
    u_fmt = leaves.get("up_proj") or leaves.get("w3")
    if g_fmt and u_fmt == g_fmt and inter_dim and hidden:
        collector.add(TuneCell("gguf", g_fmt, 2 * inter_dim, hidden))
    else:
        if g_fmt and inter_dim and hidden:
            collector.add(TuneCell("gguf", g_fmt, inter_dim, hidden))
        if u_fmt and inter_dim and hidden:
            collector.add(TuneCell("gguf", u_fmt, inter_dim, hidden))
    d_fmt = leaves.get("down_proj") or leaves.get("w2")
    if d_fmt and hidden and inter_dim:
        collector.add(TuneCell("gguf", d_fmt, hidden, inter_dim))


def add_modelopt_packed_cells(
    collector: CellCollector, geom: DiscoveryGeometry, qcfg: dict[str, Any]
) -> None:
    """Discover dense and uniform-MoE GGUF cells from ModelOpt ``quantized_layers``."""
    from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell, MoePassTuneCell, TuneCell
    from ora_vllm.plugin.recipe import (
        canonical_block_quant_format,
        get_modelopt_quantized_layers,
    )

    ql = get_modelopt_quantized_layers(qcfg)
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
            if fmt13 and fmt2 and geom.moe_hidden and geom.moe_inter and geom.num_experts and geom.topk:
                w13_n = (2 * geom.moe_inter) if geom.moe_act == "silu" else geom.moe_inter
                collector.add(
                    MoeDecodeTuneCell(
                        "gguf", fmt13, w13_n, geom.moe_hidden, geom.topk, act_kind=0, fuse_finalize=False
                    )
                )
                collector.add(
                    MoeDecodeTuneCell(
                        "gguf",
                        fmt2,
                        geom.moe_hidden,
                        geom.moe_inter,
                        geom.topk,
                        act_kind=geom.act_kind_w2,
                        fuse_finalize=True,
                    )
                )
                collector.add(
                    MoePassTuneCell(
                        "gguf",
                        fmt13,
                        fmt2,
                        geom.moe_hidden,
                        geom.moe_inter,
                        geom.num_experts,
                        geom.topk,
                        activation=geom.moe_act,
                    )
                )
            continue
        if "self_attn" in parent or parent.endswith(".attn"):
            _add_packed_attn_cells(collector, geom, leaves)
        elif parent.endswith(".indexer") and "wq_b" in leaves and geom.idx_heads and geom.idx_hd and geom.q_lora:
            collector.add(TuneCell("gguf", leaves["wq_b"], geom.idx_heads * geom.idx_hd, geom.q_lora))
        elif (
            parent.endswith(".engram")
            and "wkv" in leaves
            and geom.hc_mult
            and geom.hidden
            and geom.engram_heads
            and geom.engram_hd
            and geom.engram_max_ng >= 2
        ):
            collector.add(
                TuneCell(
                    "gguf",
                    leaves["wkv"],
                    (geom.hc_mult + 1) * geom.hidden,
                    (geom.engram_max_ng - 1) * geom.engram_heads * geom.engram_hd,
                )
            )
        elif "linear_attn" in parent:
            if (
                "in_proj_qkvz" in leaves
                and geom.hidden
                and geom.lin_k_heads
                and geom.lin_v_heads
                and geom.lin_k_hd
                and geom.lin_v_hd
            ):
                collector.add(
                    TuneCell(
                        "gguf",
                        leaves["in_proj_qkvz"],
                        2 * geom.lin_k_heads * geom.lin_k_hd + 2 * geom.lin_v_heads * geom.lin_v_hd,
                        geom.hidden,
                    )
                )
            if "in_proj_ba" in leaves and geom.hidden and geom.lin_v_heads:
                collector.add(TuneCell("gguf", leaves["in_proj_ba"], 2 * geom.lin_v_heads, geom.hidden))
            if "out_proj" in leaves and geom.hidden and geom.lin_v_heads and geom.lin_v_hd:
                collector.add(
                    TuneCell("gguf", leaves["out_proj"], geom.hidden, geom.lin_v_heads * geom.lin_v_hd)
                )
        elif "shared_expert" in parent:
            _add_packed_mlp_cells(collector, geom.hidden, geom.shared_inter, leaves)
        elif "mlp" in parent or parent.endswith(".ffn"):
            _add_packed_mlp_cells(collector, geom.hidden, geom.inter, leaves)


def add_bucketed_moe_cells(
    collector: CellCollector, geom: DiscoveryGeometry, qcfg: dict[str, Any]
) -> None:
    """Discover bucketed GGUF MoE decode cells from ``moe_expert_formats``."""
    from ora_vllm.plugin.moe import CONFIG_KEY as MOE_BUCKETS_KEY

    mef = qcfg.get(MOE_BUCKETS_KEY)
    if not (
        isinstance(mef, dict)
        and geom.num_experts
        and geom.topk
        and geom.moe_hidden
        and geom.moe_inter
    ):
        return
    from ora_vllm.kernels.tune.quick import MoeDecodeTuneCell
    from ora_vllm.plugin.moe import plan_buckets
    from ora_vllm.plugin.recipe import ExactWireGgufSpec, spec_from_block_entry

    for _prefix, entry in mef.items():
        if not isinstance(entry, dict):
            continue
        fmts = entry.get("formats") or {}
        try:
            buckets = plan_buckets(entry, geom.num_experts)
        except ValueError:
            continue
        for b in buckets:
            sp = spec_from_block_entry(fmts[b.format_name])
            is_down = b.projection == "down_proj"
            sn, sk = (geom.moe_hidden, geom.moe_inter) if is_down else (geom.moe_inter, geom.moe_hidden)
            if isinstance(sp, ExactWireGgufSpec):
                collector.add(
                    MoeDecodeTuneCell(
                        "gguf",
                        sp.fmt,
                        sn,
                        sk,
                        geom.topk,
                        act_kind=1 if is_down else 0,
                        fuse_finalize=False,
                        e_local=len(b.experts),
                        num_experts=geom.num_experts,
                        is_bucketed=True,
                    ),
                    weight=len(b.experts),
                )


def add_gguf_lm_head_cells(collector: CellCollector, qcfg: dict[str, Any]) -> None:
    """Discover quantized GGUF ``lm_head`` cells from ``gguf_embeddings``."""
    gguf_emb = qcfg.get("gguf_embeddings") or {}
    lm_entry = gguf_emb.get("lm_head") if isinstance(gguf_emb, dict) else None
    if not isinstance(lm_entry, dict):
        return
    from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS
    from ora_vllm.kernels.tune.quick import TuneCell
    from ora_vllm.plugin.recipe import canonical_block_quant_format

    lm_fmt = (
        canonical_block_quant_format(lm_entry)
        or str(lm_entry.get("ggml_type_name") or "").upper()
    )
    lm_shape = lm_entry.get("shape")
    if lm_fmt in EXACT_WIRE_SPECS and isinstance(lm_shape, list) and len(lm_shape) == 2:
        collector.add(
            TuneCell("gguf", lm_fmt, int(lm_shape[0]), int(lm_shape[1]), allow_scratch=False)
        )
