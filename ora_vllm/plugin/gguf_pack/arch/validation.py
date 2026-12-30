"""Cross-architecture validation of planned GGUF -> ModelOpt checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ora_vllm.plugin.gguf_pack.arch.base import (
    DEQUANT_TYPES,
    ArchLayout,
    TensorPlan,
)
from ora_vllm.plugin.gguf_pack.reader import GgufArchive


def validate_planned_checkpoint(
    archive: GgufArchive,
    layout: ArchLayout,
    plans: Mapping[str, TensorPlan],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, Any]]]:
    """Validate every planned tensor before writing any bytes.

    Returns ``(quantized_layers, gguf_embeddings)`` for ``config.json``.
    Enforces:
    * Every tensor's HF shape matches its architecture's expected dimensions.
    * Every linear tensor is either a supported Humming ``BLOCK_QUANT_FORMATS``
      codec or an unquantized float (never legacy ``Q4_0``/``Q4_1``/etc.).
    * ``Q2_0`` linear tensors satisfy ``N % 32 == 0`` (per expert for MoE).
    * No fused dense group (``q/k/v``, ``gate/up``) mixes FP and quantized shards.
    * No MoE layer mixes ``gate_proj``/``up_proj`` codecs, disagrees on expert
      dimensions across ``gate``/``up``/``down``, or quantizes only one of
      ``w13``/``w2``.
    * Quantized vocab tables use a codec supported by ``ora-vllm``'s ``DEQUANT_TYPES``.
    * At least one linear/MoE layer is quantized (no empty mixed-precision recipes).
    """
    quantized_layers: dict[str, dict[str, str]] = {}
    gguf_embeddings: dict[str, dict[str, Any]] = {}

    dense_groups: dict[tuple[str, str], dict[str, str | None]] = {}
    moe_planes: dict[tuple[str, str], dict[str, tuple[str | None, tuple[int, ...]]]] = {}
    vocab_shapes: list[tuple[str, tuple[int, ...]]] = []
    seen_hf_names: dict[str, str] = {}
    seen_quant_prefixes: dict[str, str] = {}

    for rec_name, rec in archive.tensors.items():
        plan = plans[rec_name]
        if plan.expected_shape is not None and rec.shape_hf != plan.expected_shape:
            raise ValueError(
                f"{rec.name!r}: shape {rec.shape_hf} does not match expected "
                f"{plan.expected_shape} for {layout.arch_name!r}"
            )
        if plan.role == "drop":
            continue
        if plan.hf_name in seen_hf_names:
            raise ValueError(
                f"Duplicate target HF tensor {plan.hf_name!r} mapped from both "
                f"{seen_hf_names[plan.hf_name]!r} and {rec_name!r}"
            )
        seen_hf_names[plan.hf_name] = rec_name

        if plan.role == "linear":
            if rec.is_block_quant:
                if rec.type_name == "Q2_0":
                    local_n = rec.shape_hf[-2]
                    if local_n % 32 != 0:
                        raise ValueError(
                            f"{rec.name!r}: Q2_0 requires output dim N={local_n} "
                            "to be a multiple of 32"
                        )
                elif rec.type_name != "Q8_0":
                    local_k = rec.shape_hf[-1]
                    if local_k % 256 != 0:
                        raise ValueError(
                            f"{rec.name!r}: exact-wire linear {rec.type_name} requires input dim "
                            f"K={local_k} to be a multiple of 256"
                        )
                codec: str | None = rec.type_name
            elif rec.is_float:
                codec = None
            else:
                raise NotImplementedError(
                    f"Linear tensor {rec.name!r} uses GGML type {rec.type_name!r}, "
                    "which is not in humming's supported BLOCK_QUANT_FORMATS"
                )

            runtime_prefix = (
                plan.quant_prefix
                if plan.quant_prefix is not None
                else plan.hf_name.removesuffix(".weight")
            )
            if runtime_prefix in seen_quant_prefixes:
                raise ValueError(
                    f"Duplicate quantization prefix {runtime_prefix!r} mapped from both "
                    f"{seen_quant_prefixes[runtime_prefix]!r} and {rec_name!r}"
                )
            seen_quant_prefixes[runtime_prefix] = rec_name
            if codec is not None:
                quantized_layers[runtime_prefix] = {"quant_algo": codec}

            parent, leaf = (
                runtime_prefix.rsplit(".", 1)
                if "." in runtime_prefix
                else ("", runtime_prefix)
            )
            group_key = (plan.consumer, parent)
            if plan.split_experts or plan.stacked_experts:
                if len(rec.shape_hf) != 3:
                    raise ValueError(
                        f"Expected 3-D expert stack (E, N, K) for {rec.name!r}, "
                        f"got {rec.shape_hf}"
                    )
                if codec in ("Q8_0", "Q2_0"):
                    raise NotImplementedError(
                        f"MoE expert tensor {rec.name!r} uses GGML type {codec!r}, "
                        "which is not supported for MoE exact-wire serving"
                    )
                moe_planes.setdefault(group_key, {})[leaf] = (codec, rec.shape_hf)
            else:
                if len(rec.shape_hf) != 2:
                    raise ValueError(
                        f"Expected 2-D linear weight (N, K) for {rec.name!r}, "
                        f"got {rec.shape_hf}"
                    )
                dense_groups.setdefault(group_key, {})[leaf] = codec

        elif plan.role in ("embedding", "lm_head"):
            if len(rec.shape_hf) != 2:
                raise ValueError(
                    f"Expected 2-D vocab table for {rec.name!r}, got {rec.shape_hf}"
                )
            if rec.shape_hf[1] != layout.hidden_size:
                raise ValueError(
                    f"{rec.name!r}: hidden dim {rec.shape_hf[1]} != {layout.hidden_size}"
                )
            vocab_shapes.append((rec.name, rec.shape_hf))
            if not rec.is_float:
                if rec.ggml_type not in DEQUANT_TYPES:
                    raise NotImplementedError(
                        f"Vocab tensor {rec.name!r} uses GGML type {rec.type_name!r} "
                        f"(id={rec.ggml_type}), which is not supported by gguf_embeddings"
                    )
                emb_key = layout.gguf_embedding_key(plan.role, plan.hf_name)
                gguf_embeddings[emb_key] = {
                    "ggml_type": int(rec.ggml_type),
                    "ggml_type_name": rec.type_name,
                    "shape": [int(rec.shape_hf[0]), int(rec.shape_hf[1])],
                }

        elif plan.role in ("norm", "other"):
            if plan.dequant_to_fp:
                if not (rec.is_float or rec.is_block_quant):
                    raise NotImplementedError(
                        f"Tensor {rec.name!r} (dequant_to_fp) uses unsupported GGML type {rec.type_name!r}"
                    )
            elif not rec.is_float:
                raise ValueError(
                    f"Non-linear tensor {rec.name!r} (role={plan.role}) must be float, "
                    f"got {rec.type_name!r}"
                )

    if len(vocab_shapes) == 2 and vocab_shapes[0][1] != vocab_shapes[1][1]:
        raise ValueError(
            f"Vocab shape mismatch between {vocab_shapes[0][0]!r} {vocab_shapes[0][1]} "
            f"and {vocab_shapes[1][0]!r} {vocab_shapes[1][1]}"
        )

    # Mirror quantized token_embd into tied lm_head when output.weight is absent on backbone archives.
    if not layout.is_draft_only and not archive.has_output_weight:
        for k, spec in list(gguf_embeddings.items()):
            if k != "lm_head" and "embed_tokens" in k:
                gguf_embeddings["lm_head"] = {**spec, "tied": True}
                break

    # Validate fused dense groups do not mix quantized and FP shards (unless layout allows segmented FP+quant).
    if not getattr(layout, "_ALLOW_MIXED_FP_QUANT_FUSED", False):
        for (_consumer, parent), members in dense_groups.items():
            for group in (
                ("q_proj", "k_proj", "v_proj"),
                ("wq", "wk", "wv"),
                ("gate_proj", "up_proj"),
                ("w1", "w3"),
                ("wq_a", "wkv"),
            ):
                present = {leaf: members[leaf] for leaf in group if leaf in members}
                if len(present) > 1:
                    has_q = any(c is not None for c in present.values())
                    has_fp = any(c is None for c in present.values())
                    if has_q and has_fp:
                        raise ValueError(
                            f"Fused dense group {parent}.{group} mixes quantized and FP shards "
                            f"({present}); unsupported by vLLM"
                        )

    # Validate MoE expert planes: gated triad (gate_proj/up_proj/down_proj or w1/w3/w2) or non-gated pair (w1/w2).
    for (_consumer, parent), planes in moe_planes.items():
        if set(planes) in ({"gate_proj", "up_proj", "down_proj"}, {"w1", "w3", "w2"}):
            g_key, u_key, d_key = (
                ("gate_proj", "up_proj", "down_proj")
                if "gate_proj" in planes
                else ("w1", "w3", "w2")
            )
            gate_c, gate_s = planes[g_key]
            up_c, up_s = planes[u_key]
            down_c, down_s = planes[d_key]
            if gate_s != up_s or down_s != (gate_s[0], gate_s[2], gate_s[1]):
                raise ValueError(
                    f"MoE layer {parent!r} has inconsistent expert shapes: "
                    f"{g_key}={gate_s}, {u_key}={up_s}, {d_key}={down_s}"
                )
            if gate_c != up_c:
                raise ValueError(
                    f"MoE layer {parent!r} has mismatched {g_key} ({gate_c!r}) and "
                    f"{u_key} ({up_c!r}) formats; fused w13 requires a single format"
                )
            w13_q = gate_c is not None
            w2_q = down_c is not None
            if w13_q != w2_q:
                raise ValueError(
                    f"MoE layer {parent!r} partially quantizes experts "
                    f"({g_key}={gate_c!r}, {u_key}={up_c!r}, {d_key}={down_c!r}); both w13 and w2 must be "
                    "quantized or both FP"
                )
        elif set(planes) == {"w1", "w2"}:
            w1_c, w1_s = planes["w1"]
            w2_c, w2_s = planes["w2"]
            if w2_s != (w1_s[0], w1_s[2], w1_s[1]):
                raise ValueError(
                    f"MoE layer {parent!r} has inconsistent non-gated expert shapes: "
                    f"w1={w1_s}, w2={w2_s}"
                )
            if (w1_c is not None) != (w2_c is not None):
                raise ValueError(
                    f"MoE layer {parent!r} partially quantizes experts "
                    f"(w1={w1_c!r}, w2={w2_c!r}); both w1 and w2 must be quantized or both FP"
                )
        else:
            raise ValueError(
                f"MoE layer {parent!r} has incomplete expert planes {sorted(planes)}; "
                "expected (gate_proj, up_proj, down_proj), (w1, w3, w2), or (w1, w2)"
            )

    if layout.has_draft_tensors:
        tcfg = layout.text_config
        mtp_cfg = tcfg.get("mtp_config") if isinstance(tcfg.get("mtp_config"), dict) else tcfg.get("mtp")
        declared_mtp = (
            (mtp_cfg.get("n_layers") if isinstance(mtp_cfg, dict) else None)
            or tcfg.get("num_nextn_predict_layers")
            or tcfg.get("mtp_num_hidden_layers")
            or tcfg.get("num_mtp_layers")
        )
        if declared_mtp is not None and int(declared_mtp) > layout.nextn_predict_layers:
            raise ValueError(
                f"Base config declares {int(declared_mtp)} MTP draft layer(s), "
                f"but GGUF archive provides only {layout.nextn_predict_layers} MTP block(s)"
            )

    if not quantized_layers and not layout.is_draft_only:
        raise ValueError(
            "GGUF archive contains no quantized linear or MoE layers; refusing to emit "
            "an empty ModelOpt MIXED_PRECISION recipe"
        )

    return quantized_layers, gguf_embeddings
