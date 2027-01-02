"""Dense, fused-shard, and MoE checkpoint recipe resolution."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ora_vllm.plugin.recipe.mapper import _is_excluded, prefix_variants
from ora_vllm.plugin.recipe.specs import (
    MOE_W2_PROJS,
    MOE_W13_PROJS,
    ExactWireExl3Spec,
    ExactWireGgufSpec,
    HummingBlockSpec,
    LayerSpec,
    UnquantizedSpec,
    get_modelopt_exclusions,
    get_modelopt_quantized_layers,
    spec_from_block_entry,
)
from ora_vllm.plugin.recipe.vision import is_vision_prefix


def match_humming_dynamic_rule(
    dynamic: dict[str, Any], prefix: str, hf_to_vllm_mapper: Any = None
) -> tuple[bool, dict[str, Any] | None]:
    """Match a humming ``dynamic`` regex table (``+:regex`` / ``-:regex``).

    Returns ``(matched, block_or_None)`` where ``(True, None)`` means explicitly skipped (``-:``).
    """
    if not dynamic:
        return False, None
    cands = prefix_variants(prefix, hf_to_vllm_mapper)
    for raw_key, val in dynamic.items():
        if raw_key.startswith("-:"):
            pat = raw_key[2:]
            neg = True
        elif raw_key.startswith("+:"):
            pat = raw_key[2:]
            neg = False
        else:
            pat = raw_key
            neg = False
        rx = re.compile(pat)
        if any(rx.match(c) for c in cands):
            if neg or val is None or val is False:
                return True, None
            if isinstance(val, dict):
                return True, val
    return False, None


def _fused_partition_keys(
    prefix: str, layer: Any, packed_modules_mapping: dict[str, list[str]] | None
) -> list[tuple[str, str]] | None:
    """Return ``[(shard_id_str, hf_sibling_leaf), ...]`` per output partition of a fused linear.

    Returns ``None`` for single-partition linears.
    """
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear

    leaf = prefix.rsplit(".", 1)[-1]
    if isinstance(layer, QKVParallelLinear):
        if packed_modules_mapping and leaf in packed_modules_mapping:
            mapped = list(packed_modules_mapping[leaf])
            if len(mapped) == 3:
                return [("q", mapped[0]), ("k", mapped[1]), ("v", mapped[2])]
        return [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")]
    if isinstance(layer, MergedColumnParallelLinear):
        out_sizes = getattr(layer, "output_sizes", None)
        n_parts = len(out_sizes) if out_sizes is not None else 0
        if n_parts <= 1:
            return None
        if packed_modules_mapping and leaf in packed_modules_mapping:
            mapped = list(packed_modules_mapping[leaf])
            if len(mapped) == n_parts:
                return [(str(i), lf) for i, lf in enumerate(mapped)]
        if leaf == "gate_up_proj" and n_parts == 2:
            return [("0", "gate_proj"), ("1", "up_proj")]
        if leaf == "in_proj_qkvz" and n_parts == 4:
            return [
                ("0", "in_proj_qkv"),
                ("1", "in_proj_qkv"),
                ("2", "in_proj_qkv"),
                ("3", "in_proj_z"),
            ]
        if leaf == "in_proj_ba" and n_parts == 2:
            return [("0", "in_proj_b"), ("1", "in_proj_a")]
        return [(str(i), str(i)) for i in range(n_parts)]
    return None


def _resolve_single_modelopt(
    full_config: dict[str, Any],
    prefix: str,
    hf_to_vllm_mapper: Any = None,
    *,
    quantized_layers_override: Mapping[str, Any] | None = None,
    exclusions_override: Sequence[str] | None = None,
) -> LayerSpec | None:
    exclusions = (
        tuple(exclusions_override)
        if exclusions_override is not None
        else get_modelopt_exclusions(full_config)
    )
    if _is_excluded(prefix, exclusions, hf_to_vllm_mapper):
        return UnquantizedSpec()
    ql = (
        quantized_layers_override
        if quantized_layers_override is not None
        else get_modelopt_quantized_layers(full_config)
    )
    for cand in prefix_variants(prefix, hf_to_vllm_mapper):
        if cand in ql:
            return spec_from_block_entry(ql[cand])
    return None


def _resolve_humming_direct(
    full_config: dict[str, Any],
    prefix: str,
    hf_to_vllm_mapper: Any = None,
    *,
    exclusions_override: Sequence[str] | None = None,
) -> tuple[bool, LayerSpec | None]:
    """Match an explicit ``ignore`` or ``dynamic`` rule without falling back to top-level default."""
    exclusions = (
        tuple(exclusions_override)
        if exclusions_override is not None
        else get_modelopt_exclusions(full_config)
    )
    if _is_excluded(prefix, exclusions, hf_to_vllm_mapper):
        return True, UnquantizedSpec()
    dynamic = full_config.get("dynamic") or {}
    matched, block = match_humming_dynamic_rule(dynamic, prefix, hf_to_vllm_mapper)
    if not matched:
        return False, None
    if block is None:
        return True, UnquantizedSpec()
    if str(block.get("quant_method", "")).strip().lower() == "gguf_kquant":
        return True, spec_from_block_entry(block)
    merged = {
        k: v
        for k, v in full_config.items()
        if k not in ("dynamic", "moe_expert_formats", "gguf_embeddings", "ignore")
    }
    merged.update(block)
    return True, spec_from_block_entry(merged)


def _resolve_single_humming(
    full_config: dict[str, Any],
    prefix: str,
    hf_to_vllm_mapper: Any = None,
    *,
    exclusions_override: Sequence[str] | None = None,
) -> LayerSpec | None:
    matched, spec = _resolve_humming_direct(
        full_config, prefix, hf_to_vllm_mapper, exclusions_override=exclusions_override
    )
    if matched:
        return spec
    base = {
        k: v
        for k, v in full_config.items()
        if k not in ("dynamic", "moe_expert_formats", "gguf_embeddings", "ignore")
    }
    base_spec = spec_from_block_entry(base)
    # Unlisted vision modules must not silently inherit a top-level Ora quantization default
    # (EXL3 / exact-wire GGUF / humming-block); pure upstream humming defaults stay untouched
    # so stock HummingConfig delegates unchanged, and explicit dynamic (+:) rules above still
    # take precedence when a checkpoint quantizes vision.
    if isinstance(
        base_spec, (ExactWireGgufSpec, ExactWireExl3Spec, HummingBlockSpec)
    ) and any(is_vision_prefix(c) for c in prefix_variants(prefix, hf_to_vllm_mapper)):
        return UnquantizedSpec()
    return base_spec


def resolve_dense_specs(
    full_config: dict[str, Any],
    layer: Any,
    prefix: str,
    *,
    is_modelopt: bool,
    hf_to_vllm_mapper: Any = None,
    packed_modules_mapping: dict[str, list[str]] | None = None,
    quantized_layers_override: Mapping[str, Any] | None = None,
    exclusions_override: Sequence[str] | None = None,
) -> list[tuple[str, LayerSpec]] | None:
    """Resolve one ``(shard_name, LayerSpec)`` per output partition of ``layer`` at ``prefix``.

    Returns ``None`` when no Ora rule matches (caller falls through to unquantized or stock).
    """
    exclusions = (
        tuple(exclusions_override)
        if exclusions_override is not None
        else get_modelopt_exclusions(full_config)
    )
    if _is_excluded(prefix, exclusions, hf_to_vllm_mapper):
        return [(prefix.rsplit(".", 1)[-1], UnquantizedSpec())]

    def _resolve_one(p: str) -> LayerSpec | None:
        if is_modelopt:
            return _resolve_single_modelopt(
                full_config,
                p,
                hf_to_vllm_mapper,
                quantized_layers_override=quantized_layers_override,
                exclusions_override=exclusions,
            )
        return _resolve_single_humming(
            full_config, p, hf_to_vllm_mapper, exclusions_override=exclusions
        )

    part_keys = _fused_partition_keys(prefix, layer, packed_modules_mapping)
    parent = prefix.rsplit(".", 1)[0] if "." in prefix else ""

    if part_keys is None:
        spec = _resolve_one(prefix)
        return None if spec is None else [(prefix.rsplit(".", 1)[-1], spec)]

    def _lookup_parts(
        keys: list[tuple[str, str]],
    ) -> list[tuple[str, LayerSpec | None]]:
        out: list[tuple[str, LayerSpec | None]] = []
        for sid, hf_leaf in keys:
            sib_prefix = (
                f"{parent}.{hf_leaf}" if parent and not hf_leaf.isdigit() else f"{prefix}.{hf_leaf}"
            )
            sp: LayerSpec | None = None
            if is_modelopt:
                sp = _resolve_single_modelopt(
                    full_config,
                    f"{prefix}.{sid}",
                    hf_to_vllm_mapper,
                    quantized_layers_override=quantized_layers_override,
                    exclusions_override=exclusions,
                )
                if sp is None:
                    sp = _resolve_single_modelopt(
                        full_config,
                        sib_prefix,
                        hf_to_vllm_mapper,
                        quantized_layers_override=quantized_layers_override,
                        exclusions_override=exclusions,
                    )
            else:
                m1, sp1 = _resolve_humming_direct(
                    full_config,
                    f"{prefix}.{sid}",
                    hf_to_vllm_mapper,
                    exclusions_override=exclusions,
                )
                if m1:
                    sp = sp1
                else:
                    m2, sp2 = _resolve_humming_direct(
                        full_config,
                        sib_prefix,
                        hf_to_vllm_mapper,
                        exclusions_override=exclusions,
                    )
                    if m2:
                        sp = sp2
            out.append((sid, sp))
        return out

    # For each partition, try:
    #   1) per-shard fused key `{prefix}.{sid}` (e.g. `qkv_proj.q`, `in_proj_qkvz.0`, `gate_up_proj.0`)
    #   2) un-fused HF sibling `{parent}.{hf_leaf}` (e.g. `q_proj`/`wq`, `in_proj_qkv`, `gate_proj`)
    #   3) whole fused prefix `{prefix}` (e.g. `in_proj_ba` Q6_K or top-level default)
    shard_specs = _lookup_parts(part_keys)
    # Multimodal wrappers (e.g. Mistral5ForConditionalGeneration inheriting Pixtral's
    # outer packed_modules_mapping) may expose q_proj/k_proj/v_proj while the inner
    # language_model checkpoint uses wq/wk/wv. Resolve Mistral aliases per missing shard
    # without suppressing explicit shard rules on its siblings.
    if part_keys == [
        ("q", "q_proj"),
        ("k", "k_proj"),
        ("v", "v_proj"),
    ] and any(sp is None for _, sp in shard_specs):
        alt_by_sid = {"q": "wq", "k": "wk", "v": "wv"}
        missing_alt = [(sid, alt_by_sid[sid]) for sid, sp in shard_specs if sp is None]
        alt_map = dict(_lookup_parts(missing_alt))
        shard_specs = [
            (sid, sp if sp is not None else alt_map.get(sid)) for sid, sp in shard_specs
        ]

    if all(sp is None for _, sp in shard_specs):
        whole = _resolve_one(prefix)
        if whole is None:
            return None
        return [(sid, whole) for sid, _ in part_keys]

    whole_fallback: LayerSpec | None = None
    if any(sp is None for _, sp in shard_specs):
        whole_fallback = _resolve_one(prefix)

    resolved: list[tuple[str, LayerSpec]] = []
    for sid, sp in shard_specs:
        if sp is not None:
            resolved.append((sid, sp))
        elif whole_fallback is not None:
            resolved.append((sid, whole_fallback))
        else:
            resolved.append((sid, UnquantizedSpec()))
    return resolved


def resolve_moe_sublayer_specs(
    full_config: dict[str, Any],
    prefix: str,
    *,
    is_modelopt: bool,
    hf_to_vllm_mapper: Any = None,
    quantized_layers_override: Mapping[str, Any] | None = None,
    exclusions_override: Sequence[str] | None = None,
) -> dict[str, LayerSpec] | None:
    """Resolve ``{"w13": LayerSpec, "w2": LayerSpec}`` for a ``RoutedExperts`` module."""
    exclusions = (
        tuple(exclusions_override)
        if exclusions_override is not None
        else get_modelopt_exclusions(full_config)
    )
    if _is_excluded(prefix, exclusions, hf_to_vllm_mapper):
        return None

    def _resolve_one(p: str) -> LayerSpec | None:
        if is_modelopt:
            return _resolve_single_modelopt(
                full_config,
                p,
                hf_to_vllm_mapper,
                quantized_layers_override=quantized_layers_override,
                exclusions_override=exclusions,
            )
        return _resolve_single_humming(
            full_config, p, hf_to_vllm_mapper, exclusions_override=exclusions
        )

    def _find(projs: tuple[str, ...]) -> LayerSpec | None:
        for p in projs:
            sp = _resolve_one(f"{prefix}.{p}")
            if sp is not None and not isinstance(sp, UnquantizedSpec):
                return sp
            # Check numbered expert 0 pattern (e.g. experts.0.gate_proj)
            sp0 = _resolve_one(f"{prefix}.0.{p}")
            if sp0 is not None and not isinstance(sp0, UnquantizedSpec):
                return sp0
        return None

    w13 = _find(MOE_W13_PROJS)
    w2 = _find(MOE_W2_PROJS)
    if w13 is None and w2 is None:
        whole = _resolve_one(prefix)
        if whole is None or isinstance(whole, UnquantizedSpec):
            return None
        return {"w13": whole, "w2": whole}
    if w13 is None or w2 is None:
        raise ValueError(
            f"MoE {prefix!r}: partial quantization recipe (w13={w13!r}, w2={w2!r})"
        )
    return {"w13": w13, "w2": w2}
