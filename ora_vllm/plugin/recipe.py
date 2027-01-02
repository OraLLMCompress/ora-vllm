"""Unified checkpoint recipe parser for ``ora-vllm``.

Resolves both ModelOpt ``MIXED_PRECISION`` GGUF ``block_quant`` recipes and
``humming`` EXL3 / mixed recipes into one typed layer/shard/expert plan:
  - ``ExactWireGgufSpec`` (15 lossless GGUF formats, ModelOpt raw blocks or k-quant sidecars)
  - ``ExactWireExl3Spec`` (EXL3 procedural trellis formats via ``use_qtip_trellis``)
  - ``HummingBlockSpec`` (``Q8_0`` and ``Q2_0`` via unmodified upstream ``humming`` + standalone Q8 GEMV)
  - ``UpstreamHummingSpec`` (plain upstream ``humming`` layer delegated unchanged)
  - ``UnquantizedSpec`` (explicitly skipped / unquantized layer)
"""

from __future__ import annotations

import dataclasses
import fnmatch
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from ora_vllm.kernels.formats.gguf.exact_wire import EXACT_WIRE_SPECS
from ora_vllm.kernels.formats.schemas import (
    BLOCK_QUANT_FORMATS,
    Exl3CheckpointSpec,
    ModeloptBlockQuantWeightSchema,
)

BLOCK_QUANT_KEYS = ("block_format", "q_type_label", "q_type", "gguf_type", "quant_algo", "format")
NON_CODEC_TAGS = frozenset(
    {"GGML", "GGUF", "PACKED", "PACK-QUANTIZED", "BLOCK_QUANT", "MIXED_PRECISION"}
)
VISION_ENCODER_PARTS = frozenset(
    {"vision_tower", "vision_model", "vision_encoder", "visual", "vision"}
)
VISION_CONNECTOR_PARTS = frozenset(
    {
        "vision_adapter",
        "vision_projection",
        "vit_large_projector",
        "multi_modal_projector",
        "mm_projector",
        "vision_language_projection",
        "merger",
        "deepstack_merger_list",
        "projector",
        "connector",
    }
)
VISION_MODULE_PARTS = VISION_ENCODER_PARTS | VISION_CONNECTOR_PARTS
MOE_W13_PROJS = ("gate_up_proj", "w13", "gate_proj", "up_proj", "w1", "w3")
MOE_W2_PROJS = ("down_proj", "w2")


def is_vision_prefix(prefix: str) -> bool:
    """True when any dot-separated component of ``prefix`` belongs to a vision stack."""
    return any(part in VISION_MODULE_PARTS for part in prefix.split("."))


def has_vision_encoder_weights(tensor_names: Any) -> bool:
    """True when ``tensor_names`` includes at least one non-connector vision encoder tensor."""
    for name in tensor_names:
        if name == "__metadata__" or not isinstance(name, str):
            continue
        parts = name.split(".")
        if any(part in VISION_CONNECTOR_PARTS for part in parts):
            continue
        if any(part in VISION_ENCODER_PARTS for part in parts):
            return True
    return False


@dataclasses.dataclass(frozen=True)
class ExactWireGgufSpec:
    fmt: str
    source: Literal["modelopt_blocks", "kquant_sidecar"] = "modelopt_blocks"

    @property
    def schema(self) -> ModeloptBlockQuantWeightSchema:
        return ModeloptBlockQuantWeightSchema(block_format=self.fmt)


@dataclasses.dataclass(frozen=True)
class ExactWireExl3Spec:
    spec: Exl3CheckpointSpec

    @property
    def fmt(self) -> str:
        return self.spec.format_label


@dataclasses.dataclass(frozen=True)
class HummingBlockSpec:
    block_format: Literal["Q8_0", "Q2_0"]

    @property
    def schema(self) -> ModeloptBlockQuantWeightSchema:
        return ModeloptBlockQuantWeightSchema(block_format=self.block_format)


@dataclasses.dataclass(frozen=True)
class UpstreamHummingSpec:
    raw_config: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class UnquantizedSpec:
    pass


LayerSpec = (
    ExactWireGgufSpec | ExactWireExl3Spec | HummingBlockSpec | UpstreamHummingSpec | UnquantizedSpec
)


def canonical_block_quant_format(entry: Any) -> str | None:
    """Return canonical uppercase GGUF block-quant label (exact-wire formats + Q8_0 + Q2_0) or None."""
    if isinstance(entry, str):
        up = entry.strip().upper()
        return up if up in BLOCK_QUANT_FORMATS else None
    if not isinstance(entry, dict):
        return None
    for key in BLOCK_QUANT_KEYS:
        val = entry.get(key)
        if isinstance(val, str):
            up = val.strip().upper()
            if up in BLOCK_QUANT_FORMATS and up not in NON_CODEC_TAGS:
                return up
    return None


def is_modelopt_gguf_config(cfg: dict[str, Any] | None) -> bool:
    """True when a ModelOpt config declares any Ora GGUF block-quant layer or GGUF embedding."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("quant_method", "")).strip().lower() in ("humming", "ora"):
        return False
    if cfg.get("gguf_embeddings"):
        return True
    qblk = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else cfg
    ql = qblk.get("quantized_layers") or cfg.get("quantized_layers")
    if isinstance(ql, dict):
        for entry in ql.values():
            if canonical_block_quant_format(entry) is not None:
                return True
    return False


def normalize_mappers(hf_to_vllm_mapper: Any | None) -> tuple[Any, ...]:
    """Normalize None, one WeightsMapper, or a sequence of mappers into an ordered tuple."""
    if hf_to_vllm_mapper is None:
        return ()
    if isinstance(hf_to_vllm_mapper, (list, tuple)):
        out: list[Any] = []
        for item in hf_to_vllm_mapper:
            if item is not None:
                out.extend(normalize_mappers(item))
        return tuple(out)
    return (hf_to_vllm_mapper,)


def _rename_map_fn(mapper: Any) -> Any:
    rm = mapper.get_rename_mapper() if hasattr(mapper, "get_rename_mapper") else mapper
    return getattr(rm, "map_name", None) or getattr(rm, "_map_name", None)


def map_prefix_with_mapper(prefix: str, mapper: Any) -> str | None:
    """Forward-map one module prefix through a vLLM quantization rename ``WeightsMapper``."""
    map_fn = _rename_map_fn(mapper)
    if not callable(map_fn):
        return prefix
    mapped = map_fn(f"{prefix}.weight")
    if mapped is None:
        return None
    if mapped.endswith(".weight"):
        return mapped[: -len(".weight")]
    return mapped


def effective_exclusions(cfg: Any) -> tuple[str, ...] | None:
    """Collect runtime exclusions from ``exclude_modules`` and any attached ``ignored_layers``.

    Returns ``None`` when ``exclude_modules`` is ``None`` (absent override, allowing fallback to
    ``full_config``) and ``()`` when explicitly cleared to an empty sequence.
    """
    raw_excl = getattr(cfg, "exclude_modules", None)
    ext_ignored = getattr(cfg, "ignored_layers", None)
    if raw_excl is None and not isinstance(ext_ignored, (list, tuple)):
        return None
    out: list[str] = []
    if isinstance(raw_excl, (list, tuple)):
        out.extend(str(x) for x in raw_excl)
    if isinstance(ext_ignored, (list, tuple)):
        out.extend(str(x) for x in ext_ignored)
    return tuple(out)


def active_mappers(cfg: Any) -> tuple[Any, ...]:
    """Return the ordered sequence of vLLM rename mappers attached to ``cfg``."""
    mappers = getattr(cfg, "_vllm_mappers", None)
    if mappers:
        return tuple(mappers)
    mapper = getattr(cfg, "hf_to_vllm_mapper", None)
    if mapper is not None:
        return (mapper,)
    return ()


def forward_map_quantized_layers(
    quantized_layers: Mapping[str, Any], mapper: Any
) -> dict[str, Any]:
    """Forward-map ``quantized_layers`` keys through ``mapper``, rejecting conflicting collisions."""
    out: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for raw_key, entry in quantized_layers.items():
        mapped = map_prefix_with_mapper(raw_key, mapper)
        if mapped is None:
            continue
        if mapped in out and out[mapped] != entry:
            raise ValueError(
                f"Conflicting quantized_layers mapping to {mapped!r} from "
                f"{sources[mapped]!r} ({out[mapped]!r}) and {raw_key!r} ({entry!r})"
            )
        out[mapped] = entry
        sources[mapped] = raw_key
    return out


def forward_map_exclusions(exclusions: Sequence[str], mapper: Any) -> list[str]:
    """Forward-map exclusion patterns through ``mapper`` while preserving regex and glob semantics."""
    map_fn = _rename_map_fn(mapper)
    if not callable(map_fn):
        return list(exclusions)
    out: list[str] = []

    def _add(p: str) -> None:
        if p and p not in out:
            out.append(p)

    for pat in exclusions:
        if pat.startswith("re:"):
            _add(pat)
            continue
        if any(ch in pat for ch in "*?["):
            # Map the literal prefix before the first wildcard when possible, keeping the
            # wildcard suffix verbatim so patterns like `q_proj*` continue to match `q_proj_extra`.
            mapped_direct = map_prefix_with_mapper(pat, mapper)
            if mapped_direct is not None and any(ch in mapped_direct for ch in "*?["):
                _add(mapped_direct)
            else:
                _add(pat)
            continue
        mapped_direct = map_prefix_with_mapper(pat, mapper)
        if mapped_direct is not None:
            _add(mapped_direct)
    return out


def prefix_variants(prefix: str, hf_to_vllm_mapper: Any | None = None) -> list[str]:
    """Generate candidate checkpoint prefix spellings matching HF and vLLM module wrappers."""
    cands: list[str] = []

    def _add(p: str) -> None:
        if p and p not in cands:
            cands.append(p)

    def _expand_wrapper_aliases() -> None:
        for base in list(cands):
            if base.startswith("draft_model."):
                _add(base[len("draft_model.") :])
        for base in list(cands):
            for src, dst in (
                ("language_model.model.", "model.language_model."),
                ("language_model.model.", "model."),
                ("model.language_model.", "model."),
                ("model.language_model.", "language_model.model."),
                ("model.", "model.language_model."),
                ("model.", "language_model.model."),
                ("language_model.", "model.language_model."),
                ("language_model.", ""),
                ("model.mtp.", "mtp."),
                ("mtp.", "model.mtp."),
            ):
                if base.startswith(src):
                    _add(dst + base[len(src) :])
            if not base.startswith("model."):
                _add("model." + base)
                _add("model.language_model." + base)
            if base.startswith("model."):
                _add(base[len("model.") :])
            if base.startswith("model.language_model."):
                _add(base[len("model.language_model.") :])
            if base.startswith("language_model.model."):
                _add(base[len("language_model.model.") :])

    def _literal_regex_source(pat: Any) -> tuple[bool, bool, str] | None:
        if not isinstance(pat, str):
            flags = getattr(pat, "flags", None)
            mod = type(pat).__module__
            if mod == "re":
                allowed_flags = (0, int(re.UNICODE))
            elif mod in ("_regex", "regex") or mod.startswith("regex."):
                try:
                    import regex as _regex_mod

                    v0 = int(getattr(_regex_mod, "VERSION0", 0))
                    u = int(getattr(_regex_mod, "UNICODE", 0))
                    allowed_flags = (0, u, v0, v0 | u)
                except ImportError:
                    return None
            else:
                return None
            if not isinstance(flags, int) or flags not in allowed_flags:
                return None
            pat = getattr(pat, "pattern", None)
            if not isinstance(pat, str):
                return None
        anchored = pat.startswith("^")
        body = pat[1:] if anchored else pat
        boundary = False
        for suffix in (r"(?=\.|$)", r"(?=$|\.)"):
            if body.endswith(suffix):
                body = body[: -len(suffix)]
                boundary = True
                break
        if body.endswith("$"):
            return None
        chars: list[str] = []
        i = 0
        while i < len(body):
            ch = body[i]
            if ch == "\\":
                if i + 1 >= len(body):
                    return None
                nxt = body[i + 1]
                if nxt.isalnum():
                    return None
                chars.append(nxt)
                i += 2
            elif ch in ".^$*+?{}[]|()":
                return None
            else:
                chars.append(ch)
                i += 1
        return anchored, boundary, "".join(chars)

    _add(prefix)
    _expand_wrapper_aliases()
    # Invert ordered mappers from last applied back to checkpoint space (reversing
    # WeightsMapper._map_name_with_shard order: suffix -> prefix -> substr -> regex).
    # Probe `f"{c}."` so trailing-dot rules and component-boundary lookaheads invert cleanly.
    for mapper in reversed(normalize_mappers(hf_to_vllm_mapper)):
        for orig, new in reversed(list(getattr(mapper, "orig_to_new_suffix", {}).items())):
            if not new:
                continue
            for c in list(cands):
                if c.endswith(new):
                    _add(c[: -len(new)] + orig)
                probe_w = f"{c}.weight"
                if probe_w.endswith(new):
                    inv_w = probe_w[: -len(new)] + orig
                    if inv_w.endswith(".weight"):
                        _add(inv_w[: -len(".weight")])
        for orig, new in reversed(list(getattr(mapper, "orig_to_new_prefix", {}).items())):
            if not new:
                continue
            for c in list(cands):
                probe = f"{c}."
                if probe.startswith(new):
                    _add((orig + probe[len(new) :]).removesuffix("."))
        for orig, new in reversed(list(getattr(mapper, "orig_to_new_substr", {}).items())):
            if not new:
                continue
            for c in list(cands):
                probe = f"{c}."
                pos = probe.find(new)
                while pos != -1:
                    inv = probe[:pos] + orig + probe[pos + len(new) :]
                    if inv.replace(orig, new, 1) == probe:
                        _add(inv.removesuffix("."))
                    pos = probe.find(new, pos + 1)
        for orig_rx, new in reversed(list(getattr(mapper, "orig_to_new_regex", {}).items())):
            if not new or re.search(r"\\(?:\d|g<)", new):
                continue
            lit = _literal_regex_source(orig_rx)
            if lit is None:
                continue
            anchored, boundary, orig_lit = lit
            if boundary:
                inv_rx = re.compile((r"\A" if anchored else "") + re.escape(new) + r"(?=\.|$)")
                for c in list(cands):
                    inv, count = inv_rx.subn(lambda _m, rep=orig_lit: rep, c)
                    if count:
                        _add(inv)
                continue
            for c in list(cands):
                probe = f"{c}."
                if anchored:
                    if probe.startswith(new):
                        _add((orig_lit + probe[len(new) :]).removesuffix("."))
                elif new in probe:
                    _add(probe.replace(new, orig_lit).removesuffix("."))
                    pos = probe.find(new)
                    while pos != -1:
                        inv = probe[:pos] + orig_lit + probe[pos + len(new) :]
                        if inv.replace(orig_lit, new) == probe:
                            _add(inv.removesuffix("."))
                        pos = probe.find(new, pos + 1)
        _expand_wrapper_aliases()
    return cands


def _pat_matches_prefix(candidate: str, pat: str) -> bool:
    """Match an exclusion pattern against a candidate prefix without cross-layer substring leaks."""
    if not pat:
        return False
    if pat.startswith("re:"):
        return re.search(pat[3:], candidate) is not None
    if any(ch in pat for ch in "*?["):
        return fnmatch.fnmatchcase(candidate, pat) or fnmatch.fnmatchcase(candidate, f"*.{pat}")
    norm = pat.rstrip(".")
    if not norm:
        return False
    return (
        candidate == norm
        or candidate.startswith(f"{norm}.")
        or candidate.endswith(f".{norm}")
        or f".{norm}." in candidate
    )


def _is_excluded(
    prefix: str,
    exclusions: Sequence[str],
    hf_to_vllm_mapper: Any = None,
) -> bool:
    if not exclusions:
        return False
    cands = prefix_variants(prefix, hf_to_vllm_mapper)
    for pat in exclusions:
        if any(_pat_matches_prefix(c, pat) for c in cands):
            return True
    return False


def spec_from_block_entry(entry: Any) -> LayerSpec | None:
    """Convert one raw config dict (ModelOpt or humming dynamic block) into a ``LayerSpec``."""
    if entry is None:
        return None
    if isinstance(entry, dict):
        qm = str(entry.get("quant_method", "")).strip().lower()
        if qm == "gguf_kquant":
            fmt = canonical_block_quant_format(entry)
            if fmt is not None and fmt in EXACT_WIRE_SPECS:
                return ExactWireGgufSpec(fmt=fmt, source="kquant_sidecar")
        exl3 = Exl3CheckpointSpec.from_config_dict(entry)
        if exl3 is not None:
            return ExactWireExl3Spec(spec=exl3)
    fmt = canonical_block_quant_format(entry)
    if fmt is not None:
        if fmt in EXACT_WIRE_SPECS:
            return ExactWireGgufSpec(fmt=fmt, source="modelopt_blocks")
        if fmt in ("Q8_0", "Q2_0"):
            return HummingBlockSpec(block_format=fmt)  # type: ignore[arg-type]
    if isinstance(entry, dict) and entry.get("b_dtype") is not None:
        return UpstreamHummingSpec(raw_config=dict(entry))
    return None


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


def get_modelopt_quantized_layers(full_config: dict[str, Any]) -> dict[str, Any]:
    qblk = full_config.get("quantization")
    if isinstance(qblk, dict) and isinstance(qblk.get("quantized_layers"), dict):
        return qblk["quantized_layers"]
    ql = full_config.get("quantized_layers")
    return ql if isinstance(ql, dict) else {}


def get_modelopt_exclusions(full_config: dict[str, Any]) -> tuple[str, ...]:
    out: list[str] = []
    for src in (full_config, full_config.get("quantization")):
        if isinstance(src, dict):
            for key in ("exclude_modules", "ignore"):
                val = src.get(key)
                if isinstance(val, list):
                    out.extend(str(x) for x in val)
    return tuple(out)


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


def _normalize_model_ref(ref: str | Path, *, revision: str | None = None) -> str:
    """Apply vLLM's offline HF snapshot resolution then model redirect (matching vLLM order)."""
    s = str(ref).strip()
    if not s:
        return ""
    try:
        import huggingface_hub
        from vllm.transformers_utils.repo_utils import get_model_path
        from vllm.transformers_utils.utils import maybe_model_redirect

        if not os.path.exists(s) and huggingface_hub.constants.HF_HUB_OFFLINE:
            try:
                s = str(get_model_path(s, revision))
            except Exception:
                pass
        return maybe_model_redirect(s)
    except Exception:
        return s


def _same_model_ref(
    a: Any,
    b: Any,
    *,
    a_revision: str | None = None,
    b_revision: str | None = None,
) -> bool:
    """Compare two model references (local paths, symlinks, redirects, or HF repo IDs)."""
    if not a or not b:
        return False
    sa = _normalize_model_ref(a, revision=a_revision)
    sb = _normalize_model_ref(b, revision=b_revision)
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    pa = Path(sa).expanduser()
    pb = Path(sb).expanduser()
    try:
        if pa.exists() and pb.exists():
            return pa.resolve() == pb.resolve()
    except OSError:
        pass
    return os.path.normpath(sa) == os.path.normpath(sb)
