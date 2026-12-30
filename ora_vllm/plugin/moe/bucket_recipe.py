"""Per-expert format bucket planning from ``moe_expert_formats`` metadata."""

from __future__ import annotations

import dataclasses
from typing import Any

from ora_vllm.plugin.moe.common import CONFIG_KEY, PROJECTIONS
from ora_vllm.plugin.recipe import normalize_mappers, prefix_variants


def expert_formats_entry(
    full_config: dict[str, Any] | None, prefix: str, hf_to_vllm_mapper: Any | None = None
) -> dict[str, Any] | None:
    table = (full_config or {}).get(CONFIG_KEY) or {}
    if not isinstance(table, dict) or not table:
        return None
    mappers = normalize_mappers(hf_to_vllm_mapper)
    if mappers:
        mapped: dict[str, Any] = dict(table)
        for mapper in mappers:
            if hasattr(mapper, "apply_dict"):
                mapped = mapper.apply_dict(mapped)
        if prefix in mapped:
            return mapped[prefix]
    for cand in prefix_variants(prefix, mappers):
        if cand in table:
            return table[cand]
    return None


@dataclasses.dataclass(frozen=True)
class Bucket:
    projection: str
    format_name: str
    experts: tuple[int, ...]
    sublayer: str


def plan_buckets(entry: dict[str, Any], num_experts: int) -> tuple[Bucket, ...]:
    formats = entry.get("formats") or {}
    buckets: list[Bucket] = []
    sorted_fmts = sorted(formats)
    for projection in PROJECTIONS:
        names = entry.get(projection)
        if not isinstance(names, list) or len(names) != num_experts:
            raise ValueError(
                f"{CONFIG_KEY}: {projection!r} needs {num_experts} entries, got {type(names).__name__}"
            )
        unknown = sorted(set(names) - set(formats))
        if unknown:
            raise ValueError(f"{CONFIG_KEY}: {projection!r} uses undefined formats {unknown}")
        for fmt_name in sorted(set(names)):
            experts = tuple(e for e, nm in enumerate(names) if nm == fmt_name)
            buckets.append(Bucket(projection, fmt_name, experts, f"{projection}_{sorted_fmts.index(fmt_name)}"))
    return tuple(buckets)
