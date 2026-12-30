"""MoE VRAM budgeting, per-engine target+draft sharing, and hot-expert profiles."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import threading
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from ora_vllm.kernels.config import switches
from ora_vllm.plugin.moe.draft_reserve import (
    _embedded_draft_layer_count,
    _estimate_one_seq_kv_bytes,
    _has_separate_draft_model,
    estimate_draft_moe_reserve_bytes,
)
from ora_vllm.plugin.recipe import _same_model_ref
from ora_vllm.plugin.uva import _PACK_CHUNK_TARGET_BYTES, _make_logger, available_host_ram_bytes

logger = _make_logger("vllm.ora_vllm.uva")

ENV_MOE_HOT_EXPERTS = "ORA_MOE_HOT_EXPERTS"
_MTP_PREFIX_RE = re.compile(r"(?:^|\.)mtp(?:_block|\.|_|$)")
_PRIMARY_LAYER_IDX_RE = re.compile(
    r"^(?:model\.(?:language_model\.)?|language_model\.model\.)?layers\.(\d+)(?:\.|$)"
)
_HOT_PROFILE_LOCK = threading.Lock()
_HOT_PROFILE_CACHE: dict[tuple[int, int, int, int], "HotExpertProfile"] = {}
_ALLOWED_PROFILE_KEYS = frozenset(
    {"hot_experts", "layer_counts", "hot_fraction", "hot_count", "metadata"}
)
_ENGINE_BUDGET_LOCK = threading.RLock()
_ENGINE_BUDGETS: dict[int, "MoeVramBudget"] = {}


def _drop_engine_budget(key: int) -> None:
    with _ENGINE_BUDGET_LOCK:
        _ENGINE_BUDGETS.pop(key, None)


def moe_offload_enabled() -> bool:
    return switches.on("ORA_MOE_OFFLOAD")


def parse_moe_vram_budget_spec() -> str | float | None:
    """Parse ``ORA_MOE_VRAM_GB`` into ``"auto"``, non-negative GiB ``float``, or ``None``.

    Falls back to ``0.0`` when ``ORA_MOE_VRAM_GB`` is unset and ``ORA_MOE_OFFLOAD=1``.
    """
    raw = switches.opt_str("ORA_MOE_VRAM_GB")
    if raw is not None:
        low = raw.lower()
        if low == "auto":
            return "auto"
        try:
            gb = float(low)
        except ValueError as exc:
            raise ValueError(
                f"ORA_MOE_VRAM_GB={raw!r} must be 'auto' or a non-negative number of GiB"
            ) from exc
        if not math.isfinite(gb) or gb < 0.0:
            raise ValueError(f"ORA_MOE_VRAM_GB={raw!r} must be finite and >= 0")
        return gb
    if moe_offload_enabled():
        return 0.0
    return None


def moe_cpu_staging_enabled() -> bool:
    """Whether raw MoE weights should stage in pageable host RAM during load_weights."""
    return parse_moe_vram_budget_spec() is not None


class MoeVramBudget:
    """Per-engine VRAM budget tracker for layer-first partial MoE residency + UVA overflow.

    Non-speculative models hold an instance on their quantization config; speculative engines
    share one instance keyed by ``id(speculative_config)`` with ``weakref.finalize`` cleanup.
    - ``spec == "auto"``: reads live ``torch.cuda.mem_get_info`` against
      ``gpu_memory_utilization * total - runtime_reserve - kv_reserve`` before packing each layer.
    - ``spec == float >= 0``: places up to ``spec`` GiB of packed MoE expert wires in VRAM
      (clamped against physical free VRAM minus safety headroom) and overflows the rest to THP UVA.
    """

    _GIB = 1024 * 1024 * 1024
    _ALLOC_SAFETY_BYTES = 32 * 1024 * 1024

    def __init__(
        self,
        spec: str | float,
        *,
        gpu_memory_utilization: float | None = None,
        kv_cache_memory_bytes: int | None = None,
        allow_hot_override: bool = False,
        draft_wire_reserve_bytes: int = 0,
        draft_extra_reserve_bytes: int = 0,
        draft_stock_resident_bytes: int = 0,
    ) -> None:
        if spec != "auto":
            gb = float(spec)
            if not math.isfinite(gb) or gb < 0.0:
                raise ValueError(f"MoeVramBudget spec must be 'auto' or >= 0, got {spec!r}")
            self.spec: str | float = gb
            self._total_cap_bytes: int | None = int(gb * self._GIB)
            self._remaining_bytes: int | None = self._total_cap_bytes
        else:
            self.spec = "auto"
            self._total_cap_bytes = None
            self._remaining_bytes = None
        self._util_override = gpu_memory_utilization
        self._kv_override = kv_cache_memory_bytes
        self._allow_hot_override = bool(allow_hot_override)
        self._draft_wire_reserve_bytes = max(0, int(draft_wire_reserve_bytes))
        self._draft_extra_reserve_bytes = max(0, int(draft_extra_reserve_bytes))
        self._draft_stock_resident_bytes = max(0, int(draft_stock_resident_bytes))
        self._active_consumer: str | None = None
        # Never call CUDA in __init__: config construction runs in vLLM's parent process before
        # worker device selection/forking. Per-worker memory is queried lazily on the worker GPU.
        self._pending_meta_bytes = 0
        self._max_workspace_bytes = 0
        self._staged_host_bytes = 0
        self._max_layer_uva_bytes = 0
        self._boundary_closed = False
        self._warned_explicit_clamp = False
        self.gpu_wire_bytes_placed = 0
        self.uva_wire_bytes_placed = 0
        self.backbone_gpu_wire_bytes = 0
        self.backbone_uva_wire_bytes = 0
        self.draft_gpu_wire_bytes = 0
        self.draft_uva_wire_bytes = 0
        self.gpu_experts_placed = 0
        self.uva_experts_placed = 0
        self.layers_full_gpu = 0
        self.layers_split = 0
        self.layers_full_uva = 0

    def begin_consumer(self, consumer: str) -> None:
        """Switch active placement consumer (``'backbone'`` vs ``'draft'``).

        Resets per-consumer staging counters and single-boundary state on transition so
        target overflow to UVA never blocks a draft's reserved GPU budget.
        """
        if self._active_consumer is not None and self._active_consumer != consumer:
            self._boundary_closed = False
            self._staged_host_bytes = 0
            self._max_layer_uva_bytes = 0
            self._pending_meta_bytes = 0
            self._warned_explicit_clamp = False
        self._active_consumer = consumer

    @classmethod
    def from_env(cls) -> "MoeVramBudget | None":
        spec = parse_moe_vram_budget_spec()
        if spec is None:
            return None
        allow_hot = switches.opt_str("ORA_MOE_VRAM_GB") is None and moe_offload_enabled()
        return cls(spec, allow_hot_override=allow_hot)

    @classmethod
    def for_current_engine(cls) -> "MoeVramBudget | None":
        """Return one shared per-engine ``MoeVramBudget`` across target and speculative draft.

        Keyed by ``id(speculative_config)`` with ``weakref.finalize`` cleanup so unhashable
        Pydantic ``SpeculativeConfig`` instances share one combined budget across
        ``replace(vllm_config, ...)`` copies without leaking across engines.
        """
        spec = parse_moe_vram_budget_spec()
        if spec is None:
            return None
        allow_hot = switches.opt_str("ORA_MOE_VRAM_GB") is None and moe_offload_enabled()
        try:
            from vllm.config import get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
        except Exception:
            vcfg = None
        if not _has_separate_draft_model(vcfg, known_engine_ids=_ENGINE_BUDGETS):
            return cls(spec, allow_hot_override=allow_hot)
        spec_cfg = getattr(vcfg, "speculative_config", None)
        key = id(spec_cfg)
        with _ENGINE_BUDGET_LOCK:
            existing = _ENGINE_BUDGETS.get(key)
            if (
                existing is not None
                and existing.spec == spec
                and existing._allow_hot_override == allow_hot
            ):
                return existing
            known_ids = frozenset(_ENGINE_BUDGETS)

        # Estimate draft reserve outside the lock so GC finalizers of prior engine configs
        # can never re-enter _ENGINE_BUDGET_LOCK while header/manifest I/O runs.
        draft_wire, draft_extra, draft_stock = (
            (0, 0, 0)
            if spec == 0.0
            else estimate_draft_moe_reserve_bytes(vcfg, known_engine_ids=known_ids)
        )
        with _ENGINE_BUDGET_LOCK:
            existing = _ENGINE_BUDGETS.get(key)
            if (
                existing is not None
                and existing.spec == spec
                and existing._allow_hot_override == allow_hot
            ):
                return existing
            budget = cls(
                spec,
                allow_hot_override=allow_hot,
                draft_wire_reserve_bytes=draft_wire,
                draft_extra_reserve_bytes=draft_extra,
                draft_stock_resident_bytes=draft_stock,
            )
            if draft_wire > 0 or draft_stock > 0:
                logger.info(
                    "ora-vllm: combined MoE VRAM budget (%s) reserved %.3f GiB draft wire "
                    "(extra=%.3f GiB, stock=%.3f GiB)",
                    spec,
                    draft_wire / cls._GIB,
                    draft_extra / cls._GIB,
                    draft_stock / cls._GIB,
                )
            try:
                fin = weakref.finalize(spec_cfg, _drop_engine_budget, key)
                fin.atexit = False  # type: ignore[misc]
                _ENGINE_BUDGETS[key] = budget
            except TypeError:
                return budget
            return budget

    def register_pending_meta_bytes(self, meta_bytes: int) -> None:
        """Reserve VRAM upfront for GPU-resident per-layer scales (dscale/su/sv) across all MoE layers."""
        if meta_bytes > 0:
            self._pending_meta_bytes += int(meta_bytes)

    def register_layer_requirements(
        self,
        *,
        meta_bytes: int = 0,
        max_workspace_bytes: int = 0,
        staged_host_bytes: int = 0,
        packed_uva_bytes: int = 0,
        available_host_ram_bytes_override: int | None = None,
    ) -> None:
        """Register scale metadata, max MoE workspace, and peak concurrent host RAM during create_weights."""
        if meta_bytes > 0:
            self._pending_meta_bytes += int(meta_bytes)
        if max_workspace_bytes > self._max_workspace_bytes:
            self._max_workspace_bytes = int(max_workspace_bytes)
        if packed_uva_bytes > self._max_layer_uva_bytes:
            self._max_layer_uva_bytes = int(packed_uva_bytes)
        if staged_host_bytes > 0 or packed_uva_bytes > 0:
            self._staged_host_bytes += max(0, int(staged_host_bytes))
            peak_host = self._staged_host_bytes + self._max_layer_uva_bytes
            avail_ram = (
                available_host_ram_bytes()
                if available_host_ram_bytes_override is None
                else int(available_host_ram_bytes_override)
            )
            if avail_ram > 0 and peak_host > int(0.90 * avail_ram):
                raise RuntimeError(
                    f"Host RAM staging + pinned destination for MoE weights requires "
                    f"{peak_host / (1024**3):.1f} GiB (raw={self._staged_host_bytes / (1024**3):.1f} GiB, "
                    f"peak packed layer={self._max_layer_uva_bytes / (1024**3):.1f} GiB > "
                    f"90% of {avail_ram / (1024**3):.1f} GiB MemAvailable); cannot stage safely"
                )

    def _resolve_vllm_memory_config(self) -> tuple[float, int | None, int]:
        """Return ``(gpu_memory_utilization, explicit_kv_bytes, min_one_seq_kv_bytes)``."""
        util = self._util_override
        kv_b = self._kv_override
        one_seq_kv = 0
        try:
            from vllm.config import get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
            cc = getattr(vcfg, "cache_config", None)
            mc = getattr(vcfg, "model_config", None)
            pc = getattr(vcfg, "parallel_config", None)
            tp_size = max(1, int(getattr(pc, "tensor_parallel_size", 1) or 1))
            pp_size = max(1, int(getattr(pc, "pipeline_parallel_size", 1) or 1))
            if util is None and cc is not None:
                res_u = getattr(cc, "resolved_gpu_memory_utilization", None)
                raw_u = getattr(cc, "gpu_memory_utilization", None)
                if res_u is not None:
                    util = float(res_u)
                elif raw_u is not None:
                    util = float(raw_u)
            if kv_b is None and cc is not None and getattr(cc, "kv_cache_memory_bytes", None) is not None:
                kv_b = int(cc.kv_cache_memory_bytes)
            if mc is not None and kv_b is None:
                spec_cfg = getattr(vcfg, "speculative_config", None)
                target_mc = getattr(spec_cfg, "target_model_config", None) or mc
                one_seq_kv = _estimate_one_seq_kv_bytes(
                    target_mc, cc, tp_size=tp_size, pp_size=pp_size
                )
                if _has_separate_draft_model(vcfg, known_engine_ids=_ENGINE_BUDGETS):
                    draft_mc = getattr(spec_cfg, "draft_model_config", None)
                    draft_tp = max(
                        1,
                        int(getattr(spec_cfg, "draft_tensor_parallel_size", None) or tp_size),
                    )
                    draft_kv_dt = getattr(spec_cfg, "kv_cache_dtype", None)
                    is_emb_draft = _same_model_ref(
                        getattr(draft_mc, "model", None),
                        getattr(target_mc, "model", None),
                        a_revision=getattr(draft_mc, "revision", None),
                        b_revision=getattr(target_mc, "revision", None),
                    )
                    target_hf = getattr(target_mc, "hf_text_config", None) or getattr(
                        target_mc, "hf_config", None
                    )
                    draft_hf = getattr(draft_mc, "hf_text_config", None) or getattr(
                        draft_mc, "hf_config", None
                    )
                    n_draft_layers = (
                        _embedded_draft_layer_count(
                            draft_hf,
                            target_num_layers=int(getattr(target_hf, "num_hidden_layers", 0) or 0),
                        )
                        if is_emb_draft and draft_hf is not None
                        else None
                    )
                    one_seq_kv += _estimate_one_seq_kv_bytes(
                        draft_mc,
                        cc,
                        tp_size=draft_tp,
                        pp_size=1,
                        kv_dtype_override=draft_kv_dt,
                        max_len_override=int(getattr(target_mc, "max_model_len", 0) or 0) or None,
                        n_layers_override=n_draft_layers,
                        embedded_draft=is_emb_draft,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.debug("ora-vllm: could not read vLLM memory config (%s); using defaults", exc)
        return (0.90 if util is None else float(util)), kv_b, one_seq_kv

    def available_wire_bytes(
        self,
        device: torch.device,
        *,
        meta_bytes: int = 0,
        max_expert_bytes: int = 0,
        mem_info: tuple[int, int] | None = None,
        process_reserved_bytes: int | None = None,
    ) -> int:
        """Compute live VRAM bytes available for packed MoE wires of the next layer."""
        if self.spec == 0.0:
            return 0
        if mem_info is None:
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                free_b, total_b = torch.cuda.mem_get_info(device)
                proc_used = (
                    int(process_reserved_bytes)
                    if process_reserved_bytes is not None
                    else int(torch.cuda.memory_reserved(device))
                )
            else:
                free_b, total_b = 0, 0
                proc_used = 0
        else:
            free_b, total_b = mem_info
            proc_used = (
                int(process_reserved_bytes)
                if process_reserved_bytes is not None
                else max(0, total_b - free_b)
            )

        reserved_meta = max(int(meta_bytes), self._pending_meta_bytes)
        # Packing transient scratch: raw chunk + packed chunk + split scatter/conversion copy (3x chunk cap).
        chunk_cap = max(_PACK_CHUNK_TARGET_BYTES, int(max_expert_bytes))
        packing_reserve = 3 * chunk_cap if max_expert_bytes > 0 else 3 * _PACK_CHUNK_TARGET_BYTES
        util, kv_explicit, one_seq_kv = self._resolve_vllm_memory_config()
        ws_runtime = (
            self._max_workspace_bytes + int(1.5 * self._GIB)
            if self._max_workspace_bytes > 0
            else 0
        )

        is_draft = self._active_consumer == "draft"
        if self.spec == "auto":
            default_rt = min(int(4.5 * self._GIB), max(int(1.5 * self._GIB), int(0.048 * total_b)))
            runtime_reserve = max(default_rt, ws_runtime)
            default_kv = min(int(3.0 * self._GIB), max(int(1.0 * self._GIB), int(0.03 * total_b)))
            kv_reserve = max(0, kv_explicit) if kv_explicit is not None else max(default_kv, one_seq_kv)
            draft_res = (
                0
                if is_draft
                else (
                    self._draft_wire_reserve_bytes
                    + self._draft_extra_reserve_bytes
                    + self._draft_stock_resident_bytes
                )
            )
            fixed_reserves = (
                runtime_reserve
                + kv_reserve
                + reserved_meta
                + packing_reserve
                + draft_res
                + self._ALLOC_SAFETY_BYTES
            )
            util_avail = int(util * total_b) - proc_used - fixed_reserves
            phys_avail = free_b - fixed_reserves
            return max(0, int(min(util_avail, phys_avail)))

        assert self._remaining_bytes is not None
        draft_wire_hold = (
            0
            if is_draft or self._total_cap_bytes is None
            else min(self._draft_wire_reserve_bytes, self._total_cap_bytes)
        )
        effective_rem = max(0, self._remaining_bytes - draft_wire_hold)
        draft_extra_hold = (
            0
            if is_draft
            else (self._draft_extra_reserve_bytes + self._draft_stock_resident_bytes)
        )
        load_safety = max(
            min(int(2.0 * self._GIB), max(int(0.5 * self._GIB), int(0.02 * total_b))),
            ws_runtime,
        )
        explicit_kv = max(0, kv_explicit) if kv_explicit is not None else one_seq_kv
        # Reserve both draft wire hold and draft extra/stock memory from live physical headroom
        # during backbone placement so target loading cannot exhaust the draft's physical VRAM.
        fixed_reserves = (
            load_safety
            + explicit_kv
            + reserved_meta
            + packing_reserve
            + draft_wire_hold
            + draft_extra_hold
            + self._ALLOC_SAFETY_BYTES
        )
        phys_cap = max(0, free_b - fixed_reserves)
        util_cap = max(0, int(util * total_b) - proc_used - fixed_reserves) if total_b > 0 else phys_cap
        eff_cap = min(phys_cap, util_cap)
        if eff_cap < effective_rem and not self._warned_explicit_clamp:
            self._warned_explicit_clamp = True
            logger.warning(
                "ora-vllm: clamping explicit ORA_MOE_VRAM_GB=%.2f GiB (remaining %.2f GiB, "
                "draft reserve %.2f GiB) to %.2f GiB based on live free VRAM (%.2f GiB), "
                "util=%.2f, metadata (%.2f GiB), packing headroom (%.2f GiB), and KV reserve (%.2f GiB)",
                float(self.spec),
                effective_rem / self._GIB,
                draft_wire_hold / self._GIB,
                eff_cap / self._GIB,
                free_b / self._GIB,
                util,
                reserved_meta / self._GIB,
                packing_reserve / self._GIB,
                explicit_kv / self._GIB,
            )
        return max(0, min(effective_rem, eff_cap))

    def plan_layer_experts(
        self,
        *,
        num_experts: int,
        bytes_per_expert: int | Sequence[int],
        meta_bytes: int,
        device: torch.device,
        hot_experts: Sequence[int] | frozenset[int] | None = None,
        mem_info: tuple[int, int] | None = None,
    ) -> tuple[int, ...] | None:
        """Select aligned GPU-resident experts for one MoE layer.

        Packs whole layers into VRAM first, splits at most ONE boundary layer, and sends all
        subsequent layers to THP UVA (unless ``ORA_MOE_OFFLOAD=1`` + ``ORA_MOE_HOT_EXPERTS``
        per-layer hot override is active).

        Returns:
          - ``None``: all ``num_experts`` stay on GPU.
          - ``()``: all ``num_experts`` overflow to THP UVA.
          - ``tuple[int, ...]`` (length ``1..num_experts-1``): sorted GPU expert IDs; remainder go to UVA.
        """
        if num_experts <= 0:
            return None

        def _ordered_priority() -> list[int]:
            if not hot_experts:
                return list(range(num_experts))
            seen_h: set[int] = set()
            hot_ord: list[int] = []
            # Preserve ranked order when hot_experts is an ordered Sequence; deterministic sort for frozenset.
            src = list(hot_experts) if isinstance(hot_experts, Sequence) else sorted(hot_experts)
            for e in src:
                ei = int(e)
                if 0 <= ei < num_experts and ei not in seen_h:
                    seen_h.add(ei)
                    hot_ord.append(ei)
            cold_ord = [e for e in range(num_experts) if e not in seen_h]
            return hot_ord + cold_ord

        # Pure ORA_MOE_OFFLOAD=1 + ORA_MOE_HOT_EXPERTS (no explicit VRAM budget): keep hot experts on GPU.
        if self.spec == 0.0 and hot_experts is not None and self._allow_hot_override:
            hot_sorted = tuple(sorted({int(e) for e in hot_experts if 0 <= int(e) < num_experts}))
            if len(hot_sorted) >= num_experts:
                return None
            return hot_sorted

        # Enforce at most one boundary split layer across the model.
        if self._boundary_closed:
            return ()

        max_eb = (
            int(bytes_per_expert)
            if isinstance(bytes_per_expert, int)
            else max((int(x) for x in bytes_per_expert), default=0)
        )
        avail = self.available_wire_bytes(
            device, meta_bytes=meta_bytes, max_expert_bytes=max_eb, mem_info=mem_info
        )
        if isinstance(bytes_per_expert, int):
            n_fit = num_experts if bytes_per_expert <= 0 else min(num_experts, avail // bytes_per_expert)
            if n_fit >= num_experts:
                return None
            if n_fit <= 0:
                return ()
            return tuple(sorted(_ordered_priority()[:n_fit]))

        if len(bytes_per_expert) != num_experts:
            raise ValueError(
                f"bytes_per_expert length {len(bytes_per_expert)} != num_experts {num_experts}"
            )
        chosen: list[int] = []
        used = 0
        for e in _ordered_priority():
            eb = int(bytes_per_expert[e])
            if used + eb <= avail:
                chosen.append(e)
                used += eb
        if len(chosen) >= num_experts:
            return None
        if not chosen:
            return ()
        return tuple(sorted(chosen))

    def record_layer(
        self,
        *,
        num_experts: int,
        n_gpu: int,
        gpu_wire_bytes: int,
        uva_wire_bytes: int,
        meta_bytes: int = 0,
    ) -> None:
        self.gpu_wire_bytes_placed += int(gpu_wire_bytes)
        self.uva_wire_bytes_placed += int(uva_wire_bytes)
        if self._active_consumer == "draft":
            self.draft_gpu_wire_bytes += int(gpu_wire_bytes)
            self.draft_uva_wire_bytes += int(uva_wire_bytes)
        else:
            self.backbone_gpu_wire_bytes += int(gpu_wire_bytes)
            self.backbone_uva_wire_bytes += int(uva_wire_bytes)
        self.gpu_experts_placed += int(n_gpu)
        self.uva_experts_placed += int(num_experts - n_gpu)
        if meta_bytes > 0:
            self._pending_meta_bytes = max(0, self._pending_meta_bytes - int(meta_bytes))
        if self._remaining_bytes is not None:
            self._remaining_bytes = max(0, self._remaining_bytes - int(gpu_wire_bytes))
        if n_gpu >= num_experts:
            self.layers_full_gpu += 1
        elif n_gpu == 0:
            self.layers_full_uva += 1
            if not self._allow_hot_override:
                self._boundary_closed = True
        else:
            self.layers_split += 1
            if not self._allow_hot_override:
                self._boundary_closed = True


def resolve_moe_vram_budget(owner: Any) -> MoeVramBudget | None:
    """Resolve the active MoE VRAM budget for ``owner`` (shared across target+draft engines)."""
    try:
        from vllm.config import get_current_vllm_config_or_none

        vcfg = get_current_vllm_config_or_none()
    except Exception:
        vcfg = None
    if _has_separate_draft_model(vcfg, known_engine_ids=_ENGINE_BUDGETS):
        return MoeVramBudget.for_current_engine()
    cached = getattr(owner, "_moe_vram_budget", None)
    if cached is None:
        cached = MoeVramBudget.from_env()
        owner._moe_vram_budget = cached
    return cached


@dataclasses.dataclass(frozen=True)
class HotExpertProfile:
    explicit_by_prefix: Mapping[str, frozenset[int]] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    explicit_by_layer: Mapping[int, frozenset[int]] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    counts_by_prefix: Mapping[str, tuple[float, ...]] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    counts_by_layer: Mapping[int, tuple[float, ...]] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    hot_fraction: float | None = None
    hot_count: int | None = None

    def _lookup_layer(self, prefix: str, num_experts: int) -> tuple[str, Any] | None:
        if prefix in self.explicit_by_prefix:
            return ("explicit", self.explicit_by_prefix[prefix])
        if prefix in self.counts_by_prefix:
            return ("counts", self.counts_by_prefix[prefix])
        if _MTP_PREFIX_RE.search(prefix):
            return None
        m = _PRIMARY_LAYER_IDX_RE.match(prefix)
        if m is None:
            return None
        layer_idx = int(m.group(1))
        if layer_idx in self.explicit_by_layer:
            return ("explicit", self.explicit_by_layer[layer_idx])
        if layer_idx in self.counts_by_layer:
            return ("counts", self.counts_by_layer[layer_idx])
        return None

    def ranked_for_layer(self, prefix: str, num_experts: int) -> tuple[int, ...] | None:
        """Return hot experts in descending priority order for budgeted VRAM placement."""
        found = self._lookup_layer(prefix, num_experts)
        if found is None:
            return None
        kind, val = found
        if kind == "explicit":
            return tuple(sorted(e for e in val if 0 <= e < num_experts))
        return self._rank_from_counts(val, num_experts, require_cutoff=False)

    def explicit_hot_for_layer(self, prefix: str, num_experts: int) -> frozenset[int] | None:
        """Return explicit hot membership for pure ``ORA_MOE_OFFLOAD=1`` (requires cutoff for counts)."""
        found = self._lookup_layer(prefix, num_experts)
        if found is None:
            return None
        kind, val = found
        if kind == "explicit":
            return frozenset(e for e in val if 0 <= e < num_experts)
        return frozenset(self._rank_from_counts(val, num_experts, require_cutoff=True))

    def _rank_from_counts(
        self, counts: tuple[float, ...], num_experts: int, *, require_cutoff: bool
    ) -> tuple[int, ...]:
        if len(counts) != num_experts:
            raise ValueError(
                f"{ENV_MOE_HOT_EXPERTS}: count vector length {len(counts)} != num_experts {num_experts}"
            )
        ranked = tuple(sorted(range(num_experts), key=lambda e: (-counts[e], e)))
        if self.hot_count is not None:
            k = min(num_experts, max(0, int(self.hot_count)))
            return ranked[:k]
        if self.hot_fraction is not None:
            k = min(num_experts, max(0, int(math.ceil(float(self.hot_fraction) * num_experts))))
            return ranked[:k]
        if require_cutoff:
            raise ValueError(
                f"{ENV_MOE_HOT_EXPERTS}: count-based profile under pure ORA_MOE_OFFLOAD=1 requires "
                "'hot_count' or 'hot_fraction' (or use --moe-vram-gb <auto|GB> for budget-ranked placement)"
            )
        return ranked


def load_hot_expert_profile() -> HotExpertProfile | None:
    raw_path = switches.opt_str(ENV_MOE_HOT_EXPERTS)
    if not raw_path:
        return None
    p = Path(raw_path).expanduser().resolve()
    st = os.stat(p)
    sig = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    with _HOT_PROFILE_LOCK:
        cached = _HOT_PROFILE_CACHE.get(sig)
        if cached is not None:
            return cached
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{ENV_MOE_HOT_EXPERTS}: profile must be a JSON object")
    unknown = set(data) - _ALLOWED_PROFILE_KEYS
    if unknown:
        raise ValueError(f"{ENV_MOE_HOT_EXPERTS}: unknown keys {sorted(unknown)}")
    exp_pfx: dict[str, frozenset[int]] = {}
    exp_lyr: dict[int, frozenset[int]] = {}
    cnt_pfx: dict[str, tuple[float, ...]] = {}
    cnt_lyr: dict[int, tuple[float, ...]] = {}
    for k, v in (data.get("hot_experts") or {}).items():
        s = frozenset(int(x) for x in v)
        if str(k).isdigit():
            exp_lyr[int(k)] = s
        else:
            exp_pfx[str(k)] = s
    for k, v in (data.get("layer_counts") or {}).items():
        t = tuple(float(x) for x in v)
        if str(k).isdigit():
            cnt_lyr[int(k)] = t
        else:
            cnt_pfx[str(k)] = t
    prof = HotExpertProfile(
        explicit_by_prefix=MappingProxyType(exp_pfx),
        explicit_by_layer=MappingProxyType(exp_lyr),
        counts_by_prefix=MappingProxyType(cnt_pfx),
        counts_by_layer=MappingProxyType(cnt_lyr),
        hot_fraction=None if data.get("hot_fraction") is None else float(data["hot_fraction"]),
        hot_count=None if data.get("hot_count") is None else int(data["hot_count"]),
    )
    with _HOT_PROFILE_LOCK:
        _HOT_PROFILE_CACHE[sig] = prof
    return prof
